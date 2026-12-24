"""T-289 · 12g: `predict --split test` reanudable (SC-X7), latencia comparable en `score` (SC-X8) y la tanda con un
`predict` que da 10 (la parte de `predict` de SC-X6 y SC-K1). CPU: la red y `timed_pass` son falsos; la verdad de la
pelota sale de `padel.sim`."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, scaled_camera
from test_b03_batch import Fake, run, write_plan
from test_b03_cli import _argv, score_env  # noqa: F401  (fixture)

from padel import cli
from padel.bench import b03, b03_result
from padel.detection import ball_loop, ball_models, ball_train
from padel.detection import ball_predict as bp
from padel.sim import simulate_rally

N = 3000
MODEL = "wasb@288x512"


def truth(n: int) -> list[tuple[float, float] | None]:
    cam = scaled_camera(1920, 1080)
    pts: list = []
    seed = 0
    while len(pts) < n:
        pts += ball_uv_series(cam, simulate_rally(fps=60.0, seed=seed).ball_xyz, border=10.0)[::2]
        seed += 1
    return pts[:n]


class Net:
    def to(self, _d):
        return self

    def eval(self):
        return self


class Bench:
    """`cmd_predict` real con la red, el reloj y `timed_pass` sustituidos: 60 s de reloj falso por trozo de 300."""

    def __init__(self, tmp: Path, monkeypatch, n: int = N):
        self.n, self.t, self.wsha = n, 0.0, "1" * 64
        self.pts = truth(n)
        self.cands_calls: list[int] = []  # fotogramas inferidos en la pasada de candidatos
        self.lat_passes: list[tuple[int, int]] = []  # (invocación, fotogramas) de cada pasada de latencia
        self.invocation = 0
        self.data, self.out = tmp / "data", tmp / "out"
        cache = self.data / "b03" / "cache" / "M"
        cache.mkdir(parents=True)
        (cache / "index.json").write_text(json.dumps(
            {"n_frames": n, "cuts": [325, 360, 390], "video_sha256": "b" * 64, "src_size": [1920, 1080]}))
        self.gt = tmp / "M_ball.json"
        images = [{"id": i + 1, "file_name": f"M_{i:06d}.jpg", "width": 1920, "height": 1080} for i in range(n)]
        anns = [{"id": k + 1, "image_id": f + 1, "category_id": 1, "bbox": [p[0] - 5, p[1] - 5, 10, 10]}
                for k, (f, p) in enumerate((f, p) for f, p in enumerate(self.pts) if p is not None)]
        self.gt.write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "Ball"}]}))
        self.gtc = tmp / "gtc.json"
        self.gtc.write_text(json.dumps({"passed": True, "video_sha256": "b" * 64,
                                        "gt_sha256": hashlib.sha256(self.gt.read_bytes()).hexdigest()}))
        self.mdir = ball_train.model_dir(self.data, "FM", ball_models.get_spec(MODEL), 0)
        self.mdir.mkdir(parents=True)
        monkeypatch.setattr(bp, "time", types.SimpleNamespace(monotonic=lambda: self.t, perf_counter=lambda: self.t))
        monkeypatch.setattr(bp, "pick_device", lambda *_a: types.SimpleNamespace(type="cpu"))
        monkeypatch.setattr(ball_models, "build_net", lambda _s: Net())
        monkeypatch.setattr(bp, "load_weights_into", lambda _n, _p: self.wsha)
        monkeypatch.setattr(bp, "timed_pass", self.timed_pass)

    def timed_pass(self, spec, net, cache, window, *, device, amp, start=0, limit=None, deadline=None, on_chunk=None):
        end = cache.n_frames if limit is None else min(limit, cache.n_frames)
        latency_pass = start == 0 and on_chunk is not None
        cands, lat = {}, []
        t0 = self.t
        for c0 in range(start, end, 300):
            if on_chunk is not None and c0 > start:
                on_chunk(c0 - start, self.t - t0)
            if deadline is not None and self.t > deadline:
                raise TimeoutError("tiempo agotado durante la pasada de latencia")
            self.t += 60.0
            for f in range(c0, min(end, c0 + 300)):
                p = self.pts[f]
                cands[f] = None if not window[f] else [] if p is None else [(p[0] + 0.25, p[1] - 0.25, 0.9)]
                if window[f]:
                    lat.append(10.0)
        if latency_pass:
            self.lat_passes.append((self.invocation, end - start))
        else:
            self.cands_calls += list(range(start, end))
        return cands, lat

    def predict(self, max_minutes: float | None, out: Path | None = None) -> int:
        self.invocation += 1
        argv = ["bench", "b03", "predict", "--split", "test", "--model", MODEL, "--fold", "FM", "--clip", "M", "--gt",
                str(self.gt), "--gt-check", str(self.gtc), "--data", str(self.data), "--out", str(out or self.out)]
        if max_minutes is not None:
            argv += ["--max-minutes", str(max_minutes)]
        return cli.main(argv)

    @property
    def part(self) -> Path:
        return self.mdir / bp.PART

    def final(self, out: Path | None = None) -> bytes:
        return ((out or self.out) / "candidates_test.jsonl.gz").read_bytes()


@pytest.fixture()
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


def _seguido(bench, tmp_path: Path) -> bytes:
    """Una pasada sin cortes (en otra carpeta de salida); deja el contador a cero."""
    assert bench.predict(None, tmp_path / "seguido") == 0
    ref = bench.final(tmp_path / "seguido")
    bench.cands_calls.clear()
    bench.lat_passes.clear()
    return ref


def test_sc_x7_corte_tras_cuatro_trozos_reanuda_sin_repetir_y_da_los_mismos_bytes(bench, tmp_path):
    ref = _seguido(bench, tmp_path)
    assert bench.predict(5) == 10  # plazo 300 s, reserva 60 s: caben 4 trozos
    assert bench.cands_calls == list(range(1200)) and bench.part.is_file()
    assert not (bench.out / "candidates_test.jsonl.gz").exists() and not (bench.out / "latency.json").exists()
    assert bench.predict(200) == 0
    assert bench.cands_calls == list(range(N))  # ningún fotograma se infiere dos veces
    assert bench.final() == ref and not bench.part.exists()


def test_sc_x7_corte_antes_de_la_latencia_la_repite_entera_en_un_proceso(bench, tmp_path):
    ref = _seguido(bench, tmp_path)
    assert bench.predict(20) == 10  # los 10 trozos caben (600 s); 3 × 3 000 con margen 1,25 (2 250 s) no
    assert len(bench.cands_calls) == N and bench.lat_passes == [] and bench.part.is_file()
    assert bench.predict(200) == 0
    assert len(bench.cands_calls) == N  # la segunda tanda no vuelve a inferir candidatos
    assert [p[1] for p in bench.lat_passes] == [N, N, N] and len({p[0] for p in bench.lat_passes}) == 1
    lat = json.loads((bench.out / "latency.json").read_text())
    assert lat["scope"] == f"primeros {N} fotogramas" and len(lat["repetitions_ms"]) == 3
    assert lat["nondeterministic_frames"] == 0 and bench.final() == ref


def test_sc_x7_sin_medida_propia_la_latencia_que_no_cabe_para_tras_el_primer_trozo(bench):
    assert bench.predict(20) == 10
    t0 = bench.t
    assert bench.predict(12) == 10  # todo viene del `.part`: se decide con el primer trozo de la latencia
    assert bench.t - t0 == 60.0 and len(bench.cands_calls) == N and bench.part.is_file()


def test_sc_x7_con_pocos_fotogramas_al_reanudar_la_latencia_se_decide_tras_el_primer_trozo(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch, n=3010)
    assert bench.predict(11) == 10  # plazo 660 s: caben los 10 trozos enteros y quedan los 10 fotogramas de la cola
    assert bench.cands_calls == list(range(3000))
    # la cola cuesta un trozo entero (60 s) para 10 fotogramas: con sus s/fotograma la latencia «no cabría»; la latencia
    # real son 33 trozos (1 980 s) y sobra plazo
    assert bench.predict(200) == 0
    assert bench.cands_calls == list(range(3010)) and [p[1] for p in bench.lat_passes] == [3010] * 3


@pytest.mark.parametrize("case", ["otros_pesos", "otro_codigo", "otra_cache", "ilegible"])
def test_sc_x7_part_de_otra_ejecucion_o_ilegible_empieza_de_cero(bench, tmp_path, monkeypatch, case):
    assert bench.predict(5) == 10
    if case == "otros_pesos":
        bench.wsha = "2" * 64
    elif case == "otro_codigo":
        monkeypatch.setattr(bp, "code_sha256", lambda: "d" * 64)
    elif case == "otra_cache":
        idx = bench.data / "b03" / "cache" / "M" / "index.json"
        idx.write_text(json.dumps({**json.loads(idx.read_text()), "bg_every": 9}))
    else:
        bench.part.write_bytes(b"no es gzip")
    bench.cands_calls.clear()
    assert bench.predict(200) == 0
    assert bench.cands_calls == list(range(N))
    head, cands = b03_result.parse_candidates(bench.final())
    assert head["weights_sha256"] == bench.wsha and len(cands) == N


@pytest.mark.parametrize("case", ["device", "torch", "cuda", "sin_los_tres"])
def test_sc_v8_part_de_otro_entorno_empieza_de_cero_y_dice_que_campo(bench, tmp_path, capsys, case):
    ref = _seguido(bench, tmp_path)
    assert bench.predict(5) == 10
    head, cands, _sha = b03_result.read_candidates(bench.part)
    assert head["device"] == "cpu" and {"torch", "cuda"} <= set(head)
    fields = ["device", "torch", "cuda"] if case == "sin_los_tres" else [case]
    for f in fields:
        if case == "sin_los_tres":  # un `.part` anterior a T-292
            del head[f]
        else:
            head[f] = "otro"
    bench.part.write_bytes(b03_result.dump_candidates(head, cands))
    bench.cands_calls.clear()
    capsys.readouterr()
    assert bench.predict(200) == 0
    out = capsys.readouterr().out
    assert "otra cabecera: " + ", ".join(sorted(fields)) + ")" in out
    assert bench.cands_calls == list(range(N)) and bench.final() == ref
    assert not {"device", "torch", "cuda"} & set(b03_result.parse_candidates(ref)[0])


def test_sc_v8_entorno_del_part_con_cuda_y_sin_torch(monkeypatch):
    fake = types.SimpleNamespace(__version__="9.9", version=types.SimpleNamespace(cuda="12.1"),
                                 cuda=types.SimpleNamespace(get_device_name=lambda i: f"RTX {i}"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    cuda = types.SimpleNamespace(type="cuda")
    assert bp.part_environment(cuda) == {"device": "RTX 0", "torch": "9.9", "cuda": "12.1"}
    assert bp.part_environment(types.SimpleNamespace(type="cpu")) == {"device": "cpu", "torch": "9.9", "cuda": "12.1"}
    monkeypatch.setitem(sys.modules, "torch", None)  # sin torch: nada inventado
    assert bp.part_environment(types.SimpleNamespace(type="cpu")) == {"device": "cpu", "torch": None, "cuda": None}


def test_sc_v8_run_pass_para_tras_stop_after_fotogramas_inferidos_en_este_proceso():
    saved: list[int] = []

    def run(done, **kw):
        return ball_loop.run_pass(1000, done, infer=lambda fr: {f: [] for f in fr},
                                  save=lambda c: saved.append(len(c)), **kw)

    first = run({}, stop_after=300)
    assert (first.status, first.inferred, saved) == ("partial", 300, [300])
    second = run(first.cands, stop_after=600)  # cuentan los de este proceso, no los que ya traía
    assert (second.status, second.inferred, len(second.cands)) == ("partial", 600, 900)
    third = run(second.cands, stop_after=50)
    assert (third.status, third.inferred, len(third.cands)) == ("complete", 100, 1000)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_sc_v8_same_cuenta_un_valor_no_finito_como_diferencia(value):
    good = {0: [(1.0, 2.0, 0.5)]}
    assert bp._same(good, {0: [(1.0, 2.0005, 0.5)]}) == 0
    assert bp._same(good, {0: [(value, 2.0, 0.5)]}) == 1
    assert bp._same({0: [(1.0, 2.0, value)]}, {0: [(1.0, 2.0, value)]}) == 1


def test_sc_x7_con_solo_otro_commit_reanuda_y_el_fichero_final_no_lleva_las_claves_nuevas(bench, tmp_path, monkeypatch):
    ref = _seguido(bench, tmp_path)
    monkeypatch.setattr(ball_train, "git_commit", lambda: "a" * 40)
    assert bench.predict(5) == 10
    head = b03_result.read_candidates(bench.part)[0]
    assert head["code_sha256"] == bp.code_sha256() and head["cache_sha256"] == bp.Cache.load(bench.data, "M").sha256()
    monkeypatch.setattr(ball_train, "git_commit", lambda: "b" * 40)
    bench.cands_calls.clear()
    assert bench.predict(200) == 0
    assert bench.cands_calls == list(range(1200, N))
    assert bench.final() == ref
    assert not {"code_sha256", "cache_sha256"} & set(b03_result.parse_candidates(ref)[0])


def test_code_sha256_cambia_con_el_codigo_y_no_con_otros_ficheros(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "sub" / "b.py").write_text("y = 2\n")
    one = bp.code_sha256(tmp_path)
    (tmp_path / "diario.md").write_text("nada")
    assert bp.code_sha256(tmp_path) == one
    (tmp_path / "sub" / "b.py").write_text("y = 3\n")
    two = bp.code_sha256(tmp_path)
    assert two != one
    (tmp_path / "sub" / "b.py").rename(tmp_path / "sub" / "c.py")
    assert bp.code_sha256(tmp_path) != two


def test_sc_x9_latency_y_vram_llevan_las_huellas_de_la_misma_ejecucion(bench):
    assert bench.predict(None) == 0
    want = {"weights_sha256": bench.wsha, "code_sha256": bp.code_sha256(),
            "cache_sha256": bp.Cache.load(bench.data, "M").sha256(),
            "candidates_sha256": hashlib.sha256(bench.final()).hexdigest()}
    for folder in (bench.out, bench.mdir):
        for name in ("latency.json", "vram.json"):
            doc = json.loads((folder / name).read_text())
            assert {k: doc[k] for k in want} == want, name


def test_sc_x7_run_pass_guarda_cada_600_s_y_al_acabar():
    t = [0.0]
    saved: list[int] = []

    def infer(frames):
        t[0] += 60.0
        return {f: [] for f in frames}

    res = ball_loop.run_pass(7500, {}, infer=infer, save=lambda c: saved.append(len(c)), clock=lambda: t[0])
    assert res.status == "complete" and res.inferred == 7500 and res.seconds == 25 * 60.0
    assert saved == [3000, 6000, 7500]


def two_scores(path: Path) -> None:
    """Deja los candidatos con dos valores de `score`: la rejilla de umbrales de `score` queda en dos (test rápido)."""
    head, cands = b03_result.parse_candidates(path.read_bytes())
    path.write_bytes(b03_result.dump_candidates(
        head, {f: None if c is None else [(u, v, 0.9 if s > 0.5 else 0.3) for u, v, s in c] for f, c in cands.items()}))


def test_sc_x8_latencia_de_clip_completo_y_de_5400_dan_lo_mismo(score_env, tmp_path):  # noqa: F811
    rng = np.random.default_rng(0)
    n = 5500
    cuts = [325, 360, 390]
    pts = truth(n)
    head = {"image_size": [1920, 1080], "cuts": cuts, "clip": "M", "n_frames": n, "video_sha256": "b" * 64}
    cands = {f: ([] if p is None else [(p[0], p[1], 0.9)]) for f, p in enumerate(pts)}
    two_scores(score_env.run / "candidates_val.jsonl.gz")
    window = b03.windows_ok(n, cuts)
    for f in np.flatnonzero(~window):
        cands[int(f)] = None
    (score_env.run / "candidates_test.jsonl.gz").write_bytes(b03_result.dump_candidates(head, cands))
    gt_path = score_env.root / "labels" / "M_ball.json"
    images = [{"id": i + 1, "file_name": f"M_{i:06d}.jpg", "width": 1920, "height": 1080} for i in range(n)]
    anns = [{"id": k + 1, "image_id": f + 1, "category_id": 1, "bbox": [p[0] - 5, p[1] - 5, 10, 10]}
            for k, (f, p) in enumerate((f, p) for f, p in enumerate(pts) if p is not None)]
    gt_path.write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "Ball"}]}))
    gtc = score_env.tmp / "gtc_M.json"
    gtc.write_text(json.dumps({**json.loads(gtc.read_text()),
                               "gt_sha256": hashlib.sha256(gt_path.read_bytes()).hexdigest()}))
    full = [rng.uniform(9, 30, int(window.sum())).round(4).tolist() for _ in range(3)]
    count = int(window[:5400].sum())
    assert count == 5393 and b03.trim_latency(full, n, cuts)[0][0] == full[0][:5393]
    assert len(b03.trim_latency(full, n, cuts, temporal=False)[0][0]) == 5400
    rows = []
    for name, reps in (("completo", full), ("recortado", [r[:count] for r in full])):
        (score_env.run / "latency.json").write_text(json.dumps({"repetitions_ms": reps}))
        out = tmp_path / name
        assert cli.main(_argv(score_env, out)) == 0
        res = json.loads(next(out.glob("*raw*.json")).read_text())
        rows.append((res["latency_ms"], res["latency_scope"]))
    assert rows[0] == rows[1] and "5393" in rows[0][1]


# --- SC-X6 / SC-K1 de `predict` ------------------------------------------------------------------------------------
def test_sc_x6_k1_predict_con_10_deja_la_tanda_pendiente_y_al_relanzar_termina(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    test = ["predict", "--split", "test", "--model", MODEL, "--out", "{out}"]
    plan = write_plan(tmp_path, shared=[], jobs=[{"id": "m1", "steps": [test, ["score", "--run-dir", "{out}"]]},
                                                 {"id": "m2", "steps": [test]}])
    fake = Fake(rc={("predict", 0): 10})
    code, summary, _ = run(tmp_path, fake, plan)
    assert code == 10 and [r["status"] for r in summary["steps"]] == ["partial", "pending", "pending"]
    assert not (tmp_path / "data" / "b03" / "batch_state" / "fm" / "m1" / "0-predict.json").exists()
    assert "--max-minutes" in fake.calls[0]["args"] and "--resume" not in fake.calls[0]["args"]
    again = Fake()
    code2, summary2, _ = run(tmp_path, again, plan)
    assert code2 == 0 and [r["status"] for r in summary2["steps"]] == ["done", "done", "done"]
    assert all("--resume" not in c["args"] for c in again.calls)


@pytest.mark.parametrize("which", ["latency.json", "vram.json"])
def test_sc_x9_score_compara_los_candidatos_de_latencia_y_vram(score_env, tmp_path, which):  # noqa: F811
    two_scores(score_env.run / "candidates_val.jsonl.gz")
    two_scores(score_env.run / "candidates_test.jsonl.gz")
    good = hashlib.sha256((score_env.run / "candidates_test.jsonl.gz").read_bytes()).hexdigest()
    body = {"latency.json": {"repetitions_ms": [[1000.0] * 300] * 3}, "vram.json": {"peak_mb": 1.0}}[which]
    for case, extra, code in (("otro", {"candidates_sha256": "e" * 64}, 2), ("igual", {"candidates_sha256": good}, 0),
                              ("sin", {}, 0)):
        (score_env.run / which).write_text(json.dumps({**body, **extra}))
        out = tmp_path / case
        assert cli.main(_argv(score_env, out)) == code, case
        assert bool(list(out.glob("*.json"))) is (code == 0), case
