"""T-289: el `timed_pass` y la fila de SC-GPU2 reales, con torch en CPU (sin GPU). Redes y datos diminutos: comprueban el
recorrido, la reanudación y las medidas, no la calidad del modelo."""

from __future__ import annotations

import shutil
import time
import types

import numpy as np
import pytest

from padel.bench import b03, b03_result
from padel.detection import ball_predict as bp
from padel.detection import ball_selftest as st
from padel.detection import ball_train as bt
from padel.detection.ball_models import Spec

N = 650  # tres trozos de 300
CUTS = [300, 325, 600]  # dos en el borde de un trozo y uno dentro


@pytest.fixture()
def clip(tmp_path):
    """Caché de `N` fotogramas diminutos con una mancha blanca que se mueve."""
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(N):
        img = np.full((90, 160, 3), 60, np.uint8)
        x, y = 8 + i % 140, 20 + (i * 3) % 50
        img[y - 2 : y + 3, x - 2 : x + 3] = 250
        cv2.imwrite(str(frames / f"{i:06d}.jpg"), img)
    cache = bp.Cache(tmp_path, {"n_frames": N, "cuts": CUTS, "src_size": [1920, 1080]})
    (tmp_path / "index.json").write_text("{}")
    net = torch.nn.Conv2d(9, 3, 1)
    with torch.no_grad():  # el canal t de salida es el brillo del fotograma t: la mancha da un candidato
        net.weight.zero_()
        net.weight[:, 3:6] = 8.0
        net.bias.fill_(-18.0)
    return types.SimpleNamespace(cache=cache, net=net.eval(), device=torch.device("cpu"),
                                 spec=Spec("wasb@96x160", "wasb", 96, 160), window=b03.windows_ok(N, CUTS))


def test_timed_pass_por_trozos_da_los_mismos_candidatos_y_on_chunk_recibe_los_hechos(clip):
    calls: list[int] = []

    def run(**kw):
        return bp.timed_pass(clip.spec, clip.net, clip.cache, clip.window, device=clip.device, amp=False, **kw)

    whole, lat = run(on_chunk=lambda done, _s: calls.append(done))
    assert calls == [300, 600] and len(lat) == int(clip.window.sum())
    assert sum(bool(c) for c in whole.values()) > 0.9 * N
    calls.clear()
    tail, _ = run(start=300, on_chunk=lambda done, _s: calls.append(done))
    assert calls == [300]  # fotogramas hechos en esta pasada, no la posición en el clip
    assert tail == {f: whole[f] for f in range(300, N)}


def test_predict_test_cortado_y_reanudado_desde_el_part_da_los_mismos_bytes(clip, tmp_path, monkeypatch):
    header = {"clip": "M", "n_frames": N, "weights_sha256": "1" * 64}

    def predict(part, deadline):
        return bp.predict_test(clip.spec, clip.net, clip.cache, device=clip.device, header=header, part=part,
                               deadline=deadline)

    whole, info = predict(tmp_path / "seguido.part", None)
    now = [0.0]
    real = bp.timed_pass

    def one_minute(*a, **kw):  # cada llamada cuesta 60 s de reloj (falso)
        out = real(*a, **kw)
        now[0] += 60.0
        return out

    monkeypatch.setattr(bp, "time", types.SimpleNamespace(monotonic=lambda: now[0], perf_counter=time.perf_counter))
    monkeypatch.setattr(bp, "timed_pass", one_minute)
    part = tmp_path / "cortado.part"
    with pytest.raises(bp.PassPartial):
        predict(part, 100.0)  # cabe un trozo (reserva de 60 s)
    assert sorted(b03_result.read_candidates(part)[1]) == list(range(300))
    now[0] = 0.0
    resumed, info2 = predict(part, None)
    assert b03_result.dump_candidates(header, resumed) == b03_result.dump_candidates(header, whole)
    assert info2["latency"]["nondeterministic_frames"] == 0 == info["latency"]["nondeterministic_frames"]


@pytest.fixture()
def small_gpu4(monkeypatch):
    """`_sc_gpu4_one` real con una red y un clip más pequeños (mismo recorrido: 4 épocas, dos cortes, `mid` real) y sin
    MLflow. Deja el modo determinista de torch como estaba."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    det, bench = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # con xdist, varios hilos por proceso sólo se estorban
    monkeypatch.setitem(st.SMALL, "wasb", Spec("wasb@32x48", "wasb", 32, 48))
    monkeypatch.setattr(st, "VAL_KW", {"n_blocks": 2, "block": 12, "gap": 4})
    make = st.make_clip
    monkeypatch.setattr(st, "make_clip", lambda root, clip, n, seed: make(root, clip, n=64, seed=seed))
    real = st.importlib.util.find_spec
    monkeypatch.setattr(st.importlib.util, "find_spec", lambda n, *a: None if n == "mlflow" else real(n, *a))
    read, frames = bp.Cache.read, {}  # todas las tiradas usan copias de la misma caché: cada JPEG se decodifica una vez

    def read_once(self, i):
        if (self.dir.name, i) not in frames:
            frames[self.dir.name, i] = read(self, i)
        return frames[self.dir.name, i]

    monkeypatch.setattr(bp.Cache, "read", read_once)
    yield torch
    torch.use_deterministic_algorithms(det)
    torch.backends.cudnn.benchmark = bench
    torch.set_num_threads(threads)


def _fresh(real):
    return lambda *a, **k: ("fresh", None)


def _ignore_mid(real):
    def resume_source(mdir, **k):
        kind, src = real(mdir, **k)
        return ("ckpt", mdir / bt.CKPT) if kind == "mid" else (kind, src)

    return resume_source


def test_sc_v7b_sc_gpu4_real_en_cpu_intacto_pasa_y_con_la_carga_estropeada_no(small_gpu4, monkeypatch, tmp_path):
    torch = small_gpu4
    device = torch.device("cpu")
    run_train, straight = bt.run_train, {}

    def reuse_straight(spec, *, data, out, **kw):
        """La tirada seguida no carga nada y es determinista: se entrena una vez y las demás filas la copian."""
        if data.name == "seguido" and straight:
            shutil.copytree(straight["data"] / "b03", data / "b03", dirs_exist_ok=True)
            shutil.copytree(straight["out"], out, dirs_exist_ok=True)
            return None
        doc = run_train(spec, data=data, out=out, **kw)
        if data.name == "seguido":
            straight.update(data=data, out=out)
        return doc

    monkeypatch.setattr(bt, "run_train", reuse_straight)
    row = st._sc_gpu4_one(device, tmp_path / "bien", "wasb")
    assert row["ok"] is True and row["compare"]["progress"]["epoch"] == [4, 4], row
    assert row["resumed_from"] == ["ckpt.safetensors", "mid.safetensors"]
    assert row["compare"]["optimizer"]["mismatch"] == [] and row["compare"]["progress"]["step"][0] > 0
    real = bt.load_checkpoint

    def broken(path, net, ema, opt, scaler):
        state = real(path, net, ema, opt, scaler)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.5)
        opt.state.clear()
        return state

    with monkeypatch.context() as m:
        m.setattr(bt, "load_checkpoint", broken)
        row = st._sc_gpu4_one(device, tmp_path / "mal", "wasb")
    assert row["ok"] is False and row["compare"]["model"]["ok"] is False and row["compare"]["optimizer"]["ok"] is False
    # una reanudación que empieza de cero o ignora `mid` llega, por determinista, al mismo estado final que la seguida:
    # sólo la delata de qué fichero cargó cada tramo
    for name, spoil, loaded in (("de_cero", _fresh, [None, None]),
                                ("sin_mid", _ignore_mid, ["ckpt.safetensors", "ckpt.safetensors"])):
        with monkeypatch.context() as m:
            m.setattr(bt, "resume_source", spoil(bt.resume_source))
            row = st._sc_gpu4_one(device, tmp_path / name, "wasb")
        assert row["compare"]["ok"] is True and row["max_abs_diff"] == 0.0, (name, row)
        assert row["resumed_from"] == loaded and row["ok"] is False, name


def test_sc_gpu3_recorre_los_cuatro_modelos_pequenos(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    res = st.sc_gpu3(torch.device("cpu"), tmp_path)
    assert [r["model"] for r in res["rows"]] == [st.SMALL[k].name for k in st.GPU4_KINDS]
    assert res["ok"] is True, res


def test_overfit_row_real_con_pocos_pasos(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    monkeypatch.setattr(st, "DIAGNOSE_STEPS", 2)
    monkeypatch.setitem(st.SMALL, "wasb", Spec("wasb@48x80", "wasb", 48, 80))  # un cuarto de los píxeles
    seen: list[bool] = []
    real = st._predict

    def spy(*a, **kw):
        seen.append(kw.get("bn_train", False))
        return real(*a, **kw)

    monkeypatch.setattr(st, "_predict", spy)
    read, frames = bp.Cache.read, {}  # cada JPEG se decodifica una vez: mismas imágenes, mucho menos tiempo

    def read_once(self, i):
        if i not in frames:
            frames[i] = read(self, i)
        return frames[i]

    monkeypatch.setattr(bp.Cache, "read", read_once)
    torch.manual_seed(0)
    row = st._overfit_row(torch.device("cpu"), tmp_path, "wasb@288x512", 2, True, False, lambda *_a: None)
    # SC-V5 (T-292): versión de la prueba, clip v2 en su carpeta, ventanas también en el diagnóstico y tasa en `history`
    assert row["test_version"] == "SC-GPU2/v2" and (tmp_path / "b03" / "cache" / "Ov_2" / "index.json").is_file()
    assert len(row["diagnose"]["windows"]) == 64 == len({w[0] for w in row["diagnose"]["windows"]})
    assert all(len(w) == 6 for w in row["diagnose"]["windows"])
    for run in (row, row["diagnose"]):  # con 2 pasos y calentamiento de 20: 2e-3 · 2/20 · coseno del paso 1 de 2
        assert len(run["history"][-1]) == 6 and run["history"][-1][5] == pytest.approx(2e-3 * 0.1 * 0.5)
    assert row["spec"] == st.SMALL["wasb"].name and row["steps"] == 2 and row["ok"] is False
    assert "measures_error" not in row, row.get("measures_error")
    assert seen == [False, True, False]  # la tirada que cuenta, BatchNorm en entrenamiento y la de diagnóstico
    for key in ("f1_8px", "f1_15px", "n_pred", "f1_4px_bn_train", "err_t_px", "offset_windows", "closer_prev"):
        assert key in row, key
    assert row["n_windows"] == 64 == len(row["windows"]) and row["f1_4px_ideal"] is not None
    assert set(row["history"][-1][4]) == {"n_pred", "median_px", "p90_px"}
    assert row["diagnose"]["counts"] is False and row["diagnose"]["steps"] == 2, row["diagnose"]
    assert row["cause"] == b03.overfit_verdict(row)
