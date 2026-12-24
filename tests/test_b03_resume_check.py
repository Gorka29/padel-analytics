"""T-292 (g): `compare_candidates` (SC-V9, sin torch) y `padel bench b03 check-resume` con una red diminuta en CPU
(SC-V10)."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from padel import cli
from padel.bench import b03_result
from padel.detection import ball_loop, ball_models, ball_train, st_io
from padel.detection import ball_predict as bp
from padel.detection import ball_resume_check as rc
from padel.detection.ball_models import Spec

HEAD = {"clip": "M"}
BASE = {0: [(10.0, 20.0, 0.9)], 1: [], 2: None, 3: [(1.0, 2.0, 0.5), (3.0, 4.0, 0.4)]}


def _bytes(cands: dict, extra_lines: tuple[dict, ...] = ()) -> bytes:
    data = b03_result.dump_candidates(HEAD, cands)
    if not extra_lines:
        return data
    text = gzip.decompress(data).decode() + "".join(json.dumps(x) + "\n" for x in extra_lines)
    return gzip.compress(text.encode(), mtime=0)


def _with(frame: int, value) -> dict:
    return {**BASE, frame: value}


def test_sc_v9_iguales():
    res = b03_result.compare_candidates(_bytes(BASE), _bytes(BASE), 4)
    assert res["ok"] is True and res["max_abs_diff"] == {"u": 0.0, "v": 0.0, "score": 0.0}
    assert all(res[k] == 0 for k in ("repeated", "missing", "extra", "null_mismatch", "count_mismatch", "nonfinite",
                                     "over_tol"))


@pytest.mark.parametrize("component", [0, 1, 2])
@pytest.mark.parametrize(("delta", "ok"), [(0.0010, True), (0.0011, False)])
def test_sc_v9_la_tolerancia_es_1e_3_en_cada_componente(component, delta, ok):
    cand = [10.0, 20.0, 0.9]
    cand[component] += delta
    res = b03_result.compare_candidates(_bytes(BASE), _bytes(_with(0, [tuple(cand)])), 4)
    name = ("u", "v", "score")[component]
    assert res["ok"] is ok and res["over_tol"] == (0 if ok else 1)
    assert res["max_abs_diff"][name] == pytest.approx(delta)


@pytest.mark.parametrize(("other", "n", "key", "count"), [
    (_bytes(BASE, ({"frame": 0, "c": [[10.0, 20.0, 0.9]]},)), 4, "repeated", 1),
    (_bytes({k: v for k, v in BASE.items() if k != 1}), 4, "missing", 1),
    (_bytes({**BASE, 4: []}), 4, "extra", 1),
    (_bytes(_with(2, [])), 4, "null_mismatch", 1),
    (_bytes(_with(0, [(10.0, 20.0, 0.9), (1.0, 1.0, 0.1)])), 4, "count_mismatch", 1),
    (_bytes(_with(3, [(1.0, 2.0, math.nan), (3.0, 4.0, 0.4)])), 4, "nonfinite", 1),
    (_bytes(_with(0, [(math.inf, 20.0, 0.9)])), 4, "nonfinite", 1),
], ids=["repetido", "ausente", "sobrante", "nulo_o_vacio", "un_candidato_mas", "nan", "infinito"])
def test_sc_v9_cada_diferencia_se_cuenta_y_no_pasa(other, n, key, count):
    res = b03_result.compare_candidates(_bytes(BASE), other, n)
    assert res["ok"] is False and res[key] == count, res
    json.dumps(res, allow_nan=False)


def test_sc_v9_dos_ficheros_vacios_o_un_esquema_ajeno_no_pasan():
    assert b03_result.compare_candidates(_bytes({}), _bytes({}), 3)["missing"] == 6
    with pytest.raises(ValueError, match="schema"):
        b03_result.compare_candidates(gzip.compress(b'{"schema": "otro"}\n'), _bytes(BASE), 4)


# --- SC-V10: la orden ----------------------------------------------------------------------------------------------
N = 35
SPEC = Spec("wasb@48x80", "wasb", 48, 80)


def _setup(tmp_path: Path, weights: dict[str, np.ndarray]) -> dict:
    """Caché de `N` fotogramas con una mancha blanca móvil, GT, gt_check y pesos `st_io` de semilla 0 con su ficha."""
    cv2 = pytest.importorskip("cv2")
    data = tmp_path / "data"
    cache = data / "b03" / "cache" / "M"
    (cache / "frames").mkdir(parents=True)
    for i in range(N):
        img = np.full((90, 160, 3), 60, np.uint8)
        x, y = 8 + i * 4, 20 + (i * 3) % 50
        img[y - 2 : y + 3, x - 2 : x + 3] = 250
        cv2.imwrite(str(cache / "frames" / f"{i:06d}.jpg"), img)
    (cache / "index.json").write_text(json.dumps({"n_frames": N, "cuts": [], "src_size": [1920, 1080],
                                                  "video_sha256": "b" * 64}))
    gt = tmp_path / "M_ball.json"
    gt.write_text(json.dumps({"images": [{"id": 1, "file_name": "M_000000.jpg", "width": 1920, "height": 1080}],
                              "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 10, 10]}],
                              "categories": [{"id": 1, "name": "Ball"}]}))
    gtc = tmp_path / "gtc.json"
    gtc.write_text(json.dumps({"passed": True, "video_sha256": "b" * 64,
                               "gt_sha256": hashlib.sha256(gt.read_bytes()).hexdigest()}))
    mdir = ball_train.model_dir(data, "FM", SPEC, 0)
    st_io.export_weights(mdir / ball_train.WEIGHTS, weights, name=SPEC.name, training_commit="test")
    out = tmp_path / "out"
    argv = ["bench", "b03", "check-resume", "--model", "wasb@288x512", "--fold", "FM", "--seed", "0", "--clip", "M",
            "--gt", str(gt), "--gt-check", str(gtc), "--data", str(data), "--out", str(out)]
    return {"argv": argv, "data": data, "mdir": mdir, "out": out}


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def _small(monkeypatch, *, min_with: int = 20) -> None:
    monkeypatch.setattr(ball_train, "get_spec", lambda _name: SPEC)
    monkeypatch.setattr(rc, "CUTS", (10, 20))
    monkeypatch.setattr(rc, "CHUNK", 10)
    monkeypatch.setattr(rc, "MIN_WITH_CANDIDATES", min_with)


def _conv_weights(bias: float) -> dict[str, np.ndarray]:
    w = np.zeros((3, 9, 1, 1), np.float32)
    w[:, 3:6] = 8.0  # el canal t de salida es el brillo del fotograma t: la mancha da un candidato
    return {"weight": w, "bias": np.full(3, bias, np.float32)}


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    """Red `Conv2d` diminuta y los cinco procesos ejecutados en este (así se pueden estropear)."""
    torch = pytest.importorskip("torch")
    _small(monkeypatch)
    monkeypatch.setattr(ball_models, "build_net", lambda _s: torch.nn.Conv2d(9, 3, 1))
    monkeypatch.setattr(rc, "_spawn", rc._pass_task)
    return _setup(tmp_path, _conv_weights(-18.0))


def _check(env: dict, code: int) -> dict:
    before = _snapshot(env["mdir"])
    assert cli.main(env["argv"]) == code
    assert _snapshot(env["mdir"]) == before  # la carpeta del modelo, igual byte a byte
    assert sorted(p.name for p in (env["data"] / "b03").iterdir()) == ["FM", "cache"]  # sin temporal
    assert [p.name for p in env["out"].iterdir()] == ["resume_check.json"]
    return json.loads((env["out"] / "resume_check.json").read_text(encoding="utf-8"))


def test_sc_v10_cortada_en_tres_procesos_da_lo_mismo_y_el_tercero_solo_infiere_lo_que_falta(tiny):
    doc = _check(tiny, 0)
    assert doc["ok"] is True and doc["resumed"] is True
    assert [(p["name"], p["status"], p["loaded"], p["inferred"]) for p in doc["passes"]] == [
        ("seq1", "complete", 0, N), ("seq2", "complete", 0, N), ("cut1", "partial", 0, 10),
        ("cut2", "partial", 10, 10), ("cut3", "complete", 20, N - 20)]
    assert doc["compare"]["cut"]["ok"] is True and doc["compare"]["repeat"]["ok"] is True
    assert doc["n_frames"] == N and doc["cuts"] == [10, 20] and doc["with_candidates"] >= 20
    assert doc["environment"]["device"] == "cpu" and doc["environment"]["torch"]
    for key in ("weights_sha256", "code_sha256", "cache_sha256"):
        assert len(doc[key]) == 64, key
    assert "frame" not in json.dumps(doc["passes"]) and "\"c\":" not in json.dumps(doc)  # ni un candidato


def test_sc_v10_candidatos_estropeados_tras_reanudar_dan_1(tiny, monkeypatch):
    real = bp.timed_pass

    def shifted(*a, **kw):
        cands, lat = real(*a, **kw)
        return {f: None if c is None else [(u + 1.0, v, s) for u, v, s in c] for f, c in cands.items()}, lat

    def spawn(task):
        with monkeypatch.context() as m:
            if task["name"] in ("cut2", "cut3"):
                m.setattr(bp, "timed_pass", shifted)
            return rc._pass_task(task)

    monkeypatch.setattr(rc, "_spawn", spawn)
    doc = _check(tiny, 1)
    assert doc["ok"] is False and doc["resumed"] is True
    assert doc["compare"]["cut"]["over_tol"] > 0 and doc["compare"]["repeat"]["ok"] is True


def test_sc_v10_sin_candidatos_da_1(tiny, monkeypatch):
    (tiny["mdir"] / ball_train.WEIGHTS).unlink()
    st_io.export_weights(tiny["mdir"] / ball_train.WEIGHTS, _conv_weights(-100.0), name=SPEC.name, training_commit="t")
    doc = _check(tiny, 1)
    assert doc["with_candidates"] == 0 and doc["compare"]["cut"]["ok"] is True and doc["ok"] is False


def test_sc_v10_si_la_reanudacion_empieza_de_cero_no_pasa(tiny, monkeypatch):
    """Otro entorno en un tramo: `load_part` descarta el `.part`, la pasada sale igual que la seguida y aun así no vale."""
    real = bp.part_environment

    def spawn(task):
        with monkeypatch.context() as m:
            if task["name"] == "cut2":
                m.setattr(bp, "part_environment", lambda d: {**real(d), "cuda": "otra"})
            return rc._pass_task(task)

    monkeypatch.setattr(rc, "_spawn", spawn)
    doc = _check(tiny, 1)
    assert doc["resumed"] is False and doc["ok"] is False


def test_sc_v10_un_proceso_que_falla_da_1_y_borra_la_carpeta_temporal(tiny, monkeypatch):
    def spawn(task):
        if task["name"] == "cut2":
            raise RuntimeError("sin memoria")
        return rc._pass_task(task)

    monkeypatch.setattr(rc, "_spawn", spawn)
    doc = _check(tiny, 1)
    assert doc["ok"] is False and doc["error"] == "RuntimeError: sin memoria"
    assert [p["name"] for p in doc["passes"]] == ["seq1", "seq2", "cut1"]


def test_sc_v10_con_procesos_de_verdad(tmp_path, monkeypatch):
    """Cinco procesos `spawn` con la red real pequeña: la tarea viaja entera al hijo."""
    pytest.importorskip("torch")
    _small(monkeypatch, min_with=0)
    import torch

    torch.manual_seed(1)
    env = _setup(tmp_path, bp.state_to_numpy(ball_models.build_net(SPEC)))
    doc = _check(env, 0)
    assert [p["loaded"] for p in doc["passes"]] == [0, 0, 0, 10, 20]
    assert doc["compare"]["cut"]["ok"] is True, doc["compare"]


def test_el_corte_y_el_minimo_de_la_orden_son_los_del_diseno():
    assert rc.CUTS == (300, 27_000) and rc.MIN_WITH_CANDIDATES == 10_000 and rc.CHUNK == ball_loop.CHUNK
