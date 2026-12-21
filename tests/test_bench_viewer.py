"""Visor de benchmark (T-273): clasificación, identidad con `ball_counts`, alineamiento, entradas, salida y determinismo."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from bench_viewer_scenarios import FPS, degrade_ball, sim_gt

from padel.bench import ball as ballm
from padel.bench import viewer
from padel.detections_io import DetectionsHeader, read_detections, write_detections
from padel.types import BallDetection, FrameDetections

TAUS = (4.0, 8.0, 15.0)
SRC = {"gt": {"format": "detections", "name": "gt.jsonl", "sha256": "0" * 64},
       "pred": {"format": "detections", "name": "pred.jsonl", "sha256": "1" * 64}}


def write_inputs(base: Path, seed: int = 1) -> tuple[Path, Path]:
    base.mkdir(parents=True, exist_ok=True)
    h, gt = sim_gt(seed)
    write_detections(base / "gt.jsonl", h, gt)
    write_detections(base / "pred.jsonl", h, degrade_ball(gt, 720))
    return base / "gt.jsonl", base / "pred.jsonl"


def run_main(gt, pred, out, *extra) -> int:
    return viewer.main(["--gt", str(gt), "--pred", str(pred), "--out", str(out), *extra])


def ball_lists(gt_frames, pred_frames):
    pm = {f.frame: f for f in pred_frames}
    g = [(f.ball.u, f.ball.v) if f.ball else None for f in gt_frames]
    p = [(pm[f.frame].ball.u, pm[f.frame].ball.v) if f.frame in pm and pm[f.frame].ball else None
         for f in gt_frames]
    return g, p


@pytest.fixture(params=[1, 2, 3])
def sc1(request, tmp_path):
    gt, pred = write_inputs(tmp_path / "in", request.param)
    out = tmp_path / "out" / "v.json"
    assert run_main(gt, pred, out) == 0
    doc = json.loads(out.read_text())
    _, g = read_detections(gt)
    _, p = read_detections(pred)
    return doc, g, p


def test_sc1_identidad_con_ball_counts(sc1):
    doc, g, p = sc1
    gl, pl = ball_lists(g, p)
    assert doc["taus_px"] == list(TAUS) and doc["default_tau_px"] == 8.0
    for tau in TAUS:
        key = f"{tau:g}"
        c = ballm.ball_counts(gl, pl, 720, tau)
        kinds = [f["kind"] for f in doc["failures"][key]]
        n = {k: kinds.count(k) for k in viewer.FAILURE_KINDS}
        assert n["missed"] + n["large_error"] == c.fn.sum()
        assert n["false_positive"] + n["large_error"] == c.fp.sum()
        assert all(v >= 1 for v in n.values()), (tau, n)
        assert {f["frame"] for f in doc["failures"][key]} == {g[k].frame for k in range(len(g))
                                                              if c.fn[k] or c.fp[k]}
        # clase de CADA fotograma contra tp/fp/fn de ball_counts y la presencia de GT y de predicción
        expect = []
        for k in range(len(g)):
            if c.tp[k]:
                expect.append("tp")
            elif gl[k] is not None and pl[k] is not None:
                expect.append("large_error")
            elif gl[k] is not None:
                expect.append("missed")
            elif pl[k] is not None:
                expect.append("false_positive")
            else:
                expect.append("tn")
            assert (expect[-1] in ("missed", "large_error")) == bool(c.fn[k])
            assert (expect[-1] in ("false_positive", "large_error")) == bool(c.fp[k])
        assert doc["frames"]["frame"] == [f.frame for f in g]
        assert doc["classes"][key] == expect
        cn = doc["counts"][key]
        assert cn == {"tp": int(c.tp.sum()), "fn": int(c.fn.sum()), "fp": int(c.fp.sum()), **n}


def test_sc1b_entradas_de_la_lista(sc1):
    doc, g, p = sc1
    gl, pl = ball_lists(g, p)
    _, _, d = ballm.ball_distances(gl, pl, 720)
    by_frame = {f.frame: k for k, f in enumerate(g)}
    for tau in TAUS:
        fails = doc["failures"][f"{tau:g}"]
        assert [f["frame"] for f in fails] == sorted(f["frame"] for f in fails)
        for f in fails:
            assert f["t_s"] == f["frame"] / doc["fps"] == f["frame"] / FPS
            if f["kind"] == "large_error":
                dd = d[by_frame[f["frame"]]]
                assert dd > tau and abs(f["d_px"] - dd) <= 0.0005
            else:
                assert f["d_px"] is None


def test_sc4_classify_regla_y_normalizacion():
    c8, d8 = viewer.classify([(640, 360)], [(648, 360)], 1080, 8.0)
    assert c8 == ["tp"] and d8[0] == 8.0  # d == τ no es fallo
    c4, _ = viewer.classify([(640, 360)], [(648, 360)], 1080, 4.0)
    assert c4 == ["large_error"]
    c, d = viewer.classify([(640, 360)], [(646, 360)], 720, 8.0)
    assert d[0] == 9.0 and c == ["large_error"]
    assert viewer.classify([(640, 360)], [(646, 360)], 720, 15.0)[0] == ["tp"]
    codes, _ = viewer.classify([(1, 1), (1, 1), None, None], [None, (2, 2), (2, 2), None], 1080, 8.0)
    assert codes == ["missed", "tp", "false_positive", "tn"]


def _gt_pred(seed=1):
    h, gt = sim_gt(seed)
    return h, gt, degrade_ball(gt, 720)


def build_doc(h, gt, pred, **kw):
    return viewer.build(viewer.GtData.from_detections(h, gt), h, pred, sources=SRC, **kw)


def test_sc5_alineamiento():
    h, gt, pred = _gt_pred()
    with_ball = [f.frame for f in gt if f.ball is not None]
    gone = with_ball[5]
    last = gt[-1].frame
    pred2 = [f for f in pred if f.frame != gone]
    pred2 += [FrameDetections(last + 1, 0.0, [], BallDetection(10, 10, 0.9)),
              FrameDetections(last + 2, 0.0, [], None)]
    doc = build_doc(h, gt, pred2)
    fr = doc["frames"]
    i = fr["frame"].index(gone)
    assert doc["classes"]["8"][i] == "missed" and fr["pred"][i] is None
    assert doc["not_evaluated"]["pred_without_gt"] == 2
    for f in (last + 1, last + 2):
        j = fr["frame"].index(f)
        assert fr["gt_state"][j] == "absent" and doc["classes"]["8"][j] == "not_evaluated"
    assert last + 1 not in {x["frame"] for x in doc["failures"]["8"]}  # no evaluado: no está en la lista
    # desplazamiento
    d2 = build_doc(h, gt, pred2, gt_offset=100, pred_offset=100)
    assert d2["frames"]["frame"] == [k + 100 for k in fr["frame"]]
    assert [{**f, "frame": f["frame"] - 100, "t_s": None} for f in d2["failures"]["8"]] == \
        [{**f, "t_s": None} for f in doc["failures"]["8"]]
    assert d2["offsets"] == {"gt": 100, "pred": 100}
    # rango: deja fuera los 5 primeros fotogramas
    d3 = build_doc(h, gt, pred2, frame_range=(5, last + 3))
    assert d3["not_evaluated"]["outside_range"] == 5
    assert min(d3["frames"]["frame"]) == 5 and all(f["frame"] >= 5 for f in d3["failures"]["8"])
    assert d3["range"] == [5, last + 3]


def test_sc5_estados_no_evaluados_y_cajas():
    h, gt, pred = _gt_pred()
    doc = build_doc(h, gt, pred)
    fr = doc["frames"]
    assert all(len(b) == 4 for b in fr["gt_boxes"]) and all(len(b) == 4 for b in fr["pred_boxes"])
    # la predicción lleva las cajas de la GT desplazadas 3 px en x
    assert fr["pred_boxes"][0][0][0] == pytest.approx(fr["gt_boxes"][0][0][0] + 3, abs=1e-3)
    assert set(fr["gt_state"]) <= {"point", "empty"}


def test_sc7_json_sin_pixeles_ni_rutas(tmp_path):
    gt, pred = write_inputs(tmp_path / "in")
    out = tmp_path / "out" / "v.json"
    assert run_main(gt, pred, out) == 0
    raw = out.read_bytes()
    assert str(tmp_path).encode() not in raw
    doc = json.loads(raw)
    viewer.validate_viewer(doc)
    bad = json.loads(raw)
    bad["thumb"] = "x"
    with pytest.raises(ValueError, match="claves"):
        viewer.validate_viewer(bad)
    bad = json.loads(raw)
    bad["sources"]["gt"]["thumb"] = "x"
    with pytest.raises(ValueError):
        viewer.validate_viewer(bad)
    names = {doc["sources"][w][k] for w in ("gt", "pred") for k in ("name", "sha256")}
    closed = {viewer.SCHEMA, *viewer.GT_FORMATS, *viewer.GT_STATES, *viewer.CODES, *viewer.FAILURE_KINDS} | names

    def walk(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from walk(x)
        elif isinstance(v, list):
            for x in v:
                yield from walk(x)

    strings = set(walk(doc))
    assert strings <= closed
    assert all(len(s) <= 128 and "data:" not in s for s in strings)
    # un nombre con `data:` o demasiado largo no cabe
    bad = json.loads(raw)
    bad["sources"]["gt"]["name"] = "data:image/png;base64,AAAA"
    with pytest.raises(ValueError):
        viewer.validate_viewer(bad)
    bad = json.loads(raw)
    bad["frames"]["d_px"] = bad["frames"]["d_px"][:-1]
    with pytest.raises(ValueError, match="longitud"):
        viewer.validate_viewer(bad)


def test_sc9_determinismo(tmp_path):
    gt, pred = write_inputs(tmp_path / "a")
    gt2, pred2 = write_inputs(tmp_path / "otra" / "carpeta")
    o1, o2 = tmp_path / "o1.json", tmp_path / "o2.json"
    assert run_main(gt, pred, o1) == 0 and run_main(gt2, pred2, o2) == 0
    assert o1.read_bytes() == o2.read_bytes()


# ------------------------------------------------------------------ SC6: entradas incoherentes


def _hdr(fps=FPS, size=(1280, 720)):
    return DetectionsHeader(fps, size)


def _fr(frame, ball=(10.0, 10.0)):
    return FrameDetections(frame, frame / FPS, [], BallDetection(*ball, 1.0) if ball else None)


def test_sc6_coherencia_a_nivel_de_funcion():
    gt = viewer.GtData.from_detections(_hdr(), [_fr(0), _fr(1)])
    with pytest.raises(ValueError, match="fps"):
        viewer.build(gt, _hdr(fps=25.0), [_fr(0)], sources=SRC)
    with pytest.raises(ValueError, match="image_size"):
        viewer.build(gt, _hdr(size=(640, 360)), [_fr(0)], sources=SRC)
    with pytest.raises(ValueError, match="< 0"):
        viewer.build(gt, _hdr(), [_fr(0)], sources=SRC, gt_offset=-1)
    with pytest.raises(ValueError, match="default-tau"):
        viewer.build(gt, _hdr(), [_fr(0)], sources=SRC, default_tau=7.0)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="τ"):
            viewer.build(gt, _hdr(), [_fr(0)], sources=SRC, taus=(4.0, bad), default_tau=4.0)
    with pytest.raises(ValueError, match="vacío"):
        viewer.parse_range("5:5")
    with pytest.raises(ValueError):
        viewer.parse_range("a:b")
    assert viewer.parse_range("0:21473") == (0, 21473)


@pytest.mark.parametrize("case", ["fps", "size", "nan", "offset", "range", "default_tau", "tau"])
def test_sc6_main_codigo_2_sin_escribir(tmp_path, capsys, case):
    gt, pred = write_inputs(tmp_path / "in")
    out = tmp_path / "out" / "v.json"
    extra: list[str] = []
    cause = ""
    if case == "fps":
        write_detections(pred, _hdr(fps=25.0), [_fr(0)])
        cause = "fps"
    elif case == "size":
        write_detections(pred, _hdr(size=(640, 360)), [_fr(0)])
        cause = "image_size"
    elif case == "nan":
        write_detections(pred, _hdr(), [_fr(0, ball=(float("nan"), 3.0))])
        cause = "ball.u"
    elif case == "offset":
        extra, cause = ["--gt-offset", "-1"], "< 0"
    elif case == "range":
        extra, cause = ["--range", "9:9"], "vacío"
    elif case == "default_tau":
        extra, cause = ["--default-tau", "7"], "default-tau"
    else:
        extra, cause = ["--tau", "0", "--default-tau", "0"], "τ"
    assert run_main(gt, pred, out, *extra) == 2
    assert cause in capsys.readouterr().err
    assert not out.exists() and not out.parent.exists()


# ---------------------------------------------------------------------- SC8: salida fuera del árbol


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(k, raising=False)
    r = tmp_path / "repo"
    (r / "src").mkdir(parents=True)
    (r / ".gitignore").write_text("runs/\n")
    git(r, "init", "-q")
    (r / "runs").mkdir()
    (r / "runs" / "tracked.json").write_text("{}")
    git(r, "add", "-f", "runs/tracked.json")
    return r


def test_sc8_salida_fuera_del_arbol_versionado(tmp_path, repo, monkeypatch, capsys):
    gt, pred = write_inputs(tmp_path / "in")
    # dentro del repo y no ignorada: rechazo y nada escrito
    out = repo / "src" / "v.json"
    assert run_main(gt, pred, out) == 2 and not out.exists()
    # ignorada: se escribe
    ok = repo / "runs" / "viewer" / "v.json"
    assert run_main(gt, pred, ok) == 0 and ok.exists()
    # fuera de todo repo
    free = tmp_path / "libre" / "v.json"
    assert run_main(gt, pred, free) == 0 and free.exists()
    # enlace simbólico desde fuera hacia una ruta no ignorada del repo
    link = tmp_path / "enlace"
    link.symlink_to(repo / "src", target_is_directory=True)
    assert run_main(gt, pred, link / "v.json") == 2 and not (repo / "src" / "v.json").exists()
    # fichero seguido por git aunque case con el patrón ignorado
    before = (repo / "runs" / "tracked.json").read_text()
    assert run_main(gt, pred, repo / "runs" / "tracked.json") == 2
    assert (repo / "runs" / "tracked.json").read_text() == before
    # bajo .git
    assert run_main(gt, pred, repo / ".git" / "v.json") == 2 and not (repo / ".git" / "v.json").exists()
    capsys.readouterr()
    # sin git en el PATH
    monkeypatch.setenv("PATH", str(tmp_path / "no-existe"))
    assert run_main(gt, pred, tmp_path / "otro" / "v.json") == 2
    assert "sin git" in capsys.readouterr().err
    assert not (tmp_path / "otro").exists()


def test_escritura_atomica_sin_temporales(tmp_path, monkeypatch):
    monkeypatch.delenv("GIT_DIR", raising=False)
    gt, pred = write_inputs(tmp_path / "in")
    out = tmp_path / "salida" / "v.json"
    assert run_main(gt, pred, out) == 0
    assert sorted(p.name for p in out.parent.iterdir()) == ["v.json"]
    assert os.access(out, os.R_OK)
    assert np.isfinite(json.loads(out.read_text())["fps"])


# ------------------------------------------------------------------ ronda de revisión


@pytest.mark.parametrize(("height", "pred_u", "tau"), [(1080, 648.0, 8.0), (720, 646.0, 9.0)])
def test_d_igual_a_tau_es_acierto_como_ball_counts(height, pred_u, tau):
    """`d == τ` exacto tras normalizar a 1080p: acierto en el visor y en `ball_counts`; con τ menor, error grande."""
    h = DetectionsHeader(FPS, (1280, height))
    gt = [_fr(0, ball=(640.0, 360.0))]
    pred = [_fr(0, ball=(pred_u, 360.0))]
    gl, pl = ball_lists(gt, pred)
    for t, want in ((tau, "tp"), (tau - 1.0, "large_error")):
        doc = viewer.build(viewer.GtData.from_detections(h, gt), h, pred, sources=SRC, taus=(t, 15.0), default_tau=t)
        c = ballm.ball_counts(gl, pl, height, t)
        assert doc["classes"][f"{t:g}"] == [want]
        assert (want == "tp") == bool(c.tp[0]) and doc["counts"][f"{t:g}"]["fn"] == int(c.fn[0])
        assert doc["counts"][f"{t:g}"]["fp"] == int(c.fp[0])


def test_tau_no_representable_se_rechaza(tmp_path, capsys):
    gt, pred = write_inputs(tmp_path / "in")
    for bad in ("8.1234567", "1234567"):
        out = tmp_path / "o" / "v.json"
        assert run_main(gt, pred, out, "--tau", bad, "--default-tau", bad) == 2
        assert "cifras significativas" in capsys.readouterr().err
        assert not out.exists()
    doc = json.loads((write_ok(tmp_path, gt, pred)).read_text())
    doc["taus_px"] = [8.1234567]
    doc["default_tau_px"] = 8.1234567
    with pytest.raises(ValueError, match="cifras"):
        viewer.validate_viewer(doc)


def write_ok(tmp_path, gt, pred) -> Path:
    out = tmp_path / "ok" / "v.json"
    assert run_main(gt, pred, out) == 0
    return out


def test_fotograma_repetido_se_rechaza():
    h = _hdr()
    with pytest.raises(ValueError, match="repite"):
        viewer.GtData.from_detections(h, [_fr(3), _fr(3)])
    gt = viewer.GtData.from_detections(h, [_fr(3)])
    with pytest.raises(ValueError, match="repite"):
        viewer.build(gt, h, [_fr(3), _fr(3)], sources=SRC)


def test_git_ignora_el_entorno_que_fija_el_repo(tmp_path, repo, monkeypatch):
    """GIT_DIR apuntando a otro repo no cambia el veredicto sobre la ruta de salida."""
    other = tmp_path / "otro-repo"
    other.mkdir()
    git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    with pytest.raises(viewer.OutputRejected):
        viewer.check_output_path(repo / "src" / "v.json")  # dentro de `repo`, no ignorada
    assert viewer.check_output_path(repo / "runs" / "x" / "v.json").name == "v.json"
    assert viewer.check_output_path(tmp_path / "libre" / "v.json").name == "v.json"
