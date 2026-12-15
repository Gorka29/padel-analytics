"""T-132: B-02 sobre PT100 con datos sintéticos (SC14, SC18-SC22): zona ignorada, extremo a extremo, `b_y`, tracker
externo, venv ausente y determinismo. Sin red ni datos reales."""

from __future__ import annotations

import functools
import importlib.util
import inspect
import itertools
import json
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from player_scenarios import add_ankle_noise, detections, times, wander
from pt100_synth import write_clip
from test_tracking_appearance_failures import _f3b_scenario

from padel.bench import b02, pt100, simdet, tracking
from padel.bench import env as envm
from padel.bench import gt_identity as gi
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.court import CourtCalibration
from padel.detections_io import DetectionsHeader, read_detections, write_detections
from padel.sim import Camera
from padel.tracking.players import PlayerTracker, ground_position
from padel.types import PLAYER_IDS, FrameDetections, PlayerDetection

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


script = _load("pt100_b02")
bt = _load("trackers_bytetrack")
PROBES = envm.EnvProbes(gpu=lambda: None, runtime=dict,
                        deps=lambda repo: {"source": "test", "sha256": "0" * 64})
GIT = {"sha": "a" * 40, "dirty": False}


# --------------------------------------------------------------------------------------------------- SC14


def _fake_clip(rows):
    """rows: por fotograma, lista de (x_pt, y_pt, etiqueta). Cajas y keypoints irrelevantes."""
    frames, labels, k = {}, {}, 0
    for f, pts in enumerate(rows):
        frames[f], labels[f] = [], {}
        for x, y, lab in pts:
            k += 1
            frames[f].append(pt100.Player(k, np.array([x, y], float), np.array([0.0, 0, 10, 20]), np.zeros((17, 3))))
            labels[f][k] = lab
    clip = pt100.Pt100Clip("fake", frames, 0, len(rows) - 1, np.eye(3), (0.0, 10.0, 0.0, 20.0), (1920, 1080), {})
    return clip, gi.GTIdentity("truth", 0, labels, [])


def test_sc14_zona_ignorada_conteos_exactos():
    base = [(2.0, 3.0, 0), (7.0, 4.0, 1), (3.0, 16.0, 2), (8.0, 15.0, 3)]
    f0 = [*base[:3], (-1.0, 15.0, 3)]  # el cuarto, etiquetado, está fuera de `extent`
    clip, ident = _fake_clip([f0, base, base])
    ours = {f: pt100.to_ours(np.array([p.loc for p in clip.frames[f]]), 20.0) for f in range(3)}
    ids = {f: np.array([100 + ident.labels[f][p.ann_id] for p in clip.frames[f]]) for f in range(3)}
    xy = {f: ours[f].copy() for f in range(3)}
    # f0: la predicción del cuarto está sobre su GT fuera de extent (emparejada: se quita con ella)
    # f1: una predicción SIN pareja fuera de extent (x = −2)
    ids[1], xy[1] = np.append(ids[1], 777), np.vstack([xy[1], [-2.0, 10.0]])
    # f2: una predicción SIN pareja dentro de extent
    ids[2], xy[2] = np.append(ids[2], 888), np.vstack([xy[2], [5.0, 10.0]])
    seq = b02.build_sequence(clip, ident, b02.Pred(ids, xy, {}), 20.0)
    m = tracking.clear(tracking.from_points(seq.frames, 0.5))
    assert (m["CLR_TP"], m["CLR_FP"], m["CLR_FN"]) == (11.0, 1.0, 0.0)  # 3 + 4 + 4 TP; sólo f2 da un FP
    assert seq.ignored_gt == 1 and seq.ignored_pred == 2 and len(seq.errors) == 11
    out = b02.outside_extent_counts(clip)
    assert (out["gt_positions"], out["outside_extent"]) == (12, 1) and out["fraction_outside"] == 1 / 12


def test_sc14_gt_sin_etiqueta_es_zona_ignorada():
    rows = [[(2.0, 3.0, 0), (7.0, 4.0, 1), (3.0, 16.0, 2), (8.0, 15.0, 3), (5.0, 10.0, -1)]]
    clip, ident = _fake_clip(rows)
    xy = pt100.to_ours(np.array([p.loc for p in clip.frames[0]]), 20.0)
    seq = b02.build_sequence(clip, ident, b02.Pred({0: np.arange(5)}, {0: xy}, {}), 20.0)
    m = tracking.clear(tracking.from_points(seq.frames, 0.5))
    assert (m["CLR_TP"], m["CLR_FP"], m["CLR_FN"]) == (4.0, 0.0, 0.0)  # el 5.º (sin etiqueta) y su predicción no cuentan


def test_discontinuidades_de_la_gt_y_idf1_por_tramos():
    """Un jugador se «teletransporta» a mitad de clip (corte de cámara): la identidad se parte en dos tramos. Con una
    biyección global el IDF1 baja; por tramos (cada uno con la suya) no."""
    rows = []
    for f in range(100):
        a = (2.0, 3.0) if f < 50 else (2.0, 12.0)  # el jugador 0 salta 9 m entre f = 49 y f = 50
        rows.append([(*a, 0), (7.0, 4.0, 1), (3.0, 16.0, 2), (8.0, 15.0, 3)])
    clip, ident = _fake_clip(rows)
    assert gi.discontinuities(clip) == [50]
    assert gi.report(clip, ident)["gt_discontinuities"] == 1
    ids, xy = {}, {}
    for f in range(100):
        ids[f] = np.array([100 if f < 50 else 200, 101, 102, 103])  # el tracker pone un id nuevo tras el salto
        xy[f] = pt100.to_ours(np.array([p.loc for p in clip.frames[f]]), 20.0)
    seq = b02.build_sequence(clip, ident, b02.Pred(ids, xy, {}), 20.0)
    overall = tracking.identity(tracking.from_points(seq.frames, 0.5))["IDF1"]
    seg = b02.segmented_idf1(seq, gi.discontinuities(clip), np.zeros(100, bool))
    assert overall == pytest.approx(2 * 350 / (2 * 350 + 50 + 50)) and seg["idf1"] == 1.0
    assert (seg["breaks"], seg["segments"]) == (1, 2)
    assert b02.classify_idsw(clip, ident, seq, 20.0)["discontinuidad_gt_1s"] == 1  # el IDSW se atribuye al corte
    assert gi.discontinuities(_fake_clip([rows[0], rows[1]])[0]) == []


BASE4 = [(2.0, 3.0), (7.0, 4.0), (3.0, 16.0), (8.0, 15.0)]


def _rows4(n, moves=None, empty=()):
    """Clip falso de `n` fotogramas con 4 jugadores en `BASE4`; `moves[f]` = {jugador: (x, y)} desde f en adelante."""
    rows, pos = [], list(BASE4)
    for f in range(n):
        for j, p in (moves or {}).get(f, {}).items():
            pos[j] = p
        rows.append([] if f in empty else [(*pos[j], j) for j in range(4)])
    return rows


def test_sc1_saltos_a_traves_de_huecos_y_cortes_salto():
    """T-240 (a): el salto se juzga contra el último fotograma CON jugadores; un hueco sin salto no parte."""
    moves = {50: {0: (2.0, 12.0)}, 73: {1: (7.0, 10.0)}}  # el 0 salta 9 m en 49→50; el 1 salta 6 m tras el hueco
    clip, _ = _fake_clip(_rows4(120, moves, empty={70, 71, 72, 90, 91}))
    assert gi.discontinuities(clip) == [50, 73]
    ident = gi.link(clip, "image", (20.0,))
    assert ident.breaks == [50, 73]
    salto = [c for c in ident.cuts if c.cause == "salto"]
    assert [c.frame for c in salto] == [50, 73] and all(len(c.labels) == 4 for c in salto)
    assert gi.CAUSES[-1] == "salto"
    rep = gi.report(clip, ident)
    assert (rep["gt_discontinuities"], rep["gt_discontinuities_consecutive"],
            rep["gt_discontinuities_across_gaps"]) == (2, 1, 1)
    assert rep["cuts_by_cause"]["salto"] == 2
    assert gi.segment_of(np.array([0, 49, 50, 72, 73, 119]), ident.breaks).tolist() == [0, 0, 1, 1, 2, 2]
    seg = rep["gt_segments"]
    assert (seg["n"], seg["min_len"], seg["lt_30f"]) == (3, 23, 1) and seg["median_len"] == 47


def _clip_by_tramos(n, jumps, perm=None):
    """Clip falso de `n` f con el jugador 0 saltando 9 m en cada `jumps`; `perm[(tramo)]` permuta las etiquetas GT."""
    moves = {f: {0: (2.0, 12.0 if k % 2 == 0 else 3.0)} for k, f in enumerate(jumps)}
    rows = _rows4(n, moves)
    cuts = [0, *jumps, n]
    for t, (a, b) in enumerate(itertools.pairwise(cuts)):
        if perm and t in perm:
            for f in range(a, b):
                rows[f] = [(x, y, perm[t][lab]) for x, y, lab in rows[f]]
    clip, ident = _fake_clip(rows)
    ident.breaks = gi.discontinuities(clip)
    assert ident.breaks == list(jumps)
    return clip, ident


def _pred(clip, pid):
    """Predicción perfecta en posición; `pid(f, j)` = id del j-ésimo jugador del fotograma f."""
    ids, xy = {}, {}
    for f in range(clip.lo, clip.hi + 1):
        pl = clip.frames[f]
        ids[f] = np.array([pid(f, j) for j in range(len(pl))])
        xy[f] = pt100.to_ours(np.array([p.loc for p in pl]), 20.0)
    return b02.Pred(ids, xy, {})


def _eval(clip, ident, pred, excl=None, n_boot=20):
    seq = b02.build_sequence(clip, ident, pred, 20.0)
    excl = np.zeros(len(seq.frames), bool) if excl is None else excl
    return seq, b02.evaluate(seq, clip.lo, clip.hi, excl, n_boot, ident.breaks)


def test_sc3_idf1_por_tramos_igual_a_segmented_idf1():
    clip, ident = _clip_by_tramos(600, (150, 300, 450))
    rng = np.random.default_rng(3)
    level = np.cumsum(rng.random((600, 4)) < 0.03, axis=0)  # los ids cambian solos, dentro y entre tramos
    drop = rng.random((600, 4)) < 0.05
    pred = _pred(clip, lambda f, j: 1000 * j + int(level[f, j]))
    for f in range(600):  # fallos de detección: quita la predicción
        keep = ~drop[f]
        pred.ids[f], pred.xy[f] = pred.ids[f][keep], pred.xy[f][keep]
    excl = np.zeros(600, bool)
    excl[100:140] = excl[290:320] = excl[440:445] = True
    seq, m = _eval(clip, ident, pred, excl)
    seg = b02.segmented_idf1(seq, ident.breaks, excl)
    assert 0.3 < seg["idf1"] < 0.99 and seg["segments"] == 4
    assert m["track_IDF1[tramos]"]["value"] == pytest.approx(seg["idf1"], abs=1e-12)
    assert m["track_IDF1[tramos,excl15]"]["value"] == pytest.approx(seg["idf1_excl15"], abs=1e-12)
    assert m["track_IDF1[tramos]"]["value"] != m["track_IDF1[tramos,excl15]"]["value"]
    assert m["track_IDF1[tramos]"]["value"] > m["track_IDF1"]["value"]  # por tramos no es peor que la global
    assert m["frames[tramos,excl15]"] == 600 - 40 - 30 - 5


def test_sc4_control_negativo_1_permutar_etiquetas_gt_por_tramo_no_cambia_la_metrica_por_tramos():
    jumps = (200, 400, 600)
    pid = lambda f, j: j  # tracker perfecto: mismos ids en todo el clip
    clip0, ident0 = _clip_by_tramos(800, jumps)
    perm = {1: {0: 1, 1: 0, 2: 3, 3: 2}, 3: {0: 3, 1: 2, 2: 1, 3: 0}}  # dos de los cuatro tramos, etiquetas permutadas
    clip1, ident1 = _clip_by_tramos(800, jumps, perm)
    _, a = _eval(clip0, ident0, _pred(clip0, pid))
    _, b = _eval(clip1, ident1, _pred(clip1, pid))
    for k in ("IDF1", "HOTA", "IDSW", "MOTA", "FP"):
        assert a[f"track_{k}[tramos]"]["value"] == b[f"track_{k}[tramos]"]["value"], k
    assert b["track_IDF1[tramos]"]["value"] == 1.0 and b["track_IDSW[tramos]"]["value"] == 0.0
    assert a["track_IDF1"]["value"] == 1.0 and b["track_IDF1"]["value"] < 0.9  # la global sí depende de la etiqueta
    assert b["track_IDSW"]["value"] > 0  # y el IDsw global cuenta el cambio de etiqueta en cada corte


def test_sc5_control_negativo_2_intercambio_dentro_de_un_tramo_si_baja_idf1_por_tramos():
    clip, ident = _clip_by_tramos(800, (200, 400, 600))
    swap = {0: 1, 1: 0}
    pred = _pred(clip, lambda f, j: swap.get(j, j) if 300 <= f < 400 else j)  # P1 y P2 se cruzan a mitad del tramo 2
    seq, m = _eval(clip, ident, pred)
    n = 4 * 800
    assert m["track_IDF1[tramos]"]["value"] == pytest.approx(1 - 200 / n, abs=1e-12) and 200 / n > 0.05
    assert m["track_IDSW[tramos]"]["value"] == 2.0  # dos GT cambian de id en el intercambio
    ref = b02.segmented_idf1(seq, ident.breaks)
    assert ref["idf1"] == pytest.approx(m["track_IDF1[tramos]"]["value"], abs=1e-12)


def test_sc6_corte_de_la_gt_no_cuenta_como_idsw_por_tramos():
    """El tracker pone un id nuevo tras el salto (T-132): por tramos no hay IDsw y el IDF1 es 1; en global sí."""
    clip, ident = _clip_by_tramos(100, (50,))
    _, m = _eval(clip, ident, _pred(clip, lambda f, j: 100 + j if (j or f < 50) else 200))
    assert (m["track_IDSW[tramos]"]["value"], m["track_IDF1[tramos]"]["value"]) == (0.0, 1.0)
    assert m["track_IDSW"]["value"] == 1.0 and m["track_IDF1"]["value"] < 1.0


def test_sc12_falsos_positivos_dentro_de_pista_cuentan_como_fp_y_bajan_la_mota():
    """T-240 (d): nivel sin ruido ni fallos y λ = 1; tracker externo de paso (cada detección con su propio id). Los FP de
    fuera y de reflejo caen fuera de `extent` (zona ignorada); los «dentro» son exactamente los FP de la métrica."""
    from pt100_synth import memory_clip

    clip, ident = memory_clip([(3.0, 5.0), (7.0, 7.0), (3.0, 12.0), (7.0, 14.0)], 300)
    level = simdet.Level("sc12", 0.0, 0.0, 0.0, 1.0, 1.0)
    header, frames = simdet.simulate(clip, ident, level)
    counts = header.meta["fp_counts"]
    assert counts["dentro"] > 50 and counts["fuera"] > 10 and counts["reflejo"] > 10
    k, ext = 0, []
    for fd in frames:
        pl = []
        for d in fd.players:
            k += 1
            pl.append(PlayerDetection(d.bbox, d.conf, d.keypoints, None, k))
        ext.append(FrameDetections(fd.frame, fd.t, pl, None))
    pred = b02.track_external(clip, ext, 20.0)
    seq = b02.build_sequence(clip, ident, pred, 20.0)
    m = b02.evaluate(seq, clip.lo, clip.hi, np.zeros(len(seq.frames), bool), 10, [])
    assert m["track_FP[tramos]"]["value"] == counts["dentro"] == m["track_FP"]["value"]
    n_gt, idsw = 4 * 300, 4 * 299  # cada fotograma trae ids nuevos: un IDsw por GT y fotograma salvo el primero
    assert m["track_IDSW[tramos]"]["value"] == idsw
    assert m["track_MOTA[tramos]"]["value"] == pytest.approx((n_gt - counts["dentro"] - idsw) / n_gt, abs=1e-12)


# --------------------------------------------------------------------------------------------------- entorno sintético


def _build_env(tmp, jump_at: int | None = None):
    """datasets/pt100 sintético (dos clips de 60 s con `extent` recortado), specs y manifiestos sólo de etiquetas.
    Con `jump_at`, P1 salta 2,5 m en y a partir de ese fotograma (un corte de la GT, T-240)."""
    data = tmp / "pt100"
    (data / "labels").mkdir(parents=True)
    synth = {}
    for c, seed in (("FinalF_1", 1), ("FinalM_1", 2)):
        xy = wander(times(60.0), seed=seed)
        if jump_at is not None:
            xy["P1"][jump_at:, 1] += 2.5
        synth[c] = write_clip(data / "labels", xy, name=c, extent=(0.0, 10.0, 0.0, 12.0), seed=seed)
    dj = tmp / "datasets.json"
    dj.write_text(json.dumps({"datasets": [{"id": "padeltracker100", "files": [{"name": "labels.zip", "sha256": "x"}],
                                             "audit_t234": {"clips": {"FinalF_1": {"b": [0.0, 19.0]},
                                                                      "FinalM_1": {"b": [0.0, 19.5]}}}}]}))
    assert script.main(["--data", str(data), "specs", "--out", str(tmp / "specs")]) == 0
    for name in ("FM", "MF"):
        sp = tmp / "specs" / f"PT100-z17020011-{name}@v1.json"
        man = manm.freeze(manm.load_spec(sp, data), data, phash=False)
        manm.write_manifest(man, tmp / "manifests")
    assert script.main(["--data", str(data), "--datasets-json", str(dj), "detections", "--levels", "cero"]) == 0
    return types.SimpleNamespace(tmp=tmp, data=data, dj=dj, synth=synth)


@pytest.fixture(scope="module")
def pt_env(tmp_path_factory):
    return _build_env(tmp_path_factory.mktemp("b02"))


@pytest.fixture(scope="module")
def pt_env_jump(tmp_path_factory):
    return _build_env(tmp_path_factory.mktemp("b02j"), jump_at=900)


def truth_identity(synth):
    return gi.GTIdentity("truth", 0, {k: dict(v) for k, v in synth.truth.items()})


def _row(env, clip, ident, pred, b_y, excl, level="cero", manifest_name="PT100-z17020011-FM@v1", **kw):
    tmp = env.tmp
    man = manm.parse_manifest((tmp / "manifests" / f"{manifest_name}.json").read_bytes(), "m")
    e, host, _, missing = envm.capture("mac", ROOT, PROBES, {"simdet": simdet.SEED})
    checks = b02.result_checks(man, tmp / "specs" / f"{manifest_name}.json", env.data, manifest_name, GIT, missing)
    sc = b02.score_prediction(clip, ident, pred, b_y, excl, 40, classify=True)
    row = b02.build_row(clip=clip, clip_name=clip.name, level=level, tracker_name="padel-tracker",
                        model=b02.MODEL_OURS, metrics=sc["metrics"], gt_report=gi.report(clip, ident, None, b_y),
                        outside=sc["outside"], diag=sc["diag"], b_y=b_y, dataset=manifest_name,
                        manifest={"path": "m.json", "sha256": "0" * 64}, checks=checks, env=e, host=host, git=GIT,
                        **kw)
    return sc, row


# --------------------------------------------------------------------------------------------------- SC18


def test_sc18_extremo_a_extremo_nivel_cero(pt_env):
    clip = script.load(pt_env.data, "FinalM_1")
    ident = gi.link(clip, "image", (20.0, 19.5))
    excl = gi.exclusion_mask(clip.lo, clip.hi, set(gi.count_not4(clip)) | set(gi.ambiguous_frames(clip)))
    frames = read_detections(script.det_path(pt_env.data, "FinalM_1", "cero"))[1]
    pred = b02.track_ours(clip, frames, 20.0)
    assert pred.diag["camera_recovered"] is True
    sc, row = _row(pt_env, clip, ident, pred, 20.0, excl)
    truth = truth_identity(pt_env.synth["FinalM_1"])
    sc_truth = b02.score_prediction(clip, truth, pred, 20.0, excl, 40)
    assert sc["metrics"]["track_IDF1[excl15]"]["value"] >= 0.99  # frente a la identidad derivada
    assert sc_truth["metrics"]["track_IDF1[excl15]"]["value"] >= 0.99  # y frente a la verdadera
    assert sc["metrics"]["track_IDF1[excl15]"]["ci95"] is not None  # 60 s = 2 bloques de 900 f
    # resultado válido y NUNCA `valid`: manifiesto sin pHash
    assert row["schema"] == "padel-bench-result/v1" and row["status"] == "incomplete"
    assert "manifiesto sin control pHash" in row["notes"]
    assert row["checks"]["baseline_eligible"] is False and row["model"]["kind"] == "model"
    assert row["suite"] == "B-02-PT100-FinalM_1-cero" and row["split"] == "test"
    json.dumps(row, allow_nan=False)
    # fracción fuera de `extent` = conteo exacto sobre el JSON crudo (extent hasta y = 12)
    hom = json.loads((pt_env.data / "labels" / "FinalM_1_homography.json").read_text())["homography"]
    seen, n, out = set(), 0, 0
    for e in hom:
        if e["image_id"] in seen:
            continue
        seen.add(e["image_id"])
        for _x, y in e["location_m"].values():
            n += 1
            out += not (0.0 <= y <= 12.0)
    assert 0 < out < n
    assert row["outside_extent"] == {"gt_positions": n, "outside_extent": out, "fraction_outside": out / n}
    assert row["clip"]["images_pose_json"] == 1800 and row["clip"]["fps"] == 30.0
    assert row["gt_identity"]["frames"] == 1800 and "DERIVADA" in row["identity_note"]
    assert row["tracker_diag"]["idsw_causes"].keys() == set(b02.IDSW_CAUSES)
    seg = row["tracker_diag"]["segmented_idf1"]  # sin discontinuidades hay un único tramo: igual que el global
    assert (seg["breaks"], seg["segments"]) == (0, 1) and row["gt_identity"]["gt_discontinuities"] == 0
    assert seg["idf1_excl15"] == pytest.approx(sc["metrics"]["track_IDF1[excl15]"]["value"])
    assert row["bootstrap"]["block_frames"] == 900 and "condicionales" in row["bootstrap"]["hota_note"]


# --------------------------------------------------------------------------------------------------- SC19


def test_sc19_fila_con_el_b_y_estimado(pt_env):
    clip = script.load(pt_env.data, "FinalM_1")
    ident = gi.link(clip, "image", (20.0, 19.0))
    excl = gi.exclusion_mask(clip.lo, clip.hi, set(gi.count_not4(clip)) | set(gi.ambiguous_frames(clip)))
    frames = read_detections(script.det_path(pt_env.data, "FinalM_1", "cero"))[1]
    main = b02.score_prediction(clip, ident, b02.track_ours(clip, frames, 20.0), 20.0, excl, 40)
    alt = b02.score_prediction(clip, ident, b02.track_ours(clip, frames, 19.0), 19.0, excl, 40)
    oc = b02.origin_control(main, alt, 20.0, 19.0)
    for key in ("track_IDF1", "track_IDF1[excl15]"):
        assert oc[key]["delta"] == alt["metrics"][key]["value"] - main["metrics"][key]["value"]
    assert oc["side_changes_tracker_main"] == main["diag"]["side_changes"] == []
    assert oc["side_changes_tracker_estimated"] == [] and oc["side_changes_gt_estimated"] == []
    assert alt["metrics"]["track_IDF1[excl15]"]["value"] >= 0.99
    _, row = _row(pt_env, clip, ident, b02.track_ours(clip, frames, 19.0), 19.0, excl, b_y_label="-by19",
                  extra_more={"origin_control": oc})
    assert row["suite"] == "B-02-PT100-FinalM_1-cero-by19" and row["origin_control"]["b_y_estimated"] == 19.0


def test_sc13_extremo_a_extremo_con_un_salto_inyectado_control_c(pt_env_jump):
    env = pt_env_jump
    clip = script.load(env.data, "FinalM_1")
    ident = gi.link(clip, "image", (20.0, 19.5))
    assert ident.breaks == [900] == gi.discontinuities(clip)
    excl = gi.exclusion_mask(clip.lo, clip.hi, set(gi.count_not4(clip)) | set(gi.ambiguous_frames(clip)))
    frames = read_detections(script.det_path(env.data, "FinalM_1", "cero"))[1]
    sc, row = _row(env, clip, ident, b02.track_ours(clip, frames, 20.0), 20.0, excl)
    keys = {f"track_{m}{s}" for m in ("IDF1", "HOTA", "IDSW", "MOTA", "FP")
            for s in ("", "[excl15]", "[tramos]", "[tramos,excl15]")}
    assert len(keys) == 20 and keys == set(row["metrics"]), set(row["metrics"]) ^ keys
    assert all(row["metrics"][k]["ci95"] is not None for k in keys)  # 60 s = 2 bloques de 900 f
    cc = row["control_c"]
    assert cc["metric"] == "track_IDF1[tramos,excl15]" and cc["threshold"] == 0.95
    assert cc["applies"] is True and cc["met"] is True and cc["value"] >= 0.99
    assert cc["value"] == row["metrics"]["track_IDF1[tramos,excl15]"]["value"]
    assert row["control_f"] == b02.control_f(sc["metrics"], "cero", 20.0, "padel-tracker")
    assert row["gt_identity"]["cuts_by_cause"]["salto"] == 1 and row["gt_identity"]["gt_discontinuities"] == 1
    assert row["tracker_diag"]["segmented_idf1"]["breaks"] == 1
    assert "idsw_causes_tramos" in row["tracker_diag"]
    assert row["schema"] == "padel-bench-result/v1" and row["status"] == "incomplete"
    json.dumps(row, allow_nan=False)
    # otra fila (ni cero, ni b_y = 20, ni nuestro tracker): el control no aplica y no da veredicto
    other = b02.control_c({"track_IDF1[tramos,excl15]": {"value": 0.5}}, "medio", 20.0, "padel-tracker")
    assert other["applies"] is False and other["met"] is None
    assert b02.control_c({"track_IDF1[tramos,excl15]": {"value": 0.5}}, "cero", 20.0, "padel-tracker")["met"] is False
    assert b02.control_c({}, "cero", 19.0, "padel-tracker")["applies"] is False


# --------------------------------------------------------------------------------------------------- SC20


def test_sc20_tracker_externo_con_ids_crudos(pt_env):
    clip = script.load(pt_env.data, "FinalM_1")
    ident = gi.link(clip, "image", (20.0,))
    _, frames = read_detections(script.det_path(pt_env.data, "FinalM_1", "cero"))
    calib = pt100.calibration(clip, 20.0)
    cam = calib.camera()
    ext = []
    for fd in frames:  # ids crudos > 4: 1000·bloque + etiqueta, y el id cambia a mitad de camino (un IDSW real)
        pl = []
        for k, (det, gt) in enumerate(zip(fd.players, clip.frames.get(fd.frame, []), strict=True)):
            lab = ident.labels[fd.frame][gt.ann_id]
            pl.append(PlayerDetection(det.bbox, det.conf, det.keypoints, None, 1000 * (fd.frame // 900) + 10 * lab + 7))
            assert k < 4
        ext.append(FrameDetections(fd.frame, fd.t, pl, None))
    pred = b02.track_external(clip, ext, 20.0)
    for fd in ext[:50]:
        want = np.array([ground_position(p, calib, cam) for p in fd.players])
        assert np.array_equal(pred.xy[fd.frame], want)  # posición = ground_position de la detección de entrada
        assert pred.ids[fd.frame].min() >= 7
    excl = np.zeros(clip.hi - clip.lo + 1, bool)
    got = b02.score_prediction(clip, ident, pred, 20.0, excl, 20)["metrics"]
    seq = []  # a mano: GT etiquetada (todo dentro de extent salvo y > 12) frente a las predicciones
    for f in range(clip.lo, clip.hi + 1):
        gt = clip.frames[f]
        loc = np.array([p.loc for p in gt])
        inside = pt100.inside_extent(clip, loc)
        gl = [ident.labels[f][p.ann_id] for p in gt]
        gxy = pt100.to_ours(loc, 20.0)
        d = np.linalg.norm(gxy[:, None] - pred.xy[f][None], axis=-1)
        matched_out = {int(j) for i in range(len(gt)) if not inside[i] for j in np.flatnonzero(d[i] <= 0.5)}
        keep_p = [j for j in range(len(pred.ids[f])) if j not in matched_out]
        seq.append(([gl[i] for i in range(len(gt)) if inside[i]], gxy[inside],
                    pred.ids[f][keep_p], pred.xy[f][keep_p]))
    ref = tracking.tracking_metrics(tracking.from_points(seq))
    assert got["track_IDF1"]["value"] == pytest.approx(ref["IDF1"], abs=1e-12)
    assert got["track_IDSW"]["value"] == ref["IDSW"] and ref["IDSW"] >= 2  # los ids crudos cambian a los 900 f
    assert got["track_HOTA"]["value"] == pytest.approx(ref["HOTA"], abs=1e-12)


# --------------------------------------------------------------------------------------------------- SC21


def test_sc21_venv_ausente_no_medido_sin_traza(pt_env, capsys, monkeypatch):
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: GIT)  # el árbol de desarrollo puede estar sucio
    code = script.main(["--data", str(pt_env.data), "bytetrack", "--venv", str(pt_env.tmp / "no-venv"),
                        "--levels", "cero"])
    err = capsys.readouterr().err
    assert code == script.EXIT_NOTRACKERS != 0 and "no medido" in err and "Traceback" not in err
    out = pt_env.tmp / "res-sc21"
    paths = script.run_score(pt_env.data, out, pt_env.tmp / "manifests", pt_env.tmp / "specs", pt_env.dj,
                             levels=("cero",), clips=("FinalM_1",), n_boot=10, day=date(2026, 12, 9))
    rows = [json.loads(p.read_text()) for p in paths]
    bt_rows = [r for r in rows if r["model"]["name"] == "trackers-ByteTrack"]
    assert len(bt_rows) == 1 and bt_rows[0]["metrics"] == {}
    assert bt_rows[0]["not_measured"].startswith("no medido") and "no medido" in bt_rows[0]["notes"]
    assert bt_rows[0]["status"] == "incomplete"


def test_runner_de_bytetrack_con_trackers_simulado(tmp_path, monkeypatch):
    """E/S del script autónomo con un `trackers`/`supervision` de pega: SÓLO prueba la lectura/escritura y el
    emparejamiento de la salida con la entrada, no la API real (que no se pudo verificar sin red)."""
    class Det:
        def __init__(self, xyxy, confidence, class_id):
            self.xyxy, self.confidence, self.class_id = xyxy, confidence, class_id

    class FakeByteTrack:
        def __init__(self, frame_rate=30.0):
            self.n = 0

        def update(self, det):
            keep = det.confidence >= 0.5  # confirma sólo las de conf alta
            out = Det(det.xyxy[keep], det.confidence[keep], None)
            out.tracker_id = np.arange(int(keep.sum())) + 10 * (self.n + 1)
            self.n += 1
            return out

    monkeypatch.setitem(sys.modules, "supervision", types.SimpleNamespace(Detections=Det))
    monkeypatch.setitem(sys.modules, "trackers", types.SimpleNamespace(ByteTrackTracker=FakeByteTrack))
    mk = lambda conf, x: PlayerDetection((x, 0.0, x + 10, 20.0), conf, None)
    frames = [FrameDetections(0, 0.0, [mk(0.9, 0), mk(0.3, 100), mk(0.8, 200)], None),
              FrameDetections(1, 1 / 30, [], None)]
    src, dst = tmp_path / "in.jsonl.gz", tmp_path / "out" / "o.jsonl.gz"
    write_detections(src, DetectionsHeader(30.0, (1920, 1080), {"a": 1}), frames)
    assert bt.run(src, dst) == 0
    h, out = read_detections(dst)
    assert h.meta["a"] == 1 and "trackers" in h.meta and h.fps == 30.0
    assert [(p.bbox[0], p.track_id) for p in out[0].players] == [(0.0, 10), (200.0, 11)]  # la de conf 0,3 se omite
    assert out[1].players == [] and out[1].frame == 1


def test_runner_de_bytetrack_sin_trackers_instalado(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "trackers", None)  # import → ImportError
    src = tmp_path / "in.jsonl"
    write_detections(src, DetectionsHeader(30.0, (1920, 1080)), [FrameDetections(0, 0.0, [], None)])
    assert bt.run(src, tmp_path / "o.jsonl") in (5, 6)
    assert "Traceback" not in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------- T-258
# `track_ours` mide la salida definitiva `result()`, no la provisional de `update()` (ADR-025).


@pytest.fixture(scope="module")
def f3b_seed1():
    """F3b semilla 1, 2 px: (calibración de `Camera.default()`, detecciones)."""
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    t, _truth, obs, _cross_t, _n = _f3b_scenario()
    frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=1, tag_origin=True), 2.0, 1)
    return calib, frames


def _reference(calib, frames, **kw):
    """Tracker de referencia idéntico al de `track_ours`: salida de `update()` por fotograma y `result()` final."""
    tr = PlayerTracker(calib, **kw)
    upd = [tr.update(fd) for fd in frames]
    return upd, tr.result()


def _res_row(res, k):
    """(ids, xy) de la fila `k` de un `TrackResult`, con el formato de `Pred`."""
    got = [(i, res.positions[pid][k]) for i, pid in enumerate(PLAYER_IDS) if not np.isnan(res.positions[pid][k]).any()]
    return np.array([i for i, _ in got], int), np.array([p for _, p in got], float).reshape(-1, 2)


def _row_update(out):
    got = [(i, p) for i, pid in enumerate(PLAYER_IDS) if (p := out[pid]) is not None]
    return np.array([i for i, _ in got], int), np.array([p for _, p in got], float).reshape(-1, 2)


def _same(a, b):
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def _patch_track_ours(monkeypatch, calib, **kw):
    monkeypatch.setattr(b02, "_calibration", lambda clip, b_y: (calib, None))
    monkeypatch.setattr(b02, "PlayerTracker", functools.partial(PlayerTracker, **kw))


def test_sc_b1_track_ours_mide_result_con_swap_geo(f3b_seed1, monkeypatch):
    calib, frames = f3b_seed1
    upd, res = _reference(calib, frames, swap_geo=True)
    assert len(res.frames) == len(frames) == 720
    differ = [k for k in range(len(frames)) if not _same(_row_update(upd[k]), _res_row(res, k))]
    assert differ  # la corrección geométrica reescribe fotogramas ya emitidos
    _patch_track_ours(monkeypatch, calib, swap_geo=True)
    pred = b02.track_ours(None, frames, 0.0)
    for k, fd in enumerate(frames):
        want = _res_row(res, k)
        assert np.array_equal(pred.ids[fd.frame], want[0]), k
        assert np.array_equal(pred.xy[fd.frame], want[1]), k
    for k in differ:
        got = (pred.ids[frames[k].frame], pred.xy[frames[k].frame])
        assert not _same(got, _row_update(upd[k])), k


def test_sc_b2_sin_swap_geo_result_igual_a_update(f3b_seed1, monkeypatch):
    calib, frames = f3b_seed1
    upd, res = _reference(calib, frames)
    assert len(res.frames) == len(frames) == 720
    _patch_track_ours(monkeypatch, calib)
    pred = b02.track_ours(None, frames, 0.0)
    for k, fd in enumerate(frames):
        got = (pred.ids[fd.frame], pred.xy[fd.frame])
        assert _same(got, _res_row(res, k)), k
        assert _same(got, _row_update(upd[k])), k
    assert pred.diag["provisional_frames_changed"] == 0


def test_sc_b3_contador_de_fotogramas_provisionales(f3b_seed1, monkeypatch):
    calib, frames = f3b_seed1
    upd, res = _reference(calib, frames, swap_geo=True)
    assert len(res.frames) == len(frames) == 720
    n = sum(not _same(_row_update(upd[k]), _res_row(res, k)) for k in range(len(frames)))
    assert n > 0
    _patch_track_ours(monkeypatch, calib, swap_geo=True)
    pred = b02.track_ours(None, frames, 0.0)
    assert pred.diag["provisional_frames_changed"] == n


# --------------------------------------------------------------------------------------------------- SC22


def test_sc22_dos_score_mismos_bytes(pt_env, monkeypatch):
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: GIT)
    outs = []
    for name in ("a", "b"):
        out = pt_env.tmp / f"res-{name}"
        assert script.main(["--data", str(pt_env.data), "--datasets-json", str(pt_env.dj), "score", "--out", str(out),
                            "--manifests", str(pt_env.tmp / "manifests"), "--specs", str(pt_env.tmp / "specs"),
                            "--clips", "FinalF_1", "--levels", "cero", "--n-boot", "30", "--day", "2026-12-09"]) == 0
        outs.append(out)
    fa, fb = sorted(p.name for p in outs[0].iterdir()), sorted(p.name for p in outs[1].iterdir())
    assert fa == fb and len(fa) == 3  # nuestro tracker + fila (e) + ByteTrack «no medido»
    for n in fa:
        assert (outs[0] / n).read_bytes() == (outs[1] / n).read_bytes()
    row = json.loads((outs[0] / next(n for n in fa if "FinalF-1-cero-by19" in n)).read_text())
    assert row["origin_control"]["b_y_estimated"] == 19.0 and "-by19" in row["suite"]
    ours = json.loads((outs[0] / next(n for n in fa if "FinalF-1-cero_padel-tracker" in n)).read_text())
    assert ours["dataset"] == "PT100-z17020011-MF@v1"  # F se evalúa como `test` en el manifiesto MF
    assert ours["status"] == "incomplete" and "manifiesto sin control pHash" in ours["notes"]
    # la tabla de BASELINE_RESULTS sale de esos mismos JSON
    md = script.markdown([json.loads((outs[0] / n).read_text()) for n in fa])
    v = ours["metrics"]["track_IDF1"]["value"]
    assert f"{v:.3f}".replace(".", ",") in md and "no medido" in md and "FinalF_1" in md
    assert "Cambios de lado tracker" in md and "IDsw (nivel cero) por causa" in md
    cf = ours["control_f"]
    assert cf["threshold"] == 0.95 and cf["applies"] is True and cf["value"] == ours["metrics"]["track_IDF1[excl15]"]["value"]


def test_sc14_t240_dos_score_mismos_bytes_y_tabla_por_tramos(pt_env_jump, monkeypatch, capsys):
    env = pt_env_jump
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: GIT)
    assert script.main(["--data", str(env.data), "--datasets-json", str(env.dj), "detections", "--clips", "FinalF_1",
                        "--levels", "medio,fuerte"]) == 0
    outs = []
    for name in ("a", "b"):
        out = env.tmp / f"res-t240-{name}"
        assert script.main(["--data", str(env.data), "--datasets-json", str(env.dj), "score", "--out", str(out),
                            "--manifests", str(env.tmp / "manifests"), "--specs", str(env.tmp / "specs"),
                            "--clips", "FinalF_1", "--levels", "cero,medio,fuerte", "--n-boot", "20",
                            "--day", "2026-12-10"]) == 0
        outs.append(out)
    fa = sorted(p.name for p in outs[0].iterdir())
    assert fa == sorted(p.name for p in outs[1].iterdir()) and len(fa) == 7  # 3 niveles × 2 trackers + b_y estimado
    for n in fa:
        assert (outs[0] / n).read_bytes() == (outs[1] / n).read_bytes()
    rows = [json.loads((outs[0] / n).read_text()) for n in fa]
    for r in rows:
        if r["model"]["name"] == "padel-tracker":
            assert r["simdet"]["fp_counts"].keys() == {"fuera", "reflejo", "dentro"}
            assert r["simdet"]["fp_counts"]["dentro"] > 0 or r["level"] == "cero"
    md = script.markdown(rows)
    for variant in ("[tramos]", "[tramos,excl15]"):
        sec = md.split(f"**FinalF_1 — por tramos continuos `{variant}`")[1].split("\n\n**")[0]
        lines = [ln for ln in sec.splitlines() if ln.startswith("| ") and "Nivel" not in ln]
        assert len(lines) == 7, variant
        assert "| IDF1 | HOTA | IDsw | FP | MOTA |" in sec
        ours = next(ln for ln in lines if ln.startswith("| cero | padel-tracker | 20 "))
        ci = next(r for r in rows if r["suite"].endswith("FinalF_1-cero") and r["model"]["name"] == "padel-tracker")
        assert script._cell(ci["metrics"][f"track_IDF1{variant}"]) in ours
    cc = next(r for r in rows if r["suite"].endswith("FinalF_1-cero") and r["model"]["name"] == "padel-tracker")["control_c"]
    ctl = md.split("**Control (c) y origen (e)**")[1].split("\n\n**")[0]
    fila = next(ln for ln in ctl.splitlines() if ln.startswith("| FinalF_1 |"))
    assert f"{cc['value']:.4f}".replace(".", ",") in fila and "`b_y` = 19" in fila and "sí" in fila
    assert "Control (c)" in md and "salto" in md and "track_IDF1[tramos,excl15]" not in md


def test_control_f_queda_en_el_json_con_valor_umbral_y_aviso():
    from padel.bench import b02

    bad = b02.control_f({"track_IDF1[excl15]": {"value": 0.34}}, "cero", 20, "padel-tracker")
    assert (bad["value"], bad["threshold"], bad["applies"], bad["met"]) == (0.34, 0.95, True, False)
    assert "no miden calidad" in bad["warning"]
    ok = b02.control_f({"track_IDF1[excl15]": {"value": 0.97}}, "cero", 20, "padel-tracker")
    assert ok["met"] is True and ok["warning"] is None
    for lv, by, tr in (("medio", 20, "padel-tracker"), ("cero", 19.035, "padel-tracker"),
                       ("cero", 20, "trackers-ByteTrack")):
        o = b02.control_f({"track_IDF1[excl15]": {"value": 0.97}}, lv, by, tr)
        assert o["applies"] is False and o["met"] is None and o["warning"]
    assert b02.control_f({}, "cero", 20, "padel-tracker")["value"] is None
    assert "condicional" in b02.HOTA_NOTE and "IDF1 es exacto" not in b02.HOTA_NOTE


def test_control_f_compara_b_y_con_tolerancia():
    from padel.bench import b02

    o = b02.control_f({"track_IDF1[excl15]": {"value": 0.97}}, "cero", 20.0 + 1e-12, "padel-tracker")
    assert o["applies"] is True and o["met"] is True
    assert b02.control_f({"track_IDF1[excl15]": {"value": 0.97}}, "cero", 20.01, "padel-tracker")["applies"] is False


def _fila_md(by, ci, outside):
    mm = {f"track_{k}{s}": {"value": 0.5, "ci95": [0.4, 0.6]} for k in ("IDF1", "IDSW", "MOTA") for s in ("", "[excl15]")}
    mm["track_HOTA"] = {"value": 0.108, "ci95": ci, "ci_diag": {"z0": -4.0, "z0_saturated": True, "point_outside": outside}}
    mm["track_HOTA[excl15]"] = {"value": 0.5, "ci95": [0.4, 0.6]}
    return {"suite": "B-02-PT100-FinalF-1-cero", "level": "cero", "b_y": by, "model": {"name": "otro"},
            "metrics": mm, "outside_extent": {"gt_positions": 1, "outside_extent": 0, "fraction_outside": 0.0},
            "clip": {"video_frames_at_30fps": 1, "images_pose_json": 1, "images_homography_json": 1}}


def test_tabla_marca_con_asterisco_el_ic_fuera_del_punto_y_avisa_de_gt_discontinua():
    md = script.markdown([_fila_md(19, [0.110, 0.114], True), _fila_md(18, [0.100, 0.300], False)])
    assert "0,108 [0,110; 0,114]*" in md and "0,108 [0,100; 0,300]*" not in md and "0,108 [0,100; 0,300]" in md
    assert md.count("GT discontinua") == 2  # una por tabla (todos los fotogramas y [excl15])
    assert "no miden calidad" in md


# --------------------------------------------------------------------------------------------------- T-259
# IDsw entre compañeros y rivales (idsw_pairs / idsw_events), brazos `swap_geo` de `track_ours` y de `score`.


def _swap_seq(ids=(0, 1), at=20, n=40):
    """2 GT quietas (ids 0 y 1) y dos predicciones `ids` que se intercambian en el fotograma `at`."""
    gt_xy = np.array([[2.0, 3.0], [4.0, 3.0]])
    frames = []
    for f in range(n):
        pxy = gt_xy if f < at else gt_xy[::-1]
        frames.append((np.array([0, 1]), gt_xy, np.array(ids), pxy))
    return b02.Sequence(frames, np.arange(n), np.zeros(0), 0, 0)


def test_sc_i1_i2_i3_idsw_pairs_cuenta_equipo_y_pasada():
    assert b02.idsw_pairs(_swap_seq((0, 1)), []) == {"companeros": 2, "rivales": 0}
    assert b02.idsw_pairs(_swap_seq((2, 3)), []) == {"companeros": 2, "rivales": 0}
    assert b02.idsw_pairs(_swap_seq((0, 2)), []) == {"companeros": 0, "rivales": 2}
    assert b02.idsw_pairs(_swap_seq((1, 3)), [], tramos=True) == {"companeros": 0, "rivales": 2}
    seq = _swap_seq((0, 1))
    assert b02.idsw_pairs(seq, [20]) == {"companeros": 2, "rivales": 0}  # global: el corte no se ve
    assert b02.idsw_pairs(seq, [20], tramos=True) == {"companeros": 0, "rivales": 0}  # en el corte la GT estrena ids


def test_sc_i4_i5_coherencia_con_idsw_y_con_idsw_frames(pt_env):
    for ids, brk in (((0, 1), []), ((0, 2), []), ((0, 1), [20])):
        seq = _swap_seq(ids)
        for tramos in (False, True):
            frames = b02.by_segment(seq, brk) if tramos else seq.frames
            tf = tracking.from_points(frames, 0.5)
            ev = tracking.idsw_events(tf)
            assert tracking.idsw_frames(tf) == [k for k, *_ in ev]
            pr = b02.idsw_pairs(seq, brk, tramos=tramos)
            assert pr["companeros"] + pr["rivales"] == int(tracking.clear(tf)["IDSW"]) == len(ev)
    clip = script.load(pt_env.data, "FinalM_1")
    ident = gi.link(clip, "image", (20.0, 19.5))
    excl = gi.exclusion_mask(clip.lo, clip.hi, set(gi.count_not4(clip)) | set(gi.ambiguous_frames(clip)))
    frames = read_detections(script.det_path(pt_env.data, "FinalM_1", "cero"))[1]
    pred = b02.track_ours(clip, frames, 20.0)
    sc = b02.score_prediction(clip, ident, pred, 20.0, excl, 20, classify=True, pairs=True)
    m, d = sc["metrics"], sc["diag"]
    assert sum(d["idsw_pairs"].values()) == m["track_IDSW"]["value"]
    assert sum(d["idsw_pairs_tramos"].values()) == m["track_IDSW[tramos]"]["value"]
    tf = tracking.from_points(b02.build_sequence(clip, ident, pred, 20.0).frames, 0.5)
    assert tracking.idsw_frames(tf) == [k for k, *_ in tracking.idsw_events(tf)]
    assert "idsw_pairs" not in b02.score_prediction(clip, ident, pred, 20.0, excl, 20)["diag"]


def _f3b_pairs(f3b_seed1, monkeypatch, swap_geo):
    calib, frames = f3b_seed1
    monkeypatch.setattr(b02, "_calibration", lambda clip, b_y: (calib, None))
    pred = b02.track_ours(None, frames, 0.0, tracker_kw={"swap_geo": swap_geo})
    _t, truth, _obs, _cross_t, _n = _f3b_scenario()
    seq_frames = []
    for k, fd in enumerate(frames):
        pid, pxy = pred.ids[fd.frame], pred.xy[fd.frame]
        seq_frames.append((np.arange(4), np.array([truth[p][k] for p in PLAYER_IDS], float), pid, pxy))
    seq = b02.Sequence(seq_frames, np.arange(len(frames)), np.zeros(0), 0, 0)
    return b02.idsw_pairs(seq, [], tramos=False)


def test_sc_i6_f3b_cruces_de_companeros_sin_y_con_correccion(f3b_seed1, monkeypatch):
    assert _f3b_pairs(f3b_seed1, monkeypatch, False) == {"companeros": 4, "rivales": 0}  # cruces A y C sin corregir
    assert _f3b_pairs(f3b_seed1, monkeypatch, True) == {"companeros": 0, "rivales": 0}  # corregidos


def test_sc_i7_track_ours_con_tracker_kw_igual_a_result_y_diag(f3b_seed1, monkeypatch):
    calib, frames = f3b_seed1
    monkeypatch.setattr(b02, "_calibration", lambda clip, b_y: (calib, None))
    tr = PlayerTracker(calib, swap_geo=True)
    for fd in frames:
        tr.update(fd)
    res = tr.result()
    pred = b02.track_ours(None, frames, 0.0, tracker_kw={"swap_geo": True})
    assert len(res.frames) == 720
    for k, fd in enumerate(frames):
        want = _res_row(res, k)
        assert np.array_equal(pred.ids[fd.frame], want[0]) and np.array_equal(pred.xy[fd.frame], want[1]), k
    assert pred.diag["tracker_config"] == {"swap_geo": True, "appearance": False}
    assert pred.diag["swaps"] == len(tr.swaps) > 0
    dflt = b02.track_ours(None, frames, 0.0)  # sin tracker_kw: el tracker por defecto; la config sale de la instancia
    assert dflt.diag["tracker_config"] == {"swap_geo": PlayerTracker(calib).swap_geo, "appearance": False}


def _score_args(env, out, *extra):
    return ["--data", str(env.data), "--datasets-json", str(env.dj), "score", "--out", str(out),
            "--manifests", str(env.tmp / "manifests"), "--specs", str(env.tmp / "specs"), "--clips", "FinalF_1",
            "--levels", "cero", "--n-boot", "30", "--no-bytetrack", "--day", "2026-12-15", *extra]


def test_sc_c1_c2_score_swap_geo_dos_brazos_conviven(pt_env, monkeypatch):
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: GIT)
    out = pt_env.tmp / "res-t259"
    for arm in ("off", "on"):
        assert script.main(_score_args(pt_env, out, "--swap-geo", arm)) == 0
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 4 and not any(n.endswith("-2.json") for n in names)
    sha = script.sha256_file(script.det_path(pt_env.data, "FinalF_1", "cero"))
    for arm in ("off", "on"):
        mine = [n for n in names if f"padel-tracker-swap-geo-{arm}" in n]
        assert len(mine) == 2, names  # fila principal y la de `b_y` estimado
        for n in mine:
            r = json.loads((out / n).read_text())
            assert r["model"]["name"] == f"padel-tracker[swap_geo={arm}]"
            assert r["tracker_diag"]["tracker_config"] == {"swap_geo": arm == "on", "appearance": False}
            assert r["detections_sha256"] == sha
            assert r["status_checks"]["incomplete"] == [manm.REASON_NO_PHASH]
            assert set(r["tracker_diag"]["idsw_pairs_tramos"]) == {"companeros", "rivales"}
            assert r["control_f"]["applies"] is (r["b_y"] == 20.0) and r["control_c"]["applies"] is (r["b_y"] == 20.0)
    dflt, dflt2 = pt_env.tmp / "res-t259-default", pt_env.tmp / "res-t259-default2"
    assert script.main(_score_args(pt_env, dflt)) == 0
    assert script.main(_score_args(pt_env, dflt2)) == 0  # SC-c2: dos `score` sin --swap-geo, mismos bytes
    fa = sorted(p.name for p in dflt.iterdir())
    assert fa == sorted(p.name for p in dflt2.iterdir()) and len(fa) == 2
    for n in fa:
        assert (dflt / n).read_bytes() == (dflt2 / n).read_bytes()
    rows = [json.loads(p.read_text()) for p in dflt.iterdir()]
    assert len(rows) == 2 and {r["model"]["name"] for r in rows} == {"padel-tracker"}
    default = inspect.signature(PlayerTracker).parameters["swap_geo"].default
    assert all(r["tracker_diag"]["tracker_config"]["swap_geo"] is default for r in rows)


# La regla de decisión de T-259 (criterio (b)), con resultados sintéticos: escrita antes de medir.

CELLS = [(c, lv) for c in b02.SWAP_CLIPS for lv in b02.SWAP_LEVELS]


def _vrow(clip, level, arm, p=2, idf1=0.9, b_y=20.0, **kw):
    on = arm == "on"
    suf = "" if b_y == 20.0 else f"-by{b_y:g}"
    r = {"suite": f"B-02-PT100-{clip}-{level}{suf}", "level": level, "b_y": b_y,
         "model": {"name": f"padel-tracker[swap_geo={arm}]"},
         "tracker_diag": {"tracker_config": {"swap_geo": on, "appearance": False},
                          "idsw_pairs_tramos": {"companeros": p, "rivales": 0}},
         "metrics": {"track_IDF1[tramos,excl15]": {"value": idf1}}, "git": {"sha": "a" * 40, "dirty": False},
         "manifest": {"sha256": f"m-{clip}"}, "detections_sha256": f"d-{clip}-{level}", "seed": 1,
         "bootstrap": {"n_boot": 1000}, "status": "incomplete",
         "status_checks": {"invalid_leak": [], "invalid_manifest": [], "incomplete": [manm.REASON_NO_PHASH]}}
    r.update(kw)
    return r


def _arms(p_off=2, p_on=2, i_off=0.9, i_on=0.9, override=None, drop=None):
    """6 celdas × 2 brazos; `override[(cell, arm)]` = kwargs de `_vrow` de esa celda y brazo."""
    override = override or {}
    off, on = [], []
    for cell in CELLS:
        for arm, rows, p, i in (("off", off, p_off, i_off), ("on", on, p_on, i_on)):
            kw = {"p": p, "idf1": i, **override.get((cell, arm), {})}
            rows.append(_vrow(*cell, arm, **kw))
    if drop:
        off = [r for r in off if _swap_cell_of(r) != drop]
    return off, on


def _swap_cell_of(r):
    return r["suite"].split("-")[3], r["level"]


def test_sc_v1_todo_igual_se_queda_apagada_por_r2():
    v = b02.swap_geo_verdict(*_arms())
    assert v["verdict"] == "apagada" and [f["rule"] for f in v["fails"]] == ["R2"]


def test_sc_v2_baja_una_celda_y_i_cae_exactamente_0_005_enciende():
    c1, c2 = CELLS[0], CELLS[4]
    off, on = _arms(override={(c1, "on"): {"p": 1}, (c2, "on"): {"idf1": 0.9 - 0.005}})
    assert b02.swap_geo_verdict(off, on)["verdict"] == "encender"


def test_sc_v3_una_celda_que_sube_falla_r1_con_la_celda():
    c1, c2 = CELLS[0], CELLS[4]
    off, on = _arms(override={(c1, "on"): {"p": 1}, (c2, "on"): {"p": 3}})
    v = b02.swap_geo_verdict(off, on)
    assert v["verdict"] == "apagada"
    assert [(f["rule"], f["cell"]) for f in v["fails"]] == [("R1", c2)]


def test_sc_v4_idf1_cae_0_0051_falla_r3_con_la_celda():
    c1, c2 = CELLS[0], CELLS[4]
    off, on = _arms(override={(c1, "on"): {"p": 1}, (c2, "on"): {"idf1": 0.9 - 0.0051}})
    v = b02.swap_geo_verdict(off, on)
    assert v["verdict"] == "apagada" and [(f["rule"], f["cell"]) for f in v["fails"]] == [("R3", c2)]


def test_sc_v5_precondiciones_dan_no_decidible_con_el_motivo():
    c1 = CELLS[0]
    base = {(c1, "on"): {"p": 1}}
    off, on = _arms(override=base)
    assert b02.swap_geo_verdict(off, on)["verdict"] == "encender"
    cases = {
        "falta la celda": _arms(override=base, drop=CELLS[3]),
        "git.sha": _arms(override={**base, (CELLS[2], "on"): {"git": {"sha": "b" * 40, "dirty": False}}}),
        "detections_sha256": _arms(override={**base, (CELLS[2], "on"): {"detections_sha256": "otro"}}),
        "manifest.sha256": _arms(override={**base, (CELLS[2], "on"): {"manifest": {"sha256": "otro"}}}),
        "seed": _arms(override={**base, (CELLS[2], "on"): {"seed": 2}}),
        "distinto de": _arms(override={**base, (CELLS[2], "on"): {"status_checks": {
            "incomplete": [manm.REASON_NO_PHASH, "falta gpu (campo de entorno obligatorio)"]}}}),
        "git.dirty": _arms(override={**base, (CELLS[2], "on"): {"git": {"sha": "a" * 40, "dirty": True}}}),
        "status": _arms(override={**base, (CELLS[2], "on"): {"status": "invalid_environment"}}),
        "swap_geo": _arms(override={**base, (CELLS[2], "on"): {"tracker_diag": {
            "tracker_config": {"swap_geo": False}, "idsw_pairs_tramos": {"companeros": 0, "rivales": 0}}}}),
    }
    for motivo, (a, b) in cases.items():
        v = b02.swap_geo_verdict(a, b)
        assert v["verdict"] == "no_decidible", motivo
        assert any(motivo in r for r in v["reasons"]), (motivo, v["reasons"])


def test_sc_v6_las_filas_de_b_y_estimado_no_deciden():
    c1 = CELLS[0]
    off, on = _arms(override={(c1, "on"): {"p": 1}})
    for clip in b02.SWAP_CLIPS:  # filas de `b_y` estimado, peores con `on`: no deciden
        off.append(_vrow(clip, "cero", "off", p=0, idf1=0.9, b_y=19.0))
        on.append(_vrow(clip, "cero", "on", p=5, idf1=0.5, b_y=19.0))
    assert b02.swap_geo_verdict(off, on)["verdict"] == "encender"


def test_sc_v7_idf1_nan_o_pares_ausentes_son_no_decidibles():
    c1, c2 = CELLS[0], CELLS[4]
    base = {(c1, "on"): {"p": 1}}
    off, on = _arms(override=base)
    assert b02.swap_geo_verdict(off, on)["verdict"] == "encender"
    nan = float("nan")
    cases = {
        "track_IDF1[tramos,excl15] ausente o no finito": [
            {(c2, "on"): {"idf1": nan}}, {(c2, "on"): {"idf1": None}},
            {(c2, "off"): {"idf1": float("inf")}}, {(c2, "on"): {"metrics": {}}}],
        "idsw_pairs_tramos.companeros ausente o no finito": [
            {(c2, "on"): {"tracker_diag": {"tracker_config": {"swap_geo": True}}}},
            {(c2, "off"): {"tracker_diag": {"tracker_config": {"swap_geo": False},
                                            "idsw_pairs_tramos": {"companeros": None}}}}],
    }
    for motivo, variants in cases.items():
        for ov in variants:
            v = b02.swap_geo_verdict(*_arms(override={**base, **ov}))
            assert v["verdict"] == "no_decidible", ov
            assert any(motivo in r for r in v["reasons"]), (motivo, v["reasons"])


def test_decide_cli_imprime_tabla_y_veredicto_y_sale_con_el_codigo(tmp_path, capsys):
    off, on = _arms(override={(CELLS[0], "on"): {"p": 1}})
    for r in (*off, *on):
        r["metrics"].update({"track_HOTA[tramos,excl15]": {"value": 0.5, "ci95": [0.4, 0.6]},
                             "track_IDSW[tramos]": {"value": 3.0},
                             "track_IDF1[tramos,excl15]": {"value": r["metrics"]["track_IDF1[tramos,excl15]"]["value"],
                                                           "ci95": [0.8, 1.0]}})
        r["tracker_diag"].update({"idsw_pairs": {"companeros": 4, "rivales": 0}, "swaps": 7,
                                  "provisional_frames_changed": 11})
        name = f"2026-12-15_{r['suite']}_padel-tracker-swap-geo-{r['tracker_diag']['tracker_config']['swap_geo']}_mac.json"
        (tmp_path / name).write_text(json.dumps(r))
    assert script.main(["decide", "--results", str(tmp_path), "--day", "2026-12-15"]) == 0
    out = capsys.readouterr().out
    assert "**Veredicto: encender**" in out and "no es línea base" in out.replace("NO es", "no es") and "| FinalF_1 | cero | 20 | on |" in out
    assert script.main(["decide", "--results", str(tmp_path), "--day", "2026-12-16"]) == 2  # sin resultados ese día
    assert "no_decidible" in capsys.readouterr().out
