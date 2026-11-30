"""T-130: `padel bench`. Criterio: las métricas devuelven valores conocidos en casos construidos
con `padel.sim` (los valores esperados se calculan a mano en cada test).
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from player_scenarios import FPS, rally

from padel.bench import ball as ballm
from padel.bench import events as evm
from padel.bench import result as resm
from padel.bench import stats, tracking
from padel.bench.score import rally_ids
from padel.cli import main
from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import Camera, make_frames, simulate_ball
from padel.types import BallDetection, FrameDetections, PlayerDetection

CAM = Camera.default()  # 1280×720 → factor 1,5 a 1080p
SCALE = 1080 / CAM.height


def sim_ball_uv(n=60):
    """Trayectoria real de la pelota proyectada (GT en píxeles) y sus eventos."""
    _, xyz, ev = simulate_ball([2.0, 2.0, 1.0], [1.5, 7.0, 4.0], n / FPS + 1, fps=FPS)
    return CAM.project(xyz[:n]), ev


# --------------------------------------------------------------------------- pelota


def constructed_ball_case():
    """60 fotogramas en 6 bloques de 10 con errores conocidos (píxeles de la imagen de 720p).

    0: 2 px (3 px a 1080p) · 1: 4 px (6) · 2: 8 px (12) · 3: 20 px (30) · 4: sin predicción ·
    5: pelota no visible y predicción espuria.
    """
    uv, _ = sim_ball_uv(60)
    gt, pred, conf = [], [], []
    offsets = [2.0, 4.0, 8.0, 20.0]
    for k in range(60):
        block = k // 10
        u, v = uv[k]
        if block < 4:
            gt.append((u, v))
            ang = 0.7 * k  # dirección variable: sólo importa el módulo
            o = offsets[block]
            pred.append((u + o * math.cos(ang), v + o * math.sin(ang)))
            conf.append(0.9 - 0.1 * block)  # los mejores, más confianza
        elif block == 4:
            gt.append((u, v))
            pred.append(None)
            conf.append(0.0)
        else:
            gt.append(None)
            pred.append((u, v))
            conf.append(0.1)
    return gt, pred, conf


def test_ball_prf_at_each_tolerance_matches_hand_count():
    gt, pred, conf = constructed_ball_case()
    m = ballm.ball_metrics(gt, pred, CAM.height, conf=conf)
    # 50 GT con pelota y 50 predicciones; TP = 10 / 20 / 30 a 4 / 8 / 15 px
    for tol, tp in [("4px", 10), ("8px", 20), ("15px", 30)]:
        assert m[f"precision@{tol}"] == pytest.approx(tp / 50)
        assert m[f"recall@{tol}"] == pytest.approx(tp / 50)
        assert m[f"f1@{tol}"] == pytest.approx(tp / 50)
    # error sobre los TP a 8 px: 10 a 3 px y 10 a 6 px (a 1080p)
    assert m["pos_err_mean_px"] == pytest.approx(4.5)
    assert m["pos_err_median_px"] == pytest.approx(4.5)
    assert m["pos_err_lt5px_frac"] == pytest.approx(0.5)


def test_ball_tolerance_is_normalized_to_1080p():
    # 3 px en una imagen de 720p son 4,5 px a 1080p: fuera de la tolerancia de 4 px
    gt, pred = [(100.0, 100.0)], [(103.0, 100.0)]
    assert ballm.ball_metrics(gt, pred, 720)["f1@4px"] == 0.0
    assert ballm.ball_metrics(gt, pred, 1080)["f1@4px"] == 1.0
    assert ballm.ball_metrics(gt, pred, 2160)["f1@4px"] == 1.0  # 1,5 px a 1080p


def test_ball_ap_known_values():
    gt, pred, conf = constructed_ball_case()
    # a 15 px: los 30 TP tienen más confianza que todos los FP → precisión 1 hasta recall 0,6
    assert ballm.average_precision(gt, pred, conf, CAM.height, 15) == pytest.approx(0.6)
    # orden inverso: 20 FP primero, luego los 30 TP. La precisión k/(20+k) crece con k, así que
    # la envolvente monótona vale 30/50 = 0,6 en todo el recall [0, 0,6] → AP = 0,6 · 0,6
    inv = [1 - c if p is not None else 0 for c, p in zip(conf, pred, strict=True)]
    assert ballm.average_precision(gt, pred, inv, CAM.height, 15) == pytest.approx(0.36)


def test_ball_perfect_and_empty():
    uv, _ = sim_ball_uv(30)
    gt = [tuple(p) for p in uv]
    m = ballm.ball_metrics(gt, gt, CAM.height, conf=[1.0] * 30)
    assert m["f1@4px"] == m["ap@4px"] == 1.0 and m["pos_err_mean_px"] == 0.0
    none = ballm.ball_metrics(gt, [None] * 30, CAM.height, conf=[0.0] * 30)
    assert none["recall@15px"] == 0.0 and none["ap@15px"] == 0.0 and none["f1@15px"] == 0.0
    assert math.isnan(none["precision@15px"])  # sin predicciones la precisión no está definida
    assert math.isnan(none["pos_err_mean_px"])  # no calculable ≠ 0
    # sin GT con pelota: recall, F1 y AP no medibles (NaN → null), no 0
    no_gt = ballm.ball_metrics([None] * 30, gt, CAM.height, conf=[1.0] * 30)
    assert no_gt["precision@8px"] == 0.0
    assert math.isnan(no_gt["recall@8px"]) and math.isnan(no_gt["ap@8px"])


# --------------------------------------------------------------------------- eventos


def test_events_with_frame_tolerance_known_counts():
    _, sim_ev = sim_ball_uv(60)
    gt = [evm.Event(round(e.t * FPS), e.kind, (e.xyz[0], e.xyz[1])) for e in sim_ev]
    assert len(gt) >= 3, "el escenario necesita al menos 3 eventos"
    gt = gt[:3]
    pred = [
        evm.Event(gt[0].frame + 0, gt[0].kind, (gt[0].xy[0] + 0.3, gt[0].xy[1] + 0.4)),  # 0,5 m
        evm.Event(gt[1].frame + 2, gt[1].kind, gt[1].xy),  # justo en la tolerancia
        evm.Event(gt[2].frame + 3, gt[2].kind, gt[2].xy),  # fuera: FP + FN
        evm.Event(gt[2].frame, "hit"),  # tipo distinto: FP
    ]
    m = evm.match_events(gt, pred)
    assert (len(m.tp), len(m.fp), len(m.fn)) == (2, 2, 1)
    s = evm.event_metrics(gt, pred, fps=FPS)
    assert s["event_precision[all]"] == pytest.approx(2 / 4)
    assert s["event_recall[all]"] == pytest.approx(2 / 3)
    assert s["event_f1[all]"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))
    assert s["event_dt_mean_frames"] == pytest.approx(1.0)
    assert s["event_dt_mean_ms"] == pytest.approx(1000 / FPS)
    assert gt[0].kind == gt[1].kind == "bounce"  # el escenario empieza con dos botes
    assert s["bounce_err_mean_m"] == pytest.approx(0.25)  # (0,5 + 0) / 2


def test_events_hungarian_is_one_to_one():
    gt = [evm.Event(10, "hit"), evm.Event(12, "hit")]
    pred = [evm.Event(11, "hit")]  # una predicción no puede contar para dos GT
    m = evm.match_events(gt, pred)
    assert (len(m.tp), len(m.fp), len(m.fn)) == (1, 0, 1)
    # el húngaro evita el emparejamiento voraz que dejaría un GT sin pareja
    gt = [evm.Event(10, "hit"), evm.Event(13, "hit")]
    pred = [evm.Event(11, "hit"), evm.Event(12, "hit")]
    assert len(evm.match_events(gt, pred).tp) == 2


# --------------------------------------------------------------------------- tracking


@pytest.fixture(scope="module")
def gt_tracks():
    gt = rally(4.0)  # 120 fotogramas, 4 jugadores en coordenadas de pista
    ids = {"A": 1, "B": 2, "C": 3, "D": 4}
    n = len(gt["A"])
    return gt, ids, n


def _points_seq(gt, ids, n, pred_fn):
    seq = []
    for k in range(n):
        g_ids = [ids[p] for p in gt]
        g_xy = [gt[p][k] for p in gt]
        p_ids, p_xy = pred_fn(k)
        seq.append((g_ids, g_xy, p_ids, p_xy))
    return tracking.from_points(seq)


def test_tracking_perfect(gt_tracks):
    gt, ids, n = gt_tracks
    seq = _points_seq(gt, ids, n, lambda k: ([10 + ids[p] for p in gt], [gt[p][k] for p in gt]))
    m = tracking.tracking_metrics(seq)
    for k in ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "MOTP"):
        assert m[k] == pytest.approx(1.0), k
    assert m["IDSW"] == 0 and m["Frag"] == 0


def test_tracking_identity_swap_known_values(gt_tracks):
    """A y B intercambian el id predicho a mitad del clip (N = 120, swap en N/2)."""
    gt, ids, n = gt_tracks
    half = n // 2

    def pred(k):
        pid = {p: 10 + ids[p] for p in gt}
        if k >= half:
            pid["A"], pid["B"] = pid["B"], pid["A"]
        return [pid[p] for p in gt], [gt[p][k] for p in gt]

    m = tracking.tracking_metrics(_points_seq(gt, ids, n, pred))
    # IDF1: biyección óptima → IDTP = 2N (C, D) + N/2 + N/2 (A, B) = 3N de 4N
    assert m["IDF1"] == pytest.approx(0.75)
    assert m["IDSW"] == 2
    assert m["MOTA"] == pytest.approx(1 - 2 / (4 * n))
    # HOTA: detección perfecta; cada par TP de A/B tiene Ass-IoU = (N/2)/(N + N − N/2) = 1/3
    assert m["DetA"] == pytest.approx(1.0)
    assert m["AssA"] == pytest.approx((2 * n * 1 + 2 * n / 3) / (4 * n))
    assert m["HOTA"] == pytest.approx(math.sqrt(2 / 3))


@pytest.mark.parametrize("d, n_alpha_ok, matched", [(0.37, 12, True), (0.63, 7, False)])
def test_tracking_localization_threshold_known_values(gt_tracks, d, n_alpha_ok, matched):
    """Un jugador con error constante d: S = 1 − d/(2·0,5 m)."""
    gt, ids, n = gt_tracks
    a = {"A": gt["A"]}
    seq = _points_seq(a, ids, n, lambda k: ([7], [a["A"][k] + np.array([d, 0.0])]))
    m = tracking.tracking_metrics(seq)
    s = 1 - d
    # HOTA_α = 1 si S ≥ α (α = 0,05…0,95) y 0 si no
    assert m["HOTA"] == pytest.approx(n_alpha_ok / 19)
    # LocA como TrackEval: S en los α con TP y 1 en los α sin ningún TP
    assert m["LocA"] == pytest.approx((s * n_alpha_ok + (19 - n_alpha_ok)) / 19)
    if matched:  # d ≤ 0,5 m: CLEAR e IDF1 emparejan
        assert m["MOTA"] == pytest.approx(1.0) and m["IDF1"] == pytest.approx(1.0)
        assert m["MOTP"] == pytest.approx(s)
    else:  # d > 0,5 m: todo FN + FP
        assert m["MOTA"] == pytest.approx(-1.0) and m["IDF1"] == 0.0


def test_tracking_fragmentation_and_gap(gt_tracks):
    gt, ids, n = gt_tracks
    gap = range(40, 55)  # 15 fotogramas sin predicción de A; luego vuelve con el mismo id

    def pred(k):
        ps = [p for p in gt if not (p == "A" and k in gap)]
        return [10 + ids[p] for p in ps], [gt[p][k] for p in ps]

    m = tracking.tracking_metrics(_points_seq(gt, ids, n, pred))
    assert m["Frag"] == 1 and m["IDSW"] == 0
    assert m["MOTA"] == pytest.approx(1 - 15 / (4 * n))
    assert m["IDF1"] == pytest.approx(2 * (4 * n - 15) / (2 * (4 * n - 15) + 15))


def test_clear_continuity_prefers_previous_match():
    """Dos predicciones igual de cerca: se mantiene la del fotograma anterior (sin IDSW)."""
    s_eq = np.array([[0.8, 0.8]])
    seq = [tracking._frame([1], [7], [[0.9]]), tracking._frame([1], [7, 8], s_eq),
           tracking._frame([1], [8, 7], s_eq)]
    m = tracking.clear(seq)
    assert m["IDSW"] == 0 and m["CLR_TP"] == 3 and m["CLR_FP"] == 2


def test_frag_semantics_like_trackeval():
    one = [[1.0]]
    iou = np.eye(2)
    # (a) el tracker no emite nada en un fotograma: el fotograma se salta, no es fragmentación
    a = [tracking._frame([1], [7], one), tracking._frame([1], [], np.zeros((1, 0))),
         tracking._frame([1], [7], one)]
    assert tracking.clear(a)["Frag"] == 0
    # (b) GT ausente (oclusión anotada) mientras otros GT siguen: sí rompe su seguimiento
    b = [tracking._frame([1, 2], [7, 8], iou), tracking._frame([2], [8], one),
         tracking._frame([1, 2], [7, 8], iou)]
    assert tracking.clear(b)["Frag"] == 1


def test_box_iou_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 5, 5]])
    np.testing.assert_allclose(tracking.box_iou(a, b), [[1.0, 50 / 150, 0.0, 25 / 100]])


def test_tracking_empty_and_invalid():
    # sin GT no hay nada que medir: NaN (→ null), ni 0 ni 1
    assert all(math.isnan(v) for v in tracking.hota([]).values())
    assert math.isnan(tracking.identity([])["IDF1"]) and math.isnan(tracking.clear([])["MOTA"])
    only_pred = [tracking._frame([], [5], np.zeros((0, 1)))]
    assert math.isnan(tracking.clear(only_pred)["MOTA"])
    # GT sin predicciones: todo FN
    only_gt = [tracking._frame([1], [], np.zeros((1, 0)))] * 3
    m = tracking.tracking_metrics(only_gt)
    assert m["HOTA"] == 0 and m["MOTA"] == 0 and m["IDF1"] == 0
    with pytest.raises(ValueError, match="repetidos"):
        tracking.from_points([([1, 1], [[0, 0], [1, 1]], [], np.zeros((0, 2)))])


# --------------------------------------------------------------------------- estadística


def test_bootstrap_by_rally():
    # rallies idénticos → el IC degenera en el valor puntual
    same = np.tile([[8, 2, 2]], (5, 1))
    lo, hi = stats.bootstrap_ci(same, stats.f1_from_counts)
    assert lo == pytest.approx(0.8) and hi == pytest.approx(0.8)
    assert stats.bootstrap_ci(same[:1], stats.f1_from_counts) is None  # 1 rally: sin IC
    # rallies heterogéneos: el IC contiene el valor y es reproducible con la semilla
    rng = np.random.default_rng(1)
    g = np.c_[rng.integers(0, 20, 12), rng.integers(0, 5, 12), rng.integers(0, 5, 12)]
    point = stats.f1_from_counts(g.sum(0))
    ci = stats.bootstrap_ci(g, stats.f1_from_counts, seed=3)
    assert ci[0] < point < ci[1]
    assert ci == stats.bootstrap_ci(g, stats.f1_from_counts, seed=3)


def test_bootstrap_resamples_rallies_not_frames():
    """Con rallies muy distintos, remuestrear fotogramas daría un IC mucho más estrecho."""
    groups = ["r0"] * 100 + ["r1"] * 100 + ["r2"] * 100 + ["r3"] * 100
    tp = np.r_[np.ones(100), np.ones(100), np.zeros(100), np.zeros(100)]
    counts = np.c_[tp, 1 - tp, 1 - tp]
    _, by_rally = stats.group_sums(counts, groups)
    w_rally = np.diff(stats.bootstrap_ci(by_rally, stats.f1_from_counts))[0]
    w_frame = np.diff(stats.bootstrap_ci(counts, stats.f1_from_counts))[0]
    assert w_rally > 3 * w_frame


def test_latency_percentiles_after_warmup():
    warm = [1000.0] * 30  # 30 s de calentamiento lento que se descarta
    rest = list(np.arange(1.0, 101.0))  # 1…100 ms
    s = stats.latency_summary([warm + rest] * 3, warmup_s=30)
    assert s["p50"] == pytest.approx(np.percentile(rest, 50))
    assert s["p95"] == pytest.approx(np.percentile(rest, 95))
    assert s["p99"] == pytest.approx(np.percentile(rest, 99))
    assert s["n_samples"] == 100 and s["repetitions"] == 3
    # mediana de 3 repeticiones
    s3 = stats.latency_summary([[10] * 5, [20] * 5, [90] * 5], warmup_s=0)
    assert s3["p50"] == 20 and s3["fps_inverse_latency"] == pytest.approx(50)
    with pytest.raises(ValueError, match="calentamiento"):
        stats.latency_summary([[1.0] * 10], warmup_s=30)


# --------------------------------------------------------------------------- resultado


def _res(**kw):
    base = {
        "suite": "ball@v1", "dataset": "S0-synthetic@v1", "split": "test",
        "model": {"name": "sim-perfect", "license": "propia"}, "host": {"name": "ci"},
        "metrics": {"ball_f1@8px": resm.metric(0.5, (0.4, 0.6)),
                    "x": resm.metric(float("nan"))},
        "git": {"sha": "abc", "dirty": False},
    }
    base.update(kw)
    return resm.build_result(**base)


def test_result_status_and_nan():
    r = _res()
    assert r["schema"] == "padel-bench-result/v1"
    assert r["status"] == "incomplete" and "T-131" in r["notes"]  # sin manifiesto nunca es valid
    assert r["metrics"]["x"]["value"] is None  # NaN → null, no 0
    assert _res(manifest_verified=True)["status"] == "valid"
    nogit = _res(manifest_verified=True, git={"sha": None, "dirty": None})
    assert nogit["status"] == "incomplete" and "git" in nogit["notes"]
    # un valor fuera de su IC (posible con estadísticos sesgados) se avisa, no aborta
    assert "f1 fuera de su IC95" in _res(metrics={"f1": resm.metric(0.9, (0.1, 0.5))})["notes"]
    with pytest.raises(ValueError, match="IC95"):  # un IC invertido sí es un error
        _res(metrics={"f1": resm.metric(0.3, (0.5, 0.1))})
    dirty = _res(manifest_verified=True, git={"sha": "abc", "dirty": True})
    assert dirty["status"] == "invalid_environment" and "sin commit" in dirty["notes"]


def test_result_legacy_branch_goes_through_decide_status():
    """SC8: sin `checks`, un árbol sucio es `invalid_environment` (ADR-019), nunca `incomplete`."""
    r = _res(checks=None, manifest_verified=True, git={"sha": "abc", "dirty": True})
    assert r["status"] == "invalid_environment" and "sin commit" in r["notes"]
    assert resm.REASON_DIRTY in r["notes"]


def test_versioned_results_still_validate():
    """SC7: todo `benchmarks/results/*.json` versionado pasa `validate_result` (hoy puede no haber)."""
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
    for f in sorted(root.glob("*.json")) if root.is_dir() else []:
        resm.validate_result(json.loads(f.read_text(encoding="utf-8")))


def test_result_never_overwrites(tmp_path):
    r = _res()
    p1 = resm.write_result(tmp_path, r)
    p2 = resm.write_result(tmp_path, r)
    assert p1 != p2 and p1.exists() and p2.exists()
    assert json.loads(p1.read_text())["metrics"]["ball_f1@8px"]["ci95"] == [0.4, 0.6]


# --------------------------------------------------------------------------- extremo a extremo


def test_rally_ids():
    assert rally_ids([0, 5, 9, 10, 20], [[0, 9], [10, 15]]) == ["r0", "r0", "r0", "r1", "fuera"]
    with pytest.raises(ValueError):
        rally_ids([4], [[0, 5], [3, 8]])


def test_score_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: {"sha": "a" * 40, "dirty": False})
    """GT simulado y predicción con errores conocidos, en ficheros T-005, por la CLI."""
    gt_ball, pred_ball, conf = constructed_ball_case()
    pos = rally(2.0)  # 60 fotogramas
    ids = {"A": 1, "B": 2, "C": 3, "D": 4}
    base = make_frames(CAM, np.arange(60) / FPS, pos)
    gt_frames, pred_frames = [], []
    for k, f in enumerate(base):
        players = [PlayerDetection(p.bbox, 1.0, track_id=ids[n])
                   for p, n in zip(f.players, pos, strict=True)]
        gb = BallDetection(*gt_ball[k], 1.0) if gt_ball[k] is not None else None
        pb = BallDetection(*pred_ball[k], conf[k]) if pred_ball[k] is not None else None
        gt_frames.append(FrameDetections(k, f.t, players, gb))
        pred_players = [PlayerDetection(p.bbox, 0.9, track_id=100 + p.track_id) for p in players]
        pred_frames.append(FrameDetections(k, f.t, pred_players, pb))
    rallies = [[0, 29], [30, 59]]
    write_detections(tmp_path / "gt.jsonl",
                     DetectionsHeader(fps=FPS, image_size=(CAM.width, CAM.height),
                                      meta={"rallies": rallies}), gt_frames)
    write_detections(tmp_path / "pred.jsonl",
                     DetectionsHeader(fps=FPS, image_size=(CAM.width, CAM.height)), pred_frames)
    (tmp_path / "lat.json").write_text(json.dumps({"repetitions_ms": [[20.0] * 100] * 3}))
    out = tmp_path / "results"
    rc = main(["bench", "score", "--gt", str(tmp_path / "gt.jsonl"),
               "--pred", str(tmp_path / "pred.jsonl"), "--suite", "ball@v1",
               "--dataset", "S0-synthetic@v1", "--model", "sim-ruido", "--host", "ci",
               "--latency", str(tmp_path / "lat.json"), "--warmup-s", "0", "--out", str(out)])
    assert rc == 0
    (path,) = list(out.iterdir())
    res = json.loads(path.read_text())
    m = res["metrics"]
    assert m["ball_f1@4px"]["value"] == pytest.approx(0.2)
    assert m["ball_f1@8px"]["value"] == pytest.approx(0.4)
    assert m["ball_f1@15px"]["value"] == pytest.approx(0.6)
    lo, hi = m["ball_f1@8px"]["ci95"]  # 2 rallies → hay IC y contiene el valor
    assert lo <= 0.4 <= hi
    assert m["track_HOTA"]["value"] == pytest.approx(1.0)
    assert m["track_IDF1"]["value"] == pytest.approx(1.0)
    assert m["latency_ms"]["p95"] == pytest.approx(20.0)
    assert res["status"] == "incomplete"
    assert res["model"]["name"] == "sim-ruido" and res["git"]["sha"]


def _tiny_files(tmp_path, gt_header, pred_header, with_ball=True):
    uv, _ = sim_ball_uv(20)
    gt = [FrameDetections(k, k / FPS, [], BallDetection(*uv[k], 1.0) if with_ball else None)
          for k in range(20)]
    write_detections(tmp_path / "gt.jsonl", gt_header, gt)
    write_detections(tmp_path / "pred.jsonl", pred_header, gt)
    return tmp_path / "gt.jsonl", tmp_path / "pred.jsonl"


def test_score_rejects_mismatched_prediction_header(tmp_path):
    from padel.bench.score import score

    gh = DetectionsHeader(fps=FPS, image_size=(1280, 720))
    g, p = _tiny_files(tmp_path, gh, DetectionsHeader(fps=FPS, image_size=(1920, 1080)))
    with pytest.raises(ValueError, match="image_size"):
        score(g, p)
    g, p = _tiny_files(tmp_path, gh, DetectionsHeader(fps=25.0, image_size=(1280, 720)))
    with pytest.raises(ValueError, match="fps"):
        score(g, p)


def test_score_skips_what_cannot_be_measured(tmp_path):
    from padel.bench.score import score

    gh = DetectionsHeader(fps=FPS, image_size=(1280, 720))
    g, p = _tiny_files(tmp_path, gh, DetectionsHeader(fps=FPS, image_size=(1280, 720)))  # pelota sí, jugadores no
    m, info = score(g, p)
    assert m["ball_f1@4px"]["value"] == 1.0
    assert not any(k.startswith("track_") for k in m)
    assert info["skipped"] == ["tracking: el GT no tiene jugadores"]
    g, p = _tiny_files(tmp_path, gh, DetectionsHeader(fps=FPS, image_size=(1280, 720)), with_ball=False)
    m, info = score(g, p)
    assert not any(k.startswith("ball_") for k in m) and len(info["skipped"]) == 2


def test_score_events_ci_by_rally(tmp_path):
    from padel.bench.score import score

    gh = DetectionsHeader(fps=FPS, image_size=(1280, 720), meta={"rallies": [[0, 9], [10, 19]]})
    g, p = _tiny_files(tmp_path, gh, DetectionsHeader(fps=FPS, image_size=(1280, 720)))
    ev_gt = {"events": [{"frame": 2, "kind": "hit"}, {"frame": 6, "kind": "bounce"},
                        {"frame": 12, "kind": "hit"}, {"frame": 16, "kind": "bounce"}]}
    ev_pr = {"events": [{"frame": 3, "kind": "hit"}, {"frame": 6, "kind": "bounce"},
                        {"frame": 12, "kind": "hit"}, {"frame": 30, "kind": "bounce"}]}
    (tmp_path / "eg.json").write_text(json.dumps(ev_gt))
    (tmp_path / "ep.json").write_text(json.dumps(ev_pr))
    m, _ = score(g, p, events_gt=tmp_path / "eg.json", events_pred=tmp_path / "ep.json")
    # 3 TP, 1 FN (bote 16), 1 FP (bote 30, fuera de todo rally: cuenta pero no se remuestrea)
    assert m["event_f1[all]"]["value"] == pytest.approx(6 / 8)
    lo, hi = m["event_f1[all]"]["ci95"]
    # remuestreo de 2 rallies: r0 = (2 TP) → F1 1; r1 = (1 TP, 1 FN) → 2/3; mezcla → 0,8
    assert lo == pytest.approx(2 / 3) and hi == pytest.approx(1.0)


def test_git_info_sees_whole_tree_from_a_subdirectory(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    for d in ("sub", "benchmarks/results"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "sub" / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    git("add", "-A")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    assert resm.git_info(tmp_path / "sub")["dirty"] is False
    (tmp_path / "benchmarks/results/r.json").write_text("{}")  # los resultados no ensucian
    assert resm.git_info(tmp_path / "sub")["dirty"] is False
    (tmp_path / "b.txt").write_text("cambio fuera de sub")
    info = resm.git_info(tmp_path / "sub")
    assert info["dirty"] is True and info["sha"]
