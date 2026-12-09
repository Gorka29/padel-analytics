"""T-132: lectura de PT100 e identidad GT derivada (SC4-SC9). Datos sintéticos con la «cámara TV» de T-234."""

from __future__ import annotations

import numpy as np
import pytest
from player_scenarios import FPS, HOME, segment, times, wander
from pt100_synth import seconds, write_clip

from padel.bench import gt_identity as gi
from padel.bench import pt100, tracking
from padel.types import PLAYER_IDS

NAN2 = np.full(2, np.nan)


def load(synth):
    return pt100.load_clip(synth.hom, synth.pose, "Synth_1")


def idf1_vs_truth(clip, ident, truth, b_y=20.0):
    """IDF1 (en metros, 0,5 m) de la identidad derivada frente a la identidad verdadera del sintético."""
    seq = []
    for f in range(clip.lo, clip.hi + 1):
        pl = clip.frames.get(f, [])
        xy = {p.ann_id: pt100.to_ours(p.loc, b_y) for p in pl}
        lab = [(a, v) for a, v in ident.labels.get(f, {}).items() if v >= 0]
        tr = [(a, v) for a, v in truth[f].items() if v >= 0]
        seq.append(([v for _, v in tr], np.array([xy[a] for a, _ in tr]).reshape(-1, 2),
                    [v for _, v in lab], np.array([xy[a] for a, _ in lab]).reshape(-1, 2)))
    return tracking.identity(tracking.from_points(seq))["IDF1"]


def wrong_frames(clip, ident, truth):
    """Fotogramas con alguna etiqueta distinta de la identidad verdadera (la biyección buena es la identidad)."""
    return [f for f in range(clip.lo, clip.hi + 1)
            if any(truth[f][a] >= 0 and v != truth[f][a] for a, v in ident.labels.get(f, {}).items() if v >= 0)]


def min_pair_distance(xy):
    ids = list(xy)
    return min(float(np.linalg.norm(xy[a] - xy[b], axis=1).min()) for i, a in enumerate(ids) for b in ids[i + 1:])


# --------------------------------------------------------------------------------------------------- lectura


def test_load_clip_convencion_y_contadores(tmp_path):
    xy = wander(times(2.0), seed=1)
    clip = load(write_clip(tmp_path, xy))
    assert (clip.lo, clip.hi) == (0, 59)
    assert clip.image_size == (1920, 1080) and clip.extent == (0.0, 10.0, 0.0, 20.0)
    assert all(len(clip.frames[f]) == 4 for f in range(60))
    assert clip.counts["hom_duplicate_entries"] == 60 and clip.counts["pose_without_loc"] == 0
    assert clip.counts["loc_keys_without_pose"] == 0
    # el emparejamiento es por id de anotación: la entrada de homografía image_id = k + 2 lleva la imagen de pose k + 1
    assert clip.counts["hom_to_pose_image_id_offset"] == {"-1": 60} and clip.counts["hom_images"] == 60
    # con b_y = 20: location_m = (x, 20 − y) ⇒ de vuelta a nuestra pista coincide con la verdad (± ankle 8 cm)
    f = 10
    got = sorted(map(tuple, np.round(pt100.to_ours(np.array([p.loc for p in clip.frames[f]]), 20.0), 1)))
    want = sorted(map(tuple, np.round(np.array([xy[p][f] for p in PLAYER_IDS]), 1)))
    assert np.allclose(got, want, atol=0.4)  # el tobillo a 8 cm proyectado al suelo se desplaza ~0,3 m
    # la calibración que sale del clip lleva los píxeles a nuestra pista con b_y = 20
    calib = pt100.calibration(clip, 20.0)
    p = clip.frames[f][0]
    u = np.array([[(p.kps[15, 0] + p.kps[16, 0]) / 2, (p.kps[15, 1] + p.kps[16, 1]) / 2]])
    assert np.allclose(calib.to_court(u)[0], pt100.to_ours(p.loc, 20.0), atol=1e-6)
    shifted = pt100.calibration(clip, 19.0)  # b_y = 19 mueve la pista 1 m en y
    assert np.allclose(shifted.to_court(u)[0] - calib.to_court(u)[0], [0.0, -1.0], atol=1e-9)


def test_to_ours_y_to_pt_son_inversas():
    p = np.array([[3.0, 2.5], [7.0, 18.0]])
    assert np.allclose(pt100.to_ours(p, 20.0), [[3.0, 17.5], [7.0, 2.0]])
    assert np.allclose(pt100.to_pt(pt100.to_ours(p, 19.45), 19.45), p)


# --------------------------------------------------------------------------------------------------- SC4


def test_sc4_cuatro_jugadores_sin_cruces_identidad_exacta_y_sin_cortes(tmp_path):
    xy = wander(times(60.0), seed=2)
    assert min_pair_distance(xy) >= 1.5  # precondición del escenario
    s = write_clip(tmp_path, xy)
    clip = load(s)
    ident = gi.link(clip, "image", (20.0,))
    assert ident.cuts == []
    assert idf1_vs_truth(clip, ident, s.truth) == 1.0
    assert wrong_frames(clip, ident, s.truth) == []  # P1..P4 de wander son las etiquetas por la regla del tracker
    rep = gi.report(clip, ident, gi.link(clip, "metric"))
    assert rep["frames"] == 1800 and rep["frames_not_4_players"] == 0 and rep["frames_ambiguous_lt_1m"] == 0
    assert rep["cuts_total"] == 0 and rep["agreement_idf1_vs_metric_link"] == 1.0
    assert rep["seed_frame"] == 0


# --------------------------------------------------------------------------------------------------- SC5


def crossing_scenario(seconds_total=40.0):
    """Los dos de la pareja cercana (y los de la lejana) se acercan a 0,3 m en x y se separan por el mismo lado
    (toque y vuelta), varias veces. Los otros dos jugadores quedan lejos."""
    t = times(seconds_total)
    n = len(t)
    xy = {p: np.tile(HOME[p], (n, 1)).astype(float) for p in PLAYER_IDS}
    w = 2 * np.pi * 0.1
    for a, b, y in (("P1", "P2", 6.0), ("P3", "P4", 14.0)):
        sep = 4.0 - 3.7 * np.maximum(0.0, np.cos(w * t)) ** 6  # de 4 m a 0,3 m
        xy[a] = np.c_[5.0 - sep / 2, y + 0.2 * np.sin(w * t)]
        xy[b] = np.c_[5.0 + sep / 2, y - 0.2 * np.sin(w * t)]
    return xy


def test_sc5_cruces_de_companeros_con_ruido_en_keypoints(tmp_path):
    xy = crossing_scenario()
    assert 0.29 < min_pair_distance(xy) < 0.5  # el escenario sí llega a 0,3 m
    s = write_clip(tmp_path, xy, kp_sigma_px=2.0, seed=5)
    clip = load(s)
    ident = gi.link(clip, "image", (20.0,))
    assert idf1_vs_truth(clip, ident, s.truth) >= 0.99
    amb = set(gi.ambiguous_frames(clip))
    near_cut = {c.frame for c in ident.cuts}
    special = amb | near_cut
    mask = gi.exclusion_mask(clip.lo, clip.hi, special)
    for f in wrong_frames(clip, ident, s.truth):
        assert mask[f - clip.lo], f"fotograma {f} mal etiquetado lejos de un ambiguo o un corte"
    assert len(amb) > 50  # hubo cruces de verdad


# --------------------------------------------------------------------------------------------------- SC6


def side_change_scenario():
    """Las dos parejas cambian de lado (por carriles distintos) a los 10 s y se quedan 12 s."""
    t = times(40.0)
    n = len(t)
    a, b = seconds(10.0), seconds(13.0)
    lanes = {"P1": (2.0, 6.0, 14.0), "P2": (6.5, 6.0, 14.0), "P3": (3.5, 14.0, 6.0), "P4": (8.0, 14.0, 6.0)}
    xy = {}
    for p, (x, y0, y1) in lanes.items():
        col = np.empty((n, 2))
        col[:, 0] = x
        col[:a, 1], col[b:, 1] = y0, y1
        col[a:b, 1] = segment([y0, 0], [y1, 0], b - a)[:, 0]
        xy[p] = col
    return t, xy


def test_sc6_cambio_de_lado_conserva_p1_p4_y_detecta_dos_cambios(tmp_path):
    _t, xy = side_change_scenario()
    s = write_clip(tmp_path, xy)
    clip = load(s)
    ident = gi.link(clip, "image", (20.0,))
    assert idf1_vs_truth(clip, ident, s.truth) == 1.0
    assert wrong_frames(clip, ident, s.truth) == []
    ch = gi.side_changes(clip, ident, 20.0)
    assert sorted((c["team"], c["new_side"]) for c in ch) == [("T1", "far"), ("T2", "near")]
    # verdad: primer fotograma con los dos de la pareja en la otra mitad y |media − 10| ≥ 1
    for c in ch:
        a, b = ("P1", "P2") if c["team"] == "T1" else ("P3", "P4")
        far = c["new_side"] == "far"
        ya, yb = xy[a][:, 1], xy[b][:, 1]
        ok = ((ya > 10) & (yb > 10)) if far else ((ya < 10) & (yb < 10))
        ok &= np.abs((ya + yb) / 2 - 10) >= 1.0
        assert abs(c["frame"] - int(np.argmax(ok))) <= FPS  # ±1 s
    # el tracker daría los mismos cambios con b_y = 19 (el origen sólo mueve la red 1 m)
    assert len(gi.side_changes(clip, ident, 19.0)) == 2


# --------------------------------------------------------------------------------------------------- SC7


def test_sc7_huecos_cinco_personas_y_cortes_hueco(tmp_path):
    xy = wander(times(30.0), seed=4)
    a, b, c = 200, 400, 600  # tres tramos sin solape
    xy["P2"][b:b + 10] = np.nan  # 10 f sin un jugador
    extras = {k: [(-1.5, 9.0)] for k in range(c, c + 20)}  # 5.º jugador fuera de pista
    for p in xy:
        xy[p][a:a + 3] = np.nan  # 3 f sin jugadores
    s = write_clip(tmp_path, xy, extras=extras, seed=1)
    clip = load(s)
    ident = gi.link(clip, "image", (20.0,))
    not4 = gi.count_not4(clip)
    assert len(not4) == 33 and set(not4) == (
        set(range(a, a + 3)) | set(range(b, b + 10)) | set(range(c, c + 20)))
    hueco = [x.frame for x in ident.cuts if x.cause == "hueco"]
    assert a + 3 in hueco and b + 10 in hueco and c + 20 in hueco  # el primer fotograma tras cada hueco
    assert idf1_vs_truth(clip, ident, s.truth) >= 0.99
    for f in range(c, c + 20):  # el 5.º, sin etiqueta
        lab = ident.labels[f]
        extra = [aid for aid, i in s.truth[f].items() if i == -1]
        assert [lab[x] for x in extra] == [-1]
    rep = gi.report(clip, ident)
    assert rep["frames_not_4_players"] == 33 and rep["unlabeled_players"] == 20
    assert rep["players_per_frame_hist"] == {"0": 3, "3": 10, "4": 900 - 33, "5": 20}


# --------------------------------------------------------------------------------------------------- SC8


def test_sc8_semilla_tardia_y_pasada_hacia_atras(tmp_path):
    xy = wander(times(10.0), seed=6)
    xy["P3"][:100] = np.nan  # los primeros 100 f con 3 jugadores
    s = write_clip(tmp_path, xy)
    clip = load(s)
    ident = gi.link(clip, "image", (20.0,))
    assert ident.seed == 100
    assert all(len(clip.frames[f]) == 3 for f in range(100))
    assert idf1_vs_truth(clip, ident, s.truth) == 1.0
    near = [p for p in clip.frames[100] if pt100.to_ours(p.loc)[1] < 10]
    lab = ident.labels[100]
    first, second = sorted(near, key=lambda p: pt100.to_ours(p.loc)[0])
    assert (lab[first.ann_id], lab[second.ann_id]) == (0, 1)  # P1 la de menor x, P2 la otra
    assert {ident.labels[50][p.ann_id] for p in clip.frames[50]} == {0, 1, 3}


def test_semilla_exige_margen_con_todos_los_b_y(tmp_path):
    """Dos jugadores a ~0,8 m de la red con b_y = 20 quedan a ~0,3 m con b_y = 19,5: ese fotograma no sirve de
    semilla si se piden los dos orígenes."""
    t = times(2.0)
    n = len(t)
    xy = {p: np.tile(HOME[p], (n, 1)).astype(float) for p in PLAYER_IDS}
    xy["P3"][:30, 1] = 10.5
    xy["P4"][:30, 1] = 10.5
    clip = load(write_clip(tmp_path, xy))
    assert gi.seed_frame(clip, (20.0,))[0] == 0
    assert gi.seed_frame(clip, (20.0, 19.5))[0] == 30
    head = pt100.Pt100Clip("x", {k: v for k, v in clip.frames.items() if k < 30}, 0, 29, clip.H_pt,
                           clip.extent, clip.image_size, {})
    with pytest.raises(gi.NoSeedError):
        gi.seed_frame(head, (20.0, 19.5))


# --------------------------------------------------------------------------------------------------- SC9


def _fake_clip(rows):
    """Clip a mano: rows = lista por fotograma de posiciones PT100 (m); cajas y keypoints irrelevantes."""
    frames = {}
    k = 0
    for f, pts in enumerate(rows):
        pl = []
        for p in pts:
            k += 1
            pl.append(pt100.Player(k, np.array(p, float), np.array([0.0, 0, 10, 20]), np.zeros((17, 3))))
        if pl:
            frames[f] = pl
    return pt100.Pt100Clip("fake", frames, 0, len(rows) - 1, np.eye(3), (0, 10, 0, 20), (1920, 1080), {})


def test_sc9_ambiguos_y_ventanas_exactas():
    far = [(1.0, 2.0), (4.0, 2.0), (7.0, 17.0), (9.0, 17.0)]
    close = [(1.0, 2.0), (1.9, 2.0), (7.0, 17.0), (9.0, 17.0)]  # 0,9 m: ambiguo
    edge = [(1.0, 2.0), (2.0, 2.0), (7.0, 17.0), (9.0, 17.0)]  # 1,0 m exacto: no es < 1,0
    rows = [far] * 100
    for f in (0, 40, 41, 99):
        rows[f] = close
    rows[60] = edge
    rows[70] = far[:3]  # un fotograma con 3 jugadores
    clip = _fake_clip(rows)
    assert gi.ambiguous_frames(clip) == [0, 40, 41, 99]
    assert gi.count_not4(clip) == [70]
    mask = gi.exclusion_mask(0, 99, {0, 40, 41, 99, 70})
    want = np.zeros(100, bool)
    for a in (0, 40, 41, 99, 70):
        want[max(0, a - 15):min(99, a + 15) + 1] = True
    assert (mask == want).all()
    assert mask[:16].all() and not mask[16:25].any() and mask[25:].all()  # 0±15, y 40−15 … 99 sin huecos
    rep = gi.report(clip, gi.GTIdentity("image", 1, {}, []), None)
    assert rep["frames_ambiguous_lt_1m"] == 4 and rep["frames_not_4_players"] == 1
    assert rep["frames_excluded_by_windows"] == int(want.sum())


def test_enlace_metrico_y_de_imagen_coinciden_en_el_caso_facil(tmp_path):
    xy = wander(times(20.0), seed=9)
    s = write_clip(tmp_path, xy)
    clip = load(s)
    a, b = gi.link(clip, "image"), gi.link(clip, "metric")
    assert gi.agreement(clip, a, b) == 1.0
    with pytest.raises(ValueError, match="método"):
        gi.link(clip, "otro")
