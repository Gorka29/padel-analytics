"""T-243: modos de fallo del tracker con apariencia declarados en T-009 (puntos (1)–(13) del ROADMAP).

Un test por punto, con `padel.sim` como verdad. Los escenarios que descartan un punto (la medida ya cumple) quedan
como regresión; los que fallaron sin el arreglo se anotan en `docs/progress/T-243.md` con la cifra de «rojo antes».
"""

from __future__ import annotations

import copy
import functools
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from player_scenarios import (
    FPS,
    MEET_STOP_END,
    add_ankle_noise,
    add_descriptors,
    crossing,
    desc_latent,
    detections,
    identity_report,
    meet_and_stop,
    meet_twice,
    origin_report,
    partner_lost_near,
    partner_lost_near_t2_cross,
    prototype_cosines,
    rally,
    rival_hidden_at_net,
    rival_hidden_frames,
    rival_hidden_trace,
    rivals_at_net,
    times,
    wander,
)
from test_tracking_appearance import CROSS9, _together_then_apart
from test_tracking_players import SIDE_CHANGE_LANES, _crossing, _side_change_scenario

from padel.court import CourtCalibration
from padel.sim import Camera, player_bbox
from padel.tracking.players import _SEP_SPAN, PlayerTracker, _Episode
from padel.types import PLAYER_IDS, TEAMS


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def _hash(*arrs, decimals: int | None = None) -> str:
    """Huella de arrays. `decimals` redondea antes (+0.0 normaliza −0.0): `sin`/`cos` de libm difieren en 1 ulp
    (~1e-16) entre plataformas; a 8 decimales (1e-8 m, muy por debajo de cualquier efecto en el tracker) la huella
    es igual en macOS y Linux y sigue detectando cualquier cambio real de los valores por defecto."""
    m = hashlib.sha256()
    for a in arrs:
        a = np.asarray(a, float)
        if decimals is not None:
            a = np.round(a, decimals) + 0.0
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()[:16]


def _run(calib, frames, **kw) -> PlayerTracker:
    kw.setdefault("appearance", True)
    tr = PlayerTracker(calib, **kw)
    for fd in frames:
        tr.update(fd)
    return tr


# ---------------------------------------------------------------------- T-0: la infraestructura no cambia la salida
# Huellas de `meet_and_stop` (t + verdad) y de los descriptores `ruidosos` calculadas con la versión de `main`
# (constantes 15/30/30 y `desc_latent(i)`), semillas 0–4, redondeadas a 8 decimales (independiente de la
# plataforma: la huella exacta de bits difería en CI Linux por 1 ulp de `sin`/`cos`). Se recalcularon con el mismo
# código que antes daba las huellas exactas de `main` en local.
GOLDEN = {
    0: ("c72337138aa6898a", "5b192f46a758ef0d"),
    1: ("8d3cd2e0816c5858", "64b34027302c9ab7"),
    2: ("1a94181058c9e63f", "15d4be74731e94c8"),
    3: ("9e3f86c11d037c9a", "a668efae5af27f1b"),
    4: ("4742f842693d2917", "1e233e5286d306bb"),
}


@pytest.mark.parametrize("seed", range(5))
def test_t0_scenario_defaults_are_unchanged(cam, seed):
    """T-0: `meet_and_stop` y `add_descriptors(latents=None)` dan, a 30 fps, la salida de `main`."""
    t, truth = meet_and_stop(seed)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4, latents=None)
    emb = [d.embedding for fd in frames for d in fd.players]
    assert (_hash(t, *[truth[p] for p in sorted(truth)], decimals=8), _hash(emb, decimals=8)) == GOLDEN[seed]
    assert len(t) == 15 + 30 + 30 + 30 + 15
    t15, truth15 = meet_and_stop(seed, fps=15.0)
    assert len(t15) == round(0.5 * 15) * 2 + 15 + 15 + 15 and t15[1] == pytest.approx(1 / 15)
    assert len(next(iter(truth15.values()))) == len(t15)


# ---------------------------------------------------------------------- (12) F12: descriptor antipodal
def test_f12_antipodal_descriptor_does_not_poison_prototype(cam, calib):
    """F12: un track con `n_emb = 1` y prototipo `p` que recibe una detección aislada con `e = −p` no se
    llena de NaN: `p + (e − p)/2 = 0` y la normalización dividía por 0. No se aprende nada."""
    t, truth = meet_and_stop(0)
    frames = detections(cam, t, truth, shuffle_seed=0, tag_origin=True)
    tr = PlayerTracker(calib, appearance=True)
    tr.update(frames[0])
    assert tr.initialized
    track = tr.tracks["P1"]
    p = np.arange(1.0, 17.0)
    p /= np.linalg.norm(p)
    track.embedding, track.n_emb = p.copy(), 1
    far = {q: np.array([2.0 + 2.0 * i, 3.0 + 4.0 * i]) for i, q in enumerate(tr.tracks)}  # nadie cerca
    dets = [(np.array([5.0, 5.0]), 0.9, -p, (0, 0, 1, 1), True)]
    tr._learn(track, -p, 0, dets, far)
    assert np.isfinite(track.embedding).all()
    assert np.array_equal(track.embedding, p) and track.n_emb == 1
    assert abs(np.linalg.norm(track.embedding) - 1.0) < 1e-12


# ---------------------------------------------------------------------- (13) F13: aviso de `coinciden`
CONTAMINATED = {"appearance_sep_lo": 0.2, "swap_min_mean": 0.2}  # los valores de T-244


def _meet_contaminated(cam, seed, r=0):
    t, truth = meet_and_stop(seed)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "contaminado", seed + 1000 * r, 4, people_xy=[truth[p] for p in truth])
    return t, truth, frames


def test_f13_mates_stopped_together_keep_labels(cam, calib):
    """F13 (T-247, punto (13) de T-243), antes limitación conocida. `coinciden` 0 px con descriptores `contaminado`
    (0,2/0,2). Con los compañeros a 5–10 cm el coste de apariencia de descriptores ruidosos decidía la asignación
    entre ellos en cada fotograma y las etiquetas alternaban durante la parada (cada alternancia = un caso en la
    columna de hoy y nada en `origen`). Casos con `wrong > 0` o `switches > 0`, semillas 0–7, r = 0. Con
    `appearance_mate_neutral_m` por defecto (0,5): la apariencia no decide entre compañeros parados juntos y
    `app <= geo` (= 2). El rojo de antes queda fijado con `appearance_mate_neutral_m=0`: (8, 2)."""
    def cases(**kw):
        app = geo = 0
        for seed in range(8):
            _, truth, frames = _meet_contaminated(cam, seed)
            rep = identity_report(_run(calib, frames, **CONTAMINATED, **kw).result(), truth, far_m=1.0)
            app += rep["wrong"] > 0 or rep["switches"] > 0
            for fd in frames:
                for d in fd.players:
                    d.embedding = None
            rep = identity_report(_run(calib, frames).result(), truth, far_m=1.0)
            geo += rep["wrong"] > 0 or rep["switches"] > 0
        return app, geo

    app, geo = cases()
    assert geo == 2 and app <= geo, (app, geo)
    assert cases(appearance_mate_neutral_m=0.0) == (8, 2)


def _meet_noisy(cam, seed, mode="ruidosos"):
    t, truth = meet_and_stop(seed)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, mode, seed, 4)
    return add_ankle_noise(frames, 2.0, seed), truth


@pytest.mark.parametrize("seed", range(5))
def test_mate_neutral_has_no_effect_without_descriptors_or_appearance(cam, calib, seed):
    """E1: sin descriptores, o con descriptores y `appearance=False`, el parámetro no cambia la salida (no se
    llama a `_appearance_cost`): posiciones, cajas, `side_changes` y `swaps` idénticos con X = 0 y X = 0,5."""
    frames, _ = _meet_noisy(cam, seed)
    _same_result(_run(calib, frames, appearance=False, appearance_mate_neutral_m=0.0),
                 _run(calib, frames, appearance=False, appearance_mate_neutral_m=0.5))
    for fd in frames:
        for d in fd.players:
            d.embedding = None
    _same_result(_run(calib, frames, appearance_mate_neutral_m=0.0), _run(calib, frames, appearance_mate_neutral_m=0.5))


def _same_result(a, b):
    ra, rb = a.result(), b.result()
    for p in PLAYER_IDS:
        assert np.array_equal(ra.positions[p], rb.positions[p], equal_nan=True), p
        assert np.array_equal(ra.bboxes[p], rb.bboxes[p], equal_nan=True), p
    assert ra.side_changes == rb.side_changes and a.swaps == b.swaps


def _mate_tracker(calib, mate_gap=0.3, p2_proto=True, **kw):
    tr = PlayerTracker(calib, appearance=True, appearance_weight=2.0, **kw)
    eye = np.eye(4)
    for i, pid in enumerate(PLAYER_IDS):
        emb = None if (pid == "P2" and not p2_proto) else eye[i]
        tr.tracks[pid] = SimpleNamespace(pid=pid, embedding=emb, n_emb=30)
    pre = {"P1": np.array([5.0, 5.0]), "P2": np.array([5.0 + mate_gap, 5.0]),
           "P3": np.array([2.0, 15.0]), "P4": np.array([8.0, 15.0])}
    return tr, pre


_ALL = object()  # `admissible` por defecto: todo admisible


def _rows(tr, pre=None, absent=frozenset(), admissible=_ALL, dets=None):
    if dets is None:
        dets = [_det([1, 0.2, 0, 0]), _det([0.1, 1, 0, 0]), _det(None)]
    if admissible is _ALL:
        admissible = np.ones((len(PLAYER_IDS), len(dets)), bool)
    return tr._appearance_cost(list(PLAYER_IDS), dets, pre, absent, admissible)


def test_mate_neutral_equalizes_close_mates_and_keeps_rivals(calib):
    """U1: P1–P2 a 0,3 m (< 0,5): filas iguales = media de las filas sin neutralizar; P3, P4 intactas."""
    tr, pre = _mate_tracker(calib)
    raw = _rows(tr)  # pre_pos=None: sin neutralizar
    out = _rows(tr, pre)
    assert np.isfinite(out).all()
    assert not np.array_equal(raw[0], raw[1])  # el escenario distingue de verdad las dos filas
    assert np.array_equal(out[0], out[1])
    assert np.allclose(out[0], 0.5 * (raw[0] + raw[1]))
    assert np.array_equal(out[2:], raw[2:])


def test_mate_neutral_does_not_apply_far_absent_unset_or_disabled(calib):
    """U2: a 0,6 m, con P2 ausente, con `pre_pos=None` o con X = 0 la salida es la de X = 0."""
    tr, pre = _mate_tracker(calib)
    raw = _rows(tr)
    tr6, pre6 = _mate_tracker(calib, mate_gap=0.6)
    assert np.array_equal(_rows(tr6, pre6), raw)
    assert np.array_equal(_rows(tr, pre, absent={"P2"}), raw)
    assert np.array_equal(_rows(tr, None), raw)
    tr0, pre0 = _mate_tracker(calib, appearance_mate_neutral_m=0.0)
    assert np.array_equal(_rows(tr0, pre0), raw)
    assert np.array_equal(_rows(tr, pre, admissible=None), raw)  # sin máscara admisible: no se neutraliza


def _det_at(emb, xy):
    return (np.asarray(xy, float), 1.0, np.asarray(emb, float), None, True)


def test_mate_neutral_needs_two_overlapping_admissible_detections(calib):
    """U4: P1–P2 a 0,3 m. (a) una sola detección admisible para los dos (F1): decide la apariencia como con X = 0;
    (b) dos admisibles pero ya separadas 0,6 m (semilla 12): igual que X = 0; (c) dos admisibles a 0,3 m: filas iguales."""
    tr, pre = _mate_tracker(calib)
    pos = [(0, 0), (0, 0), (0, 0)]
    dets = [_det_at([1, 0.2, 0, 0], pos[0]), _det_at([0.1, 1, 0, 0], pos[1]), _det_at([0, 0, 1, 0.3], pos[2])]
    raw = _rows(tr, dets=dets)
    one = np.ones((4, 3), bool)
    only0 = one.copy()
    only0[0, 1:] = False  # la fila de P1 sólo admite la columna 0; la de P2, las tres
    assert np.array_equal(_rows(tr, pre, admissible=only0, dets=dets), raw)
    far = [_det_at(d[2], xy) for d, xy in zip(dets, [(0, 0), (0.6, 0), (3, 0)])]
    assert np.array_equal(_rows(tr, pre, dets=far), _rows(tr, dets=far))
    near = [_det_at(d[2], xy) for d, xy in zip(dets, [(0, 0), (0.3, 0), (3, 0)])]
    out = _rows(tr, pre, dets=near)
    assert np.array_equal(out[0], out[1]) and not np.array_equal(out[0], _rows(tr, dets=near)[0])


def test_mate_neutral_with_a_mate_without_prototype_still_equalizes(calib):
    """U3: P2 sin prototipo (fila 0): las filas de P1 y P2 son iguales entre sí (= ½ fila de P1)."""
    tr, pre = _mate_tracker(calib, p2_proto=False)
    raw = _rows(tr)
    out = _rows(tr, pre)
    assert np.array_equal(out[0], out[1])
    assert np.allclose(out[0], 0.5 * raw[0])


# ---------------------------------------------------------------------- (2) F2: punto de cambio y huecos de evidencia
def test_f2_no_scenario_exercises_gap_before_change_point(cam, calib):
    """F2 (T-243 (2)): `crossing(d, 1,8)`, d ∈ {0,6; 0,7; 0,8}, el de detrás ocluido 15 fotogramas, 2 px,
    `appearance_weight=0`, semillas 0–19, r = 0–3. El criterio pide ≥ 3 ejecuciones con un intercambio decidido y
    un hueco ≥ 3 fotogramas sin evidencia justo antes de `s*`. Medido: la corrección no llega a decidir ningún
    intercambio en las 240 ejecuciones (la geometría ya mantiene las etiquetas: `origin` 0 también sin apariencia),
    así que NO hay escenario que ejerza el punto: se anota «sin escenario que lo ejerza» y no se toca el código."""
    swaps = geo_origin = 0
    for d in (0.6, 0.7, 0.8):
        t, truth, k = crossing(d, 1.8)
        obs = {p: v.copy() for p, v in truth.items()}
        for back in ("P2", "P4"):
            obs[back][k - 7 : k + 8] = np.nan
        for seed in range(20):
            frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=seed, tag_origin=True), 2.0, seed)
            geo_origin += origin_report(_run(calib, frames, appearance=False).result(), frames, truth)["origin"]
            for r in range(4):
                fr = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
                add_descriptors(fr, "ruidosos", seed + 1000 * r, 4)
                add_ankle_noise(fr, 2.0, seed)
                swaps += len(_run(calib, fr, appearance_weight=0.0).swaps)
    assert geo_origin == 0, geo_origin
    assert swaps == 0, swaps  # < 3 ejecuciones con intercambio y hueco: el punto no tiene escenario que lo ejerza


# ---------------------------------------------------------------------- (11) F11: solape en imagen sin cercanía en pista
def _box_iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_f11_known_limitation_boxes_overlap_without_being_close_on_court(cam, calib):
    """F11, LIMITACIÓN CONOCIDA (T-243 (11), sin corrección: ver `docs/progress/T-243.md`). T2 al fondo (y = 17), con
    1,5 m de separación en `y` al cruzarse (> `swap_amb_m`: no hay episodio por distancia) pero con las cajas
    solapadas en la imagen (IoU máx. ≈ 0,45) y el de detrás ocluido 8 fotogramas: con apariencia, `origin` > 0 en
    alguna semilla (geometría sola: 0; medido: 73 fotogramas con `ruidosos` y 146 con `contaminado` sumados en 0–19).

    La variante declarada (abrir y mantener el episodio también con las cajas solapadas) NO lo arregla: el episodio
    se abre (fotograma 56) pero no recoge evidencia (0 fotogramas con los dos compañeros asignados con descriptor: el
    de detrás queda sin detección asignada mientras su etiqueta va en la del de delante), así que no decide. Se
    revirtió. Cuando haya un arreglo, este test debe invertirse (`origin` 0)."""
    t, truth, k = crossing(1.5, 1.8, ys=(6.0, 17.0))
    iou = max(_box_iou(player_bbox(cam, truth["P3"][i]), player_bbox(cam, truth["P4"][i])) for i in range(len(t)))
    assert iou > 0.3, iou
    obs = {p: v.copy() for p, v in truth.items()}
    for back in ("P2", "P4"):
        obs[back][k - 4 : k + 4] = np.nan
    total = geo_total = 0
    for seed in range(20):
        total += sum(origin for origin, _tr, _ in _app_runs(cam, calib, t, truth, obs, seed))
        frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=seed, tag_origin=True), 2.0, seed)
        geo_total += origin_report(_run(calib, frames, appearance=False).result(), frames, truth)["origin"]
    assert geo_total == 0 and total > 0, (geo_total, total)


# ---------------------------------------------------------------------- (3) F3: corrección sólo entre compañeros
def _app_runs(cam, calib, t, truth, obs, seed, noise=2.0, **extra):
    """`origin` con `ruidosos` y con `contaminado` (r = 0–7, 0,2/0,2) del escenario dado; una lista de enteros.
    `extra` se fusiona con los parámetros de cada modo (T-253: `swap_geo=True`)."""
    out = []
    for mode, reals, kw in (("ruidosos", 1, {}), ("contaminado", 8, CONTAMINATED)):
        for r in range(reals):
            frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
            add_descriptors(frames, mode, seed + 1000 * r, 4, people_xy=[truth[p] for p in truth])
            add_ankle_noise(frames, noise, seed)
            tr = _run(calib, frames, **{**kw, **extra})
            out.append((origin_report(tr.result(), frames, truth)["origin"], tr, frames))
    return out


def test_f3a_rivals_crossing_at_the_net_are_not_swapped(cam, calib):
    """F3a: P2 (y = 9,6) y P3 (y = 10,4) se cruzan en `x` con P3 ocluido 10 fotogramas. El intercambio sólo se
    corrige entre compañeros (invariante): entre rivales lo evitan `net_cross_penalty`, la separación en `y` y el coste
    por fotograma. `origin` 0 en las 20 semillas con apariencia (2 px), con las dos clases de descriptores."""
    t, truth, obs, _ = rivals_at_net()
    for seed in range(20):
        for origin, tr, _ in _app_runs(cam, calib, t, truth, obs, seed):
            assert origin == 0, (seed, origin)
            assert not any(team not in TEAMS for team, _, _ in tr.swaps)  # sólo se intercambian parejas


def _f3b_scenario():
    """`same_side_outside` de `test_tracking_players` con, en cada cruce entre rivales, el de detrás (mayor `y`)
    ocluido 6 fotogramas."""
    t, truth, cross_t = _side_change_scenario(SIDE_CHANGE_LANES["same_side_outside"])
    obs = {p: v.copy() for p, v in truth.items()}
    n_occ = 0
    for a in ("P1", "P2"):
        for b in ("P3", "P4"):
            d = np.linalg.norm(truth[a] - truth[b], axis=1)
            k = int(np.argmin(d))
            if d[k] < 2.0:
                behind = a if truth[a][k][1] > truth[b][k][1] else b
                obs[behind][k - 3 : k + 3] = np.nan
                n_occ += 1
    return t, truth, obs, cross_t, n_occ


def _rival_origin(tr, frames) -> int:
    """Fotogramas en que una identidad lleva la detección de un RIVAL (otra pareja) o de alguien que no es jugador."""
    res = tr.result()
    team = {p: i // 2 for i, p in enumerate(PLAYER_IDS)}
    n = 0
    for k, fd in enumerate(frames):
        for i, pid in enumerate(PLAYER_IDS):
            bb = res.bboxes[pid][k]
            if np.isnan(bb).any():
                continue
            hit = next(d for d in fd.players if np.allclose(d.bbox, bb, rtol=0, atol=1e-9))
            n += hit.track_id >= 4 or team[PLAYER_IDS[hit.track_id]] != team[pid]
    return n


def _f3b_delays(tr, cross_t) -> dict[str, float]:
    return {c.team: c.t - cross_t[c.team] for c in tr.side_changes}


def _f3b_geo(cam, calib, seed, t, truth, obs):
    frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=seed, tag_origin=True), 2.0, seed)
    return _run(calib, frames, appearance=False), frames


def test_f3b_rivals_crossing_during_side_change(cam, calib):
    """F3b: el cambio de lado por el mismo carril exterior (las dos parejas se cruzan entre sí) con el de detrás de
    cada cruce entre rivales ocluido 6 fotogramas, semillas 0-2.

    ACEPTACION (T-248 (a'), (b'), (c')): con geometria y con las 9 realizaciones de apariencia, el cambio de lado de
    T1 y de T2 a +-1 s de `cross_t` y 0 fotogramas con la deteccion de un rival; con geometria, la suma de `origen`
    entre companeros de las semillas 0-2 <= 830 (`main` 800; medido 813: retroceso aceptado, cruces A y C: T-253)."""
    t, truth, obs, cross_t, n_occ = _f3b_scenario()
    assert n_occ >= 2
    geo_origin = 0
    for seed in range(3):
        tr, frames = _f3b_geo(cam, calib, seed, t, truth, obs)
        geo_origin += origin_report(tr.result(), frames, truth)["origin"]
        delay = _f3b_delays(tr, cross_t)
        assert set(delay) == {"T1", "T2"}, (seed, delay)
        assert all(abs(d) <= 1.0 for d in delay.values()), (seed, delay)
        assert _rival_origin(tr, frames) == 0, seed
        for _origin, tr, frames in _app_runs(cam, calib, t, truth, obs, seed):
            delay = _f3b_delays(tr, cross_t)
            assert set(delay) == {"T1", "T2"}, (seed, delay)
            assert all(abs(d) <= 1.0 for d in delay.values()), (seed, delay)
            assert _rival_origin(tr, frames) == 0, seed
    assert geo_origin <= 830, geo_origin


# `origen` y `_rival_origin` de `main` (5705fa4), geometria, 2 px, semillas 3-9 (T-248, M1).
MAIN_F3B_ORIGIN_3_9 = 5612
MAIN_F3B_RIVAL_3_9 = {3: 0, 4: 734, 5: 734, 6: 0, 7: 0, 8: 0, 9: 0}


def test_f3b_reserve_seeds_3_to_9(cam, calib):
    """Reserva de QA (T-248 (d')): semillas 3-9 con geometria. Cambio de lado de T1 y T2 a +-1 s, suma de `origen`
    <= la de `main` (5612) y `_rival_origin` por semilla <= `main`."""
    t, truth, obs, cross_t, _ = _f3b_scenario()
    total = 0
    for seed in range(3, 10):
        tr, frames = _f3b_geo(cam, calib, seed, t, truth, obs)
        total += origin_report(tr.result(), frames, truth)["origin"]
        delay = _f3b_delays(tr, cross_t)
        assert set(delay) == {"T1", "T2"} and all(abs(d) <= 1.0 for d in delay.values()), (seed, delay)
        assert _rival_origin(tr, frames) <= MAIN_F3B_RIVAL_3_9[seed], seed
    assert total <= MAIN_F3B_ORIGIN_3_9, total


def test_occlusion_mark_ignores_detections_assigned_in_previous_frame(cam, calib):
    """SC-p (T-255), F3b semilla 2: en el fotograma 324 P2 queda ocluido sin asignar y la unica deteccion libre fuera
    de las lineas es el propio P2 (asignado en el fotograma anterior, sin asignar justo en el de la perdida): no es
    una persona «persistente» y `free_outside` sale vacia. Sin el filtro saldria [P2] y el cambio de lado de T1 se
    quedaria sin hacer (M2 del diseno)."""
    t, _truth, obs, cross_t, _ = _f3b_scenario()
    frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=2, tag_origin=True), 2.0, 2)
    tr = PlayerTracker(calib, appearance=False)
    for k, fd in enumerate(frames[:325]):
        tr.update(fd)
    p2 = tr.tracks["P2"]
    assert p2.occluded and p2.last_t < frames[324].t
    assert p2.free_outside == []
    full = _run(calib, frames, appearance=False)
    assert set(_f3b_delays(full, cross_t)) == {"T1", "T2"}


# T-253: `origen` y `_rival_origin` de F3b con geometría, 2 px, semillas 0-9, en `main` con T-254 y T-255 (7378692),
# ANTES de la corrección geométrica entre compañeros (medidos al abrir T-253; `docs/progress/T-253.md`).
T253_BASE_ORIGIN = {0: 686, 1: 127, 2: 0, 3: 693, 4: 3, 5: 1513, 6: 125, 7: 1, 8: 126, 9: 794}
T253_BASE_RIVAL = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0}


def _f3b_geo_kw(cam, calib, seed, **kw):
    t, truth, obs, cross_t, _ = _f3b_scenario()
    frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=seed, tag_origin=True), 2.0, seed)
    return _run(calib, frames, appearance=False, **kw), frames, truth, cross_t


def test_f3b_geometric_partner_crossings_seeds_0_2(cam, calib):
    """SC-1, SC-4 (T-253 (a), (c)): los cruces A (adelantamiento a 0,15 m) y C (0,27 m) entre compañeros sin oclusión
    ya no dejan etiquetas cruzadas: con geometría, Sigma `origen` de las semillas 0-2 <= 80 (medido 0; base 813) y
    ninguna semilla por encima de la base. El cambio de lado de T1 y T2 a +-1 s y 0 fotogramas con un rival."""
    total = 0
    for seed in range(3):
        tr, frames, truth, cross_t = _f3b_geo_kw(cam, calib, seed, swap_geo=True)
        origin = origin_report(tr.result(), frames, truth)["origin"]
        assert origin <= T253_BASE_ORIGIN[seed], (seed, origin)
        total += origin
        delay = _f3b_delays(tr, cross_t)
        assert set(delay) == {"T1", "T2"} and all(abs(d) <= 1.0 for d in delay.values()), (seed, delay)
        assert _rival_origin(tr, frames) == 0, seed
    assert total <= 80, total


def test_f3b_geometric_partner_crossings_with_appearance(cam, calib):
    """SC-2, SC-4 (T-253 (a)): con apariencia (9 realizaciones x semillas 0-2) ninguna ejecucion queda por encima de la
    geometria de su semilla (medido 0 en las 27; base: 130 > 127 en dos de la semilla 1)."""
    t, truth, obs, cross_t, _ = _f3b_scenario()
    for seed in range(3):
        tr, frames, _, _ = _f3b_geo_kw(cam, calib, seed, swap_geo=True)
        geo = origin_report(tr.result(), frames, truth)["origin"]
        for origin, tr, frames in _app_runs(cam, calib, t, truth, obs, seed, swap_geo=True):
            assert origin <= geo, (seed, origin, geo)
            delay = _f3b_delays(tr, cross_t)
            assert set(delay) == {"T1", "T2"} and all(abs(d) <= 1.0 for d in delay.values()), (seed, delay)
            assert _rival_origin(tr, frames) == 0, seed


def test_f3b_geometric_partner_crossings_reserve_3_9(cam, calib):
    """SC-3, SC-4 (T-253 (b)): reserva 3-9: `origen` por semilla <= la base, Sigma <= la mitad de la base (3255; medido
    720), `_rival_origin` por semilla <= la base y el cambio de lado a +-1 s."""
    total = 0
    for seed in range(3, 10):
        tr, frames, truth, cross_t = _f3b_geo_kw(cam, calib, seed, swap_geo=True)
        origin = origin_report(tr.result(), frames, truth)["origin"]
        assert origin <= T253_BASE_ORIGIN[seed], (seed, origin)
        total += origin
        delay = _f3b_delays(tr, cross_t)
        assert set(delay) == {"T1", "T2"} and all(abs(d) <= 1.0 for d in delay.values()), (seed, delay)
        assert _rival_origin(tr, frames) <= T253_BASE_RIVAL[seed], seed
    base = sum(T253_BASE_ORIGIN[s] for s in range(3, 10))
    assert total <= base // 2, (total, base)


def test_f3b_without_geometric_correction_keeps_main_errors(cam, calib):
    """SC-mec (T-253): con `swap_geo=False` el tracker es el de `main` y los errores de los cruces A y C siguen ahi
    (Sigma `origen` semillas 0-2 = 813 >= 800): sin el cambio, SC-1 falla."""
    total = 0
    for seed in range(3):
        tr, frames, truth, _ = _f3b_geo_kw(cam, calib, seed, swap_geo=False)
        total += origin_report(tr.result(), frames, truth)["origin"]
    assert total >= 800, total


def test_f3b_default_tracker_keeps_main_errors(cam, calib):
    """SC-a2 (T-253 (a)): `PlayerTracker(calib)` por defecto (sin `swap_geo`) da, por semilla 0-9, el `origen` de `main`
    (`T253_BASE_ORIGIN`): la corrección geométrica no cambia nada si no se pide."""
    for seed in range(10):
        tr, frames, truth, _ = _f3b_geo_kw(cam, calib, seed)
        assert origin_report(tr.result(), frames, truth)["origin"] == T253_BASE_ORIGIN[seed], seed


def test_default_path_never_runs_geometric_code(cam, calib, monkeypatch):
    """SC-a3 (T-253 (a)): con la configuración por defecto, sin y con apariencia (`ruidosos`), no se ejecuta ni
    `_update_geo_episodes` ni `_geo_close` (F3b, semilla 0)."""

    def boom(*a, **k):
        raise AssertionError("camino geométrico ejecutado con swap_geo apagada")

    monkeypatch.setattr(PlayerTracker, "_geo_close", boom)
    monkeypatch.setattr(PlayerTracker, "_update_geo_episodes", boom)
    t, truth, obs, _, _ = _f3b_scenario()
    tr, _, _, _ = _f3b_geo_kw(cam, calib, 0)
    assert tr.swap_geo is False
    frames = detections(cam, t, obs, shuffle_seed=0, tag_origin=True)
    add_descriptors(frames, "ruidosos", 1000, 4, people_xy=[truth[p] for p in truth])
    add_ankle_noise(frames, 2.0, 0)
    tr = PlayerTracker(calib, appearance=True)
    for fd in frames:
        tr.update(fd)
    tr.result()


def test_f3b_mechanism_occluded_track_gets_the_longer_window(cam, calib):
    """SC-a3, semilla 0: en el fotograma 328 el track de T1 perdido con la caja solapada con la de otro jugador
    queda marcado `occluded`; con `occluded_max_gap_s` = `outside_max_gap_s` (el tracker de `main`) el cambio de
    lado de T1 se retrasa mas de 1 s."""
    t, _truth, obs, cross_t, _ = _f3b_scenario()
    frames = add_ankle_noise(detections(cam, t, obs, shuffle_seed=0, tag_origin=True), 2.0, 0)
    tr = PlayerTracker(calib, appearance=False)
    marked = False
    for k, fd in enumerate(frames):
        tr.update(fd)
        if k == 328:
            marked = any(tr.tracks[p].occluded and tr.tracks[p].last_t < fd.t for p in ("P1", "P2"))
    assert marked
    before = _run(calib, frames, appearance=False, occluded_max_gap_s=0.2)
    assert _f3b_delays(before, cross_t)["T1"] > 1.0


# ---------------------------------------------------------------------- (4) F4: una pareja con la misma ropa
def _cross9_same_clothes(cam, mode="ruidosos"):
    """CROSS9 (`test_tracking_appearance.py`) con P1 = P2 (la misma ropa) y P3, P4 distintos."""
    t, truth, k = _crossing(CROSS9["depth_gap"], CROSS9["cross_s"])
    obs = {p: v.copy() for p, v in truth.items()}
    for back in ("P2", "P4"):
        obs[back][k - CROSS9["occ"] // 2 : k + CROSS9["occ"] // 2] = np.nan
    s = CROSS9["seed"]
    frames = detections(cam, t, obs, shuffle_seed=s, tag_origin=True)
    latents = np.array([desc_latent(0), desc_latent(0), desc_latent(2), desc_latent(3)])
    add_descriptors(frames, mode, s, 4, latents=latents)
    return truth, add_ankle_noise(frames, 2.0, s)


def test_f4_known_limitation_global_gate_with_one_team_in_same_clothes(cam, calib):
    """F4, LIMITACIÓN CONOCIDA (T-243 (4), sin corrección: ver `docs/progress/T-243.md`). T1 con la misma ropa
    (separación de prototipos ≈ 0,37, justo sobre `appearance_sep_lo` 0,3) y T2 distinta. La puerta GLOBAL por la
    separación mínima atenúa la apariencia también para T2 y el cruce ocluido de P3/P4 (CROSS9) se intercambia como
    con la geometría sola (`origin` 78 con apariencia y con geometría; 0 con T1 distinta).

    El arreglo declarado (peso por fila) deja `origin` 0 y pasa T-B2, pero enciende la apariencia con ruido puro: el
    control (d) de T-244 (`no_informativos_ruido`) da `coinciden` 0 px media 0,125 > geometría 0, y empeora una celda
    de A4 (`coinciden` 0 px, casos con error 19,125 → 19,875): se revirtió. Cuando haya un arreglo que cumpla los
    controles, este test debe invertirse (`origin` 0)."""
    truth, frames = _cross9_same_clothes(cam)
    geo = origin_report(_run(calib, frames, appearance=False).result(), frames, truth)["origin"]
    assert geo > 0  # la geometría falla en CROSS9
    rep = origin_report(_run(calib, frames).result(), frames, truth)
    assert rep["origin"] == geo and rep["ambiguous"] == 0, rep


# ---------------------------------------------------------------------- (6) F6: prototipo contaminado
F6_SEEDS = (0, 5, 7, 8, 11, 12)  # el primer encuentro intercambia con la geometría sola (medido en 0–19)


def _f6_run(cam, calib, seed):
    t, truth, obs, k2 = meet_twice(seed)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    add_ankle_noise(frames, 2.0, seed)
    geo = _run(calib, frames, appearance_weight=0.0, swap_amb_m=0.0)
    first = SimpleNamespace(bboxes={p: v[:k2] for p, v in geo.result().bboxes.items()})
    geo_first = origin_report(first, frames[:k2], {p: v[:k2] for p, v in truth.items()})["origin"]
    tr = PlayerTracker(calib, appearance=True, appearance_weight=0.0)
    proto = None
    for k, fd in enumerate(frames):
        if k == k2:
            proto = tr.tracks["P1"].embedding.copy()
        tr.update(fd)
    last = slice(len(t) - round(FPS), len(t))
    res = SimpleNamespace(bboxes={p: v[last] for p, v in tr.result().bboxes.items()})
    origin_last = origin_report(res, frames[last], {p: v[last] for p, v in truth.items()})["origin"]
    margin = float(proto @ desc_latent(0) - proto @ desc_latent(1))  # > 0: P1 sigue pareciéndose a su persona
    return geo_first, margin, origin_last


@pytest.mark.parametrize("seed", F6_SEEDS)
def test_f6_known_limitation_poisoned_prototype_after_undecided_swap(cam, calib, seed):
    """F6, LIMITACIÓN CONOCIDA (T-243 (6), sin corrección: ver `docs/progress/T-243.md`). El primer encuentro
    intercambia a P1/P2 (la geometría sola) y P2 queda oculto 0,6 s al separarse: la evidencia posterior
    (< `swap_min_obs_s`) no decide. P1 aprende 3 s de la persona equivocada y su prototipo acaba más cerca de ella
    (margen < 0 al empezar el 2.º encuentro) y el tracker arrastra el error (`origin` > 0 en el último 1 s en
    las 6 semillas).

    El arreglo declarado (aprender sólo si `e·p_propio ≥ e·p_compañero` con los dos prototipos maduros) deja
    (a) > 0 y (b) = 0 en las 6 semillas, pero rompe T-B2 (`no_informativos_ruido`: con ruido puro los prototipos
    divergen y la apariencia se enciende) y empeora `coinciden` (A4): se revirtió. Este test fija lo medido; cuando
    haya un arreglo que cumpla A1–A5 debe invertirse (margen > 0 y `origin` 0)."""
    geo_first, margin, origin_last = _f6_run(cam, calib, seed)
    assert geo_first > 0  # el escenario ejerce el fallo
    assert margin < 0, margin
    assert origin_last > 0, origin_last


def _f8_origin(cam, calib, gap, seed, mode, **kw):
    """`origin` en los 2 primeros s de `_together_then_apart(gap)` con descriptores `mode`."""
    t, truth = _together_then_apart(gap)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, mode, seed, 4, people_xy=[truth[p] for p in truth])
    add_ankle_noise(frames, 2.0, seed)
    tr = _run(calib, frames, **kw)
    k = round(2.0 * FPS)
    sl = SimpleNamespace(bboxes={p: v[:k] for p, v in tr.result().bboxes.items()})
    return origin_report(sl, frames[:k], {p: v[:k] for p, v in truth.items()})["origin"]


@pytest.mark.parametrize("mode", ["ruidosos", "contaminado", "no_informativos_ruido"])
@pytest.mark.parametrize("gap", [0.3, 0.6])
def test_f8_immature_prototypes_do_not_hurt_the_first_seconds(cam, calib, gap, mode):
    """F8: compañeros juntos desde el fotograma 0 (prototipos de 1 observación, apenas distintos entre sí):
    la apariencia no empeora la geometría en los 2 primeros s, en ninguna semilla 0–19."""
    kw = CONTAMINATED if mode == "contaminado" else {}
    for seed in range(20):
        geo = _f8_origin(cam, calib, gap, seed, "ninguno")
        app = _f8_origin(cam, calib, gap, seed, mode, **kw)
        assert app <= geo, (mode, gap, seed, app, geo)


# ---------------------------------------------------------------------- (5) F5: procesamiento por trozos
def _rally_frames(cam, seconds=60.0):
    truth = dict(zip(PLAYER_IDS, rally(seconds).values(), strict=True))
    t = times(seconds)
    frames = detections(cam, t, truth, shuffle_seed=3, tag_origin=True)
    add_descriptors(frames, "ruidosos", 3, 4)
    return truth, add_ankle_noise(frames, 1.0, 3)


def test_f5_chunked_feed_of_one_tracker_equals_one_pass(cam, calib):
    """F5: `PlayerTracker` es un objeto de FLUJO CONTINUO (prototipos, episodios y `_emb_dim` viven en él). Si el
    llamador trocea el vídeo, alimenta el mismo objeto: dos mitades con `result()` entre medias dan exactamente la
    salida de una pasada. (Un tracker nuevo por trozo pierde el estado: ver el diario.)"""
    truth, frames = _rally_frames(cam)
    one = _run(calib, frames)
    half = len(frames) // 2
    two = PlayerTracker(calib, appearance=True)
    for fd in frames[:half]:
        two.update(fd)
    two.result()
    for fd in frames[half:]:
        two.update(fd)
    a, b = one.result(), two.result()
    assert np.array_equal(a.times, b.times) and a.side_changes == b.side_changes and one.swaps == two.swaps
    for p in PLAYER_IDS:
        assert np.array_equal(a.positions[p], b.positions[p], equal_nan=True), p
        assert np.array_equal(a.bboxes[p], b.bboxes[p], equal_nan=True), p
    assert origin_report(a, frames, truth)["origin"] == 0


# ---------------------------------------------------------------------- (7) F7: detección sin descriptor
def _f7_origin(cam, calib, seed, noise, mode):
    """10 s de `wander`; un jugador falta 1 s y una persona EXTRA dentro de las líneas, a 0,6 m de donde
    reaparece, sin descriptor. Devuelve los fotogramas en que una identidad lleva la detección del extra
    (en este escenario es la única fuente de `origin`)."""
    t = times(10.0)
    truth = wander(t, seed)
    pid = PLAYER_IDS[seed % 4]
    obs = {p: v.copy() for p, v in truth.items()}
    obs[pid][120:150] = np.nan
    x, y = truth[pid][150]
    extra = (x + 0.6 if x < 5.0 else x - 0.6, y)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True, extra_people=[extra])
    add_descriptors(frames, mode, seed, 5)
    for fd in frames:
        for d in fd.players:
            if d.track_id >= 4:
                d.embedding = None
    add_ankle_noise(frames, noise, seed)
    return origin_report(_run(calib, frames).result(), frames, truth)["origin"]


def test_f7_detection_without_descriptor_is_not_a_free_pass(cam, calib):
    """F7: una detección sin descriptor recibía coste de apariencia 0 en cada fila (premio frente a la real, que
    paga `w·(1 − cos)` > 0): el extra del público dentro de las líneas ganaba al jugador que reaparecía. Con
    el coste neutro (mediana de la fila) la apariencia no empeora la geometría en ninguna semilla."""
    app_total = geo_total = 0
    for noise in (0.0, 1.0, 2.0):
        for seed in range(20):
            geo = _f7_origin(cam, calib, seed, noise, "ninguno")
            app = _f7_origin(cam, calib, seed, noise, "ruidosos")
            assert app <= geo, (noise, seed, app, geo)
            app_total += app
            geo_total += geo
    assert app_total <= geo_total


# Semillas de `meet_and_stop` en las que la geometría sola (`swap_amb_m=0`) da `origin > 0` con 2 px (medido en 0–19).
F9_SEEDS = {15.0: (0, 2, 5, 6), 25.0: (0, 2, 3, 6)}


def _meet_fps(cam, seed, fps, noise=2.0):
    t, truth = meet_and_stop(seed, fps)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    return t, truth, add_ankle_noise(frames, noise, seed)


@pytest.mark.parametrize("fps", [15.0, 25.0])
def test_f9_correction_works_at_other_frame_rates(cam, calib, fps):
    """F9: T-A3 (sólo corrección de intercambios, `appearance_weight=0`) a 15 y 25 fps. Con el umbral en
    fotogramas (10) a 15 fps caben ≤ 9 de evidencia posterior en 0,5 s y no se decide nunca."""
    for seed in F9_SEEDS[fps]:
        _, truth, frames = _meet_fps(cam, seed, fps)
        geo = _run(calib, frames, appearance_weight=0.0, swap_amb_m=0.0)
        assert origin_report(geo.result(), frames, truth)["origin"] > 0, (fps, seed)  # el escenario ejerce el fallo
        tr = _run(calib, frames, appearance_weight=0.0)
        assert tr.swaps, (fps, seed)
        assert origin_report(tr.result(), frames, truth)["origin"] == 0, (fps, seed)


def test_f9_min_obs_follows_the_measured_period(cam, calib):
    """F9: `swap_min_obs_s` = 1/3 s se convierte con el periodo medido: 5 / 8 / 10 observaciones a 15 / 25 / 30 fps."""
    got = {}
    for fps in (15.0, 25.0, 30.0):
        _, _, frames = _meet_fps(cam, 0, fps)
        tr = _run(calib, frames[:20])
        got[fps] = tr._swap_min_obs(0)
    assert got == {15.0: 5, 25.0: 8, 30.0: 10}
    _, _, frames = _meet_fps(cam, 0, 4.0)  # 4 fps: por debajo del suelo de 2 observaciones
    assert _run(calib, frames[:20])._swap_min_obs(0) == 2


# ---------------------------------------------------------------------- (1)/(10) F1: compañero perdido cerca
def _f1_origin(cam, calib, seed, lost_s, weight, noise=2.0):
    t, truth, obs = partner_lost_near(seed, lost_s=lost_s)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    add_ankle_noise(frames, noise, seed)
    tr = _run(calib, frames, appearance_weight=weight)
    return origin_report(tr.result(), frames, truth)["origin"], tr, frames


# `origin` de `main` (antes de T-243) en F1, semillas 0–19, 2 px, `ruidosos`: (ausencia s, peso) -> por semilla. Las
# semillas con valor > 0 ya fallaban en `main` (el compañero que se queda lleva la identidad equivocada): el tope es
# «no peor que `main`» en CADA semilla.
F1_MAIN_ORIGIN = {
    (3.5, 0.0): (0, 91, 0, 91, 89, 0, 0, 0, 0, 0, 0, 0, 0, 91, 0, 0, 0, 0, 0, 0),
    (3.5, 2.0): (0, 0, 0, 0, 0, 0, 89, 0, 0, 92, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (4.0, 0.0): (0, 105, 0, 106, 104, 0, 0, 0, 0, 0, 0, 0, 0, 106, 0, 0, 0, 0, 0, 0),
    (4.0, 2.0): (0, 0, 0, 0, 0, 0, 104, 0, 0, 106, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
}


@pytest.mark.parametrize("lost_s,weight", sorted(F1_MAIN_ORIGIN))
def test_f1_lost_partner_does_not_lose_the_swap_correction(cam, calib, lost_s, weight):
    """F1 (revisión de T-243, H1): un compañero ausente más de `max_missing_s` NO cierra el episodio. Cerrarlo sin
    evidencia posterior dejaba sin corregir el intercambio geométrico de la parada (al reaparecer ya separados no
    se abría otro): `origin` pasaba de 362 a 2698 fotogramas (suma 0–19, ausencia 3,5 s, T-A3). Con el episodio
    abierto, `origin` es ≤ `main` en cada semilla; y en la semilla 0 la geometría sola sí falla (el escenario
    ejerce el fallo) y el episodio lo corrige."""
    got = tuple(_f1_origin(cam, calib, s, lost_s, weight)[0] for s in range(20))
    assert all(g <= m for g, m in zip(got, F1_MAIN_ORIGIN[(lost_s, weight)], strict=True)), (got, lost_s, weight)
    if weight == 0.0:
        t, truth, obs = partner_lost_near(0, lost_s=lost_s)
        frames = detections(cam, t, obs, shuffle_seed=0, tag_origin=True)
        add_descriptors(frames, "ruidosos", 0, 4)
        add_ankle_noise(frames, 2.0, 0)
        geo = _run(calib, frames, appearance_weight=0.0, swap_amb_m=0.0)
        assert origin_report(geo.result(), frames, truth)["origin"] > 0
        assert got[0] == 0


def test_f1_episode_is_open_while_partner_is_lost(cam, calib):
    """F1 (L1): P2 lleva > `max_missing_s` ausente tras la parada y el episodio T1 sigue abierto; se cierra y
    decide el intercambio al reaparecer y separarse."""
    _, ref, frames = _f1_origin(cam, calib, 0, 4.0, 0.0)
    tracker = PlayerTracker(calib, appearance=True, appearance_weight=0.0)
    k_lost = MEET_STOP_END + round(3.6 * FPS)
    k_back = MEET_STOP_END + round(4.0 * FPS)
    for k, fd in enumerate(frames):
        tracker.update(fd)
        if k == k_lost:
            assert "T1" in tracker._episodes
        if k == k_back + round(1.0 * FPS):
            assert "T1" not in tracker._episodes
    assert tracker.swaps and tracker.swaps == ref.swaps
    # T-249: pasado el tope `swap_lost_learn_s` el episodio sigue abierto (decide al reaparecer) pero la pareja aprende
    long_t, _, long_obs = partner_lost_near(0, lost_s=6.0)
    long_frames = detections(cam, long_t, long_obs, shuffle_seed=0, tag_origin=True)
    add_descriptors(long_frames, "ruidosos", 0, 4)
    add_ankle_noise(long_frames, 2.0, 0)
    tracker = PlayerTracker(calib, appearance=True, appearance_weight=0.0)
    k_check = MEET_STOP_END - 1 + round(4.6 * FPS)
    start = None
    for k, fd in enumerate(long_frames[: k_check + 1]):
        tracker.update(fd)
        if k == MEET_STOP_END - 1:
            start = {p: tracker.tracks[p].embedding.copy() for p in ("P1", "P2")}
    assert "T1" in tracker._episodes
    assert any(not np.array_equal(tracker.tracks[p].embedding, start[p]) for p in ("P1", "P2"))


# ---------------------------------------------------------------------- (1)/(10) T-249: tope del episodio sin compañero
def _lost_run(cam, calib, seed, lost_s, weight, tail_s=1.5, stop_at_close=False, **kw):
    """`partner_lost_near` con 2 px y `ruidosos`. Devuelve `(t, learn_ks, tracker, snap)`: `learn_ks` = fotogramas
    k > `k_last` (última detección de P2) en que cambia el prototipo de P1 o de P2; `snap` = copia de apertura
    (`pa0`, `pb0`, `na0`, `nb0`) leída del episodio T1 abierto y prototipos+`n_emb` justo tras el cierre."""
    t, _, obs = partner_lost_near(seed, lost_s=lost_s, tail_s=tail_s)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    add_ankle_noise(frames, 2.0, seed)
    tr = PlayerTracker(calib, appearance=True, appearance_weight=weight, **kw)
    k_last = MEET_STOP_END - 1
    prev, learn_ks, snap = None, [], {}
    for k, fd in enumerate(frames):
        tr.update(fd)
        cur = {p: tr.tracks[p].embedding for p in ("P1", "P2")}
        if prev is not None and k > k_last and any(
            (cur[p] is None) != (prev[p] is None)
            or (cur[p] is not None and not np.array_equal(cur[p], prev[p])) for p in cur
        ):
            learn_ks.append(k)
        prev = {p: None if v is None else v.copy() for p, v in cur.items()}
        ep = tr._episodes.get("T1")
        if ep is not None and k > k_last:
            snap["open"] = (ep.pa0, ep.pb0, ep.na0, ep.nb0)
        if "closed" not in snap and "open" in snap and ep is None:
            snap["closed"] = (
                tr.tracks["P1"].embedding.copy(), tr.tracks["P2"].embedding.copy(),
                tr.tracks["P1"].n_emb, tr.tracks["P2"].n_emb, k,
            )
            if stop_at_close:
                break
    return t, learn_ks, tr, snap


@pytest.mark.parametrize("weight", [2.0, 0.0])
def test_t249_pair_learns_again_after_the_cap_when_the_mate_never_returns(cam, calib, weight):
    """T-249 (a): P2 ausente hasta el final (≥ 10 s): P1 vuelve a aprender como mucho 5 s después de la última
    detección de P2, en las 20 semillas (esperado: tope 4,5 s + 1 fotograma). Con `swap_lost_learn_s=inf`
    (contraste: el comportamiento de `main`, S1) el episodio T1 sigue abierto y nadie aprende."""
    k_last = MEET_STOP_END - 1
    for seed in range(20):
        t, ks, _, _ = _lost_run(cam, calib, seed, 10.0, weight, tail_s=0.0)
        assert ks, seed
        assert t[ks[0]] - t[k_last] <= 5.0, (seed, t[ks[0]] - t[k_last])
        assert t[ks[0]] - t[k_last] > 4.5, seed  # no antes del tope
        _, ks_inf, tr_inf, _ = _lost_run(cam, calib, seed, 10.0, weight, tail_s=0.0, swap_lost_learn_s=float("inf"))
        assert ks_inf == [] and "T1" in tr_inf._episodes, seed


# `origin` de `main` con T-247 (08aeade, el `main` contra el que se entrega T-249), ausencias largas con el compañero
# que vuelve: misma medida que `F1_MAIN_ORIGIN` (semillas 0–19, 2 px, `ruidosos`, `tail_s` 1,5). Tope por semilla.
# Medido con `swap_lost_learn_s=inf` (equivale a `main` por construcción). Con peso 2, T-247 corrigió las semillas 6 y 9
# (antes de T-247, en 24bdf8d: 163/166 con 6 s y 283/285 con 10 s); con peso 0 no cambia.
F1_LONG_MAIN_ORIGIN = {
    (6.0, 0.0): (0, 165, 0, 166, 163, 0, 0, 0, 0, 0, 0, 0, 0, 166, 0, 0, 0, 0, 0, 0),
    (6.0, 2.0): (0,) * 20,
    (10.0, 0.0): (0, 284, 0, 285, 283, 0, 0, 0, 0, 0, 0, 0, 0, 285, 0, 0, 0, 0, 0, 0),
    (10.0, 2.0): (0,) * 20,
}


@pytest.mark.parametrize("lost_s,weight", sorted(F1_LONG_MAIN_ORIGIN))
def test_t249_long_absence_with_return_is_not_worse_than_main(cam, calib, lost_s, weight):
    """T-249 (b): ausencias de 6 y 10 s con el compañero que vuelve: `origin` por semilla ≤ `main`. Lo aprendido
    durante la ausencia no entra en la evidencia del episodio (copia de apertura) ni sobrevive a un intercambio."""
    got = tuple(_f1_origin(cam, calib, s, lost_s, weight)[0] for s in range(20))
    assert all(g <= m for g, m in zip(got, F1_LONG_MAIN_ORIGIN[(lost_s, weight)], strict=True)), (got, lost_s, weight)


def test_t249_swap_restores_the_copied_prototypes(cam, calib):
    """T-249 (c1): semilla 0, peso 0, 6 s: la geometría intercambia en la parada. La pareja aprende durante la
    ausencia; con el tope 4,5 s los intercambios son los mismos que con `inf`; y al intercambiar, los prototipos y
    `n_emb` de P1 y P2 vuelven a la copia de apertura (lo aprendido venía de la etiqueta equivocada)."""
    _, ks, tr, snap = _lost_run(cam, calib, 0, 6.0, 0.0, stop_at_close=True)
    _, _, tr_inf, _ = _lost_run(cam, calib, 0, 6.0, 0.0, swap_lost_learn_s=float("inf"))
    assert ks and tr.swaps and tr.swaps == tr_inf.swaps
    pa0, pb0, na0, nb0 = snap["open"]
    p1, p2, n1, n2, _ = snap["closed"]
    assert np.array_equal(p1, pa0) and np.array_equal(p2, pb0) and (n1, n2) == (na0, nb0)


T249_KEEP_SEED = 0  # primera semilla de 0–19 (peso 2, 6 s) en que la pareja aprende y el cierre no intercambia


def test_t249_without_swap_what_was_learned_is_kept(cam, calib):
    """T-249 (c2): si el episodio cierra sin intercambiar, se conserva lo aprendido durante la ausencia."""
    _, ks, tr, snap = _lost_run(cam, calib, T249_KEEP_SEED, 6.0, 2.0, stop_at_close=True)
    assert ks and not tr.swaps and "closed" in snap
    pa0 = snap["open"][0]
    assert not np.array_equal(snap["closed"][0], pa0)


@pytest.mark.parametrize("order", [("P1", "P2", "P3", "P4"), ("P2", "P1", "P4", "P3")])
@pytest.mark.parametrize("seed", [0, 1, 6])
def test_t249_the_mate_that_returns_blocks_the_pair_in_the_reappearance_frame(cam, calib, seed, order):
    """T-249 (revisión, LOW): 6 s de ausencia (> tope) y P2 vuelve. En el fotograma en que se le asigna, P1 NO aprende
    (el episodio los vuelve a bloquear), con P1 procesado antes o después que P2 (orden de `pids`)."""
    t, _, obs = partner_lost_near(seed, lost_s=6.0)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    add_ankle_noise(frames, 2.0, seed)
    tr = PlayerTracker(calib, appearance=True, appearance_weight=0.0)
    tr.update(frames[0])  # los tracks se crean con el primer fotograma
    tr.tracks = {p: tr.tracks[p] for p in order}
    k_back = MEET_STOP_END + round(6.0 * FPS)  # primer fotograma con P2 observado
    learned_before, checked = False, False
    for k, fd in enumerate(frames):
        if k == 0:
            continue
        before = {p: tr.tracks[p].embedding.copy() for p in ("P1", "P2") if tr.tracks[p].embedding is not None}
        tr.update(fd)
        if MEET_STOP_END - 1 < k < k_back:
            learned_before |= any(not np.array_equal(tr.tracks[p].embedding, before[p]) for p in before)
        if k == k_back:
            assert tr.tracks["P2"].last_t == fd.t  # se le ha asignado en este fotograma
            assert all(np.array_equal(tr.tracks[p].embedding, before[p]) for p in before), (seed, order)
            checked = True
    assert learned_before and checked  # el contraste: antes de volver sí aprendía


def test_t249_episode_copy_does_not_share_memory_with_the_live_prototypes(cam, calib):
    """T-249 (revisión, LOW): `pa0`/`pb0` son copias (si no, un cambio en sitio del prototipo vivo corrompería la
    evidencia y la restauración). Se comprueba en el fotograma de apertura del episodio T1 y que, tras aprender la
    pareja durante la ausencia, `pa0` sigue valiendo el prototipo de entonces."""
    t, _, obs = partner_lost_near(0, lost_s=6.0)
    frames = detections(cam, t, obs, shuffle_seed=0, tag_origin=True)
    add_descriptors(frames, "ruidosos", 0, 4)
    add_ankle_noise(frames, 2.0, 0)
    tr = PlayerTracker(calib, appearance=True, appearance_weight=0.0)
    at_open = None
    for fd in frames[: MEET_STOP_END + round(5.5 * FPS)]:
        tr.update(fd)
        ep = tr._episodes.get("T1")
        if ep is not None and at_open is None and ep.pa0 is not None:
            for live, copy_ in ((tr.tracks["P1"].embedding, ep.pa0), (tr.tracks["P2"].embedding, ep.pb0)):
                assert copy_ is not live and not np.shares_memory(copy_, live)
            at_open = (ep.pa0.copy(), ep.pb0.copy())
    ep = tr._episodes["T1"]
    assert np.array_equal(ep.pa0, at_open[0]) and np.array_equal(ep.pb0, at_open[1])
    # la pareja aprendió durante la ausencia (alguno de los dos vivos cambió) y las copias no
    assert not (np.array_equal(tr.tracks["P1"].embedding, ep.pa0) and np.array_equal(tr.tracks["P2"].embedding, ep.pb0))


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_t249_swap_lost_learn_s_must_be_positive(calib, bad):
    with pytest.raises(ValueError):
        PlayerTracker(calib, swap_lost_learn_s=bad)
    PlayerTracker(calib, swap_lost_learn_s=float("inf"))


# ---------------------------------------------------------------------- (1) aislamiento de `_learn` con un track ausente
def _static_tracker(cam, calib, seconds=2.0):
    """Tracker con apariencia ya inicializado (4 jugadores quietos y descriptores distintos) y su último fotograma."""
    t = times(seconds)
    spots = [(3.0, 3.0), (7.0, 3.0), (3.0, 16.0), (7.0, 16.0)]
    truth = {p: np.tile(xy, (len(t), 1)) for p, xy in zip(PLAYER_IDS, spots, strict=True)}
    frames = detections(cam, t, truth, shuffle_seed=0, tag_origin=True)
    add_descriptors(frames, "ruidosos", 0, 4)
    return _run(calib, frames), frames[-1]


def _learn_with_rival_at(cam, calib, last_t_gap):
    """P3 (rival) a 0,5 m de P1 con su `last_t` `last_t_gap` s antes que `t`; P1 recibe una observación aislada.
    Devuelve el `n_emb` de P1 antes y después."""
    tr, fd = _static_tracker(cam, calib)
    p1, p3 = tr.tracks["P1"], tr.tracks["P3"]
    tr.appearance_n_max = 100  # fuera del tope, para que `n_emb` cuente
    p1.n_emb = 20
    p3.pos = p1.pos + np.array([0.5, 0.0])
    p3.last_t = fd.t - last_t_gap
    dets = tr._project(fd)
    j = int(np.argmin([np.linalg.norm(d[0] - p1.pos) for d in dets]))
    dets = [dets[j]]  # sólo la detección de P1: ninguna otra detección cercana
    pre_pos = {p: tr.tracks[p].pos.copy() for p in tr.tracks}
    absent = {p for p in tr.tracks if tr._absent(tr.tracks[p], fd.t)}
    before = p1.n_emb
    tr._learn(p1, dets[0][2], 0, dets, pre_pos, absent)
    return before, p1.n_emb


def test_learn_isolation_counts_a_track_missing_less_than_max_missing_s(cam, calib):
    """(1), contraste: un rival ausente MENOS de `max_missing_s` sigue contando en el aislamiento (su posición
    rancia es la mejor estimación): P1 no aprende con él a 0,5 m."""
    before, after = _learn_with_rival_at(cam, calib, 2.0)
    assert after == before


def test_learn_isolation_ignores_a_track_missing_more_than_max_missing_s(cam, calib):
    """(1): un rival ausente más de `max_missing_s` no bloquea el aprendizaje de P1 (su posición rancia no dice
    dónde está)."""
    before, after = _learn_with_rival_at(cam, calib, 3.5)
    assert after == before + 1


# ---------------------------------------------------------------------- (7) coste neutro sólo con columnas admisibles
def _cost_tracker(calib):
    tr = PlayerTracker(calib, appearance=True, appearance_weight=2.0)
    eye = np.eye(4)
    for i, pid in enumerate(PLAYER_IDS):
        tr.tracks[pid] = SimpleNamespace(pid=pid, embedding=eye[i], n_emb=30)
    return tr


def _det(emb):
    return (np.zeros(2), 1.0, None if emb is None else np.asarray(emb, float), None, True)


def test_neutral_cost_is_the_row_median_of_described_detections(calib):
    """(7): una detección sin descriptor recibe la MEDIANA de la fila (ni premio ni castigo). Fila de P1 con
    descriptores [igual que P1 (coste 0), de P2 (coste 2), ninguno] -> [0, 2, 1]; la de P2 -> [2, 0, 1]. (La
    mediana cuenta todas las columnas con descriptor, también las que la puerta geométrica excluye: restringirla
    a las admisibles se midió y empeora `test_c3`, ver el diario.)"""
    tr = _cost_tracker(calib)
    out = tr._appearance_cost(list(PLAYER_IDS), [_det([1, 0, 0, 0]), _det([0, 1, 0, 0]), _det(None)])
    assert out[0].tolist() == [0.0, 2.0, 1.0]
    assert out[1].tolist() == [2.0, 0.0, 1.0]


def test_neutral_cost_with_one_described_detection_is_a_flat_row(calib):
    """(7), limitación conocida: con UNA sola detección con descriptor, la mediana de la fila es ese coste y la
    fila queda plana (la apariencia no desempata esa fila). P1 sin descriptor en su detección y P2 con el suyo:
    filas [2, 2] y [0, 0]. Es el precio de que «sin descriptor» no sea un premio (F7)."""
    tr = _cost_tracker(calib)
    out = tr._appearance_cost(list(PLAYER_IDS), [_det(None), _det([0, 1, 0, 0])])
    assert out[0].tolist() == [2.0, 2.0] and out[1].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("drop", [0, 1])
def test_player_losing_descriptor_next_to_mate_beats_geometry_overall(cam, calib, drop):
    """(7), M1: un jugador REAL (P1 o P2) pierde el descriptor en todos los fotogramas de `meet_and_stop` con su
    compañero cerca. Con el coste neutro la suma de `origin` en 0–19 queda muy por debajo de la geometría
    (medido: 600 / 532 frente a 1502; con el 0 de antes: 1280 / 1510). Por semilla puede perder un intercambio
    (≤ 80 fotogramas: p. ej. semillas 1, 17 con P1; 1, 2, 18 con P2): sólo se fija la suma y esa cota."""
    geo_total = app_total = 0
    for seed in range(20):
        t, truth = meet_and_stop(seed)
        frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
        add_descriptors(frames, "ruidosos", seed, 4)
        for fd in frames:
            for d in fd.players:
                if d.track_id == drop:
                    d.embedding = None
        add_ankle_noise(frames, 2.0, seed)
        app = origin_report(_run(calib, frames).result(), frames, truth)["origin"]
        geo = origin_report(_run(calib, frames, appearance=False).result(), frames, truth)["origin"]
        assert app <= 80, (seed, app)  # a lo sumo un intercambio (76–78 fotogramas medidos)
        app_total += app
        geo_total += geo
    assert app_total < geo_total, (app_total, geo_total)


# ---------------------------------------------------------------------- (9) periodo con tiempos irregulares
@pytest.mark.parametrize(
    "ts,start,expected",
    [
        (np.arange(40) / 15.0, 0, 5),  # 15 fps
        (np.r_[np.arange(10) / 5.0, 2.0 + np.arange(40) / 30.0], 10, 10),  # `start` > 0: sólo cuenta lo posterior
        (np.arange(40) / 30.0 + np.where(np.arange(40) % 7 == 0, 0.1, 0.0), 0, 10),  # fotogramas perdidos / jitter
        (np.repeat(np.arange(20) / 30.0, 2), 0, 10),  # cada tiempo duplicado: la mitad de los dt es 0
        (np.r_[np.arange(10) / 30.0, np.nan, np.arange(11, 30) / 30.0], 0, 10),  # un NaN
        (np.r_[np.arange(10) / 30.0, np.arange(10)[::-1] / 30.0, np.arange(10, 30) / 30.0], 0, 10),  # no crecientes
        (np.zeros(10), 0, 10),  # todo duplicado: sin periodo medible, 10 como siempre
        (np.arange(5) / 4.0, 0, 2),  # 4 fps: suelo de 2
    ],
)
def test_swap_min_obs_ignores_duplicated_nan_and_non_increasing_times(calib, ts, start, expected):
    tr = PlayerTracker(calib, appearance=True)
    tr._times = list(map(float, ts))
    assert tr._swap_min_obs(start) == expected


# ---------------------------------------------------------------------- (13) T-247: guardas de la neutralidad
def test_mate_neutral_default_is_below_the_episode_threshold(calib):
    """La neutralidad sólo es segura porque el episodio ya está abierto cuando se neutraliza (T-247): X < `swap_amb_m`."""
    tr = PlayerTracker(calib)
    assert 0 < tr.appearance_mate_neutral_m < tr.swap_amb_m


def _f1_with_duplicate_of_p1(cam, calib, seed, lost_s, mate_neutral_m, shift_px=(6, 6)):
    """`partner_lost_near` con, tras la parada, un duplicado del detector de P1 desplazado `shift_px` px (~0,2 m en
    el suelo, misma etiqueta de origen y mismo descriptor) mientras P2 está ocluido."""
    t, truth, obs = partner_lost_near(seed, lost_s=lost_s)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    add_ankle_noise(frames, 2.0, seed)
    du, dv = shift_px
    for k, fd in enumerate(frames):
        src = next((d for d in fd.players if d.track_id == 0), None)
        if k < MEET_STOP_END or src is None:
            continue
        dup = copy.deepcopy(src)
        dup.keypoints = [(u + du, v + dv, c) for u, v, c in src.keypoints]
        x1, y1, x2, y2 = src.bbox
        dup.bbox = (x1 + du, y1 + dv, x2 + du, y2 + dv)
        fd.players.append(dup)
    tr = _run(calib, frames, appearance_weight=2.0, appearance_mate_neutral_m=mate_neutral_m)
    return origin_report(tr.result(), frames, truth)["origin"]


def test_f1_duplicate_detection_of_p1_does_not_reopen_the_lost_partner_failure(cam, calib):
    """T-247 (revisión, M1): un duplicado espurio de P1 a ~0,2 m mientras P2 está ocluido da dos detecciones
    admisibles solapadas y cumple la condición (iii) de la neutralidad. `origin` con la neutralidad (X = 0,5) no
    supera al de X = 0 en ninguna de las semillas 0–19 (medido: idéntico, 129–137 fotogramas por semilla, que es el
    duplicado que hereda la etiqueta de P2 con o sin neutralidad)."""
    for seed in range(20):
        base = _f1_with_duplicate_of_p1(cam, calib, seed, 3.5, 0.0)
        got = _f1_with_duplicate_of_p1(cam, calib, seed, 3.5, 0.5)
        assert got <= base, (seed, got, base)


# ---------------------------------------------------------------------- T-254: cruce de T2 con T1 sin compañero
T254_INF = float("inf")
T254_CAP = 4.5  # `swap_lost_learn_s` por defecto
T254_VARIANTS = {"R": (6.0, True), "NV": (12.0, False)}  # (cross_at_s, mate_returns)


@functools.cache
def _t254_run(seed: int, variant: str, cap: float, weight: float):
    """T-254: `partner_lost_near_t2_cross` (lost_s 10, tail_s 10) con 2 px y `ruidosos`, igual que `_lost_run`.
    Devuelve `(tracker, frames, truth, w, kc)`; `w[k]` = `_weight_eff()` leído tras `update` del fotograma `k`.
    En caché por `(seed, variante, tope, peso)`: los tests comparten las ejecuciones (no se modifican)."""
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    cross_at, returns = T254_VARIANTS[variant]
    t, truth, obs, kc = partner_lost_near_t2_cross(seed, 10.0, 10.0, cross_at_s=cross_at, mate_returns=returns)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    add_ankle_noise(frames, 2.0, seed)
    tr = PlayerTracker(calib, appearance=True, appearance_weight=weight, swap_lost_learn_s=cap)
    w = []
    for fd in frames:
        tr.update(fd)
        w.append(tr._weight_eff())
    return tr, frames, truth, w, kc


def _t254_window(variant: str) -> range:
    """Ventana de la regla: NV, todo `k > k_last`; R, mientras P2 está ausente (`k_last < k < k_back`)."""
    k_last = MEET_STOP_END - 1
    return range(k_last + 1, (MEET_STOP_END + 300) if variant == "R" else (MEET_STOP_END + 600))


def _t254_origin(seed, variant, cap, weight, ids):
    tr, frames, truth, _, _ = _t254_run(seed, variant, cap, weight)
    return origin_report(tr.result(), frames, truth, ids=ids)["origin"]


@pytest.mark.parametrize("variant", ["R", "NV"])
def test_t254_t2_cross_origin_not_worse_with_cap(variant):
    """T-254 (SC-b1): con el cruce de T2 durante la ausencia de P2, `origin` de T2 (filas P3, P4) con el tope no
    supera al de `swap_lost_learn_s=inf` (= `main` de T-248/T-249), peso 2, en las 20 semillas."""
    for seed in range(20):
        capped = _t254_origin(seed, variant, T254_CAP, 2.0, ("P3", "P4"))
        assert capped <= _t254_origin(seed, variant, T254_INF, 2.0, ("P3", "P4")), (seed, variant)


@pytest.mark.parametrize("variant", ["R", "NV"])
def test_t254_weight_eff_not_off_when_inf_is_on(variant):
    """T-254 (SC-b2): lo que aprende la pareja de T1 tras el tope no apaga la apariencia de la otra pareja. En la
    ventana en que P2 está ausente, `_weight_eff() == 0` con el tope implica `== 0` con `inf` (M1 de T-249: sin
    arreglo, con el compañero que no vuelve, las semillas 6 y 7 acaban en 0 con el tope y en 1,565 y 2,0 con `inf`).
    Con el arreglo, además, `w` con el tope es igual a `w` con `inf` en toda la ventana (S2 del diseño)."""
    for seed in range(20):
        w_cap = _t254_run(seed, variant, T254_CAP, 2.0)[3]
        w_inf = _t254_run(seed, variant, T254_INF, 2.0)[3]
        bad = [k for k in _t254_window(variant) if w_cap[k] == 0.0 and w_inf[k] > 0.0]
        assert not bad, (seed, variant, len(bad), bad[:3])
        for k in _t254_window(variant):
            assert w_cap[k] == pytest.approx(w_inf[k], abs=1e-12), (seed, variant, k)


def test_t254_weight_eff_uses_open_episode_copy(cam, calib):
    """T-254 (SC-b3): con el episodio T1 abierto, la puerta de separación usa la copia de apertura de P1 y P2 y los
    prototipos vivos de P3 y P4, aunque los vivos de P1 y P2 sean iguales (lo que dejaría la separación en 0). Sin
    episodio, usa los vivos (0)."""
    tr, _ = _static_tracker(cam, calib)
    e = np.zeros_like(tr.tracks["P1"].embedding)
    e[0] = 1.0
    tr.tracks["P1"].embedding, tr.tracks["P2"].embedding = e.copy(), e.copy()
    assert tr._weight_eff() == 0.0
    copies = [desc_latent(i) for i in range(2)]
    copies = [c / np.linalg.norm(c) for c in copies]
    tr._episodes["T1"] = _Episode(start=0, pa0=copies[0], pb0=copies[1])
    protos = [*copies, tr.tracks["P3"].embedding, tr.tracks["P4"].embedding]
    sep = 1.0 - max(float(protos[i] @ protos[k]) for i in range(4) for k in range(i))
    expected = tr.appearance_weight * float(np.clip((sep - tr.appearance_sep_lo) / _SEP_SPAN, 0.0, 1.0))
    assert expected > 0.0
    assert tr._weight_eff() == pytest.approx(expected, rel=0, abs=1e-12)
    del tr._episodes["T1"]
    assert tr._weight_eff() == 0.0


def test_t254_learning_pair_not_worse_with_cap():
    """T-254 (SC-b4): NV, peso 2: `origin` de T1 (filas P1, P2) con el tope ≤ el de `inf` por semilla (arreglar la
    puerta de separación no empeora a la pareja que aprende)."""
    for seed in range(20):
        capped = _t254_origin(seed, "NV", T254_CAP, 2.0, ("P1", "P2"))
        assert capped <= _t254_origin(seed, "NV", T254_INF, 2.0, ("P1", "P2")), seed


def test_t254_scenario_t2_cross_helper():
    """T-254 (SC-s1, SC-s2): `partner_lost_near_t2_cross` conserva la verdad de P1/P2 y de P3/P4 hasta `kc`; el cruce
    de T2 para < `swap_amb_m` (1 m), acaba separado y en la mitad lejana; NV deja P2 sin observar hasta el final y R
    lo devuelve a los 10 s; si el cruce no cabe, `ValueError`."""
    from player_scenarios import MEET_EXIT_SEP_M, max_speed, partner_lost_near_t2_cross

    for seed in range(20):
        _, ref, _ = partner_lost_near(seed, 10.0, 10.0)
        for returns, cross in ((True, 6.0), (False, 12.0)):
            _, truth, obs, kc = partner_lost_near_t2_cross(seed, 10.0, 10.0, cross_at_s=cross, mate_returns=returns)
            assert kc == MEET_STOP_END - 1 + round(cross * FPS)
            for p in ("P1", "P2"):
                assert np.array_equal(truth[p], ref[p]), (seed, p)
            for p in ("P3", "P4"):
                assert np.array_equal(truth[p][:kc], ref[p][:kc]), (seed, p)
                assert truth[p][:, 1].min() >= 12.0 and truth[p][:, 1].max() <= 18.0, (seed, p)
            d = np.linalg.norm(truth["P3"] - truth["P4"], axis=1)
            assert d[kc + 30 : kc + 60].max() < 1.0, seed
            assert d[-1] >= MEET_EXIT_SEP_M, seed
            assert max_speed(truth) <= 8.0, seed
            k0 = MEET_STOP_END
            if returns:
                assert np.isnan(obs["P2"][k0 : k0 + 300]).all() and not np.isnan(obs["P2"][k0 + 300 :]).any(), seed
            else:
                assert np.isnan(obs["P2"][k0:]).all(), seed
    with pytest.raises(ValueError):
        partner_lost_near_t2_cross(0, 10.0, 0.0, cross_at_s=9.0)
    with pytest.raises(ValueError):
        partner_lost_near_t2_cross(0, 10.0, 10.0, cross_at_s=1.0)  # P3/P4 aún en su `meet_and_stop`


# ---------------------------------------------------------------------- T-250: rival tapado detrás de un jugador
T250_MAX_DROP = 0.05  # baja admitida del coseno del prototipo con su latente durante la oclusión


def _t250_run(cam, calib, seed, lost_s, me="P2", rival="P3", tail_s=0.0):
    t, truth, observed, hidden = rival_hidden_at_net(seed, lost_s, me, rival, tail_s=tail_s)
    frames = rival_hidden_frames(cam, t, truth, observed, seed)
    tracker = PlayerTracker(calib, appearance=True, **CONTAMINATED)
    return truth, hidden, rival_hidden_trace(tracker, frames, me, rival)


def _t250_bad(cam, calib, lost_s, me="P2", rival="P3") -> dict[int, float]:
    """Semillas 0–19 en las que el prototipo de `me` baja más de lo admitido, con la baja."""
    bad = {}
    for seed in range(20):
        _, hidden, trace = _t250_run(cam, calib, seed, lost_s, me, rival)
        start, end = prototype_cosines(trace, hidden, me)
        drop = start - end
        if not drop <= T250_MAX_DROP:
            bad[seed] = round(drop, 3)
    return bad


def test_t250_prototype_survives_a_rival_hidden_8s(cam, calib):
    """SC1: sin la corrección fallaban 13 de 20 semillas (máxima 0,108)."""
    assert _t250_bad(cam, calib, 8.0) == {}


def test_t250_prototype_with_a_rival_hidden_3_5s(cam, calib):
    """SC2: con el mínimo del criterio ya se cumplía sin la corrección (sólo queda medio segundo de aprendizaje)."""
    assert _t250_bad(cam, calib, 3.5) == {}


@pytest.mark.parametrize(("me", "rival"), [("P1", "P3"), ("P1", "P4"), ("P2", "P4")])
def test_t250_prototype_survives_a_hidden_rival_in_the_other_pairs(cam, calib, me, rival):
    """SC3."""
    assert _t250_bad(cam, calib, 8.0, me, rival) == {}


def test_t250_scenario_is_a_rival_hidden_behind_a_player_at_the_net(cam, calib):
    """SC4: el escenario de SC1 es el del criterio y llega a los estados que usa la corrección."""
    for seed in range(20):
        truth, hidden, trace = _t250_run(cam, calib, seed, 8.0)
        assert hidden.stop - hidden.start == round(8.0 * FPS)
        assert abs(truth["P2"][hidden, 1] - 10.0).max() < 1.0, seed
        assert np.linalg.norm(truth["P2"][hidden] - truth["P3"][hidden], axis=1).max() < 0.7, seed
        assert trace[hidden.start]["occluded"], seed
        assert trace[hidden.stop - 1]["absent"], seed


def test_t250_prototype_learns_again_when_the_rival_is_back(cam, calib):
    """SC6: con el rival de vuelta en `y` = 13, se le quita la marca `occluded` y el prototipo de P2 vuelve a
    cambiar."""
    for seed in range(20):
        truth, hidden, trace = _t250_run(cam, calib, seed, 8.0, tail_s=3.0)
        back = [k for k in range(hidden.stop, len(trace)) if np.isclose(truth["P3"][k, 1], 13.0)]
        assert back, seed
        assert not trace[-1]["occluded"], seed
        assert any(not np.array_equal(trace[k]["proto"], trace[k - 1]["proto"]) for k in back), seed


def _learn_with_hidden_at(cam, calib, other, dist):
    """Como `_learn_with_rival_at` con 3,5 s de ausencia, pero `other` está `occluded` a `dist` m de P1."""
    tr, fd = _static_tracker(cam, calib)
    p1, q = tr.tracks["P1"], tr.tracks[other]
    tr.appearance_n_max = 100
    p1.n_emb = 20
    q.pos = p1.pos + np.array([dist, 0.0])
    q.last_t = fd.t - 3.5
    q.occluded = True
    dets = tr._project(fd)
    j = int(np.argmin([np.linalg.norm(d[0] - p1.pos) for d in dets]))
    pre_pos = {p: tr.tracks[p].pos.copy() for p in tr.tracks}
    absent = {p for p in tr.tracks if tr._absent(tr.tracks[p], fd.t)}
    assert other in absent
    before = p1.n_emb
    tr._learn(p1, dets[j][2], 0, [dets[j]], pre_pos, absent)
    return before, p1.n_emb


def test_t250_learn_isolation_counts_a_hidden_rival_nearby(cam, calib):
    """SC5: un rival ausente que estaba tapado a 0,5 m sigue detrás: P1 no aprende."""
    before, after = _learn_with_hidden_at(cam, calib, "P3", 0.5)
    assert after == before


def test_t250_learn_isolation_ignores_a_hidden_rival_farther_than_iso(cam, calib):
    """SC5: tapado a 1,5 m, P1 aprende."""
    before, after = _learn_with_hidden_at(cam, calib, "P3", 1.5)
    assert after == before + 1


def test_t250_learn_isolation_ignores_a_hidden_partner(cam, calib):
    """SC5: el compañero tapado no bloquea (lo gobiernan el episodio y `swap_lost_learn_s`, T-249)."""
    before, after = _learn_with_hidden_at(cam, calib, "P2", 0.5)
    assert after == before + 1
