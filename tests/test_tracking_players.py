"""Tests del tracker de jugadores contra ground truth de `padel.sim` (T-002).

Criterio: 0 cambios de identidad, error medio < 5 cm sin ruido, cambio de lado ±1 s.
"""

import numpy as np
import pytest
from player_scenarios import (
    FPS,
    HOME,
    add_ankle_noise,
    detections,
    identity_report,
    max_speed,
    meet_and_stop,
    origin_report,
    segment,
    times,
    wander,
)

from padel.court import NET_Y, CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTracker, track_players
from padel.types import PLAYER_IDS


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    # con image_size: el tracker usa la cámara completa (punto de apoyo sin sesgo, T-007)
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def _visible(observed: dict[str, np.ndarray]) -> int:
    return int(sum((~np.isnan(v).any(axis=1)).sum() for v in observed.values()))


def _assert_clean(rep, max_mean=0.05, tracked=None):
    assert rep["wrong"] == 0, rep
    assert rep["switches"] == 0, rep
    assert rep["far"] == 0, rep
    assert rep["mean_err"] < max_mean, rep
    if tracked is not None:  # no se pierde ninguna detección visible
        assert rep["tracked"] == tracked, rep


def test_identity_report_detects_swaps(cam, calib):
    """Control negativo del medidor: intercambiar dos identidades a mitad se detecta."""
    t = times(5.0)
    truth = wander(t, 0)
    track = track_players(calib, detections(cam, t, truth))
    p1, p2 = track.positions["P1"].copy(), track.positions["P2"].copy()
    track.positions["P1"][60:], track.positions["P2"][60:] = p2[60:], p1[60:]
    rep = identity_report(track, truth)
    assert rep["wrong"] == 2 * (len(t) - 60)
    assert rep["switches"] == 2


def test_identity_report_detects_lost_and_far_tracks(cam, calib):
    """Control negativo: una identidad perdida baja `tracked`; una pegada a otra cosa sube `far`."""
    t = times(5.0)
    truth = wander(t, 0)
    track = track_players(calib, detections(cam, t, truth))
    track.positions["P1"][60:90] = np.nan
    track.positions["P4"][100:110] = (9.9, 19.9)  # lejos de P4 pero P4 sigue siendo el más cercano
    rep = identity_report(track, truth)
    assert rep["tracked"] == 4 * len(t) - 30
    assert rep["far"] == 10


# ---------------------------------------------------------------- 4 jugadores moviéndose
@pytest.mark.parametrize("seed", range(5))
def test_four_players_moving(cam, calib, seed):
    t = times(20.0)
    truth = wander(t, seed)
    assert 2.0 < max_speed(truth) < 7.0  # movimiento realista (sprint de pádel: 6–7 m/s)
    track = track_players(calib, detections(cam, t, truth))
    rep = identity_report(track, truth)
    _assert_clean(rep, max_mean=1e-6, tracked=4 * len(t))  # tobillos exactos y sin ruido: error nulo
    assert track.side_changes == []


def test_four_players_moving_with_bbox_only(cam, calib):
    """Sin keypoints el punto de apoyo sale del bbox corregido por el punto de fuga (T-007)."""
    t = times(20.0)
    truth = wander(t, 0)
    track = track_players(calib, detections(cam, t, truth, ankles=False))
    rep = identity_report(track, truth)
    _assert_clean(rep, max_mean=0.03, tracked=4 * len(t))  # T-002: 0,10 m; con T-007: ~0,02 m


@pytest.mark.parametrize("seed", range(3))
def test_four_players_moving_with_noise(cam, calib, seed):
    """2 px de ruido en los pies: en el fondo lejano 1 px son ~12 cm, pero no hay cambios de
    identidad. El error de posición es el del ruido, sin suavizar (eso es T-010)."""
    t = times(20.0)
    truth = wander(t, seed)
    frames = add_ankle_noise(detections(cam, t, truth), 2.0, seed)
    rep = identity_report(track_players(calib, frames), truth, far_m=1.0)
    _assert_clean(rep, max_mean=0.15, tracked=4 * len(t))  # medido: 0,10 m


# ---------------------------------------------------------------- cruces entre compañeros
def _crossing(depth_gap: float, cross_s: float, n_hold: int = 30):
    n_cross = round(cross_s * FPS)
    t = times((2 * n_hold + n_cross) / FPS)
    truth = {}
    for a, b, y in (("P1", "P2", 6.0), ("P3", "P4", 14.0)):
        pa0, pb0 = (2.5, y - depth_gap / 2), (7.5, y + depth_gap / 2)
        pa1, pb1 = (7.5, y - depth_gap / 2), (2.5, y + depth_gap / 2)
        truth[a] = np.vstack([segment(pa0, pa0, n_hold), segment(pa0, pa1, n_cross), segment(pa1, pa1, n_hold)])
        truth[b] = np.vstack([segment(pb0, pb0, n_hold), segment(pb0, pb1, n_cross), segment(pb1, pb1, n_hold)])
    return t, truth, n_hold + n_cross // 2


@pytest.mark.parametrize("depth_gap", [1.0, 0.6, 0.0])
def test_partners_cross(cam, calib, depth_gap):
    """Los dos compañeros de cada pareja se intercambian izquierda/derecha a la vez
    (5 m en 1,8 s, pico de 4,4 m/s); con separación 0 pasan por el mismo punto."""
    t, truth, _ = _crossing(depth_gap, 1.8)
    track = track_players(calib, detections(cam, t, truth))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=4 * len(t))
    assert track.positions["P1"][-1][0] > 7 and track.positions["P2"][-1][0] < 3


def test_partners_cross_fast_noisy_with_occlusion(cam, calib):
    """Cruce realista difícil: 0,3 m de separación, ~6,5 m/s de pico, 2 px de ruido y el que
    pasa por detrás (más lejos de la cámara) ocluido 10 fotogramas en el cruce."""
    t, truth, k_mid = _crossing(0.3, 1.2)
    assert 6.0 < max_speed(truth) < 7.0
    observed = {p: v.copy() for p, v in truth.items()}
    for back in ("P2", "P4"):  # el de mayor y en cada pareja
        observed[back][k_mid - 5 : k_mid + 5] = np.nan
    frames = add_ankle_noise(detections(cam, t, observed), 2.0, 0)
    rep = identity_report(track_players(calib, frames), truth, far_m=1.0)
    _assert_clean(rep, max_mean=0.15, tracked=_visible(observed))


# ---------------------------------------------------------------- 1 s sin detección
@pytest.mark.parametrize("pid", PLAYER_IDS)
def test_player_missing_one_second(cam, calib, pid):
    t = times(12.0)
    truth = wander(t, 3)
    gap = slice(round(5 * FPS), round(6 * FPS))
    observed = {p: v.copy() for p, v in truth.items()}
    observed[pid][gap] = np.nan
    track = track_players(calib, detections(cam, t, observed))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=_visible(observed))
    assert np.isnan(track.positions[pid][gap]).all()
    assert not np.isnan(track.positions[pid][gap.stop]).any()  # se recupera al reaparecer


@pytest.mark.parametrize("stop_x", [6.5, 6.0, 5.5])
def test_player_lost_while_running_at_partner(cam, calib, stop_x):
    """P1 corre hacia P2 (quieto en x=7), desaparece 1 s mientras frena y reaparece a ≤1,5 m de
    él. Extrapolar la velocidad todo el hueco haría pasar la predicción de largo y cambiaría
    las identidades (fallo encontrado en la revisión de T-002)."""
    n_run, n_after = 120, 60
    t = times((n_run + n_after) / FPS)
    truth = wander(t, 8)
    truth["P2"] = np.tile([7.0, 6.0], (len(t), 1))
    truth["P1"] = np.vstack([segment((2.0, 6.0), (stop_x, 6.0), n_run), np.tile([stop_x, 6.0], (n_after, 1))])
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P1"][90:120] = np.nan
    track = track_players(calib, detections(cam, t, observed))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=_visible(observed))


def test_two_partners_missing_while_crossing(cam, calib):
    """Los dos compañeros desaparecen 1 s justo durante un cruce lateral."""
    n_hold, n_cross = round(1.0 * FPS), round(1.8 * FPS)
    t = times((2 * n_hold + n_cross) / FPS)
    truth = wander(t, 1)
    truth["P1"] = np.vstack([segment((2.5, 6), (2.5, 6), n_hold), segment((2.5, 6), (7.5, 6.8), n_cross),
                             segment((7.5, 6.8), (7.5, 6.8), n_hold)])
    truth["P2"] = np.vstack([segment((7.5, 7), (7.5, 7), n_hold), segment((7.5, 7), (2.5, 6.2), n_cross),
                             segment((2.5, 6.2), (2.5, 6.2), n_hold)])
    observed = {p: v.copy() for p, v in truth.items()}
    gap = slice(n_hold + 12, n_hold + 12 + round(FPS))
    observed["P1"][gap] = np.nan
    observed["P2"][gap] = np.nan
    track = track_players(calib, detections(cam, t, observed))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=_visible(observed))


# ---------------------------------------------------------------- público fuera de pista
def test_people_far_outside_court_are_ignored(cam, calib):
    t = times(15.0)
    truth = wander(t, 2)
    extra = [(-2.0, 5.0), (12.0, 15.0), (-1.5, 10.5), (11.3, 2.0), (5.0, 21.5)]
    track = track_players(calib, detections(cam, t, truth, extra_people=extra))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=4 * len(t))


@pytest.mark.parametrize("x_extra", [-0.5, -0.2, 10.3, 10.6])
def test_people_just_outside_lines_are_ignored(cam, calib, x_extra):
    """Público quieto en el pasillo lateral (dentro del margen de 1 m del tracker)."""
    t = times(10.0)
    truth = wander(t, 4)
    extra = [(x_extra, 6.0), (x_extra, 14.0)]
    track = track_players(calib, detections(cam, t, truth, extra_people=extra))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=4 * len(t))


@pytest.mark.parametrize("x_extra", [-0.5, -0.1, 10.1, 10.3, 10.6, 11.6])
@pytest.mark.parametrize("pid", ["P1", "P2", "P4"])
def test_people_outside_lines_while_player_missing(cam, calib, x_extra, pid):
    """El jugador desaparece 1 s y hay una persona fuera de las líneas a su misma altura:
    no se queda con su identidad, ni durante el hueco ni después."""
    t = times(10.0)
    truth = wander(t, 4)
    observed = {p: v.copy() for p, v in truth.items()}
    gap = slice(round(4 * FPS), round(5 * FPS))
    observed[pid][gap] = np.nan
    _, y = truth[pid][gap.start]
    track = track_players(calib, detections(cam, t, observed, extra_people=[(x_extra, y)]))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=_visible(observed))
    assert np.isnan(track.positions[pid][gap]).all()


def test_player_stepping_outside_lines_is_followed(cam, calib):
    """Un jugador que sale por el lateral (dentro del margen) a buscar una pelota sigue siendo él."""
    t = times(8.0)
    truth = wander(t, 9)
    k0, n = round(2 * FPS), round(3 * FPS)
    start = truth["P2"][k0]
    out = np.vstack([segment(start, (10.6, start[1]), n // 2), segment((10.6, start[1]), start, n - n // 2)])
    truth["P2"][k0 : k0 + n] = out
    truth["P2"][k0 + n :] = start
    track = track_players(calib, detections(cam, t, truth))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=4 * len(t))


# ---------------------------------------------------------------- cambio de lado
def _side_change_scenario(lanes: dict[str, float], walk_s: float = 6.0, after_s: float = 10.0):
    """Juego normal 8 s, luego ambas parejas cambian de lado por los carriles dados (x) y siguen
    jugando en la otra mitad. Devuelve también el instante real de cada cambio: cuando el
    último de los dos compañeros pasa la red."""
    before = times(8.0)
    play0 = wander(before, 5)
    n_walk = round(walk_s * FPS)
    after = times(after_s)
    play1 = wander(after, 6)
    swap = {"P1": "P3", "P2": "P4", "P3": "P1", "P4": "P2"}  # nueva posición base
    truth, cross_t = {}, {}
    third = n_walk // 3
    for pid in PLAYER_IDS:
        start, target, lane = play0[pid][-1], play1[swap[pid]][0], lanes[pid]
        path = np.vstack([
            segment(start, (lane, start[1]), third),
            segment((lane, start[1]), (lane, target[1]), third),
            segment((lane, target[1]), target, n_walk - 2 * third),
        ])
        truth[pid] = np.vstack([play0[pid], path, play1[swap[pid]]])
    t = times(len(truth["P1"]) / FPS)
    for team, (a, b) in (("T1", ("P1", "P2")), ("T2", ("P3", "P4"))):
        ks = [int(np.argmax((truth[p][:, 1] > NET_Y) if team == "T1" else (truth[p][:, 1] < NET_Y)))
              for p in (a, b)]
        cross_t[team] = max(ks) / FPS
    return t, truth, cross_t


SIDE_CHANGE_LANES = {
    # T1 por la izquierda y T2 por la derecha, dentro de la pista
    "opposite_sides": {"P1": 0.6, "P2": 1.1, "P3": 9.4, "P4": 8.9},
    # todos rodean el poste por fuera del lateral izquierdo y se cruzan entre parejas
    "same_side_outside": {"P1": -0.3, "P2": -0.8, "P3": 0.5, "P4": 1.0},
}


@pytest.mark.parametrize("lanes", list(SIDE_CHANGE_LANES))
def test_both_teams_change_sides(cam, calib, lanes):
    t, truth, cross_t = _side_change_scenario(SIDE_CHANGE_LANES[lanes])
    track = track_players(calib, detections(cam, t, truth))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=4 * len(t))
    assert len(track.side_changes) == 2
    changes = {c.team: c for c in track.side_changes}
    assert changes["T1"].new_side == "far" and changes["T2"].new_side == "near"
    for team in ("T1", "T2"):
        assert abs(changes[team].t - cross_t[team]) <= 1.0, (team, changes[team].t, cross_t[team])


def _visit_other_side(truth, pids, k0: int, stay_s: float, walk_s: float = 1.5):
    """Los jugadores dados van de forma suave al otro lado (1,5 m pasada la red), se quedan
    `stay_s` segundos y vuelven a su posición real. Devuelve el último fotograma tocado."""
    n_walk, n_stay = round(walk_s * FPS), round(stay_s * FPS)
    for pid in pids:
        start = truth[pid][k0].copy()
        other = (start[0], 2 * NET_Y - 8.5 if start[1] < NET_Y else 8.5)
        back = truth[pid][k0 + 2 * n_walk + n_stay].copy()
        path = np.vstack([segment(start, other, n_walk), np.tile(other, (n_stay, 1)), segment(other, back, n_walk)])
        truth[pid][k0 : k0 + len(path)] = path
    return k0 + 2 * n_walk + n_stay


@pytest.mark.parametrize(("pids", "stay_s", "reported"), [
    (("P1",), 8.0, False),  # un solo jugador al otro lado, aunque sea mucho rato
    (("P1", "P2"), 4.0, False),  # la pareja, menos de 5 s
    (("P1", "P2"), 6.5, True),  # la pareja, más de 5 s: cambio de ida y, al volver, de vuelta
])
def test_side_change_requires_both_partners_for_5s(cam, calib, pids, stay_s, reported):
    t = times(18.0)
    truth = wander(t, 7)
    _visit_other_side(truth, pids, round(2 * FPS), stay_s)
    track = track_players(calib, detections(cam, t, truth))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=4 * len(t))
    got = [(c.team, c.new_side) for c in track.side_changes]
    assert got == ([("T1", "far"), ("T1", "near")] if reported else [])


def test_home_positions_are_realistic():
    for pid, (x, y) in HOME.items():
        assert 0 < x < 10 and (y < NET_Y) == (pid in ("P1", "P2"))


# ---------------------------------------------------------------- regresiones de la revisión
def _still(pos, n=150):
    return np.tile(pos, (n, 1)).astype(float)


@pytest.mark.parametrize(("hidden_frames", "occluded_frames"), [(30, 3), (9, 1)])
def test_partner_reappears_while_other_partner_occluded(cam, calib, hidden_frames, occluded_frames):
    """P1 (oculto) reaparece junto a P2 justo cuando P2 no se detecta: el track de P2, recién
    visto, no puede quedarse la detección de P1 a 0,8 m."""
    truth = {"P1": _still((6.2, 6.0)), "P2": _still((7.0, 6.0)), "P3": _still((3, 13.5)), "P4": _still((7, 14))}
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P1"][90 - hidden_frames : 90] = np.nan
    observed["P2"][90 : 90 + occluded_frames] = np.nan
    track = track_players(calib, detections(cam, times(5.0), observed))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=_visible(observed))


def test_reappearing_player_across_net_not_stolen(cam, calib):
    """P3 (lado lejano) reaparece pegado a la red cuando P1 (lado cercano) no se detecta."""
    truth = {"P1": _still((5.0, 9.6)), "P2": _still((7.0, 6.0)), "P3": _still((5.3, 10.4)), "P4": _still((7, 14))}
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P3"][60:90] = np.nan
    observed["P1"][90:92] = np.nan
    track = track_players(calib, detections(cam, times(5.0), observed))
    _assert_clean(identity_report(track, truth), max_mean=1e-6, tracked=_visible(observed))


def test_player_lost_outside_lines_recovers_inside(cam, calib):
    """P2 sale por la puerta lateral, deja de verse 0,5 s fuera y vuelve: no hay cambio de
    identidad. Por diseño, fuera de las líneas tras un hueco no se recupera hasta que vuelve
    a entrar (se pierden como mucho los fotogramas que sigue fuera)."""
    t = times(8.0)
    truth = wander(t, 9)
    k0 = 60
    start = truth["P2"][k0].copy()
    door = (10.6, start[1])
    truth["P2"][k0 : k0 + 120] = np.vstack([segment(start, door, 30), np.tile(door, (60, 1)), segment(door, start, 30)])
    truth["P2"][k0 + 120 :] = start
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P2"][k0 + 30 : k0 + 45] = np.nan
    track = track_players(calib, detections(cam, t, observed))
    rep = identity_report(track, truth)
    _assert_clean(rep, max_mean=1e-6)
    assert rep["tracked"] >= _visible(observed) - 60
    assert not np.isnan(track.positions["P2"][k0 + 120 :]).any()  # dentro, siempre seguido


# ---------------------------------------------------------------- oclusion por un companero (T-248)
def _hidden_behind_mate(cam, calib, x1, xp, seed, gap_frames=12, geom="L", **kw):
    """Geometria «L» (la de siempre): P1 quieto en (x1; 5,0) con P2 delante en (x1 + 0,5; 4,6) (cajas solapadas), P1 sin
    deteccion `gap_frames` fotogramas (12 = 0,4 s) y una persona quieta fuera de las lineas en (xp; 5,0). Geometria «R»
    (espejo, T-255): el oculto es P2 en (x1; 5,0), P1 delante en (x1 - 0,5; 4,6). Devuelve (limpio, hueco todo NaN, oculto
    marcado ocluido en algun fotograma del hueco)."""
    hid, mate, dx = ("P1", "P2", 0.5) if geom == "L" else ("P2", "P1", -0.5)
    t = times(6.0)
    truth = wander(t, 4)
    truth[hid] = np.tile((x1, 5.0), (len(t), 1))
    truth[mate] = np.tile((x1 + dx, 4.6), (len(t), 1))
    observed = {p: v.copy() for p, v in truth.items()}
    gap = slice(90, 90 + gap_frames)
    observed[hid][gap] = np.nan
    frames = detections(cam, t, observed, extra_people=[(xp, 5.0)])
    if seed:
        add_ankle_noise(frames, 2.0, seed)
    tracker = PlayerTracker(calib, **kw)
    marked = False
    for k, fd in enumerate(frames):
        tracker.update(fd)
        if gap.start <= k < gap.stop and tracker.tracks[hid].occluded:
            marked = True
    track = tracker.result()
    rep = identity_report(track, truth, far_m=1.0 if seed else 0.5)
    clean = rep["wrong"] == 0 and rep["switches"] == 0 and rep["far"] == 0
    return clean, bool(np.isnan(track.positions[hid][gap]).all()), marked


_HIDDEN_RUNS = [(x1, xp, seed) for x1, xp in ((0.5, -0.8), (0.8, -0.5)) for seed in range(4)]


@pytest.mark.parametrize(("x1", "xp", "seed"), _HIDDEN_RUNS)
def test_person_outside_lines_next_to_occluded_player_is_not_inherited(cam, calib, x1, xp, seed):
    """SC-n1: una persona quieta fuera de las lineas a 1,3 m de un jugador ocluido 0,4 s detras de su companero no
    hereda su identidad: el hueco queda NaN y la identidad limpia (la excepcion del ocluido excluye a los libres)."""
    clean, gap_nan, marked = _hidden_behind_mate(cam, calib, x1, xp, seed)
    assert marked  # la marca de ocluido salta: sin ella el test no ejercita la excepcion
    assert clean and gap_nan


def test_longer_outside_window_without_exclusion_fails_the_control(cam, calib, monkeypatch):
    """SC-n1': sin la exclusion de los libres el control falla en al menos una ejecucion: el control muerde. Desde
    T-255 la exclusion actua en todo el hueco, asi que `outside_max_gap_s` = 0,5 ya no la quita: se quita anulando
    la marca de ocluido (nadie queda ocluido, ningun `free_outside`) ademas de la ventana larga."""
    monkeypatch.setattr(PlayerTracker, "_mark_occluded", lambda *a, **k: None)
    results = [_hidden_behind_mate(cam, calib, x1, xp, s, outside_max_gap_s=0.5) for x1, xp, s in _HIDDEN_RUNS]
    assert not all(clean and nan for clean, nan, _ in results)


_SHORT_DS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)


def _short_gap_run(cam, calib, geom, d, seed, **kw):
    xp = -0.5 if geom == "L" else 10.5
    x1 = xp + d if geom == "L" else xp - d
    return _hidden_behind_mate(cam, calib, x1, xp, seed, gap_frames=6, geom=geom, **kw)


@pytest.mark.parametrize("geom", ["L", "R"])
@pytest.mark.parametrize("d", _SHORT_DS)
def test_person_outside_lines_close_to_occluded_player_short_gap(cam, calib, geom, d):
    """SC-n2 / SC-n2R (T-255): una persona quieta fuera de las lineas a 0,6-1,3 m de un jugador ocluido 6 fotogramas
    detras de su companero no hereda su identidad (los primeros 0,2 s tambien): identidad limpia y hueco NaN, en las
    4 ejecuciones (sin ruido y 2 px, semillas 1-3), con la marca de ocluido saltando."""
    for seed in range(4):
        clean, gap_nan, marked = _short_gap_run(cam, calib, geom, d, seed)
        assert marked, (geom, d, seed)
        assert clean and gap_nan, (geom, d, seed)


def test_short_gap_without_occlusion_mark_fails_the_control(cam, calib, monkeypatch):
    """SC-n2-mec (T-255): sin la marca de ocluido (anulada) el control de hueco corto con d = 0,6-1,1 muerde: al menos
    una ejecucion no limpia o con el hueco sin NaN (el rojo de `main` dentro del test)."""
    monkeypatch.setattr(PlayerTracker, "_mark_occluded", lambda *a, **k: None)
    bad = 0
    for d in _SHORT_DS[:6]:
        for seed in range(4):
            clean, gap_nan, _ = _short_gap_run(cam, calib, "L", d, seed)
            bad += not (clean and gap_nan)
    assert bad >= 1


def test_occluded_max_gap_must_not_be_below_outside_max_gap(calib):
    """SC-v: `occluded_max_gap_s` < `outside_max_gap_s` es un error."""
    with pytest.raises(ValueError):
        PlayerTracker(calib, occluded_max_gap_s=0.1)


# ---------------------------------------------------------------------- T-253: corrección geométrica entre compañeros
def _overtake(gap=0.15, near=True):
    """SC-5: P1 y P2 en el mismo carril (separados `gap` m en `x`); el segundo adelanta al primero (-3,7 frente a
    -1,4 m/s en `y`; en el lado lejano, +y) tras 0,5 s quietos. La otra pareja, quieta. Devuelve `(t, truth)`."""
    t = np.arange(81) / FPS
    tm = np.maximum(t - 0.5, 0.0)
    sgn, yp = (1.0, 6.9) if near else (-1.0, 13.1)
    a = np.c_[np.full_like(t, 5.0), yp + sgn * -1.4 * (tm - 0.7)]
    b = np.c_[np.full_like(t, 5.0 + gap), yp + sgn * -3.7 * (tm - 0.7)]
    c = np.tile((3.0, 13.5 if near else 6.5), (len(t), 1))
    d = np.tile((7.0, 14.0 if near else 6.0), (len(t), 1))
    parts = (a, b, c, d) if near else (c, d, a, b)
    return t, dict(zip(PLAYER_IDS, parts, strict=True))


def _origin_of(cam, calib, t, truth, seed, noise, **kw):
    frames = add_ankle_noise(detections(cam, t, truth, shuffle_seed=seed, tag_origin=True), noise, seed)
    tr = PlayerTracker(calib, appearance=False, **kw)
    for fd in frames:
        tr.update(fd)
    res = tr.result()
    return origin_report(res, frames, truth)["origin"], identity_report(res, truth)["wrong"]


def test_same_direction_overtake_close_partners(cam, calib):
    """SC-5 (T-253): adelantamiento a 0,15 m en el mismo carril (cruce A de F3b), lado cercano, semillas 0-19: con 2 px
    Sigma `origen` <= la mitad de la del tracker sin la correccion (`swap_geo=False`), ninguna semilla por encima, y
    con 0 px 0 fotogramas."""
    t, truth = _overtake(0.15)
    off = [_origin_of(cam, calib, t, truth, s, 2.0, swap_geo=False)[0] for s in range(20)]
    on = [_origin_of(cam, calib, t, truth, s, 2.0, swap_geo=True)[0] for s in range(20)]
    assert sum(off) > 0, off  # el rojo de `main` dentro del test
    assert all(a <= b for a, b in zip(on, off, strict=True)), (on, off)
    assert sum(on) <= sum(off) // 2, (sum(on), sum(off))
    assert all(_origin_of(cam, calib, t, truth, s, 0.0, swap_geo=True)[0] == 0 for s in range(20))


@pytest.mark.parametrize("noise", [0.0, 1.0, 2.0])
def test_geometric_correction_abstains_when_partners_stop_together(cam, calib, noise):
    """SC-6 (T-253): `meet_and_stop` («coinciden»): los compañeros se paran juntos y la geometria no los distingue; la
    correccion se abstiene: por semilla, `origen` y fotogramas mal <= los de `swap_geo=False`."""
    for seed in range(20):
        t, truth = meet_and_stop(seed)
        off = _origin_of(cam, calib, t, truth, seed, noise, swap_geo=False)
        on = _origin_of(cam, calib, t, truth, seed, noise, swap_geo=True)
        assert on[0] <= off[0] and on[1] <= off[1], (seed, on, off)


# Batería de no regresión (revisión de T-253): escenarios fuera de F3b en los que `swap_geo=True` no puede quedar por
# encima de `swap_geo=False` en ninguna semilla (`origen`, 2 px salvo que se diga otra cosa).
def _approach_turn(d_min, near=True, n=150):
    """Los compañeros se acercan hasta `d_min` m (en `x`, mismo `y`) y se dan la vuelta sin cruzarse."""
    t = np.arange(n) / FPS
    y = 6.0 if near else 14.0
    h = n // 2
    a = np.vstack([segment((2.5, y), (5.0 - d_min / 2, y), h), segment((5.0 - d_min / 2, y), (2.5, y), n - h)])
    b = np.vstack([segment((7.5, y), (5.0 + d_min / 2, y), h), segment((5.0 + d_min / 2, y), (7.5, y), n - h)])
    other = ((3.0, 14.0), (7.0, 14.5)) if near else ((3.0, 6.0), (7.0, 6.5))
    c, e = (np.tile(p, (n, 1)) for p in other)
    return t, dict(zip(PLAYER_IDS, (a, b, c, e) if near else (c, e, a, b), strict=True))


def _wander_mates(seed, near=True, n=240):
    """Compañeros siempre a 0,2-1,0 m con deriva aleatoria (control del revisor adversarial de T-253)."""
    t = np.arange(n) / FPS
    rng = np.random.default_rng(seed)
    c = np.cumsum(rng.normal(0, 0.05, (n, 2)), axis=0)
    c = 5.0 + (c - c.mean(0)) * 0.5
    ctr = np.c_[c[:, 0], (6.0 if near else 14.0) + c[:, 1]]
    off = np.c_[0.6 + 0.4 * np.sin(t * 2.0 + seed), 0.3 * np.sin(t * 1.3)]
    a, b = ctr - off / 2, ctr + off / 2
    c, e = (np.tile((x, 14.0 if near else 6.0), (n, 1)) for x in (3.0, 7.0))
    return t, dict(zip(PLAYER_IDS, (a, b, c, e) if near else (c, e, a, b), strict=True))


def _closest_frame(truth, ids=("P1", "P2")):
    d = np.linalg.norm(truth[ids[0]] - truth[ids[1]], axis=1)
    return int(np.argmin(d))


def _nr_run(cam, calib, t, truth, seed, noise=2.0, observed=None, drop=0.0, **kw):
    """`(origen, fotogramas mal)` de una ejecución. `observed` = lo que ve el detector (por defecto la verdad);
    `drop` = fracción de fotogramas enteros perdidos (la verdad se recorta igual)."""
    frames = add_ankle_noise(detections(cam, t, observed or truth, shuffle_seed=seed, tag_origin=True), noise, seed)
    if drop:
        keep = np.random.default_rng(seed).random(len(frames)) > drop
        frames = [f for f, k in zip(frames, keep, strict=True) if k]
        truth = {p: v[keep] for p, v in truth.items()}
    tr = PlayerTracker(calib, appearance=False, **kw)
    for fd in frames:
        tr.update(fd)
    res = tr.result()
    return origin_report(res, frames, truth)["origin"], identity_report(res, truth)["wrong"], len(tr.swaps)


def _assert_not_worse(cam, calib, make, noise=2.0, drop=0.0, seeds=range(20)):
    """`make(seed) -> (t, truth, observed|None)`; por semilla `origen` y fotogramas mal con la corrección <= sin ella."""
    rows = []
    for s in seeds:
        t, truth, obs = make(s)
        off = _nr_run(cam, calib, t, truth, s, noise, obs, drop, swap_geo=False)
        on = _nr_run(cam, calib, t, truth, s, noise, obs, drop, swap_geo=True)
        rows.append((s, off[:2], on[:2]))
    assert all(on[0] <= off[0] and on[1] <= off[1] for _, off, on in rows), rows
    return rows


@pytest.mark.parametrize("near", [True, False])
@pytest.mark.parametrize("d_min", [0.3, 0.4, 0.5])
def test_geometric_correction_not_worse_when_partners_approach_and_turn(cam, calib, d_min, near):
    """Se acercan hasta `d_min` y se dan la vuelta: ninguna semilla peor (semillas 0-19, 2 px)."""
    t, truth = _approach_turn(d_min, near)
    _assert_not_worse(cam, calib, lambda s: (t, truth, None))


@pytest.mark.parametrize("scenario", ["overtake_near", "overtake_far", "cross_near", "turn_near"])
def test_geometric_correction_not_worse_with_injected_outliers(cam, calib, scenario):
    """Outlier de ~0,5 m en `y` en uno de los compañeros durante 3 fotogramas cerca del punto más cercano: ninguna
    semilla peor."""
    t, truth, ids = _nr_scenario(scenario)
    k = _closest_frame(truth, ids)
    obs = {p: v.copy() for p, v in truth.items()}
    obs[ids[0]][k + 2 : k + 5, 1] += 0.5
    _assert_not_worse(cam, calib, lambda s: (t, truth, obs))


@pytest.mark.parametrize("scenario", ["overtake_near", "overtake_far", "cross_near", "turn_near"])
def test_geometric_correction_not_worse_with_hidden_partner_near_the_crossing(cam, calib, scenario):
    """Detecciones del compañero tapado eliminadas (6 fotogramas) en el punto más cercano: ninguna semilla peor."""
    t, truth, ids = _nr_scenario(scenario)
    k = _closest_frame(truth, ids)
    obs = {p: v.copy() for p, v in truth.items()}
    obs[ids[1]][k - 3 : k + 3] = np.nan
    _assert_not_worse(cam, calib, lambda s: (t, truth, obs))


def _nr_scenario(scenario):
    if scenario == "overtake_near":
        t, truth = _overtake(0.15)
    elif scenario == "overtake_far":
        t, truth = _overtake(0.27, near=False)
    elif scenario == "cross_near":
        t, truth, _ = _crossing(0.3, 1.5)
    else:
        t, truth = _approach_turn(0.3)
    return t, truth, ("P3", "P4") if scenario == "overtake_far" else ("P1", "P2")


@pytest.mark.parametrize("near", [True])  # lejano: límite conocido, celda `wander` de la batería «límites conocidos»
def test_geometric_correction_not_worse_for_mates_always_close_with_noise_and_gaps(cam, calib, near):
    """Revision adversarial de T-253: compañeros siempre a 0,2-1,0 m, 3 px de ruido y 20 % de fotogramas perdidos:
    ninguna semilla peor (lado cercano; el lejano es un límite conocido, ver la batería)."""
    _assert_not_worse(cam, calib, lambda s: (*_wander_mates(s, near), None), noise=3.0, drop=0.2)


def test_default_tracker_has_geometric_correction_off(calib):
    """SC-a1 (T-253 (a)): por defecto `swap_geo` y `appearance` están apagados (opción B del PO, ADR-025)."""
    tr = PlayerTracker(calib)
    assert tr.swap_geo is False and tr.appearance is False
    assert PlayerTracker(calib, swap_geo=True).swap_geo is True


# ------------------------------------------------------------- batería «límites conocidos» (T-253 (c), opción B)
def _x_cross(gap, near=True):
    """Cruce en X: la pareja corrida es la de `_crossing(gap, 1.8)` (5 m en 1,8 s, separación `gap` en `y`); la otra
    pareja, quieta en sus posiciones de partida de `_crossing`. Devuelve `(t, truth)`."""
    t, truth, _ = _crossing(gap, 1.8)
    moved = ("P1", "P2") if near else ("P3", "P4")
    return t, {p: (v if p in moved else np.tile(v[0], (len(t), 1))) for p, v in truth.items()}


def _approach_brake(sep, v, near=True, a=5.0):
    """Se acercan y se dan la vuelta con frenada: los compañeros, a la misma `y` (6,0 / 14,0) y simétricos respecto a
    `x = 5`, avanzan 1,0 s a `v` m/s hacia el centro, frenan con aceleración constante `a` hacia fuera durante `2v/a` s
    (el punto de giro, velocidad 0, queda a separación `sep`) y se alejan 1,0 s a `v`. La otra pareja, quieta."""
    brake = 2 * v / a
    t = np.arange(round((2.0 + brake) * FPS) + 1) / FPS
    tb = np.clip(t - 1.0, 0.0, brake)  # tiempo dentro de la frenada
    turn_in = v * v / (2 * a)  # lo que avanza hacia el centro hasta el giro
    # desplazamiento hacia el centro: 1 s a v, frenada hasta el giro (avanza v·τ − a·τ²/2) y vuelta con v
    disp = v * np.minimum(t, 1.0) + v * tb - 0.5 * a * tb**2 - v * np.maximum(t - 1.0 - brake, 0.0)
    x0 = 0.5 * sep + turn_in + v * 1.0  # distancia al eje x = 5 en el instante inicial
    y = 6.0 if near else 14.0
    pa = np.c_[5.0 - x0 + disp, np.full_like(t, y)]
    pb = np.c_[5.0 + x0 - disp, np.full_like(t, y)]
    other = ((3.0, 14.0), (7.0, 14.5)) if near else ((3.0, 6.0), (7.0, 6.5))
    c, e = (np.tile(p, (len(t), 1)) for p in other)
    return t, dict(zip(PLAYER_IDS, (pa, pb, c, e) if near else (c, e, pa, pb), strict=True))


def _known_cells():
    """Las 30 celdas de la batería: `clave -> (make(seed) -> (t, truth), ruido_px, fotogramas_perdidos)`.
    Claves: `("overtake", gap, lado)`, `("xcross", gap, lado)`, `("brake", sep, v, lado)`, `("wander", lado)`,
    `("meet", px)`; lado = `"near"`/`"far"`."""
    cells = {}
    for side in ("near", "far"):
        near = side == "near"
        for gap in (0.15, 0.27):
            cells[("overtake", gap, side)] = (lambda s, g=gap, n=near: _overtake(g, n), 2.0, 0.0)
            cells[("xcross", gap, side)] = (lambda s, g=gap, n=near: _x_cross(g, n), 2.0, 0.0)
        for sep in (0.15, 0.25, 0.35):
            for v in (1.0, 2.0, 3.0):
                cells[("brake", sep, v, side)] = (lambda s, p=sep, w=v, n=near: _approach_brake(p, w, n), 2.0, 0.0)
    cells[("wander", "far")] = (lambda s: _wander_mates(s, near=False), 3.0, 0.2)
    for px in (0.0, 1.0, 2.0):
        cells[("meet", px)] = (lambda s: meet_and_stop(s), px, 0.0)
    return cells


def _measure_cell(cam, calib, key, noise=None, seeds=range(20), **kw):
    """`(off, on)`: por semilla `(origen, fotogramas mal, intercambios)` con `swap_geo=False` y con `swap_geo=True`
    (+ `kw`, p. ej. un `swap_geo_margin` distinto). `noise` sustituye el ruido de la celda (vueltas a 0 px)."""
    make, px, drop = _known_cells()[key]
    px = px if noise is None else noise
    off, on = [], []
    for s in seeds:
        t, truth = make(s)
        off.append(_nr_run(cam, calib, t, truth, s, px, None, drop, swap_geo=False))
        on.append(_nr_run(cam, calib, t, truth, s, px, None, drop, swap_geo=True, **kw))
    return off, on


# Techos de la batería: `clave -> (off, on, worse)` = Σ `origen` de las semillas 0-19 con `swap_geo=False` (= `main`),
# Σ con `swap_geo=True` y nº de semillas con `origen` «geo» > apagada. Medidos UNA vez con `players.py` de `362eed2`
# (T-253, opción B del PO); exactamente lo medido, sin holgura. Subir un techo es cambio de criterio (PO, INVARIANTS).
# Las celdas con `on > off` o `worse > 0` son LIMITACIONES CONOCIDAS de la corrección (diario de T-253).
GEO_KNOWN_LIMITS = {
    ("overtake", 0.15, "near"): (380, 0, 0),
    ("overtake", 0.15, "far"): (536, 762, 7),
    ("overtake", 0.27, "near"): (0, 0, 0),
    ("overtake", 0.27, "far"): (158, 80, 0),
    ("xcross", 0.15, "near"): (0, 0, 0),
    ("xcross", 0.15, "far"): (0, 0, 0),
    ("xcross", 0.27, "near"): (0, 0, 0),
    ("xcross", 0.27, "far"): (336, 0, 0),
    ("brake", 0.15, 1.0, "near"): (224, 336, 2),
    ("brake", 0.15, 2.0, "near"): (350, 140, 0),
    ("brake", 0.15, 3.0, "near"): (328, 0, 0),
    ("brake", 0.25, 1.0, "near"): (0, 0, 0),
    ("brake", 0.25, 2.0, "near"): (0, 0, 0),
    ("brake", 0.25, 3.0, "near"): (0, 0, 0),
    ("brake", 0.35, 1.0, "near"): (0, 0, 0),
    ("brake", 0.35, 2.0, "near"): (0, 0, 0),
    ("brake", 0.35, 3.0, "near"): (0, 0, 0),
    ("brake", 0.15, 1.0, "far"): (616, 728, 3),
    ("brake", 0.15, 2.0, "far"): (840, 420, 1),
    ("brake", 0.15, 3.0, "far"): (820, 984, 3),
    ("brake", 0.25, 1.0, "far"): (300, 120, 0),
    ("brake", 0.25, 2.0, "far"): (216, 0, 0),
    ("brake", 0.25, 3.0, "far"): (168, 84, 0),
    ("brake", 0.35, 1.0, "far"): (0, 0, 0),
    ("brake", 0.35, 2.0, "far"): (74, 0, 0),
    ("brake", 0.35, 3.0, "far"): (0, 0, 0),
    ("wander", "far"): (1999, 2135, 1),
    ("meet", 0.0): (0, 0, 0),
    ("meet", 1.0): (1586, 1586, 0),
    ("meet", 2.0): (1502, 1424, 0),
}


def _check_known_limit(key, off, on):
    """SC-c1 / SC-c3 de una celda: `off` es lo de `main`; `on` y `worse` no superan el techo; `meet_and_stop` sin ninguna
    semilla peor ni en `origen` ni en fotogramas mal (criterio, no medida)."""
    c_off, c_on, c_worse = GEO_KNOWN_LIMITS[key]
    s_off, s_on = sum(r[0] for r in off), sum(r[0] for r in on)
    worse = sum(b[0] > a[0] for a, b in zip(off, on, strict=True))
    assert s_off == c_off, (key, "off", s_off, c_off)
    assert s_on <= c_on, (key, "on", s_on, c_on)
    assert worse <= c_worse, (key, "worse", worse, c_worse)
    if key[0] == "meet":
        assert all(b[0] <= a[0] and b[1] <= a[1] for a, b in zip(off, on, strict=True)), (key, off, on)


def _key_id(key):
    return "-".join(str(k) for k in key)


def test_geo_known_limits_cover_the_thirty_cells():
    """La constante cubre exactamente las 30 celdas del criterio (c): 4 adelantamientos, 4 cruces en X, 18 vueltas con
    frenada, `wander` lejano y 3 `meet_and_stop`."""
    assert set(GEO_KNOWN_LIMITS) == set(_known_cells())
    assert len(GEO_KNOWN_LIMITS) == 30


@pytest.mark.parametrize("key", list(GEO_KNOWN_LIMITS), ids=_key_id)
def test_geo_known_limits(cam, calib, key):
    """SC-c1, SC-c3 (T-253 (c)): por celda, semillas 0-19, `swap_geo=True` frente a `swap_geo=False`: `off` fijado (es
    `main`), `on` y nº de semillas peor por debajo del techo medido; `meet_and_stop` a 0, 1 y 2 px sin semilla peor."""
    off, on = _measure_cell(cam, calib, key)
    _check_known_limit(key, off, on)


def test_geo_known_limits_total_not_worse():
    """SC-c2: Σ de los techos `on` <= Σ de los `off` de las 30 celdas. Con los tests por celda (`off` == constante,
    `on` <= techo) implica Σ real «geo» <= Σ real apagada, sin repetir la medida ni compartir estado entre procesos."""
    on = sum(v[1] for v in GEO_KNOWN_LIMITS.values())
    off = sum(v[0] for v in GEO_KNOWN_LIMITS.values())
    assert on <= off, (on, off)


@pytest.mark.parametrize("key", [k for k in GEO_KNOWN_LIMITS if k[0] == "brake"], ids=_key_id)
def test_geo_known_limits_turns_without_noise_have_no_origin_frames(cam, calib, key):
    """SC-c4: con 0 px, las 18 celdas de vueltas con frenada tienen 0 fotogramas de `origen` con `swap_geo=True` en
    cada semilla."""
    _, on = _measure_cell(cam, calib, key, noise=0.0)
    assert all(r[0] == 0 for r in on), (key, [r[0] for r in on])


def test_geo_known_limits_control_a_looser_margin_breaks_a_ceiling(cam, calib):
    """SC-c5 (control del oráculo): con `swap_geo_margin=1.0` la celda de vueltas 0,25 m / 1 m/s cercano pasa de 0 a 60
    fotogramas de `origen` (medido) y la comprobación del techo falla: la batería discrimina. (Con 1.0 y 0.5 superan su
    techo 5 de las 30 celdas, ver el diario.)"""
    key = ("brake", 0.25, 1.0, "near")
    off, on = _measure_cell(cam, calib, key, swap_geo_margin=1.0)
    with pytest.raises(AssertionError):
        _check_known_limit(key, off, on)


def test_x_cross_and_approach_brake_generators():
    """Los generadores de la batería: el cruce en X intercambia izquierda/derecha de la pareja corrida y deja quieta la
    otra; las vueltas con frenada giran a la separación pedida con velocidad 0 y vuelven al punto de partida."""
    _, truth = _x_cross(0.15, near=False)
    assert truth["P3"][0, 0] < truth["P4"][0, 0] and truth["P3"][-1, 0] > truth["P4"][-1, 0]
    assert np.ptp(truth["P1"], axis=0).max() == 0 and np.ptp(truth["P2"], axis=0).max() == 0
    for sep, v in ((0.15, 1.0), (0.25, 2.0), (0.35, 3.0)):
        _, truth = _approach_brake(sep, v, near=True)
        d = truth["P2"][:, 0] - truth["P1"][:, 0]
        assert abs(d.min() - sep) < 1e-9, (sep, v, d.min())  # el giro cae justo en un fotograma a 30 fps
        assert np.allclose(truth["P1"][-1, 0] - truth["P1"][0, 0], 0.0, atol=1e-9)
        assert truth["P1"][:, 0].min() >= 0.9 and truth["P2"][:, 0].max() <= 9.1  # dentro de la pista


def test_geometric_window_from_measured_period(calib):
    """SC-7 (T-253): la ventana `w` (y `need`) sale del periodo medido en `fd.t`, no de fotogramas fijos: 15 a 30 fps,
    12 a 25 y 8 a 15; un flujo sin periodo valido usa 30 fps."""
    tr = PlayerTracker(calib, swap_geo=True)
    for fps, w in ((30.0, 15), (25.0, 12), (15.0, 8)):
        tr._times = list(np.arange(60) / fps)
        got_w, need = tr._geo_window(0)
        assert got_w == w, (fps, got_w)
        assert need == max(4, int(np.ceil(0.6 * w)))
    tr._times = [1.0, 1.0, np.nan]
    assert tr._geo_window(0)[0] == 15


@pytest.mark.parametrize("kw", [
    {"swap_geo_win_s": 0.0}, {"swap_geo_min_frac": 0.0}, {"swap_geo_min_frac": 1.5}, {"swap_geo_margin": 0.0},
    {"swap_geo_q_pos_m": 0.0}, {"swap_geo_q_vel_ms": -1.0}, {"swap_geo_sep_m": -0.1}, {"swap_geo_sep_sigma": -1.0},
    {"swap_geo_max": 0}, {"swap_geo_max": 1.5}, {"swap_geo_win_s": float("nan")},
    {"swap_geo_win_s": float("inf")}, {"swap_geo_max": float("inf")}, {"swap_geo_q_pos_m": float("inf")},
    {"swap_geo_q_vel_ms": float("inf")}, {"swap_geo_margin": float("inf")}, {"swap_geo_sep_m": float("inf")},
    {"swap_geo_sep_sigma": float("inf")}, {"swap_geo_max": float("nan")},
])
def test_invalid_swap_geo_params_raise(calib, kw):
    """T-253: los parametros de la correccion geometrica se validan como los demas."""
    with pytest.raises(ValueError):
        PlayerTracker(calib, swap_geo=True, **kw)
