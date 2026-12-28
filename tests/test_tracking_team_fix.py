"""T-306: deshacer la mezcla de las dos parejas (`team_fix`). Oráculo: origen de cada detección en `padel.sim`.

Semillas 0–19 (desarrollo); las 20–39 son la reserva de QA y ningún test las usa.

Las ejecuciones que comparten varios tests (`run_on`, `off_on`) se guardan por trabajador de pytest, y el fixture de
módulo `case` hace que pytest ponga seguidos los tests de un mismo escenario y ruido.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from player_scenarios import (
    LEGIT_KINDS,
    add_ankle_noise,
    add_descriptors,
    detections,
    ends_mixed,
    gate_side_change,
    legit_visit,
    max_speed,
    mix_frames,
    mix_scores,
    origin_frames,
    rivals_lost,
)
from test_tracking_players import SIDE_CHANGE_LANES, _side_change_scenario

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTracker, TeamFix, _side_change_step, track_players
from padel.types import PLAYER_IDS, team_of

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
SEEDS = range(20)
NOISES = (0.0, 2.0)
SCENARIOS = {
    "a1": functools.partial(gate_side_change, variant="a1"),
    "a2": functools.partial(gate_side_change, variant="a2"),
    "b": rivals_lost,
}


@functools.cache
def scenario(name: str, seed: int, fps: float = 30.0):
    return SCENARIOS[name](seed, fps=fps)


def run_tracker(frames, **kw):
    tracker = PlayerTracker(CALIB, **kw)
    for fd in frames:
        tracker.update(fd)
    return tracker, tracker.result()


@functools.cache
def run_on(name: str, seed: int, noise: float, fps: float = 30.0):
    """Un escenario con `team_fix=True`: `(t, meta, frames, tracker, track, origin)`. Compartido: no modificar."""
    t, _, observed, meta = scenario(name, seed, fps)
    frames = mix_frames(CAM, t, observed, seed, noise)
    tracker, track = run_tracker(frames, team_fix=True)
    return t, meta, frames, tracker, track, origin_frames(track, frames)


@functools.cache
def off_on(name: str, seed: int, noise: float):
    """La salida con el valor por defecto sobre las mismas detecciones que `run_on`. Compartida: no modificar."""
    return track_players(CALIB, run_on(name, seed, noise)[2])


def scores(name: str, seed: int, noise: float, fps: float = 30.0) -> dict:
    t, meta, _, _, _, origin = run_on(name, seed, noise, fps)
    return mix_scores(t, origin, meta["t_last"] + 1.0)


def same_until(a, b, n: int) -> bool:
    """Posiciones y cajas idénticas en los primeros `n` fotogramas."""
    return all(np.array_equal(getattr(a, attr)[p][:n], getattr(b, attr)[p][:n], equal_nan=True)
               for attr in ("positions", "bboxes") for p in PLAYER_IDS)


def frontier(tracker) -> int | None:
    """Primer fotograma que puede diferir de `main`: el menor `team_fixes[].cut_frame`."""
    return min((f.cut_frame for f in tracker.team_fixes), default=None)


# ----------------------------------------------------------------- SC1–SC5, SC8, SC10: los escenarios de la mezcla


@pytest.fixture(scope="module", params=[(n, noise) for n in SCENARIOS for noise in NOISES],
                ids=lambda c: f"{c[0]}-{c[1]:g}px")
def case(request) -> tuple[str, float]:
    return request.param


# (métrica por semilla que debe ser 0, semillas que la cumplen como mínimo)
# (a1): el criterio pide ≥ 16/20 con cada ruido (decisión del usuario, 2026-12-28). Los suelos de 19 y 17 son lo medido y
# quedan por encima del criterio como protección contra regresiones.
CRITERION = {
    ("a1", 0.0): ("other_team", 19),  # SC1
    ("a1", 2.0): ("other_team", 17),
    ("a2", 0.0): ("apart", 20),  # SC2
    ("a2", 2.0): ("apart", 20),
    ("b", 0.0): ("wrong", 20),  # SC3
    ("b", 2.0): ("wrong", 20),
}


def test_sc1_sc2_sc3_criterio(case):
    name, noise = case
    key, least = CRITERION[case]
    per_seed = [scores(name, s, noise) for s in SEEDS]
    fails = [s for s, r in zip(SEEDS, per_seed) if r[key]]
    assert len(SEEDS) - len(fails) >= least, f"fallan las semillas {fails}"
    assert [r["missing"] for r in per_seed] == [0] * len(SEEDS)  # no se cumple por dejar identidades sin detección


def test_sc5_identica_a_apagada_antes_de_la_frontera(case):
    name, noise = case
    corrected = 0
    for seed in SEEDS:
        t, _, _, tracker, track, _ = run_on(name, seed, noise)
        off = off_on(name, seed, noise)
        k = frontier(tracker)
        assert same_until(off, track, len(t) if k is None else k), seed
        if k is None:
            assert off.side_changes == track.side_changes, seed
        corrected += bool(tracker.team_fixes)
    assert corrected, "ninguna semilla ejercita la corrección"


def test_sc10_dos_ejecuciones_dan_la_misma_salida(case):
    name, noise = case
    for seed in SEEDS:
        t, _, frames, a, ta, _ = run_on(name, seed, noise)
        b, tb = run_tracker(frames, team_fix=True)  # segunda ejecución de verdad
        assert (a.team_fixes, ta.side_changes) == (b.team_fixes, tb.side_changes), seed
        assert same_until(ta, tb, len(t)), seed


CHANGED_SIDES = [("T1", "far"), ("T2", "near")]


def test_sc4_y_sc8_el_fallo_existe_y_los_cambios_de_lado_salen_bien(case):
    """SC4 (2 px): sin `team_fix` los escenarios acaban mezclados. SC8 (a1): en las semillas que cumplen, un cambio de
    lado por pareja con su mitad correcta."""
    name, noise = case
    if noise == 2.0:
        mixed = 0
        for seed in SEEDS:
            t, _, frames, _, _, _ = run_on(name, seed, noise)
            mixed += ends_mixed(t, origin_frames(off_on(name, seed, noise), frames))
        assert mixed >= 5, f"{name}: {mixed}/20"
    if name == "a1":
        ok = [s for s in SEEDS if not scores(name, s, noise)["other_team"]]
        for seed in ok:
            changes = run_on(name, seed, noise)[4].side_changes
            assert sorted((c.team, c.new_side) for c in changes) == CHANGED_SIDES, seed
        assert len(ok) >= 17


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("name", ["a1", "b"])
@pytest.mark.parametrize("fps", [15.0, 25.0])
def test_sc8_a_15_y_25_fps(name, noise, fps):
    key = "other_team" if name == "a1" else "wrong"
    fails = [s for s in range(5) if scores(name, s, noise, fps)[key]]
    assert not fails, f"fallan las semillas {fails}"


# ------------------------------------------------------------------------------ SC6: jugadas legítimas


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("kind", LEGIT_KINDS)
def test_sc6_jugadas_legitimas_sin_tocar_nada(kind, noise):
    for seed in SEEDS:
        t, _, observed, _ = legit_visit(seed, kind)
        frames = mix_frames(CAM, t, observed, seed, noise)
        tracker, on = run_tracker(frames, team_fix=True)
        off = track_players(CALIB, frames)
        assert tracker.team_fixes == [], seed
        assert same_until(off, on, len(t)) and off.side_changes == on.side_changes, seed


@pytest.mark.parametrize("lanes", list(SIDE_CHANGE_LANES))
def test_sc6_cambio_de_lado_que_main_ya_sigue(lanes):
    t, truth, _ = _side_change_scenario(SIDE_CHANGE_LANES[lanes])
    frames = detections(CAM, t, truth)
    tracker, on = run_tracker(frames, team_fix=True)
    off = track_players(CALIB, frames)
    assert tracker.team_fixes == []
    assert same_until(off, on, len(t)) and off.side_changes == on.side_changes


# ------------------------------------------------------------- encendida no cambia ninguna asignación (sin relevo)

QUIET = {"P1": (3.0, 6.0), "P2": (7.0, 6.0), "P3": (3.0, 14.0), "P4": (7.0, 14.0)}


@pytest.mark.parametrize(("first", "second", "y", "sep"), [
    ("P3", "P4", 16.0, 0.8), ("P3", "P4", 16.0, 1.0), ("P3", "P4", 17.0, 0.8), ("P3", "P4", 17.0, 1.0),
    ("P1", "P2", 6.0, 0.6),
])
def test_companeros_quietos_y_juntos_salen_igual_que_apagada(first, second, y, sep):
    """Uno reaparece justo cuando el otro, pegado a él, pierde un fotograma: nada que corregir, y encendida no puede
    dar la detección a quien no se la da el tracker por defecto (así se cruzaban para siempre)."""
    t = np.arange(240) / 30
    pos = {**QUIET, first: (5.0 - sep / 2, y), second: (5.0 + sep / 2, y)}
    observed = {p: np.tile(v, (len(t), 1)) for p, v in pos.items()}
    observed[first][60:90] = np.nan
    observed[second][90] = np.nan
    for seed in range(10):
        frames = mix_frames(CAM, t, observed, seed, 2.0)
        tracker, on = run_tracker(frames, team_fix=True)
        off = track_players(CALIB, frames)
        assert tracker.team_fixes == [], seed
        assert same_until(off, on, len(t)) and off.side_changes == on.side_changes, seed


# ------------------------------------------------------------------------- escenas a mano: corte, par elegido, sure

# P2 (cerca) pasa a la mitad lejana y P3 (lejos) a la cercana mientras no se ven; P1 y P4 no se mueven
HAND_START = {"P1": (2.0, 6.0), "P2": (7.0, 8.0), "P3": (3.0, 12.0), "P4": (8.0, 14.0)}
HAND_END = {"P2": (7.0, 12.0), "P3": (3.0, 8.0)}


def _hand_scene(gaps: dict[str, list[tuple[int, int]]], n: int = 300):
    """`gaps[pid]`: tramos `[desde, hasta)` sin detección. P2 y P3 cambian de sitio en su último hueco."""
    t = np.arange(n) / 30
    truth = {p: np.tile(v, (n, 1)) for p, v in HAND_START.items()}
    for pid, end in HAND_END.items():
        truth[pid][gaps[pid][-1][0]:] = end
    for pid, spans in gaps.items():
        for a, b in spans:
            truth[pid][a:b] = np.nan
    return t, truth


@pytest.mark.parametrize(("gaps", "cut"), [
    # solape: la primera de las dos reapariciones
    ({"P2": [(60, 90)], "P3": [(75, 105)]}, 90),
    # dos solapes: cuenta el último
    ({"P2": [(30, 45), (60, 90)], "P3": [(35, 50), (75, 105)]}, 90),
    # sin solape: la última reaparición
    ({"P2": [(45, 75)], "P3": [(90, 120)]}, 120),
], ids=["solape", "dos-solapes", "sin-solape"])
def test_corte_y_sure_con_un_solo_candidato(gaps, cut):
    t, truth = _hand_scene(gaps)
    tracker, _ = run_tracker(detections(CAM, t, truth), team_fix=True)
    decided = max(spans[-1][1] for spans in gaps.values()) + 150  # 5 s de reparto mezclado
    # sure=True: un solo candidato y P1 y P4 se han visto siempre, lejos de sus rivales
    assert tracker.team_fixes == [TeamFix(decided, cut, ("P2", "P3"), True)]


def test_con_dos_candidatos_se_supone_cambio_de_lado():
    """Las cuatro con hueco: T1 estaba confirmada en la mitad cercana, así que se intercambian el T1 que ahora está
    cerca (P1) y el T2 que ahora está lejos (P4), aunque los movidos fueron P2 y P3."""
    gaps = {"P1": [(30, 45)], "P2": [(60, 90)], "P3": [(75, 105)], "P4": [(135, 150)]}
    t, truth = _hand_scene(gaps)
    tracker, _ = run_tracker(detections(CAM, t, truth), team_fix=True)
    assert tracker.team_fixes == [TeamFix(255, 150, ("P1", "P4"), False)]


def test_al_corregir_se_cierra_el_episodio_abierto():
    """P1 y P2 acaban a 0,8 m, cada uno a un lado de la red, con su episodio abierto cuando se corrige P2 ↔ P3."""
    t, truth = _hand_scene({"P2": [(60, 90)], "P3": [(75, 105)]})
    walk = np.clip((np.arange(len(t)) - 130) / 90, 0.0, 1.0)[:, None]
    for pid, dst in (("P1", (6.0, 9.4)), ("P2", (6.0, 10.2))):
        seen = np.isfinite(truth[pid][:, 0]) & (np.arange(len(t)) >= 130)
        src = truth[pid][130].copy()
        truth[pid][seen] = src + walk[seen] * (np.array(dst) - src)
    frames = detections(CAM, t, truth)
    live = PlayerTracker(CALIB, team_fix=True, swap_geo=True)
    for fd in frames[:255]:
        live.update(fd)
    assert list(live._episodes) == ["T1"] and live.team_fixes == []
    live.update(frames[255])
    assert [f.pids for f in live.team_fixes] == [("P2", "P3")]
    assert live._episodes == {}


@pytest.mark.parametrize(("duration", "hidden", "witness"), [
    (3.0, (2.8, 3.0), True),  # deja de verse hace 0,2 s
    (3.0, (2.6, 3.0), False),  # hace 0,4 s
    (25.2, (0.0, 0.0), True),  # visto durante toda la ventana
    (25.2, (1.0, 25.0), False),  # ausente casi toda la ventana: el hueco cruza su borde
])
def test_testigo_de_sure_tiene_que_verse_en_toda_la_ventana(duration, hidden, witness):
    t = np.arange(round(duration * 30)) / 30
    truth = {p: np.tile(v, (len(t), 1)) for p, v in QUIET.items()}
    truth["P1"][(t >= hidden[0] - 1e-9) & (t < hidden[1] - 1e-9)] = np.nan
    tracker, _ = run_tracker(detections(CAM, t, truth), team_fix=True)
    assert tracker._witness("P1", float(t[-1])) is witness


def test_limite_declarado_hueco_reciente_en_las_cuatro_sin_cambio_de_lado():
    """(b), semilla 5, 2 px, más un hueco de 0,4 s en cada uno de los dos que se veían siempre: hay dos candidatos, se
    supone un cambio de lado que no lo hubo y las cuatro identidades acaban en la otra pareja."""
    t, _, observed, meta = scenario("b", 5)
    seen = {p: v.copy() for p, v in observed.items()}
    visible = [p for p in PLAYER_IDS if p not in meta["lost"]]
    for pid, after in zip(visible, (0.5, 1.1)):
        start = meta["t_last"] + after
        seen[pid][(t >= start) & (t < start + 0.4)] = np.nan
    frames = mix_frames(CAM, t, seen, 5, 2.0)
    tracker, track = run_tracker(frames, team_fix=True)
    assert [f.sure for f in tracker.team_fixes] == [False]
    origin = origin_frames(track, frames)
    assert [int(origin[p][-1]) // 2 for p in PLAYER_IDS] == [1, 1, 0, 0]


@pytest.mark.parametrize(("near_rival", "sure"), [(False, True), (True, False)], ids=["con-testigo", "sin-testigo"])
def test_sure_con_un_solo_candidato_exige_testigo(near_rival, sure):
    """P1 no vale de testigo (tiene un hueco; y sin hueco en P4 el par (P1, P4) no es candidato). `sure` depende
    entonces de P4: si está siempre lejos de sus rivales es cierta; si pasa a 0,4 m de P2, no."""
    t, truth = _hand_scene({"P2": [(60, 90)], "P3": [(75, 105)]})
    truth["P1"][30:45] = np.nan
    if near_rival:  # P4 se acerca andando a P2 y vuelve
        k = np.arange(len(t))
        way = np.clip(np.minimum((k - 120) / 45, (225 - k) / 45), 0.0, 1.0)[:, None]
        truth["P4"] = truth["P4"] + way * (np.array((7.0, 12.4)) - truth["P4"])
    tracker, _ = run_tracker(detections(CAM, t, truth), team_fix=True)
    assert tracker.team_fixes == [TeamFix(255, 90, ("P2", "P3"), sure)]


# ---------------------------------------------------------------------------------- SC9, SC12: estado y anotaciones


@pytest.mark.parametrize("name", SCENARIOS)
def test_sc12_cada_anotacion_casa_con_la_salida(name):
    checked = 0
    for seed in SEEDS:
        _, _, frames, tracker, _, _ = run_on(name, seed, 2.0)
        if not tracker.team_fixes:
            continue
        fix = tracker.team_fixes[0]
        a, b = fix.pids
        assert team_of(a) != team_of(b)
        assert fix.cut_frame <= fix.frame
        live = PlayerTracker(CALIB, team_fix=True)
        for fd in frames[: fix.frame]:
            live.update(fd)
        before = live.result()
        live.update(frames[fix.frame])
        after = live.result()
        cut, k = fix.cut_frame, fix.frame  # en los escenarios el número de fotograma es el índice
        for attr in ("positions", "bboxes"):
            for pid in PLAYER_IDS:
                source = {a: b, b: a}.get(pid, pid)
                np.testing.assert_array_equal(getattr(after, attr)[pid][:cut], getattr(before, attr)[pid][:cut])
                np.testing.assert_array_equal(getattr(after, attr)[pid][cut:k], getattr(before, attr)[source][cut:k])
        checked += 1
    assert checked


def _replayed_state(track, upto: int, min_s: float = 5.0):
    """Estado de cambio de lado antes del fotograma `upto`, repasando la historia corregida desde el principio:
    `(team_side, pending_side, cambios, última y)`."""
    team_side, pending, changes = {"T1": "near", "T2": "far"}, {}, []
    y = {p: float(track.positions[p][0, 1]) for p in PLAYER_IDS}
    for k in range(1, upto):
        for p in PLAYER_IDS:
            if np.isfinite(track.positions[p][k, 1]):
                y[p] = float(track.positions[p][k, 1])
        _side_change_step(float(track.times[k]), int(track.frames[k]), y, team_side, pending, changes, min_s)
    return team_side, pending, changes, y


def _descriptor_frames(name: str, seed: int):
    t, _, observed, _ = scenario(name, seed)
    frames = detections(CAM, t, observed, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    return add_ankle_noise(frames, 2.0, seed)


@pytest.mark.parametrize("name", SCENARIOS)
def test_las_copias_posteriores_al_corte_quedan_al_dia(name):
    """Tras corregir, ninguna copia posterior al corte guarda prototipos o estado de cambio de lado de antes de la
    corrección: una segunda corrección no puede restaurarlos."""
    checked, stale = 0, []
    for seed in SEEDS:
        live = PlayerTracker(CALIB, team_fix=True, appearance=True)
        done = 0
        for fd in _descriptor_frames(name, seed):
            live.update(fd)
            if len(live.team_fixes) == done:
                continue
            done = len(live.team_fixes)
            fix = live.team_fixes[-1]
            cut = fix.cut_frame  # en los escenarios el número de fotograma es el índice
            used = [s for s in live._snapshots if s.k <= cut][-1]
            track = live.result()
            for s in live._snapshots:
                if s.k <= cut:
                    continue
                checked += 1
                for pid in fix.pids:
                    (emb, n), (want, want_n) = s.protos[pid], used.protos[pid]
                    if n != want_n or not np.array_equal(emb, want):
                        stale.append((seed, s.k, pid, "prototipo"))
                team_side, pending, changes, y = _replayed_state(track, s.k)
                if (s.team_side, s.pending_side, s.n_side_changes, s.last_y) != (team_side, pending, len(changes), y):
                    stale.append((seed, s.k, "lado"))
    assert not stale, f"{len(stale)} obsoletas, p. ej. {stale[:5]}"
    assert checked, "ninguna copia posterior a un corte"


@pytest.mark.parametrize("swap_geo", [False, True])
def test_sc9_prototipos_y_cambios_de_lado_tras_corregir(swap_geo):
    kw = {"team_fix": True, "appearance": True, "swap_geo": swap_geo}
    checked = 0
    for seed in SEEDS:
        for name in ("a1", "a2"):
            frames = _descriptor_frames(name, seed)
            probe, _ = run_tracker(frames, **kw)
            if not probe.team_fixes:
                continue
            fix = probe.team_fixes[0]
            live = PlayerTracker(CALIB, **kw)
            copies = {}
            for k, fd in enumerate(frames[: fix.frame + 1]):
                copies[k] = {p: (tr.embedding, tr.n_emb) for p, tr in live.tracks.items()}
                live.update(fd)
            used = max(s.k for s in live._snapshots if s.k <= fix.cut_frame)
            assert swap_geo or used == fix.cut_frame
            for pid in fix.pids:
                emb, n = copies[used][pid]
                assert live.tracks[pid].n_emb == n
                np.testing.assert_array_equal(live.tracks[pid].embedding, emb)
            track = live.result()
            assert live.side_changes == _replayed_state(track, len(track.times))[2]
            checked += 1
            if checked >= 4:
                return
    assert checked, "ninguna corrección con descriptores"


def test_sin_copia_de_estado_no_se_corrige():
    for seed in SEEDS:
        t, _, observed, _ = scenario("a1", seed)
        frames = mix_frames(CAM, t, observed, seed, 0.0)
        tracker, _ = run_tracker(frames, team_fix=True)
        if tracker.team_fixes:
            break
    fix = tracker.team_fixes[0]
    live = PlayerTracker(CALIB, team_fix=True)
    for fd in frames[: fix.frame]:
        live.update(fd)
    live._snapshots = []
    live.update(frames[fix.frame])
    assert live.team_fixes == []


def test_limite_declarado_dos_rivales_con_hueco_al_otro_lado_se_corrige_mal():
    """Jugada legítima que se corrige MAL: dos rivales más de `team_fix_s` en la otra mitad, los dos con un hueco
    reciente. Límite declarado del diseño (la geometría no lo distingue de una mezcla)."""
    t, _, observed, _ = legit_visit(0, "dos_rivales_8s")
    seen = {p: v.copy() for p, v in observed.items()}
    for p in ("P2", "P3"):
        seen[p][(t >= 1.0) & (t < 1.5)] = np.nan
    frames = mix_frames(CAM, t, seen, 0, 0.0)[: 10 * 30]  # el vídeo acaba con los dos todavía al otro lado
    tracker, track = run_tracker(frames, team_fix=True)
    assert [f.pids for f in tracker.team_fixes] == [("P2", "P3")]
    assert mix_scores(t[: len(frames)], origin_frames(track, frames), 0.0)["other_team"] > 0


def test_limite_conocido_cambio_de_lado_escalonado_se_corrige_mal():
    """LÍMITE CONOCIDO, no es el comportamiento deseado (revisión del PR #277). Cambio de lado real: P2 y P3 cruzan la
    red sin verse 1 s (t = 2,5 s) y P1 y P4 la cruzan a la vista 25 s después. Entretanto hay un 2-2 legítimo, los dos
    que cruzaron tienen hueco reciente y se les cambia la etiqueta con `sure=True`. Cuando cruzan los otros dos esos
    huecos ya han salido de la ventana de 20 s: el error dura hasta el final y los dos cambios de lado se pierden.
    Apagada, la misma escena sale bien."""
    t = np.arange(round(44.5 * 30)) / 30

    def walk(*points):
        ts, xs, ys = zip(*points)
        return np.c_[np.interp(t, ts, xs), np.interp(t, ts, ys)]

    observed = {
        "P1": walk((26.0, 2, 6), (29.0, 2, 14)),
        "P2": walk((1, 7, 6), (2, 7, 9), (3, 7, 11), (4.5, 7, 14)),
        "P3": walk((1, 3, 14), (2, 3, 11), (3, 3, 9), (4.5, 3, 6)),
        "P4": walk((26.0, 8, 14), (29.0, 8, 6)),
    }
    for p in ("P2", "P3"):
        observed[p][(t >= 2.0) & (t < 3.0)] = np.nan
    frames = mix_frames(CAM, t, observed, 0, 0.0)
    tracker, on = run_tracker(frames, team_fix=True)
    off = track_players(CALIB, frames)
    assert [(f.pids, f.sure) for f in tracker.team_fixes] == [(("P2", "P3"), True)]
    assert [int(origin_frames(on, frames)[p][-1]) // 2 for p in PLAYER_IDS] == [0, 1, 0, 1]
    assert on.side_changes == []
    assert [int(origin_frames(off, frames)[p][-1]) for p in PLAYER_IDS] == [0, 1, 2, 3]
    assert sorted((c.team, c.new_side) for c in off.side_changes) == CHANGED_SIDES


@pytest.mark.parametrize("bad", [0, -1, 10.1, float("nan"), float("inf")])
def test_sc12_team_fix_s_no_valido(bad):
    with pytest.raises(ValueError, match="team_fix_s"):
        PlayerTracker(CALIB, team_fix=True, team_fix_s=bad)


def test_apagada_por_defecto_no_guarda_nada():
    t, _, observed, _ = scenario("a1", 0)
    tracker, _ = run_tracker(mix_frames(CAM, t, observed, 0, 2.0))
    assert not tracker.team_fix
    assert (tracker.team_fixes, tracker._snapshots, tracker._half) == ([], [], {})


# ------------------------------------------------------------------------------------------------ generadores


@pytest.mark.parametrize("name", SCENARIOS)
def test_generadores_cumplen_sus_condiciones(name):
    for seed in SEEDS:
        t, truth, observed, meta = scenario(name, seed)
        assert max_speed(truth) <= 8.0
        assert t[-1] - meta["t_last"] >= 21.0
        hidden = {p for p, v in observed.items() if np.isnan(v).any()}
        pairs = [(a, b) for i, a in enumerate(truth) for b in list(truth)[i + 1:]]
        sep = 0.5
        if name == "b":
            assert hidden == set(meta["lost"])
            pairs, sep = [("P1", "P2"), ("P3", "P4")], 1.0
            for p in meta["lost"]:
                gap_s = np.isnan(observed[p][:, 0]).sum() / 30
                assert 3.0 - 1 / 30 <= gap_s <= 5.0 + 1 / 30
        else:
            assert hidden == set(truth) - {meta["seen"]}
            assert (meta["seen"] is None) == (name == "a2")
            for p in hidden:  # «detrás de la valla» = más allá de court_margin
                assert truth[p][np.isnan(observed[p][:, 0]), 0].min() > 11.0
        for a, b in pairs:
            d = np.linalg.norm(observed[a] - observed[b], axis=1)
            assert d[np.isfinite(d)].min() >= sep


def test_generadores_no_dependen_de_fps():
    for name in SCENARIOS:
        _t30, truth30, _, meta30 = scenario(name, 0)
        t15, truth15, _, meta15 = scenario(name, 0, 15.0)
        assert meta15["t_last"] == meta30["t_last"]
        for p in truth30:
            assert np.allclose(truth15[p], truth30[p][::2][: len(t15)], atol=1e-9)


@pytest.mark.parametrize("kind", LEGIT_KINDS)
def test_legit_visit_cumple_sus_condiciones(kind):
    movers, away_s = LEGIT_KINDS[kind]
    for seed in SEEDS:
        _t, truth, observed, _ = legit_visit(seed, kind)
        assert max_speed(truth) <= 8.0
        assert not any(np.isnan(v).any() for v in observed.values())
        for i, a in enumerate(truth):
            for b in list(truth)[i + 1:]:
                assert np.linalg.norm(truth[a] - truth[b], axis=1).min() >= 1.0
        for p in movers:
            away = (truth[p][:, 1] > 10) if truth[p][0, 1] < 10 else (truth[p][:, 1] < 10)
            assert away.sum() / 30 == pytest.approx(away_s, abs=0.1)
