"""T-307: la ropa decide quién es quién tras un cambio de lado (`review_clothing`). Verdad: origen de cada detección.

Semillas 0–19 (desarrollo); las 500–519 son la reserva de QA y ningún test las usa.

El tracker no lee los descriptores (`appearance` apagada), así que su salida es la misma para todos los modos y se
guarda una vez por trabajador (`base`).
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from player_scenarios import (
    LEGIT_KINDS,
    add_descriptors,
    desc_latents,
    gate_side_change,
    legit_visit,
    mix_frames,
    mix_scores,
    origin_frames,
    rivals_lost,
)

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.clothing import review_clothing
from padel.tracking.players import PlayerTracker
from padel.types import PLAYER_IDS, FrameDetections, PlayerDetection

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
SEEDS = range(20)
NOISES = (2.0,)  # el gate mide con 2 px (por el tiempo); 0 px va en `scripts/experiments/clothing_eval.py dev`
CHANGED_SIDES = [("T1", "far"), ("T2", "near")]
MIN_S = 5.0  # `side_change_min_s` por defecto del tracker
SCENARIOS = {
    "a1": functools.partial(gate_side_change, variant="a1"),
    "a2": functools.partial(gate_side_change, variant="a2"),
    "b": rivals_lost,
}


@functools.cache
def scenario(name: str, seed: int, fps: float = 30.0):
    return SCENARIOS[name](seed, fps=fps)


@functools.cache
def base(name: str, seed: int, noise: float):
    """`(t, truth, meta, frames sin descriptor, track de `main` con team_fix, correcciones)`. No modificar."""
    t, truth, observed, meta = scenario(name, seed)
    return (t, truth, meta, *tracked(t, observed, seed, noise))


@functools.cache
def base_legit(kind: str, seed: int, noise: float):
    t, truth, observed, meta = legit_visit(seed, kind)
    return (t, truth, meta, *tracked(t, observed, seed, noise))


def tracked(t, observed, seed: int, noise: float):
    frames = mix_frames(CAM, t, observed, seed, noise)
    tracker = PlayerTracker(CALIB, team_fix=True)
    for fd in frames:
        tracker.update(fd)
    return frames, tracker.result(), list(tracker.team_fixes)


def describe_frames(frames, truth, seed: int, mode: str, latents=None) -> list[FrameDetections]:
    """Copia de `frames` con descriptores simulados (los originales se comparten y no se tocan)."""
    out = [FrameDetections(fd.frame, fd.t, [PlayerDetection(d.bbox, d.conf, d.keypoints, track_id=d.track_id)
                                            for d in fd.players]) for fd in frames]
    kw = {"people_xy": [truth[p] for p in PLAYER_IDS]} if mode == "contaminado" else {}
    return add_descriptors(out, mode, seed, 4, latents=latents, **kw)


def same_output(a, b) -> bool:
    return a.side_changes == b.side_changes and all(
        np.array_equal(getattr(a, attr)[p], getattr(b, attr)[p], equal_nan=True)
        for attr in ("positions", "bboxes") for p in PLAYER_IDS)


def scores(t, meta, track, frames) -> dict:
    return mix_scores(t, origin_frames(track, frames), meta["t_last"] + 1.0)


def false_claims(track, frames, decisions) -> list[str]:
    """SC4: decisiones que aseguran algo que no es verdad en el último 1,5 s que evaluaron. Verdad = el origen de la
    detección: la pareja es falsa si un nombre está en alguien de la otra pareja; los compañeros, si está en otro."""
    origin = origin_frames(track, frames)
    out = []
    for d in decisions:
        lo = max(d.cut_frame, d.end_frame - 45)
        for i, pid in enumerate(PLAYER_IDS):
            seg = origin[pid][lo:d.end_frame + 1]
            seg = seg[seg >= 0]
            if not len(seg):
                continue
            who = int(np.bincount(seg).argmax())
            team = "T1" if i < 2 else "T2"
            if d.pair and who // 2 != i // 2:
                out.append(f"pareja {pid} es {who} en {d.end_frame}")
            if d.mates[team] and who != i:
                out.append(f"compañero {pid} es {who} en {d.end_frame}")
    return out


def identity(d) -> bool:
    return d.names == PLAYER_IDS


def convention_t1(before: list[int]) -> list[int]:
    """Personas que deben acabar en P1 y P2 cuando la ropa asegura la pareja pero no los compañeros de T1: quien
    ya llevaba un nombre de T1 lo conserva y quien viene de T2 toma el libre (P3→P1 y P4→P2 si vienen los dos)."""
    out = [before[0] if before[0] < 2 else None, before[1] if before[1] < 2 else None]
    incoming = [before[i] for i in (2, 3) if before[i] < 2]
    return [v if v is not None else incoming.pop(0) for v in out]


def shared_latents(kind: str) -> np.ndarray:
    lat = desc_latents(4)
    if kind == "p1p2":
        lat[1] = lat[0]
    else:
        lat[:] = lat[0]
    return lat


def reviewed(name: str, seed: int, noise: float, mode: str = "contaminado", latents=None):
    t, truth, meta, frames, track, _ = base(name, seed, noise)
    described = describe_frames(frames, truth, seed, mode, latents)
    out, decisions = review_clothing(track, described, MIN_S)
    return t, meta, frames, out, decisions


@pytest.fixture(scope="module", params=NOISES, ids=lambda n: f"{n:g}px")
def noise(request) -> float:
    return request.param


# ------------------------------------------------------------------ SC1, SC2, SC4, SC17, SC18: descriptor contaminado


@pytest.mark.parametrize("name", ["a2", "a1"])
def test_sc1_sc2_quien_es_quien_tras_el_cambio_de_lado(name, noise):
    pair_bad, four_bad, false, after_gap = [], [], [], []
    for seed in SEEDS:
        t, meta, frames, out, decisions = reviewed(name, seed, noise)
        s = scores(t, meta, out, frames)
        assert s["missing"] == 0, seed
        if s["other_team"]:
            pair_bad.append(seed)
        if s["wrong"]:
            four_bad.append(seed)
        false += [(seed, m) for m in false_claims(out, frames, decisions)]
        after_gap += [seed for d in decisions if d.ref_after_gap]
        if not s["other_team"]:  # SC17
            assert sorted((c.team, c.new_side) for c in out.side_changes) == CHANGED_SIDES, seed
    if name == "a2":
        assert pair_bad == []
    assert len(four_bad) <= 2, four_bad
    assert false == []  # SC4
    assert after_gap == []  # SC18


def test_sc3_companeros_vestidos_igual(noise):
    fails_pair, fails_p34, false = [], [], []
    for seed in SEEDS:
        t, meta, frames, out, decisions = reviewed("a2", seed, noise, "ruidosos", shared_latents("p1p2"))
        origin = origin_frames(out, frames)
        tail = t >= meta["t_last"] + 1.0
        if scores(t, meta, out, frames)["other_team"]:
            fails_pair.append(seed)
        if any(((origin[p][tail] >= 0) & (origin[p][tail] != i)).any() for i, p in ((2, "P3"), (3, "P4"))):
            fails_p34.append(seed)
        assert not any(d.mates["T1"] for d in decisions), seed
        # P1 y P2 salen como los dejó `main` (o, con la pareja entera cambiada, por la convención P3→P1, P4→P2)
        main = origin_frames(base("a2", seed, noise)[4], frames)
        assert [int(origin[p][-1]) for p in ("P1", "P2")] == convention_t1([int(main[p][-1]) for p in PLAYER_IDS]), seed
        false += [(seed, m) for m in false_claims(out, frames, decisions)]
        assert not any(d.ref_after_gap for d in decisions), seed
    assert fails_pair == []
    assert len(fails_p34) <= 2, fails_p34
    assert false == []


def test_sc3b_los_cuatro_iguales_no_se_sabe_y_no_cambia_nada(noise):
    episodes = 0
    for seed in SEEDS:
        _, _, _, out, decisions = reviewed("a2", seed, noise, "ruidosos", shared_latents("all"))
        assert same_output(out, base("a2", seed, noise)[4]), seed
        assert all(not d.pair and not any(d.mates.values()) and identity(d) for d in decisions), seed
        assert not any(d.ref_after_gap for d in decisions), seed
        episodes += len(decisions)
    assert episodes >= len(SEEDS)


# ------------------------------------------------------------------ SC6, SC7: no estorba

BLIND = ("ninguno", "no_informativos", "no_informativos_ruido")


@pytest.mark.parametrize("name", SCENARIOS)
def test_sc6_sin_informacion_salida_identica_a_main(name, noise):
    for seed in SEEDS:
        _, truth, _, frames, track, _ = base(name, seed, noise)
        for mode in BLIND:
            out, decisions = review_clothing(track, describe_frames(frames, truth, seed, mode), MIN_S)
            assert same_output(out, track), (seed, mode)
            assert all(not d.pair and identity(d) for d in decisions), (seed, mode)


@pytest.mark.parametrize("kind", LEGIT_KINDS)
def test_sc6_sc7_jugadas_legitimas_sin_tocar_nada(kind, noise):
    for seed in SEEDS:
        _, truth, _, frames, track, fixes = base_legit(kind, seed, noise)
        assert fixes == [], seed
        for mode in (*BLIND, "contaminado"):
            described = describe_frames(frames, truth, seed, mode)
            out, decisions = review_clothing(track, described, MIN_S)
            assert same_output(out, track), (seed, mode)
            assert all(identity(d) for d in decisions), (seed, mode)
            assert false_claims(out, described, decisions) == [], (seed, mode)


@pytest.mark.parametrize("name", ["a1", "b"])
def test_sc7_umbrales_de_t306_con_ropa(name, noise):
    ok, false = 0, []
    for seed in SEEDS:
        t, meta, frames, out, decisions = reviewed(name, seed, noise)
        ok += scores(t, meta, out, frames)["other_team" if name == "a1" else "wrong"] == 0
        false += [(seed, m) for m in false_claims(out, frames, decisions)]
        assert not any(d.ref_after_gap for d in decisions), seed
        if name == "b":
            assert out.side_changes == [], seed  # SC17
    assert ok >= (16 if name == "a1" else 20)
    assert false == []


# ------------------------------------------------------------------ SC5: los fallos que la ropa arregla existen en main


def test_sc5_main_con_team_fix_falla_de_las_dos_formas(noise):
    wrong_fix, mates = [], []
    for name in ("a1", "a2"):
        for seed in SEEDS:
            t, _, meta, frames, track, fixes = base(name, seed, noise)
            s = scores(t, meta, track, frames)
            if name == "a2" and fixes and s["other_team"]:
                wrong_fix.append(seed)
            if not s["other_team"] and s["wrong"]:
                mates.append((name, seed))
    assert wrong_fix and mates


# ------------------------------------------------------------------ SC18 y contrato


def test_sc18_primer_hueco_antes_de_la_referencia():
    """P1 deja de verse 0,4 s en el primer segundo: la referencia ya es posterior a un hueco y todo lo dice."""
    t, truth, observed, _ = scenario("a2", 0)
    seen = {p: v.copy() for p, v in observed.items()}
    seen["P1"][(t >= 0.6) & (t < 1.0)] = np.nan
    frames, track, _ = tracked(t, seen, 0, 0.0)
    _, decisions = review_clothing(track, describe_frames(frames, truth, 0, "contaminado"), MIN_S)
    assert decisions and all(d.ref_after_gap for d in decisions)


def test_episodio_sin_tramo_evaluable_detras_es_no_data():
    t, truth, observed, _ = scenario("a2", 0)
    cut = int(np.searchsorted(t, 12.0))
    seen = {p: v[:cut].copy() for p, v in observed.items()}
    seen["P2"][-60:-30] = np.nan  # hueco cerrado 1 s antes del final: detrás no cabe un tramo de 1,5 s
    frames, track, _ = tracked(t[:cut], seen, 0, 0.0)
    described = describe_frames(frames, {p: v[:cut] for p, v in truth.items()}, 0, "contaminado")
    _, decisions = review_clothing(track, described, MIN_S)
    assert decisions[-1].reason == "no_data" and not decisions[-1].pair


def test_sin_descriptores_no_toca_ni_repasa_los_cambios_de_lado():
    _, _, _, frames, track, _ = base("a2", 0, 0.0)
    track.side_changes.append("centinela")
    try:
        out, _ = review_clothing(track, frames, MIN_S)
        assert out.side_changes[-1] == "centinela"
    finally:
        track.side_changes.pop()


def test_no_muta_la_entrada():
    _, truth, _, frames, track, _ = base("a2", 0, 0.0)
    before = {p: track.positions[p].copy() for p in PLAYER_IDS}
    out, _ = review_clothing(track, describe_frames(frames, truth, 0, "contaminado"), MIN_S)
    assert not same_output(out, track)
    assert all(np.array_equal(track.positions[p], before[p], equal_nan=True) for p in PLAYER_IDS)


def test_dos_detecciones_con_la_misma_caja_no_tienen_descriptor():
    _, truth, _, frames, track, _ = base("a2", 0, 0.0)
    described = describe_frames(frames, truth, 0, "contaminado")
    for fd in described:
        fd.players = fd.players + [PlayerDetection(d.bbox, d.conf, embedding=d.embedding) for d in fd.players]
    out, decisions = review_clothing(track, described, MIN_S)
    assert same_output(out, track) and all(d.reason == "no_data" for d in decisions)


def test_fotogramas_que_no_son_los_del_track_es_error():
    _, _, _, frames, track, _ = base("a2", 0, 0.0)
    with pytest.raises(ValueError, match="fotogramas"):
        review_clothing(track, frames[1:], MIN_S)
