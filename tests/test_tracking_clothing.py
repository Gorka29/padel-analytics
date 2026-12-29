"""T-307: la ropa decide quién es quién tras un cambio de lado (`review_clothing`). Verdad: origen de cada detección.

Semillas 0–19 (desarrollo); las 500–519 son la reserva de QA y ningún test las usa.

El tracker no lee los descriptores (`appearance` apagada), así que su salida es la misma para todos los modos y se
guarda una vez por trabajador (`base`).
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from clothing_scenarios import describe_frames, false_claims, shared_latents, tracked
from player_scenarios import (
    LEGIT_KINDS,
    gate_side_change,
    legit_visit,
    mix_scores,
    origin_frames,
    rivals_lost,
)

from padel.tracking import clothing as clothing_review
from padel.tracking.clothing import review_clothing
from padel.tracking.players import PlayerTrack
from padel.types import PLAYER_IDS, FrameDetections, PlayerDetection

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


def same_output(a, b) -> bool:
    return a.side_changes == b.side_changes and all(
        np.array_equal(getattr(a, attr)[p], getattr(b, attr)[p], equal_nan=True)
        for attr in ("positions", "bboxes") for p in PLAYER_IDS)


def scores(t, meta, track, frames) -> dict:
    return mix_scores(t, origin_frames(track, frames), meta["t_last"] + 1.0)


def identity(d) -> bool:
    return d.names == PLAYER_IDS


def convention_t1(before: list[int]) -> list[int]:
    """Personas que deben acabar en P1 y P2 cuando la ropa asegura la pareja pero no los compañeros de T1: quien
    ya llevaba un nombre de T1 lo conserva y quien viene de T2 toma el libre (P3→P1 y P4→P2 si vienen los dos)."""
    out = [before[0] if before[0] < 2 else None, before[1] if before[1] < 2 else None]
    incoming = [before[i] for i in (2, 3) if before[i] < 2]
    return [v if v is not None else incoming.pop(0) for v in out]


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


# ------------------------------------------------------------------ episodios, corte y referencia (salidas sintéticas)

SPOTS = ((3.0, 5.0), (7.0, 5.0), (3.0, 15.0), (7.0, 15.0))
CLOTHES = np.array([[2.0, 0, 0, 1, 0, 0], [2, 0, 0, -1, 0, 0], [-2, 0, 0, 0, 1, 0], [-2, 0, 0, 0, -1, 0]])


def k_of(seconds: float) -> int:
    return round(30 * seconds)


def synth(seconds: float, *, gaps=(), near=(), crosses=(), alike=(), blind=()):
    """Salida de tracker sintética con 4 identidades quietas y lejos entre sí. `crosses` = [(s, i, j)]: desde `s` las
    identidades i y j llevan la persona de la otra; `near` = [(a, b, i, j)]: i pegada a j (parte el tramo); `gaps` =
    [(i, a, b)]: i sin ver; `alike` = [(a, b, p, q)]: las personas p y q se ven iguales; `blind` = [(a, b)]: sin
    descriptor. Devuelve `(track, frames)`; `track_id` = persona."""
    n = k_of(seconds)
    rng = np.random.default_rng(307)
    person = np.tile(np.arange(4), (n, 1))
    for at, i, j in crosses:
        person[k_of(at):, [i, j]] = person[k_of(at):, [j, i]]
    pos = [np.tile(np.array(s), (n, 1)) for s in SPOTS]
    for a, b, i, j in near:
        pos[i][k_of(a):k_of(b)] = pos[j][k_of(a):k_of(b)] + (0.5, 0.0)
    bbs = [np.tile((100.0 * i, 0.0, 100.0 * i + 50, 80.0), (n, 1)) for i in range(4)]
    for i, a, b in gaps:
        pos[i][k_of(a):k_of(b)] = np.nan
        bbs[i][k_of(a):k_of(b)] = np.nan
    frames = []
    for k in range(n):
        people = []
        for i in range(4):
            if not np.isfinite(bbs[i][k, 0]):
                continue
            who = int(person[k, i])
            emb = CLOTHES[who]
            for a, b, p, q in alike:
                if k_of(a) <= k < k_of(b) and who in (p, q):
                    emb = (CLOTHES[p] + CLOTHES[q]) / 2
            seen = not any(k_of(a) <= k < k_of(b) for a, b in blind)
            noisy = (emb + rng.normal(0, 0.05, 6)).tolist() if seen else None
            people.append(PlayerDetection(tuple(bbs[i][k].tolist()), 0.9, embedding=noisy, track_id=who))
        frames.append(FrameDetections(k, k / 30, people))
    track = PlayerTrack(times=np.arange(n) / 30, frames=np.arange(n), positions=dict(zip(PLAYER_IDS, pos, strict=True)),
                        side_changes=[], bboxes=dict(zip(PLAYER_IDS, bbs, strict=True)))
    return track, frames


def assert_right(out, frames, pid: str, *spans) -> None:
    """La identidad `pid` lleva a su persona en los segundos de `spans`."""
    origin = origin_frames(out, frames)[pid]
    i = PLAYER_IDS.index(pid)
    for a, b in spans:
        seg = origin[k_of(a):k_of(b)]
        assert set(seg[seg >= 0].tolist()) == {i}, (pid, a, b)


# hueco de P1 a los 10 s; a los 20 s se cruzan P1 y P2 y a los 30 s P3 y P4, sin hueco
TWO_CROSSES = {"gaps": [(0, 10.0, 10.6)], "near": [(19.8, 20.2, 0, 1), (29.8, 30.2, 2, 3)],
               "crosses": [(20.0, 0, 1), (30.0, 2, 3)]}


def test_un_corte_a_mitad_no_olvida_lo_asegurado_antes():
    """T2 queda asegurado tras el hueco; al corregir T1 a mitad no se olvida: el cruce de T2 se corrige desde su propio
    tramo y 10,6–20 s quedan intactos."""
    track, frames = synth(40, alike=[(20.2, 29.8, 2, 3)], **TWO_CROSSES)
    out, decisions = review_clothing(track, frames, MIN_S)
    for pid in PLAYER_IDS:
        assert_right(out, frames, pid, (10.6, 19.8), (20.2, 29.8), (30.2, 40))
    moved = [d for d in decisions if d.cut_frame in (k_of(20.2), k_of(30.2))]
    assert [d.cut_frame for d in moved] == [k_of(20.2), k_of(30.2)]
    assert false_claims(out, frames, decisions) == []


def test_lo_asegurado_por_primera_vez_tras_un_corte_a_mitad_usa_ese_corte():
    """T2 no se asegura hasta después de corregir T1 a mitad: se aplica desde ese corte (paso 8), no desde el hueco."""
    track, frames = synth(40, alike=[(10.6, 29.8, 2, 3)], **TWO_CROSSES)
    out, decisions = review_clothing(track, frames, MIN_S)
    for pid in ("P3", "P4"):
        assert_right(out, frames, pid, (10.6, 19.8), (30.2, 40))
    assert [d.cut_frame for d in decisions][-1] == k_of(20.2)
    assert k_of(10.6) not in [d.cut_frame for d in decisions if d.mates["T2"]]


def test_una_decision_no_cubre_un_tramo_que_no_la_confirma():
    """P1 y P2 se cruzan a los 20 s y desde entonces se ven iguales: nada dice «asegurado» de T1 después."""
    track, frames = synth(40, gaps=[(0, 10.0, 10.6)], near=[(19.8, 20.2, 0, 1), (29.8, 30.2, 0, 1)],
                          crosses=[(20.0, 0, 1)], alike=[(20.0, 40.0, 0, 1)])
    out, decisions = review_clothing(track, frames, MIN_S)
    assert false_claims(out, frames, decisions) == []
    assert any(d.mates["T1"] for d in decisions)
    assert all(d.end_frame < k_of(20) for d in decisions if d.mates["T1"])
    assert any(d.pair and d.mates["T2"] and d.end_frame >= k_of(39) for d in decisions)


def drop_rows(track, frames, a: float, b: float):
    keep = np.ones(len(frames), bool)
    keep[k_of(a):k_of(b)] = False
    cut = PlayerTrack(times=track.times[keep], frames=track.frames[keep], side_changes=[],
                      positions={p: v[keep] for p, v in track.positions.items()},
                      bboxes={p: v[keep] for p, v in track.bboxes.items()})
    return cut, [fd for fd, k in zip(frames, keep, strict=True) if k]


def test_un_salto_de_tiempo_sin_filas_parte_el_tramo():
    track, frames = drop_rows(*synth(20, crosses=[(10.0, 0, 1)]), 10.0, 11.0)
    out, decisions = review_clothing(track, frames, MIN_S)
    assert [(d.cut_frame, d.names, d.mates["T1"]) for d in decisions] == [(k_of(11), ("P2", "P1", "P3", "P4"), True)]
    origin = origin_frames(out, frames)
    assert all(origin[p][-1] == i for i, p in enumerate(PLAYER_IDS))


def test_la_referencia_no_se_reescribe():
    """Con el único hueco antes de la referencia, un cruce posterior sin hueco se aplica desde su tramo."""
    track, frames = synth(30, gaps=[(0, 0.5, 1.0)], near=[(19.8, 20.2, 0, 1)], crosses=[(20.0, 0, 1)])
    out, decisions = review_clothing(track, frames, MIN_S)
    assert decisions[-1].cut_frame == k_of(20.2) and decisions[-1].ref_after_gap
    for p in PLAYER_IDS:
        np.testing.assert_array_equal(out.bboxes[p][:k_of(20)], track.bboxes[p][:k_of(20)])


def test_la_referencia_solo_crece_con_tramos_del_todo_asegurados(monkeypatch):
    sizes = []
    real = clothing_review._compare

    def spy(blocks_a, blocks_r):
        sizes.append(len(blocks_r[0]))
        return real(blocks_a, blocks_r)

    monkeypatch.setattr(clothing_review, "_compare", spy)
    track, frames = synth(40, near=[(10.0, 10.2, 0, 1), (20.0, 20.2, 0, 1), (30.0, 30.2, 0, 1)],
                          alike=[(10.2, 20.0, 2, 3)])
    review_clothing(track, frames, MIN_S)
    assert len(sizes) == 3 and sizes[0] == sizes[1] < sizes[2]  # el tramo con T2 sin asegurar no suma


@pytest.mark.parametrize("pair", [(0, 1), (2, 3), (0, 2), (1, 3)], ids=["T1", "T2", "rivales13", "rivales24"])
def test_m3_identidades_cambiadas_dentro_del_tramo_de_referencia_nada_falso(pair):
    """M3 del diseño: dos identidades cambian de persona dentro de la referencia (al 25, 50 y 75 %), sin hueco ni
    cercanía. La referencia queda mezclada y no puede salir ninguna afirmación falsa."""
    false = []
    for seed in range(3):
        _, truth, _, frames, track, _ = base("a2", seed, 2.0)
        described = describe_frames(frames, truth, seed, "contaminado")
        positions = [track.positions[p] for p in PLAYER_IDS]
        bad, closures = clothing_review._doubtful(track.times, positions)
        a, b = clothing_review._segments(bad, closures)[0]
        for fraction in (0.25, 0.5, 0.75):
            k = a + round(fraction * (b - a))
            bbs = {p: v.copy() for p, v in track.bboxes.items()}
            i, j = (PLAYER_IDS[v] for v in pair)
            bbs[i][k:], bbs[j][k:] = track.bboxes[j][k:], track.bboxes[i][k:]
            xy = {p: v.copy() for p, v in track.positions.items()}
            xy[i][k:], xy[j][k:] = track.positions[j][k:], track.positions[i][k:]
            mixed = PlayerTrack(times=track.times, frames=track.frames, positions=xy, side_changes=[], bboxes=bbs)
            out, decisions = review_clothing(mixed, described, MIN_S)
            false += [(seed, fraction, m) for m in false_claims(out, described, decisions)]
    assert false == []


def test_fotogramas_que_no_son_los_del_track_es_error():
    _, _, _, frames, track, _ = base("a2", 0, 0.0)
    with pytest.raises(ValueError, match="fotogramas"):
        review_clothing(track, frames[1:], MIN_S)
