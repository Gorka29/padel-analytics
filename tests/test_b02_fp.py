"""T-245: desglose de los FP a nivel cero de B-02 (SC1 a SC9 de `docs/designs/T-245.md`). Sólo CPU, sin PT100."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from pt100_synth import memory_clip

from padel.bench import b02, b02_fp, pt100, simdet, tracking
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

# --------------------------------------------------------------------------------------------------- SC1


def test_sc1_fp_events_cuenta_como_clear():
    rng = np.random.default_rng(245)
    for _ in range(60):
        frames = []
        for _ in range(20):
            g, p = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            frames.append((rng.permutation(6)[:g], rng.uniform(0, 1.2, (g, 2)),
                           rng.permutation(6)[:p], rng.uniform(0, 1.2, (p, 2))))
        tf = tracking.from_points(frames, 0.5)
        assert len(b02_fp.fp_events(tf)) == int(tracking.clear(tf)["CLR_FP"])


def test_sc1_la_continuidad_decide_cual_es_el_fp():
    gt = (np.array([1]), np.zeros((1, 2)))
    frames = [(*gt, np.array([10]), np.zeros((1, 2))),
              (*gt, np.array([10, 11]), np.array([[0.3, 0.0], [0.0, 0.0]]))]
    assert b02_fp.fp_events(tracking.from_points(frames, 0.5)) == [(1, 1)]  # 11 está más cerca, pero sigue 10


# --------------------------------------------------------------------------------------------------- SC2 a SC5

POS = [(2.5, 5.0), (7.5, 5.0), (2.5, 15.0), (7.5, 15.0)]
N = 400
EXTRA = (5.0, 10.0)  # ningún jugador cerca


def _ankles(player, visible: int):
    kps = player.kps.copy()
    kps[15:17, 2] = 0.0
    kps[15:15 + visible, 2] = 2.0
    return dataclasses.replace(player, kps=kps)


class Case:
    """Clip estático: la detección `i` es el jugador `i` y su `location_m` es exactamente su punto de apoyo (así la
    predicción de partida, sobre cada detección, no da ningún FP). Cada método fabrica el FP de un fotograma."""

    def __init__(self, b_y: float = 20.0, breaks=()):
        self.b_y = b_y
        clip, ident = memory_clip(POS, N, b_y=b_y)
        self.clip, self.ident = clip, ident
        ident.breaks = list(breaks)
        self.calib, self.cam = b02._calibration(clip, b_y)
        self.players = [dataclasses.replace(p, loc=pt100.to_pt(self.apoyo(p), b_y)) for p in clip.players_in(0)]
        clip.frames = {f: list(self.players) for f in range(N)}
        self.extra: dict[int, list[np.ndarray]] = {}

    def apoyo(self, player) -> np.ndarray:
        kps = [(float(u), float(v), 0.9 if vis > 0 else 0.0) for u, v, vis in player.kps]
        det = PlayerDetection(tuple(float(x) for x in player.bbox), 0.9, kps)
        return ground_position(det, self.calib, self.cam)

    def mod(self, f: int, i: int, *, ankles: int = 2, moved: float = 0.0, unlabeled: bool = False) -> None:
        """Jugador `i` del fotograma `f`: `ankles` tobillos visibles y GT a `moved` m en x de su punto de apoyo."""
        p = _ankles(self.clip.frames[f][i], ankles)
        a = self.apoyo(p)
        p = dataclasses.replace(p, loc=pt100.to_pt(a + np.array([moved, 0.0]), self.b_y))
        if unlabeled:
            p = dataclasses.replace(p, ann_id=100 + i)
            self.ident.labels[f] = {**self.ident.labels[f], p.ann_id: -1}
        self.clip.frames[f] = [p if k == i else q for k, q in enumerate(self.clip.frames[f])]

    def add(self, f: int, xy) -> None:
        self.extra.setdefault(f, []).append(np.asarray(xy, float))

    def drop(self, f: int) -> None:
        self.clip.frames[f] = self.clip.frames[f][:3]

    def run(self):
        """(resultado de `classify_fp`, `CLR_FP` de `clear` sobre la misma secuencia)."""
        _, frames = simdet.simulate(self.clip, self.ident, "cero")
        ids, xy = {}, {}
        for fd in frames:
            pts = [ground_position(d, self.calib, self.cam) for d in fd.players] + self.extra.get(fd.frame, [])
            ids[fd.frame] = np.arange(len(pts))
            xy[fd.frame] = np.array(pts, float).reshape(-1, 2)
        seq = b02.build_sequence(self.clip, self.ident, b02.Pred(ids, xy, {}), self.b_y)
        tf = tracking.from_points(b02.by_segment(seq, self.ident.breaks), 0.5)
        out = b02_fp.classify_fp(self.clip, self.ident, frames, seq, self.b_y)
        return out, int(tracking.clear(tf)["CLR_FP"])


def _one_of_each(b_y: float = 20.0) -> Case:
    c = Case(b_y, breaks=[340])
    c.drop(40)
    c.add(40, EXTRA)
    c.add(80, EXTRA)  # sin_deteccion
    c.mod(120, 0, moved=1.5, unlabeled=True)
    c.mod(160, 1, ankles=1, moved=1.5)
    c.mod(200, 2, ankles=0, moved=1.5)
    c.mod(240, 3, moved=1.5)
    c.add(280, c.apoyo(c.players[0]))  # duplicada sobre la detección 0: la GT ya está emparejada
    c.add(345, EXTRA)
    return c


EXPECTED = {40: "gt_no4", 80: "sin_deteccion", 120: "origen_ignorado", 160: "apoyo_1_tobillo",
            200: "apoyo_0_tobillos", 240: "apoyo_2_tobillos", 280: "otro", 345: "salto_15f"}


def test_sc2_un_fp_de_cada_causa():
    out, clr = _one_of_each().run()
    assert {r["frame"]: r["cause"] for r in out["records"]} == EXPECTED
    assert out["exclusive"] == dict.fromkeys(b02_fp.CAUSES, 1)
    assert sum(out["exclusive"].values()) == clr == out["total"] == 8


def test_sc3_precedencia_y_tabla_no_exclusiva():
    c = Case(breaks=[100, 300])
    c.drop(100)
    c.add(100, EXTRA)  # ≠ 4 y salto
    c.mod(110, 1, ankles=1, moved=1.5)  # salto y un tobillo
    c.mod(200, 0, ankles=1, moved=1.5, unlabeled=True)  # sin etiqueta y un tobillo
    for f in (284, 285, 315, 316):
        c.add(f, EXTRA)
    out, _ = c.run()
    got = {r["frame"]: r["cause"] for r in out["records"]}
    assert got == {100: "gt_no4", 110: "salto_15f", 200: "origen_ignorado", 284: "sin_deteccion",
                   285: "salto_15f", 315: "salto_15f", 316: "sin_deteccion"}
    cond = out["conditions"]
    assert (cond["gt_no4"], cond["salto_15f"], cond["origen_ignorado"], cond["apoyo_1_tobillo"]) == (1, 4, 1, 2)
    assert out["support_gap_m"]["max"] == pytest.approx(1.5)


def test_sc4_detecciones_que_no_casan_con_la_gt():
    c = Case()
    _, frames = simdet.simulate(c.clip, c.ident, "cero")
    frames[7].players.pop()
    seq = b02.build_sequence(c.clip, c.ident, b02.Pred({}, {}, {}), 20.0)
    with pytest.raises(ValueError, match="fotograma 7"):
        b02_fp.classify_fp(c.clip, c.ident, frames, seq, 20.0)


def test_sc5_b_y_no_cambia_fp_ni_causas():
    a, b = (_one_of_each(b_y).run() for b_y in (20.0, 19.0))
    assert a[1] == b[1]
    assert [(r["frame"], r["cause"]) for r in a[0]["records"]] == [(r["frame"], r["cause"]) for r in b[0]["records"]]
    assert a[0]["conditions"] == b[0]["conditions"]
