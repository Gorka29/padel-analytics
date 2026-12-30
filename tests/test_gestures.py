"""T-279: detector del gesto de brazos en V y su atribución a un punto (SC2–SC7, SC10–SC12)."""

from __future__ import annotations

import numpy as np
from gesture_scenarios import OUTSIDE, PLAYERS, clean_people, scene

from padel import sim


def test_sc2_las_columnas_del_escenario_son_las_de_make_frames():
    sc = scene(0)
    people, names = clean_people(sc)
    match = sc.match
    cam, t = match.cam, match.t
    out_d = sc.outsiders[0][3]
    g = sc.gestures[0]
    short = next(d for d in sc.distractors if d.what == "one")
    n_outside = 0
    for when in (g.start, short.start, out_d.start):
        a, b = int(when * 25) - 5, int(when * 25) + 30
        present = [o for o in sc.outsiders if o[0] < b and a < o[1]]
        if present:  # las personas de fuera están toda la pausa: la ventana se recorta a ella
            a, b = max(a, present[0][0]), min(b, present[0][1])
            n_outside += 1
        extra, out_xy = bool(present), present[0][2] if present else None

        def poses(who, a=a, b=b):
            items = [p for p in [*sc.gestures, *sc.distractors] if p.who == who]
            return [next((sim.ArmPose(p.kind, p.yaw) for p in items if p.start <= tk < p.end), None)
                    for tk in t[a:b]]

        frames = sim.make_frames(
            cam, t[a:b], {p: match.players_xy[p][a:b] for p in PLAYERS}, keypoints=True,
            arms={p: poses(p) for p in PLAYERS}, extra_people=[out_xy] if extra else None,
            extra_arms=[poses(OUTSIDE)] if extra else None)
        for k, fd in enumerate(frames):
            rows = np.flatnonzero(people.frame == a + k)
            assert len(rows) == len(fd.players) == (5 if extra else 4)
            assert list(names[rows]) == list(PLAYERS) + ([OUTSIDE] if extra else [])
            for r, det in zip(rows, fd.players):
                assert np.allclose(people.bbox[r], det.bbox, atol=1e-6, rtol=0)
                assert np.allclose(people.keypoints[r], det.keypoints, atol=1e-6, rtol=0)
    assert n_outside >= 1


def test_sc_calendario_del_bloque():
    scenes = [scene(m) for m in range(10)]
    gestures = [g for s in scenes for g in s.gestures]
    assert len(gestures) == 60
    assert {p: sum(g.who == p for g in gestures) for p in PLAYERS} == dict.fromkeys(PLAYERS, 15)
    what = [d.what for s in scenes for d in s.distractors]
    assert {w: what.count(w) for w in set(what)} == {
        "one": 20, "head": 20, "short_rally": 10, "short_pause": 10, "outside": 20}
    with_gesture = {(s.m, g.rally) for s in scenes for g in s.gestures}
    assert not with_gesture & {(s.m, d.rally) for s in scenes for d in s.distractors}
    for s in scenes:
        xy = np.stack([s.match.players_xy[p] for p in PLAYERS])
        assert not np.isnan(xy).any()
        for g in s.gestures:
            delay = g.start - s.match.truth[g.rally].t_end
            assert 0.5 <= delay <= 4.0 and 2.5 <= g.end - g.start <= 4.0 and abs(g.yaw) <= 45.0
