"""T-279: detector del gesto de brazos en V y su atribución a un punto (SC2–SC7, SC10–SC12)."""

from __future__ import annotations

import dataclasses
import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from gesture_scenarios import (
    OUTSIDE,
    PLAYERS,
    add_scores,
    calibration,
    clean_people,
    noisy,
    occlude,
    points_of,
    scene,
    score,
)
from rally_scenarios import degrade

from padel import sim
from padel.analytics import gestures as gestures_module
from padel.analytics.gestures import (
    NO_DATA_REASONS,
    Gesture,
    GestureParams,
    GestureResult,
    People,
    attribute_gestures,
    detect_gestures,
    find_gestures,
    link_people,
    measure_arms,
    people_from_frames,
)
from padel.analytics.points import Point
from padel.court import CourtCalibration
from padel.highlights import plan_highlights
from padel.tracking.players import PlayerTrack

CAM = sim.Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
FPS = 25.0


def people_of(n: int, players: dict, arms: dict | None = None) -> People:
    """Personas quietas en `players` (nombre → xy) durante `n` fotogramas; `arms`: nombre → (kind, desde, hasta s)."""
    t = np.arange(n) / FPS
    xy = {p: np.tile(v, (n, 1)) for p, v in players.items()}
    poses = {p: [sim.ArmPose(kind) if a <= tk < b else None for tk in t] for p, (kind, a, b) in (arms or {}).items()}
    return people_from_frames(sim.make_frames(CAM, t, xy, keypoints=True, arms=poses))


def gestures_of(people, **kw):
    return detect_gestures(people, CALIB, track=kw.pop("track", None), **kw)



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


def test_detector_v_sostenida_y_poses_que_no_lo_son():
    res = gestures_of(people_of(150, {"P1": (3.0, 6.0), "P3": (7.0, 15.0)},
                                {"P1": ("v", 1.0, 4.0), "P3": ("v", 2.0, 5.0)}))
    assert res.status == "ok" and res.reason is None and res.n_outside == 0 and res.n_no_position == 0
    assert [(g.start, g.end) for g in res.gestures] == [(pytest.approx(1.0, abs=0.2), pytest.approx(4.0, abs=0.2)),
                                                       (pytest.approx(2.0, abs=0.2), pytest.approx(5.0, abs=0.2))]
    assert res.gestures[0].xy == pytest.approx((3.0, 6.0), abs=0.3) and res.gestures[0].player is None
    assert res.measurable_s == pytest.approx(150 / FPS)
    for kind in ("one_left", "one_right", "overhead", "head"):
        assert gestures_of(people_of(120, {"P1": (3.0, 6.0)}, {"P1": (kind, 1.0, 4.0)})).gestures == ()
    assert gestures_of(people_of(100, {"P1": (3.0, 6.0)}, {"P1": ("v", 1.0, 2.0)})).gestures == ()
    outside = gestures_of(people_of(120, {"P1": (-1.5, 8.0)}, {"P1": ("v", 1.0, 4.0)}))
    assert outside.gestures == () and outside.n_outside == 1


def test_detector_los_brazos_abajo_cierran_la_racha():
    """Dos V de 0,7 s separadas por 0,4 s con los brazos abajo no suman un gesto."""
    base = people_of(100, {"P1": (3.0, 6.0)})
    v = people_of(100, {"P1": (3.0, 6.0)}, {"P1": ("v", 0.0, 9.0)})
    t = base.t[base.frame]
    up = ((t >= 1.0) & (t < 1.7)) | ((t >= 2.1) & (t < 2.8))
    people = dataclasses.replace(base, keypoints=np.where(up[:, None, None], v.keypoints, base.keypoints),
                                 bbox=np.where(up[:, None], v.bbox, base.bbox))
    assert gestures_of(people).gestures == ()


@pytest.mark.parametrize(("hidden_s", "n_gestures"), [(0.6, 1), (1.2, 1), (1.4, 2), (1.6, 2)])
def test_detector_munecas_ocultas_parten_la_racha(hidden_s, n_gestures):
    """La mediana en ±0,28 s deja ver las muñecas 0,2 s dentro de cada borde: el hueco desconocido es 0,36 s menor que
    el tiempo oculto, así que sólo parte la racha (`max_unknown_s` 0,8 s) a partir de unos 1,2 s ocultas."""
    people = people_of(200, {"P1": (3.0, 6.0)}, {"P1": ("v", 1.0, 7.0)})
    t = people.t[people.frame]
    kps = people.keypoints.copy()
    kps[np.ix_(np.flatnonzero((t >= 3.0 - 1e-9) & (t < 3.0 + hidden_s - 1e-9)), [9, 10], [2])] = 0.0
    assert len(gestures_of(dataclasses.replace(people, keypoints=kps)).gestures) == n_gestures


@pytest.mark.parametrize(("worst", "n_gestures"), [(0.05, 0), (0.25, 1)])
def test_detector_la_peor_muneca_tiene_que_subir(worst, n_gestures):
    """Con la subida media por encima de `mean_up`, la peor muñeca por debajo de `min_up` no vale."""
    people = people_of(100, {"P1": (3.0, 6.0)}, {"P1": ("v", 1.0, 3.5)})
    t = people.t[people.frame]
    kps = people.keypoints.copy()
    shoulders, hips = kps[:, [5, 6], :2].mean(axis=1), kps[:, [11, 12], :2].mean(axis=1)
    torso = np.linalg.norm(shoulders - hips, axis=1)
    up = (t >= 1.0) & (t < 3.5)
    kps[up, 10, 1] = kps[up, 6, 1] - worst * torso[up]  # muñeca derecha apenas sobre su hombro
    rise = (kps[up, 5, 1] - kps[up, 9, 1] + kps[up, 6, 1] - kps[up, 10, 1]) / 2.0
    assert np.all(rise >= GestureParams().mean_up * torso[up])
    assert len(gestures_of(dataclasses.replace(people, keypoints=kps)).gestures) == n_gestures


def test_detector_keypoints_degenerados_son_desconocidos():
    """Los 17 keypoints en el mismo píxel (torso 0) no son una V."""
    people = people_of(150, {"P1": (3.0, 6.0)})
    t = people.t[people.frame]

    def collapsed(sel) -> People:
        kps = people.keypoints.copy()
        kps[sel, :, :2] = kps[sel, 11:12, :2]
        kps[sel, :, 2] = 0.9
        return dataclasses.replace(people, keypoints=kps)

    res = gestures_of(collapsed(t >= 0.0))
    assert (res.status, res.reason, res.gestures) == ("no_data", "no_usable_arms", None)
    part = gestures_of(collapsed((t >= 1.0) & (t < 4.0)))
    assert part.status == "ok" and part.gestures == () and part.measurable_s < 150 / FPS - 2.0


def test_detector_el_enlace_no_depende_del_orden_de_la_lista():
    people = people_of(120, {"P1": (3.0, 6.0), "P2": (7.0, 6.0)}, {"P1": ("v", 1.0, 4.0)})
    order = np.lexsort((-people.bbox[:, 0], people.frame))
    swapped = People(people.t, people.frame[order], people.bbox[order], people.keypoints[order])
    assert gestures_of(swapped) == gestures_of(people)


def test_detector_el_atajo_del_enlace_da_lo_mismo_que_el_reparto_voraz(monkeypatch):
    """Personas que se cruzan, desaparecen, vuelven y repiten caja, con huecos de tiempo."""
    rng = np.random.default_rng(11)
    t = np.cumsum(rng.choice((0.04, 0.45, 0.6), 400, p=(0.9, 0.06, 0.04)))
    pos = rng.uniform(0.0, 400.0, (4, 2))
    frame, boxes = [], []
    for i in range(len(t)):
        pos = pos + rng.normal(0.0, 12.0, pos.shape)
        rows = [(u - 20.0, v - 100.0, u + 20.0, v) for u, v in pos if rng.random() > 0.05]
        rows += rows[:1] if rng.random() < 0.03 else []
        frame += [i] * len(rows)
        boxes += rows
    people = People(t, np.array(frame), np.array(boxes), rng.uniform(0.0, 400.0, (len(frame), 17, 3)))
    forced = gestures_module._forced_steps
    taken = set()

    class Step(dict):
        """Anota su fotograma sólo si el bucle lee la pareja, es decir, si entra en la rama rápida."""

        def __getitem__(self, row):
            taken.add(self.frame)
            return super().__getitem__(row)

    def spy(*args):
        out = {}
        for i, pairs in forced(*args).items():
            out[i] = Step(pairs)
            out[i].frame = i
        return out

    monkeypatch.setattr(gestures_module, "_forced_steps", spy)
    fast = link_people(people)
    monkeypatch.setattr(gestures_module, "_forced_steps", lambda *a: {})
    assert np.array_equal(fast, link_people(people))
    assert 20 < len(taken) < len(t) - 20  # las dos vías se ejercen


def test_detector_el_atajo_del_enlace_no_decide_en_el_borde_de_la_puerta(monkeypatch):
    """Junto a la puerta, la potencia de numpy y la de Python (la de la libc) pueden discrepar en 1 ulp: lo decide el
    reparto voraz, cuyo resultado exacto depende de la plataforma."""
    bbox = np.array([[-1.0, -61.7587890625, 1.0, 0.0],
                     [23.4853515625, -91.1376953125, 25.4853515625, -23.791015625]])
    t = np.array([0.0, 0.04])
    people = People(t, np.array([0, 1]), bbox, np.full((2, 17, 3), np.nan))
    foot = np.array([((x1 + x2) / 2.0, y2, max(y2 - y1, 1.0)) for x1, y1, x2, y2 in bbox.tolist()])
    (au, av, ah), (bu, bv, bh) = foot.tolist()
    d = ((bu - au) ** 2 + (bv - av) ** 2) ** 0.5 * 2.0 / (bh + ah)
    near = (float(np.nextafter(d, 0.0)), d, float(np.nextafter(d, np.inf)), d + 1e-12)
    forced = gestures_module._forced_steps

    def steps(gate: float) -> dict:
        return forced(t, np.array([0, 1, 2]), foot, GestureParams(link_speed=0.0, link_gate=gate))

    assert [steps(g) for g in near] == [{}] * len(near)
    assert steps(d + 1e-6) == {1: {0: 1}}
    params = [GestureParams(link_speed=0.0, link_gate=g) for g in (*near, d + 1e-6)]
    fast = [link_people(people, p).tolist() for p in params]
    monkeypatch.setattr(gestures_module, "_forced_steps", lambda *a: {})
    assert fast == [link_people(people, p).tolist() for p in params]


def test_sc12_gesto_cortado_por_el_fin_del_video():
    two = gestures_of(people_of(75, {"P1": (3.0, 6.0)}, {"P1": ("v", 1.0, 9.0)}))  # 2 s de V hasta el final
    assert len(two.gestures) == 1 and two.gestures[0].end == pytest.approx(74 / FPS)
    one = gestures_of(people_of(50, {"P1": (3.0, 6.0)}, {"P1": ("v", 1.0, 9.0)}))
    assert one.gestures == ()


def test_sc12_votos_de_jugador():
    people = people_of(100, {"P1": (3.0, 6.0)}, {"P1": ("v", 0.0, 9.0)})
    n = len(people.t)

    def track(split: float) -> PlayerTrack:
        boxes = {p: np.full((n, 4), np.nan) for p in PLAYERS}
        k = round(split * n)
        boxes["P1"][:k] = people.bbox[:k]
        boxes["P2"][k:] = people.bbox[k:]
        nan = {p: np.full((n, 2), np.nan) for p in PLAYERS}
        return PlayerTrack(times=people.t, frames=np.arange(n), positions=nan, side_changes=[], bboxes=boxes)

    assert gestures_of(people, track=track(0.7)).gestures[0].player == "P1"
    assert gestures_of(people, track=track(0.5)).gestures[0].player is None
    assert gestures_of(people).gestures[0].player is None
    few = track(1.0)  # votos en menos de la mitad de los fotogramas de la racha
    few.bboxes["P1"][40:] = np.nan
    assert gestures_of(people, track=few).gestures[0].player is None


@pytest.mark.parametrize(
    ("case", "reason"),
    [("no_frames", "no_frames"), ("sin_keypoints", "no_keypoints"), ("sin_munecas", "no_usable_arms")],
)
def test_sc10_sin_datos_con_motivo(case, reason):
    people = people_of(60, {"P1": (3.0, 6.0)})
    if case == "no_frames":
        people = people_from_frames([])
    elif case == "sin_keypoints":
        frames = sim.make_frames(CAM, people.t, {"P1": np.tile((3.0, 6.0), (60, 1))})
        assert frames[0].players[0].keypoints is None
        people = people_from_frames(frames)
    else:
        kps = people.keypoints.copy()
        kps[:, [9, 10], 2] = 0.0
        people = dataclasses.replace(people, keypoints=kps)
    res = gestures_of(people)
    assert (res.status, res.reason, res.gestures, res.measurable_s) == ("no_data", reason, None, None)
    assert res.n_outside is None and reason in NO_DATA_REASONS


def test_sc10_keypoints_solo_en_la_segunda_mitad():
    people = people_of(100, {"P1": (3.0, 6.0)})
    kps = people.keypoints.copy()
    kps[:50] = np.nan
    res = gestures_of(dataclasses.replace(people, keypoints=kps))
    # la mediana en ±0,28 s hace medibles además los últimos fotogramas sin keypoints antes de la mitad
    assert res.status == "ok" and 50 / FPS <= res.measurable_s <= 50 / FPS + 0.28


def test_detector_rechaza_calibracion_con_lente():
    with pytest.raises(ValueError, match="k1"):
        detect_gestures(people_of(10, {"P1": (3.0, 6.0)}), dataclasses.replace(CALIB, k1=-0.1))


def point(start: float, end: float) -> Point:
    return Point(start=start, end=end, closed_at=end + 3.0, cause="net", loser_half="near", winner="T2",
                 rule="net_bounce", evidence="observed", last_hit_t=None, last_hit_half="near")


def result_of(*gestures) -> GestureResult:
    return GestureResult("ok", None, GestureParams(), tuple(Gesture(a, b, (3.0, 6.0), p) for a, b, p in gestures),
                         0, 0, 100.0)


POINTS = [point(10.0, 20.0), point(40.0, 50.0)]


@pytest.mark.parametrize(
    ("start", "mark", "reason"),
    [
        (15.0, None, "rally_in_progress"),  # el gesto acaba después del rally
        (20.0, None, "rally_in_progress"),
        (29.9, 0, None),  # a 9,9 s del fin
        (30.1, None, "too_late"),  # a 10,1 s
        (5.0, None, "no_previous_point"),
        (51.0, 1, None),
    ],
)
def test_sc12_atribucion(start, mark, reason):
    doc = attribute_gestures(result_of((start, start + 6.0, "P1")), POINTS)
    assert doc["status"] == "ok" and doc["params"]["max_delay_s"] == 10.0
    if mark is None:
        assert doc["highlights"] == []
        assert doc["rejected"] == [{"start": start, "end": start + 6.0, "player": "P1", "reason": reason}]
    else:
        assert doc["rejected"] == []
        assert [h["point_index"] for h in doc["highlights"]] == [mark]
        assert doc["highlights"][0]["point"] == POINTS[mark].to_dict()


def test_sc12_dos_gestos_de_dos_jugadores_tras_un_punto_son_un_destacado():
    doc = attribute_gestures(result_of((21.0, 24.0, "P1"), (22.0, 25.0, "P3")), POINTS, max_delay_s=10.0)
    assert len(doc["highlights"]) == 1
    assert doc["highlights"][0]["gestures"] == [{"start": 21.0, "end": 24.0, "player": "P1"},
                                                {"start": 22.0, "end": 25.0, "player": "P3"}]
    assert attribute_gestures(result_of((29.9, 33.0, None)), POINTS, max_delay_s=5.0)["rejected"][0]["reason"] \
        == "too_late"
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="max_delay_s"):
            attribute_gestures(result_of(), POINTS, max_delay_s=bad)


def test_sc10_sin_puntos_o_sin_datos_no_hay_listas_vacias():
    doc = attribute_gestures(result_of((21.0, 24.0, "P1")), None)
    assert (doc["status"], doc["reason"], doc["highlights"], doc["rejected"]) == ("no_data", "no_points", None, None)
    nothing = detect_gestures(people_from_frames([]), CALIB)
    doc = attribute_gestures(nothing, POINTS)
    assert (doc["status"], doc["reason"], doc["highlights"], doc["rejected"]) == ("no_data", "no_frames", None, None)
    assert doc["measurable_s"] is None and doc["n_outside"] is None


_SPEC = importlib.util.spec_from_file_location(
    "gestures_eval", Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "gestures_eval.py")
gestures_eval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gestures_eval)


@pytest.mark.parametrize("command", ["tune", "angles"])
def test_tune_y_angles_rechazan_los_partidos_de_medida(command, capsys):
    assert gestures_eval.main([command, "--matches", "9"]) == 2
    assert gestures_eval.main([command, "--matches", "9-12"]) == 2
    assert "10-19" in capsys.readouterr().err


def test_regla_de_eleccion_de_la_rejilla():
    grid = gestures_eval.combos()
    assert len(grid) == 4 * 3 * 5 * 5
    totals = [{"near": 5, "far": 5, "false_marks": 0} for _ in grid]
    totals[0] = {"near": 9, "far": 9, "false_marks": 1}  # mejor recall, pero con una marca falsa: no vale
    for i in (grid.index((1, 1, 2, 1)), grid.index((1, 1, 2, 2)), grid.index((1, 1, 2, 3))):
        totals[i] = {"near": 8, "far": 7, "false_marks": 0}
    chosen, valid, best = gestures_eval.choose(totals)
    assert grid[chosen] == (1, 1, 2, 2) and len(valid) == 3 and best == 7


def _check_calendar(scenes) -> None:
    gestures = [g for s in scenes for g in s.gestures]
    assert len(gestures) == 60
    assert {p: sum(g.who == p for g in gestures) for p in PLAYERS} == dict.fromkeys(PLAYERS, 15)
    what = [d.what for s in scenes for d in s.distractors]
    assert {w: what.count(w) for w in set(what)} == {
        "one": 20, "head": 20, "short_rally": 10, "short_pause": 10, "outside": 20}
    with_gesture = {(s.m, g.rally) for s in scenes for g in s.gestures}
    assert not with_gesture & {(s.m, d.rally) for s in scenes for d in s.distractors}
    for s in scenes:
        assert not np.isnan(np.stack([s.match.players_xy[p] for p in PLAYERS])).any()
        for g in s.gestures:
            delay = g.start - s.match.truth[g.rally].t_end
            assert 0.5 <= delay <= 4.0 and 2.5 <= g.end - g.start <= 4.0 and abs(g.yaw) <= 45.0


def _check_clips(sc, points, marks) -> None:
    """SC8: el plan de los destacados va del saque − margen al fin + margen y sólo lleva lo marcado."""
    n, fps = len(sc.match.t), Fraction(25)
    marked = [h["point_index"] for h in marks["highlights"]]
    for margin in (None, 0.0):
        kw = {} if margin is None else {"before_s": margin, "after_s": margin}
        doc = plan_highlights(marks, points, fps, n, "partido.mp4", **kw)
        clips = doc["clips"]["clips"]
        assert sorted(c["source_index"] for c in clips) == marked == sorted(set(marked))
        m = 2.0 if margin is None else margin
        for c in clips:
            p = points[c["source_index"]]
            assert abs(c["first_frame"] - max((p.start - m) * 25, 0)) <= 1
            assert abs(c["last_frame"] - min((p.end + m) * 25, n - 1)) <= 1


def test_sc3_a_sc8_medida_en_los_partidos_0_a_9():
    scenes = [scene(m) for m in range(10)]
    _check_calendar(scenes)
    total: dict[str, dict] = {}
    for sc in scenes:
        match = sc.match
        points, calib = points_of(match), calibration(match.cam)
        clean, names = clean_people(sc)
        people = noisy(sc, clean)
        # ni el enlace (cajas) ni el punto de apoyo (cajas y tobillos) dependen de las muñecas
        positions: dict = {}
        links = link_people(people)
        cases = {"normal": people, "occluded": occlude(sc, people, names, 0.5),
                 "covered": occlude(sc, people, names, None)}
        for name, source in cases.items():
            res = find_gestures(source, measure_arms(source, links=links), calib, positions=positions)
            add_scores(total.setdefault(name, {}), score(sc, res.gestures, points))
            if name != "normal":
                continue
            _check_clips(sc, points, attribute_gestures(res, points))
            for rep in range(5):
                degraded = points_of(match, degrade(match, rep)[0])
                add_scores(total.setdefault(f"degraded_{rep}", {}), score(sc, res.gestures, degraded))
    normal = total["normal"]
    assert normal["n"] == 60
    assert normal["near"] >= 29 and normal["far"] >= 27  # SC3
    assert normal["false_marks"] <= 1 and normal["rally_marks"] == 0  # SC4
    assert normal["right_rally"] == normal["detected"]  # SC5
    fractions = [total[f"degraded_{r}"]["good_marks"] / total[f"degraded_{r}"]["marks"] for r in range(5)]
    assert sum(fractions) / 5 >= 0.95  # SC6
    assert total["occluded"]["near"] + total["occluded"]["far"] >= 54  # SC7
    assert total["covered"]["near"] + total["covered"]["far"] == 0 and total["covered"]["false_marks"] == 0


