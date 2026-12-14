"""Eventos de pelota con el modelo balístico por tramos (T-003, ADR-005).

Criterio de T-003 sobre ≥20 golpes aleatorios con ruido de 1 px y 10 % de pérdidas:
recall de botes ≥ 95 %, error de posición del bote < 0,25 m, error temporal ≤ 2 fotogramas,
paredes detectadas ≥ 85 %.
"""

import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from ball_scenarios import FPS, evaluate, random_shot, short_run_case, shots

import padel.tracking.ball_events as be
from padel.court import CourtCalibration
from padel.sim import Camera, player_bbox, simulate_ball
from padel.tracking.ball import remove_outliers, track_ball
from padel.tracking.ball_events import (
    FREE,
    PLANES,
    Contact,
    EventParams,
    _find_bursts,
    _fit_chain_numpy,
    _fit_cost,
    _select_bursts,
    chain_residuals,
    contact_valid,
    fit_chain,
    split_runs,
)


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720))


def test_true_chain_fits_at_noise_level(cam, calib):
    """Con los contactos reales, el modelo reproduce los datos al nivel del ruido: el modelo es
    exacto para el simulador y lo que falle será la búsqueda, no el modelo."""
    pc = calib.camera()
    for s in shots(10, seed=3):
        ok = ~np.isnan(s.uv[:, 0])
        fit = fit_chain(pc, s.t[ok], s.uv[ok], [Contact(e.t, e.wall or "floor") for e in s.events])
        noise_rss = float(np.sum((s.uv[ok] - cam.project(s.xyz[ok])) ** 2))
        assert fit.ok and fit.rss <= noise_rss * 1.01


def test_reported_case_second_bounce_and_back_wall(cam, calib):
    """Caso observado en T-003: el 2º bote salía como `other` y la pared del fondo 50 ms tarde."""
    t, xyz, events = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    uv = cam.project(xyz) + np.random.default_rng(0).normal(0, 1.0, (len(t), 2))
    track = track_ball(t, uv, calib)
    for e in events:
        if e.t > t[-1] - 0.15:  # sin observaciones suficientes después
            continue
        kind = "bounce" if e.kind == "bounce" else "wall"
        near = [p for p in track.events if p.kind == kind and abs(p.t - e.t) * FPS <= 1.0]
        assert near, (e, [(p.kind, p.wall, round(p.t * FPS, 2)) for p in track.events])
        if kind == "wall":
            assert near[0].wall == e.wall
        else:
            assert np.hypot(near[0].court_xy[0] - e.xyz[0], near[0].court_xy[1] - e.xyz[1]) < 0.1


def test_racket_hit_next_to_player_is_a_hit(cam, calib):
    """Un cambio de velocidad no físico junto a un jugador es un golpe de ese jugador."""
    t1, xyz1, _ = simulate_ball([5, 4, 1.0], [0.5, 9, 4.5], 1.0, fps=FPS)  # bota y sube
    k = len(t1)
    p_hit = xyz1[-1]
    t2, xyz2, _ = simulate_ball(p_hit, [-1.0, 12.0, 3.0], 0.8, fps=FPS)  # golpe en el aire
    t = np.r_[t1, t1[-1] + 1 / FPS + t2]
    xyz = np.r_[xyz1, xyz2]
    uv = cam.project(xyz) + np.random.default_rng(1).normal(0, 1.0, (len(t), 2))
    player_xy = (p_hit[0], p_hit[1] - 0.3)
    bbs = np.full((len(t), 4), np.nan)
    bbs[k - 5 : k + 5] = player_bbox(cam, player_xy)
    pos = np.full((len(t), 2), np.nan)
    pos[k - 5 : k + 5] = player_xy
    track = track_ball(t, uv, calib, player_bboxes={"P3": bbs}, player_pos={"P3": pos})
    hits = [e for e in track.events if e.kind == "hit"]
    assert len(hits) == 1 and hits[0].player == "P3"
    assert abs(hits[0].t - t[k]) * FPS <= 1.5
    assert hits[0].court_xy == pytest.approx(player_xy)


def test_no_events_on_a_clean_arc(cam, calib):
    t, xyz, events = simulate_ball([5, 4, 1.5], [0.5, 6, 6], 1.0, fps=FPS)
    keep = t < events[0].t - 0.05 if events else np.ones(len(t), bool)
    uv = cam.project(xyz[keep]) + np.random.default_rng(2).normal(0, 1.0, (keep.sum(), 2))
    assert track_ball(t[keep], uv, calib).events == []


def test_several_shots_separated_by_gaps(cam, calib):
    """Varios golpes con huecos largos sin pelota entre ellos (entre puntos): cada tramo se
    segmenta por separado y se detectan los eventos de todos (fallo de la revisión de T-003:
    con una sola cadena se detectaban 0 de 13)."""
    S = shots(4, seed=0)
    gap = 30
    t_parts, uv_parts, true_events, t0 = [], [], [], 0.0
    for s in S:
        t_parts.append(s.t + t0)
        uv_parts.append(s.uv)
        true_events += [(e.kind, e.t + t0) for e in s.events]
        t0 += s.t[-1] + (gap + 1) / FPS
        t_parts.append(t0 - gap / FPS + np.arange(gap) / FPS)
        uv_parts.append(np.full((gap, 2), np.nan))
    t, uv = np.concatenate(t_parts), np.concatenate(uv_parts)
    events = track_ball(t, uv, calib).events
    found = sum(any(p.kind == k and abs(p.t - te) * FPS <= 2 for p in events) for k, te in true_events)
    assert found >= len(true_events) - 1, (found, len(true_events))
    assert all(p.kind in ("bounce", "wall") for p in events)


def _n_workers() -> int:
    """Núcleos que le tocan a este proceso: los disponibles (respeta la afinidad/cgroups en Linux)
    entre los trabajadores de pytest-xdist (`PYTEST_XDIST_WORKER_COUNT`, T-257), para no abrir
    N trabajadores × 4 procesos sobre N núcleos. Sin xdist (o con `-n 0`) reparte entre 1."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        xdist = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    except ValueError:
        xdist = 1
    return max(1, min(4, n // max(1, xdist)))


@pytest.mark.parametrize(
    ("cpus", "xdist", "expected"),
    [(8, "4", 2), (8, None, 4), (1, None, 1), (1, "4", 1), (4, "8", 1), (16, "1", 4), (8, "basura", 4)],
)
def test_t257_sc9_n_workers_divides_cores_among_xdist_workers(monkeypatch, cpus, xdist, expected):
    """SC9 (T-257): con N trabajadores de xdist cada pool interno recibe `núcleos // N` (tope 4, mín. 1)."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(cpus)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    if xdist is None:
        monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    else:
        monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", xdist)
    assert _n_workers() == expected


def _events_of(args):
    t, uv, calib = args
    return track_ball(t, uv, calib).events


def test_t003_acceptance_criterion(calib):
    """20 golpes aleatorios (10 de cada una de dos semillas, una de ellas la más difícil de
    las medidas), 1 px de ruido, 10 % de detecciones perdidas. Barrido de 4 semillas × 20
    golpes en `scripts/experiments/ball_events_eval.py`."""
    S = shots(10, seed=0) + shots(10, seed=2)
    # en paralelo para que el gate sea rápido (T-028); el resultado es idéntico al serie
    with ProcessPoolExecutor(max_workers=_n_workers()) as pool:
        events = list(pool.map(_events_of, [(s.t, s.uv, calib) for s in S]))
    r = evaluate(S, events)
    assert r["bounce_recall"] >= 0.95, r
    assert r["bounce_pos_err_mean"] < 0.25, r
    assert r["bounce_time_err_max"] <= 2, r  # el emparejamiento admite hasta 4 fotogramas
    assert r["wall_recall"] >= 0.85, r
    assert r["wall_name_acc"] >= 0.95, r
    assert r["false_pos"] <= 0.05 * r["pred"], r  # cualquier evento no emparejado cuenta


def test_parallel_segmentation_is_identical(calib):
    """`workers` > 1 reparte los tramos entre procesos (T-028) sin cambiar el resultado."""
    S = shots(3, seed=5)
    gap = 30
    t_parts, uv_parts, t0 = [], [], 0.0
    for s in S:
        t_parts.append(s.t + t0)
        uv_parts.append(s.uv)
        t0 += s.t[-1] + (gap + 1) / FPS
        t_parts.append(t0 - gap / FPS + np.arange(gap) / FPS)
        uv_parts.append(np.full((gap, 2), np.nan))
    t, uv = np.concatenate(t_parts), np.concatenate(uv_parts)
    serial = track_ball(t, uv, calib).events
    parallel = track_ball(t, uv, calib, workers=2).events
    assert [(e.kind, e.wall, e.t, e.court_xy) for e in serial] == [(e.kind, e.wall, e.t, e.court_xy) for e in parallel]


def test_plausibility_filter_never_rejects_true_contacts(calib):
    """El filtro de T-028 descarta planos imposibles sin ajustar; nunca debe descartar uno real."""
    from padel.tracking.ball_events import EventParams, _Segmenter

    pc = calib.camera()
    for s in shots(30, seed=6):
        ok = ~np.isnan(s.uv[:, 0])
        seg = _Segmenter(pc, s.t[ok], s.uv[ok], 1.0, FPS, EventParams())
        for e in s.events:
            if s.t[ok][0] < e.t < s.t[ok][-1]:
                assert seg.plausible(e.wall or "floor", e.t), (e.kind, e.wall, e.t)


def _occluded_case(args):
    s, gap, calib = args
    uv = s.uv.copy()
    e = s.events[0]
    k = round(e.t * FPS)
    uv[k - gap // 2 : k - gap // 2 + gap] = np.nan
    events = track_ball(s.t, uv, calib).events
    return any(p.kind == ("bounce" if e.kind == "bounce" else "wall") and abs(p.t - e.t) * FPS <= 2 for p in events)


def test_contacts_detected_with_occlusion_at_the_contact(calib):
    """Hueco de detecciones centrado en el contacto (oclusión típica de TrackNet en el bote):
    el filtro de plausibilidad no debe descartar el plano real (revisión de T-028)."""
    cases = [(s, gap, calib) for gap in (3, 7) for s in shots(6, seed=9, drop=0.0)]
    with ProcessPoolExecutor(max_workers=_n_workers()) as pool:
        found = list(pool.map(_occluded_case, cases))
    assert sum(found) >= len(found) - 1, found


def _random_chains(rng, tv, n):
    """Cadenas de contactos aleatorias (planos, libres, κ) e incluye casos difíciles: sin
    contactos o sólo libres (sin anclajes, profundidades acotadas) y contactos casi
    simultáneos (sistema casi sin rango completo)."""
    names = [*PLANES, FREE]
    for _ in range(n):
        k = int(rng.integers(0, 4))
        ts = np.sort(rng.uniform(tv[1], tv[-2], k))
        if k >= 2 and rng.random() < 0.2:
            ts[1] = ts[0] + 1e-6
        yield [Contact(float(x), str(rng.choice(names)), float(rng.choice([1.0, 0.8]))) for x in ts]


def test_compiled_fit_matches_numpy_reference(cam):
    """T-028: el núcleo compilado da el mismo ajuste que la versión numpy de T-003 (sólo cambia
    el redondeo: base del núcleo por SVD y mínimos cuadrados por QR)."""
    pc = CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720)).camera()
    rng = np.random.default_rng(11)
    n_ok = n_unanchored = 0
    for s in shots(6, seed=3):
        m = ~np.isnan(s.uv[:, 0])
        tv, uv = s.t[m], s.uv[m]
        for contacts in _random_chains(rng, tv, 40):
            for iters in (1, 2):
                a = fit_chain(pc, tv, uv, contacts, iters)
                b = _fit_chain_numpy(pc, tv, uv, contacts, iters)
                assert a.ok == b.ok and a.n_rows == b.n_rows
                if not a.ok:
                    continue
                n_ok += 1
                n_unanchored += all(c.plane == FREE for c in contacts)
                assert a.rss == pytest.approx(b.rss, rel=1e-8, abs=1e-9)
                for ca, cb in zip(a.contacts, b.contacts, strict=True):
                    for x, y in ((ca.point, cb.point), (ca.v_in, cb.v_in), (ca.v_out, cb.v_out)):
                        np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-7)
    assert n_ok > 300 and n_unanchored > 30  # se han probado de verdad ambos tipos de cadena


# ------------------------------------------------------------------ T-181: dos contactos con plano seguidos


def _det_case(cam, p0, v0, seed, drop=0.10):
    """Golpe determinista con `simulate_ball` (1 px de ruido y pérdidas con semilla fija);
    termina 0,4 s después del último evento real."""
    t, xyz, events = simulate_ball(p0, v0, 2.0, fps=FPS)
    keep = t <= events[-1].t + 0.4
    t, xyz = t[keep], xyz[keep]
    rng = np.random.default_rng(seed)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < drop] = np.nan
    return t, uv, [e for e in events if e.t <= t[-1]]


def _match_all(events, true_events, tol=2.0):
    """Cada evento real tiene uno predicho del mismo tipo (y pared) a ≤ `tol` fotogramas."""
    missing = []
    for e in true_events:
        kind = "bounce" if e.kind == "bounce" else "wall"
        if not any(p.kind == kind and (kind == "bounce" or p.wall == e.wall)
                   and abs(p.t - e.t) * FPS <= tol for p in events):
            missing.append((e.kind, e.wall, round(e.t * FPS, 2)))
    return missing


# (p0, v0, semilla de ruido, separación real pared→bote en fotogramas): elegidos con un barrido
# aleatorio (docs/progress/T-181.md) entre los que fallan sin pares de contactos
_WALL_THEN_BOUNCE = [
    ([4.4281, 9.7207, 0.472], [1.2442, 7.4091, 1.795], 328, 3.0),
    ([6.8848, 11.3734, 0.7534], [0.0615, 7.9811, 0.0279], 68, 10.3),
]


@pytest.mark.parametrize("p0,v0,seed,gap", _WALL_THEN_BOUNCE)
def test_back_wall_followed_by_a_bounce(cam, calib, p0, v0, seed, gap):
    """SC3 (T-181): pared del fondo y bote a ≈ 3 y ≈ 10 fotogramas: ninguno se puede insertar
    solo (el arco siguiente no explicaría el otro); se proponen los dos a la vez."""
    t, uv, true_events = _det_case(cam, p0, v0, seed)
    wall = next(e for e in true_events if e.kind == "wall")
    after = next(e for e in true_events if e.kind == "bounce" and e.t > wall.t)
    assert (after.t - wall.t) * FPS == pytest.approx(gap, abs=0.5)  # la separación es la del caso
    events = track_ball(t, uv, calib).events
    assert _match_all(events, true_events) == [], [(p.kind, p.wall, round(p.t * FPS, 2)) for p in events]
    assert not [p for p in events if p.kind == "other"]


# el golpe 15 de la semilla 7 (bote, pared lateral, pared del fondo, bote) necesita cuatro contactos a
# la vez y no se recupera (docs/progress/T-181.md): no entra aquí
@pytest.mark.parametrize("seed,idx", [(7, 3), (7, 9), (5, 6)])
def test_double_contact_shots_of_the_sweep(calib, seed, idx):
    """SC4 (T-181): golpes concretos de `shots(20, seed)` con dos contactos con plano seguidos
    (pared lejana + bote, bote + pared lateral, esquina): los eventos reales emparejados (±4 f)
    con el plano correcto y sin ningún evento de más."""
    s = shots(20, seed=seed)[idx]
    events = track_ball(s.t, s.uv, calib).events
    r = evaluate([s], [events])
    assert r["bounce_recall"] == 1.0 and r["false_pos"] == 0, (r, [(p.kind, p.wall, round(p.t * FPS, 2)) for p in events])
    assert r["wall_recall"] == 1.0 and r["wall_name_acc"] == 1.0, r


def test_t181_seed7_acceptance_criterion(calib):
    """SC5 (T-181): la semilla 7 (la más difícil) cumple por sí sola el criterio de T-003, con
    las mismas aserciones que `test_t003_acceptance_criterion`."""
    S = shots(20, seed=7)
    with ProcessPoolExecutor(max_workers=_n_workers()) as pool:
        events = list(pool.map(_events_of, [(s.t, s.uv, calib) for s in S]))
    r = evaluate(S, events)
    assert r["bounce_recall"] >= 0.95, r
    assert r["bounce_pos_err_mean"] < 0.25, r
    assert r["bounce_time_err_max"] <= 2, r
    assert r["wall_recall"] >= 0.85, r
    assert r["wall_name_acc"] >= 0.95, r
    assert r["false_pos"] <= 0.05 * r["pred"], r


# ------------------------------------------------------------------ T-205: robustez con ruido, pérdidas y outliers


def _evaluate_parallel(calib, **kw):
    S = shots(20, **kw)
    with ProcessPoolExecutor(max_workers=_n_workers()) as pool:
        events = list(pool.map(_events_of, [(s.t, s.uv, calib) for s in S]))
    return evaluate(S, events)


def test_t205_noise_and_losses_seed3(calib):
    """SC1/SC6 (T-205): con 2 px de ruido y 20 % de pérdidas, los pares de contactos no deben
    meter propuestas espurias (antes: error temporal máx. 2,50 f y 3 falsos positivos)."""
    r = _evaluate_parallel(calib, seed=3, noise_px=2.0, drop=0.2)
    assert r["bounce_time_err_max"] <= 2, r
    assert r["false_pos"] <= 1, r
    assert r["bounce_recall"] >= 0.975 and r["wall_recall"] >= 0.8, r


def test_t205_noise_and_losses_seed2_walls(calib):
    """SC3 (T-205): 3 px de ruido y 25 % de pérdidas, paredes ≥ 0,923 (antes 0,885)."""
    r = _evaluate_parallel(calib, seed=2, noise_px=3.0, drop=0.25)
    assert r["wall_recall"] >= 0.923, r
    assert r["bounce_recall"] >= 0.925, r


def test_t205_outliers_seed7(calib):
    """SC2/SC6 (T-205): con outliers de 25 px que pasan `remove_outliers`, el rechazo por residuo
    del modelo evita los falsos botes (antes: 3 falsos positivos de bote)."""
    r = _evaluate_parallel(calib, seed=7, outliers=3)
    assert r["fp_kinds"].get("bounce", 0) <= 1, r
    assert r["bounce_recall"] >= 0.923 and r["wall_recall"] >= 0.808, r


def test_chain_residuals_match_fit_rss(cam, calib):
    """SC7 (T-205): Σ r² de `chain_residuals` coincide con el RSS del ajuste."""
    pc = calib.camera()
    for s in shots(6, seed=3):
        ok = ~np.isnan(s.uv[:, 0])
        fit = fit_chain(pc, s.t[ok], s.uv[ok], [Contact(e.t, e.wall or "floor") for e in s.events])
        r = chain_residuals(pc, s.t[ok], s.uv[ok], fit.contacts)
        assert fit.ok and float(np.sum(r**2)) == pytest.approx(fit.rss, rel=1e-6)


def _consecutive_outliers_case(cam):
    """Golpe con bote y pared del fondo, 1 px de ruido (semilla fija) y dos outliers de 25 px en
    fotogramas consecutivos lejos de los contactos (pasan `remove_outliers`)."""
    t, xyz, events = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    keep = t <= events[-1].t + 0.4
    t, xyz = t[keep], xyz[keep]
    events = [e for e in events if e.t <= t[-1]]
    rng = np.random.default_rng(2)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < 0.10] = np.nan
    ft = np.array([e.t * FPS for e in events])
    ok = [i for i in range(3, len(t) - 3)
          if np.all(np.abs(ft - i) > 4) and np.all(np.abs(ft - i - 1) > 4) and not np.isnan(uv[i : i + 2, 0]).any()]
    i = ok[int(0.2 * len(ok))]
    uv[i] += [25, 0]
    uv[i + 1] += [0, -25]
    return t, uv, events


def test_consecutive_outliers_are_rejected_by_model_residual(cam, calib):
    """SC8 (T-205): sin el rechazo por residuo (`outlier_k=0`) el caso pierde eventos y mete falsos
    positivos; con él se recuperan todos los eventos reales sin ninguno de más."""
    t, uv, events = _consecutive_outliers_case(cam)
    got = track_ball(t, uv, calib).events
    assert _match_all(got, events) == [], [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    assert len(got) == len(events), [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    off = track_ball(t, uv, calib, params=EventParams(outlier_k=0)).events
    # el caso discrimina: sin el rechazo (medido) faltan los 3 eventos reales y sobra 1 propuesta
    assert len(_match_all(off, events)) == 3 and len(off) == len(events) + 1, [
        (p.kind, p.wall, round(p.t * FPS, 2)) for p in off]


def _burst_case(cam, seed, start, length, shift=(20.0, -15.0)):
    """Mismo caso que `_consecutive_outliers_case` (60 f, 1 px, 10 % de pérdidas con `seed`), pero con una
    ráfaga de `length` fotogramas consecutivos desplazados `shift` px desde `start`."""
    t, xyz, events = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    keep = t <= events[-1].t + 0.4
    t, xyz = t[keep], xyz[keep]
    events = [e for e in events if e.t <= t[-1]]
    rng = np.random.default_rng(seed)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < 0.10] = np.nan
    uv[start : start + length] += shift
    return t, uv, events


def test_burst_of_seven_shifted_frames_is_nulled(cam, calib):
    """SC2 (T-211): ráfaga de 7 f desplazados (20, −15) px desde f12 (semilla 6): sin `_find_bursts`
    (`burst_k=0`, medido) se pierden los 3 eventos reales y sobran 5; con él se recuperan todos sin ninguno de más."""
    t, uv, events = _burst_case(cam, 6, 12, 7)
    got = track_ball(t, uv, calib).events
    assert _match_all(got, events) == [], [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    assert len(got) == len(events), [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    off = track_ball(t, uv, calib, params=EventParams(burst_k=0)).events
    assert len(_match_all(off, events)) >= 1, [(p.kind, p.wall, round(p.t * FPS, 2)) for p in off]
    box = _find_bursts(t, uv, EventParams())
    # la ráfaga real ocupa los fotogramas 12..18: caja (11, 18]
    assert len(box) == 1 and abs(box[0][0] - 11) <= 1 and abs(box[0][1] - 18) <= 1, box


@pytest.mark.parametrize("seed", [4, 7])
def test_no_bursts_in_nominal_shots_with_close_contacts(seed):
    """SC3a (T-211): control negativo. `shots(20, seed=4|7)` tienen pared + bote o dos paredes a 3–6 f
    (un escalón en 2D); sin el control de dos picos libres salían 5–10 cajas. Ninguna ráfaga."""
    prm = EventParams()
    found = []
    for s in shots(20, seed=seed):
        uv = remove_outliers(s.uv)
        for r in split_runs(uv, prm.split_gap_frames):
            found += _find_bursts(s.t[r], uv[r], prm)
    assert found == []


def test_burst_k_zero_reproduces_previous_behaviour(cam, calib, monkeypatch):
    """SC7 (T-211): `burst_k=0` desactiva la función y `track_ball` da los mismos eventos que sin ella."""
    import padel.tracking.ball_events as be

    t, uv, _ = _burst_case(cam, 6, 12, 7)
    assert _find_bursts(t, uv, EventParams(burst_k=0)) == []
    s = shots(5, seed=0)[0]

    def key(evs):
        return [(e.kind, e.wall, e.t, e.pos) if hasattr(e, "pos") else (e.kind, e.wall, e.t) for e in evs]

    with_fn = track_ball(s.t, s.uv, calib).events
    off = track_ball(s.t, s.uv, calib, params=EventParams(burst_k=0)).events
    monkeypatch.setattr(be, "_find_bursts", lambda *a, **k: [])
    without = track_ball(s.t, s.uv, calib).events
    assert key(with_fn) == key(off) == key(without)


# ------------------------------------------------------------------ T-215: cajas falsas y tope de anulados


def _bursts_of(shot, prm):
    uv = remove_outliers(shot.uv)
    return [b for r in split_runs(uv, prm.split_gap_frames) for b in _find_bursts(shot.t[r], uv[r], prm)]


def test_no_false_box_in_seed0_shot16_cubic_base():
    """SC1 (T-215): `shots(20, seed=0)[16]` daba la caja falsa (18, 25] (bote + pared con perspectiva fuerte);
    con la base cúbica no hay caja. Con `burst_poly_deg=2` (T-211) vuelve: la causa es la curvatura. El control
    apaga la guarda de coherencia de T-229 (`burst_coherence_guard=False`): aísla la base de grado 2 tal como era en
    T-215, antes de que hubiera guarda (con ella puesta, también grado 2 quita la caja)."""
    s = shots(20, seed=0)[16]
    assert _bursts_of(s, EventParams()) == []
    assert _bursts_of(s, EventParams(burst_poly_deg=2, burst_coherence_guard=False)) == [(18, 25)]


def test_no_false_box_without_noise(cam):
    """SC2 (T-215): el mismo tiro sin ruido (proyección exacta, NaN en las mismas pérdidas): sin caja. El control de
    grado 2 apaga la guarda de T-229 (aísla la base de grado 2 de T-215, sin guarda)."""
    s = shots(20, seed=0)[16]
    uv = cam.project(s.xyz)
    uv[np.isnan(s.uv[:, 0])] = np.nan
    assert _find_bursts(s.t, uv, EventParams()) == []
    assert _find_bursts(s.t, uv, EventParams(burst_poly_deg=2, burst_coherence_guard=False)) == [(18, 25)]


def test_boxes_never_exceed_burst_max_frames(cam, monkeypatch):
    """SC4 (T-215): ninguna caja evaluada ni devuelta mide más de `burst_max_frames` (antes se evaluaban de 14 f)."""
    import padel.tracking.ball_events as be

    t, uv, _ = _burst_case(cam, 6, 12, 10)
    orig = be._burst_score
    seen = []

    def spy(t_, uv_, idx, a, b, dt, prm, sigma):
        seen.append((a, b))
        return orig(t_, uv_, idx, a, b, dt, prm, sigma)

    monkeypatch.setattr(be, "_burst_score", spy)
    prm = EventParams()
    box = _find_bursts(t, uv, prm)
    assert seen and all(1 <= b - a <= prm.burst_max_frames for a, b in seen), max(b - a for a, b in seen)
    assert len(box) == 1 and abs(box[0][0] - 11) <= 1 and abs(box[0][1] - 21) <= 1, box


def test_shifts_are_tried_when_zero_shift_gives_none(cam, monkeypatch):
    """SC5 (T-215, nota LOW de T-211): si (0, 0) no se puede puntuar (None) se prueban los ±1 en vez de abandonar."""
    import padel.tracking.ball_events as be

    t, uv, _ = _burst_case(cam, 6, 12, 7)
    orig = be._burst_score
    monkeypatch.setattr(be, "_peaks", lambda *a, **k: [10, 18])
    monkeypatch.setattr(be, "_burst_score",
                        lambda t_, uv_, idx, a, b, dt, prm, sigma:
                        None if (a, b) == (10, 18) else orig(t_, uv_, idx, a, b, dt, prm, sigma))
    box = _find_bursts(t, uv, EventParams())
    assert len(box) == 1 and abs(box[0][0] - 11) <= 1 and abs(box[0][1] - 18) <= 1, box


def test_select_bursts_caps_nulled_fraction():
    """SC6 (T-215): el tope de `burst_max_frac` sobre la unión de cajas (función pura)."""
    valid = np.ones(60, bool)
    cands = [(30.0, 5, 12), (20.0, 22, 29), (10.0, 40, 47)]  # 7 válidas cada una
    assert _select_bursts(cands, valid, EventParams(burst_max_frac=0.25)) == [(5, 12), (22, 29)]
    assert _select_bursts(cands, valid, EventParams(burst_max_frac=0)) == [(5, 12), (22, 29), (40, 47)]
    assert _select_bursts(cands, valid, EventParams(burst_max_frac=1.0)) == [(5, 12), (22, 29), (40, 47)]
    # con solapes sigue ganando la de mayor puntuación
    assert _select_bursts([(5.0, 5, 12), (9.0, 8, 15)], valid, EventParams(burst_max_frac=0)) == [(8, 15)]
    # tramo de 40 válidas (tope 10): una caja sola de 11 válidas no se acepta
    # T-219, decisión del PO: la fórmula por fracción pura se fija con `burst_cap_min_valid=0` (interruptor que
    # reproduce `main`); con los valores por defecto el suelo (48) sube el tope a 12 y la caja sí se acepta.
    assert _select_bursts([(1.0, 5, 16)], np.ones(40, bool),
                          EventParams(burst_max_frac=0.25, burst_cap_min_valid=0)) == []
    assert _select_bursts([(1.0, 5, 16)], np.ones(40, bool), EventParams()) == [(5, 16)]
    # con NaN dentro de la caja cuentan sólo sus válidas: 11 posiciones, 7 NaN -> 4 de 33 válidas (tope 8,25)
    v = np.ones(40, bool)
    v[7:14] = False
    assert _select_bursts([(1.0, 5, 16)], v, EventParams(burst_max_frac=0.25)) == [(5, 16)]


def test_burst_max_frac_limits_nulled_fraction_in_find_bursts(cam):
    """SC7 (T-215): con `burst_max_frac=0.05` la ráfaga real de 7 f (≈ 13 % de las válidas) no se anula."""
    t, uv, _ = _burst_case(cam, 6, 12, 7)
    valid = ~np.isnan(uv[:, 0])
    prm = EventParams(burst_max_frac=0.05)
    box = _find_bursts(t, uv, prm)
    nulled = sum(int(valid[a + 1 : b + 1].sum()) for a, b in box)
    assert box == [] and nulled / valid.sum() <= prm.burst_max_frac
    box = _find_bursts(t, uv, EventParams())
    assert len(box) == 1 and abs(box[0][0] - 11) <= 1 and abs(box[0][1] - 18) <= 1, box


# ------------------------------------------------------------------ T-219: suelo del tope de anulados


def _select_bursts_main(found, valid, prm):
    """Copia literal de `_select_bursts` de `main` (b65b924), sin el suelo `burst_cap_min_valid`."""
    cap = prm.burst_max_frac * int(valid.sum()) if prm.burst_max_frac > 0 else np.inf
    out: list[tuple[int, int]] = []
    used = 0
    for _score, a, b in sorted(found, reverse=True):
        if not all(b <= a2 or a >= b2 for a2, b2 in out):
            continue
        n = int(valid[a + 1 : b + 1].sum())
        if used + n > cap:
            continue
        out.append((a, b))
        used += n
    return out


def test_t219_floor_accepts_box_in_short_run():
    """SC1 (T-219): caja de 11 válidas en un tramo de 36 (tope 0,25·36 = 9): con el suelo (48 -> tope 12) se
    acepta; con `burst_cap_min_valid=0` (fórmula de `main`) se rechaza."""
    valid = np.ones(36, bool)
    assert _select_bursts([(1.0, 5, 16)], valid, EventParams()) == [(5, 16)]
    assert _select_bursts([(1.0, 5, 16)], valid, EventParams(burst_cap_min_valid=0)) == []


def test_t219_floor_finds_true_box_in_short_sim_run(cam):
    """SC1 (T-219) contra `padel.sim`: `_burst_case` (semilla 2, ráfaga de 12 f desde f12) recortado a 36 f
    desde f8 (33 válidas, ráfaga en 3..15 con ~11 válidas > tope 0,25·33 = 8,25). Con el suelo se halla la caja
    verdadera (±1 f); con `burst_cap_min_valid=0` (fórmula de `main`) no queda ninguna."""
    t, uv, _ = _burst_case(cam, 2, 12, 12)
    t, uv = t[8:44], uv[8:44]
    assert len(t) == 36
    valid = ~np.isnan(uv[:, 0])
    assert valid.sum() == 33 and valid[4:16].sum() > 0.25 * valid.sum()
    box = _find_bursts(t, uv, EventParams())
    assert len(box) == 1 and abs(box[0][0] - 3) <= 1 and abs(box[0][1] - 15) <= 1, box
    assert _find_bursts(t, uv, EventParams(burst_cap_min_valid=0)) == []


def test_t219_cap_still_acts_in_long_run():
    """SC2 (T-219): con los valores por defecto el tope sigue actuando en tramos largos (60 válidas, tope 15)."""
    valid = np.ones(60, bool)
    cands = [(30.0, 5, 12), (20.0, 22, 29), (10.0, 40, 47)]  # 7 válidas cada una, 21 > 15
    out = _select_bursts(cands, valid, EventParams())
    assert out == [(5, 12), (22, 29)]
    assert sum(int(valid[a + 1 : b + 1].sum()) for a, b in out) <= 15


def test_t219_switch_off_equals_main():
    """SC3 (T-219): con `burst_cap_min_valid=0`, `_select_bursts` es idéntico al de `main` en los casos de SC6 de
    T-215 y en 300 casos aleatorios (tramos de 10-80 con NaN, 0-5 cajas solapadas o no, varios topes)."""
    v60 = np.ones(60, bool)
    cands = [(30.0, 5, 12), (20.0, 22, 29), (10.0, 40, 47)]
    v40 = np.ones(40, bool)
    vnan = np.ones(40, bool)
    vnan[7:14] = False
    cases = [(cands, v60, 0.25), (cands, v60, 0), (cands, v60, 1.0),
             ([(5.0, 5, 12), (9.0, 8, 15)], v60, 0), ([(1.0, 5, 16)], v40, 0.25), ([(1.0, 5, 16)], vnan, 0.25)]
    rng = np.random.default_rng(219)
    for _ in range(300):
        n = int(rng.integers(10, 81))
        valid = rng.random(n) > rng.choice([0.0, 0.2, 0.5])
        found = []
        for _k in range(int(rng.integers(0, 6))):
            a = int(rng.integers(0, n - 1))
            b = int(min(n - 1, a + rng.integers(1, 13)))
            found.append((float(rng.random() * 100), a, b))
        cases.append((found, valid, float(rng.choice([0, 0.05, 0.25, 1]))))
    for found, valid, frac in cases:
        prm = EventParams(burst_max_frac=frac, burst_cap_min_valid=0)
        assert _select_bursts(found, valid, prm) == _select_bursts_main(found, valid, prm), (found, frac)


# ------------------------------------------------------------------ T-213: contactos gemelos


def _sig(events):
    """Firma exacta de los eventos (tipo, pared, fotograma, posición en pista)."""
    return [(e.kind, e.wall, round(e.t * FPS, 4),
             None if e.court_xy is None else tuple(round(float(x), 4) for x in e.court_xy)) for e in events]


def test_t213_twin_bounces_around_a_lost_contact_seed1(calib):
    """SC1 (T-213): con 3 px de ruido y 25 % de pérdidas, el golpe 4 de la semilla 1 (bote f39,56 con
    f39-40 perdidos, pared del fondo f61,84, bote f75,42) deja dos botes gemelos a 1 f (f39,04 y
    f40,11) que compensan la pared mal situada. Con la reparación de gemelos salen los 3 eventos
    reales y ninguno de más; sin ella (`twin_repair_frames=0`, «antes») sobra un bote."""
    s = shots(20, seed=1, noise_px=3.0, drop=0.25)[4]
    got = track_ball(s.t, s.uv, calib).events
    desc = [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    assert _match_all(got, s.events) == [], desc
    assert len(got) == len(s.events), desc
    off = track_ball(s.t, s.uv, calib, params=EventParams(twin_repair_frames=0)).events
    assert len(off) > len(s.events), [(p.kind, p.wall, round(p.t * FPS, 2)) for p in off]


def test_t213_twin_bounces_nominal_seed3(calib):
    """SC2 (T-213): golpe 17 de la semilla 3 sin ruido extra: gemelos 40,93/42,07 alrededor del bote
    41,47. Con la reparación, 4/4 acertados y ninguno de más. Aquí NO se afirma el «antes»: sin la
    reparación la búsqueda de este golpe está al filo (una perturbación de 1e-14 px de la entrada cambia
    el resultado de 5 a 4 eventos, medido; en CI de otra CPU salió 4), así que el control vive en
    `test_t213_twin_controls_are_robust`."""
    s = shots(20, seed=3)[17]
    got = track_ball(s.t, s.uv, calib).events
    desc = [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    assert _match_all(got, s.events) == [], desc
    assert len(got) == len(s.events), desc


@pytest.mark.parametrize("seed,kw,idx", [
    (0, {"noise_px": 3.0}, 18),                # sin reparación: gemelos 44,4/44,9 (+1 evento)
    (4, {"noise_px": 2.0, "drop": 0.25}, 12),       # sin reparación: 5 eventos para 3 reales
])
def test_t213_twin_controls_are_robust(calib, seed, kw, idx):
    """SC2b (T-213): casos de control elegidos por ROBUSTEZ numérica: el resultado «sin reparación»
    (defecto presente) y «con reparación» (eventos reales, ninguno de más) no cambian al perturbar la
    entrada 1e-13..1e-9 px (medido al elegirlos), así que no dependen de la CPU/BLAS del runner. Para
    que lo siga garantizando, aquí se comprueba también con perturbaciones de ese orden."""
    s = shots(20, seed=seed, **kw)[idx]
    off_prm = EventParams(twin_repair_frames=0)
    for k, eps in enumerate((0.0, 1e-13, 1e-11, 1e-9)):
        uv = s.uv + np.random.default_rng(k).normal(0, eps, s.uv.shape)
        got = track_ball(s.t, uv, calib).events
        desc = [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
        assert _match_all(got, s.events) == [] and len(got) == len(s.events), (eps, desc)
        off = track_ball(s.t, uv, calib, params=off_prm).events
        assert len(off) > len(s.events), (eps, [(p.kind, p.wall, round(p.t * FPS, 2)) for p in off])


# eventos de «antes» (main en 0bb6fea) copiados de una ejecución en ese commit
_T213_BEFORE_SHOTS5 = [
    [('bounce', None, 33.161, (8.6926, 7.5825)), ('wall', 'right', 39.0592, (10.0, 6.595)),
     ('bounce', None, 59.919, (6.7564, 3.1027))],
    [('bounce', None, 13.1273, (1.1716, 11.9008)), ('wall', 'left', 15.7162, (-0.0, 12.6235)),
     ('wall', 'back_far', 42.1427, (8.4332, 20.0)), ('wall', 'right', 47.0525, (10.0, 19.1644)),
     ('bounce', None, 47.3025, (9.9458, 19.1218))],
    [('bounce', None, 46.4878, (5.7775, 12.302)), ('bounce', None, 87.6659, (8.1288, 15.2506))],
    [('bounce', None, 20.766, (6.348, 7.924)), ('wall', 'right', 42.1803, (10.0, 3.4569)),
     ('bounce', None, 45.3516, (9.6134, 2.7953))],
    [('bounce', None, 40.5682, (4.5517, 16.9564)), ('wall', 'back_far', 54.4139, (3.3548, 20.0)),
     ('bounce', None, 76.224, (1.4695, 16.7238))],
]
_T213_BEFORE_SEED1 = [
    ('bounce', None, 39.0358, (5.216, 14.2529)), ('bounce', None, 40.1051, (5.1207, 14.5515)),
    ('wall', 'back_far', 59.618, (3.3811, 20.0)), ('bounce', None, 75.6907, (1.9482, 17.4013)),
]


def test_t213_repair_disabled_reproduces_before(calib):
    """SC6 (T-213): con `twin_repair_frames=0` los eventos son exactamente los de «antes»."""
    prm = EventParams(twin_repair_frames=0)
    for s, want in zip(shots(5, seed=0), _T213_BEFORE_SHOTS5):
        assert _sig(track_ball(s.t, s.uv, calib, params=prm).events) == want
    s = shots(20, seed=1, noise_px=3.0, drop=0.25)[4]
    assert _sig(track_ball(s.t, s.uv, calib, params=prm).events) == _T213_BEFORE_SEED1


# ------------------------------------------------------------------ T-212: memoria de costes exacta
def _exact_events(events):
    """Firma exacta (sin redondear) de los eventos de un golpe."""
    return [(e.kind, e.frame_idx, e.wall, e.t, e.court_xy) for e in events]


# (semilla, opciones del golpe, índices): golpes donde se ejecuta la 2.ª pasada de pares (los tres
# `run_strategy` con `_pairs_enabled`) y, los de `outliers=3`, también la resegmentación (2
# `_segment_obs`). Medido contando llamadas (docs/progress/T-212.md).
_T212_SHOTS = [
    (3, {"noise_px": 2.0, "drop": 0.2}, [15]),  # 2.ª pasada de pares con pérdidas
    (7, {"outliers": 3}, [4]),  # 2.ª pasada + resegmentación (dos tandas de pares)
    (3, {"noise_px": 2.0, "drop": 0.2, "friction": (0.7, 0.9)}, [11]),  # rozamiento: pares y reseg.
]


@pytest.mark.parametrize("seed,kw,idx", _T212_SHOTS)
def test_t212_cost_memo_does_not_change_events(calib, seed, kw, idx):
    """SC4 (T-212): la memoria de costes es exacta. Los eventos (kind, fotograma, pared, t y posición
    SIN redondear) son idénticos con la memoria por defecto, sin memoria (`cost_memo_max=0`; la
    equivalencia de `_fit_cost` con `fit_chain` + `contact_valid` la cubre SC5 y la de eventos con la
    partida, SC3) y con un tope de 50 entradas (fuerza muchos vaciados)."""
    S = shots(max(idx) + 1, seed=seed, **kw)
    for i in idx:
        s = S[i]
        ref = _exact_events(track_ball(s.t, s.uv, calib, params=EventParams(cost_memo_max=0)).events)
        assert ref  # el golpe tiene eventos: la comparación no es vacía
        for cap in (EventParams().cost_memo_max, 50):
            got = _exact_events(track_ball(s.t, s.uv, calib, params=EventParams(cost_memo_max=cap)).events)
            assert got == ref, (seed, kw, i, cap)


def test_t212_fit_cost_matches_fit_chain_and_contact_valid(cam, calib):
    """SC5 (T-212): `_fit_cost` da exactamente (`==`) el mismo `ok` y `rss` que `fit_chain` seguido de
    `all(contact_valid)`, con cadenas de `simulate_ball`: contactos verdaderos, desplazados, en planos
    erróneos y aleatorios; y con parámetros que fuerzan cada rama de `contact_valid` (signo de la
    normal, `min_dv`, márgenes del plano, altura de pared)."""
    pc = calib.camera()
    P = np.ascontiguousarray(pc.P)
    base = EventParams()
    variants = [
        base,
        EventParams(min_dv=9.0),  # rama del salto de velocidad mínimo
        EventParams(plane_margin=-1.5),  # rama de los límites x/y del plano
        EventParams(max_wall_height=0.3),  # rama de la altura de pared
    ]
    rng = np.random.default_rng(5)
    names = [n for n in PLANES]
    n_ok = n_bad = 0
    bad_by_variant = [0] * len(variants)
    for s in shots(6, seed=3):
        m = ~np.isnan(s.uv[:, 0])
        tv, uv = s.t[m], s.uv[m]
        true = [Contact(e.t, e.wall or "floor") for e in s.events]
        chains = [true, [Contact(c.t + 0.4 / FPS, c.plane) for c in true],
                  [Contact(c.t, str(rng.choice(names))) for c in true],
                  [Contact(c.t, c.plane, 0.8) for c in true]]
        chains += list(_random_chains(rng, tv, 20))
        for contacts in chains:
            if any(c.t <= tv[0] or c.t >= tv[-1] for c in contacts):
                continue
            for vi, prm in enumerate(variants):
                fit = fit_chain(pc, tv, uv, contacts, prm.reweight_iters, P=P)
                want_ok = fit.ok and all(contact_valid(c, prm) for c in fit.contacts)
                want_rss = fit.rss if want_ok else np.inf
                ok, rss = _fit_cost(P, tv, uv, contacts, prm)
                assert (ok, rss) == (want_ok, want_rss)
                n_ok += ok
                n_bad += not ok
                bad_by_variant[vi] += not ok
    assert n_ok > 100 and n_bad > 100  # casos válidos e inválidos
    assert all(b > 0 for b in bad_by_variant[1:])  # cada variante invalida alguna cadena


# ------------------------------------------------------------------ T-223: ráfaga en posición fija (burst_static)
def _burst_fixed_case(cam, seed, start, length, kind, shift=(20.0, -15.0), offset=-12.0):
    """Caso de `_burst_case` (60 f, 1 px, 10 % de pérdidas con `seed`) con una ráfaga de otro tipo que el
    desplazado (como `_series` de `ball_events_burst_eval`, mismo orden de la RNG): `static` (L fotogramas valen la
    proyección de f`start` + `shift` + ruido), `neigh` (pelota de la pista vecina, `offset` m en x) o `mirror`
    (reflejo en el cristal del fondo). Fuera de imagen = NaN."""
    t, xyz, events = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    keep = t <= events[-1].t + 0.4
    t, xyz = t[keep], xyz[keep]
    events = [e for e in events if e.t <= t[-1]]
    rng = np.random.default_rng(seed)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < 0.10] = np.nan
    if kind == "static":
        val = np.tile(cam.project(xyz)[start] + np.asarray(shift), (length, 1))
    elif kind == "neigh":
        _, xyz_n, _ = simulate_ball([5 + offset, 6, 1], [1, 10, 4], 2.0, fps=FPS)
        val = cam.project(xyz_n[: len(t)][start : start + length])
    else:
        val = cam.project((xyz * np.array([1.0, -1.0, 1.0]) + np.array([0.0, 40.0, 0.0]))[start : start + length])
    val = val + rng.normal(0, 1.0, (length, 2))
    out = ~((val[:, 0] >= 0) & (val[:, 0] < cam.width) & (val[:, 1] >= 0) & (val[:, 1] < cam.height))
    val[out] = np.nan
    uv[start : start + length] = val
    return t, uv, events


_OFF = EventParams(burst_static=False)


def _hits_extra(got, events):
    """(aciertos, de más) con la métrica de `ball_events_burst_eval`: real con predicho del mismo tipo a ±2 f."""
    h = len(events) - len(_match_all(got, events))
    return h, len(got) - h


def test_t223_static_burst_of_seven_is_nulled_exactly(cam, calib):
    """T1: ráfaga `static` de 7 f desde f12 (semilla 0): caja exacta (11, 18], 3 de 3 y ninguno de más. Con
    `burst_static=False` (main) no hay caja y salen 7 eventos predichos con 2 aciertos y 5 de más (medido)."""
    t, uv, events = _burst_fixed_case(cam, 0, 12, 7, "static")
    assert _find_bursts(t, uv, EventParams()) == [(11, 18)]
    got = track_ball(t, uv, calib).events
    assert _hits_extra(got, events) == (3, 0), [(p.kind, p.wall, round(p.t * FPS, 2)) for p in got]
    assert _find_bursts(t, uv, _OFF) == []
    off = track_ball(t, uv, calib, params=_OFF).events
    # sólo lo estable entre plataformas: el reparto exacto aciertos/de más de la búsqueda global no es portable
    assert _hits_extra(off, events)[1] >= 3, [(p.kind, p.wall, round(p.t * FPS, 2)) for p in off]


def test_t223_static_burst_of_three_with_min_side_valid_observations(cam, calib):
    """T2: `static` L=3 desde f12, semilla 3 (en 0–11 «antes» falla: 0 de 3 y 5 de más; medido). La caja (11, 14]
    sólo tiene 3 observaciones válidas dentro: con un mínimo de 4 no habría H1s y vuelve el fallo."""
    t, uv, events = _burst_fixed_case(cam, 3, 12, 3, "static")
    assert int((~np.isnan(uv[12:15, 0])).sum()) == 3
    assert _find_bursts(t, uv, EventParams()) == [(11, 14)]
    assert _hits_extra(track_ball(t, uv, calib).events, events) == (3, 0)
    # sin burst_static (main) el caso queda mal resuelto: salen eventos de más. El reparto exacto de aciertos
    # (0 de 3 en local, 3 de 3 en CI) depende de empates de la búsqueda global en coma flotante: sólo se fija
    # lo que no depende de la plataforma, que es el fallo (eventos de más) que burst_static corrige.
    assert _hits_extra(track_ball(t, uv, calib, params=_OFF).events, events)[1] >= 3


def test_t223_negative_control_hit57_quiet_ball_is_not_a_static_box(cam, calib):
    """T3: HIGH-1 i=57 (`random_shot(default_rng([57, 9]), outliers=3)`): sin caja nueva y 4 de 4 sin ninguno de más.
    Con el pico libre `A0` (fd95113, `burst_edge=False`) salía la caja (44, 52] y 2 de 4 con 3 de más."""
    s = random_shot(np.random.default_rng([57, 9]), cam, 1.0, 0.1, outliers=3)

    def boxes(prm):
        uv = remove_outliers(s.uv)
        return [b for r in split_runs(uv, prm.split_gap_frames) for b in _find_bursts(s.t[r], uv[r], prm)]

    assert boxes(EventParams()) == boxes(_OFF)
    assert not any(40 <= b <= 56 for _, b in boxes(EventParams()))
    assert _hits_extra(track_ball(s.t, s.uv, calib).events, s.events) == (4, 0)


def _static_stats(t, uv, a, b, prm):
    """Modelo H1s recalculado aparte con `lstsq`: polinomio cúbico ajustado SÓLO fuera de la caja y constante `c` (la
    media) dentro. Devuelve (rss, Δs, residuo dentro, residuo fuera)."""
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    inbox, w = be._burst_window(t, idx, a, b, prm)
    tt = (t[w] - t[w].mean()) / float(np.median(np.diff(t)))
    box = np.isin(w, inbox)
    B = np.stack([tt**d for d in range(prm.burst_poly_deg + 1)], 1)
    Y = uv[w]
    fit = B @ np.linalg.lstsq(B[~box], Y[~box], rcond=None)[0]
    c = Y[box].mean(0)
    rin = np.linalg.norm(Y[box] - c, axis=1)
    rext = np.linalg.norm(Y[~box] - fit[~box], axis=1)
    delta = float(np.median(np.linalg.norm(c - fit[box], axis=1)))
    return float((rin**2).sum() + (rext**2).sum()), delta, float(rin.max()), float(rext.max())


def _score_pair(t, uv, a, b, sigma, prm=None):
    prm = prm or EventParams()
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    dt = float(np.median(np.diff(t)))
    return (be._burst_score(t, uv, idx, a, b, dt, prm, sigma),
            be._burst_score(t, uv, idx, a, b, dt, dataclasses.replace(prm, burst_static=False), sigma))


def _same_scalars(x, y):
    return all(x[i] == y[i] for i in (0, 1, 2, 6))


def test_t223_h1s_is_adopted_only_with_all_four_conditions(cam):
    """T4: `_burst_score` directo con σ fijo sobre la ráfaga `static` de 7 f (caja (11, 18]). Sin perturbar se adopta
    H1s con SUS cuatro campos (rss, Δs, residuo dentro y score del mismo modelo). Cada condición, rota sola
    (con las otras tres cumplidas y comprobadas aparte), devuelve H1 exacto: residuo exterior (una observación
    exterior no contigua a la caja), Δs y residuo interior."""
    t, uv0, _ = _burst_fixed_case(cam, 0, 12, 7, "static")
    prm, sig = EventParams(), 1.4
    lim, kd = prm.burst_inner_k * sig, prm.burst_k * sig
    on, off = _score_pair(t, uv0, 11, 18, sig)
    rss_s, delta_s, rin_s, rext_s = _static_stats(t, uv0, 11, 18, prm)
    assert rss_s < off[6] and delta_s >= kd and rin_s <= lim and rext_s <= lim
    assert on[6] == pytest.approx(rss_s, rel=1e-6) and on[1] == pytest.approx(delta_s, rel=1e-6)
    assert on[2] == pytest.approx(rin_s, rel=1e-6)
    assert on[0] == pytest.approx((off[0] * sig**2 + off[6] - rss_s) / sig**2, rel=1e-6)  # mismo r0 de H0
    assert not _same_scalars(on, off)
    # residuo exterior: una observación exterior (f9, no contigua a la caja) desplazada 8 px
    uv = uv0.copy()
    uv[9] += [8.0, 0.0]
    rss_s, delta_s, rin_s, rext_s = _static_stats(t, uv, 11, 18, prm)
    on, off = _score_pair(t, uv, 11, 18, sig)
    assert rss_s < off[6] and delta_s >= kd and rin_s <= lim and rext_s > lim
    assert _same_scalars(on, off)
    # Δs pequeño: σ alto (6σ = 21 px > Δs = 19,3 px) con las otras tres cumplidas
    on, off = _score_pair(t, uv0, 11, 18, 3.5)
    rss_s, delta_s, rin_s, rext_s = _static_stats(t, uv0, 11, 18, prm)
    assert rss_s < off[6] and delta_s < prm.burst_k * 3.5 and rin_s <= prm.burst_inner_k * 3.5
    assert rext_s <= prm.burst_inner_k * 3.5
    assert _same_scalars(on, off)
    # residuo interior: una observación de la caja (f13) desplazada 12 px
    uv = uv0.copy()
    uv[13] += [12.0, 0.0]
    rss_s, delta_s, rin_s, rext_s = _static_stats(t, uv, 11, 18, prm)
    on, off = _score_pair(t, uv, 11, 18, sig)
    assert rss_s < off[6] and delta_s >= kd and rext_s <= lim and rin_s > lim
    assert _same_scalars(on, off)
    # RSS: ráfaga DESPLAZADA (la pelota se mueve dentro de la caja; H1 la explica mejor que una posición fija) con σ
    # alto para que Δs y los residuos pasen: H1s no gana en RSS y se devuelve H1
    t, uv, _ = _burst_case(cam, 6, 12, 7)
    prm = EventParams(burst_k=4.0, burst_inner_k=6.0)
    on, off = _score_pair(t, uv, 11, 18, 3.0, prm)
    rss_s, delta_s, rin_s, rext_s = _static_stats(t, uv, 11, 18, prm)
    assert delta_s >= prm.burst_k * 3.0 and rin_s <= prm.burst_inner_k * 3.0 and rext_s <= prm.burst_inner_k * 3.0
    assert rss_s >= off[6]
    assert _same_scalars(on, off)


# ráfaga desplazada de T-211 en `main` (sin `burst_static`): sólo estructura discreta (tipo, pared, fotograma)
_T223_MAIN_BURST_CASE = [("bounce", None, 25), ("wall", "back_far", 37), ("bounce", None, 50)]


def test_t223_burst_static_false_reproduces_main(cam, calib, monkeypatch):
    """T5 (e): `burst_static=False` es `main`. Sin huella de bits (no es portable: la búsqueda global da otro
    resultado en otra plataforma/versión de numpy). Se comprueba en el mismo proceso: (1) en `shots(20, seed=4)`,
    cuando H1s no se adopta en ninguna caja, activar `burst_static` no cambia NI UN campo de los eventos (y con
    `False` la rama nueva no se evalúa nunca, ver T6); (2) la ráfaga desplazada de T-211 conserva su estructura."""
    adopted = []
    orig = be._burst_score

    def spy(t_, uv_, idx, a, b, dt, prm_, sigma):
        r = orig(t_, uv_, idx, a, b, dt, prm_, sigma)
        if r is not None and prm_.burst_static:
            r0 = orig(t_, uv_, idx, a, b, dt, dataclasses.replace(prm_, burst_static=False), sigma)
            adopted.append(r[6] != r0[6])
        return r

    monkeypatch.setattr(be, "_burst_score", spy)
    n_same = 0
    for s in shots(20, seed=4):
        adopted.clear()
        on = _sig(track_ball(s.t, s.uv, calib).events)
        if not any(adopted):
            assert on == _sig(track_ball(s.t, s.uv, calib, params=_OFF).events)
            n_same += 1
    assert n_same >= 10
    t, uv, _ = _burst_case(cam, 6, 12, 7)
    got = track_ball(t, uv, calib, params=_OFF).events
    assert len(got) == len(_T223_MAIN_BURST_CASE)
    for e, (kind, wall, f) in zip(got, _T223_MAIN_BURST_CASE, strict=True):
        assert (e.kind, e.wall) == (kind, wall) and abs(e.frame_idx - f) <= 1, (e.kind, e.wall, e.frame_idx)
    t, uv, _ = _burst_fixed_case(cam, 0, 12, 7, "static")
    assert _find_bursts(t, uv, _OFF) == []


def test_t223_new_branch_is_not_executed_when_off(cam, monkeypatch):
    """T6 (e): `_batch_lsq` se llama 3 veces por `_burst_score` con `burst_static=False` y 4 con `True` (la de H1s);
    con menos de `min_side` válidas dentro de la caja (aquí 2) no hay H1s ni con `True`."""
    t, uv, _ = _burst_fixed_case(cam, 0, 12, 7, "static")
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    dt = float(np.median(np.diff(t)))
    calls = []
    orig = be._batch_lsq
    monkeypatch.setattr(be, "_batch_lsq", lambda A, Y: calls.append(A.shape) or orig(A, Y))

    def n_calls(prm, a, b):
        calls.clear()
        assert be._burst_score(t, uv, idx, a, b, dt, prm, 1.4) is not None
        return len(calls)

    assert n_calls(_OFF, 11, 18) == 3 and n_calls(EventParams(), 11, 18) == 4
    assert int((~np.isnan(uv[12:14, 0])).sum()) == 2
    assert n_calls(EventParams(), 11, 13) == 3


def _static_flags(t, uv, prm, monkeypatch):
    """Espía de `_burst_score`: (a, b, ¿ganó H1s?) de cada caja evaluada, y las cajas devueltas. Gana H1s si el rss
    devuelto difiere del que da el mismo modelo con `burst_static=False`."""
    seen = []
    orig = be._burst_score

    def spy(t_, uv_, idx, a, b, dt, prm_, sigma):
        r = orig(t_, uv_, idx, a, b, dt, prm_, sigma)
        if r is not None:
            r0 = orig(t_, uv_, idx, a, b, dt, dataclasses.replace(prm_, burst_static=False), sigma)
            seen.append((a, b, r[6] != r0[6], int((idx > b).sum()), int((idx <= a).sum())))
        return r

    monkeypatch.setattr(be, "_burst_score", spy)
    return seen, _find_bursts(t, uv, prm)


@pytest.mark.parametrize("start", [0, 1, 2])
@pytest.mark.parametrize("end", [False, True])
def test_t223_static_boxes_never_touch_the_first_or_last_frame(cam, monkeypatch, start, end):
    """T7 (f): NaN en los 2 primeros y 2 últimos fotogramas y una ráfaga `static` de 5 f pegada a cada borde (f0, f1,
    f2 y el espejo): ninguna caja evaluada con H1s (incluidos los desplazamientos ±1) cubre el primer ni el último
    fotograma y siempre hay `min_side` válidas a cada lado. No es vacuo: la ráfaga interior de T1 sí gana con H1s."""
    prm = EventParams()
    t, uv, _ = _burst_fixed_case(cam, 0, 12, 7, "static")
    seen, boxes = _static_flags(t, uv, prm, monkeypatch)
    assert boxes == [(11, 18)] and any(st for _, _, st, _, _ in seen)
    seen.clear()
    t, uv, _ = _burst_fixed_case(cam, 0, 12, 7, "static")
    n = len(t)
    s0 = n - 5 - start if end else start
    if end:  # el espejo: la ráfaga acaba a `start` fotogramas del último
        uv[s0 : s0 + 5] = uv[s0] + np.random.default_rng(1).normal(0, 1.0, (5, 2)) + [20.0, -15.0]
    else:
        uv[s0 : s0 + 5] = uv[min(s0 + 5, n - 1)] + np.random.default_rng(1).normal(0, 1.0, (5, 2)) + [20.0, -15.0]
    uv[:2] = np.nan
    uv[-2:] = np.nan
    seen, boxes = _static_flags(t, uv, prm, monkeypatch)
    stat = [(a, b, l, r) for a, b, st, r, l in seen if st]
    assert all(a >= 0 and b <= n - 2 and l >= prm.min_side and r >= prm.min_side for a, b, l, r in stat), stat
    assert all(a >= 0 and b <= n - 2 for a, b in boxes), boxes


def test_t223_regressions_neighbour_mirror_and_cap(cam, calib):
    """T8: casos que cayeron con el pico libre. `neigh` −12 L=3 en f24 (semilla 0): 3 de 3 y sin la caja (18, 23];
    `neigh` +12 A L=7 (semilla 6) y `mirror` A L=7 (semilla 10): ninguna caja nueva respecto a `burst_static=False`;
    con `burst_max_frac=0.05` la ráfaga estática de T1 no se anula."""
    t, uv, events = _burst_fixed_case(cam, 0, 24, 3, "neigh")
    assert (18, 23) not in _find_bursts(t, uv, EventParams())
    assert _hits_extra(track_ball(t, uv, calib).events, events)[0] == 3
    for seed, kind, offset in [(6, "neigh", 12.0), (10, "mirror", -12.0)]:
        t, uv, _ = _burst_fixed_case(cam, seed, 12, 7, kind, offset=offset)
        assert _find_bursts(t, uv, EventParams()) == _find_bursts(t, uv, _OFF), (seed, kind)
    t, uv, _ = _burst_fixed_case(cam, 0, 12, 7, "static")
    assert _find_bursts(t, uv, EventParams(burst_max_frac=0.05)) == []


# ------------------------------------------------------------------ T-230: control negativo del suelo en tramos cortos


def _t230_match(got, events) -> int:
    """Aciertos uno a uno (mismo tipo y pared, |dt|·30 <= 2), como `match_events` del banco de experimentos."""
    used: set[int] = set()
    n = 0
    for e in events:
        k = "bounce" if e.kind == "bounce" else "wall"
        c = [(abs(p.t - e.t) * FPS, j) for j, p in enumerate(got)
             if j not in used and p.kind == k and abs(p.t - e.t) * FPS <= 2.0 and (k == "bounce" or p.wall == e.wall)]
        if c:
            used.add(min(c)[1])
            n += 1
    return n


def _t230_figures(run, prm, calib) -> tuple[int, int, int]:
    """(buenas anuladas, botes+paredes perdidos, eventos de más) de un tramo corto con `prm`."""
    clean = remove_outliers(run.uv)
    cut = np.zeros(len(run.t), bool)
    for r in split_runs(clean, prm.split_gap_frames):
        for a, b in _find_bursts(run.t[r], clean[r], prm):
            cut[r.start + a + 1 : r.start + b + 1] = True
    good = int((cut & (np.hypot(*(clean - run.proj).T) < 12.0)).sum())
    ev = track_ball(run.t, run.uv, calib, params=prm).events
    hits = _t230_match(ev, run.events)
    return good, len(run.events) - hits, len(ev) - hits


def test_t230_short_run_case_preconditions(cam):
    """SC3: el generador es determinista y cumple lo que dice (un tramo, 16-32 válidas, par a <= 8 f, outliers dentro)."""
    for i in (0, 59):
        r, r2 = short_run_case(i, cam), short_run_case(i, cam)
        assert r is not None and r2 is not None
        assert np.array_equal(r.uv, r2.uv, equal_nan=True) and r.pair == r2.pair and r.injected == r2.injected
        clean = remove_outliers(r.uv)
        assert len(split_runs(clean, 8)) == 1 and 16 <= r.n_valid <= 32
        assert r.n_valid == int((~np.isnan(clean[:, 0])).sum())
        assert len(set(r.injected)) == 3 and all(0 <= j < len(r.t) for j in r.injected)
        assert all(np.hypot(*(r.uv[j] - r.proj[j])) > 24.9 for j in r.injected)  # outliers a 25 px de la real
        # el par de contactos seguidos (a <= 8 f) cae dentro del recorte
        k0, k1 = r.pair
        assert k1 == k0 + 1 and len(r.events) >= 2


def test_t230_floor_no_worse_in_short_sim_runs(cam, calib):
    """SC4 (T-230, rama b): en tramos de 16-32 válidas con contactos reales seguidos y 3 outliers dentro, el suelo
    de 48 (`EventParams()`) no empeora ninguna de las tres cifras frente a `burst_cap_min_valid=0` (`main` antes
    de T-219). Alfiler de regresión (en `main` ya se cumple, no es un test que falle sin cambio de código): el
    tramo i=59 (27 válidas) tiene una caja (22, 24] que pasa por `_select_bursts` en las dos configuraciones, así
    que no es vacuo."""
    nocap = dataclasses.replace(EventParams(), burst_max_frac=0.0)
    boxes_59 = 0
    for i in (0, 59):
        run = short_run_case(i, cam)
        assert run is not None and 16 <= run.n_valid <= 32
        clean = remove_outliers(run.uv)
        if i == 59:
            boxes_59 = sum(len(_find_bursts(run.t[r], clean[r], nocap)) for r in split_runs(clean, 8))
            for prm in (EventParams(), EventParams(burst_cap_min_valid=0)):  # la caja pasa el tope en las dos
                assert sum(len(_find_bursts(run.t[r], clean[r], prm)) for r in split_runs(clean, 8)) >= 1
        floor = _t230_figures(run, EventParams(), calib)
        ref = _t230_figures(run, EventParams(burst_cap_min_valid=0), calib)
        assert all(f <= r for f, r in zip(floor, ref, strict=True)), (i, floor, ref)
    assert boxes_59 >= 1


# ------------------------------------------------------------------ T-228: guarda del cúbico (cajas falsas, σ inflado)
_T228_OFF = EventParams(burst_cubic_guard=False)


def _t228_raise(*a, **k):
    raise AssertionError("rama de la guarda del cúbico ejecutada con la guarda apagada")


def test_t228_sc2_false_boxes_of_the_cubic_are_gone():
    """SC2 (a): los tiros (semilla 28, tiro 14) y (38, 7) de `shots(20)` dan una caja falsa de 12 f con el cúbico
    de `main` (todas las observaciones de la caja son buenas: el ground truth del sim no tiene ráfaga). Con la
    guarda (`EventParams()`) no hay caja; con `burst_cubic_guard=False` salen, así que el test no es vacuo."""
    for seed, i, box in [(28, 14, (34, 46)), (38, 7, (23, 35))]:
        s = shots(20, seed=seed)[i]
        assert _bursts_of(s, EventParams()) == [], (seed, i)
        assert _bursts_of(s, _T228_OFF) == [box], (seed, i)


def test_t228_sc10_off_never_enters_the_new_branches(cam, calib, monkeypatch):
    """SC10 (1)-(3): (1) con `burst_cubic_guard=False` ni `_candidate_scores_full` (desde `_segment_run`) ni
    `_subframe_two_contacts` se llaman nunca; (2) donde ninguna caja cambia (≥ 10 tiros de `shots(20, seed=4)`)
    los eventos de `EventParams()` y de la guarda apagada coinciden campo a campo; (3) `candidate_scores` da el
    mismo `(glr, σ)` que `_candidate_scores_full[:2]`, bit a bit."""
    shs = shots(20, seed=4)
    same_boxes = []
    for s in shs:
        if _bursts_of(s, EventParams()) == _bursts_of(s, _T228_OFF):
            same_boxes.append(s)
    assert len(same_boxes) >= 10
    for s in same_boxes:
        assert _sig(track_ball(s.t, s.uv, calib).events) == _sig(track_ball(s.t, s.uv, calib, params=_T228_OFF).events)
    for s in shots(5, seed=0):
        uv = remove_outliers(s.uv)
        glr, sig = be.candidate_scores(s.t, uv, EventParams())
        glr2, sig2, loc = be._candidate_scores_full(s.t, uv, EventParams())
        assert sig == sig2 and np.array_equal(glr, glr2, equal_nan=True)
        assert loc.shape[1] == 5 and len(loc) > 0
    monkeypatch.setattr(be, "_candidate_scores_full", _t228_raise)
    monkeypatch.setattr(be, "_subframe_two_contacts", _t228_raise)
    for s in shs:
        track_ball(s.t, s.uv, calib, params=_T228_OFF)
    t, uv, _ = _burst_case(cam, 6, 12, 7)
    got = track_ball(t, uv, calib, params=_T228_OFF).events
    assert len(got) == len(_T223_MAIN_BURST_CASE)  # la ráfaga de T-211 sigue dando lo de `main`
    assert _find_bursts(t, uv, _T228_OFF) == [(11, 18)]


def test_t228_sc11_degree_two_is_untouched(cam, monkeypatch):
    """SC11: con `burst_poly_deg=2` la guarda no actúa aunque `burst_cubic_guard=True`: ni `_subframe_two_contacts` ni
    `_candidate_scores_full`. Con el cúbico sí se llama al ayudante en la ráfaga de 7 f (no es vacuo)."""
    t, uv, _ = _burst_case(cam, 6, 12, 7)
    calls = []
    orig = be._subframe_two_contacts
    monkeypatch.setattr(be, "_subframe_two_contacts", lambda *a, **k: calls.append(1) or orig(*a, **k))
    assert _find_bursts(t, uv, EventParams()) == [(11, 18)] and calls  # el cúbico llega al ayudante
    calls.clear()
    monkeypatch.setattr(be, "_subframe_two_contacts", _t228_raise)
    monkeypatch.setattr(be, "_candidate_scores_full", _t228_raise)
    assert _find_bursts(t, uv, EventParams(burst_poly_deg=2)) == _find_bursts(
        t, uv, EventParams(burst_poly_deg=2, burst_cubic_guard=False))
    assert not calls


def test_t228_sc12_inflated_sigma_hides_the_burst_in_a_short_run():
    """SC12 (f2): tiro 1 de la semilla 100 recortado a 32 f, 10 % de pérdidas y una ráfaga de 7 f a 60 px desde f13
    (el caso `trim --frames 32 --mag 60 --drop 0.1` de `ball_events_burst_power.py`). En `main` el σ global se infla
    con la propia ráfaga (el tramo es corto) y no hay caja; con la guarda se anula ≥ 80 % de la ráfaga y nada fuera."""
    L, N, mag, sd = 7, 32, 60.0, 100
    rng = np.random.default_rng(sd + 7)
    for k, s in enumerate(shots(20, seed=sd, drop=0.1)):
        if len(s.t) < N:
            continue
        st = int(rng.integers(8, N - L - 8))
        an = rng.uniform(0, 2 * np.pi)
        if k < 1:
            continue
        t, uv0 = s.t[:N], s.uv[:N]
        uv = uv0.copy()
        uv[st : st + L] += mag * np.array([np.cos(an), np.sin(an)])
        uv = remove_outliers(uv)
        valid = ~np.isnan(uv[:, 0])
        tr = np.zeros(N, bool)
        tr[st : st + L] = True
        assert st == 13

        def cut_of(prm, t=t, uv=uv):
            cut = np.zeros(N, bool)
            for r in split_runs(uv, prm.split_gap_frames):
                for a, b in _find_bursts(t[r], uv[r], prm):
                    cut[r.start + a + 1 : r.start + b + 1] = True
            return cut

        on, off = cut_of(EventParams()), cut_of(_T228_OFF)
        assert (on & tr & valid).sum() >= 0.8 * (tr & valid).sum() and (on & ~tr & valid).sum() <= 1
        assert (off & tr & valid).sum() < 0.8 * (tr & valid).sum()
        return
    raise AssertionError("no se encontró el tiro")


# ------------------------------------------------------------------ T-229: coherencia de la caja entre outliers aislados
_T229_OFF = EventParams(burst_coherence_guard=False)
# T-236 enciende la guarda por defecto; estos tests la fijan explícitamente para no depender del valor por defecto
_T229_ON = EventParams(burst_coherence_guard=True)


def _t229_raise(*a, **k):
    raise AssertionError("rama de la guarda de coherencia ejecutada con la guarda apagada")


def test_t229_sc7_false_boxes_between_isolated_outliers_are_gone():
    """SC7: en `shots(20, seed=12, outliers=3)[14]` y `shots(20, seed=13, outliers=3)[11]` la guarda del cúbico deja
    una caja falsa de 3 f de datos buenos entre dos outliers aislados ((55, 58] y (32, 35], con los outliers en el
    borde, fuera de la caja). Con la guarda activa la caja falsa no está y sí la de 1 f del propio outlier; con
    `burst_coherence_guard=False` están las dos (no es vacuo). Las listas completas no se comparan: el test sólo
    fija las cajas de interés (desde T-237 el desempate de `_peaks` es determinista, índice menor, y ya no depende de
    la plataforma, pero este test sigue sin depender del pico elegido)."""
    for seed, i, false_box, kept in [(12, 14, (55, 58), (58, 59)), (13, 11, (32, 35), (35, 36))]:
        s = shots(20, seed=seed, outliers=3)[i]
        # sin comparar la lista entera: los GLR de dos fotogramas contiguos de un outlier aislado son iguales; antes de
        # T-237 el `argsort` de `_peaks` los desempataba según la plataforma (en Linux salía además una caja (31, 32))
        assert false_box not in _bursts_of(s, _T229_ON), (seed, i)
        assert kept in _bursts_of(s, _T229_ON), (seed, i)
        assert false_box in _bursts_of(s, _T229_OFF) and kept in _bursts_of(s, _T229_OFF), (seed, i)


def test_t229_sc8_short_side_rejects_boxes_that_swallow_the_run_end(cam):
    """SC8: con 2 outliers, i=278 (caja (22, 30] en un tramo de 34 f: 19 válidas a la izquierda de `a - 1` y sólo 2, <
    `min_side`, a la derecha de `b + 1`) da `[]` con la guarda activa y la caja con `burst_coherence_guard=False`. i=469 (bote en 2,8, caja (3, 10]) no se fija: con `burst_side_gap=1`
    no se resuelve (un hueco de 2 sí, pero rechaza la ráfaga real del test de T-219)."""
    for i, box in [(278, (22, 30))]:
        run = short_run_case(i, cam, outliers=2)
        assert run is not None
        clean = remove_outliers(run.uv)
        runs = split_runs(clean, EventParams().split_gap_frames)
        assert len(runs) == 1
        r = runs[0]
        assert [b for b in _find_bursts(run.t[r], clean[r], _T229_OFF)] == [box], i
        assert _find_bursts(run.t[r], clean[r], _T229_ON) == [], i


def test_t229_sc9_off_reproduces_main_and_a_real_burst_keeps_its_box(cam, calib, monkeypatch):
    """SC9: (1) con la guarda apagada `_box_coherent` no se llama nunca (`track_ball` sobre `shots(20, seed=4)` y la
    ráfaga de 7 f no lanza); (2) donde ninguna caja cambia (≥ 10 tiros de `shots(20, seed=4)`) los eventos de
    `EventParams()` y de la guarda apagada coinciden campo a campo; (3) la ráfaga real de 7 f conserva su caja con la
    guarda, que sí llama a `_box_coherent` (no es vacuo)."""
    shs = shots(20, seed=4)
    same = [s for s in shs if _bursts_of(s, _T229_ON) == _bursts_of(s, _T229_OFF)]
    assert len(same) >= 10
    for s in same:
        assert _sig(track_ball(s.t, s.uv, calib, params=_T229_ON).events) == _sig(
            track_ball(s.t, s.uv, calib, params=_T229_OFF).events)
        assert _sig(track_ball(s.t, s.uv, calib).events) == _sig(track_ball(s.t, s.uv, calib, params=_T229_OFF).events)
    t, uv, _ = _burst_case(cam, 6, 12, 7)
    calls = []
    orig = be._box_coherent
    monkeypatch.setattr(be, "_box_coherent", lambda *a, **k: calls.append(1) or orig(*a, **k))
    assert _find_bursts(t, uv, _T229_ON) == [(11, 18)] and calls
    monkeypatch.setattr(be, "_box_coherent", _t229_raise)
    for s in shs:
        track_ball(s.t, s.uv, calib, params=_T229_OFF)
    assert _find_bursts(t, uv, _T229_OFF) == [(11, 18)]
    assert len(track_ball(t, uv, calib, params=_T229_OFF).events) == len(_T223_MAIN_BURST_CASE)


def test_t236_guard_is_on_by_default(monkeypatch):
    """SC11: T-236 enciende la guarda de coherencia por defecto (ya no empeora `neigh`/`mirror`); con
    `burst_coherence_guard=False` no se llama a `_box_coherent` (comportamiento de `main` anterior a T-229)."""
    assert EventParams().burst_coherence_guard is True
    s = shots(20, seed=13, outliers=3)[11]
    calls = []
    orig = be._box_coherent
    monkeypatch.setattr(be, "_box_coherent", lambda *a, **k: calls.append(1) or orig(*a, **k))
    default = _bursts_of(s, EventParams())
    assert calls and (32, 35) not in default
    calls.clear()
    monkeypatch.setattr(be, "_box_coherent", _t229_raise)
    assert (32, 35) in _bursts_of(s, _T229_OFF)
    assert not calls


def test_t229_burst_window_gap_excludes_the_frames_next_to_the_box():
    """`_burst_window` con `gap=(1, 2)` quita la última válida antes de la caja y las dos primeras después (hueco en
    fotogramas, no en observaciones); con `(0, 0)` es la ventana de siempre."""
    idx = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    t = np.arange(13) / 30.0
    prm = EventParams(k=3)
    inbox, w = be._burst_window(t, idx, 5, 7, prm)
    assert list(inbox) == [6, 7] and list(w) == [3, 4, 5, 6, 7, 8, 9, 10]
    inbox, w = be._burst_window(t, idx, 5, 7, prm, gap=(1, 2))
    assert list(inbox) == [6, 7] and list(w) == [2, 3, 4, 6, 7, 10, 11, 12]


def test_t229_box_coherent_without_a_possible_window_does_not_judge():
    """Casos límite de `_box_coherent`: si ni con hueco 0 hay ventana (sólo 2 válidas a la izquierda de la caja,
    `min_side` = 3), devuelve True aunque `delta` sea absurdo (con una ventana lo juzgaría incoherente)."""
    prm = EventParams()
    t = np.arange(40) / 30.0
    uv = np.stack([100.0 + 3.0 * np.arange(40), 200.0 - 2.0 * np.arange(40)], 1)
    uv[:2] = np.nan  # válidas: 2, 3 (<= a = 3) y todas las de la derecha
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    assert be._burst_window(t, idx, 3, 5, prm) is None
    assert be._burst_window(t, idx, 3, 5, prm, (1, 1)) is None
    assert be._box_coherent(t, uv, idx, 3, 5, 1 / 30.0, prm, 1.0, 1e6) is True
    # con ventana (hueco 0 en el lado corto) sí juzga: la caja de datos lineales no se separa de la trayectoria
    uv2 = np.stack([100.0 + 3.0 * np.arange(40), 200.0 - 2.0 * np.arange(40)], 1)
    idx2 = np.arange(40)
    assert be._burst_window(t, idx2, 3, 5, prm, (1, 1)) is not None
    assert be._box_coherent(t, uv2, idx2, 3, 5, 1 / 30.0, prm, 1.0, 1e6) is False


def test_t229_short_side_rule_applies_from_min_side_frames_and_counts_valid_samples(cam):
    """Borde de la regla de lado corto: caja de `b - a == min_side` (3 f, (3, 6] tras recortar 8 f al inicio de
    `_burst_case(cam, 0, 12, 3)`). Con `burst_side_gap=1` quedan 3 válidas (= `min_side`) a la izquierda y la caja
    se conserva; con 2 quedan 2 (< `min_side`) y se rechaza. Y el tramo con 2 válidas a la derecha de `b + 1`
    (cola recortada a 22 f) rechaza la caja de 7 f que con 3 válidas (23 f) se conserva. Las aserciones de la regla de
    lado corto fijan `burst_coherence_gap_max=1` (guarda de T-229); con el hueco ampliado de T-236 queda además la
    sub-caja (5, 6] de la misma ráfaga."""
    prm = EventParams()
    assert prm.min_side == 3
    t, uv, _ = _burst_case(cam, 0, 12, 3, (40.0, -30.0))
    t, uv = t[8:], uv[8:]
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    assert _find_bursts(t, uv, _T229_OFF) == [(3, 6)]
    assert int((idx <= 3 - 1).sum()) == 3 and int((idx <= 3 - 2).sum()) == 2
    assert _find_bursts(t, uv, EventParams(burst_coherence_guard=True, burst_side_gap=1)) == [(3, 6)]
    assert _find_bursts(t, uv, EventParams(burst_coherence_guard=True, burst_side_gap=2,
                                           burst_coherence_gap_max=1)) == []
    # T-236: con el hueco de coherencia ampliable (por defecto 3) la sub-caja (5, 6] de la misma ráfaga sí se conserva
    assert _find_bursts(t, uv, EventParams(burst_coherence_guard=True, burst_side_gap=2)) == [(5, 6)]
    t, uv, _ = _burst_case(cam, 0, 12, 7, (40.0, -30.0))
    for n, right, kept in [(22, 2, False), (23, 3, True)]:
        u = uv[:n]
        assert int((np.flatnonzero(~np.isnan(u[:, 0])) > 18 + 1).sum()) == right
        assert _find_bursts(t[:n], u, _T229_OFF) == [(11, 18)], n
        assert _find_bursts(t[:n], u, _T229_ON) == ([(11, 18)] if kept else []), n


# ------------------------------------------------------------------ T-237: desempate determinista de `_peaks`
def test_t237_sc1_peaks_tie_breaks_to_the_lower_index():
    """SC1 (i)/(ii): con GLR exactamente iguales `_peaks` conserva el índice menor, también con un vector largo (≥ 64,
    donde el `argsort` por defecto no es estable) y con varios empates; el resultado no depende de los valores de los
    elementos no empatados (se permutan)."""
    assert be._peaks(np.array([0.0, 20.0, 20.0, 0.0, 0.0]), 1.0, 1) == [1]
    tied = {10: 5.0, 30: 7.0, 50: 9.0}  # pares (i, i + 1) con el mismo valor
    lone = [5, 20, 40, 60, 70, 75]  # picos aislados con valores distintos entre 2 y 4
    rng = np.random.default_rng(0)
    for _ in range(20):
        score = np.zeros(80)
        for i, v in tied.items():
            score[i] = score[i + 1] = v
        score[lone] = rng.permutation(np.linspace(2.0, 4.0, len(lone)))
        assert be._peaks(score, 1.0, 1) == sorted([*tied, *lone])
    # tres iguales seguidos con nms=1: el menor y el que queda fuera de su ventana
    assert be._peaks(np.array([0.0, 9.0, 9.0, 9.0, 0.0]), 1.0, 1) == [1, 3]


def test_t237_sc1_real_tie_of_an_isolated_outlier_picks_frame_30():
    """SC1 (iii): `shots(20, seed=13, outliers=3)[11]` (el caso 30/31 de T-229): el GLR de ráfagas del tramo (mismo
    camino que `_find_bursts`) vale exactamente lo mismo en los fotogramas 30 y 31 (no es vacuo), y `_peaks` se queda
    con el 30 en todas las plataformas."""
    prm = EventParams()
    s = shots(20, seed=13, outliers=3)[11]
    uv = remove_outliers(s.uv)
    runs = split_runs(uv, prm.split_gap_frames)
    assert len(runs) == 1
    glr, _, _ = be._candidate_scores_full(s.t[runs[0]], uv[runs[0]], prm)
    assert glr[30] == glr[31] and glr[30] > prm.glr_threshold
    pk = be._peaks(glr, prm.glr_threshold, prm.burst_nms_frames)
    assert 30 in pk and 31 not in pk


def _t237_cell(drop, mag, L, seeds):
    """Una celda de `ball_events_burst_power.py power` (T-228): aciertos de `_find_bursts` sobre 80 tiros por 4 semillas.
    Mismo camino y misma regla que el script (reimplementado: los tests no importan `scripts/`)."""
    prm = EventParams()
    hit = 0
    for sd in seeds:
        rng = np.random.default_rng(sd + 7)
        for s in shots(20, seed=sd, drop=drop):
            T = len(s.t)
            if T < L + 20:
                continue
            st = int(rng.integers(8, T - L - 8))
            an = rng.uniform(0, 2 * np.pi)
            uv = s.uv.copy()
            uv[st : st + L] += mag * np.array([np.cos(an), np.sin(an)])
            uv = remove_outliers(uv)
            v = ~np.isnan(uv[:, 0])
            tr = np.zeros(T, bool)
            tr[st : st + L] = True
            cut = np.zeros(T, bool)
            for r in split_runs(uv, prm.split_gap_frames):
                for a, b in _find_bursts(s.t[r], uv[r], prm):
                    cut[r.start + a + 1 : r.start + b + 1] = True
            hit += (cut & tr & v).sum() >= 0.8 * max(1, (tr & v).sum())
    return int(hit)


# aciertos/80 de `power --drops 0.25 --mags 15 --lengths 5,7,10` con el desempate `lo` de T-237, medidos en macOS
# arm64 (numpy 2.5.5) con el script versionado sobre a805565; el CI de Linux (3.11/3.13) los comprueba (T-237 (a))
_T237_C_MACOS = {(100, 103): (28, 40, 50), (104, 107): (18, 29, 34)}
_T237_C_FLOOR = {(100, 103): (28, 40, 48), (104, 107): (17, 27, 31)}  # umbrales con margen decididos por el PO


def test_t237_sc2_power_cells_equal_the_macos_figures_on_every_platform():
    """SC2: las seis celdas de (c) (drop 0.25, mag 15, L 5/7/10; semillas 100–103 y reserva 104–107) dan exactamente
    las cifras medidas en macOS (desempate determinista) y no bajan de los umbrales con margen del PO. En Linux es la
    medición de (a) de T-237: si falla sólo allí, el mensaje trae las seis cifras obtenidas."""
    got = {k: tuple(_t237_cell(0.25, 15.0, L, range(k[0], k[1] + 1)) for L in (5, 7, 10)) for k in _T237_C_MACOS}
    msg = f"aciertos/80 L5/L7/L10 por semillas: {got} (macOS: {_T237_C_MACOS})"
    assert got == _T237_C_MACOS, msg
    for k, floor in _T237_C_FLOOR.items():
        assert all(g >= f for g, f in zip(got[k], floor, strict=True)), msg


def _t237_peaks_fingerprint(cam, n_runs):
    """Picos de `_peaks` (ráfagas con el GLR de `_find_bursts` y eventos con el de `_segment_obs`) en cada uno de los
    primeros `n_runs` tramos de `ball_events_burst_short.py` (3 outliers)."""
    prm = EventParams()
    rows, i = [], 0
    while len(rows) < n_runs:
        run = short_run_case(i, cam, outliers=3)
        i += 1
        if run is None:
            continue
        clean = remove_outliers(run.uv)
        (r,) = split_runs(clean, prm.split_gap_frames)
        glr_b, _, _ = be._candidate_scores_full(run.t[r], clean[r], prm)
        glr_e, _ = be.candidate_scores(run.t[r], clean[r], prm)
        rows.append((run.i, be._peaks(glr_b, prm.glr_threshold, prm.burst_nms_frames),
                     be._peaks(glr_e, prm.glr_threshold, prm.nms_frames)))
    return rows


_T237_PEAKS_RUNS = 200
_T237_PEAKS_BLOCK = 10
# huella por bloques de 10 tramos (sha256[:12]) medida en macOS arm64, numpy 2.5.5, sobre a805565
_T237_PEAKS_SHA = [
    "e32ee7242caf", "3683bc6fe9a3", "8a96858d00a3", "e2cb2ddef310", "54afafa90104",
    "f7a132b97f5e", "7621eff387d8", "74bc0dab17ac", "42db5aa71fad", "35531d3ed2b6",
    "52020164e441", "b03e84e02851", "8657dfa72adb", "34b98d436908", "d599e4948539",
    "e187d81355a7", "58416feeedbe", "55570e473ca3", "76f31258a0a5", "500061ba9883",
]  # fmt: skip


def test_t237_sc3_peaks_fingerprint_of_the_short_runs_is_platform_independent(cam):
    """SC3: los picos de `_peaks` (ráfagas y eventos) de los 200 tramos de (g) (`ball_events_burst_short.py`, 3
    outliers) tienen la huella medida en macOS: un `sha256` por bloque de 10 tramos. Si falla (Linux), el mensaje
    imprime el primer bloque distinto y sus picos, para localizar el tramo."""
    import hashlib

    rows = _t237_peaks_fingerprint(cam, _T237_PEAKS_RUNS)
    n = _T237_PEAKS_BLOCK
    got = [hashlib.sha256(repr(rows[k : k + n]).encode()).hexdigest()[:12] for k in range(0, len(rows), n)]
    bad = next((k for k, (g, w) in enumerate(zip(got, _T237_PEAKS_SHA, strict=False)) if g != w), None)
    assert got == _T237_PEAKS_SHA, (
        f"primer bloque distinto: {bad} (tramos {None if bad is None else bad * n}..); "
        f"picos del bloque: {None if bad is None else rows[bad * n : bad * n + n]}; huella obtenida: {got}")


# ------------------------------------------------------------------ T-236: la coherencia amplía el hueco sólo sobre outliers
def _t236_neigh_series(cam):
    """Serie `neigh` A L=3 semilla 1 de `ball_events_burst_eval.py` (pelota vecina en f12-14), reconstruida aquí con
    el mismo orden de la RNG: ruido de la serie, máscara de pérdidas, ruido del tramo."""
    t, xyz, ev = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    keep = t <= ev[-1].t + 0.4
    t, xyz, ev = t[keep], xyz[keep], [e for e in ev if e.t <= t[keep][-1]]
    _, xyz_n, _ = simulate_ball([-7, 6, 1], [1, 10, 4], 2.0, fps=FPS)
    rng = np.random.default_rng(1)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < 0.10] = np.nan
    uv[12:15] = cam.project(xyz_n[12:15]) + rng.normal(0, 1.0, (3, 2))
    return t, uv, ev


def _t236_hits(got, events):
    n = 0
    for e in events:
        k = "bounce" if e.kind == "bounce" else "wall"
        if any(p.kind == k and abs(p.t - e.t) * FPS <= 2 and (k == "bounce" or p.wall == e.wall) for p in got):
            n += 1
    return n


def test_t236_sc8_neighbour_ball_burst_keeps_its_box_with_the_widened_gap(cam, calib):
    """SC8: en `neigh` A L=3 (semilla 1) la caja (11, 12] es un trozo de la ráfaga de f12-14 (la caja de tres f no pasa
    la puerta). Con la guarda de T-229 (`burst_coherence_gap_max=1`) se rechaza porque f14 dobla el ajuste y se pierden
    los 3 eventos reales; con el hueco ampliado sobre outliers la caja está y se aciertan los 3."""
    t, uv, events = _t236_neigh_series(cam)
    assert len(events) == 3
    for prm in (EventParams(burst_coherence_guard=True), EventParams(burst_coherence_guard=False)):
        assert _find_bursts(t, uv, prm) == [(11, 12)]
        got = track_ball(t, uv, calib, params=prm).events
        assert _t236_hits(got, events) == 3 and len(got) == 3
    old = EventParams(burst_coherence_guard=True, burst_coherence_gap_max=1)
    assert _find_bursts(t, uv, old) == []
    got = track_ball(t, uv, calib, params=old).events
    assert _t236_hits(got, events) == 0 and len(got) == 3


def test_t236_sc10_wider_gap_only_over_outliers():
    """SC10: (1) caja de datos buenos (18, 22] entre dos outliers aislados (f18 y f23) con datos buenos detrás: los
    fotogramas que quitaría un hueco mayor (f17, f24) son datos buenos, así que sigue incoherente con
    `burst_coherence_gap_max=3`; (2) caja de 1 f (f20) seguida de dos outliers en la misma dirección (f21, f22, como
    `neigh`): incoherente con hueco máximo 1 y coherente con 3. La condición «sólo sobre outliers»
    (`_gap_frames_are_outliers`) NO la discriminan estas partes (la 1 da False con o sin condición) ni
    `test_t229_box_coherent_without_a_possible_window_does_not_judge` (esa caja se decide por `min_side`, no por el
    residuo): la fija `test_t236_sc10_box_with_a_clean_window_is_not_widened_over_good_frames`, con cajas falsas de
    ventana limpia que sólo la condición rechaza (`return True` o `.any()` la rompen)."""
    t = np.arange(40) / 30.0
    base = np.stack([100.0 + 3.0 * np.arange(40), 200.0 - 2.0 * np.arange(40)], 1)
    idx = np.arange(40)
    shift = np.array([40.0, -30.0])
    delta = float(np.linalg.norm(shift))
    uv = base.copy()
    uv[[18, 23]] += shift
    for gmax in (1, 3):
        prm = EventParams(burst_coherence_gap_max=gmax)
        assert be._box_coherent(t, uv, idx, 18, 22, 1 / 30.0, prm, 1.0, delta) is False, gmax
    uv = base.copy()
    uv[20:23] += shift
    assert be._box_coherent(t, uv, idx, 19, 20, 1 / 30.0, EventParams(burst_coherence_gap_max=1), 1.0, delta) is False
    assert be._box_coherent(t, uv, idx, 19, 20, 1 / 30.0, EventParams(burst_coherence_gap_max=3), 1.0, delta) is True


@pytest.mark.parametrize("seed, shot, false_box, kept", [
    (10, 6, (28, 31), [(31, 32)]),
    (16, 5, (32, 40), []),
    (17, 6, (18, 21), [(27, 28)]),
])
def test_t236_sc10_box_with_a_clean_window_is_not_widened_over_good_frames(monkeypatch, seed, shot, false_box, kept):
    """SC10 (3): fija la condición «sólo sobre outliers» (`_gap_frames_are_outliers`: residuo >= Δ/2 de TODOS los
    fotogramas que quita el hueco mayor). Son cajas falsas de `shots(20, seed, outliers=3)[shot]` con ventana limpia
    (>= `min_side` válidas a ambos lados incluso con el hueco máximo) que con el hueco ampliado saldrían coherentes
    (V2 literal, sin la condición: `_find_bursts` las deja pasar, comprobado abajo), pero el hueco quita algún
    fotograma bueno, así que `_box_coherent` es False y sólo quedan las cajas reales `kept`. Discrimina: `return True`
    acepta las tres cajas falsas y `.any()` en lugar de `.all()` acepta (32, 40) y (18, 21) (la de la semilla 10 tiene
    todos sus extra buenos)."""
    s = shots(20, seed=seed, outliers=3)[shot]
    uv = remove_outliers(s.uv)
    runs = split_runs(uv, EventParams().split_gap_frames)
    assert len(runs) == 1
    r = runs[0]
    t, u = s.t[r], uv[r]
    calls = []
    orig = be._box_coherent

    def spy(*a, **k):
        res = orig(*a, **k)
        calls.append((a, res))
        return res

    monkeypatch.setattr(be, "_box_coherent", spy)
    assert sorted(_find_bursts(t, u, EventParams())) == kept
    judged = [c for c in calls if c[0][3:5] == false_box]
    assert judged and all(res is False for _, res in judged)
    args = judged[0][0]
    idx, prm = args[2], args[6]
    a, b = false_box
    gmax = prm.burst_coherence_gap_max
    assert int((idx <= a - gmax).sum()) >= prm.min_side and int((idx > b + gmax).sum()) >= prm.min_side
    monkeypatch.setattr(be, "_gap_frames_are_outliers", lambda *a_, **k_: True)
    # T-233: la regla de continuidad es una defensa independiente que también quita estas cajas; el control sólo
    # comprueba que, sin la condición de `_gap_frames_are_outliers`, `_box_coherent` las deja pasar
    assert false_box in _find_bursts(t, u, EventParams(burst_continuity_guard=False))


# ------------------------------------------------------------------ T-233: la caja que sigue la trayectoria interpolada
# SC-T5 (no se duplica): `_burst_case(cam, 6, 12, 7)` conserva su caja (11, 18) con `EventParams()` en
# `test_t229_sc9_off_reproduces_main_and_a_real_burst_keeps_its_box` (3), y la serie `neigh` A L=3 conserva (11, 12) en
# `test_t236_sc8_neighbour_ball_burst_keeps_its_box_with_the_widened_gap`; los dos corren con la regla de T-233 puesta.
_T233_OFF = EventParams(burst_continuity_guard=False)


def _t233_raise(*a, **k):
    raise AssertionError("rama de la regla de continuidad ejecutada con la regla apagada")


def _t233_run_bursts(run, prm):
    clean = remove_outliers(run.uv)
    runs = split_runs(clean, EventParams().split_gap_frames)
    assert len(runs) == 1
    r = runs[0]
    return sorted(_find_bursts(run.t[r], clean[r], prm))


@pytest.mark.parametrize("i, outliers, box", [
    (45, 3, (6, 14)),
    (300, 3, (10, 13)),
    (469, 2, (3, 10)),
    (273, 2, (25, 28)),
])
def test_t233_sc_t1_boxes_of_good_data_between_outliers_are_not_nulled(cam, i, outliers, box):
    """SC-T1: los cuatro tramos de (g) de T-229 (i=45, i=300 con 3 outliers; i=469, i=273 con 2): la caja de datos buenos
    no aparece con `EventParams()` y sí con `burst_continuity_guard=False` (la de `main`, en índices del tramo). La regla
    interpola entre los dos lados y ve las válidas de la caja sobre la trayectoria."""
    run = short_run_case(i, cam, outliers=outliers)
    assert run is not None
    assert box in _t233_run_bursts(run, _T233_OFF), i
    assert box not in _t233_run_bursts(run, EventParams()), i


def test_t233_sc_t2_wider_gap_over_outliers_rejects_the_box_next_to_an_outlier():
    """SC-T2: `shots(20, seed=17, outliers=3)[9]` (tramo único): rechazar (56, 61] deja entrar (57, 60], con el outlier 56
    en `a - 1`. Con el hueco ampliado sólo sobre outliers (máximo 2) la regla la rechaza también; con
    `burst_continuity_gap_max=1` (sin hueco ampliado) se queda (57, 60]; con la regla apagada, la de `main` (56, 61]."""
    s = shots(20, seed=17, outliers=3)[9]
    uv = remove_outliers(s.uv)
    runs = split_runs(uv, EventParams().split_gap_frames)
    assert len(runs) == 1 and runs[0].start == 1
    r = runs[0]

    def boxes(prm):
        return sorted(_find_bursts(s.t[r], uv[r], prm))

    on = boxes(EventParams())
    assert (56, 61) not in on and (57, 60) not in on
    assert (57, 60) in boxes(EventParams(burst_continuity_gap_max=1))
    assert (56, 61) in boxes(_T233_OFF)


def _t233_power_shot(sd, k, L, prm, mag=15.0, drop=0.25):
    """Tiro `k` (índice en `shots(20, seed=sd, drop=drop)`) de `ball_events_burst_power.py power`: misma RNG
    (`default_rng(sd + 7)`, un consumo por tiro con >= L+20 f, en orden). Devuelve (anuladas de la ráfaga, válidas de la
    ráfaga, anuladas fuera de ella)."""
    rng = np.random.default_rng(sd + 7)
    for j, s in enumerate(shots(20, seed=sd, drop=drop)):
        T = len(s.t)
        if T < L + 20:
            continue
        st = int(rng.integers(8, T - L - 8))
        an = rng.uniform(0, 2 * np.pi)
        if j != k:
            continue
        uv = s.uv.copy()
        uv[st : st + L] += mag * np.array([np.cos(an), np.sin(an)])
        uv = remove_outliers(uv)
        v = ~np.isnan(uv[:, 0])
        tr = np.zeros(T, bool)
        tr[st : st + L] = True
        cut = np.zeros(T, bool)
        for r in split_runs(uv, prm.split_gap_frames):
            for a, b in _find_bursts(s.t[r], uv[r], prm):
                cut[r.start + a + 1 : r.start + b + 1] = True
        return int((cut & tr & v).sum()), int((tr & v).sum()), int((cut & ~tr & v).sum())
    raise AssertionError("no se encontró el tiro")


@pytest.mark.parametrize("sd, k, L", [(101, 18, 5), (100, 6, 10), (107, 0, 10)])
def test_t233_sc_t3_real_bursts_next_to_a_contact_keep_their_box(sd, k, L):
    """SC-T3: tres tiros de (c) (ráfaga de 15 px con 25 % de pérdidas) junto a un contacto que rompen variantes más
    simples de la regla: L5 semilla 101 tiro 18 y L10 semilla 100 tiro 6 (sólo el polinomio P los pierde) y L10 semilla
    107 tiro 0 (el hueco máximo 3 pierde la ráfaga). Con `EventParams()` la unión de cajas anula >= 80 % de la ráfaga."""
    hit, n, _ = _t233_power_shot(sd, k, L, EventParams())
    assert n > 0 and hit >= 0.8 * n, (hit, n)


def test_t233_sc_t3_a_gap_of_three_loses_the_burst_of_seed_107():
    """SC-T3 (no vacuo): con `burst_continuity_gap_max=3` el polinomio sin pico de `_gap_frames_are_outliers` ve como
    outliers los fotogramas buenos 24-26 junto a un bote y la caja (12, 23] de la ráfaga real se rechaza."""
    hit, n, _ = _t233_power_shot(107, 0, 10, EventParams(burst_continuity_gap_max=3))
    assert hit < 0.8 * n, (hit, n)


def test_t233_sc_t4_off_reproduces_main(calib, monkeypatch):
    """SC-T4: con `burst_continuity_guard=False` `_box_on_trajectory` no se llama nunca (`track_ball` sobre
    `shots(20, seed=4)` y `shots(20, seed=4, outliers=3)` no lanza); en >= 10 tiros de `seed=4, outliers=3` donde ninguna
    caja cambia los eventos con y sin la regla coinciden campo a campo; con la regla puesta sí se llama (no vacuo)."""
    shs = shots(20, seed=4, outliers=3)
    same = [s for s in shs if _bursts_of(s, EventParams()) == _bursts_of(s, _T233_OFF)]
    assert len(same) >= 10
    # T-257: cada `track_ball` (≈ 1 s) se calcula una sola vez y se reutiliza en la comparación y en las
    # comprobaciones de rama; mismas llamadas lógicas, mismas aserciones, sin los duplicados exactos de antes.
    calls = []
    orig = be._box_on_trajectory
    monkeypatch.setattr(be, "_box_on_trajectory", lambda *a, **k: calls.append(1) or orig(*a, **k))
    on = [track_ball(s.t, s.uv, calib) for s in shs]
    assert calls
    monkeypatch.setattr(be, "_box_on_trajectory", _t233_raise)
    off = [track_ball(s.t, s.uv, calib, params=_T233_OFF) for s in shs]
    same_ids = {id(s) for s in same}
    for s, o_on, o_off in zip(shs, on, off):
        if id(s) in same_ids:
            assert _sig(o_on.events) == _sig(o_off.events)
    nominal = shots(20, seed=4)
    for s in nominal:
        track_ball(s.t, s.uv, calib, params=_T233_OFF)
    for s in shs + nominal:
        track_ball(s.t, s.uv, calib, params=EventParams(burst_coherence_guard=False))
    assert EventParams().burst_continuity_guard is True and EventParams().burst_continuity_gap_max == 2
