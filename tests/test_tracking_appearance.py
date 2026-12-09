"""T-009: asociación por apariencia en el tracker, con descriptores simulados de `padel.sim`."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from player_scenarios import (
    DESC_DIM,
    DESC_SIGMA,
    FPS,
    HOME,
    add_ankle_noise,
    add_descriptors,
    desc_latent,
    detections,
    meet_and_stop,
    origin_report,
    segment,
    wander,
)
from player_scenarios import times as _times
from test_tracking_players import _crossing

from padel.court import CourtCalibration
from padel.detections_io import DetectionsHeader, frame_to_dict, read_detections, write_detections
from padel.sim import Camera, player_bbox
from padel.tracking.players import PlayerTracker, track_players
from padel.types import PLAYER_IDS, TEAMS


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def oracle_track(frames) -> SimpleNamespace:
    """Salida 'perfecta': cada identidad Pi lleva el bbox de la detección de origen i."""
    n = len(frames)
    bbs = {p: np.full((n, 4), np.nan) for p in PLAYER_IDS}
    for k, fd in enumerate(frames):
        for d in fd.players:
            if d.track_id is not None and d.track_id < 4:
                bbs[PLAYER_IDS[d.track_id]][k] = d.bbox
    return SimpleNamespace(bboxes=bbs)


def test_tag_origin_matches_real_player(cam):
    """T-A6: las etiquetas de `tag_origin` casan con el jugador real (fotograma sin ruido)."""
    t = _times(2.0)
    truth = wander(t, 3)
    obs = {p: v.copy() for p, v in truth.items()}
    obs["P2"][10:20] = np.nan
    frames = detections(cam, t, obs, tag_origin=True, extra_people=[(-0.5, 5.0)])
    for k in (0, 15, 40):
        for d in frames[k].players:
            if d.track_id == 4:
                assert d.bbox == pytest.approx(player_bbox(cam, (-0.5, 5.0)))
            else:
                assert d.bbox == pytest.approx(player_bbox(cam, truth[PLAYER_IDS[d.track_id]][k]))
    assert sorted(d.track_id for d in frames[15].players) == [0, 2, 3, 4]  # P2 (índice 1) ausente
    assert all(d.track_id is None for d in detections(cam, t, truth)[0].players)  # sin opción, nada cambia


def test_origin_report_negative_control(cam):
    """T-A6: un intercambio forzado de P1/P2 cuenta en `origin` si están a > 0,5 m y sólo en
    `strict` si están a < 0,5 m."""
    t, truth = meet_and_stop(1)
    frames = detections(cam, t, truth, tag_origin=True)
    ok = origin_report(oracle_track(frames), frames, truth)
    assert ok == {"strict": 0, "origin": 0, "unassigned": 0, "ambiguous": 0}
    dist = np.linalg.norm(truth["P1"] - truth["P2"], axis=1)
    near, far = dist < 0.5, dist > 0.5
    assert near.sum() > 20 and far.sum() > 20

    def swapped(mask):
        tr = oracle_track(frames)
        tr.bboxes["P1"][mask], tr.bboxes["P2"][mask] = tr.bboxes["P2"][mask].copy(), tr.bboxes["P1"][mask].copy()
        return origin_report(tr, frames, truth)

    rep = swapped(far)
    assert rep["strict"] == rep["origin"] == 2 * far.sum()
    rep = swapped(near)
    assert rep["strict"] == 2 * near.sum() and rep["origin"] == 0
    assert rep["ambiguous"] == 0


def test_descriptor_calibration():
    """T-A7 (a): con DESC_SIGMA el descriptor suelto acierta entre 70 % y 90 % (4 jugadores)."""
    rng = np.random.default_rng(123)
    lat = np.array([desc_latent(i) for i in range(4)])
    who = rng.integers(0, 4, 20000)
    emb = lat[who] + DESC_SIGMA * rng.normal(size=(20000, DESC_DIM)) / np.sqrt(DESC_DIM)
    d = np.linalg.norm(emb[:, None, :] - lat[None], axis=2)
    acc4 = float(np.mean(d.argmin(axis=1) == who))
    mate = who < 2  # entre compañeros (P1/P2): sólo dos candidatos
    acc2 = float(np.mean(d[mate][:, :2].argmin(axis=1) == who[mate]))
    assert 0.70 <= acc4 <= 0.90, acc4
    assert acc2 > acc4


# ---------------------------------------------------------------------- escenarios fijos

# La semilla 9 de `cruce_ocluido` 2 px del barrido (rng = default_rng(109), tercer nivel de ruido):
CROSS9 = {"depth_gap": 0.5997046901632633, "cross_s": 1.7870871228108085, "occ": 6, "seed": 9}
MEET_SEED = 0  # semilla de `meet_and_stop` que falla sólo con geometría a 2 px (origin = 68)


def _cross9(cam, mode, noise=2.0):
    t, truth, k = _crossing(CROSS9["depth_gap"], CROSS9["cross_s"])
    obs = {p: v.copy() for p, v in truth.items()}
    for back in ("P2", "P4"):
        obs[back][k - CROSS9["occ"] // 2 : k + CROSS9["occ"] // 2] = np.nan
    s = CROSS9["seed"]
    frames = detections(cam, t, obs, shuffle_seed=s, tag_origin=True)
    add_descriptors(frames, mode, s, 4)
    return t, truth, add_ankle_noise(frames, noise, s)


def _meet(cam, mode, seed=MEET_SEED, noise=2.0):
    t, truth = meet_and_stop(seed)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, mode, seed, 4)
    return t, truth, add_ankle_noise(frames, noise, seed)


def _track(calib, frames, **kw):
    kw.setdefault("appearance", True)  # apagada por defecto (T-009 [~]); los tests la piden
    tr = PlayerTracker(calib, **kw)
    for fd in frames:
        tr.update(fd)
    return tr


def _origin(calib, truth, frames, **kw):
    tr = _track(calib, frames, **kw)
    return origin_report(tr.result(), frames, truth), tr


def test_a1_cross_occluded_noisy(cam, calib):
    """T-A1 (c): cruce a 0,60 m con el de detrás ocluido y 2 px: la geometría intercambia a P3/P4
    de forma persistente; con descriptores ruidosos no."""
    _, truth, frames = _cross9(cam, "ninguno")
    geo, _ = _origin(calib, truth, frames)
    assert geo["origin"] > 0 and geo["ambiguous"] == 0
    _, truth, frames = _cross9(cam, "ruidosos")
    rep, _ = _origin(calib, truth, frames)
    assert rep["origin"] == 0 and rep["ambiguous"] == 0


def test_a2_meet_and_stop(cam, calib):
    """T-A2 (d): dos compañeros coinciden y se paran 1 s: sólo geometría falla, con apariencia no."""
    _, truth, frames = _meet(cam, "ninguno")
    geo, _ = _origin(calib, truth, frames)
    assert geo["origin"] > 0
    _, truth, frames = _meet(cam, "ruidosos")
    rep, _ = _origin(calib, truth, frames)
    assert rep["origin"] == 0 and rep["ambiguous"] == 0


def test_a3_correction_alone(cam, calib):
    """T-A3: con `appearance_weight=0` (sin coste por fotograma) la corrección de intercambios
    entre compañeros resuelve sola el caso; los fotogramas anteriores al cambio conservan su etiqueta."""
    for seed in (0, 6):
        _, truth, frames = _meet(cam, "ruidosos", seed)
        rep, tr = _origin(calib, truth, frames, appearance_weight=0.0)
        assert tr.swaps, seed
        assert rep["origin"] == 0, (seed, rep)
        res = tr.result()
        for team, s, _close in tr.swaps:
            for pid in TEAMS[team]:
                i = PLAYER_IDS.index(pid)
                a, b = TEAMS[team]
                for k in range(s):
                    bb = res.bboxes[pid][k]
                    if np.isnan(bb).any() or np.linalg.norm(truth[a][k] - truth[b][k]) < 0.5:
                        continue  # a < 0,5 m las dos personas se solapan: la etiqueta no es medible
                    (hit,) = [d for d in frames[k].players if np.allclose(d.bbox, bb, atol=1e-9)]
                    assert hit.track_id == i, (seed, pid, k, s)
    # sin la corrección (episodios nunca se cierran) el mismo caso falla
    _, truth, frames = _meet(cam, "ruidosos", 0)
    rep, tr = _origin(calib, truth, frames, appearance_weight=0.0, swap_amb_m=0.0)
    assert not tr.swaps and rep["origin"] > 0


def test_a4_prototype_learns_only_when_reliable(cam, calib):
    """T-A4: un track a menos de 1 m de otro, o en un episodio abierto, no cambia `embedding` ni
    `n_emb`; uno aislado sí."""
    _, truth, frames = _meet(cam, "ruidosos", 3, noise=0.0)
    tr = PlayerTracker(calib, appearance=True)
    dist = np.linalg.norm(truth["P1"] - truth["P2"], axis=1)
    learned_alone = frozen_close = frozen_episode = 0
    for k, fd in enumerate(frames):
        before = {p: (tr.tracks[p].n_emb, tr.tracks[p].embedding.copy()) for p in tr.tracks} if tr.initialized else {}
        in_ep = {p: tr._in_episode(p) for p in tr.tracks}
        tr.update(fd)
        if not before:
            continue
        for p in ("P1", "P2"):
            same = tr.tracks[p].n_emb == before[p][0] and np.array_equal(tr.tracks[p].embedding, before[p][1])
            if dist[k] < 1.0 or in_ep[p]:
                assert same, (k, p)
                frozen_close += dist[k] < 1.0
                frozen_episode += in_ep[p]
        for p in ("P3", "P4"):  # la otra pareja está lejos entre sí y de los demás casi siempre
            d34 = float(np.linalg.norm(truth["P3"][k] - truth["P4"][k]))
            if d34 > 1.5 and not in_ep[p] and tr.tracks[p].n_emb < 30:
                learned_alone += tr.tracks[p].n_emb > before[p][0]
    assert frozen_close > 20 and frozen_episode > 0 and learned_alone > 20
    for p in PLAYER_IDS:
        assert abs(np.linalg.norm(tr.tracks[p].embedding) - 1.0) < 1e-9


def test_a5_misleading_descriptors_not_worse(cam, calib):
    """T-A5 (e): con 10 % de descriptores engañosos, `origin` no empeora la geometría."""
    for make in (lambda m: _cross9(cam, m), lambda m: _meet(cam, m)):
        _, truth, frames = make("ninguno")
        geo, _ = _origin(calib, truth, frames)
        _, truth, frames = make("enganosos")
        mis, _ = _origin(calib, truth, frames)
        assert mis["origin"] <= geo["origin"], (mis, geo)


# ---------------------------------------------------------------------- sin descriptores nada cambia


def _no_desc_streams(cam):
    t = _times(6.0)
    out = {"wander": detections(cam, t, wander(t, 1))}
    tt, truth, k = _crossing(0.5, 1.5)
    obs = {p: v.copy() for p, v in truth.items()}
    for back in ("P2", "P4"):
        obs[back][k - 3 : k + 3] = np.nan
    out["cruce"] = add_ankle_noise(detections(cam, tt, obs, shuffle_seed=9), 2.0, 9)
    t = _times(10.0)
    truth = wander(t, 2)
    truth["P1"][120:150] = np.nan
    out["publico"] = detections(cam, t, truth, extra_people=[(-0.4, 6.5)])
    t, truth = meet_and_stop(MEET_SEED)
    out["meet"] = add_ankle_noise(detections(cam, t, truth, shuffle_seed=MEET_SEED), 2.0, MEET_SEED)
    return out


def test_b1_no_descriptors_runs_nothing_new(cam, calib, monkeypatch):
    """T-B1 (b): sin descriptores no se llama ni al coste de apariencia ni a los episodios."""
    def boom(*a, **k):
        raise AssertionError("camino de apariencia ejecutado sin descriptores")

    monkeypatch.setattr(PlayerTracker, "_appearance_cost", boom)
    monkeypatch.setattr(PlayerTracker, "_update_swap_episodes", boom)
    for name, frames in _no_desc_streams(cam).items():
        tr = _track(calib, frames)
        assert tr.initialized, name
        assert all(p.embedding is None for p in tr.tracks.values())


def _same(a, b):
    assert a.side_changes == b.side_changes
    assert np.array_equal(a.times, b.times)
    for p in PLAYER_IDS:
        assert np.array_equal(a.positions[p], b.positions[p], equal_nan=True), p
        assert np.array_equal(a.bboxes[p], b.bboxes[p], equal_nan=True), p


def test_b2_descriptors_ignored_or_uninformative_are_identical(cam, calib):
    """T-B2 (b): los mismos fotogramas con descriptores y `appearance=False`, o con descriptores
    no informativos, dan exactamente la salida de los fotogramas sin descriptores."""
    for build in (lambda: _cross9(cam, "ruidosos")[2], lambda: _meet(cam, "ruidosos")[2]):
        with_desc = build()
        plain = build()
        for fd in plain:
            for d in fd.players:
                d.embedding = None
        ref = _track(calib, plain).result()
        _same(_track(calib, with_desc, appearance=False).result(), ref)
    for mode in ("no_informativos", "no_informativos_ruido"):
        for make in (lambda m: _cross9(cam, m), lambda m: _meet(cam, m)):
            ref = _track(calib, make("ninguno")[2]).result()
            _same(_track(calib, make(mode)[2]).result(), ref)


def test_default_tracker_ignores_descriptors(cam, calib):
    """T-009 [~]: la apariencia está apagada por defecto; con descriptores el tracker por defecto es el geométrico."""
    frames = _meet(cam, "ruidosos")[2]
    with_desc = track_players(calib, frames)
    for fd in frames:
        for d in fd.players:
            d.embedding = None
    _same(with_desc, track_players(calib, frames))
    assert PlayerTracker(calib).appearance is False


def test_b3_detections_jsonl_v1_without_and_with_descriptors(cam, calib, tmp_path):
    """T-B3 (b): un fichero v1 sin la clave `embedding` se lee con `embedding is None` y el tracker da
    la misma salida; con descriptores de 16 dimensiones la ida y vuelta conserva el descriptor (1e-5)
    y las identidades."""
    header = DetectionsHeader(fps=30.0, image_size=(cam.width, cam.height))
    # v1 a mano, sin `embedding` (ni `track_id`)
    t, truth = meet_and_stop(MEET_SEED)
    plain = add_ankle_noise(detections(cam, t, truth, shuffle_seed=MEET_SEED), 2.0, MEET_SEED)
    p = tmp_path / "v1.jsonl"
    lines = [json.dumps(header.to_dict())]
    for fd in plain:
        d = frame_to_dict(fd)
        for pl in d["players"]:
            del pl["embedding"]
        lines.append(json.dumps(d))
    p.write_text("\n".join(lines) + "\n")
    _, back = read_detections(p)
    assert all(pl.embedding is None for fd in back for pl in fd.players)
    ref, got = _track(calib, plain).result(), _track(calib, back).result()
    for q in PLAYER_IDS:  # el redondeo del formato (1e-3 px) mueve las posiciones < 1 mm
        assert np.allclose(ref.positions[q], got.positions[q], atol=1e-2, equal_nan=True)
        assert np.array_equal(np.isnan(ref.positions[q]), np.isnan(got.positions[q]))
    # ida y vuelta con descriptores
    _, truth, frames = _meet(cam, "ruidosos")
    write_detections(tmp_path / "d.jsonl", header, frames)
    _, back = read_detections(tmp_path / "d.jsonl")
    assert len(frames[0].players[0].embedding) == 16
    for fa, fb in zip(frames, back):
        for pa, pb in zip(fa.players, fb.players):
            assert np.allclose(pa.embedding, pb.embedding, atol=1e-5) and pa.track_id == pb.track_id
    before, _ = _origin(calib, truth, frames)
    after, _ = _origin(calib, truth, back)
    assert before == after and after["origin"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        lambda e: np.full_like(e, np.inf),
        lambda e: np.where(np.arange(len(e)) == 3, np.nan, e),
        lambda e: np.where(np.arange(len(e)) == 0, -np.inf, e),
        lambda e: e[: len(e) // 2] + 1.0,  # dimensión distinta de la del flujo
        lambda e: np.append(e, 1.0),
    ],
    ids=["inf", "nan", "menos_inf", "dim_menor", "dim_mayor"],
)
def test_c1_invalid_descriptor_is_no_descriptor(cam, calib, bad):
    """Ronda de revisión: un descriptor no finito o de otra dimensión que la del flujo equivale a
    «sin descriptor» (antes: NaN en el coste o ValueError en `linear_sum_assignment`/`@`)."""
    frames = _meet(cam, "ruidosos")[2]
    for k in range(40, len(frames), 7):  # varios fotogramas, con prototipos ya aprendidos
        for d in frames[k].players[:2]:
            d.embedding = bad(np.asarray(d.embedding, float))
    got = _track(calib, frames).result()
    for k in range(40, len(frames), 7):
        for d in frames[k].players[:2]:
            d.embedding = None  # lo mismo, pero explícitamente sin descriptor
    _same(got, _track(calib, frames).result())


def _drop_descriptors(frames, frac, seed):
    rng = np.random.default_rng((seed, 77))
    for fd in frames:
        for d in fd.players:
            if rng.random() < frac:
                d.embedding = None


def test_c3_mixed_descriptors_degrade_towards_geometry_never_below(cam, calib):
    """Ronda de revisión (hallazgo 3): con descriptores en sólo una parte de las detecciones, una sin
    descriptor tiene coste de apariencia 0. Medido (semillas 0 y 6 de `coinciden`, y el cruce 9, 2 px):
    sin el 10 % de descriptores la apariencia sigue acertando (origin 0); sin el 50 % se queda en
    lo que da la geometría o mejor. No hay política nueva: se fija lo medido."""
    for seed in (0, 6):
        _, truth, frames = _meet(cam, "ninguno", seed)
        geo, _ = _origin(calib, truth, frames)
        _, truth, frames = _meet(cam, "ruidosos", seed)
        _drop_descriptors(frames, 0.1, seed)
        assert _origin(calib, truth, frames)[0]["origin"] == 0, seed
        _, truth, frames = _meet(cam, "ruidosos", seed)
        _drop_descriptors(frames, 0.5, seed)
        assert _origin(calib, truth, frames)[0]["origin"] <= geo["origin"], seed
    _, truth, frames = _cross9(cam, "ninguno")
    geo, _ = _origin(calib, truth, frames)
    _, truth, frames = _cross9(cam, "ruidosos")
    _drop_descriptors(frames, 0.5, 9)
    assert _origin(calib, truth, frames)[0]["origin"] <= geo["origin"]


def _together_then_apart(gap):
    """Compañeros juntos (`gap` m) desde el fotograma 0, quietos 0,5 s, que se separan sin cruzarse."""
    n_hold, n_move, n_end = 15, 30, 30
    t = _times((n_hold + n_move + n_end) / FPS)
    c = np.array([5.0, 6.0])
    a0, b0 = c - [gap / 2, 0], c + [gap / 2, 0]
    a1, b1 = np.array([2.5, 6.0]), np.array([7.5, 6.0])
    truth = {
        "P1": np.vstack([np.tile(a0, (n_hold, 1)), segment(a0, a1, n_move), np.tile(a1, (n_end, 1))]),
        "P2": np.vstack([np.tile(b0, (n_hold, 1)), segment(b0, b1, n_move), np.tile(b1, (n_end, 1))]),
        "P3": np.tile(HOME["P3"], (len(t), 1)).astype(float),
        "P4": np.tile(HOME["P4"], (len(t), 1)).astype(float),
    }
    return t, truth


@pytest.mark.parametrize("mode", ["no_informativos_ruido", "ruidosos"])
@pytest.mark.parametrize("gap", [0.3, 0.6])
def test_high1_immature_prototypes_never_decide_a_swap(cam, calib, mode, gap):
    """Ronda de revisión (HIGH-1): con los compañeros juntos desde el fotograma 0 los prototipos
    nacen con n_emb = 1 y `_learn` no aprende dentro del episodio; separarse sin cruzarse no puede
    producir un intercambio (salida idéntica a la geometría) con prototipos inmaduros."""
    def frames(t, truth, seed, m):
        fs = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
        add_descriptors(fs, m, seed, 4)
        return add_ankle_noise(fs, 2.0, seed)

    for seed in range(12):
        t, truth = _together_then_apart(gap)
        geo = _track(calib, frames(t, truth, seed, "ninguno"), appearance=False)
        app = _track(calib, frames(t, truth, seed, mode))
        assert app.swaps == [], (mode, gap, seed)
        _same(geo.result(), app.result())


def test_add_descriptors_modes(cam):
    t = _times(1.0)
    frames = detections(cam, t, wander(t, 0), tag_origin=True)
    for mode in ("no_informativos", "ruidosos"):
        fs = add_descriptors(detections(cam, t, wander(t, 0), tag_origin=True), mode, 0, 4)
        embs = {tuple(d.embedding) for f in fs for d in f.players}
        assert len(embs) == (1 if mode == "no_informativos" else 4 * len(t))
    assert all(d.embedding is None for f in add_descriptors(frames, "ninguno", 0, 4) for d in f.players)
    with pytest.raises(ValueError):
        add_descriptors(detections(cam, t, wander(t, 0)), "ruidosos", 0, 4)
