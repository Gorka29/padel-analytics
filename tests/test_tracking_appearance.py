"""T-009: asociación por apariencia en el tracker, con descriptores simulados de `padel.sim`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from player_scenarios import (
    DESC_DIM,
    DESC_SIGMA,
    add_descriptors,
    desc_latent,
    detections,
    meet_and_stop,
    origin_report,
    wander,
)
from player_scenarios import times as _times

from padel.court import CourtCalibration
from padel.sim import Camera, player_bbox
from padel.types import PLAYER_IDS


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
