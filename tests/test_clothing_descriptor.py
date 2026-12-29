"""T-307: descriptor de color de la ropa (`describe`, `ClothingDetector`) sobre imágenes sintéticas."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from clothing_scenarios import CALIB, CAM, Light, isolated_crops, render, scene_image
from player_scenarios import gate_side_change, mix_frames

from padel.detection.clothing import ClothingDetector, describe
from padel.sim import player_bbox
from padel.tracking.clothing import review_clothing
from padel.tracking.players import PlayerTracker
from padel.types import PLAYER_IDS, PlayerDetection
from padel.video import Frame

N_CROPS = 210
LIGHTS = {f"g{near:g}-{far:g}-{warm}": Light(near, far, warm)
          for near, far in ((0.6, 1.0), (1.0, 0.6)) for warm in ("near", "far")}


# ------------------------------------------------------------------ SC9: (e), luz distinta entre mitades


@functools.cache
def crops(light_name: str, half: str) -> np.ndarray:
    """(n, 4, 6) descriptores de `N_CROPS` imágenes de la mitad `half`; NaN donde no se pudo medir."""
    out = np.full((N_CROPS, 4, 6), np.nan)
    for k, (image, boxes) in enumerate(isolated_crops(half, LIGHTS[light_name], N_CROPS)):
        for i in range(4):
            d = describe(image, boxes, i)
            if d is not None:
                out[k, i] = d
    return out


@pytest.mark.parametrize("ref_half", ["near", "far"])
@pytest.mark.parametrize("light_name", LIGHTS)
def test_sc9_pareja_y_p3_frente_a_p4_entre_mitades(light_name, ref_half):
    reference = np.nanmean(crops(light_name, ref_half), axis=0)
    seen = crops(light_name, "far" if ref_half == "near" else "near")
    valid = np.isfinite(seen[..., 0])
    assert valid.sum(axis=0).min() >= 200  # recortes aislados por persona
    dist = np.linalg.norm(seen[:, :, None, :] - reference[None, None, :, :], axis=3)
    nearest = np.where(valid, np.argmin(np.nan_to_num(dist, nan=np.inf), axis=2), -1)
    pair_ok = [(nearest[valid[:, i], i] // 2 == i // 2).mean() for i in range(4)]
    assert min(pair_ok) >= 0.95, pair_ok
    for i in (2, 3):
        right = (dist[valid[:, i], i, i] < dist[valid[:, i], i, 5 - i]).mean()
        assert right >= 0.95, (i, right)


# ------------------------------------------------------------------ SC10: sin medida, None


def one_person(y: float = 6.0):
    image = render([("P3", (5.0, y))], Light())
    return image, [player_bbox(CAM, (5.0, y))]


def test_sc10_recorte_normal_da_seis_valores_finitos():
    image, boxes = one_person()
    d = describe(image, boxes, 0)
    assert len(d) == 6 and np.isfinite(d).all()
    assert d[2] > d[0]  # camiseta azul: respecto a la pista, más en azul que en rojo
    assert describe(image, boxes, 0) == d


@pytest.mark.parametrize("box", [
    (100.0, 100.0, 106.0, 112.0),  # demasiado pequeño
    (0.5, 200.0, 60.0, 340.0),  # cortado por la izquierda
    (600.0, 600.0, 660.0, 719.5),  # cortado por abajo
    (600.0, 0.0, 660.0, 140.0),  # cortado por arriba
    (1230.0, 200.0, 1280.0, 340.0),  # cortado por la derecha
    (float("nan"),) * 4,
])
def test_sc10_recorte_pequeno_o_cortado_es_none(box):
    image = render([], Light())
    assert describe(image, [box], 0) is None


def test_sc10_ropa_tapada_por_otra_caja_es_none():
    image, (box,) = one_person()
    x1, y1, x2, y2 = box
    other = (x1 + 0.3 * (x2 - x1), y1, x2 + 40, y2)
    assert describe(image, [box, other], 0) is None


def test_sc10_sin_suelo_libre_es_none():
    image, (box,) = one_person()
    x1, y1, x2, y2 = box
    w = x2 - x1
    feet = y1 + 0.9 * (y2 - y1)
    left = (x1 - w, feet, x1 - 0.05 * w, y2)
    right = (x2 + 0.05 * w, feet, x2 + w, y2)
    assert describe(image, [box, left, right], 0) is None
    assert describe(image, [box, left], 0) is not None  # con una franja libre basta


def test_sc10_suelo_heterogeneo_es_none():
    image, (box,) = one_person()
    image = image.copy()
    x1, y1, _, y2 = box
    image[int(y1 + 0.88 * (y2 - y1)):int(y2) + 1, :int(x1)] = 250
    assert describe(image, [box], 0) is None


# ------------------------------------------------------------------ ClothingDetector


class Fixed:
    def __init__(self, players, pixel_format: str = "rgb24"):
        self.players = players
        self.pixel_format = pixel_format

    def detect(self, frames):
        return [list(self.players) for _ in frames]


def test_detector_rellena_embedding_y_respeta_el_orden_de_canales():
    image, (box,) = one_person()
    rgb = ClothingDetector(Fixed([PlayerDetection(box, 0.9)])).detect([Frame(0, 0.0, image)])
    bgr = ClothingDetector(Fixed([PlayerDetection(box, 0.9)], "bgr24")).detect([Frame(0, 0.0, image[..., ::-1])])
    assert ClothingDetector(Fixed([], "bgr24")).pixel_format == "bgr24"
    assert rgb[0][0].embedding == bgr[0][0].embedding == list(describe(image, [box], 0))
    assert (rgb[0][0].bbox, rgb[0][0].conf) == (box, 0.9)


def test_detector_no_muta_la_entrada_ni_pisa_un_embedding():
    image, (box,) = one_person()
    det = PlayerDetection(box, 0.9)
    ClothingDetector(Fixed([det])).detect([Frame(0, 0.0, image)])
    assert det.embedding is None
    with pytest.raises(ValueError, match="embedding"):
        ClothingDetector(Fixed([PlayerDetection(box, 0.9, embedding=[1.0])])).detect([Frame(0, 0.0, image)])


def test_detector_mide_sobre_la_caja_redondeada_como_en_el_fichero():
    image, (box,) = one_person()
    fine = tuple(v + 0.0002 for v in (round(v, 3) for v in box))
    rounded = tuple(round(v, 3) for v in box)
    assert describe(image, [fine], 0) == describe(image, [rounded], 0)


# ------------------------------------------------------------------ SC11: gradiente lateral sobre (a2) renderizado


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sc11_gradiente_lateral_no_asegura_a_dos_vestidos_igual(seed):
    light = Light(near=1.0, far=0.8, lateral=0.25)
    t, truth, observed, meta = gate_side_change(seed, "a2")
    n = int(np.searchsorted(t, meta["t_last"] + 8.0))
    frames = mix_frames(CAM, t[:n], {p: v[:n] for p, v in observed.items()}, seed, 2.0)
    detector = ClothingDetector(Fixed([]))
    for k, fd in enumerate(frames):
        detector.inner.players = fd.players
        fd.players = detector.detect([Frame(k, fd.t, scene_image(observed, k, light))])[0]
    tracker = PlayerTracker(CALIB, team_fix=True)
    for fd in frames:
        tracker.update(fd)
    out, decisions = review_clothing(tracker.result(), frames, 5.0)
    assert decisions and any(d.pair for d in decisions)
    assert not any(d.mates["T1"] for d in decisions)
    # la pareja, por la persona real más cercana a cada identidad en el último segundo
    for i, pid in enumerate(PLAYER_IDS):
        xy = out.positions[pid][-30:]
        ok = np.isfinite(xy[:, 0])
        dist = [np.linalg.norm(xy[ok] - truth[q][n - 30:n][ok], axis=1).mean() for q in PLAYER_IDS]
        assert int(np.argmin(dist)) // 2 == i // 2, (seed, pid)
