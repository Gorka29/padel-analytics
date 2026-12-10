"""T-132: detecciones simuladas a partir de la GT de pose de PT100 (SC10-SC13)."""

from __future__ import annotations

import dataclasses
import gzip

import numpy as np
import pytest
from player_scenarios import times, wander
from pt100_synth import memory_clip, write_clip

from padel.bench import gt_identity as gi
from padel.bench import pt100, simdet
from padel.detections_io import write_detections
from padel.tracking.players import ground_position

POSITIONS = [(3.0, 5.0), (7.0, 7.0), (3.0, 12.0), (7.0, 14.0)]  # P1..P4 estáticos


def load(synth):
    return pt100.load_clip(synth.hom, synth.pose, "Synth_1")


def test_sc10_nivel_cero_es_la_gt_exacta_y_con_timestamp_real(tmp_path):
    xy = wander(times(4.0), seed=3)
    xy["P2"][30:50] = np.nan  # 20 fotogramas sin un jugador
    for p in xy:
        xy[p][70:75] = np.nan  # 5 fotogramas vacíos (como los huecos de M)
    s = write_clip(tmp_path, xy, extras={10: [(-1.0, 9.0)]})
    clip = load(s)
    ident = gi.link(clip, "image")
    header, frames = simdet.simulate(clip, ident, "cero")
    assert (header.fps, tuple(header.image_size)) == (30.0, (1920, 1080))
    assert [f.frame for f in frames] == list(range(clip.lo, clip.hi + 1))
    for f in frames:
        assert f.t == f.frame / pt100.FPS and f.ball is None
        gt = clip.frames.get(f.frame, [])
        assert len(f.players) == len(gt)  # sin fallos ni falsos positivos
        for det, p in zip(f.players, gt, strict=True):
            assert np.array_equal(det.bbox, p.bbox) and det.conf == simdet.DET_CONF and det.track_id is None
            assert np.array_equal(np.array(det.keypoints)[:, :2], p.kps[:, :2])
            assert [c > 0 for _, _, c in det.keypoints] == [v > 0 for v in p.kps[:, 2]]
    assert [len(f.players) for f in frames[70:75]] == [0] * 5  # los vacíos están presentes
    assert len(frames[10].players) == 5
    assert header.meta["levels"]["fuerte"]["fp_rate"] == 1.0  # los valores declarados viajan en la cabecera


@pytest.fixture(scope="module")
def big():
    clip, ident = memory_clip(POSITIONS, 25_000)  # 100 000 jugador-fotograma por nivel
    return clip, ident, {n: simdet.simulate(clip, ident, n) for n in ("medio", "fuerte")}


def _split(clip, frames):
    """(presencia (N, 4), detecciones GT por jugador, falsos positivos) separando por `keypoints`."""
    gt = clip.frames[0]
    centers = np.array([[(p.bbox[0] + p.bbox[2]) / 2, (p.bbox[1] + p.bbox[3]) / 2] for p in gt])
    present = np.zeros((len(frames), 4), bool)
    dets, fps = [], []
    for k, f in enumerate(frames):
        for d in f.players:
            if d.keypoints is None:
                fps.append(d)
                continue
            c = np.array([(d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2])
            i = int(np.argmin(np.linalg.norm(centers - c, axis=1)))
            present[k, i] = True
            dets.append((i, d))
    return present, dets, fps


def _foot_types(clip, fps):
    """Tipo de cada falso positivo por el pie proyectado con `H_pt` (convención PT100: pista x∈[0,10], y∈[0,20])."""
    foot = np.array([[(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3], 1.0] for d in fps])
    g = foot @ clip.H_pt.T
    x, y = g[:, 0] / g[:, 2], g[:, 1] / g[:, 2]
    return np.where(y < 0, "reflejo", np.where((x < 0) | (x > 10), "fuera", "dentro")), x, y


def _runs(absent):
    out, n = [], 0
    for a in absent:
        if a:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out + ([n] if n else [])


@pytest.mark.parametrize("name,rate,burst,lam,box,kp", [("medio", 0.05, 5, 0.2, 0.02, 0.01),
                                                      ("fuerte", 0.15, 15, 1.0, 0.05, 0.025)])
def test_sc11_tasas_medidas_coinciden_con_las_declaradas(big, name, rate, burst, lam, box, kp):
    clip, _, sims = big
    _, frames = sims[name]
    present, dets, fps = _split(clip, frames)
    assert present.size >= 20_000  # muestra de jugador-fotograma (SC11 pide ≥ 20 000)
    assert abs((1 - present.mean()) - rate) <= 0.01
    runs = np.concatenate([_runs(~present[:, i]) for i in range(4)])
    assert abs(runs.mean() - burst) <= 0.2 * burst
    assert abs(len(fps) / len(frames) - lam) <= 0.1 * lam
    # tipos de falso positivo: reflejo ⇔ pie por detrás de la pared de fondo (y_pt < 0 con H_pt)
    foot = np.array([[(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3], 1.0] for d in fps])
    g = foot @ clip.H_pt.T
    refl = float(np.mean(g[:, 1] / g[:, 2] < 0))
    assert abs(refl - 0.25) <= 0.05  # T-240: ¼ fuera + ¼ reflejo + ½ dentro (antes ½ fuera + ½ reflejo)
    assert abs(float(np.mean(_foot_types(clip, fps)[0] == "dentro")) - 0.5) <= 0.05
    assert all(simdet.FP_CONF[0] <= d.conf <= simdet.FP_CONF[1] for d in fps)
    # σ de la caja y de los keypoints, relativa al alto de la caja GT
    gt = clip.frames[0]
    eb, ek = [], []
    for i, d in dets:
        h = gt[i].bbox[3] - gt[i].bbox[1]
        eb.append((np.array(d.bbox) - gt[i].bbox) / h)
        vis = gt[i].kps[:, 2] > 0
        ek.append(((np.array(d.keypoints)[:, :2] - gt[i].kps[:, :2])[vis]) / h)
    assert abs(np.std(eb) - box) <= 0.1 * box
    assert abs(np.concatenate(ek).std() - kp) <= 0.1 * kp


def test_sc11_los_keypoints_no_visibles_no_se_tocan(big):
    clip, _, sims = big
    gt = clip.frames[0]
    hidden = np.flatnonzero(gt[0].kps[:, 2] == 0)
    assert hidden.size == 0 or all(
        np.array_equal(np.array(d.keypoints)[hidden, :2], gt[0].kps[hidden, :2]) for d in sims["fuerte"][1][0].players[:1])


def test_sc12_falso_positivo_de_reflejo_cae_en_40_menos_y(tmp_path):
    clip, ident = memory_clip(POSITIONS, 3000)
    _, frames = simdet.simulate(clip, ident, "fuerte")
    calib = pt100.calibration(clip, 20.0)
    cam = calib.camera()
    gt_ours = [pt100.to_ours(p.loc, 20.0) for p in clip.frames[0]]
    far = [(x, 40.0 - y) for x, y in gt_ours if y > 10]
    assert len(far) == 2
    n = near = 0
    for f in frames:
        for d in f.players:
            if d.keypoints is not None:
                continue
            xy = ground_position(d, calib, cam)
            if xy is None or xy[1] < 20.5:  # fuera de pista lateral (no reflejo)
                continue
            n += 1
            dist = min(float(np.hypot(xy[0] - rx, xy[1] - ry)) for rx, ry in far)
            near += dist <= 0.3
    assert n > 500 and near == n  # todos los reflejos caen a ≤ 0,3 m del reflejado


def test_sc10_t240_falsos_positivos_dentro_de_pista_reparto_y_conteos(big):
    """T-240 (d): ½ dentro (con 0,5 m de margen a las líneas), ¼ reflejo y ¼ fuera; `meta.fp_counts` = lo medido."""
    clip, _, sims = big
    header, frames = sims["fuerte"]
    _, _, fps = _split(clip, frames)
    assert len(frames) * 4 >= 20_000 and len(fps) > 20_000
    kind, x, y = _foot_types(clip, fps)
    for name, want in (("dentro", 0.50), ("reflejo", 0.25), ("fuera", 0.25)):
        assert abs(float(np.mean(kind == name)) - want) <= 0.05, name
    inside = kind == "dentro"
    assert x[inside].min() >= 0.5 - 0.05 and x[inside].max() <= 9.5 + 0.05
    assert y[inside].min() >= 0.5 - 0.05 and y[inside].max() <= 19.5 + 0.05
    assert pt100.inside_extent(clip, np.c_[x[inside], y[inside]]).all()
    counts = header.meta["fp_counts"]
    assert counts == {"fuera": int((kind == "fuera").sum()), "reflejo": int((kind == "reflejo").sum()),
                      "dentro": int(inside.sum())}


def test_sc11_t240_nivel_cero_da_los_mismos_bytes_que_t132(tmp_path):
    """El nivel `cero` no tiene FP: las detecciones (salvo `meta`) son byte a byte las de T-132 (sha256 medido con el
    código de T-132 sobre este mismo clip en memoria)."""
    import hashlib
    clip, ident = memory_clip(POSITIONS, 400)
    h, fr = simdet.simulate(clip, ident, "cero")
    p = tmp_path / "c.jsonl.gz"
    write_detections(p, h, fr)
    with gzip.open(p, "rb") as fh:
        body = b"\n".join(fh.read().split(b"\n")[1:])
    assert hashlib.sha256(body).hexdigest() == "df154a8b77d90e91894b7a293377a3c0903cb3d93e90871141d377ec8fbdf758"
    assert h.meta["fp_counts"] == {"fuera": 0, "reflejo": 0, "dentro": 0}


def test_sc13_misma_semilla_mismos_bytes_y_otra_semilla_distintos(tmp_path):
    clip, ident = memory_clip(POSITIONS, 400)

    def dump(seed, name, level="fuerte"):
        h, fr = simdet.simulate(clip, ident, level, seed)
        p = tmp_path / f"{name}.jsonl.gz"
        write_detections(p, h, fr)
        return gzip.open(p, "rb").read()

    a, b, c = dump(simdet.SEED, "a"), dump(simdet.SEED, "b"), dump(7, "c")
    assert a == b and a != c
    assert dump(simdet.SEED, "d", "medio") != a  # el nivel también cambia el flujo


def test_mismo_numero_de_variables_aleatorias_por_fotograma():
    """Cambiar la tasa de fallo no desplaza el ruido del resto del flujo: una detección que sobrevive en las dos
    simulaciones es idéntica."""
    clip, ident = memory_clip(POSITIONS, 500)
    base = simdet.LEVELS["medio"]
    _, a = simdet.simulate(clip, ident, base)
    _, b = simdet.simulate(clip, ident, dataclasses.replace(base, miss_rate=0.10))
    same = n = 0
    for fa, fb in zip(a, b, strict=True):
        da = [d for d in fa.players if d.keypoints is not None]
        db = [d for d in fb.players if d.keypoints is not None]
        n += 1
        if len(da) == len(db) == 4:
            same += all(x.bbox == y.bbox for x, y in zip(da, db, strict=True))
    assert n == 500 and same > 100
