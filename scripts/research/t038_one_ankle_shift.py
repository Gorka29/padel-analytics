import math

import numpy as np

from padel.court import ANKLE_HEIGHT, CourtCalibration
from padel.sim import Camera, player_bbox, player_skeleton
from padel.tracking.players import _at_height, _axis_u_through, _bbox_ground


def _one_ankle_ground(calib, cam, uv, Gb):
    """Corte en y (variante DESCARTADA en la ronda de revisión de T-038, referencia de la tabla): el punto del rayo
    C→Gb con la misma coordenada y de pista que el tobillo; reserva = camino del eje vertical."""
    A = _at_height(calib, cam, [uv], ANKLE_HEIGHT)[0]
    c = np.asarray(cam.C[:2], float)
    d = np.asarray(Gb, float) - c
    with np.errstate(all="ignore"):
        t = (A[1] - c[1]) / d[1]
        if np.all(np.isfinite(d)) and np.isfinite(t) and t > 0 and abs(d[1]) >= 0.25 * float(np.linalg.norm(d)):
            return c + t * d
    return _at_height(calib, cam, [(_axis_u_through(calib, cam, Gb, uv[1]), uv[1])], ANKLE_HEIGHT)[0]


R = [(float(x), float(y)) for x in np.linspace(0, 10, 21) for y in np.linspace(0, 20, 41)]
d = Camera.default()
cams = {"default": d, "corner": Camera.corner(), "roll+": d.rotated(roll_deg=5.0), "roll-": d.rotated(roll_deg=-5.0)}


def run(name, cam, dy, yaw, vis):
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    pc = calib.camera()
    new, old = [], []
    for xy in R:
        bb = player_bbox(cam, xy, 1.8, 0.7, yaw_deg=yaw)
        if bb[3] >= cam.height - 1:
            continue
        sk = player_skeleton(xy)
        th = math.radians(yaw)
        rel = sk[:, :2] - np.array(xy)
        rot = np.c_[math.cos(th) * rel[:, 0] - math.sin(th) * rel[:, 1], math.sin(th) * rel[:, 0] + math.cos(th) * rel[:, 1]]
        sk[:, :2] = np.array(xy) + rot
        sk[vis, 1] += dy
        u, v = cam.project(sk[vis:vis + 1])[0]
        if not (0 <= u < cam.width and 0 <= v < cam.height):
            continue
        Gb = _bbox_ground(bb, calib, pc)
        n = _one_ankle_ground(calib, pc, (u, v), Gb)
        o = _at_height(calib, pc, [(_axis_u_through(calib, pc, Gb, v), v)], ANKLE_HEIGHT)[0]
        new.append(np.linalg.norm(n - xy))
        old.append(np.linalg.norm(o - xy))
    return np.mean(new) * 100, np.max(new) * 100, np.mean(old) * 100, np.max(old) * 100, len(new)


print("cam dy yaw | nuevo media/max | anterior media/max | n")
for name, cam in cams.items():
    for yaw in (0, 90):
        for dy in (0.0, 0.15, -0.15, 0.30, -0.30):
            if yaw == 90 and dy != 0.0:
                continue
            r = run(name, cam, dy, yaw, 15)
            print(f"{name:8s} {dy:+.2f} {yaw:3d} | {r[0]:6.2f} {r[1]:6.2f} | {r[2]:6.2f} {r[3]:6.2f} | {r[4]}")
