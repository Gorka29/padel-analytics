"""Auxiliar de T-121: escribe un XML con la estructura de «CVAT for video 1.1» a partir de un
escenario de `padel.sim` (S-CVAT) y la GT exacta del simulador. No es un módulo de tests.

Reproduce el formato documentado (2 decimales, `keyframe`, filas `outside="1"` tras cada forma de
evento y al cerrar las tracks, atributos dentro de cada forma). Riesgo R1 del diseño: no se ha
validado con una exportación real de CVAT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from ball_scenarios import random_shot
from player_scenarios import FPS, times, wander

from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import Camera, player_bbox
from padel.types import PLAYER_IDS, BallDetection, FrameDetections, PlayerDetection

# estados de pelota por fotograma
VISIBLE, OCCLUDED, OUT_ATTR, OUTSIDE = "visible", "occluded", "out_attr", "outside"


def _p(x: float) -> str:
    return f"{x:.2f}"


def to_cvat_xml(
    size: int,
    width: int,
    height: int,
    ball: list,  # por fotograma: None | (VISIBLE|OCCLUDED|OUT_ATTR, u, v) | (OUTSIDE,)
    players: dict[str, list],  # id -> por fotograma: None | (bbox, occluded)
    events: list[tuple[str, int, float, float]],  # (label, frame, u, v)
    name: str = "clip",
    start_frame: int = 0,
    frame_filter: str = "",
    ball_track_id: int = 0,
    extra_tracks: str = "",
) -> str:
    """XML de «CVAT for video 1.1». `None` en la pelota/jugador = fotograma con `outside="1"`."""
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>",
           "  <meta>", "    <task>", "      <id>1</id>", f"      <name>{escape(name)}</name>",
           f"      <size>{size}</size>", "      <mode>interpolation</mode>",
           f"      <start_frame>{start_frame}</start_frame>",
           f"      <stop_frame>{start_frame + size - 1}</stop_frame>",
           f"      <frame_filter>{frame_filter}</frame_filter>",
           f"      <original_size><width>{width}</width><height>{height}</height></original_size>",
           "    </task>", "  </meta>"]
    tid = ball_track_id
    out.append(f'  <track id="{tid}" label="ball" source="manual">')
    prev = None
    for k, b in enumerate(ball):
        if b is None or b[0] == OUTSIDE:
            out.append(f'    <points frame="{k}" outside="1" occluded="0" keyframe="1" points="0.00,0.00">'
                       '<attribute name="visibility">out</attribute></points>')
        else:
            st, u, v = b
            occ = "1" if st == OCCLUDED else "0"
            vis = {VISIBLE: "visible", OCCLUDED: "occluded", OUT_ATTR: "out"}[st]
            out.append(f'    <points frame="{k}" outside="0" occluded="{occ}" keyframe="{int(prev != st)}" '
                       f'points="{_p(u)},{_p(v)}"><attribute name="visibility">{vis}</attribute></points>')
        prev = None if b is None else b[0]
    out.append("  </track>")
    for n, pid in enumerate(PLAYER_IDS):
        rows = players.get(pid)
        if rows is None:
            continue
        out.append(f'  <track id="{10 + n}" label="player" source="manual">')
        for k, row in enumerate(rows):
            if row is None:
                out.append(f'    <box frame="{k}" outside="1" occluded="0" keyframe="1" xtl="0.00" ytl="0.00" '
                           f'xbr="1.00" ybr="1.00" rotation="0.0"><attribute name="id">{pid}</attribute></box>')
            else:
                (x1, y1, x2, y2), occ = row
                out.append(f'    <box frame="{k}" outside="0" occluded="{int(occ)}" keyframe="1" '
                           f'xtl="{_p(x1)}" ytl="{_p(y1)}" xbr="{_p(x2)}" ybr="{_p(y2)}" rotation="0.0">'
                           f'<attribute name="id">{pid}</attribute></box>')
        out.append("  </track>")
    for i, (label, frame, u, v) in enumerate(events):
        out.append(f'  <track id="{100 + i}" label="{label}" source="manual">')
        out.append(f'    <points frame="{frame}" outside="0" occluded="0" keyframe="1" '
                   f'points="{_p(u)},{_p(v)}"></points>')
        if frame + 1 < size:  # CVAT cierra la forma suelta con un fotograma outside
            out.append(f'    <points frame="{frame + 1}" outside="1" occluded="0" keyframe="1" '
                       f'points="{_p(u)},{_p(v)}"></points>')
        out.append("  </track>")
    out.append(extra_tracks)
    out.append("</annotations>")
    return "\n".join(out) + "\n"


@dataclass
class Scenario:
    size: int
    width: int
    height: int
    ball_states: list  # entrada del XML
    players_rows: dict[str, list]
    events: list[tuple[str, int, float, float]]  # (kind, frame, u, v)
    rallies: list[list[int]]
    gt_frames: list[FrameDetections]  # GT exacta del simulador
    sim_events: list[dict] = field(default_factory=list)
    occluded_frames: list[int] = field(default_factory=list)
    out_frames: list[int] = field(default_factory=list)
    visible_frames: list[int] = field(default_factory=list)

    def xml(self, **kw) -> str:
        pts = [(label, f, u, v) for label, f, u, v in self.events]
        for i, (a, b) in enumerate(self.rallies):
            pts.append(("point_start", a, 100.0 + i, 100.0))
            pts.append(("point_end", b, 200.0 + i, 100.0))
        return to_cvat_xml(self.size, self.width, self.height, self.ball_states, self.players_rows,
                           pts, **kw)

    def write_gt(self, directory: Path, fps: float = FPS) -> tuple[Path, Path]:
        gt, ev = directory / "sim_gt.jsonl", directory / "sim_events.json"
        write_detections(gt, DetectionsHeader(fps=fps, image_size=(self.width, self.height),
                                              meta={"rallies": self.rallies}), self.gt_frames)
        ev.write_text(json.dumps({"events": self.sim_events}))
        return gt, ev


def r2(x: float) -> float:
    return round(float(x), 2)


def build_scenario(seed: int = 7, cam: Camera | None = None) -> Scenario:
    """S-CVAT: 4 jugadores, 4 golpes encadenados en 2 rallies, oclusiones y salidas de imagen."""
    cam = cam or Camera.default()
    rng = np.random.default_rng(seed)
    shot_list = [random_shot(rng, cam, noise_px=0.0, drop=0.0) for _ in range(4)]
    gap = 35  # ≥ 1 s sin rally entre los dos rallies
    layout = []  # (inicio de cada golpe, rally)
    pos = 0
    ball_uv: dict[int, tuple[float, float]] = {}
    ball_y: dict[int, float] = {}
    events: list[tuple[str, int, float, float]] = []
    sim_events: list[dict] = []
    rallies: list[list[int]] = []
    for i, shot in enumerate(shot_list):
        uv = cam.project(shot.xyz)
        n = len(shot.t)
        for k in range(n):
            ball_uv[pos + k] = (r2(uv[k, 0]), r2(uv[k, 1]))
            ball_y[pos + k] = float(shot.xyz[k, 1])
        events.append(("hit", pos, *ball_uv[pos]))
        for e in shot.events:
            f = pos + round(e.t * FPS)
            u, v = cam.project(np.array([e.xyz]))[0]
            events.append((e.kind, f, r2(u), r2(v)))
        layout.append((pos, n))
        if i % 2 == 0:
            rally_start = pos
        else:
            rallies.append([rally_start, pos + n - 1])
            pos += n + gap
            continue
        pos += n
    size = pos - gap  # sin hueco tras el último rally
    assert size >= 6 * FPS, size
    # un `net` sintético en el cruce de la red del primer golpe
    f0, n0 = layout[0]
    ycross = [k for k in range(n0 - 1) if (ball_y[f0 + k] - 10) * (ball_y[f0 + k + 1] - 10) <= 0]
    f_net = f0 + (ycross[0] if ycross else n0 // 2)
    events.append(("net", f_net, *ball_uv[f_net]))
    assert len(events) >= 10, len(events)
    events.sort(key=lambda e: (e[1], e[0]))
    sim_events = [{"frame": f, "kind": k, "xy": None} for k, f, _, _ in events]

    # estados de la pelota: sólo hay pelota en los rallies
    in_rally = np.zeros(size, bool)
    for a, b in rallies:
        in_rally[a:b + 1] = True
    states: list = [None] * size
    gt_ball: list = [None] * size
    occluded, outs, visible = [], [], []
    for k in range(size):
        if not in_rally[k]:
            continue
        u, v = ball_uv[k]
        inside = 0 <= u <= cam.width and 0 <= v <= cam.height
        near_net = abs(ball_y[k] - 10.0) < 1.2
        if not inside:
            states[k] = (OUTSIDE,) if k % 2 == 0 else (OUT_ATTR, u, v)
            outs.append(k)
        elif near_net or k % 17 == 5:
            states[k] = (OCCLUDED, u + 30.0, v - 30.0)  # punto falso: la visibilidad manda
            occluded.append(k)
        else:
            states[k] = (VISIBLE, u, v)
            gt_ball[k] = (u, v)
            visible.append(k)
    # al menos 5 `out` y 20 `occluded`, forzados si el escenario no los da solo
    cand = [k for k in visible if k % 3 == 0]
    while len(outs) < 5:
        k = cand.pop(0)
        states[k] = (OUTSIDE,) if len(outs) % 2 == 0 else (OUT_ATTR, 1300.0, 40.0)
        gt_ball[k] = None
        visible.remove(k)
        outs.append(k)
    while len(occluded) < 20:
        k = cand.pop(0)
        u, v = ball_uv[k]
        states[k] = (OCCLUDED, u + 40.0, v)
        gt_ball[k] = None
        visible.remove(k)
        occluded.append(k)

    # jugadores: P2 sale de la pista (x<0) 20 fotogramas
    t = times(size / FPS)[:size]
    xy = wander(t, seed)
    xy["P2"][60:80, 0] = -1.5
    rows: dict[str, list] = {pid: [] for pid in PLAYER_IDS}
    gt_frames = []
    for k in range(size):
        pl = []
        for n, pid in enumerate(PLAYER_IDS, start=1):
            bb = tuple(r2(c) for c in player_bbox(cam, xy[pid][k]))
            rows[pid].append((bb, pid == "P3" and 90 <= k < 100))  # P3 tapado un rato
            pl.append(PlayerDetection(bbox=bb, conf=1.0, track_id=n))
        b = gt_ball[k]
        gt_frames.append(FrameDetections(k, k / FPS, pl, BallDetection(*b, 1.0) if b else None))
    return Scenario(size, cam.width, cam.height, states, rows, events, rallies, gt_frames,
                    sim_events, sorted(occluded), sorted(outs), sorted(visible))
