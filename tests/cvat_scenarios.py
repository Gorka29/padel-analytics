"""XML de «CVAT for video 1.1» generado a partir del ground truth de `padel.sim` (T-121).

Reproduce lo que exporta CVAT: coordenadas con 2 decimales, pistas con `outside`/`occluded`/`keyframe`,
eventos de un fotograma como pista de una forma seguida de `outside=1`, y etiquetas de fotograma
como `<tag>`. Los números de fotograma son los de la tarea (después de `start_frame` y `step`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from padel.sim import Camera, player_bbox, simulate_ball

FPS = 30.0


@dataclass
class Scenario:
    cam: Camera
    n_task: int  # fotogramas de la tarea
    start_frame: int = 0
    step: int = 1
    ball_uv: dict[int, tuple[float, float]] = field(default_factory=dict)  # fotograma del vídeo → px
    ball_hidden: set[int] = field(default_factory=set)
    ball_occluded: set[int] = field(default_factory=set)
    players: dict[str, dict[int, tuple[float, float, float, float]]] = field(default_factory=dict)
    bounces: list[tuple[int, tuple[float, float], tuple[float, float]]] = field(default_factory=list)  # (f, uv, xy)
    walls: list[tuple[int, tuple[float, float], str]] = field(default_factory=list)
    hits: list[tuple[int, str]] = field(default_factory=list)
    rallies: list[tuple[int, int, str, str]] = field(default_factory=list)

    def video_frame(self, i: int) -> int:
        return self.start_frame + i * self.step

    def task_frame(self, vf: int) -> int:
        i, r = divmod(vf - self.start_frame, self.step)
        assert r == 0 and 0 <= i < self.n_task, vf
        return i


def shot_scenario(start_frame: int = 0, step: int = 1, seconds: float = 2.0) -> Scenario:
    """Un golpe de P1 que bota en campo contrario y toca la pared del fondo lejano, con los 4
    jugadores moviéndose; rally del primer al último fotograma de la tarea."""
    cam = Camera.default()
    n_task = int(seconds * FPS / step)
    sc = Scenario(cam=cam, n_task=n_task, start_frame=start_frame, step=step)
    vfs = [sc.video_frame(i) for i in range(n_task)]
    t0 = start_frame / FPS
    _ts, pos, events = simulate_ball([3.0, 6.0, 1.2], [1.0, 13.0, 3.0], seconds + 1.0, fps=FPS)
    for vf in vfs:
        k = vf - start_frame
        u, v = cam.project(pos[k])[0]
        sc.ball_uv[vf] = (round(float(u), 2), round(float(v), 2))
    sc.ball_hidden = {vfs[5], vfs[6]}  # p. ej. tapada por un jugador
    sc.ball_occluded = {vfs[9]}  # visible a medias: se etiqueta con occluded
    homes = {"P1": (3.0, 6.0), "P2": (7.0, 5.0), "P3": (3.0, 14.0), "P4": (7.0, 15.0)}
    for pid, (x, y) in homes.items():
        sc.players[pid] = {}
        for vf in vfs:
            tt = (vf / FPS) - t0
            xy = (x + 0.8 * np.sin(1.3 * tt + x), y + 0.6 * np.cos(0.9 * tt + y))
            sc.players[pid][vf] = tuple(round(c, 2) for c in player_bbox(cam, xy))
    for ev in events:
        vf = start_frame + round(ev.t * FPS)
        if vf not in vfs:
            vf = min(vfs, key=lambda f: abs(f - vf))
        if vfs[0] < vf < vfs[-1]:
            uv = tuple(round(float(c), 2) for c in cam.project(np.array(ev.xyz))[0])
            if ev.kind == "bounce":
                sc.bounces.append((vf, uv, (float(ev.xyz[0]), float(ev.xyz[1]))))
            else:
                sc.walls.append((vf, uv, ev.wall))
    sc.hits = [(vfs[1], "P1")]
    sc.rallies = [(vfs[0], vfs[-1], "T1", "double_bounce")]
    return sc


def _attr(name: str, value: str) -> str:
    return f'<attribute name="{name}">{value}</attribute>'


def to_cvat_xml(sc: Scenario, extra: str = "") -> str:
    w, h = sc.cam.width, sc.cam.height
    tf = sc.task_frame
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "<version>1.1</version>", "<meta><task>",
           "<id>1</id><name>partido-1_rally-1</name>", f"<size>{sc.n_task}</size>",
           f"<start_frame>{sc.start_frame}</start_frame>",
           f"<stop_frame>{sc.video_frame(sc.n_task - 1)}</stop_frame>",
           f"<frame_filter>{'step=' + str(sc.step) if sc.step > 1 else ''}</frame_filter>",
           f"<original_size><width>{w}</width><height>{h}</height></original_size>",
           "</task><source>partido-1.mp4</source></meta>"]
    tid = 0
    # pelota: una pista con todos los fotogramas (outside donde no se ve)
    out.append(f'<track id="{tid}" label="ball" source="manual">')
    for vf, (u, v) in sorted(sc.ball_uv.items()):
        outside = int(vf in sc.ball_hidden)
        occ = int(vf in sc.ball_occluded)
        out.append(f'<points frame="{tf(vf)}" outside="{outside}" occluded="{occ}" keyframe="1" '
                   f'points="{u:.2f},{v:.2f}" z_order="0"></points>')
    out.append("</track>")
    for pid, boxes in sc.players.items():
        tid += 1
        out.append(f'<track id="{tid}" label="player" source="manual">')
        for vf, (x1, y1, x2, y2) in sorted(boxes.items()):
            out.append(f'<box frame="{tf(vf)}" outside="0" occluded="0" keyframe="1" xtl="{x1:.2f}" '
                       f'ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">{_attr("pid", pid)}</box>')
        out.append("</track>")
    for label, items in (("bounce", [(f, uv, None) for f, uv, _ in sc.bounces]),
                         ("wall", [(f, uv, wall) for f, uv, wall in sc.walls])):
        for f, (u, v), wall in items:
            tid += 1
            attrs = _attr("wall", wall) if wall else ""
            out.append(f'<track id="{tid}" label="{label}" source="manual">')
            out.append(f'<points frame="{tf(f)}" outside="0" occluded="0" keyframe="1" points="{u:.2f},{v:.2f}" '
                       f'z_order="0">{attrs}</points>')
            if tf(f) + 1 < sc.n_task:
                out.append(f'<points frame="{tf(f) + 1}" outside="1" occluded="0" keyframe="1" '
                           f'points="{u:.2f},{v:.2f}" z_order="0">{attrs}</points>')
            out.append("</track>")
    for f, pid in sc.hits:
        out.append(f'<tag label="hit" frame="{tf(f)}" source="manual">{_attr("player", pid)}</tag>')
    for s, e, winner, reason in sc.rallies:
        out.append(f'<tag label="rally_start" frame="{tf(s)}" source="manual"></tag>')
        out.append(f'<tag label="rally_end" frame="{tf(e)}" source="manual">'
                   f'{_attr("winner", winner)}{_attr("reason", reason)}</tag>')
    out.append(extra)
    out.append("</annotations>")
    return "\n".join(out)


__all__ = ["FPS", "Scenario", "shot_scenario", "to_cvat_xml"]
