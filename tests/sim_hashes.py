"""Huellas SHA-256 de `build_match`, `degrade` y `simulate_rally` (T-300, SC11).

Las huellas congeladas en `test_serve_scenarios.py` se calcularon con estas funciones ANTES de añadir la fase previa
al saque. Los flotantes van redondeados (ver `ball_hashes`): la huella bit a bit no es portable entre plataformas.
"""

from __future__ import annotations

import json

from ball_hashes import _rnd, rounded_bytes, sha
from rally_scenarios import build_match, degrade

from padel.sim import Camera, make_frames, simulate_rally

# personas de fuera para la huella de `make_frames` con `extra_people` (T-279)
EXTRA_PEOPLE = [(-1.5, 6.0), (11.5, 12.0), (4.0, 21.5)]


def _event(e) -> list:
    return [e.frame_idx, e.t, e.kind, rounded_bytes(e.uv).hex(), list(e.court_xy), e.player, e.wall]


def _json(x) -> bytes:
    return json.dumps(_rnd(x)).encode()


def match_digest(match) -> bytes:
    """Todos los arrays, eventos, verdad y pausas de un `Match` (los campos de T-026)."""
    parts = [rounded_bytes(match.t), match.seen.tobytes(), rounded_bytes(match.uv)]
    parts += [rounded_bytes(match.players_xy[p]) for p in sorted(match.players_xy)]
    truth = [[r.t0, r.t_end, r.cause, r.last_hit, r.end_ev, r.first_ev, r.last_ev, r.winner] for r in match.truth]
    parts.append(_json([[_event(e) for e in match.events], truth, match.pauses, match.m, match.fps]))
    return b"".join(sha(p).encode() for p in parts)


def degrade_digest(match, rep: int) -> bytes:
    events, kept = degrade(match, rep)
    return sha(_json([_event(e) for e in events])).encode() + kept.tobytes()


def rally_digest(r) -> bytes:
    """Verdad y detecciones de un rally."""
    frames = [[f.frame, f.t, None if f.ball is None else [f.ball.u, f.ball.v, f.ball.conf],
               [[list(p.bbox), p.conf] for p in f.players]] for f in r.frames]
    parts = [rounded_bytes(r.t), rounded_bytes(r.ball_xyz)]
    parts += [rounded_bytes(r.players_xy[p]) for p in sorted(r.players_xy)]
    parts.append(_json([[e.to_dict() for e in r.events], r.end_cause, r.winner, r.t_end, frames]))
    return b"".join(sha(p).encode() for p in parts)


def people_digest(frames) -> bytes:
    """Fotogramas con personas y sus keypoints (T-279)."""
    doc = [[f.frame, f.t, None if f.ball is None else [f.ball.u, f.ball.v, f.ball.conf],
            [[list(p.bbox), p.conf, None if p.keypoints is None else [list(k) for k in p.keypoints]]
             for p in f.players]] for f in frames]
    return sha(_json(doc)).encode()


def keypoint_digests() -> dict[str, str]:
    """T-279 (SC1): `simulate_rally(keypoints=True)` y `make_frames` con `extra_people`, sin pose de brazos."""
    out: dict[str, str] = {}
    cam = Camera.default()
    for fps in (25.0, 30.0):
        rallies = [simulate_rally(s, f, keypoints=True) for s, f in RALLY_CASES if f == fps]
        out[f"rally_kp_{fps:g}"] = sha(b"".join(people_digest(r.frames) for r in rallies))
        frames = []
        for r in rallies[:5]:
            for kp in (False, True):
                frames.append(people_digest(make_frames(cam, r.t, r.players_xy, r.ball_xyz,
                                                        extra_people=EXTRA_PEOPLE, keypoints=kp)))
        out[f"extra_{fps:g}"] = sha(b"".join(frames))
    return out


MATCH_CASES = (*((m, 25.0) for m in range(20)), *((m, 30.0) for m in range(3)))
RALLY_CASES = tuple((seed, fps) for fps in (25.0, 30.0) for seed in range(50))


def all_digests() -> dict[str, str]:
    """Cuatro huellas: partidos a 25 fps, partidos a 30 fps (cada una con `degrade` rep 0–4) y los rallies."""
    out: dict[str, str] = {}
    for fps in (25.0, 30.0):
        matches = [build_match(m, f) for m, f in MATCH_CASES if f == fps]
        out[f"match_{fps:g}"] = sha(b"".join(match_digest(x) for x in matches))
        out[f"degrade_{fps:g}"] = sha(b"".join(degrade_digest(x, rep) for x in matches for rep in range(5)))
    for fps in (25.0, 30.0):
        out[f"rally_{fps:g}"] = sha(b"".join(rally_digest(simulate_rally(s, f)) for s, f in RALLY_CASES if f == fps))
    return out
