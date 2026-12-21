"""T-033: `padel analyze` de punta a punta contra `padel.sim` (ground truth exacto). Diseño: docs/designs/T-033.md."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from padel import analyze as az
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import EventParams
from padel.tracking.players import PlayerTrack, PlayerTracker, SideChange
from padel.tracking.smoothing import smooth_trajectory

SRC = Path(az.__file__)


# ------------------------------------------------------------------------------------------------ parámetros

def _introspect():
    def names(fn, skip):
        return {n: p.default for n, p in inspect.signature(fn).parameters.items()
                if n not in skip and n != "self"}
    return {
        "tracker": names(PlayerTracker.__init__, {"calib"}),
        "smoothing": names(smooth_trajectory, {"t", "xy", "calib"}),
        "ball": {k: v for k, v in names(track_ball, set()).items() if k in ("max_gap", "max_jump_px", "workers")},
        "events": {f.name: getattr(EventParams(), f.name) for f in dataclasses.fields(EventParams)},
    }


def test_default_params_es_la_introspeccion_de_cada_modulo():
    p = az.default_params()
    want = _introspect()
    assert set(p) == set(want)
    for sec, vals in want.items():
        assert set(p[sec]) == set(vals), sec
        for k, v in vals.items():
            assert p[sec][k] == (list(v) if isinstance(v, tuple) else v), (sec, k)
    assert set(p["ball"]) == {"max_gap", "max_jump_px", "workers"}
    assert "calib" not in p["tracker"] and "t" not in p["smoothing"]
    # se puede escribir como JSON estricto y volver
    doc = json.loads(json.dumps(p, allow_nan=False))
    assert az.params_from_json(doc) == az.params_from_json(p)


def test_params_from_json_devuelve_las_tuplas_de_eventparams():
    p = az.params_from_json(json.loads(json.dumps(az.default_params())))
    base = EventParams()
    tuples = [f.name for f in dataclasses.fields(EventParams) if isinstance(getattr(base, f.name), tuple)]
    assert tuples, "EventParams debería tener campos de tipo tupla"
    for name in tuples:
        assert isinstance(p["events"][name], tuple)
    assert az._event_params(p["events"]) == base


# ------------------------------------------------------------------------------------------------ SC14

def _track(n=10, has_pos=True, changes=()):
    t = np.arange(n) / 25.0
    pos = {pid: np.full((n, 2), np.nan) for pid in ("P1", "P2", "P3", "P4")}
    if has_pos:
        for arr in pos.values():
            arr[3:] = (5.0, 5.0)  # el tracker se inicializa en el fotograma 3
    return PlayerTrack(times=t, frames=np.arange(n), positions=pos, side_changes=list(changes))


def test_sc14_sides_sin_posiciones_es_none():
    assert az.sides_from_track(_track(has_pos=False)) is None


def test_sc14_sides_sin_cambios_es_t1_en_el_primer_fotograma_con_posicion():
    tr = _track()
    assert az.sides_from_track(tr) == [(float(tr.times[3]), "T1")]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_sc14_un_cambio_de_lado_da_una_sola_entrada_y_en_orden_de_t(order):
    # cada pareja fecha su cambio con el inicio de su espera: el de T2 puede ir antes en t
    t1_far = SideChange(t=0.40, frame=10, team="T1", new_side="far")
    t2_near = SideChange(t=0.32, frame=8, team="T2", new_side="near")
    cs = [(t1_far, t2_near)[i] for i in order]
    tr = _track(n=20, changes=cs)
    out = az.sides_from_track(tr)
    assert out == [(float(tr.times[3]), "T1"), (0.32, "T2")]
    ts = [t for t, _ in out]
    assert ts == sorted(ts)


def test_sc14_un_solo_cambio():
    tr = _track(n=20, changes=[SideChange(t=0.36, frame=9, team="T1", new_side="far")])
    assert az.sides_from_track(tr) == [(float(tr.times[3]), "T1"), (0.36, "T2")]


def test_sc14_dos_cambios_de_lado_seguidos_vuelven_a_t1():
    cs = [SideChange(t=0.40, frame=10, team="T1", new_side="far"),
          SideChange(t=0.40, frame=10, team="T2", new_side="near"),
          SideChange(t=0.70, frame=17, team="T2", new_side="far"),
          SideChange(t=0.70, frame=17, team="T1", new_side="near")]
    tr = _track(n=25, changes=cs)
    assert az.sides_from_track(tr) == [(float(tr.times[3]), "T1"), (0.40, "T2"), (0.70, "T1")]


# ------------------------------------------------------------------------------------------------ imports

FORBIDDEN = ("padel.video", "padel.sim", "padel.detection", "padel.calibration", "padel.clips", "padel.audio",
             "cv2", "torch", "ultralytics")


def test_analyze_no_importa_modulos_pesados_ni_de_otras_etapas():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            mods.add(node.module)
            mods |= {f"{node.module}.{a.name}" for a in node.names}
    bad = {m for m in mods for f in FORBIDDEN if m == f or m.startswith(f + ".")}
    assert not bad, bad
