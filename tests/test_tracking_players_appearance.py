"""T-244 (e): la suite de T-002 (`test_tracking_players.py`) con `appearance=True` y descriptores `ruidosos`.

Reutiliza los tests de ese fichero tal cual (sin tocar sus aserciones): un fixture `autouse` sustituye en su
módulo `detections` (añade `tag_origin` y descriptores ruidosos con la semilla de barajado) y `track_players`
(con `appearance=True`)."""

import pytest
import test_tracking_players as base
from player_scenarios import add_descriptors
from test_tracking_players import *

_detections = base.detections
_track_players = base.track_players


@pytest.fixture(autouse=True)
def _appearance_with_noisy_descriptors(monkeypatch):
    def detections(cam, t, players_xy, *args, **kw):
        kw["tag_origin"] = True
        frames = _detections(cam, t, players_xy, *args, **kw)
        seed = kw.get("shuffle_seed", 0) or 0
        return add_descriptors(frames, "ruidosos", seed, 4 + len(kw.get("extra_people") or []))

    def track_players(calib, frames, **kw):
        return _track_players(calib, frames, **{"appearance": True, **kw})

    monkeypatch.setattr(base, "detections", detections)
    monkeypatch.setattr(base, "track_players", track_players)


def test_the_wrappers_are_active(cam):
    """El envoltorio pone descriptores y el tracker se llama con apariencia (si no, esta suite no mediría nada)."""
    t = base.times(1.0)
    frames = base.detections(cam, t, {"P1": base.np.tile([3.0, 6.0], (len(t), 1))})
    assert all(d.embedding is not None and d.track_id == 0 for fd in frames for d in fd.players)
