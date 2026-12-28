"""T-306: opción `--team-fix on` de B-02 y clasificador del partido real (criterio (g)) de `team_fix_eval.py`."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from test_analyze import write_scene
from test_b02 import GIT, _patch_track_ours, _score_args, pt_env, script  # noqa: F401 - `pt_env` es un fixture
from test_tracking_team_fix import CALIB, CAM, scenario

from padel.bench import b02
from padel.bench import result as resm
from padel.tracking.players import TeamFix, track_players
from padel.types import PLAYER_IDS

ROOT = Path(__file__).resolve().parents[1]
CAVEAT = "«juntos» no prueba qué pareja es cuál; con sure=False puede ser la contraria"


def _load_eval():
    spec = importlib.util.spec_from_file_location("team_fix_eval", ROOT / "scripts" / "experiments" / "team_fix_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load_eval()


def _positions(far: list[str], n_per: int = 30):
    """Posiciones a 30 fps: cada cadena de `far` son 1 s con la mitad (0 cercana, 1 lejana) de P1..P4."""
    t = np.arange(n_per * len(far)) / 30
    pos = {}
    for i, pid in enumerate(PLAYER_IDS):
        y = np.repeat([15.0 if block[i] == "1" else 5.0 for block in far], n_per)
        pos[pid] = np.c_[np.full(len(t), 5.0), y]
    return t, pos


def test_clasificador_segundos_por_estado_y_roturas():
    # 20 s juntos, 16 s mezclados, 5 s 3-1 (no llega a 15 s: no cuenta), 15 s juntos, 3 s mezclados (no cuenta),
    # 15 s 3-1, 15 s mezclados (el anterior tramo que cuenta no es «juntos»: no es rotura)
    t, pos = _positions(["0011"] * 20 + ["0101"] * 16 + ["0001"] * 5 + ["1100"] * 15 + ["0101"] * 3
                        + ["0001"] * 15 + ["0110"] * 15)
    r = ev.classify(t, pos)
    assert r["segundos"] == pytest.approx({"juntos": 35.0, "mezclados": 31.0, "3-1": 15.0, "otro": 0.0})
    assert r["clasificables"] == pytest.approx(81.0)
    assert r["roturas"] == 1


def test_clasificador_arrastra_la_ultima_posicion_vista_y_espera_a_los_cuatro():
    t, pos = _positions(["0011"] * 40)
    pos["P1"][:90] = np.nan  # los primeros 3 s no hay estado
    pos["P2"][600:900] = np.nan  # 10 s sin verse: cuenta la mitad de la última vista
    r = ev.classify(t, pos)
    assert r["segundos"]["juntos"] == pytest.approx(37.0)
    assert r["clasificables"] == pytest.approx(37.0)
    assert r["roturas"] == 0


@pytest.mark.parametrize(("team_fix", "swapped"), [(True, False), (False, True)])
def test_dev_da_el_recuento_origin_de_b_junto_al_strict(team_fix, swapped, monkeypatch):
    """En el tramo puntuado de (b): 0 y 0 corregida; sin corregir (semilla 1, mezclada), los dos cuentan."""
    if not team_fix:
        real_tracker = ev.PlayerTracker
        monkeypatch.setattr(ev, "PlayerTracker", lambda calib, **kw: real_tracker(calib))
    r = ev.evaluate(("b", _a_mixed_seed_of_b(), 2.0, 30.0))
    assert (r["strict"] > 0, r["origin"] > 0) == (swapped, swapped)
    assert r["origin"] <= r["strict"]


def _a_mixed_seed_of_b() -> int:
    """Primera semilla de (b) que el tracker por defecto acaba mezclando y `team_fix` corrige."""
    for seed in range(20):
        t, _, observed, _ = scenario("b", seed)
        frames = ev.mix_frames(CAM, t, observed, seed, 2.0)
        if ev.ends_mixed(t, ev.origin_frames(track_players(CALIB, frames), frames)):
            return seed
    raise AssertionError("ninguna semilla mezclada")


def test_real_cuenta_aparte_las_correcciones_que_solo_se_suponen():
    fixes = [TeamFix(10, 5, ("P1", "P3"), sure) for sure in (True, False, False)]
    assert ev.fix_lines(fixes) == ["correcciones 3: sure=True 1, sure=False 2", CAVEAT]


def test_real_imprime_sure_false_aparte(tmp_path, capsys):
    t, _, observed, _ = scenario("a1", 0)
    det, calib = write_scene(tmp_path, ev.mix_frames(CAM, t, observed, 0, 2.0), cam=CAM, name="a1")
    ev.cmd_real(det, calib)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("apagada: ") and lines[1].startswith("encendida: ")
    n, yes, no = map(int, re.fullmatch(r"correcciones (\d+): sure=True (\d+), sure=False (\d+)", lines[2]).groups())
    assert n >= 1 and yes + no == n
    assert lines[3:] == [CAVEAT]
    assert str(tmp_path) not in "\n".join(lines)


def test_b02_team_fix_on_nombra_la_fila_y_anota_sus_cuentas(monkeypatch):
    assert b02.model_ours(team_fix=True)["name"] == "padel-tracker[team_fix=on]"
    assert b02.is_ours("padel-tracker[team_fix=on]")
    assert b02.model_ours() is b02.MODEL_OURS
    t, _, observed, _ = scenario("a1", 0)
    frames = ev.mix_frames(CAM, t, observed, 0, 2.0)
    _patch_track_ours(monkeypatch, CALIB)
    off = b02.track_ours(None, frames, 0.0)
    assert set(off.diag["tracker_config"]) == {"swap_geo", "appearance"}
    assert "team_fixes" not in off.diag
    on = b02.track_ours(None, frames, 0.0, tracker_kw={"team_fix": True})
    assert on.diag["tracker_config"] == {"swap_geo": False, "appearance": False, "team_fix": True}
    assert on.diag["team_fixes"] >= 1


def test_b02_score_con_team_fix_on(pt_env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: GIT)
    out = pt_env.tmp / "res-t306"
    assert script.main(_score_args(pt_env, out, "--team-fix", "on")) == 0
    rows = [json.loads(p.read_text()) for p in out.iterdir()]
    assert len(rows) == 2
    for r in rows:
        assert r["model"]["name"] == "padel-tracker[team_fix=on]"
        assert r["tracker_diag"]["tracker_config"]["team_fix"] is True
        assert "team_fixes" in r["tracker_diag"]


def test_b02_score_team_fix_no_admite_swap_geo(pt_env, capsys):  # noqa: F811
    args = _score_args(pt_env, pt_env.tmp / "res-t306-x", "--team-fix", "on", "--swap-geo", "on")
    with pytest.raises(SystemExit):
        script.main(args)
    assert "not allowed with" in capsys.readouterr().err
