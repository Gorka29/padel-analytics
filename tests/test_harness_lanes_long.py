"""T-246: pasos largos del repartidor (plazo renovable por progreso, tope absoluto, cortes con progreso).

Integración con el repartidor real, `claude` simulado y tiempos inyectados (nada de esperas de una hora).
Reutiliza los helpers de `test_harness_lanes.py` sin cambiarlos.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from harness_fakes import FAKE_CLAUDE, ROOT, git
from test_harness_lanes import IDLE, _calls, _lanes_log, _ledger, _notes, _ok, _rig, _run, _snap

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl
import lanes_run

BRANCH = "task/T-1-replay"
W = 0.5  # ITER_TIMEOUT de los tests de integración (plazo sin progreso)
TICK_S = W / 10  # `ticks.every_s`: 10 veces más frecuente que W (invariante de topes de reloj real)


# ---------------------------------------------------------------- SC9: Knobs


def _knobs(**env):
    cfg = json.loads((ROOT / ".claude" / "harness.json").read_text())
    return lanes_run.Knobs.from_env(env, cfg)


def test_knobs_step_max_defaults_and_validation():
    k = _knobs()
    assert k.step_max == 4 * k.iter_timeout
    assert k.max_cuts == 6
    k = _knobs(ITER_TIMEOUT="100")
    assert k.step_max == 400
    assert _knobs(ITER_TIMEOUT="10", STEP_MAX="10", MAX_CUTS="3").max_cuts == 3
    with pytest.raises(hl.Refusal) as e:
        _knobs(ITER_TIMEOUT="100", STEP_MAX="50")
    assert e.value.code == "usage"
    assert "STEP_MAX" in e.value.reason


# ---------------------------------------------------------------- rig de pasos largos


def _long_rig(tmp_path: Path, steps: list[dict], **knobs: str):
    """Un carril, T-1 con la rama `task/T-1-replay` (`T-1: diseño`, la deja el TL) y fotos coherentes."""
    snaps = [_snap([("21", ["T-1"])], tasks=("T-1",)), {**IDLE, "after_steps": len(steps)}]
    cfg = {"ITER_TIMEOUT": str(W), "STEP_MAX": "4", "KILL_GRACE": "0.3", "POLL": "0.05"}
    cfg.update(knobs)
    repo, env = _rig(tmp_path, {"T-1": steps}, snaps, count=1, **cfg)
    git(repo, "switch", "-q", "-c", BRANCH, env=env)
    (repo / "design.md").write_text("diseño\n")
    git(repo, "add", "design.md", env=env)
    git(repo, "commit", "-qm", "T-1: diseño", env=env)
    git(repo, "switch", "-q", "main", env=env)
    return repo, env


def _begin(tmp_path: Path, expected: list[str], creates: str | None) -> list[str]:
    """Órdenes con las que empieza un paso: cambia a la rama y anota `lost`/`redo` si falta o sobra un commit."""
    cmds = [f'echo "[$(git branch --show-current)]" >> "{tmp_path}/start-branch.log"', f"git switch -q {BRANCH}"]
    for subject in ["T-1: diseño", *expected]:
        cmds.append(f'git log --format=%s | grep -qxF "{subject}" || echo "{subject}" >> "{tmp_path}/lost.log"')
    if creates:
        cmds.append(f'git log --format=%s | grep -qxF "{creates}" && echo "{creates}" >> "{tmp_path}/redo.log"')
    return cmds


def _commit(subject: str) -> str:
    name = subject.replace(" ", "_").replace(":", "")
    return f'echo x > "{name}.txt" && git add "{name}.txt" && git commit -qm "{subject}"'


def _ship(tmp_path: Path) -> str:
    """La «entrega» simulada (en lugar de `ship_pr.py`): anota lo que llevaría el PR."""
    return f'git log --format=%s origin/main..HEAD > "{tmp_path}/ship.log"'


def _read(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def _hang(**extra) -> dict:
    """Paso colgado: tras sus órdenes no emite nada más."""
    return {"sleep_s": 60, **extra}


def _ticks(seconds: float) -> dict:
    return {"every_s": TICK_S, "for_s": seconds}


def _verdicts(repo: Path) -> list[str]:
    return [r["verdict"] for r in _ledger(repo)]


def _parked_notes(tmp_path: Path) -> list[str]:
    return [n for n in _notes(tmp_path) if "tarea apartada" in n]


def test_fake_claude_ticks_and_run_after_order(tmp_path):
    scenario = [{"run": ["echo uno >> orden.txt"], "ticks": {"every_s": 0.05, "for_s": 0.3},
                 "run_after": ["echo dos >> orden.txt"], "result": "listo"}]
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))
    env = dict(os.environ, FAKE_CLAUDE_SCENARIO=str(tmp_path / "scenario.json"),
               FAKE_CLAUDE_STATE=str(tmp_path / "state"))
    p = subprocess.run([sys.executable, str(FAKE_CLAUDE), "-p", "x"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, check=True, timeout=60)
    events = [json.loads(line) for line in p.stdout.splitlines()]
    assert len([e for e in events if e["type"] == "assistant"]) >= 1 + 3  # el del inicio y varios ticks
    assert events[-1]["type"] == "result"
    assert _read(tmp_path / "orden.txt") == ["uno", "dos"]
    # `for_s: -1` no termina solo: sólo lo corta quien lo lanzó
    (tmp_path / "scenario.json").write_text(json.dumps([{"ticks": {"every_s": 0.05, "for_s": -1}}]))
    (tmp_path / "state" / "counter").unlink()
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([sys.executable, str(FAKE_CLAUDE), "-p", "x"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, check=False, timeout=1.0)


# ---------------------------------------------------------------- SC1: medición larga con salida llega a la entrega


def test_sc1_long_measurement_with_output_reaches_delivery(tmp_path):
    """Un paso que mide 3·W con salida continua entre dos commits no se corta y entrega (T-246 a)."""
    step = _ok("21", "T-1",
               run=[*_begin(tmp_path, [], "T-1: codigo"), _commit("T-1: codigo")],
               ticks=_ticks(3 * W),
               run_after=[_commit("T-1: medicion"), _ship(tmp_path)])
    repo, env = _long_rig(tmp_path, [step])
    p = _run(repo, env, count=1)
    assert p.returncode == 4, p.stdout + p.stderr
    assert _read(tmp_path / "ship.log") == ["T-1: medicion", "T-1: codigo", "T-1: diseño"]
    assert (tmp_path / "state" / "counter-T-1").read_text() == "1"
    assert _verdicts(repo) == ["ok"]
    assert _parked_notes(tmp_path) == []
    assert "timeout" not in _lanes_log(repo)


# ---------------------------------------------------------------- SC5 y SC6: lo colgado sigue cortándose


def test_sc5_hung_step_is_still_cut_and_parked(tmp_path):
    """Sin commits ni salida nueva: se corta a W de la última salida y se aparta tras MAX_FAILS (T-246 c)."""
    steps = [{"sleep_s": 30}, {"sleep_s": 30}]
    repo, env = _long_rig(tmp_path, steps)
    t0 = time.time()
    p = _run(repo, env, count=1)
    assert p.returncode == 4, p.stdout + p.stderr
    assert time.time() - t0 < 10
    assert _verdicts(repo) == ["failed", "failed"]
    parked = _parked_notes(tmp_path)
    assert len(parked) == 1 and "T-1" in parked[0]
    blocked = (repo / ".harness" / "BLOCKED.md").read_text()
    assert "T-1 (apartada)" in blocked
    assert "timeout (sin progreso" in _lanes_log(repo)


def test_sc6_endless_chatter_is_cut_by_step_max(tmp_path):
    """Un paso que habla sin fin y sin avanzar sólo lo para STEP_MAX; se aparta tras MAX_FAILS (T-246 c)."""
    steps = [{"ticks": _ticks(-1)}, {"ticks": _ticks(-1)}]
    repo, env = _long_rig(tmp_path, steps, STEP_MAX="1.5")
    t0 = time.time()
    p = _run(repo, env, count=1)
    assert p.returncode == 4, p.stdout + p.stderr
    elapsed = time.time() - t0
    assert elapsed < 12
    calls = _calls(tmp_path)
    assert len(calls) == 2
    for c in calls:  # cortado al tope (más la gracia), nunca a W
        assert 2 * W <= c["end"] - c["start"] < 1.5 + 3.0
    assert _verdicts(repo) == ["failed", "failed"]
    assert len(_parked_notes(tmp_path)) == 1
    assert _lanes_log(repo).count("tope STEP_MAX") == 2


# ---------------------------------------------------------------- SC2, SC3, SC4: los dos casos reales


def _assert_resumed_without_loss(tmp_path: Path, repo: Path, env: dict, expected_ship: list[str], cuts: int) -> None:
    """Comunes a SC2/SC3 y SC4 (d): nada perdido ni rehecho, carril separado tras cada corte, rama intacta."""
    assert _read(tmp_path / "lost.log") == []
    assert _read(tmp_path / "redo.log") == []
    assert _read(tmp_path / "ship.log") == expected_ship
    assert _parked_notes(tmp_path) == []
    assert _lanes_log(repo).count("cortado con progreso comprometido") == cuts
    # SC4: cada paso arrancó en un carril separado (sin rama), y la rama de la tarea conserva todo
    assert _read(tmp_path / "start-branch.log") == ["[]"] * (cuts + 1)
    lane = Path(_calls(tmp_path)[0]["cwd"])
    assert git(lane, "branch", "--show-current", env=env).stdout.strip() == ""
    assert git(repo, "log", "--format=%s", f"origin/main..{BRANCH}", env=env).stdout.splitlines() == expected_ship


def test_sc2_t233_four_cut_steps_with_commits_reach_delivery(tmp_path):
    """T-233: 4 pasos que vencen el plazo con commits en la rama; el 5.º entrega (T-246 b, d)."""
    steps = [
        _ok("21", "T-1", run=[*_begin(tmp_path, [], "T-1: codigo"), _commit("T-1: codigo")], **_hang()),
        _ok("21", "T-1", run=_begin(tmp_path, ["T-1: codigo"], "T-1: medicion-antes"), ticks=_ticks(2 * W),
            run_after=[_commit("T-1: medicion-antes")], **_hang()),
        _ok("21", "T-1", run=_begin(tmp_path, ["T-1: codigo", "T-1: medicion-antes"], "T-1: medicion-despues"),
            ticks=_ticks(2 * W), run_after=[_commit("T-1: medicion-despues")], **_hang()),
        _ok("21", "T-1", run=[*_begin(tmp_path, ["T-1: codigo", "T-1: medicion-antes", "T-1: medicion-despues"],
                                      "T-1: diario"), _commit("T-1: diario")], **_hang()),
        _ok("21", "T-1", run=[*_begin(tmp_path, ["T-1: codigo", "T-1: medicion-antes", "T-1: medicion-despues",
                                                 "T-1: diario"], None), _ship(tmp_path)]),
    ]
    repo, env = _long_rig(tmp_path, steps)
    p = _run(repo, env, count=1, timeout=120)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "5"
    assert _verdicts(repo) == ["failed"] * 4 + ["ok"]
    expected = ["T-1: diario", "T-1: medicion-despues", "T-1: medicion-antes", "T-1: codigo", "T-1: diseño"]
    _assert_resumed_without_loss(tmp_path, repo, env, expected, cuts=4)


def test_sc3_t244_recalibration_cut_by_step_max_reaches_delivery(tmp_path):
    """T-244: 3 pasos cortados (el 2.º por STEP_MAX tras comprometer la recalibración); el 4.º entrega."""
    steps = [
        _ok("21", "T-1", run=[*_begin(tmp_path, [], "T-1: contaminado"), _commit("T-1: contaminado"),
                              _commit("T-1: barrido")], **_hang()),
        _ok("21", "T-1", run=_begin(tmp_path, ["T-1: contaminado", "T-1: barrido"], "T-1: recalibracion"),
            ticks=_ticks(-1)),
    ]
    # el 2.º paso sigue hablando sin fin tras comprometir: lo para STEP_MAX
    # (la recalibración compromete a los 3·W, en segundo plano, mientras la sesión no deja de emitir)
    steps[1]["run"].append(f"( sleep {3 * W}; {_commit('T-1: recalibracion')} ) >/dev/null 2>&1 &")
    steps += [
        _ok("21", "T-1", run=[*_begin(tmp_path, ["T-1: contaminado", "T-1: barrido", "T-1: recalibracion"],
                                      "T-1: suite-e"), _commit("T-1: suite-e")], **_hang()),
        _ok("21", "T-1", run=[*_begin(tmp_path, ["T-1: contaminado", "T-1: barrido", "T-1: recalibracion",
                                                 "T-1: suite-e"], None), _ship(tmp_path)]),
    ]
    repo, env = _long_rig(tmp_path, steps, STEP_MAX="3")
    p = _run(repo, env, count=1, timeout=120)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "4"
    assert _verdicts(repo) == ["failed"] * 3 + ["ok"]
    expected = ["T-1: suite-e", "T-1: recalibracion", "T-1: barrido", "T-1: contaminado", "T-1: diseño"]
    _assert_resumed_without_loss(tmp_path, repo, env, expected, cuts=3)
    assert "tope STEP_MAX" in _lanes_log(repo)


# ---------------------------------------------------------------- SC7: la defensa contra commits sin fin


def test_sc7_endless_committed_progress_is_parked_after_max_cuts(tmp_path):
    """Pasos que comprometen basura nueva y se cuelgan: tras MAX_CUTS cortes con progreso se aparta."""
    steps = [_ok("21", "T-1", run=[f"git switch -q {BRANCH}", _commit(f"T-1: basura-{i}")], **_hang())
             for i in range(6)]
    repo, env = _long_rig(tmp_path, steps, MAX_CUTS="3")
    p = _run(repo, env, count=1, timeout=120)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "3"
    parked = _parked_notes(tmp_path)
    assert len(parked) == 1 and "T-1" in parked[0] and "3 cortes seguidos" in parked[0]
    assert _verdicts(repo) == ["failed"] * 3

