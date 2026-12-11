"""T-246: pasos largos del repartidor (plazo renovable por progreso, tope absoluto, cortes con progreso).

Integración con el repartidor real, `claude` simulado y tiempos inyectados (nada de esperas de una hora).
Reutiliza los helpers de `test_harness_lanes.py` sin cambiarlos.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from harness_fakes import FAKE_CLAUDE, ROOT, git
from test_harness_lanes import IDLE, _ledger, _notes, _rig, _snap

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
    cmds = [f'git branch --show-current >> "{tmp_path}/start-branch.log"', f"git switch -q {BRANCH}"]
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
