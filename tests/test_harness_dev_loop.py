"""Regresiones de `scripts/harness/dev_loop.sh` vistas en macOS (bash 3.2, sin `timeout` de GNU).

Unas pruebas extraen funciones sueltas del script y las ejecutan en bash; las DL1-DL7 y LD1-LD8 (ledger y presupuesto de
turnos, T-170) ejecutan el bucle completo con un `claude` simulado (sin red ni `claude` real).
"""

from __future__ import annotations

import csv
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from harness_fakes import LEDGER_HEADER, run_dev_loop

ROOT = Path(__file__).resolve().parents[1]
DEV_LOOP = ROOT / "scripts/harness/dev_loop.sh"


def function_source(name: str) -> str:
    text = DEV_LOOP.read_text()
    start = text.index(f"{name}() {{")
    return text[start:text.index("\n}\n", start) + 3]


def bash(script: str, cwd: Path = ROOT, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], cwd=cwd, text=True, capture_output=True, env=env,
                          timeout=60, check=False)


def test_no_variable_glued_to_non_ascii_in_shell_scripts():
    """bash 3.2 (macOS) toma los bytes de `«` como parte del nombre: `$name«` es otra variable."""
    bad = []
    for sh in ROOT.glob("scripts/**/*.sh"):
        for n, line in enumerate(sh.read_text().splitlines(), 1):
            if re.search(r"\$[A-Za-z_][A-Za-z0-9_]*[^\x00-\x7F]", line):
                bad.append(f"{sh.relative_to(ROOT)}:{n}")
    assert not bad, f"usa ${{var}} delante de caracteres no ASCII: {bad}"


def test_perl_timeout_passes_exit_code_and_kills_on_deadline():
    fn = function_source("run_with_timeout")
    env = {"PATH": "/usr/bin:/bin", "RWT_FORCE_PERL": "1"}
    r = bash(fn + "run_with_timeout 5 sh -c 'exit 3'", env=env)
    assert r.returncode == 3, r.stderr
    t0 = time.monotonic()
    r = bash(fn + "run_with_timeout 1 sleep 30", env=env)
    assert r.returncode == 124, r.stderr
    assert time.monotonic() - t0 < 8
    r = bash(fn + "run_with_timeout 5 no-existe-esta-orden", env=env)
    assert r.returncode == 127


def test_leftovers_stash_tracked_changes_and_never_touch_untracked(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x"}
    setup = ("git init -q -b main && echo a > a.txt && git add a.txt && git commit -qm base && "
             "mkdir -p clon && (cd clon && git init -q && echo x > x && git add x && git commit -qm x) && "
             "echo notas > notas.md && echo cambio >> a.txt")
    assert bash(setup, cwd=tmp_path, env=env).returncode == 0
    script = 'log() { echo "$*"; }\n' + function_source("save_leftovers") + "save_leftovers 1"
    r = bash(script, cwd=tmp_path, env=env)
    assert r.returncode == 0, r.stderr
    assert "unbound variable" not in r.stderr
    assert (tmp_path / "notas.md").exists() and (tmp_path / "clon/x").exists()
    assert (tmp_path / "a.txt").read_text() == "a\n"
    stashes = bash("git stash list", cwd=tmp_path, env=env).stdout
    assert "harness: paso 1 interrumpido" in stashes
    shown = bash("git stash show --include-untracked --name-only stash@{0}", cwd=tmp_path, env=env).stdout
    assert shown.split() == ["a.txt"]


# ---------------------------------------------------------------- bucle completo con `claude` simulado

def _res(verdict: str) -> dict:
    return {"result": f"hecho\nRESULT: tl T-001 — {verdict}"}


def _log(tmp_path: Path) -> str:
    return (tmp_path / "repo/.harness/dev_loop.log").read_text()


def _check_argv(calls: list[dict]) -> None:
    for c in calls:
        assert "-p" in c["argv"] and any(a.startswith("/sprint next") for a in c["argv"])
        assert "--output-format" in c["argv"] and "stream-json" in c["argv"]


def _no_gh(tmp_path: Path) -> None:
    assert not (tmp_path / "gh.log").exists()


def test_dl1_idle_ends_loop(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1
    assert "Nada accionable" in _log(tmp_path)
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl2_locked_ends_loop(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("locked")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1
    assert "bloqueo del sprint" in _log(tmp_path)
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl3_waiting_sleeps_then_continues(tmp_path):
    p, calls, sleeps = run_dev_loop(tmp_path, [_res("waiting"), _res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    assert sleeps == ["7"]
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl4_too_many_failures_stops_with_2(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("failed"), _res("failed"), _res("idle")])
    assert p.returncode == 2, p.stderr
    assert len(calls) == 2
    assert "Demasiados fallos" in _log(tmp_path)
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl5_usage_limit_without_reset_waits_and_repeats_step(tmp_path):
    limit = {"result": "Claude AI usage limit reached", "is_error": True}
    p, calls, sleeps = run_dev_loop(tmp_path, [limit, _res("idle")], MAX_ITERS="1")
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    assert sleeps == ["11"]
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl6_usage_limit_with_reset_waits_until_reset_plus_60(tmp_path):
    # Reinicio lejano: la espera esperada es (reset - ahora) + 60. Se admiten hasta 30 s de retraso del runner
    # (init_repo + commits + arranque) y aun así un sleep sin el +60 (<= 3000) o con otro margen falla.
    reset = int(time.time()) + 3000
    limit = {"result": f"Claude AI usage limit reached|{reset}", "is_error": True}
    p, calls, sleeps = run_dev_loop(tmp_path, [limit, _res("idle")], MAX_ITERS="1")
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    assert len(sleeps) == 1 and 3030 <= int(sleeps[0]) <= 3061, sleeps
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl7_leftovers_tracked_are_stashed_untracked_stay(tmp_path):
    dirty = {"result": "sin veredicto", "touch": ["a.txt", "notas.md"]}
    p, calls, _ = run_dev_loop(tmp_path, [dirty, _res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    repo = tmp_path / "repo"
    stashes = bash("git stash list", cwd=repo).stdout
    assert "harness: paso 1 interrumpido" in stashes
    shown = bash("git stash show --name-only stash@{0}", cwd=repo).stdout
    assert shown.split() == ["a.txt"]
    assert (repo / "notas.md").exists()
    assert (repo / "a.txt").read_text() == "a\n"
    _check_argv(calls)
    _no_gh(tmp_path)


# ---------------------------------------------------------------- ledger y presupuesto de turnos (T-170)

NUM = ["num_turns", "duration_ms", "input_tokens", "output_tokens", "cache_creation_input_tokens",
       "cache_read_input_tokens"]


def _ledger(tmp_path: Path) -> list[dict]:
    with (tmp_path / "repo/.harness/ledger.csv").open(newline="") as fh:
        assert fh.readline().strip().split(",") == LEDGER_HEADER
        fh.seek(0)
        return list(csv.DictReader(fh))


def _ago(days: float) -> str:
    return (datetime.now().astimezone() - timedelta(days=days)).isoformat(timespec="seconds")


def _seed(days: float, turns: int) -> list[str]:
    return [_ago(days), "1", "ok", str(turns), "", "", "", "", ""]


def _step(verdict: str, turns: int, dur: int, base: int) -> dict:
    return {**_res(verdict), "num_turns": turns, "duration_ms": dur,
            "usage": {"input_tokens": base, "output_tokens": base + 1, "cache_creation_input_tokens": base + 2,
                      "cache_read_input_tokens": base + 3}}


def test_ld1_one_row_per_step_with_exact_values(tmp_path):
    scen = [_step("ok", 7, 1001, 100), _step("waiting", 11, 2002, 200), _step("idle", 13, 3003, 300)]
    p, _, _ = run_dev_loop(tmp_path, scen)
    assert p.returncode == 0, p.stderr
    rows = _ledger(tmp_path)
    assert [r["step"] for r in rows] == ["1", "2", "3"]
    assert [r["verdict"] for r in rows] == ["ok", "waiting", "idle"]
    for r, st in zip(rows, scen, strict=True):
        got = [r[k] for k in NUM]
        u = st["usage"]
        assert got == [str(st["num_turns"]), str(st["duration_ms"]), str(u["input_tokens"]),
                       str(u["output_tokens"]), str(u["cache_creation_input_tokens"]),
                       str(u["cache_read_input_tokens"])]
        assert datetime.fromisoformat(r["timestamp"]).utcoffset() is not None


def test_ld2_missing_fields_leave_empty_cells(tmp_path):
    scen = [{**_res("ok"), "omit": ["usage", "num_turns", "duration_ms"]}, _step("idle", 2, 50, 1)]
    p, calls, _ = run_dev_loop(tmp_path, scen)
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    rows = _ledger(tmp_path)
    assert rows[0]["verdict"] == "ok" and all(rows[0][k] == "" for k in NUM)
    assert all(rows[1][k] != "" for k in NUM)


def test_ld3_budget_exhausted_does_not_invoke_claude(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("idle")], ledger_rows=[_seed(1, 12), _seed(6, 8)],
                               WEEKLY_TURN_BUDGET="20")
    assert p.returncode == 3, p.stderr
    assert calls == []
    assert "Presupuesto semanal de turnos agotado (20/20" in _log(tmp_path)
    last = _ledger(tmp_path)[-1]
    assert last["verdict"] == "budget" and all(last[k] == "" for k in NUM)


def test_ld4_rows_older_than_7_days_do_not_count(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("idle")], ledger_rows=[_seed(1, 12), _seed(8, 50)],
                               WEEKLY_TURN_BUDGET="20")
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1


def test_ld5_no_variable_means_no_limit(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("idle")], ledger_rows=[_seed(1, 10000)])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1


def test_ld6_budget_reached_mid_run_stops_before_next_step(tmp_path):
    scen = [_step("ok", 15, 1, 1), _step("ok", 6, 1, 1), _res("idle")]
    p, calls, _ = run_dev_loop(tmp_path, scen, WEEKLY_TURN_BUDGET="20", MAX_ITERS="5")
    assert p.returncode == 3, p.stderr
    assert len(calls) == 2
    assert [r["verdict"] for r in _ledger(tmp_path)] == ["ok", "ok", "budget"]


def test_ld7_invalid_budget_dies_without_invoking_claude(tmp_path):
    for bad in ("abc", "0"):
        sub = tmp_path / ("b" + bad)
        sub.mkdir()
        p, calls, _ = run_dev_loop(sub, [_res("idle")], WEEKLY_TURN_BUDGET=bad)
        assert p.returncode == 1, (bad, p.stderr)
        assert calls == []


def test_ld8_usage_limit_step_is_recorded(tmp_path):
    limit = {"result": "Claude AI usage limit reached", "is_error": True, "num_turns": 4}
    p, _, _ = run_dev_loop(tmp_path, [limit, _res("idle")], MAX_ITERS="1")
    assert p.returncode == 0, p.stderr
    rows = _ledger(tmp_path)
    assert [r["verdict"] for r in rows] == ["limit", "idle"]
    assert rows[0]["num_turns"] == "4"


# ---------------------------------------------------------------- varios eventos `result` en un paso (2026-11-30)

def test_dl8_result_line_found_among_several_result_events(tmp_path):
    """Caso real (paso 29 de la primera noche): subagentes en segundo plano partieron la sesión en cuatro
    eventos `result`; el `RESULT: … — ok` iba en el tercero y el bucle lo contó como fallo."""
    step = {**_step("ok", 3, 66000, 30),
            "before": [{"result": "Implementada; esperando a la revisión en segundo plano.", "num_turns": 17,
                        "duration_ms": 312000, "usage": {"input_tokens": 100, "output_tokens": 10}},
                       {"result": "Licencias APTO; falta la adversarial.", "num_turns": 1, "duration_ms": 0}],
            "after": [{"result": "", "num_turns": 0, "duration_ms": 0}]}
    p, calls, _ = run_dev_loop(tmp_path, [step, step, _res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 3
    log = _log(tmp_path)
    assert "Paso sin RESULT válido" not in log
    assert "RESULT: tl T-001 — ok" in log
    assert "turnos=21 " in log and "eventos_result=4" in log
    rows = _ledger(tmp_path)
    assert [r["verdict"] for r in rows] == ["ok", "ok", "idle"]
    assert rows[0]["num_turns"] == "21" and rows[0]["duration_ms"] == "378000"
    assert rows[0]["input_tokens"] == "150"  # 100 + 10 (por defecto) + 30 + 10 (por defecto)


def test_dl9_no_result_line_in_any_event_is_still_a_failure(tmp_path):
    step = {"result": "sin veredicto", "before": [{"result": "tampoco aquí"}]}
    p, calls, _ = run_dev_loop(tmp_path, [step, step, _res("idle")])
    assert p.returncode == 2, p.stderr
    assert len(calls) == 2


# ---------------------------------------------------------------- modo continuo (CONTINUOUS=1)

def _notifier(tmp_path: Path, on_stop: str = "") -> Path:
    """Orden de aviso falsa: anota título y mensaje; con `on_stop`, lo ejecuta al recibir el aviso de parada."""
    script = tmp_path / "notify.sh"
    script.write_text(
        "#!/bin/sh\n"
        f'printf "%s|%s\\n" "$1" "$2" >> "{tmp_path}/notify.log"\n'
        f'case "$1" in *parado*) {on_stop or ":"} ;; esac\n'
    )
    script.chmod(0o755)
    return script


def _notes(tmp_path: Path) -> list[str]:
    f = tmp_path / "notify.log"
    return f.read_text().splitlines() if f.exists() else []


def _cont(tmp_path: Path, scen: list[dict], on_stop: str = "", **env: str):
    knobs = {"CONTINUOUS": "1", "MAX_ITERS": "", "PARK_SLEEP": "13", "PARK_MAX_CHECKS": "1",
             "NOTIFY_CMD": str(_notifier(tmp_path, on_stop))}
    knobs.update(env)
    knobs = {k: v for k, v in knobs.items() if v != ""}
    return run_dev_loop(tmp_path, scen, **knobs)


def test_c1_blocked_without_progress_parks_and_notifies(tmp_path):
    p, calls, sleeps = _cont(tmp_path, [_res("blocked"), _res("blocked"), _res("idle")], MAX_ITERS="0")
    assert p.returncode == 4, p.stderr
    assert len(calls) == 2
    log = _log(tmp_path)
    assert "Sin avance en el estado (1/2)" in log and "APARCADO: 2 pasos sin avanzar" in log
    assert "máx. pasos: 0" in log
    notes = _notes(tmp_path)
    assert len(notes) == 1 and notes[0].startswith("Harness parado") and "RESULT: tl T-001 — blocked" in notes[0]
    blocked = (tmp_path / "repo/.harness/BLOCKED.md").read_text()
    assert "2 pasos sin avanzar" in blocked
    assert sleeps == ["13"]


def test_c2_idle_parks_immediately_instead_of_ending(tmp_path):
    p, calls, _ = _cont(tmp_path, [_res("idle"), _res("idle")])
    assert p.returncode == 4, p.stderr
    assert len(calls) == 1
    assert "APARCADO: nada accionable" in _log(tmp_path)
    assert len(_notes(tmp_path)) == 1


def test_c3_state_change_while_parked_resumes(tmp_path):
    """El usuario arregla el bloqueo (aquí: aparece una rama nueva) y el bucle sigue solo."""
    fix = f'git -C "{tmp_path}/repo" branch arreglo-humano'
    p, calls, _ = _cont(tmp_path, [_res("blocked"), _res("blocked"), _res("idle")], on_stop=fix,
                        PARK_MAX_CHECKS="2")
    assert p.returncode == 4, p.stderr
    assert len(calls) == 3
    log = _log(tmp_path)
    assert "reanudo" in log
    titles = [n.split("|")[0] for n in _notes(tmp_path)]
    assert titles == ["Harness parado: necesita tu ayuda", "Harness reanudado", "Harness parado: necesita tu ayuda"]


def test_c4_waiting_never_counts_as_stall(tmp_path):
    p, calls, sleeps = _cont(tmp_path, [_res("waiting")] * 3 + [_res("idle")])
    assert p.returncode == 4, p.stderr
    assert len(calls) == 4
    assert sleeps == ["7", "7", "7", "13"]
    assert "Sin avance" not in _log(tmp_path)


def test_c5_failures_park_instead_of_exit_2(tmp_path):
    p, calls, _ = _cont(tmp_path, [_res("failed"), _res("failed"), _res("idle")])
    assert p.returncode == 4, p.stderr
    assert len(calls) == 2
    assert "APARCADO: 2 pasos fallidos seguidos" in _log(tmp_path)


def test_c6_stop_while_parked_ends_cleanly(tmp_path):
    stop = f'touch "{tmp_path}/repo/.harness/STOP"'
    p, calls, sleeps = _cont(tmp_path, [_res("idle")], on_stop=stop, PARK_MAX_CHECKS="0")
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1
    assert sleeps == []
    assert "STOP encontrado mientras estaba aparcado" in _log(tmp_path)


def test_c7_runs_from_a_copy_and_removes_it(tmp_path):
    p, _, _ = run_dev_loop(tmp_path, [_res("idle")])
    assert p.returncode == 0, p.stderr
    assert list((tmp_path / "repo/.harness").glob("dev_loop.run.*.sh")) == []


def test_c8_invalid_stall_steps_dies(tmp_path):
    p, calls, _ = _cont(tmp_path, [_res("idle")], STALL_STEPS="0")
    assert p.returncode == 1, p.stderr
    assert calls == []


# ---------------------------------------------------------------- sesión de Claude caducada

_EXPIRED = {"result": "Failed to authenticate: this login reached its time limit", "is_error": True}


def test_c9_auth_expired_parks_and_resumes_when_probe_ok(tmp_path):
    probe = tmp_path / "probe.sh"   # sale 1 la primera vez y 0 la segunda (contador en un fichero)
    probe.write_text(
        "#!/bin/sh\n"
        f'n=$(cat "{tmp_path}/probe.n" 2>/dev/null || echo 0)\n'
        f'echo $((n + 1)) > "{tmp_path}/probe.n"\n'
        '[ "$n" -ge 1 ]\n'
    )
    probe.chmod(0o755)
    _, calls, sleeps = _cont(tmp_path, [_EXPIRED, _res("idle")], AUTH_PROBE_CMD=str(probe), PARK_MAX_CHECKS="2")
    assert len(calls) == 2
    assert sleeps[:2] == ["13", "13"]
    titles = [n.split("|")[0] for n in _notes(tmp_path)]
    assert titles[:2] == ["Harness parado: inicia sesión", "Harness reanudado"]
    assert "claude auth login o CLAUDE_CODE_OAUTH_TOKEN" in _notes(tmp_path)[0]
    assert "fallos seguidos" not in _log(tmp_path)


def test_c10_auth_probe_has_a_timeout(tmp_path):
    """Una sonda AUTH_PROBE_CMD que se cuelga no congela park_auth: vence AUTH_PROBE_TIMEOUT y cuenta como fallo."""
    state = tmp_path / ".harness"
    state.mkdir()
    stubs = ('log() { :; }\nnotify() { :; }\nsleep() { :; }\n'
             f'STATE_DIR="{state}" PARK_SLEEP=0 PARK_MAX_CHECKS=1 AUTH_PROBE_TIMEOUT=1 '
             'AUTH_PROBE_CMD="exec /bin/sleep 30"\n')
    script = stubs + function_source("run_with_timeout") + function_source("park_auth") + "park_auth\n"
    t0 = time.monotonic()
    r = bash(script, env={"PATH": "/usr/bin:/bin", "RWT_FORCE_PERL": "1"})
    assert r.returncode == 4, r.stderr
    assert time.monotonic() - t0 < 15


def test_dl10_auth_expired_without_continuous_exits_5(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_EXPIRED, _res("idle")])
    assert p.returncode == 5 and len(calls) == 1
    assert "Sesión de Claude caducada" in _log(tmp_path)


def test_dl11_stray_non_json_auth_lines_without_result_exit_5(tmp_path):
    fn = function_source("classify_result")
    log = tmp_path / "s.jsonl"
    log.write_text("Failed to authenticate: expired\n")
    assert bash(fn + f'classify_result "{log}"').stdout.strip() == "auth:"
    log.write_text('{"type": "result", "result": "hecho\\nRESULT: tl T-001 — ok\\nFailed to authenticate"}\n')
    assert bash(fn + f'classify_result "{log}"').stdout.strip() == "ok"
