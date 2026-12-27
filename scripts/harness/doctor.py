#!/usr/bin/env python3
"""Salud del harness: lista PASS/WARN/FAIL. Sólo lee; nunca arregla nada.

  doctor.py [--offline] [--json]

Comprueba: configuración `.claude/harness.json` válida; `.venv` con pytest, ruff, xdist y pytest-timeout; ROADMAP legible y sprint
válido (si existe); agentes y comandos que nombra la metodología; especialistas configurados; que las rutas
que cita `CLAUDE.md` existen; hooks PreToolUse/Stop registrados en `.claude/settings.json`; guard propuesto
pendiente de aplicar; `.harness/` ignorado por git; y, sin --offline, gh autenticado, el repo accesible y
que cada check requerido haya corrido en la base. Salida: 0 sin FAIL; 1 con algún FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import harnesslib as hl

AGENTS = ["product-owner", "tech-lead", "developer", "adversarial-reviewer", "qa-engineer", "pr-reviewer",
          "infra-engineer"]
COMMANDS = ["sprint", "po", "tl", "dev", "qa", "pr-review", "infra", "doctor", "status"]


def check_claude_md_paths(text: str, root: Path) -> list[str]:
    """Rutas entre comillas invertidas de CLAUDE.md que no existen (p. ej. una doc movida)."""
    missing = []
    for m in re.finditer(r"`((?:src|docs|scripts|configs|tests)/[^`\s*]+)`", text):
        rel = m[1].rstrip("/")
        if "XXX" in rel or rel == hl.SPRINT_REL:  # plantillas y el sprint (lo comprueba el check `sprint`)
            continue
        if (root / f"{rel}.example").exists():  # fichero local por diseño (secretos), versionado como .example
            continue
        if not (root / rel).exists():
            missing.append(rel)
    return sorted(set(missing))


def _imports(py: Path, module: str) -> bool:
    """El python del venv importa `module` (sin heredar PYTHONPATH/PYTHONHOME)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    try:
        p = subprocess.run([str(py), "-c", f"import {module}"], env=env, check=False, capture_output=True,
                           timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def run_checks(root: Path, offline: bool, run: hl.Runner | None = None) -> list[dict]:
    out = []

    def r(status, cid, detail=""):
        out.append({"status": status, "id": cid, "detail": detail})

    cfg = None
    try:
        cfg = hl.load_config(root)
        r("PASS", "config", hl.CONFIG_REL)
    except hl.Refusal as e:
        r("FAIL", "config", e.reason)

    for tool in ("pytest", "ruff"):
        ok = (root / ".venv/bin" / tool).exists()
        r("PASS" if ok else "FAIL", f"venv-{tool}", "" if ok else "crea el venv: python3 -m venv .venv && "
          ".venv/bin/pip install -e '.[dev]'")

    # T-257: el gate corre con `-n auto`; sin xdist pytest falla con «unrecognized arguments: -n»
    py = root / ".venv/bin/python"
    if py.exists():
        ok = _imports(py, "xdist")
        r("PASS" if ok else "FAIL", "venv-xdist", "" if ok else "falta pytest-xdist en .venv: "
          ".venv/bin/pip install -e \".[dev]\"")
        # T-304: sin pytest-timeout el tope por test es un aviso de ini y SC5 falla
        ok = _imports(py, "pytest_timeout")
        r("PASS" if ok else "FAIL", "venv-timeout", "" if ok else "falta pytest-timeout en .venv: "
          ".venv/bin/pip install -e \".[dev]\"")

    roadmap = root / hl.ROADMAP_REL
    try:
        tasks = hl.backlog.parse(roadmap.read_text())
        r("PASS" if tasks else "FAIL", "roadmap", f"{len(tasks)} tareas")
    except OSError:
        r("FAIL", "roadmap", "no se puede leer")
    sprint_path = root / hl.SPRINT_REL
    try:
        sp = hl.load_sprint(sprint_path.read_text() if sprint_path.exists() else None)
        r("PASS" if sp else "WARN", "sprint", f"sprint {sp['id']} hasta {sp['end']}" if sp
          else "no hay sprint: el primer /sprint ejecutará `po plan`")
    except hl.Refusal as e:
        r("FAIL", "sprint", e.reason)

    for name in AGENTS:
        ok = (root / ".claude/agents" / f"{name}.md").exists()
        r("PASS" if ok else "FAIL", f"agent-{name}", "" if ok else "falta .claude/agents/" + name + ".md")
    for name in COMMANDS:
        ok = (root / ".claude/commands" / f"{name}.md").exists()
        r("PASS" if ok else "FAIL", f"command-{name}", "" if ok else "falta .claude/commands/" + name + ".md")
    for spec in (cfg or {}).get("specialists", []):
        ok = (root / ".claude/agents" / f"{spec['agent']}.md").exists()
        r("PASS" if ok else "FAIL", f"specialist-{spec['agent']}", "" if ok else "agente inexistente")

    claude_md = root / "CLAUDE.md"
    if claude_md.exists():
        missing = check_claude_md_paths(claude_md.read_text(), root)
        r("WARN" if missing else "PASS", "claude-md-paths", ", ".join(missing))

    settings = root / ".claude/settings.json"
    try:
        st = json.loads(settings.read_text())
        hooks = st.get("hooks", {})
        has_guard = any("guard_bash" in h.get("command", "") for e in hooks.get("PreToolUse", [])
                        for h in e.get("hooks", []))
        has_stop = any("stop_gate" in h.get("command", "") for e in hooks.get("Stop", [])
                       for h in e.get("hooks", []))
        r("PASS" if has_guard else "FAIL", "hook-guard", "" if has_guard else "PreToolUse guard_bash no registrado")
        r("PASS" if has_stop else "FAIL", "hook-stop", "" if has_stop else "Stop stop_gate no registrado")
        deny = st.get("permissions", {}).get("deny", [])
        merged = "Bash(gh pr merge:*)" in deny
        r("PASS" if merged else "WARN", "settings-deny-merge",
          "" if merged else "falta deny de `gh pr merge`: aplica scripts/harness/apply_guard_update.sh (humano)")
    except (OSError, ValueError):
        r("FAIL", "settings", ".claude/settings.json ilegible")

    cur, prop = root / "scripts/harness/hooks/guard_bash.py", root / "scripts/harness/proposed/guard_bash.py"
    if prop.exists():
        same = cur.exists() and cur.read_bytes() == prop.read_bytes()
        r("PASS" if same else "WARN", "guard-up-to-date", "" if same else
          "hay un guard propuesto sin aplicar: scripts/harness/apply_guard_update.sh (humano)")

    draft = root / "scripts/harness/guard_drafts/guard_bash.py"
    if draft.exists():
        promoted = prop.exists() and prop.read_bytes() == draft.read_bytes()
        r("PASS" if promoted else "WARN", "guard-draft-pending", "" if promoted else
          "borrador de guarda sin promover: revísalo y muévelo a proposed/ (persona)")

    gi = root / ".gitignore"
    ignored = gi.exists() and re.search(r"^\.harness/?$", gi.read_text(), re.MULTILINE)
    r("PASS" if ignored else "FAIL", "gitignore-harness", "" if ignored else ".harness/ debe estar en .gitignore")

    if offline:
        r("WARN", "github", "omitido (--offline)")
        return out
    if not shutil.which("gh"):
        r("FAIL", "gh", "gh no está instalado: ship_pr, merge_pr y el sprint lo necesitan")
        return out
    run = run or hl.Runner(root)
    try:
        account = hl.gh_account(run)
        r("PASS", "gh-auth", account)
    except hl.Refusal as e:
        r("FAIL", "gh-auth", e.reason)
        return out
    if cfg:
        repo = cfg["repo"]["github"]
        try:
            run.gh_json("repo", "view", repo, "--json", "name")
            r("PASS", "repo", repo)
            head = run.run(["gh", "api", f"repos/{repo}/commits/{cfg['repo']['baseBranch']}", "--jq",
                            ".sha"]).strip()
            seen = hl.required_checks_at(run, repo, head, cfg["ci"]["requiredChecks"])
            for name in cfg["ci"]["requiredChecks"]:
                r("PASS" if name in seen else "FAIL", f"check-{name}",
                  "" if name in seen else "nunca ha corrido en la base: revisa ci.requiredChecks")
        except hl.Refusal as e:
            r("FAIL", "repo", e.reason)
    return out


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    res = run_checks(hl.ROOT, a.offline)
    order = {"FAIL": 0, "WARN": 1, "PASS": 2}
    res.sort(key=lambda x: order[x["status"]])
    if a.json:
        hl.print_json(res)
    else:
        for x in res:
            print(f"{x['status']:4}  {x['id']}" + (f" — {x['detail']}" if x["detail"] else ""))
    fails = sum(x["status"] == "FAIL" for x in res)
    print(f"doctor: {fails} FAIL" if fails else "doctor: sin FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
