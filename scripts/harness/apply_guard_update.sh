#!/usr/bin/env bash
# Aplica las guardas propuestas (tarea #human). Lo ejecuta UNA PERSONA, nunca el agente:
#   - copia scripts/harness/proposed/guard_bash.py sobre scripts/harness/hooks/guard_bash.py
#   - fusiona scripts/harness/proposed/settings.patch.json en .claude/settings.json
#     (añade allow/deny; nunca quita entradas deny existentes)
# Revisa antes el diff:  git diff --no-index scripts/harness/hooks/guard_bash.py scripts/harness/proposed/guard_bash.py
set -euo pipefail
if [ -n "${CLAUDECODE:-}" ] || [ -n "${CLAUDE_CODE_ENTRYPOINT:-}" ]; then
  echo "apply_guard_update: lo ejecuta una persona, no Claude Code." >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
python3 - <<'PY'
import json
from pathlib import Path
s = Path(".claude/settings.json")
patch = json.loads(Path("scripts/harness/proposed/settings.patch.json").read_text())
cfg = json.loads(s.read_text())
perm = cfg.setdefault("permissions", {})
for key in ("allow", "ask", "deny"):
    cur = perm.setdefault(key, [])
    for rule in patch.get("remove", {}).get(key, []):
        if key == "deny":
            raise SystemExit("el parche no puede quitar reglas deny")
        if rule in cur:
            cur.remove(rule)
    for rule in patch.get("add", {}).get(key, []):
        if rule not in cur:
            cur.append(rule)
s.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
print("settings.json actualizado")
PY
cp scripts/harness/proposed/guard_bash.py scripts/harness/hooks/guard_bash.py
echo "guard_bash.py actualizado. Comprueba con: .venv/bin/python scripts/harness/doctor.py --offline"
