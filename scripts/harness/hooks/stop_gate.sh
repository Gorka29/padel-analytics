#!/usr/bin/env bash
# Hook Stop: no deja que Claude termine con el gate rojo.
# Exit 2 => el mensaje de stderr vuelve a Claude y la sesión continúa para arreglarlo.
set -uo pipefail
cd "${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel)}"

input="$(cat)"
# Evitar bucles infinitos: si ya estamos continuando por este hook, no volver a bloquear
# más de lo necesario (el contador lo limita a N reintentos por sesión).
session=$(printf '%s' "$input" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("session_id","x"))' 2>/dev/null || echo x)
counter="/tmp/padel-stop-gate-$session"
tries=$(cat "$counter" 2>/dev/null || echo 0)
if [ "$tries" -ge "${STOP_GATE_MAX_RETRIES:-3}" ]; then
  echo "stop_gate: se alcanzó el máximo de reintentos ($tries); se deja terminar." >&2
  exit 0
fi

# Sólo si hay cambios en código o tests
if [ -z "$(git status --porcelain -- src tests pyproject.toml 2>/dev/null)" ] \
   && [ -z "$(git diff HEAD~1 --name-only -- src tests 2>/dev/null | head -1)" ]; then
  exit 0
fi

PY=.venv/bin
[ -x "$PY/pytest" ] || { echo "stop_gate: falta .venv (pip install -e '.[dev]')" >&2; exit 0; }

fail=0
out=$("$PY/pytest" -m "not gpu and not e2e" -x -q 2>&1); rc=$?
# rc 5 = no se recogió ningún test: no es fallo
if [ $rc -ne 0 ] && [ $rc -ne 5 ]; then fail=1; fi
if [ -x "$PY/ruff" ]; then
  lint=$("$PY/ruff" check src tests 2>&1) || fail=1
fi

if [ $fail -eq 1 ]; then
  echo $((tries + 1)) > "$counter"
  {
    echo "GATE ROJO: no puedes terminar todavía. Arregla el código (no los tests) y vuelve a intentarlo."
    echo "--- pytest ---"; printf '%s\n' "$out" | tail -40
    [ -n "${lint:-}" ] && { echo "--- ruff ---"; printf '%s\n' "$lint" | tail -20; }
  } >&2
  exit 2
fi
rm -f "$counter"
exit 0
