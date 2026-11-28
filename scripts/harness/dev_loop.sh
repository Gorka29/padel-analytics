#!/usr/bin/env bash
# Bucle de desarrollo autónomo con Claude Code (suscripción Max, modo headless).
#
# Cada iteración = una sesión nueva de `claude -p "/next-task T-XXX"` que implementa
# UNA tarea del backlog, pasa el gate (hook Stop) y hace commit en la rama del harness.
#
# Uso:
#   scripts/harness/dev_loop.sh                 # hasta acabar tareas elegibles o MAX_ITERS
#   MAX_ITERS=3 scripts/harness/dev_loop.sh
#   ALLOW_TAGS=gpu scripts/harness/dev_loop.sh  # incluir tareas #gpu (en un pod con GPU)
#   touch .harness/STOP                         # parar limpiamente tras la iteración actual
#
# Variables:
#   MAX_ITERS (10)  ITER_TIMEOUT (3600 s)  MAX_FAILS (2 seguidos)
#   BRANCH (auto/dev)  PUSH (0|1)  MODEL (vacío = el de la cuenta)
#   PERMISSION_MODE (acceptEdits | auto | bypassPermissions — este último sólo en Docker)
#   LIMIT_SLEEP (1800 s, espera si se agota la ventana de uso de Max y no se sabe cuándo vuelve)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MAX_ITERS="${MAX_ITERS:-10}"
ITER_TIMEOUT="${ITER_TIMEOUT:-3600}"
MAX_FAILS="${MAX_FAILS:-2}"
BRANCH="${BRANCH:-auto/dev}"
PUSH="${PUSH:-0}"
MODEL="${MODEL:-}"
PERMISSION_MODE="${PERMISSION_MODE:-acceptEdits}"
LIMIT_SLEEP="${LIMIT_SLEEP:-1800}"
ALLOW_TAGS="${ALLOW_TAGS:-}"
STATE_DIR="$ROOT/.harness"
LOG_DIR="$STATE_DIR/logs"
mkdir -p "$LOG_DIR"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$STATE_DIR/dev_loop.log"; }
die() { log "ERROR: $*"; exit 1; }

# ---------------------------------------------------------------- comprobaciones
command -v claude >/dev/null || die "No encuentro 'claude'. Instala Claude Code: npm i -g @anthropic-ai/claude-code"
if [ -n "${ANTHROPIC_API_KEY:-}" ] && [ "${ALLOW_API_KEY:-0}" != "1" ]; then
  die "ANTHROPIC_API_KEY está definida: Claude Code facturaría por API en vez de usar tu suscripción Max. Haz 'unset ANTHROPIC_API_KEY' (o ALLOW_API_KEY=1 si de verdad quieres API)."
fi
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ ! -d "$HOME/.claude" ]; then
  die "Sin sesión de Claude. Ejecuta 'claude' y haz /login con tu cuenta Max, o genera un token con 'claude setup-token' y expórtalo como CLAUDE_CODE_OAUTH_TOKEN."
fi
if [ "$PERMISSION_MODE" = "bypassPermissions" ] && [ ! -f /.dockerenv ] && [ "${I_KNOW_WHAT_I_AM_DOING:-0}" != "1" ]; then
  die "bypassPermissions sólo dentro del contenedor del harness (docker/Dockerfile.harness)."
fi
[ -x .venv/bin/pytest ] || { log "Creando .venv"; python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"; }

# ---------------------------------------------------------------- rama de trabajo
if [ -n "$(git status --porcelain)" ]; then
  die "El árbol de trabajo tiene cambios sin confirmar. Haz commit o stash antes de lanzar el harness."
fi
if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
  git switch -q "$BRANCH"
else
  git switch -q -c "$BRANCH"
fi
log "Rama: $BRANCH  modo: $PERMISSION_MODE  máx. iteraciones: $MAX_ITERS  etiquetas: ${ALLOW_TAGS:-ninguna}"

# ---------------------------------------------------------------- utilidades
task_status() { grep -E "^- \[.\] $1 " docs/ROADMAP.md | sed -E 's/^- \[(.)\].*/\1/'; }

# Devuelve: ok | limit:<epoch o vacío> | error:<mensaje>
classify_result() {
  python3 - "$1" <<'PY'
import json, re, sys
res = None
for line in open(sys.argv[1], errors="ignore"):
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if ev.get("type") == "result":
        res = ev
if res is None:
    print("error:sin evento result (¿timeout o caída?)"); sys.exit()
text = str(res.get("result", "")) + " " + str(res.get("subtype", ""))
m = re.search(r"usage limit reached\|(\d+)", text, re.I)
if m:
    print(f"limit:{m.group(1)}")
elif re.search(r"(usage|rate) limit|limit reached|out of extra usage", text, re.I):
    print("limit:")
elif res.get("is_error"):
    print("error:" + text.strip()[:200])
else:
    print("ok")
PY
}

summary_line() {
  python3 - "$1" <<'PY'
import json, sys
for line in open(sys.argv[1], errors="ignore"):
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if ev.get("type") == "result":
        r = str(ev.get("result", ""))
        last = [l for l in r.splitlines() if l.startswith("RESULT:")]
        print((last[-1] if last else r.strip().splitlines()[-1] if r.strip() else "")[:300])
        print(f"turnos={ev.get('num_turns')} duración={round(ev.get('duration_ms', 0)/60000, 1)} min")
PY
}

# ---------------------------------------------------------------- bucle
fails=0
for ((i = 1; i <= MAX_ITERS; i++)); do
  [ -f "$STATE_DIR/STOP" ] && { log "STOP encontrado. Fin."; rm -f "$STATE_DIR/STOP"; break; }

  task=$(scripts/harness/backlog.py next ${ALLOW_TAGS:+--allow "$ALLOW_TAGS"} || true)
  [ -z "$task" ] && { log "No quedan tareas elegibles. Fin."; break; }

  before_head=$(git rev-parse HEAD)
  logfile="$LOG_DIR/$(date +%Y%m%d-%H%M%S)-it$i-$task.jsonl"
  log "Iteración $i: $task → $logfile"

  args=(-p "/next-task $task" --permission-mode "$PERMISSION_MODE" --output-format stream-json --verbose)
  [ -n "$MODEL" ] && args+=(--model "$MODEL")
  set +e
  timeout --signal=INT "$ITER_TIMEOUT" claude "${args[@]}" > "$logfile" 2>&1
  rc=$?
  set -e

  verdict=$(classify_result "$logfile")
  case "$verdict" in
    limit:*)
      reset="${verdict#limit:}"
      now=$(date +%s)
      wait_s=$LIMIT_SLEEP
      [ -n "$reset" ] && [ "$reset" -gt "$now" ] && wait_s=$((reset - now + 60))
      log "Límite de uso de la suscripción alcanzado. Espero $((wait_s / 60)) min y repito $task."
      # deshacer cambios a medias de la iteración interrumpida
      git reset -q --hard "$before_head"; git clean -qfd -e .harness -e .venv
      sleep "$wait_s"
      ((i--)) || true
      continue
      ;;
    error:*)
      log "Iteración con error (rc=$rc): ${verdict#error:}"
      ;;
  esac
  summary_line "$logfile" | while read -r l; do log "  $l"; done

  # ¿Hubo progreso real? commit nuevo y la tarea dejó de estar pendiente.
  st=$(task_status "$task")
  if [ "$(git rev-parse HEAD)" != "$before_head" ] && [ "$st" != " " ]; then
    fails=0
    log "  $task → estado [$st], commit $(git rev-parse --short HEAD)"
    if [ -n "$(git status --porcelain)" ]; then
      log "  Aviso: quedaron cambios sin confirmar; se descartan."
      git reset -q --hard HEAD; git clean -qfd -e .harness -e .venv
    fi
    if [ "$PUSH" = "1" ]; then
      for n in 1 2 3 4; do git push -q -u origin "$BRANCH" && break; sleep $((2 ** n)); done
    fi
  else
    fails=$((fails + 1))
    log "  Sin progreso en $task (fallos seguidos: $fails/$MAX_FAILS). Revirtiendo cambios a medias."
    git reset -q --hard "$before_head"; git clean -qfd -e .harness -e .venv
    if [ "$fails" -ge "$MAX_FAILS" ]; then
      log "Demasiados fallos seguidos. Paro para revisión humana (mira $logfile)."
      exit 2
    fi
  fi
done

log "Resumen: $(scripts/harness/backlog.py summary | head -1)"
