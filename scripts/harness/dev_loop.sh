#!/usr/bin/env bash
# Bucle de desarrollo autónomo con Claude Code (suscripción Max, modo headless).
#
# Cada iteración = una sesión nueva de `claude -p "/sprint next"`: el orquestador toma la foto
# (snapshot.py), aplica la tabla de decisión y ejecuta UN paso de un rol (PO, TL, dev, QA, revisión,
# infra o merge con merge_pr.py). Metodología: docs/harness/METHODOLOGY.md. El push lo hace
# ship_pr.py (con el gate) y el merge merge_pr.py (con sus gates); este script no sube ni mergea nada.
#
# Uso:
#   scripts/harness/dev_loop.sh                 # hasta que no haya nada accionable o MAX_ITERS pasos
#   MAX_ITERS=3 scripts/harness/dev_loop.sh
#   ALLOW_TAGS=gpu scripts/harness/dev_loop.sh  # incluir tareas #gpu (en un pod con GPU)
#   touch .harness/STOP                         # parar limpiamente tras la iteración actual
#
# Variables:
#   MAX_ITERS (10 pasos)  ITER_TIMEOUT (3600 s)  MAX_FAILS (2 seguidos)  WAIT_SLEEP (300 s, checks pendientes)
#   MODEL (vacío = el de la cuenta)
#   PERMISSION_MODE (acceptEdits | auto | bypassPermissions — este último sólo en Docker)
#   LIMIT_SLEEP (1800 s, espera si se agota la ventana de uso de Max y no se sabe cuándo vuelve)
#   WEEKLY_TURN_BUDGET (vacío = sin límite) turnos máximos en los últimos 7 días según .harness/ledger.csv;
#     al alcanzarlo no se arranca otro paso y el script sale con código 3 (0 normal, 1 error, 2 fallos seguidos).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MAX_ITERS="${MAX_ITERS:-10}"
ITER_TIMEOUT="${ITER_TIMEOUT:-3600}"
MAX_FAILS="${MAX_FAILS:-2}"
MODEL="${MODEL:-}"
PERMISSION_MODE="${PERMISSION_MODE:-acceptEdits}"
LIMIT_SLEEP="${LIMIT_SLEEP:-1800}"
ALLOW_TAGS="${ALLOW_TAGS:-}"
WEEKLY_TURN_BUDGET="${WEEKLY_TURN_BUDGET:-}"
STATE_DIR="$ROOT/.harness"
LOG_DIR="$STATE_DIR/logs"
LEDGER="$STATE_DIR/ledger.csv"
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

# ---------------------------------------------------------------- salud y árbol limpio
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  die "El árbol de trabajo tiene cambios rastreados sin confirmar. Haz commit o stash antes de lanzar el harness."
fi
.venv/bin/python scripts/harness/doctor.py --offline >"$LOG_DIR/doctor.txt" 2>&1 \
  || die "doctor.py --offline tiene FAIL (mira $LOG_DIR/doctor.txt o ejecuta /doctor)."
if [ -n "$WEEKLY_TURN_BUDGET" ]; then
  case "$WEEKLY_TURN_BUDGET" in
    *[!0-9]*|0) die "WEEKLY_TURN_BUDGET debe ser un entero positivo (recibido: «${WEEKLY_TURN_BUDGET}»)." ;;
  esac
fi
log "Modo: $PERMISSION_MODE  máx. pasos: $MAX_ITERS  etiquetas: ${ALLOW_TAGS:-ninguna}"

# ---------------------------------------------------------------- utilidades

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

# Primera línea: la última línea `RESULT:` de TODOS los eventos `result` del paso (una sesión `claude -p` emite
# varios si el orquestador deja subagentes en segundo plano); si no hay ninguna, el último texto. Segunda línea:
# turnos y duración sumados de todos los eventos.
summary_line() {
  python3 - "$1" <<'PY'
import json, sys
texts, turns, dur = [], 0, 0
for line in open(sys.argv[1], errors="ignore"):
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if isinstance(ev, dict) and ev.get("type") == "result":
        texts.append(str(ev.get("result", "")))
        turns += ev.get("num_turns") or 0
        dur += ev.get("duration_ms") or 0
if texts:
    results = [l for t in texts for l in t.splitlines() if l.startswith("RESULT:")]
    lasts = [t.strip().splitlines()[-1] for t in texts if t.strip()]
    print((results[-1] if results else lasts[-1] if lasts else "")[:300])
    print(f"turnos={turns} duración={round(dur / 60000, 1)} min eventos_result={len(texts)}")
PY
}

# Añade una fila a .harness/ledger.csv (ledger.py). Un fallo al escribir avisa pero nunca para el bucle.
ledger_append() {
  python3 scripts/harness/ledger.py append --file "$LEDGER" --step "$1" --verdict "$2" ${3:+--log "$3"} \
    || log "  AVISO: no pude escribir en ledger.csv"
  return 0
}

# ---------------------------------------------------------------- bucle
# Nunca se borra trabajo: si un paso deja cambios RASTREADOS sin confirmar, se guardan en un stash con
# nombre. Los ficheros sin seguimiento no se tocan nunca (pueden ser del usuario: clones, notas, datos).
save_leftovers() {
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    local name
    name="harness: paso $1 interrumpido $(date '+%F %T')"
    git stash push -q -m "${name}" || true
    log "  Cambios rastreados sin confirmar guardados en el stash «${name}» (git stash list)."
  fi
  return 0
}

# macOS no trae `timeout` (GNU coreutils): se usa `gtimeout` (brew install coreutils) o, si no, perl.
# Al vencer el plazo se envía INT (como `timeout --signal=INT`), y KILL 10 s después; sale con 124.
run_with_timeout() {
  local secs=$1
  shift
  if [ -z "${RWT_FORCE_PERL:-}" ] && command -v timeout >/dev/null 2>&1; then
    timeout --signal=INT "$secs" "$@"
  elif [ -z "${RWT_FORCE_PERL:-}" ] && command -v gtimeout >/dev/null 2>&1; then
    gtimeout --signal=INT "$secs" "$@"
  else
    perl -MPOSIX=WNOHANG -e '
      my $secs = shift @ARGV;
      my $pid = fork() // die "fork: $!";
      if ($pid == 0) { exec { $ARGV[0] } @ARGV or exit 127 }
      local $SIG{ALRM} = sub {
        kill "INT", $pid;
        for (1 .. 10) { exit 124 if waitpid($pid, WNOHANG) > 0; sleep 1 }
        kill "KILL", $pid; waitpid($pid, 0); exit 124;
      };
      alarm $secs;
      waitpid($pid, 0);
      exit($? & 127 ? 128 + ($? & 127) : $? >> 8);
    ' "$secs" "$@"
  fi
}

fails=0
final_rc=0
for ((i = 1; i <= MAX_ITERS; i++)); do
  [ -f "$STATE_DIR/STOP" ] && { log "STOP encontrado. Fin."; rm -f "$STATE_DIR/STOP"; break; }

  if [ -n "$WEEKLY_TURN_BUDGET" ]; then
    used=$(python3 scripts/harness/ledger.py turns --file "$LEDGER" --days 7) || used=""
    case "$used" in
      ""|*[!0-9]*) die "No pude leer el consumo de ledger.csv con WEEKLY_TURN_BUDGET definido (no gasto a ciegas)." ;;
    esac
    if [ "$used" -ge "$WEEKLY_TURN_BUDGET" ]; then
      log "Presupuesto semanal de turnos agotado (${used}/${WEEKLY_TURN_BUDGET} en 7 días). Fin."
      ledger_append "$i" budget ""
      final_rc=3
      break
    fi
  fi

  logfile="$LOG_DIR/$(date +%Y%m%d-%H%M%S)-step$i.jsonl"
  log "Paso $i → $logfile"
  args=(-p "/sprint next ${ALLOW_TAGS:+--allow $ALLOW_TAGS}" --permission-mode "$PERMISSION_MODE"
        --output-format stream-json --verbose)
  [ -n "$MODEL" ] && args+=(--model "$MODEL")
  set +e
  run_with_timeout "$ITER_TIMEOUT" claude "${args[@]}" > "$logfile" 2>&1
  rc=$?
  set -e

  verdict=$(classify_result "$logfile")
  case "$verdict" in
    limit:*)
      reset="${verdict#limit:}"
      now=$(date +%s)
      wait_s=$LIMIT_SLEEP
      [ -n "$reset" ] && [ "$reset" -gt "$now" ] && wait_s=$((reset - now + 60))
      ledger_append "$i" limit "$logfile"
      save_leftovers "$i"
      log "Límite de uso de la suscripción alcanzado. Espero $((wait_s / 60)) min y repito el paso."
      sleep "$wait_s"
      ((i--)) || true
      continue
      ;;
    error:*)
      log "Paso con error (rc=$rc): ${verdict#error:}"
      ;;
  esac
  summary_line "$logfile" | while read -r l; do log "  $l"; done
  result=$(summary_line "$logfile" | head -1)
  case "$result" in
    *"— idle"*)    v=idle ;;
    *"— locked"*)  v=locked ;;
    *"— ok"*)      v=ok ;;
    *"— waiting"*) v=waiting ;;
    *"— blocked"*) v=blocked ;;
    *)             v=failed ;;
  esac
  ledger_append "$i" "$v" "$logfile"

  case "$result" in
    *"— idle"*)   log "Nada accionable. Fin."; break ;;
    *"— locked"*) log "Otra ejecución tiene el bloqueo del sprint. Fin."; break ;;
    *"— ok"*|*"— waiting"*|*"— blocked"*)
      fails=0
      [[ "$result" == *"— waiting"* ]] && sleep "${WAIT_SLEEP:-300}"
      ;;
    *)
      fails=$((fails + 1))
      save_leftovers "$i"
      log "  Paso sin RESULT válido o fallido (fallos seguidos: $fails/$MAX_FAILS)."
      if [ "$fails" -ge "$MAX_FAILS" ]; then
        log "Demasiados fallos seguidos. Paro para revisión humana (mira $logfile)."
        exit 2
      fi
      ;;
  esac
  [ -n "$(git status --porcelain --untracked-files=no)" ] && save_leftovers "$i"
done

log "Resumen: $(scripts/harness/backlog.py summary | head -1)"
exit "$final_rc"
