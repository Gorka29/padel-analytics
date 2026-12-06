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
#   CONTINUOUS=1 scripts/harness/dev_loop.sh    # modo continuo: sin límite de pasos; si se atasca, avisa y espera
#
# Modo continuo (CONTINUOUS=1): MAX_ITERS por defecto 0 (sin límite). Tras cada paso se compara una huella del
# estado (snapshot.py: sprint, ROADMAP, diseños, PR, base y fila sugerida; más las ramas de git). Si STALL_STEPS
# pasos seguidos no la cambian (salvo `waiting`), si no hay nada accionable (`idle`) o si se llega a MAX_FAILS
# fallos seguidos, el bucle se APARCA: notifica (macOS y, con NTFY_TOPIC, ntfy.sh), escribe .harness/BLOCKED.md y
# comprueba la huella cada PARK_SLEEP s; en cuanto cambia (has arreglado algo), avisa y sigue solo.
#
# Variables:
#   MAX_ITERS (10 pasos; 0 = sin límite)  ITER_TIMEOUT (3600 s)  MAX_FAILS (2 seguidos)  WAIT_SLEEP (300 s, checks pendientes)
#   CONTINUOUS (0)  STALL_STEPS (2)  PARK_SLEEP (900 s)  PARK_MAX_CHECKS (0 = sin límite; sale con 4 al agotarse)
#   NOTIFY_CMD (orden propia: recibe título y mensaje)  NTFY_TOPIC (tema de ntfy.sh para el móvil; vacío = no)
#   MODEL (vacío = el de la cuenta)
#   PERMISSION_MODE (acceptEdits | auto | bypassPermissions — este último sólo en Docker)
#   AUTH_PROBE_CMD (claude auth status: sale con 0 si la sesión vale; el modo continuo la comprueba aparcado)
#   AUTH_PROBE_TIMEOUT (60 s: plazo de cada sonda; si vence, la sesión sigue contando como caducada)
#   LIMIT_SLEEP (1800 s, espera si se agota la ventana de uso de Max y no se sabe cuándo vuelve)
#   WEEKLY_TURN_BUDGET (vacío = sin límite) turnos máximos en los últimos 7 días según .harness/ledger.csv;
#     al alcanzarlo no se arranca otro paso y el script sale con código 3 (0 normal, 1 error, 2 fallos seguidos, 4 aparcado sin cambios, 5 sesión de Claude caducada).
set -euo pipefail

ROOT="${DEV_LOOP_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"

# Cada paso cambia de rama y bash lee el script a trozos mientras corre: si la versión de este fichero difiere
# entre ramas, el bucle ejecutaría una mezcla. Se ejecuta siempre una copia fuera del árbol versionado.
if [ -z "${DEV_LOOP_COPY:-}" ]; then
  mkdir -p "$ROOT/.harness"
  copy="$ROOT/.harness/dev_loop.run.$$.sh"
  cp "$0" "$copy"
  DEV_LOOP_COPY="$copy" DEV_LOOP_ROOT="$ROOT" exec bash "$copy" "$@"
fi
trap 'rm -f "$DEV_LOOP_COPY"' EXIT

CONTINUOUS="${CONTINUOUS:-0}"
if [ "$CONTINUOUS" = "1" ]; then
  MAX_ITERS="${MAX_ITERS:-0}"
else
  MAX_ITERS="${MAX_ITERS:-10}"
fi
STALL_STEPS="${STALL_STEPS:-2}"
PARK_SLEEP="${PARK_SLEEP:-900}"
PARK_MAX_CHECKS="${PARK_MAX_CHECKS:-0}"
ITER_TIMEOUT="${ITER_TIMEOUT:-3600}"
MAX_FAILS="${MAX_FAILS:-2}"
MODEL="${MODEL:-}"
PERMISSION_MODE="${PERMISSION_MODE:-acceptEdits}"
LIMIT_SLEEP="${LIMIT_SLEEP:-1800}"
AUTH_PROBE_CMD="${AUTH_PROBE_CMD:-claude auth status}"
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
for n in MAX_ITERS STALL_STEPS PARK_SLEEP PARK_MAX_CHECKS; do
  case "${!n}" in
    ""|*[!0-9]*) die "$n debe ser un entero >= 0 (recibido: «${!n}»)." ;;
  esac
done
[ "$STALL_STEPS" -ge 1 ] || die "STALL_STEPS debe ser >= 1."
log "Modo: $PERMISSION_MODE  máx. pasos: $MAX_ITERS  etiquetas: ${ALLOW_TAGS:-ninguna}  continuo: $CONTINUOUS"

# ---------------------------------------------------------------- utilidades

# Devuelve: ok | auth: | limit:<epoch o vacío> | error:<mensaje>. Misma regla que `classify_log` (lanes_core.py):
# `auth` sólo sin evento `result` (líneas sueltas que no son JSON) o con el ÚLTIMO `result` en error; `limit` sólo
# si el ÚLTIMO `result` no trae ninguna línea `RESULT:` con veredicto válido.
classify_result() {
  python3 - "$1" <<'PY'
import json, re, sys
AUTH = re.compile(r"Failed to authenticate|claude auth login|setup-token")
VERDICT = re.compile(r"—\s*(idle|locked|ok|waiting|blocked|stale)\b")
results, stray = [], []
for line in open(sys.argv[1], errors="ignore").read().splitlines():
    try:
        ev = json.loads(line)
    except ValueError:
        stray.append(line)
        continue
    if isinstance(ev, dict) and ev.get("type") == "result":
        results.append(ev)
    elif not isinstance(ev, dict):
        stray.append(line)
if not results:
    if AUTH.search("\n".join(stray)):
        print("auth:")
    else:
        print("error:sin evento result (¿timeout o caída?)")
    sys.exit()
res = results[-1]
body = str(res.get("result", ""))
text = body + " " + str(res.get("subtype", ""))
if res.get("is_error") and AUTH.search(text):
    print("auth:"); sys.exit()
valid = any(VERDICT.search(l) for l in body.splitlines() if l.startswith("RESULT:"))
m = None if valid else re.search(r"usage limit reached\|(\d+)", text, re.I)
if m:
    print(f"limit:{m.group(1)}")
elif not valid and re.search(r"(usage|rate) limit|limit reached|out of extra usage", text, re.I):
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

# ---------------------------------------------------------------- modo continuo

# Huella del estado que un paso puede cambiar: ramas de git (sin stashes: guardar restos no es avanzar) y, si
# existe snapshot.py, sus hechos estables y la fila sugerida. Nunca falla: un error deja su propia marca.
fingerprint() {
  {
    git for-each-ref --format='%(refname) %(objectname)' refs/heads refs/remotes 2>/dev/null || true
    if [ -f scripts/harness/snapshot.py ] && [ -x .venv/bin/python ]; then
      .venv/bin/python scripts/harness/snapshot.py --json ${ALLOW_TAGS:+--allow "$ALLOW_TAGS"} 2>/dev/null \
        | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except ValueError:
    print("snapshot-error"); sys.exit()
f = d.get("facts", {})
keep = {k: f.get(k) for k in ("sprint", "designs", "prs", "base", "trackedChanges")}
keep["roadmap"] = [(t.get("id"), t.get("status")) for t in f.get("roadmap", [])]
keep["suggested"] = d.get("suggested")
print(json.dumps(keep, sort_keys=True, ensure_ascii=False))
' 2>/dev/null || echo "snapshot-error"
    fi
  } | cksum | tr -d ' \t'
}

# Aviso al usuario. Un fallo al notificar se anota y nunca para el bucle.
notify() {
  local title=$1 msg=$2
  if [ -n "${NOTIFY_CMD:-}" ]; then
    "$NOTIFY_CMD" "$title" "$msg" || log "  AVISO: NOTIFY_CMD falló"
  elif command -v osascript >/dev/null 2>&1; then
    osascript -e 'on run argv' -e 'display notification (item 2 of argv) with title (item 1 of argv) sound name "Glass"' \
      -e 'end run' "$title" "$msg" >/dev/null 2>&1 || log "  AVISO: osascript no pudo notificar"
  fi
  if [ -n "${NTFY_TOPIC:-}" ] && command -v curl >/dev/null 2>&1; then
    curl -fsS -m 15 -H "Title: padel-analytics harness" --data-binary "$title: $msg" \
      "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || log "  AVISO: ntfy.sh no respondió"
  fi
  return 0
}

# Aparca el bucle hasta que cambie la huella (o STOP). Devuelve 0 para seguir; sale del script con STOP o con 4
# al agotar PARK_MAX_CHECKS.
park() {
  local reason=$1 fp checks=0
  git fetch -q origin 2>/dev/null || true
  fp=$(fingerprint)
  {
    printf '# Bucle aparcado %s\n\n' "$(date '+%F %T')"
    printf 'Motivo: %s\n\nÚltimas líneas de .harness/dev_loop.log:\n\n```\n' "$reason"
    tail -n 25 "$STATE_DIR/dev_loop.log" 2>/dev/null || true
    printf '```\n\nArregla el bloqueo: el bucle lo detecta solo (cada %s s) y sigue. Para pararlo: touch .harness/STOP\n' \
      "$PARK_SLEEP"
  } > "$STATE_DIR/BLOCKED.md"
  log "APARCADO: $reason. Detalle en .harness/BLOCKED.md; compruebo cada ${PARK_SLEEP} s."
  notify "Harness parado: necesita tu ayuda" "$reason"
  while :; do
    if [ -f "$STATE_DIR/STOP" ]; then
      log "STOP encontrado mientras estaba aparcado. Fin."
      rm -f "$STATE_DIR/STOP"
      exit 0
    fi
    sleep "$PARK_SLEEP"
    checks=$((checks + 1))
    git fetch -q origin 2>/dev/null || true
    if [ "$(fingerprint)" != "$fp" ]; then
      rm -f "$STATE_DIR/BLOCKED.md"
      log "El estado ha cambiado: reanudo."
      notify "Harness reanudado" "El estado cambió; sigo con el sprint."
      return 0
    fi
    if [ "$PARK_MAX_CHECKS" -gt 0 ] && [ "$checks" -ge "$PARK_MAX_CHECKS" ]; then
      log "Sin cambios tras $checks comprobaciones aparcado. Fin."
      exit 4
    fi
  done
}

# Sesión de Claude caducada (modo continuo): aparca y, cada PARK_SLEEP s, ejecuta AUTH_PROBE_CMD (sale con 0 si la
# sesión vale). Al volver a valer avisa y devuelve 0 para repetir el paso. Su contador de comprobaciones es propio:
# con PARK_MAX_CHECKS > 0 sale con 4 al alcanzar el máximo (misma semántica que park).
park_auth() {
  local checks=0 reason="la sesión de Claude ha caducado: inicia sesión con claude auth login o CLAUDE_CODE_OAUTH_TOKEN"
  {
    printf '# Bucle aparcado %s\n\n' "$(date '+%F %T')"
    printf 'Motivo: %s\n\nÚltimas líneas de .harness/dev_loop.log:\n\n```\n' "$reason"
    tail -n 25 "$STATE_DIR/dev_loop.log" 2>/dev/null || true
    printf '```\n\nInicia sesión: el bucle lo detecta solo (cada %s s) y sigue. Para pararlo: touch .harness/STOP\n' \
      "$PARK_SLEEP"
  } > "$STATE_DIR/BLOCKED.md"
  log "APARCADO: $reason. Detalle en .harness/BLOCKED.md; compruebo cada ${PARK_SLEEP} s."
  notify "Harness parado: inicia sesión" "claude auth login o CLAUDE_CODE_OAUTH_TOKEN"
  while :; do
    if [ -f "$STATE_DIR/STOP" ]; then
      log "STOP encontrado mientras estaba aparcado. Fin."
      rm -f "$STATE_DIR/STOP"
      exit 0
    fi
    sleep "$PARK_SLEEP"
    checks=$((checks + 1))
    # Con plazo: una sonda colgada (red caída, prompt interactivo) cuenta como sesión aún caducada.
    if run_with_timeout "${AUTH_PROBE_TIMEOUT:-60}" bash -c "$AUTH_PROBE_CMD" >/dev/null 2>&1; then
      rm -f "$STATE_DIR/BLOCKED.md"
      log "La sesión de Claude vuelve a valer: reanudo."
      notify "Harness reanudado" "La sesión de Claude vuelve a valer; sigo con el sprint."
      return 0
    fi
    if [ "$PARK_MAX_CHECKS" -gt 0 ] && [ "$checks" -ge "$PARK_MAX_CHECKS" ]; then
      log "Sesión sin renovar tras $checks comprobaciones. Fin."
      exit 4
    fi
  done
}

fails=0
stall=0
final_rc=0
for ((i = 1; MAX_ITERS == 0 || i <= MAX_ITERS; i++)); do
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
  [ "$CONTINUOUS" = "1" ] && fp_before=$(fingerprint)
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
    auth:*)
      ledger_append "$i" auth "$logfile"
      save_leftovers "$i"
      if [ "$CONTINUOUS" = "1" ]; then
        park_auth
        ((i--)) || true
        continue
      fi
      log "Sesión de Claude caducada: ejecuta 'claude auth login' (o exporta CLAUDE_CODE_OAUTH_TOKEN) y relanza el bucle."
      exit 5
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

  if [ "$CONTINUOUS" = "1" ]; then
    [ -n "$(git status --porcelain --untracked-files=no)" ] && save_leftovers "$i"
    case "$v" in
      locked) log "Otra ejecución tiene el bloqueo del sprint. Fin."; break ;;
      idle)
        stall=0; fails=0
        park "nada accionable (${result:-sin RESULT})"
        continue
        ;;
      failed)
        fails=$((fails + 1))
        log "  Paso sin RESULT válido o fallido (fallos seguidos: $fails/$MAX_FAILS)."
        if [ "$fails" -ge "$MAX_FAILS" ]; then
          fails=0; stall=0
          park "$MAX_FAILS pasos fallidos seguidos (mira $logfile)"
          continue
        fi
        ;;
      *) fails=0 ;;
    esac
    if [ "$v" = "waiting" ]; then
      stall=0
      sleep "${WAIT_SLEEP:-300}"
    elif [ "$(fingerprint)" = "$fp_before" ]; then
      stall=$((stall + 1))
      log "  Sin avance en el estado ($stall/$STALL_STEPS)."
      if [ "$stall" -ge "$STALL_STEPS" ]; then
        stall=0
        park "$STALL_STEPS pasos sin avanzar; último: ${result:-sin RESULT}"
      fi
    else
      stall=0
    fi
    continue
  fi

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
