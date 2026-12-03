#!/usr/bin/env bash
# Etapa GPU: sube el vídeo, ejecuta `padel detect` en el pod COMO TRABAJO DE LA COLA y trae detections.jsonl.
# Uso: remote_detect.sh <job_dir>      (job_dir contiene job.json con `video`)
#
# T-217: la detección pasa por la cola de GPU (`gpuq remote submit`), no por SSH directo: así cumple «Un trabajo
# de GPU a la vez» y el presupuesto, y cuenta como actividad para la parada por inactividad. La subida
# (`gpuq remote push`) crea su propio marcador de actividad y registra la grabación en la retención.
# Reanudable: `job.json` guarda `remote_video` y `gpuq_id`; relanzar tras perder la conexión continúa.
# Variables: LOCAL_GPUQ, DETECT_COMMIT, DETECT_MAX_GPU_MINUTES (120, supuesto), DETECT_POLL_S (15), DRY_RUN=1.
# Compatible con bash 3.2 (macOS).
source "$(dirname "$0")/_common.sh"
JOB_DIR="$1"
VIDEO="$(job_get "$JOB_DIR" video)"
if [ -z "${LOCAL_GPUQ:-}" ]; then
  if [ -x "$ROOT/.venv/bin/gpuq" ]; then LOCAL_GPUQ="$ROOT/.venv/bin/gpuq"; else LOCAL_GPUQ="gpuq"; fi
fi
export PADEL_REMOTE_ENV="$ENV_FILE"
DETECT_MAX_GPU_MINUTES="${DETECT_MAX_GPU_MINUTES:-120}"
DETECT_POLL_S="${DETECT_POLL_S:-15}"
TAB="$(printf '\t')"
ID_RE='^[0-9]{8}T[0-9]{6}-[0-9a-f]{8}$'

gq() { "$LOCAL_GPUQ" remote "$@"; }
shq() { python3 -c 'import shlex,sys;print(shlex.quote(sys.argv[1]))' "$1"; }
head_sha() { git -C "$ROOT" rev-parse HEAD 2>/dev/null || true; }

# JSON de la orden (sin reintento automático: un fallo lo decide quien lanza el script, no un segundo cobro
# a escondidas): texto constante; las rutas viajan como argumentos (nada se interpola en un shell).
build_spec() {  # build_spec <padel> <video_remoto> <commit> <max_gpu_minutes>
  python3 - "$@" <<'PY'
import json, sys
padel, video, commit, minutes = sys.argv[1:5]
script = 'exec "$1" detect "$2" -o "$GPUQ_OUTPUT_DIR/detections.jsonl"'
print(json.dumps({"command": ["sh", "-c", script, "sh", padel, video], "commit": commit,
                  "max_gpu_minutes": float(minutes), "retries": 0}))
PY
}

# job_state <status --json> <id>  →  "<estado>\t<motivo>" ("missing" si no está)
job_state() {
  python3 - "$1" "$2" <<'PY'
import json, sys
try:
    jobs = json.loads(sys.argv[1])["jobs"]
except (ValueError, KeyError, TypeError):
    print("unreadable\t"); sys.exit(0)
row = next((j for j in jobs if j.get("id") == sys.argv[2]), None)
print("missing\t" if row is None else f"{row.get('state')}\t{row.get('reason') or ''}")
PY
}

result_seconds() {  # result_seconds <result.json>
  python3 -c 'import json,sys;print(int(round(float(json.load(open(sys.argv[1])).get("gpu_minutes") or 0)*60)))' "$1" \
    2>/dev/null || echo 0
}

if [ "$DRY_RUN" = "1" ]; then
  run "$LOCAL_GPUQ" remote push "$VIDEO"
  run "$LOCAL_GPUQ" remote submit -
  run "$LOCAL_GPUQ" remote fetch "<id-del-trabajo>" --dest "$JOB_DIR/gpuq/<id-del-trabajo>"
  exit 0
fi

RVIDEO="$(job_get "$JOB_DIR" remote_video)"
GPUQ_ID="$(job_get "$JOB_DIR" gpuq_id)"

# ¿La imagen ya implementa `padel detect`? (T-033). Código 3 = etapa no implementada. No en reanudación.
if [ -z "$GPUQ_ID" ] && ! remote "$(shq "$REMOTE_PADEL") detect --help >/dev/null 2>&1"; then
  echo "El pod no tiene 'padel detect' (backlog T-033/T-035)." >&2; exit 3
fi

# 1. Subida (cubierta por el marcador de actividad y por la retención de 7 días)
if [ -z "$RVIDEO" ]; then
  job_set "$JOB_DIR" stage uploading
  rc=0; out="$(gq push "$VIDEO")" || rc=$?
  [ "$rc" -eq 0 ] || { echo "La subida de $VIDEO falló (código $rc)." >&2; exit "$rc"; }
  RVIDEO="$(printf '%s\n' "$out" | tail -n 1)"
  [ -n "$RVIDEO" ] || { echo "La subida no devolvió la ruta remota." >&2; exit 1; }
  job_set "$JOB_DIR" remote_video "$RVIDEO"
fi

# 2. Envío a la cola (una sola vez por trabajo)
if [ -z "$GPUQ_ID" ]; then
  COMMIT="${DETECT_COMMIT:-$(head_sha)}"
  if ! printf '%s' "$COMMIT" | grep -Eq '^[0-9a-f]{40}$'; then
    echo "Hace falta el SHA de 40 hex del commit a ejecutar (DETECT_COMMIT)." >&2; exit 1
  fi
  if [ -z "${DETECT_COMMIT:-}" ] && [ -n "$(git -C "$ROOT" status --porcelain -- src 2>/dev/null)" ]; then
    echo "AVISO: src/ tiene cambios sin commit; el pod ejecutará $COMMIT, no tu árbol de trabajo." >&2
  fi
  SPEC="$(build_spec "$REMOTE_PADEL" "$RVIDEO" "$COMMIT" "$DETECT_MAX_GPU_MINUTES")"
  rc=0; out="$(printf '%s' "$SPEC" | gq submit -)" || rc=$?
  [ "$rc" -eq 0 ] || {
    echo "El envío a la cola falló (código $rc). El trabajo puede haber quedado en la cola: mira 'gpuq remote status' antes de relanzar y cancela el duplicado con 'gpuq remote cancel <id>'." >&2
    exit "$rc"
  }
  GPUQ_ID="$(printf '%s\n' "$out" | tail -n 1)"
  printf '%s' "$GPUQ_ID" | grep -Eq "$ID_RE" || {
    echo "Respuesta de la cola inesperada. El trabajo puede haber quedado en la cola: mira 'gpuq remote status' antes de relanzar y cancela el duplicado con 'gpuq remote cancel <id>'." >&2
    exit 1
  }
  job_set "$JOB_DIR" gpuq_id "$GPUQ_ID"
fi

# 3. Sondeo
job_set "$JOB_DIR" stage detecting
reset_ids() { job_set "$JOB_DIR" gpuq_id ""; job_set "$JOB_DIR" remote_video ""; }
while :; do
  rc=0; st="$(gq status --json)" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "Sin conexión con el pod (código $rc): relanza para reanudar el trabajo $GPUQ_ID." >&2
    exit "$rc"
  fi
  verdict="$(job_state "$st" "$GPUQ_ID")"
  state="${verdict%%"$TAB"*}"; reason="${verdict#*"$TAB"}"
  case "$state" in
    done) break ;;
    failed|cancelled)
      gq logs "$GPUQ_ID" -n 1000 > "$JOB_DIR/detect.log" 2>&1 || true
      reset_ids; job_set "$JOB_DIR" stage failed
      echo "La detección terminó en estado $state (ver $JOB_DIR/detect.log)." >&2; exit 1 ;;
    missing)
      reset_ids; job_set "$JOB_DIR" stage failed
      echo "El trabajo $GPUQ_ID ya no existe en la cola: relanza para empezar de cero." >&2; exit 1 ;;
    pending)
      if [ -n "$reason" ]; then
        echo "El trabajo $GPUQ_ID está bloqueado en la cola ($reason); sigue en ella: relanza para reanudar." >&2
        exit 1
      fi ;;
  esac
  sleep "$DETECT_POLL_S"
done

# 4. Resultado
job_set "$JOB_DIR" stage fetching
rc=0; FETCH_DIR="$JOB_DIR/gpuq/$GPUQ_ID"  # un destino por trabajo: nunca se confunde con una salida anterior
gq fetch "$GPUQ_ID" --dest "$FETCH_DIR" >/dev/null || rc=$?
[ "$rc" -eq 0 ] || { echo "La descarga del resultado falló (código $rc)." >&2; exit "$rc"; }
gq logs "$GPUQ_ID" -n 1000 > "$JOB_DIR/detect.log" 2>&1 || true
SRC="$FETCH_DIR/out/detections.jsonl"
if [ ! -s "$SRC" ]; then
  reset_ids; job_set "$JOB_DIR" stage failed
  echo "El trabajo terminó pero detections.jsonl está vacío o falta." >&2; exit 1
fi
cp "$SRC" "$JOB_DIR/.detections.jsonl.tmp"
mv "$JOB_DIR/.detections.jsonl.tmp" "$JOB_DIR/detections.jsonl"
job_set "$JOB_DIR" gpu_seconds "$(result_seconds "$FETCH_DIR/job/result.json")"
job_set "$JOB_DIR" stage detected
