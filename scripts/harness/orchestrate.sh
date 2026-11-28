#!/usr/bin/env bash
# Claude Code (Max, headless) orquesta el análisis de un partido con el subagente pipeline-operator.
# Uso: scripts/harness/orchestrate.sh <video> [calib.json]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
VIDEO="$1"; CALIB="${2:-configs/calib/default.json}"
[ -n "${ANTHROPIC_API_KEY:-}" ] && [ "${ALLOW_API_KEY:-0}" != "1" ] && {
  echo "ANTHROPIC_API_KEY definida: se facturaría por API, no por la suscripción Max. unset ANTHROPIC_API_KEY" >&2; exit 1; }
mkdir -p .harness/logs
log=".harness/logs/$(date +%Y%m%d-%H%M%S)-run-match.jsonl"
# En headless no hay nadie para aprobar: se pre-autorizan SOLO los scripts del pipeline.
claude -p "/run-match $VIDEO --calib $CALIB" \
  --permission-mode "${PERMISSION_MODE:-acceptEdits}" \
  --allowedTools "Bash(scripts/pipeline/run_match.sh:*)" "Bash(scripts/pipeline/remote_detect.sh:*)" \
                 "Bash(scripts/pipeline/status.sh:*)" "Bash(scripts/pipeline/mlflow_runs.sh:*)" \
                 "Bash(ffprobe:*)" "Read" "Grep" "Glob" "Task" \
  --output-format stream-json --verbose ${MODEL:+--model "$MODEL"} > "$log"
python3 - "$log" <<'PY'
import json, sys
for line in open(sys.argv[1], errors="ignore"):
    try: ev = json.loads(line)
    except ValueError: continue
    if ev.get("type") == "result": print(ev.get("result", ""))
PY
