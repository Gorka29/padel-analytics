#!/usr/bin/env bash
# Pipeline completo y reanudable: validar → detectar (GPU remota) → analizar (local) → informe.
# Uso: run_match.sh <video> <calib.json> [job_id]    (LOCAL=1 para detectar en esta máquina)
source "$(dirname "$0")/_common.sh"
VIDEO="$(realpath "$1")"; CALIB="$(realpath "$2")"
JOB_ID="${3:-$(date +%Y%m%d-%H%M%S)-$(basename "${VIDEO%.*}" | tr -c 'a-zA-Z0-9_-' _ | cut -c1-30)}"
JOB_DIR="$ROOT/runs/$JOB_ID"; mkdir -p "$JOB_DIR"
[ -f "$JOB_DIR/job.json" ] || { job_set "$JOB_DIR" video "$VIDEO"; job_set "$JOB_DIR" calib "$CALIB"; job_set "$JOB_DIR" stage pending; }
echo "job_id=$JOB_ID dir=$JOB_DIR etapa=$(job_get "$JOB_DIR" stage)"

# 1. Validación (barata, antes de gastar GPU)
[ -f "$CALIB" ] || { job_set "$JOB_DIR" stage failed; echo "Falta calibración $CALIB" >&2; exit 1; }
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate:format=duration \
  -of default=nw=1 "$VIDEO" | tee "$JOB_DIR/probe.txt"

# 2. Detección (se salta si ya está hecha)
if [ ! -s "$JOB_DIR/detections.jsonl" ]; then
  if [ "${LOCAL:-0}" = "1" ]; then
    job_set "$JOB_DIR" stage detecting
    command -v padel >/dev/null && padel detect --help >/dev/null 2>&1 \
      || { echo "'padel detect' no implementado aún (T-033)" >&2; exit 3; }
    run padel detect "$VIDEO" -o "$JOB_DIR/detections.jsonl" 2>&1 | tee "$JOB_DIR/detect.log"
  else
    "$(dirname "$0")/remote_detect.sh" "$JOB_DIR"
  fi
fi

# 3. Análisis local (CPU)
job_set "$JOB_DIR" stage analyzing
PADEL="$ROOT/.venv/bin/padel"
[ -x "$PADEL" ] && "$PADEL" analyze --help >/dev/null 2>&1 || { echo "'padel analyze' no implementado aún (T-033)" >&2; exit 3; }
run "$PADEL" analyze "$JOB_DIR/detections.jsonl" --calib "$CALIB" -o "$JOB_DIR" 2>&1 | tee "$JOB_DIR/analyze.log"
job_set "$JOB_DIR" stage done
echo "Informe: $JOB_DIR/report.md"
