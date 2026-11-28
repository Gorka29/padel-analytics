#!/usr/bin/env bash
# Etapa GPU: sube el vídeo, ejecuta `padel detect` en el pod, trae detections.jsonl.
# Uso: remote_detect.sh <job_dir>      (job_dir contiene video.* y job.json)
source "$(dirname "$0")/_common.sh"
JOB_DIR="$1"; JOB_ID="$(basename "$JOB_DIR")"
VIDEO="$(job_get "$JOB_DIR" video)"
RJOB="$REMOTE_DIR/jobs/$JOB_ID"

# ¿La imagen ya implementa `padel detect`? (T-033). Código 3 = etapa no implementada.
# El pod de RunPod ES el contenedor GPU (imagen docker/Dockerfile.gpu): no hay docker dentro.
if [ "$DRY_RUN" != "1" ] && ! remote "$REMOTE_PADEL detect --help >/dev/null 2>&1"; then
  echo "El pod no tiene 'padel detect' (backlog T-033/T-035)." >&2; exit 3
fi
job_set "$JOB_DIR" stage uploading
remote "mkdir -p '$RJOB'"
push_files "$VIDEO" "$RUNPOD_USER@$RUNPOD_HOST:$RJOB/video.${VIDEO##*.}" 
job_set "$JOB_DIR" stage detecting
start=$(date +%s)
remote "$REMOTE_PADEL detect '$RJOB/video.${VIDEO##*.}' -o '$RJOB/detections.jsonl' > '$RJOB/detect.log' 2>&1"
job_set "$JOB_DIR" gpu_seconds "$(( $(date +%s) - start ))"
job_set "$JOB_DIR" stage fetching
push_files "$RUNPOD_USER@$RUNPOD_HOST:$RJOB/detections.jsonl" "$RUNPOD_USER@$RUNPOD_HOST:$RJOB/detect.log" "$JOB_DIR/"
job_set "$JOB_DIR" stage detected
