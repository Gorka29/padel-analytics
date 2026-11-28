#!/usr/bin/env bash
# Procesa los vídeos que aparezcan en inbox/ (p.ej. subidos por la cámara o por ti).
# Pensado para cron:  */15 * * * *  cd ~/padel-analytics && scripts/harness/watch_inbox.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
mkdir -p inbox inbox/done inbox/failed .harness
exec 9>.harness/inbox.lock; flock -n 9 || exit 0      # una ejecución a la vez
shopt -s nullglob
for v in inbox/*.mp4 inbox/*.mkv inbox/*.mov; do
  # ignorar ficheros que aún se están copiando (modificados hace < 2 min)
  [ $(( $(date +%s) - $(stat -c %Y "$v") )) -lt 120 ] && continue
  calib="configs/calib/${CALIB_NAME:-default}.json"
  if scripts/harness/orchestrate.sh "$v" "$calib"; then mv "$v" inbox/done/; else mv "$v" inbox/failed/; fi
done
