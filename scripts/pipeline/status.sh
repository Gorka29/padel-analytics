#!/usr/bin/env bash
# ¿Está el pod accesible por Tailscale, con GPU y la imagen Docker?
source "$(dirname "$0")/_common.sh"
echo "== Tailscale"
if command -v tailscale >/dev/null; then
  tailscale ping -c 1 --timeout 5s "$RUNPOD_HOST" >/dev/null 2>&1 && echo "ok: $RUNPOD_HOST responde" \
    || { echo "FALLO: $RUNPOD_HOST no responde por Tailscale (¿pod apagado?)"; exit 1; }
else
  echo "aviso: tailscale no instalado aquí; pruebo SSH directamente"
fi
echo "== SSH + GPU"
remote 'nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader' \
  || { echo "FALLO: SSH o nvidia-smi"; exit 1; }
echo "== Código en el pod"
remote "$REMOTE_PADEL --help >/dev/null 2>&1 && echo ok: padel instalado || echo 'falta padel en el pod (¿imagen equivocada?)'"
echo "== Disco"
remote "df -h '$REMOTE_DIR' | tail -1"
