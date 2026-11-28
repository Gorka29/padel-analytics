#!/usr/bin/env bash
# Arranque del pod: Tailscale (userspace, sin privilegios), SSH y MLflow.
# Variables del pod (secretos de RunPod): TS_AUTHKEY, SSH_PUBLIC_KEY, opcional TS_HOSTNAME.
set -euo pipefail
mkdir -p /root/.ssh /workspace/padel/jobs /workspace/mlruns
[ -n "${SSH_PUBLIC_KEY:-}" ] && echo "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys
chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys 2>/dev/null || true
service ssh start
tailscaled --tun=userspace-networking --state=/workspace/tailscaled.state \
  --socks5-server=localhost:1055 >/var/log/tailscaled.log 2>&1 &
sleep 2
tailscale up --authkey="${TS_AUTHKEY:?falta TS_AUTHKEY}" --hostname="${TS_HOSTNAME:-padel-gpu}" --ssh
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri /workspace/mlruns \
  >/var/log/mlflow.log 2>&1 &
echo "Pod listo: ssh root@${TS_HOSTNAME:-padel-gpu}"
sleep infinity
