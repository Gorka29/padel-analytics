#!/usr/bin/env bash
# Arranque del pod: SSH, Tailscale (userspace, sin privilegios), worker de gpuq, parada por inactividad
# y MLflow. Variables de la plantilla del pod: TS_AUTHKEY ({{ RUNPOD_SECRET_tailscale_authkey }}),
# SSH_PUBLIC_KEY, opcional TS_HOSTNAME y REMOTE_DIR; presupuesto GPUQ_EUR_PER_GPU_HOUR y
# GPUQ_DAILY_BUDGET_EUR (sin ellos el worker no reclama trabajos), GPUQ_IDLE_STOP_MINUTES,
# GPUQ_REPO y GPUQ_OWN_DATA_DIR. Ningún valor secreto vive en este fichero (ADR-015, ADR-020).
set -euo pipefail
REMOTE_DIR="${REMOTE_DIR:-/workspace/padel}"
Q="$REMOTE_DIR/queue"
mkdir -p /root/.ssh "$REMOTE_DIR/jobs" "$Q" "$REMOTE_DIR/data/own" /workspace/mlruns
touch /root/.ssh/authorized_keys
if [ -n "${SSH_PUBLIC_KEY:-}" ]; then
  grep -qxF "$SSH_PUBLIC_KEY" /root/.ssh/authorized_keys || echo "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys
fi
chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys
service ssh start
tailscaled --tun=userspace-networking --state=/workspace/tailscaled.state \
  --socks5-server=localhost:1055 >/var/log/tailscaled.log 2>&1 &
sleep 2
tailscale up --authkey="${TS_AUTHKEY:?falta TS_AUTHKEY}" --hostname="${TS_HOSTNAME:-padel-gpu}" --ssh
unset TS_AUTHKEY

export GPUQ_REPO="${GPUQ_REPO:-$REMOTE_DIR/repo}"
export GPUQ_OWN_DATA_DIR="${GPUQ_OWN_DATA_DIR:-$REMOTE_DIR/data/own}"

# Persiste en queue/config.json lo recibido por entorno (rutas, presupuesto, inactividad; nunca secretos): las
# sesiones SSH (`gpuq remote push`, `retention --register`) no heredan este entorno. Sólo añade
# claves ausentes. En el worker y autostop manda el entorno de la plantilla, no el fichero: para cambiar un
# tope, cambia la plantilla y config.json.
gpuq config-sync --root "$Q" || echo "gpuq: config-sync no ejecutado (ver mensaje anterior)"

# Barrido inicial de retención (las grabaciones propias se borran a los 7 días): antes de reclamar nada.
gpuq retention --root "$Q" || echo "gpuq: retención no ejecutada (ver mensaje anterior)"

# Supervisor del worker: nunca un bucle sin pausa. Código 2 = presupuesto sin configurar o inválido.
worker_supervisor() {
  local rc msg
  while true; do
    rc=0
    gpuq worker --root "$Q" >>/var/log/gpuq-worker.log 2>&1 || rc=$?
    if [ "$rc" -eq 2 ]; then
      msg="gpuq: presupuesto sin configurar (GPUQ_EUR_PER_GPU_HOUR, GPUQ_DAILY_BUDGET_EUR): el worker no reclama trabajos"
      echo "$msg"; echo "$msg" >>/var/log/gpuq-worker.log
      sleep 60
    else
      sleep 10
    fi
  done
}
worker_supervisor &
# Supervisor de la parada por inactividad: si `gpuq autostop` muere, el pod seguiría cobrando.
autostop_supervisor() {
  while true; do
    gpuq autostop --root "$Q" >>/var/log/gpuq-autostop.log 2>&1 || true
    echo "gpuq: autostop terminó; se relanza en 10 s" >>/var/log/gpuq-autostop.log
    sleep 10
  done
}
autostop_supervisor &

mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri /workspace/mlruns \
  >/var/log/mlflow.log 2>&1 &
echo "Pod listo: ssh root@${TS_HOSTNAME:-padel-gpu}"
wait
