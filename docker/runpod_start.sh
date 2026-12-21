#!/usr/bin/env bash
# Arranque del pod: SSH, Tailscale (userspace, sin privilegios), worker de gpuq, parada por inactividad
# y MLflow. Variables de la plantilla del pod: TS_AUTHKEY ({{ RUNPOD_SECRET_tailscale_authkey }}),
# SSH_PUBLIC_KEY, opcional TS_HOSTNAME y REMOTE_DIR; presupuesto GPUQ_EUR_PER_GPU_HOUR,
# GPUQ_DAILY_BUDGET_EUR y GPUQ_TOTAL_BUDGET_EUR (sin ellos el worker no reclama trabajos), GPUQ_IDLE_STOP_MINUTES,
# GPUQ_REPO y GPUQ_OWN_DATA_DIR. Ningún valor secreto vive en este fichero (ADR-015, ADR-020).
set -euo pipefail
# T-218: ni RUNPOD_API_KEY ni TS_AUTHKEY quedan en el `environ` de ningún proceso que arranque este script (un
# trabajo de la cola lee /proc/<pid>/environ de todos los suyos). `unset` no basta: `environ` es el del `exec` y lo
# heredan los subshells. Por eso el script se re-ejecuta una vez sin los dos y se los pasa a sí mismo por el
# descriptor 3 (nunca por fichero ni argv); quedan como variables de shell NO exportadas. Los valores no pueden
# llevar saltos de línea. Residuales descartados: docs/architecture/GPU_EXECUTION.md.
if [ "${1:-}" != "--secrets-on-fd3" ]; then
  exec 3< <(printf '%s\n%s\n' "${RUNPOD_API_KEY:-}" "${TS_AUTHKEY:-}")
  exec env -u RUNPOD_API_KEY -u TS_AUTHKEY bash "$0" --secrets-on-fd3
fi
IFS= read -r RUNPOD_API_KEY <&3 || true
IFS= read -r TS_AUTHKEY <&3 || true
exec 3<&-
REMOTE_DIR="${REMOTE_DIR:-/workspace/padel}"
Q="$REMOTE_DIR/queue"
mkdir -p /root/.ssh "$REMOTE_DIR/jobs" "$Q" "$REMOTE_DIR/data/own" /workspace/mlruns
touch /root/.ssh/authorized_keys
if [ -n "${SSH_PUBLIC_KEY:-}" ]; then
  grep -qxF "$SSH_PUBLIC_KEY" /root/.ssh/authorized_keys || echo "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys
fi
chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys

# T-226: huella SSH estable. El contenedor es nuevo en cada Start y regenera sus claves de host; el Mac vería otra
# huella y `BatchMode` fallaría. Si en `saved` (volumen) hay claves, se instalan en `etc` (disco del contenedor)
# con modo 600 (MooseFS ignora chmod: el origen suele ser 0666 y sshd lo rechazaría); si no, T-256 las GENERA
# (la imagen sale sin claves: antes se guardaban las de la imagen y todos los pods las compartían). Sólo ficheros
# normales ssh_host_*_key; el .pub se deriva. Todo o nada: si alguna guardada no valida no se instala ninguna y
# `saved` no se toca. Se llama con `||` (set -e no actúa dentro): cada paso lleva su `|| return 1`; un fallo avisa
# y no impide arrancar. Nunca imprime el contenido de una clave (ssh-keygen -q, stdout a /dev/null).
# `gen_host_keys dir`: los tres tipos que sshd carga por defecto, con comentario fijo (nunca el host del build).
gen_host_keys() {
  local dir="$1" t
  for t in ed25519 ecdsa rsa; do
    ssh-keygen -q -t "$t" -N '' -C padel-gpu-host -f "$dir/ssh_host_${t}_key" </dev/null >/dev/null || return 1
  done
}
setup_host_keys() {
  local saved="$1" etc="$2" f b tmp
  local -a keys=()
  if [ -e "$saved" ] && [ ! -d "$saved" ]; then
    echo "gpuq: aviso: $saved no es un directorio; no se guardan claves de host (si /etc/ssh no tiene, quedarán unas temporales)"
    return 1
  fi
  if [ -d "$saved" ]; then
    for f in "$saved"/ssh_host_*_key; do
      if [ -f "$f" ] && [ ! -L "$f" ]; then keys+=("$f"); fi
    done
  fi
  if [ "${#keys[@]}" -eq 0 ]; then
    # Sin claves guardadas: se generan nuevas en `saved.tmp` (nunca se copian las de `etc`, que podrían venir de
    # una imagen antigua) y, ya guardadas, se instalan con el mismo código que las reutilizadas.
    rm -rf "$saved.tmp" || return 1
    if ! ( umask 077; mkdir "$saved.tmp" && gen_host_keys "$saved.tmp" ); then
      rm -rf "$saved.tmp"
      return 1
    fi
    rm -f "$saved.tmp"/*.pub || { rm -rf "$saved.tmp"; return 1; }  # el .pub se deriva
    if [ -d "$saved" ]; then rmdir "$saved" 2>/dev/null || true; fi
    if [ -e "$saved" ]; then
      echo "gpuq: aviso: $saved existe sin claves de host y no está vacío; no se toca"
      rm -rf "$saved.tmp"
      return 1
    fi
    mv "$saved.tmp" "$saved" || { rm -rf "$saved.tmp"; return 1; }
    for f in "$saved"/ssh_host_*_key; do
      if [ -f "$f" ] && [ ! -L "$f" ]; then keys+=("$f"); fi
    done
    [ "${#keys[@]}" -gt 0 ] || return 1
  fi
  tmp="$(mktemp -d "$etc/.hostkeys.XXXXXX")" || return 1
  for f in "${keys[@]}"; do
    b="$(basename "$f")"
    if ! install -m 600 "$f" "$tmp/$b" || ! ssh-keygen -y -P '' -f "$tmp/$b" >"$tmp/$b.pub" 2>/dev/null; then
      echo "gpuq: aviso: la clave de host guardada $b no es válida; no se instala ninguna guardada (si /etc/ssh no tiene, quedarán unas temporales)"
      rm -rf "$tmp"
      return 1
    fi
    chmod 644 "$tmp/$b.pub" || { rm -rf "$tmp"; return 1; }
  done
  for f in "${keys[@]}"; do
    b="$(basename "$f")"
    mv -f "$tmp/$b" "$etc/$b" && mv -f "$tmp/$b.pub" "$etc/$b.pub" || { rm -rf "$tmp"; return 1; }
  done
  rm -rf "$tmp" || return 1
}
# Última red: si tras `setup_host_keys` no hay ninguna clave de host en `etc`, sshd no arrancaría («no hostkeys
# available») y `set -e` abortaría el script antes de autostop (el pod cobraría sin parada). Se generan unas
# temporales (la huella cambiará en el próximo arranque: visible, se arregla con el runbook).
ensure_host_keys() {
  local etc="$1" f
  for f in "$etc"/ssh_host_*_key; do
    if [ -f "$f" ] && [ ! -L "$f" ]; then return 0; fi
  done
  echo "gpuq: aviso: claves de host temporales: la huella cambiará en el próximo arranque"
  ( umask 077; gen_host_keys "$etc" ) || return 1
  chmod 644 "$etc"/ssh_host_*_key.pub || return 1
}
setup_host_keys "$REMOTE_DIR/ssh_host_keys" "/etc/ssh" || echo "gpuq: huella SSH no estabilizada (ver mensaje anterior)"
ensure_host_keys "/etc/ssh" || echo "gpuq: aviso: sin claves de host sshd no arrancará (ver mensaje anterior)"
service ssh start || echo "gpuq: aviso: sshd no arrancó (ver /var/log/auth.log)"
tailscaled --tun=userspace-networking --state=/workspace/tailscaled.state \
  --socks5-server=localhost:1055 >/var/log/tailscaled.log 2>&1 &
sleep 2
tailscale up --authkey="${TS_AUTHKEY:?falta TS_AUTHKEY}" --hostname="${TS_HOSTNAME:-padel-gpu}" --ssh
unset TS_AUTHKEY

export GPUQ_REPO="${GPUQ_REPO:-$REMOTE_DIR/repo}"
export GPUQ_OWN_DATA_DIR="${GPUQ_OWN_DATA_DIR:-$REMOTE_DIR/data/own}"

# Clave de despliegue (sólo lectura) para `git fetch` del repo: /workspace (MooseFS) ignora chmod y SSH
# rechaza una clave privada 0666, así que se copia a /root/.ssh con modo 600 y el repo usa esa copia. Se repite
# en cada arranque (el disco del contenedor se vacía al parar; así también se puede rotar). `known_hosts` va al
# volumen por lo mismo. Un fallo avisa y no impide arrancar: sin autostop el pod seguiría cobrando. Como se
# llama con `||`, `set -e` no actúa dentro: cada paso lleva su `|| return 1`. Nunca imprime la clave.
setup_deploy_key() {
  local src="$1" ssh_dir="$2" repo="$3" dst
  [ -f "$src" ] || return 0
  dst="$ssh_dir/padel_deploy_key"
  install -d -m 700 "$ssh_dir" || return 1
  install -m 600 "$src" "$dst" || return 1
  if [ -d "$repo/.git" ]; then
    git -C "$repo" config core.sshCommand "ssh -i '$dst' -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile='$(dirname "$src")/known_hosts' -o StrictHostKeyChecking=accept-new" || return 1
  else
    echo "gpuq: aviso: clave de despliegue copiada, pero no hay clon en $repo (clónalo con git clone -c core.sshCommand=...)"
  fi
}
setup_deploy_key "$REMOTE_DIR/deploy_key" "/root/.ssh" "$GPUQ_REPO" || echo "gpuq: clave de despliegue no configurada (ver mensaje anterior)"

# Persiste en queue/config.json lo recibido por entorno (rutas, presupuesto, inactividad; nunca secretos): las
# sesiones SSH (`gpuq remote push`, `retention --register`) no heredan este entorno. Sólo añade
# claves ausentes. En el worker y autostop manda el entorno de la plantilla, no el fichero: para cambiar un
# tope, cambia la plantilla y config.json.
gpuq config-sync --root "$Q" || echo "gpuq: config-sync no ejecutado (ver mensaje anterior)"

# Barrido inicial de retención (las grabaciones propias se borran a los 7 días): antes de reclamar nada.
gpuq retention --root "$Q" || echo "gpuq: retención no ejecutada (ver mensaje anterior)"

# Supervisor del worker: nunca un bucle sin pausa. Código 2 = presupuesto sin configurar o inválido, o ledger perdido.
worker_supervisor() {
  local rc msg
  while true; do
    rc=0
    gpuq worker --root "$Q" >>/var/log/gpuq-worker.log 2>&1 || rc=$?
    if [ "$rc" -eq 2 ]; then
      msg="gpuq: presupuesto sin configurar (GPUQ_EUR_PER_GPU_HOUR, GPUQ_DAILY_BUDGET_EUR, GPUQ_TOTAL_BUDGET_EUR) o ledger.csv perdido: el worker no reclama trabajos"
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
    printf '%s\n' "$RUNPOD_API_KEY" | gpuq autostop --root "$Q" --api-key-stdin >>/var/log/gpuq-autostop.log 2>&1 || true
    echo "gpuq: autostop terminó; se relanza en 10 s" >>/var/log/gpuq-autostop.log
    sleep 10
  done
}
autostop_supervisor &

mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri /workspace/mlruns \
  >/var/log/mlflow.log 2>&1 &
echo "Pod listo: ssh root@${TS_HOSTNAME:-padel-gpu}"
wait
