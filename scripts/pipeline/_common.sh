# Cargado por los demás scripts. Lee configs/remote.env sin mostrar su contenido.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${PADEL_REMOTE_ENV:-$ROOT/configs/remote.env}"
[ -f "$ENV_FILE" ] || { echo "Falta $ENV_FILE (copia configs/remote.env.example)" >&2; exit 4; }
# shellcheck disable=SC1090
set -a; source "$ENV_FILE"; set +a
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -i "${RUNPOD_SSH_KEY/#\~/$HOME}")
DRY_RUN="${DRY_RUN:-0}"
REMOTE_PADEL="${REMOTE_PADEL:-padel}"
run() { if [ "$DRY_RUN" = "1" ]; then printf 'DRY:'; printf ' %q' "$@"; echo; else "$@"; fi; }
remote() { run ssh "${SSH_OPTS[@]}" "$RUNPOD_USER@$RUNPOD_HOST" "$@"; }
push_files() { run rsync -az --partial -e "ssh ${SSH_OPTS[*]}" "$@"; }

# Estado de trabajo en runs/<id>/job.json
job_set() {  # job_set <job_dir> <clave> <valor>
  python3 - "$1/job.json" "$2" "$3" <<'PY'
import json, sys, time, pathlib
p = pathlib.Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {}
d[sys.argv[2]] = sys.argv[3]; d["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
p.write_text(json.dumps(d, indent=2))
PY
}
job_get() { python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2],""))' "$1/job.json" "$2" 2>/dev/null || true; }
