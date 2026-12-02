"""`ssh` falso (T-214). Registra el argv en JSONL en `$FAKE_LOG`. Modo por `$FAKE_SSH_MODE`:

- `exec` (por defecto): ejecuta la orden remota con `/bin/sh -c` en local, como haría el pod
  (comprueba la cita real de rutas con espacios y comillas);
- `down`: sale con 255 y `ssh: connect to host … Connection refused`;
- `hang`: no termina (para forzar el timeout inyectado).
"""

import json
import os
import subprocess
import sys
import time

argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"tool": "ssh", "argv": argv}) + "\n")

i, dest = 0, None
while i < len(argv):
    a = argv[i]
    if a in ("-o", "-i", "-p", "-l"):
        i += 2
        continue
    if a == "--":
        i += 1
        break
    if a.startswith("-"):
        i += 1
        continue
    dest = a
    i += 1
    if i < len(argv) and argv[i] == "--":
        i += 1
    break
cmd = " ".join(argv[i:])
mode = os.environ.get("FAKE_SSH_MODE", "exec")
host = (dest or "").split("@")[-1]
if mode == "down":
    print(f"ssh: connect to host {host} port 22: Connection refused", file=sys.stderr)
    sys.exit(255)
if mode == "hang":
    time.sleep(60)
    sys.exit(0)
# Una sesión SSH real no hereda el entorno del proceso de arranque del pod: sin GPUQ_* (T-214, ronda 1).
env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ_")}
sys.exit(subprocess.run(["/bin/sh", "-c", cmd], check=False, env=env).returncode)
