"""`ssh` falso de un PC «Windows» (T-272). Registra el argv en JSONL en `$FAKE_LOG`. Modo `$FAKE_SSH_MODE`:

- `exec` (por defecto): parte la orden por espacios y FALLA (127) si una ficha no es segura para cmd.exe y
  PowerShell (comillas, espacios...); `mkdir` crea la carpeta; si la primera ficha es `$FAKE_PC_PYTHON` ejecuta el
  agente subido (`run_pc_agent.py`) o responde a `--version`;
- `down`: 255 y «Connection timed out» con el host;
- `hang`: no termina (para forzar el timeout inyectado);
- `drop`: ejecuta el agente pero corta la conexión: sin la línea final y con código 255;
- `killed`: ejecuta el agente y muere por `SIGKILL` sin decir nada; `noagent`: el agente no se llega a abrir.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SAFE = re.compile(r"^[A-Za-z0-9_.:\\/=+@-]+$")
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"tool": "ssh", "argv": argv}) + "\n")

i, dest = 0, None
while i < len(argv):
    a = argv[i]
    if a in ("-o", "-i", "-p", "-l"):
        i += 2
    elif a.startswith("-"):  # incluye `--`
        i += 1
    else:
        dest = a
        i += 1
        break
cmd = " ".join(argv[i:])
mode = os.environ.get("FAKE_SSH_MODE", "exec")
if mode == "down":
    print(f"ssh: connect to host {dest} port 22: Connection timed out", file=sys.stderr)
    sys.exit(255)
if mode == "hang":
    time.sleep(60)
    sys.exit(0)

tokens = cmd.split(" ")
if not all(SAFE.match(t) for t in tokens):
    print("fake_ssh_pc: ficha insegura en la orden remota", file=sys.stderr)
    sys.exit(127)
if tokens[0] == "mkdir":
    Path(tokens[1]).mkdir(parents=True)
    sys.exit(0)
if tokens[0] == os.environ["FAKE_PC_PYTHON"]:
    if tokens[1:] == ["--version"]:
        print(f"Python {os.environ.get('FAKE_PC_PYVER', '3.12.1')}")
        sys.exit(0)
    if Path(tokens[1]).name == "pc3080_cpu_agent.py":  # T-319: corre tal cual, con su acción y argumento
        agent_argv = [sys.executable, "-S", *tokens[1:]]  # sólo biblioteca estándar, como en el PC
    else:
        agent_argv = [sys.executable, str(Path(__file__).with_name("run_pc_agent.py")), tokens[1], tokens[2]]
    if mode == "noagent" and len(tokens) > 2:  # T-319: el intérprete no llega a abrir el agente
        print(f"python: can't open file '{tokens[1]}'", file=sys.stderr)
        sys.exit(2)
    p = subprocess.run(agent_argv, capture_output=True, text=True, check=False)
    if mode == "killed":  # T-319: el `ssh` local muere por una señal, sin la línea final
        os.kill(os.getpid(), 9)
    if mode == "drop":
        out = "".join(ln for ln in p.stdout.splitlines(keepends=True) if not ln.startswith("PC3080-AGENT"))
        sys.stdout.write(out)
        sys.stderr.write(p.stderr)
        sys.exit(255)
    sys.stdout.write(p.stdout)
    sys.stderr.write(p.stderr)
    sys.exit(p.returncode)
print("fake_ssh_pc: orden desconocida", file=sys.stderr)
sys.exit(127)
