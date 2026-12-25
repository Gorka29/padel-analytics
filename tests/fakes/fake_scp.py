"""`scp` falso (T-272). Registra el argv en JSONL en `$FAKE_LOG`; copia `host:ruta` <-> local (con `-r`).
Modo `$FAKE_SCP_MODE`: `down` (255), `fail` (1), `corrupt` (altera `payload.bin` al copiarlo, o el fichero traído),
`hang` (no responde); si no, copia."""

import json
import os
import shutil
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"tool": "scp", "argv": argv}) + "\n")

recursive, pos, i = False, [], 0
while i < len(argv):
    a = argv[i]
    if a in ("-o", "-i", "-P"):
        i += 2
    elif a == "--":
        pos += argv[i + 1:]
        break
    elif a.startswith("-"):
        recursive = recursive or "r" in a
        i += 1
    else:
        pos.append(a)
        i += 1
mode = os.environ.get("FAKE_SCP_MODE", "copy")
if mode == "down":
    print("ssh: connect to host x port 22: Connection timed out", file=sys.stderr)
    sys.exit(255)
if mode == "fail":
    print("scp: fallo simulado", file=sys.stderr)
    sys.exit(1)
if mode == "hang":
    time.sleep(30)
    sys.exit(1)


def local(p: str) -> str:
    return p.split(":", 1)[1] if ":" in p and not p.startswith("/") else p


*sources, dest = pos
d = Path(local(dest))
for s in sources:
    src = Path(local(s))
    if not src.exists():
        print(f"scp: {src.name}: No such file or directory", file=sys.stderr)
        sys.exit(1)
    if not src.is_dir() and not dest.endswith("/") and not d.is_dir():  # T-294: traer un fichero con otro nombre
        shutil.copy2(src, d)
        if mode == "corrupt":
            with open(d, "ab") as fh:
                fh.write(b"!")
    elif src.is_dir():
        if not recursive:
            print("scp: not a regular file", file=sys.stderr)
            sys.exit(1)
        d.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, d / src.name, dirs_exist_ok=True)
    else:
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, d / src.name)
        if mode == "corrupt" and src.name == "payload.bin":  # T-289: el fichero se altera en el camino
            with open(d / src.name, "ab") as fh:
                fh.write(b"!")
