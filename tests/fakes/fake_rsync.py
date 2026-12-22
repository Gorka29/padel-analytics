"""`rsync` falso (T-214): registra el argv en `$FAKE_LOG`, quita el prefijo `user@host:` y copia
(`src/` → `dst/`, sin borrar). `$FAKE_RSYNC_MODE=down` sale con 255.
T-217 (apagados por defecto): `$FAKE_RSYNC_ACTIVITY_DIR` anota en el registro los marcadores que hay al ejecutarse;
`$FAKE_RSYNC_EXIT` sale con ese código.

T-220: `--version` NO se anota en `$FAKE_LOG` y imprime `$FAKE_RSYNC_VERSION` (por defecto el de rsync 3.4.1);
`$FAKE_RSYNC_VERSION_RC` fija el código de salida y `$FAKE_RSYNC_VERSION_HANG=1` lo deja colgado."""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
if argv == ["--version"]:
    if os.environ.get("FAKE_RSYNC_VERSION_HANG"):
        time.sleep(120)
    print(os.environ.get("FAKE_RSYNC_VERSION", "rsync  version 3.4.1  protocol version 32"))
    sys.exit(int(os.environ.get("FAKE_RSYNC_VERSION_RC", "0")))
entry = {"tool": "rsync", "argv": argv}
if os.environ.get("FAKE_RSYNC_ACTIVITY_DIR"):  # T-217: marcadores de actividad vistos al ejecutarse
    d = Path(os.environ["FAKE_RSYNC_ACTIVITY_DIR"])
    entry["activity"] = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(entry) + "\n")
if os.environ.get("FAKE_RSYNC_EXIT"):  # T-217: código de salida fijo (p. ej. 23)
    print("rsync: fallo simulado", file=sys.stderr)
    sys.exit(int(os.environ["FAKE_RSYNC_EXIT"]))
if os.environ.get("FAKE_RSYNC_MODE") == "down":
    print("rsync: connection unexpectedly closed", file=sys.stderr)
    sys.exit(255)

full_mode = os.environ.get("FAKE_RSYNC_MODE") == "full"  # volumen lleno: copia la mitad y sale con 11
pos, i = [], 0
while i < len(argv):
    if argv[i] == "-e":
        i += 2
        continue
    if argv[i].startswith("-"):
        i += 1
        continue
    pos.append(argv[i])
    i += 1
*srcs, dst = (re.sub(r"^[^/:@\s]+@[^/:\s]+:", "", p) for p in pos)
for src in srcs:
    s = Path(src)
    if not s.exists():
        print(f"rsync: link_stat {src!r} failed: No such file or directory", file=sys.stderr)
        sys.exit(23)
    if src.endswith("/"):
        shutil.copytree(s, dst, dirs_exist_ok=True)
    else:
        d = Path(dst)
        d.mkdir(parents=True, exist_ok=True) if dst.endswith("/") else None
        if full_mode:
            raw = s.read_bytes()
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(raw[: len(raw) // 2])
            print("rsync: write failed: No space left on device (28)", file=sys.stderr)
            sys.exit(11)
        shutil.copy2(s, d / s.name if dst.endswith("/") else d)
