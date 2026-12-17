"""`padel` falso del PC (T-272): imprime líneas (con la ruta de `--out`, la de `--data-root` y una ruta de
usuario de Windows), escribe `<out>/result.json` y sale con `$FAKE_PADEL_RC`."""

import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]


def opt(name):
    return args[args.index(name) + 1] if name in args else None


out, data = opt("--out"), opt("--data-root")
print("linea 1")
print(f"out={out}")
print(f"data={data}")
print(f"home=C:\\Users\\{os.environ.get('FAKE_PC_USER', 'Ana María')}\\x")
print("linea final", end="" if os.environ.get("FAKE_NO_EOL") else "\n")
if out:
    p = Path(out)
    p.mkdir(parents=True, exist_ok=True)
    (p / "result.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    if os.environ.get("FAKE_LEAK_FILE"):
        (p / "leak.txt").write_text(os.environ["FAKE_LEAK_FILE"], encoding="utf-8")
sys.exit(int(os.environ.get("FAKE_PADEL_RC", "0")))
