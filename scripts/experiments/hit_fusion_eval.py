"""Cifras de T-037 (golpes por fusión de audio + trayectoria frente a sólo trayectoria). Fuera del gate.

Uso:
    .venv/bin/python scripts/experiments/hit_fusion_eval.py fingerprint OUT.json
        Huellas de `synth_rally_audio(s, sr=8000)` por defecto, semillas 0-39 (SC4). Se generó sobre `origin/main`
        antes de tocar `sim_audio.py`.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))

from fusion_scenarios import fingerprint

from padel.sim_audio import synth_rally_audio


def fingerprint_mode(out: str) -> None:
    data = {str(s): fingerprint(synth_rally_audio(s, sr=8000)) for s in range(40)}
    Path(out).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"{len(data)} huellas en {out}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fingerprint":
        fingerprint_mode(sys.argv[2])
    else:
        sys.exit(__doc__)
