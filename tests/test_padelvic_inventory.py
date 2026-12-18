"""T-272 SC12 (parte offline): el inventario lleva el SHA-256 y los bytes de la cámara principal de PadelVic."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _padelvic() -> dict:
    data = json.loads((ROOT / "research/inventory/datasets.json").read_text(encoding="utf-8"))
    ds = data["datasets"] if isinstance(data, dict) else data
    return next(d for d in ds if d["id"] == "padelvic")


def test_main_camera_video_has_measured_sha256_and_size():
    files = [f for f in _padelvic()["files"] if f.get("camera") == "main"]
    assert len(files) == 1
    f = files[0]
    assert f["name"] == "panasonic_final.mp4"
    assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"])
    assert f["bytes"] > 5 * 10**9
    assert "pc3080" in f["sha256_evidence"]
    assert f["url"].startswith("https://www.dropbox.com/")


def test_padelvic_entry_has_no_pc_paths_or_config_keys():
    # Sólo la entrada padelvic: la de PT100 cita una ruta del PC desde antes de T-272.
    text = json.dumps(_padelvic(), ensure_ascii=False)
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:(?:[\\/]|\\\\)", text)  # ruta absoluta de Windows
    assert "PC3080_" not in text
