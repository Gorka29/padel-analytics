"""ByteTrack de `trackers==2.7.1` sobre un `detections.jsonl(.gz)` (T-132, B-02). AUTÓNOMO: stdlib + numpy + `trackers`.

Se ejecuta con el Python de un venv aislado (`datasets/venvs/trackers-2.7.1/`, `pip install trackers==2.7.1` sin
extras), fuera de las dependencias del proyecto y de `license_gate.py`; no importa `padel`. Lee cajas + `conf` + `t`
de cada fotograma, ejecuta ByteTrack con parámetros por defecto y `frame_rate = fps` de la cabecera, y escribe el
mismo fichero con `track_id` en cada detección que el tracker confirma (las no confirmadas se omiten: no hay
predicción). El punto de apoyo y la calibración los pone el que puntúa (`padel.bench.b02.track_external`).

La API de `trackers` NO se ha podido verificar en el entorno donde se escribió este script (sin red ni `pip`): el
acceso a `trackers`/`supervision` está aislado en `_make_tracker` y `_update`; una API distinta da el código 6 con un
mensaje, nunca una traza.

Códigos: 0 bien; 2 entrada ilegible; 5 `trackers` no instalado; 6 API distinta de la esperada.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

MIN_IOU = 0.5  # una salida del tracker se asigna a la detección de entrada de máximo IoU si lo supera


class ApiMismatch(Exception):
    pass


def _open(path: Path, mode: str):
    return gzip.open(path, mode + "t", encoding="utf-8") if path.suffix == ".gz" else open(path, mode, encoding="utf-8")


def _area(r: np.ndarray) -> np.ndarray:
    return (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = _area(a)[:, None] + _area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def _make_tracker(fps: float):
    import trackers

    cls = getattr(trackers, "ByteTrackTracker", None) or getattr(trackers, "ByteTrack", None)
    if cls is None:
        raise ApiMismatch("`trackers` no expone ByteTrackTracker ni ByteTrack")
    try:
        return cls(frame_rate=fps)
    except TypeError:
        return cls()


def _update(tracker, boxes: np.ndarray, conf: np.ndarray):
    """(cajas, ids) que devuelve el tracker para las detecciones del fotograma."""
    import supervision as sv

    det = sv.Detections(xyxy=boxes.reshape(-1, 4), confidence=conf, class_id=np.zeros(len(conf), dtype=int))
    out = tracker.update(det)
    ids = getattr(out, "tracker_id", None)
    if ids is None or not hasattr(out, "xyxy"):
        raise ApiMismatch("la salida de `update` no tiene `xyxy` y `tracker_id`")
    return np.asarray(out.xyxy, float).reshape(-1, 4), np.asarray(ids)


def package_info() -> dict:
    info: dict = {"version": None, "license": None}
    try:
        info["version"] = metadata.version("trackers")
        md = metadata.metadata("trackers")
        info["license"] = md.get("License-Expression") or md.get("License") or next(
            (c for c in md.get_all("Classifier") or [] if c.startswith("License ::")), None)
    except metadata.PackageNotFoundError:
        pass
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=False, capture_output=True,
                            text=True).stdout
    info["pip_freeze_sha256"] = hashlib.sha256(freeze.encode()).hexdigest()
    return info


def run(src: Path, dst: Path) -> int:
    try:
        fh = _open(src, "r")
    except OSError as e:
        print(f"no se puede leer {src}: {e}", file=sys.stderr)
        return 2
    with fh:
        header = json.loads(fh.readline())
        fps = float(header["fps"])
        try:
            tracker = _make_tracker(fps)
        except ModuleNotFoundError as e:
            print(f"`trackers` no está instalado en este Python ({e.name})", file=sys.stderr)
            return 5
        except (ApiMismatch, ImportError) as e:
            print(f"API de `trackers` distinta de la esperada: {e}", file=sys.stderr)
            return 6
        header.setdefault("meta", {})["trackers"] = package_info()
        dst.parent.mkdir(parents=True, exist_ok=True)
        with _open(dst, "w") as out:
            out.write(json.dumps(header, separators=(",", ":")) + "\n")
            for line in fh:
                fr = json.loads(line)
                pl = fr["players"]
                boxes = np.array([p["bbox"] for p in pl], float).reshape(-1, 4)
                conf = np.array([p["conf"] for p in pl], float)
                try:
                    obox, oid = _update(tracker, boxes, conf)
                except ModuleNotFoundError as e:
                    print(f"falta `{e.name}` en este Python", file=sys.stderr)
                    return 5
                except (ApiMismatch, TypeError, AttributeError) as e:
                    print(f"API de `trackers` distinta de la esperada: {e}", file=sys.stderr)
                    return 6
                picked: dict[int, int] = {}  # índice de la detección de entrada → id de la salida
                if len(pl) and len(obox):
                    iou = _iou(obox, boxes)
                    for k in np.argsort(-iou.max(axis=1), kind="stable"):
                        j = int(np.argmax(iou[k]))
                        if iou[k, j] >= MIN_IOU and j not in picked and int(oid[k]) >= 0:
                            picked[j] = int(oid[k])
                fr["players"] = [{**pl[j], "track_id": picked[j]} for j in sorted(picked)]
                out.write(json.dumps(fr, separators=(",", ":")) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", dest="dst", type=Path, required=True)
    a = ap.parse_args(argv)
    return run(a.src, a.dst)


if __name__ == "__main__":
    sys.exit(main())
