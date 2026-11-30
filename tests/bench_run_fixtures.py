"""Datos sintéticos de `bench run` (T-137): repo git temporal, datos con `padel.sim`, manifiesto congelado."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from test_bench_phash import synth

from padel.bench import manifest as manm
from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import Camera, make_frames, simulate_ball
from padel.types import BallDetection, FrameDetections, PlayerDetection

FPS = 30.0
N = 60
CAM = Camera.default()
SUITE_FILE = "benchmarks/suites/S0-ball@v1.json"
SPEC_FILE = "benchmarks/specs/S0-synthetic@v1.json"
MANIFEST_FILE = "benchmarks/manifests/S0-synthetic@v1.json"
# id, unidad, split, primer fotograma (numeración absoluta del vídeo)
CLIPS = (("t1", "match-B", "test", 100), ("t2", "match-B", "test", 300), ("a1", "match-A", "train", 0))


@dataclass
class Fx:
    repo: Path
    data: Path
    suite: Path
    manifest: Path
    spec: Path


def gt_clip(k: int, start: int, extra: int = 0) -> tuple[DetectionsHeader, list[FrameDetections]]:
    """GT de `padel.sim`: 4 jugadores (ids 1-4), pelota con 8 fotogramas tapados y 2 rallies."""
    ts = np.arange(N) / FPS
    _, pos, _ = simulate_ball((3.0 + k, 3.0, 1.0), (1.5, 4.0 + k, 3.5), N / FPS, FPS)
    s = np.sin(ts * (1 + k))[:, None]
    players = {"P1": np.array([3.0, 3.0]) + s * [1, 0.5], "P2": np.array([7.0, 4.0]) + s * [-1, 0.5],
               "P3": np.array([3.0, 16.0]) - s * [1, 0.5], "P4": np.array([7.0, 15.0]) - s * [-1, 0.5]}
    base = make_frames(CAM, ts, players, pos, ball_noise_px=0.0)
    out = []
    for i, f in enumerate(base):
        pl = [PlayerDetection(p.bbox, 1.0, track_id=j + 1) for j, p in enumerate(f.players)]
        ball = None if 25 <= i < 33 else BallDetection(f.ball.u, f.ball.v, 1.0)
        out.append(FrameDetections(start + i, (start + i) / FPS, pl, ball))
    for e in range(extra):  # fotogramas fuera del rango del clip (deben descartarse)
        out.append(FrameDetections(start + N + e, (start + N + e) / FPS, [], None))
    head = DetectionsHeader(FPS, (CAM.width, CAM.height),
                            {"rallies": [[start, start + 29], [start + 30, start + N - 1]]})
    return head, out


def write_data(data: Path) -> None:
    rng = np.random.default_rng(7)
    (data / "videos").mkdir(parents=True, exist_ok=True)
    (data / "labels").mkdir(parents=True, exist_ok=True)
    for k, (cid, _, _, start) in enumerate(CLIPS):
        (data / f"videos/{cid}.mp4").write_bytes(rng.integers(0, 256, 4096, dtype=np.uint8).tobytes())
        head, frames = gt_clip(k, start, extra=2 if cid == "t1" else 0)
        write_detections(data / f"labels/{cid}.jsonl", head, frames)


def spec_dict(leak: bool = False) -> dict:
    clips = [{"id": cid, "unit": "match-B" if leak else unit, "split": split,
              "frames": [start, start + N - 1], "video": f"videos/{cid}.mp4",
              "labels": [f"labels/{cid}.jsonl"]} for cid, unit, split, start in CLIPS]
    return {"schema": manm.SPEC_SCHEMA, "set": "S0-synthetic", "version": "v1", "split_unit": "match",
            "phash_step": 10, "clips": clips}


def frames_source():
    def src(clip, root):
        for idx in manm.sample_indices(clip, 10):
            yield idx, synth((sum(map(ord, clip.id)) * 1009 + idx) % 100000)
    return src


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True).stdout.strip()


def suite_dict(**over) -> dict:
    d = {"schema": "padel-bench-suite/v1", "name": "S0-ball", "version": "v1",
         "dataset": "S0-synthetic@v1", "manifest": "../manifests/S0-synthetic@v1.json",
         "spec": "../specs/S0-synthetic@v1.json", "split": "test",
         "components": ["ball", "tracking", "latency"],
         "tolerances": {"ball_px": [4, 8, 15], "event_frames": 2, "track_similarity": 0.5},
         "latency": {"warmup_s": 0.0}, "seed": 0}
    d.update(over)
    return d


def build(base: Path, *, leak: bool = False, commit: bool = True, **suite_over) -> Fx:
    repo, data = base / "repo", base / "data"
    repo.mkdir(parents=True)
    write_data(data)
    for cmd in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        git(repo, *cmd)
    spec_path = repo / SPEC_FILE
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(json.dumps(spec_dict(leak)))
    honest = base / "honest.json"
    honest.write_text(json.dumps(spec_dict(False)))
    man = manm.freeze(manm.load_spec(honest, data), data, frames=frames_source())
    if leak:  # bloque pHash válido pero unidad repetida entre splits
        man = {**manm.build_manifest(manm.load_spec(spec_path, data), data), "phash": man["phash"]}
    mpath = manm.write_manifest(man, repo / "benchmarks/manifests")
    suite_path = repo / SUITE_FILE
    suite_path.parent.mkdir(parents=True)
    suite_path.write_text(json.dumps(suite_dict(**suite_over)))
    if commit:
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "init")
    return Fx(repo, data, suite_path, mpath, spec_path)


# ------------------------------------------------------------ adaptador falso (T-207)


class FakeAdapter:
    """Envuelve `SimReference` como un «modelo»: `trained_on`, `kind`, pesos y salidas configurables."""

    license = "LicenseRef-padel-own"

    def __init__(self, name="fake", *, trained_on=("PT100-F",), kind="model", weights_path=None,
                 declared_sha=None, transform=None):
        from padel.bench.adapters import SimReference
        self.name, self.trained_on, self.kind = name, trained_on, kind  # sin convertir: se prueba el tipo
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.has_weights = weights_path is not None
        self._declared = declared_sha
        self._transform = transform  # (frame, repetición) -> FrameDetections
        self._inner = SimReference()
        self._opens = 0

    def weights_sha256(self):
        return self._declared

    def open(self, clip):
        header, it = self._inner.open(clip)
        rep = self._opens // 2  # dos clips de test por repetición
        self._opens += 1
        tf = self._transform

        def gen():
            for fd in it:
                yield tf(fd, rep) if tf else fd
        return header, gen()


def write_weights(base: Path, data: bytes = b"fake-onnx-weights", card_sha: str | None = None,
                  card: bool = True) -> Path:
    """Pesos falsos `.onnx` en `base` y su ficha (con el SHA de `card_sha` o el de `data`)."""
    import hashlib
    base.mkdir(parents=True, exist_ok=True)
    w = base / "m.onnx"
    w.write_bytes(data)
    if card:
        (base / "m.onnx.card.json").write_text(json.dumps({
            "schema": "padel-model-card", "version": 1, "name": "fake",
            "weights_sha256": card_sha or hashlib.sha256(data).hexdigest(),
            "datasets": [{"name": "own", "license": "LicenseRef-padel-own"}],
            "training_commit": "abcdef1", "usage": "production"}))
    return w
