"""B-02 sobre PadelTracker100 (T-132): benchmark de tracking con posiciones GT y detecciones simuladas. Sólo E/S.

Todo en CPU y sin vídeo: sólo `labels.zip` (descargado y verificado por `pt100_fetch.py`, T-234). Subcomandos:

    prepare     verifica el SHA-256 de datasets/pt100/labels.zip y extrae sólo 4 miembros (nombres fijos)
    specs       escribe las dos specs de manifiesto (benchmarks/specs/PT100-z17020011-{FM,MF}@v1.json)
    detections  identidad GT derivada + detections.jsonl.gz simulado por clip y nivel (datasets/pt100/b02/)
    bytetrack   «trackers-ByteTrack» (venv aislado) sobre esas detecciones; sin venv: «no medido», código 5
    score       puntúa nuestro tracker y trackers-ByteTrack y escribe benchmarks/results/*.json

Códigos: 0 bien; 2 entrada incoherente; 3 SHA-256 de labels.zip distinto del de datasets.json; 4 sin labels.zip o
sin ficheros; 5 `trackers` no disponible (la fila queda «no medido»).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from padel.bench import (
    b02,
    pt100,
    simdet,
    stats,
    tracking,
)
from padel.bench import env as envm
from padel.bench import gt_identity as gi
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.detections_io import read_detections, write_detections

CLIPS = ("FinalF_1", "FinalM_1")
UNITS = {"FinalF_1": "FinalF", "FinalM_1": "FinalM"}
ZIP_MEMBERS = {f"2022_BCN_{c}_{k}.json": f"{c}_{k}.json" for c in CLIPS for k in ("homography", "pose")}
MAX_MEMBER_BYTES = 2 * 1024**3
SET_PREFIX = "PT100-z17020011"
SET_FOR_TEST = {"FinalM_1": "FM", "FinalF_1": "MF"}  # manifiesto donde el clip es `test` (F train / M test, y al revés)
BYTETRACK_SCRIPT = ROOT / "scripts" / "research" / "trackers_bytetrack.py"
BYTETRACK_NAME = "trackers-ByteTrack"
EXIT_OK, EXIT_BAD, EXIT_HASH, EXIT_DATA, EXIT_NOTRACKERS = 0, 2, 3, 4, 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_labels_sha(datasets_json: Path) -> str:
    for d in json.loads(datasets_json.read_text())["datasets"]:
        if d["id"] == "padeltracker100":
            for f in d["files"]:
                if f["name"] == "labels.zip":
                    return f["sha256"]
    raise SystemExit("labels.zip no figura en datasets.json")


def estimated_b_y(datasets_json: Path) -> dict[str, float]:
    """`b_y` estimado por T-234 para cada clip, leído de `audit_t234` (no transcrito)."""
    for d in json.loads(datasets_json.read_text())["datasets"]:
        if d["id"] == "padeltracker100":
            return {c: float(v["b"][1]) for c, v in d["audit_t234"]["clips"].items()}
    raise SystemExit("padeltracker100 no figura en datasets.json")


# ------------------------------------------------------------------------------------------------ prepare / specs


def cmd_prepare(data: Path, datasets_json: Path) -> int:
    zpath = data / "labels.zip"
    if not zpath.is_file():
        print(f"falta {zpath}: ejecuta scripts/research/pt100_fetch.py (necesita red)", file=sys.stderr)
        return EXIT_DATA
    got, want = sha256_file(zpath), expected_labels_sha(datasets_json)
    if got != want:
        print(f"FAIL labels.zip: SHA-256 {got} != esperado {want}", file=sys.stderr)
        return EXIT_HASH
    out = data / "labels"
    out.mkdir(parents=True, exist_ok=True)
    sums = {}
    with zipfile.ZipFile(zpath) as zf:
        for member, local in sorted(ZIP_MEMBERS.items()):
            try:
                info = zf.getinfo(member)
            except KeyError:
                print(f"labels.zip no contiene {member}", file=sys.stderr)
                return EXIT_DATA
            if info.file_size > MAX_MEMBER_BYTES:
                print(f"{member}: demasiado grande ({info.file_size} B)", file=sys.stderr)
                return EXIT_BAD
            h, n = hashlib.sha256(), 0
            with zf.open(info) as src, (out / local).open("wb") as dst:  # nombre fijo: nunca la ruta del zip
                while chunk := src.read(1 << 20):
                    n += len(chunk)
                    if n > MAX_MEMBER_BYTES:
                        print(f"{member}: supera el límite al descomprimir", file=sys.stderr)
                        return EXIT_BAD
                    h.update(chunk)
                    dst.write(chunk)
            sums[local] = {"sha256": h.hexdigest(), "bytes": n, "zip_member": member}
    (out / "SHA256SUMS.json").write_text(json.dumps({"labels_zip_sha256": got, "members": sums},
                                                    indent=1, sort_keys=True) + "\n")
    print(json.dumps({"labels_zip_sha256": got, "members": sums}, indent=1, sort_keys=True))
    return EXIT_OK


def label_paths(data: Path, clip: str) -> tuple[Path, Path]:
    return data / "labels" / f"{clip}_homography.json", data / "labels" / f"{clip}_pose.json"


def load(data: Path, clip: str) -> pt100.Pt100Clip:
    hom, pose = label_paths(data, clip)
    return pt100.load_clip(hom, pose, clip)


def spec_name(test_clip: str) -> str:
    return f"{SET_PREFIX}-{SET_FOR_TEST[test_clip]}@v1"


def build_specs(ranges: dict[str, tuple[int, int]]) -> dict[str, dict]:
    """Dos specs («train con uno, test con el otro, y al revés»): sin vídeo (`video: null`), split por partido."""
    out = {}
    for test_clip in CLIPS:
        clips = []
        for c in CLIPS:
            clips.append({"id": c, "unit": UNITS[c], "split": "test" if c == test_clip else "train",
                          "frames": list(ranges[c]), "video": None,
                          "labels": [f"labels/{c}_homography.json", f"labels/{c}_pose.json"]})
        out[spec_name(test_clip)] = {"schema": manm.SPEC_SCHEMA, "set": f"{SET_PREFIX}-{SET_FOR_TEST[test_clip]}",
                                     "version": "v1", "split_unit": "match", "phash_step": manm.DEFAULT_STEP,
                                     "clips": clips}
    return out


def cmd_specs(data: Path, out_dir: Path) -> int:
    ranges = {}
    for c in CLIPS:
        clip = load(data, c)
        ranges[c] = (clip.lo, clip.hi)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in build_specs(ranges).items():
        p = out_dir / f"{name}.json"
        p.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
        print(p)
    return EXIT_OK


# ------------------------------------------------------------------------------------------------ detections


def det_path(data: Path, clip: str, level: str, tracker: str | None = None) -> Path:
    name = f"{level}.jsonl.gz" if tracker is None else f"{level}.{tracker}.jsonl.gz"
    return data / "b02" / clip / name


def derived_identity(clip: pt100.Pt100Clip, b_ys: tuple[float, ...]) -> tuple[gi.GTIdentity, gi.GTIdentity]:
    return gi.link(clip, "image", b_ys), gi.link(clip, "metric", b_ys)


def cmd_detections(data: Path, clips: tuple[str, ...], levels: tuple[str, ...], datasets_json: Path) -> int:
    est = estimated_b_y(datasets_json)
    for c in clips:
        clip = load(data, c)
        ident = gi.link(clip, "image", (pt100.B_Y_CANONICAL, est.get(c, pt100.B_Y_CANONICAL)))
        for lv in levels:
            header, frames = simdet.simulate(clip, ident, lv)
            p = det_path(data, c, lv)
            p.parent.mkdir(parents=True, exist_ok=True)
            n = write_detections(p, header, frames)
            print(f"{p} ({n} fotogramas)")
    return EXIT_OK


def cmd_bytetrack(data: Path, venv: Path, clips: tuple[str, ...], levels: tuple[str, ...]) -> int:
    py = venv / "bin" / "python"
    if not py.is_file():
        print(f"no medido: falta el venv de trackers ({venv}); créalo con "
              f"`python -m venv {venv}` e instala `trackers==2.7.1` (sin extras)", file=sys.stderr)
        return EXIT_NOTRACKERS
    for c in clips:
        for lv in levels:
            src, dst = det_path(data, c, lv), det_path(data, c, lv, "trackers-bytetrack")
            if not src.is_file():
                print(f"falta {src}: ejecuta `detections` antes", file=sys.stderr)
                return EXIT_DATA
            r = subprocess.run([str(py), str(BYTETRACK_SCRIPT), "--in", str(src), "--out", str(dst)],
                               check=False, capture_output=True, text=True)
            if r.returncode != 0:
                lines = r.stderr.strip().splitlines()
                print(f"no medido: trackers_bytetrack.py devolvió {r.returncode}: {lines[-1] if lines else ''}",
                      file=sys.stderr)
                return EXIT_NOTRACKERS
            print(dst)
    return EXIT_OK


# ------------------------------------------------------------------------------------------------ score


def _manifest_for(test_clip: str, manifests: Path, specs: Path, data: Path):
    name = spec_name(test_clip)
    mpath = manifests / f"{name}.json"
    raw = mpath.read_bytes()
    man = manm.parse_manifest(raw, mpath)
    return name, man, hashlib.sha256(raw).hexdigest(), specs / f"{name}.json"


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def run_score(data: Path, out: Path, manifests: Path, specs: Path, datasets_json: Path, *, levels: tuple[str, ...],
              clips: tuple[str, ...] = CLIPS, n_boot: int = stats.N_BOOTSTRAP, day: date | None = None,
              repo: Path | None = None, bytetrack: bool = True) -> list[Path]:
    est = estimated_b_y(datasets_json)
    paths: list[Path] = []
    seeds = {"simdet": simdet.SEED, "bootstrap": tracking.BOOTSTRAP_SEED}
    env, host, git, missing = envm.capture("mac", repo or ROOT, envm.DEFAULT_PROBES, seeds)
    for c in clips:
        clip = load(data, c)
        b_main, b_est = pt100.B_Y_CANONICAL, est[c]
        ident, ident_m = derived_identity(clip, (b_main, b_est))
        gt_report = gi.report(clip, ident, ident_m, b_main)
        excluded = gi.exclusion_mask(clip.lo, clip.hi, set(gi.count_not4(clip)) | set(gi.ambiguous_frames(clip)))
        dataset, man, man_sha, spec_path = _manifest_for(c, manifests, specs, data)
        checks = b02.result_checks(man, spec_path, data, dataset, git, missing)
        manifest_info = {"path": _rel(manifests / f"{dataset}.json"), "sha256": man_sha}
        common = {"clip": clip, "clip_name": c, "gt_report": gt_report, "dataset": dataset,
                  "manifest": manifest_info, "checks": checks, "env": env, "host": host, "git": git}
        for lv in levels:
            frames = read_detections(det_path(data, c, lv))[1]
            main = b02.score_prediction(clip, ident, b02.track_ours(clip, frames, b_main), b_main, excluded,
                                        n_boot, classify=(lv == "cero"))
            row = b02.build_row(level=lv, tracker_name="padel-tracker", model=b02.MODEL_OURS, b_y=b_main,
                                metrics=main["metrics"], outside=main["outside"], diag=main["diag"],
                                extra_more={"frames_evaluated": main["frames"]}, **common)
            paths.append(resm.write_result(out, row, day))
            if lv == "cero":  # (e): la misma fila con el `b_y` estimado de T-234
                alt = b02.score_prediction(clip, ident, b02.track_ours(clip, frames, b_est), b_est, excluded,
                                           n_boot)
                row = b02.build_row(level=lv, tracker_name="padel-tracker", model=b02.MODEL_OURS, b_y=b_est,
                                    metrics=alt["metrics"], outside=alt["outside"], diag=alt["diag"],
                                    b_y_label=f"-by{b_est:g}",
                                    extra_more={"frames_evaluated": alt["frames"],
                                                "origin_control": b02.origin_control(main, alt, b_main, b_est)},
                                    **common)
                paths.append(resm.write_result(out, row, day))
            if bytetrack:
                paths.append(resm.write_result(out, _bytetrack_row(data, c, lv, clip, ident, excluded, n_boot,
                                                                   b_main, common), day))
    return paths


def _bytetrack_row(data, c, lv, clip, ident, excluded, n_boot, b_main, common) -> dict:
    p = det_path(data, c, lv, "trackers-bytetrack")
    model = {"name": BYTETRACK_NAME, "kind": "model", "trained_on": [], "weights_sha256": None}
    if not p.is_file():
        cause = f"no medido: no existe {_rel(p)} (venv de trackers==2.7.1 no creado o `bytetrack` no ejecutado)"
        checks = {k: list(v) for k, v in common["checks"].items()}
        checks.setdefault("incomplete", []).append(cause)
        return b02.build_row(level=lv, tracker_name=BYTETRACK_NAME, model=model, b_y=b_main, metrics={},
                             outside=b02.outside_extent_counts(clip), diag={},
                             extra_more={"not_measured": cause}, **{**common, "checks": checks})
    header, frames = read_detections(p)
    info = header.meta.get("trackers", {})
    model.update(version=info.get("version"), license=info.get("license"),
                 pip_freeze_sha256=info.get("pip_freeze_sha256"))
    res = b02.score_prediction(clip, ident, b02.track_external(clip, frames, b_main), b_main, excluded, n_boot)
    return b02.build_row(level=lv, tracker_name=BYTETRACK_NAME, model=model, b_y=b_main, metrics=res["metrics"],
                         outside=res["outside"], diag=res["diag"],
                         extra_more={"frames_evaluated": res["frames"],
                                     "reid_relabel": "no medido: fuera del alcance de T-132"}, **common)


# ------------------------------------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "pt100")
    ap.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sp = sub.add_parser("specs")
    sp.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "specs")
    for name in ("detections", "bytetrack", "score"):
        s = sub.add_parser(name)
        s.add_argument("--clips", default=",".join(CLIPS))
        s.add_argument("--levels", default=",".join(simdet.LEVEL_ORDER))
        if name == "bytetrack":
            s.add_argument("--venv", type=Path, default=ROOT / "datasets" / "venvs" / "trackers-2.7.1")
        if name == "score":
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--manifests", type=Path, default=ROOT / "benchmarks" / "manifests")
            s.add_argument("--specs", type=Path, default=ROOT / "benchmarks" / "specs")
            s.add_argument("--n-boot", type=int, default=stats.N_BOOTSTRAP)
            s.add_argument("--day", default=None)
            s.add_argument("--no-bytetrack", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return cmd_prepare(a.data, a.datasets_json)
    if a.cmd == "specs":
        return cmd_specs(a.data, a.out)
    clips = tuple(x for x in a.clips.split(",") if x)
    levels = tuple(x for x in a.levels.split(",") if x)
    if not set(clips) <= set(CLIPS) or not set(levels) <= set(simdet.LEVEL_ORDER):
        print(f"clips {CLIPS} / niveles {simdet.LEVEL_ORDER}", file=sys.stderr)
        return EXIT_BAD
    if a.cmd == "detections":
        return cmd_detections(a.data, clips, levels, a.datasets_json)
    if a.cmd == "bytetrack":
        return cmd_bytetrack(a.data, a.venv, clips, levels)
    day = date.fromisoformat(a.day) if a.day else None
    try:
        for p in run_score(a.data, a.out, a.manifests, a.specs, a.datasets_json, levels=levels, clips=clips,
                           n_boot=a.n_boot, day=day, bytetrack=not a.no_bytetrack):
            print(p)
    except (manm.SpecError, OSError, ValueError, gi.NoSeedError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
