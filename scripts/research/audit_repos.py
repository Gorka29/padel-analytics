#!/usr/bin/env python3
"""Extrae hechos objetivos de los repos candidatos clonados (sin ejecutar su código).

Uso: python3 -I scripts/research/audit_repos.py <dir_clones> > research/inventory/repos.json

Todo lo que sale de aquí es verificable con git/grep. El juicio cualitativo (calidad,
reutilización, riesgos) va en docs/research/REPOSITORY_AUDIT.md, no en este JSON.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_EXT = {".pt", ".pth", ".onnx", ".engine", ".h5", ".pkl", ".safetensors", ".ckpt",
              ".tflite", ".pb", ".bin", ".weights"}
MEDIA_EXT = {".mp4", ".avi", ".mov", ".mkv", ".wav", ".mp3"}
PICKLE_EXT = {".pt", ".pth", ".pkl", ".ckpt", ".bin"}
SIGNALS = {
    "ultralytics": r"\bultralytics\b|from ultralytics|YOLO\(",
    "yolo11": r"yolo11|YOLO11",
    "yolov8": r"yolov8|YOLOv8",
    "rf-detr": r"rfdetr|rf-detr|RFDETR",
    "bytetrack": r"bytetrack|ByteTrack|byte_track",
    "botsort": r"botsort|BoT-SORT|BOTSORT",
    "deepsort": r"deep_sort|DeepSort|deepsort",
    "supervision": r"import supervision|from supervision",
    "tracknet": r"TrackNet|tracknet",
    "wasb": r"\bWASB\b|wasb",
    "pose": r"pose|keypoint",
    "mediapipe": r"mediapipe",
    "homography": r"findHomography|homography|Homography",
    "audio": r"librosa|torchaudio|soundfile|pydub|\.wav\b|audio",
    "onnx": r"onnx",
    "tensorrt": r"tensorrt|TensorRT|\.engine\b",
    "rtsp": r"rtsp://|RTSP",
    "kalman": r"Kalman|kalman",
    "lstm_tcn": r"LSTM|nn\.LSTM|TCN|Temporal",
    "llm_api": r"openai|anthropic|gemini|genai",
    "streamlit_web": r"streamlit|fastapi|flask|gradio",
}
LICENSE_PATTERNS = [
    ("GPL-3.0", r"GNU GENERAL PUBLIC LICENSE\s+Version 3"),
    ("AGPL-3.0", r"GNU AFFERO GENERAL PUBLIC LICENSE"),
    ("LGPL", r"GNU LESSER GENERAL PUBLIC LICENSE"),
    ("GPL-2.0", r"GNU GENERAL PUBLIC LICENSE\s+Version 2"),
    ("Apache-2.0", r"Apache License,?\s+Version 2\.0"),
    ("MIT", r"\bMIT License\b|Permission is hereby granted, free of charge"),
    ("BSD-3-Clause", r"Redistribution and use in source and binary forms.*Neither the name"),
    ("BSD-2-Clause", r"Redistribution and use in source and binary forms"),
    ("CC-BY-NC-SA-4.0", r"Attribution-NonCommercial-ShareAlike 4\.0"),
    ("CC-BY-4.0", r"Creative Commons Attribution 4\.0"),
    ("CC-BY-NC", r"NonCommercial"),
]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=False).stdout.strip()


def detect_license(repo: Path) -> dict:
    files = [p for p in repo.iterdir() if re.match(r"(?i)^(licen[cs]e|copying)", p.name)]
    if not files:
        # ¿declarada sólo en pyproject/setup?
        for meta in ("pyproject.toml", "setup.py", "setup.cfg", "package.json"):
            p = repo / meta
            if p.exists():
                m = re.search(r"licen[cs]e\s*[=:]\s*[{\"']*\s*(?:text\s*=\s*)?[\"']([^\"']+)",
                              p.read_text(errors="ignore"), re.I)
                if m:
                    return {"spdx_guess": m.group(1), "file": meta, "source": "metadata"}
        return {"spdx_guess": "NONE", "file": None, "source": "none"}
    text = files[0].read_text(errors="ignore")
    for spdx, pat in LICENSE_PATTERNS:
        if re.search(pat, text, re.S):
            return {"spdx_guess": spdx, "file": files[0].name, "source": "license_file"}
    return {"spdx_guess": "UNKNOWN", "file": files[0].name, "source": "license_file",
            "head": text[:200]}


def deps(repo: Path) -> dict:
    out = {}
    for name in ("requirements.txt", "requirements-dev.txt", "environment.yml", "pyproject.toml",
                 "setup.py", "package.json", "Dockerfile"):
        for p in repo.rglob(name):
            if ".git" in p.parts or len(p.relative_to(repo).parts) > 3:
                continue
            txt = p.read_text(errors="ignore")
            if name.startswith("requirements"):
                pk = [re.split(r"[<>=!~;\[ ]", l.strip())[0] for l in txt.splitlines()
                      if l.strip() and not l.lstrip().startswith(("#", "-"))]
            elif name == "pyproject.toml":
                block = re.search(r"dependencies\s*=\s*\[(.*?)\]", txt, re.S)
                pk = re.findall(r"[\"']([A-Za-z0-9_.\-]+)", block.group(1)) if block else []
            else:
                pk = []
            out[str(p.relative_to(repo))] = sorted(set(pk))
    return out


def audit(repo: Path, meta: dict) -> dict:
    tree = git(repo, "ls-tree", "-r", "-l", "HEAD").splitlines()
    files = []
    for line in tree:
        info, path = line.split("\t", 1)
        size = info.split()[3]
        files.append((path, int(size) if size.isdigit() else 0))
    ext = Counter(Path(p).suffix.lower() for p, _ in files)
    weights = [{"path": p, "bytes": s, "pickle_based": Path(p).suffix.lower() in PICKLE_EXT}
               for p, s in files if Path(p).suffix.lower() in WEIGHT_EXT]
    media = [{"path": p, "bytes": s} for p, s in files if Path(p).suffix.lower() in MEDIA_EXT]
    lfs = (repo / ".gitattributes").exists() and "lfs" in (repo / ".gitattributes").read_text(
        errors="ignore")
    py_files = [repo / p for p, _ in files if p.endswith(".py") and (repo / p).exists()]
    loc = sum(len(f.read_text(errors="ignore").splitlines()) for f in py_files)
    tests = [p for p, _ in files if re.search(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$)", p)]
    code_text = "\n".join(
        (repo / p).read_text(errors="ignore")
        for p, _ in files
        if Path(p).suffix in {".py", ".ipynb", ".md", ".txt", ".toml", ".yaml", ".yml"}
        and (repo / p).exists()
    )
    signals = {k: len(re.findall(v, code_text)) for k, v in SIGNALS.items()}
    dates = git(repo, "log", "--format=%cI").splitlines()
    authors = git(repo, "log", "--format=%an").splitlines()
    shallow = git(repo, "rev-parse", "--is-shallow-repository") == "true"
    last = dates[0] if dates else None
    days = None
    if last:
        days = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).days
    return {
        **meta,
        "sha": git(repo, "rev-parse", "HEAD"),
        "default_branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "last_commit": last,
        "days_since_last_commit": days,
        "first_commit_seen": dates[-1] if dates else None,
        "commits_seen": len(dates),
        "history_truncated": shallow and len(dates) >= 300,
        "authors_seen": len(set(authors)),
        "license": detect_license(repo),
        "dependencies": deps(repo),
        "files": len(files),
        "python_files": len(py_files),
        "python_loc": loc,
        "notebooks": ext.get(".ipynb", 0),
        "test_files": len(tests),
        "ci": any(p.startswith(".github/workflows/") for p, _ in files),
        "dockerfile": any(Path(p).name.lower().startswith("dockerfile") for p, _ in files),
        "claude_md": any(Path(p).name == "CLAUDE.md" for p, _ in files),
        "git_lfs": lfs,
        "weights": weights,
        "media": media[:20],
        "media_count": len(media),
        "signals": {k: v for k, v in signals.items() if v},
        "audited_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    clones = Path(sys.argv[1])
    cands = json.loads((ROOT / "research/inventory/candidates.json").read_text())["repos"]
    out = []
    for c in cands:
        repo = clones / c["id"]
        if not c.get("url"):
            out.append({**c, "status": "not_accessible"})
        elif not (repo / ".git").exists():
            out.append({**c, "status": "clone_failed"})
        else:
            out.append({**audit(repo, c), "status": "audited"})
    json.dump({"schema": "padel-repo-audit/v1", "repos": out}, sys.stdout, indent=1,
              ensure_ascii=False)


if __name__ == "__main__":
    main()
