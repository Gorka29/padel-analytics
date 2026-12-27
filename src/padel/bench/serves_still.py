"""Medida real de las dos reglas de quietud (T-303, diseño D5–D7): `FinalM_1` (no ciega) y `FinalF_1` (a ciegas).

`root` es la copia con los datos (PT100, `research_only`): todo lo derivado vive en `<root>/runs/T-303/`. `code_root`
es la copia del código: su commit y la configuración. Lo que se imprime y lo que se versiona son sólo recuentos,
cifras agregadas y SHA-256, nunca un instante ni un caso suelto. Cada medida se ejecuta una sola vez.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from padel.analytics import serves
from padel.analytics.serves import ServeParams, feet_from_frames, player_tracks
from padel.bench import points_real
from padel.bench import serves_real as sr
from padel.bench import serves_study as st
from padel.bench.b03_range import sha256_file
from padel.bench.result import git_info
from padel.bench.serve_marks import read_marks
from padel.court import CourtCalibration
from padel.detections_io import iter_detections, read_detection_columns
from padel.tracking.lens_input import prepare as prepare_lens

SCHEMA = "padel.serves_still/1"
RESULT_SCHEMA = "padel.serves_still_measure/1"
SCALES = ("server_still_scale", "receiver_still_scale")
PROFILE_NAME = "t303.json"
CUT_ALL = -1.0  # `FinalF_1` no tiene tramos: cuentan todas las marcas


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != SCHEMA:
        raise sr.RealError(f"configuración no válida: se esperaba el esquema {SCHEMA}")
    return cfg


def _values(cfg: dict[str, Any]) -> dict[str, float]:
    return {name: cfg[name] for name in SCALES}


def _code_sha() -> dict[str, str]:
    """SHA-256 del código que mide."""
    files = (serves.__file__, sr.__file__, st.__file__, sys.modules[__name__].__file__)
    return {Path(f).name: sha256_file(Path(f)) for f in files}


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _open(config_path: str | Path, code_root: str | Path) -> tuple[dict[str, Any], dict[str, Any], Path, str]:
    """Comprobaciones de toda orden: árbol limpio en el código y `t300.json` con su SHA-256.

    Devuelve `(configuración, t300, carpeta de la configuración, commit)`."""
    cfg, folder = load_config(config_path), Path(config_path).resolve().parent
    git = git_info(code_root)
    if git["sha"] is None or git["dirty"]:
        raise sr.RealError("hay cambios sin commit (o no hay git) en el código")
    path = folder / cfg["t300"]["path"]
    if not path.is_file() or sha256_file(path) != cfg["t300"]["sha256"]:
        raise sr.RealError("SHA-256 de t300.json distinto del fijado")
    return cfg, sr.load_config(path), folder, git["sha"]


def _versioned(code_root: str | Path, path: Path) -> None:
    """`path` tiene que estar en git (el árbol limpio ya garantiza que es lo comprometido)."""
    res = subprocess.run(["git", "-C", str(code_root), "ls-files", "--error-unmatch", "--", str(path)],
                         check=False, capture_output=True)
    if not path.is_file() or res.returncode != 0:
        raise sr.RealError(f"falta {path.name} versionado")


def _points_config(cfg: dict[str, Any], folder: Path, root: Path) -> dict[str, Any]:
    """La configuración de detecciones y calibración con las rutas de datos resueltas desde `root`."""
    out = points_real.load_config(folder / cfg["points"])
    out["video"] = {**out["video"], "file": str(root / out["video"]["file"])}
    for key in ("pose", "homography"):
        out[key] = {**out[key], "path": str(root / out[key]["path"])}
    return out


# ------------------------------------------------------------------------------------ detecciones, calibración, pies
def detections(config_path: str | Path, root: str | Path, code_root: str | Path) -> dict[str, Any]:
    """`detections.jsonl` de `FinalF_1` sin pelota, por la ruta de T-294."""
    cfg, _, folder, _ = _open(config_path, code_root)
    root = Path(root).resolve()
    work = root / cfg["work"]
    work.mkdir(parents=True, exist_ok=True)
    stats = points_real.run_detections(_points_config(cfg, folder, root), work)
    return {**stats, "sha256": sha256_file(work / points_real.DETECTIONS_NAME)}


def calib(config_path: str | Path, root: str | Path, code_root: str | Path,
          start: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """`calib.json` de `FinalF_1` por el método de T-294 (c): `(informe, SHA-256)`."""
    cfg, _, folder, _ = _open(config_path, code_root)
    root = Path(root).resolve()
    work = root / cfg["work"]
    work.mkdir(parents=True, exist_ok=True)
    report = points_real.run_calib(_points_config(cfg, folder, root), work, start_path=start)
    return report, sha256_file(work / points_real.CALIB_NAME)


def prepare(config_path: str | Path, root: str | Path, code_root: str | Path) -> dict[str, Any]:
    """Caché de pies (sin eventos: no hay pelota) y SHA-256 de detecciones, calibración y caché en la configuración."""
    cfg, _, folder, _ = _open(config_path, code_root)
    root = Path(root).resolve()
    work = root / cfg["work"]
    if (work / "measure_f.started").exists() or (folder / "t303_measure_f.json").exists():
        raise sr.RealError("la medida de FinalF_1 ya existe: sus entradas no se vuelven a preparar")
    det, calib_path = work / points_real.DETECTIONS_NAME, work / points_real.CALIB_NAME
    calib_report = work / points_real.CALIB_REPORT_NAME
    for path in (det, calib_path, calib_report):
        if not path.is_file():
            raise sr.RealError(f"falta {path.name}: ejecuta antes detections y calib")
    points = _points_config(cfg, folder, root)
    header, stream = iter_detections(det)
    with stream:
        if header.meta != points_real.expected_meta(points):
            raise sr.RealError("la cabecera de las detecciones no casa con la configuración")
    source = json.loads(calib_path.read_text(encoding="utf-8")).get("source")
    decision = json.loads(calib_report.read_text(encoding="utf-8")).get("decision")
    if source not in points_real.CALIB_SOURCES or source != decision:
        raise sr.RealError("calib.json no es la decisión de calib_report.json")
    cols = read_detection_columns(det, embeddings=False)
    if len(cols) != points["expected"]["records"]:
        raise sr.RealError(f"{len(cols)} registros en vez de {points['expected']['records']}")
    calibration = CourtCalibration.load(calib_path)
    prep = prepare_lens(cols.to_frames(), calibration, cols.header.image_size)
    feet = feet_from_frames(prep.frames, prep.calib)
    cache = work / "inputs.npz"
    sr.save_inputs(cache, sr.Inputs(np.asarray(cols.t, float), np.asarray(cols.frames, np.int64), feet, None, None))
    cfg["sha256"] = {"detections": sha256_file(det), "calib": sha256_file(calib_path), "cache": sha256_file(cache)}
    _write_json(Path(config_path), cfg)
    return {"n_frames": len(cols), "sha256": cfg["sha256"]}


# ------------------------------------------------------------------------------------------------------- las medidas
def _rows_of(data: sr.Inputs, params: ServeParams, tracks, marks, ball: bool, cut_s: float, tramo: str,
             t300: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """`(puntuación y resumen, casos)` de una fila con `params`."""
    emissions = sr.emissions_of(sr._detect(data, params, ball))
    score = sr.score_points(marks, emissions, cut_s, t300["tol_s"], t300["tol_info_s"], t300["fp_margin_s"], tramo)
    cases = st.classify(data, params, marks, ball, cut_s, t300["tol_s"], t300["fp_margin_s"], tramo, tracks)
    if (len(cases["fn"]), len(cases["fp"])) != (score["fn"], score["fp"]):
        raise sr.RealError("los casos clasificados no son los FN y FP puntuados")
    return {"score": score, "summary": st.summarize(cases)}, cases


def _changes(before: tuple[dict, dict], after: tuple[dict, dict], tol_s: float) -> dict[str, Any]:
    """Del antes al después, a partir de `(puntuación, casos)`: saques recuperados y perdidos (por marca) y FP nuevos
    y desaparecidos por contexto. Los FP se emparejan uno a uno por el instante del saque que los representa, el más
    cercano primero y a ≤ `tol_s`."""
    (score_a, a), (score_b, b) = before, after
    missed_a, missed_b = {c["mark"] for c in a["fn"]}, {c["mark"] for c in b["fn"]}
    recovered, lost = len(missed_a - missed_b), len(missed_b - missed_a)
    pairs = sorted((abs(x["t"] - y["t"]), i, j) for i, x in enumerate(a["fp"]) for j, y in enumerate(b["fp"])
                   if abs(x["t"] - y["t"]) <= tol_s + 1e-9)
    used_a: set[int] = set()
    used_b: set[int] = set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)

    def by_context(cases: list[dict], used: set[int]) -> dict[str, Any]:
        left = [c["context"] for i, c in enumerate(cases) if i not in used]
        return {"total": len(left), "context": {str(k): left.count(k) for k in st.CONTEXTS}}

    new, gone = by_context(b["fp"], used_b), by_context(a["fp"], used_a)
    if (recovered - lost != score_b["tp"] - score_a["tp"]
            or new["total"] - gone["total"] != score_b["fp"] - score_a["fp"]):
        raise sr.RealError("los recuperados, perdidos, FP nuevos y desaparecidos no cuadran con TP y FP")
    return {"recovered": recovered, "lost": lost, "fp_new": new, "fp_gone": gone}


def _start(work: Path, out: Path, name: str) -> None:
    """Negativa si la medida ya tiene resultado o marca de inicio."""
    for path in (work / f"{name}.json", out, work / f"{name}.started"):
        if path.exists():
            raise sr.RealError(f"{path.name} ya existe: la medida se hace una sola vez")


def _mark_started(work: Path, name: str) -> None:
    work.mkdir(parents=True, exist_ok=True)
    with (work / f"{name}.started").open("x", encoding="utf-8"):
        pass


def _write_result(work: Path, out: Path, name: str, cases: dict, doc: dict[str, Any]) -> None:
    """El detalle por caso y el resultado en `runs/`, y el agregado en el repo al final."""
    detail = f"cases_{name.rsplit('_', 1)[1]}.json"  # cases_m.json o cases_f.json
    _write_json(work / detail, {"schema": RESULT_SCHEMA, "commit": doc["commit"], "rows": cases})
    _write_json(work / f"{name}.json", doc)
    _write_json(out, doc)


def _close(a: Any, b: Any) -> bool:
    """Enteros y textos exactos, decimales a 1e-9."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(
            _close(a[k], b[k]) for k in a)
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(map(_close, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9
    return type(a) is type(b) and a == b


def measure_m(config_path: str | Path, root: str | Path, code_root: str | Path) -> dict[str, Any]:
    """`FinalM_1` antes (perfil de T-300) y después (con las dos reglas), en las filas de T-302. No es ciega."""
    cfg, t300, folder, commit = _open(config_path, code_root)
    root = Path(root).resolve()
    work, out = root / cfg["work"], folder / "t303_measure_m.json"
    _start(work, out, "measure_m")
    profile = t300.get("profile")
    if not profile:
        raise sr.RealError("t300.json no tiene el perfil ajustado")
    hashes = {name: t300["inputs"][name]["sha256"] for name in ("detections", "calib", "report")}
    for name in hashes:
        sr.check_input(t300, root, name)
    for name, path, want in (("marks", t300["inputs"]["marks"]["path"], profile["marks_sha256"]),
                             ("la caché", t300["cache"], profile["cache_sha256"])):
        if not (root / path).is_file() or sha256_file(root / path) != want:
            raise sr.RealError(f"SHA-256 de {name} distinto del fijado en el perfil (o falta {path})")
    hashes |= {"marks": profile["marks_sha256"], "cache": profile["cache_sha256"]}
    reference = json.loads((folder / cfg["reference"]).read_text(encoding="utf-8"))["rows"]
    marks, _ = sr._marks(t300, root)
    data = sr.load_inputs(root / t300["cache"])
    before = sr.profile_params(t300)
    after = replace(before, **_values(cfg))
    _mark_started(work, "measure_m")

    tracks = player_tracks(data.t, data.feet, before)  # las escalas no cambian la preparación de los jugadores
    old = {}
    for row, (tramo, ball) in st.ROWS.items():
        old[row] = _rows_of(data, before, tracks, marks, ball, t300["cut_s"], tramo, t300)
        got = {**{k: old[row][0]["score"][k] for k in st._REPRODUCED}, **old[row][0]["summary"]}
        want = {k: v for k, v in reference[row].items() if k not in ("tramo", "label")}
        if not _close(json.loads(json.dumps(got)), want):
            differ = sorted(k for k in set(got) | set(want) if not _close(json.loads(json.dumps(got.get(k))),
                                                                           want.get(k)))
            counts = "/".join(str(got[k]) for k in ("tp", "fp", "fn"))
            expected = "/".join(str(want.get(k)) for k in ("tp", "fp", "fn"))
            raise sr.RealError(f"el «antes» de {row} no se reproduce: TP/FP/FN {counts} frente a {expected}; difieren "
                               f"{', '.join(differ)}")

    rows, cases = {}, {}
    for row, (tramo, ball) in st.ROWS.items():
        new = _rows_of(data, after, tracks, marks, ball, t300["cut_s"], tramo, t300)
        label = t300["labels"]["players"] + (f"; {t300['labels']['ball']}" if ball else "")
        rows[row] = {"tramo": tramo, "label": label, "before": old[row][0], "after": new[0],
                     "changes": _changes((old[row][0]["score"], old[row][1]), (new[0]["score"], new[1]),
                                         t300["tol_s"])}
        cases[row] = {"before": old[row][1], "after": new[1]}
    doc = {"schema": RESULT_SCHEMA, "commit": commit, "label": f"no ciega; {t300['labels']['players']}",
           "values": _values(cfg), "code_sha256": _code_sha(), "sha256": hashes, "rows": rows}
    _write_result(work, out, "measure_m", cases, doc)
    return doc


def _decide(before: dict[str, Any], after: dict[str, Any], rule: dict[str, Any]) -> dict[str, Any]:
    """La regla (f) con fracciones exactas, borde incluido: `sí`, `no` o `provisional` (pocas marcas)."""
    out: dict[str, Any] = {"result": "no", "recall_gain": None, "precision_change": None}
    if before["emissions"] and after["emissions"] and before["marks"]:
        recall = [Fraction(s["tp"], s["tp"] + s["fn"]) for s in (before, after)]
        precision = [Fraction(s["tp"], s["tp"] + s["fp"]) for s in (before, after)]
        out["recall_gain"] = float(recall[1] - recall[0])
        out["precision_change"] = float(precision[1] - precision[0])
        if (recall[1] - recall[0] >= Fraction(str(rule["recall_gain"]))
                and precision[1] >= precision[0] - Fraction(str(rule["precision_drop"]))):
            out["result"] = "sí"
    if before["marks"] < rule["min_marks"]:
        out["result"] = "provisional"
    return out


def measure_f(config_path: str | Path, root: str | Path, code_root: str | Path) -> dict[str, Any]:
    """`FinalF_1`, a ciegas: la fila sólo jugadores, antes y después, con todas las marcas, y la decisión (f)."""
    cfg, t300, folder, commit = _open(config_path, code_root)
    root = Path(root).resolve()
    work, out = root / cfg["work"], folder / "t303_measure_f.json"
    _start(work, out, "measure_f")
    first = folder / "t303_measure_m.json"
    _versioned(code_root, first)
    done = json.loads(first.read_text(encoding="utf-8"))
    code = _code_sha()
    if done["code_sha256"] != code or done["values"] != _values(cfg):
        raise sr.RealError("el código o los valores han cambiado desde la medida de FinalM_1")
    files = {"detections": work / points_real.DETECTIONS_NAME, "calib": work / points_real.CALIB_NAME,
             "cache": work / "inputs.npz"}
    for name, path in files.items():
        if not path.is_file() or sha256_file(path) != cfg["sha256"].get(name):
            raise sr.RealError(f"SHA-256 de {name} distinto del fijado por prepare (o falta {path.name})")
    marks_path = root / cfg["marks"]
    if not marks_path.is_file():
        raise sr.RealError(f"falta la entrada marks: {cfg['marks']}")
    marks, marks_sha = read_marks(marks_path), sha256_file(marks_path)
    data = sr.load_inputs(files["cache"])
    before = sr.profile_params(t300)
    after = replace(before, **_values(cfg))
    _mark_started(work, "measure_f")

    tracks = player_tracks(data.t, data.feet, before)
    old, new = (_rows_of(data, p, tracks, marks, False, CUT_ALL, "measure", t300) for p in (before, after))
    label = f"{t300['labels']['players']}; sin pelota"
    row = {"tramo": "todo", "label": label, "before": old[0], "after": new[0],
           "changes": _changes((old[0]["score"], old[1]), (new[0]["score"], new[1]), t300["tol_s"])}
    outside = {when: len(sr.emissions_of(sr._detect(data, p, False))) - s["score"]["emissions"]
               for when, p, s in (("before", before, old[0]), ("after", after, new[0]))}
    doc = {"schema": RESULT_SCHEMA, "commit": commit, "label": label, "values": _values(cfg), "code_sha256": code,
           "sha256": {**cfg["sha256"], "marks": marks_sha}, "marks_total": len(marks), "emissions_outside": outside,
           "decision": _decide(old[0]["score"], new[0]["score"], cfg["rule"]),
           "t300_rule": sr.verdict(new[0]["score"], t300["rule"], t300["min_marks_rule"]), "rows": {"ii": row}}
    _write_result(work, out, "measure_f", {"ii": {"before": old[1], "after": new[1]}}, doc)
    return doc


def profile(config_path: str | Path, code_root: str | Path) -> Path:
    """`t303.json` (el perfil de T-300 con las dos reglas), sólo si la medida versionada de `FinalF_1` dice «sí»."""
    cfg, t300, folder, _ = _open(config_path, code_root)
    measured = folder / "t303_measure_f.json"
    _versioned(code_root, measured)
    doc = json.loads(measured.read_text(encoding="utf-8"))
    if doc["decision"]["result"] != "sí":
        raise sr.RealError(f"la decisión es «{doc['decision']['result']}»: no se crea {PROFILE_NAME}")
    if doc["values"] != _values(cfg):
        raise sr.RealError("los valores de la configuración no son los medidos")
    target = folder / PROFILE_NAME
    _write_json(target, {"serve_params": {**t300["profile"]["serve_params"], **doc["values"]}})
    return target
