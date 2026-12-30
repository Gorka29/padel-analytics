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
              repo: Path | None = None, bytetrack: bool = True, swap_geo: bool | None = None,
              team_fix: bool = False) -> list[Path]:
    """`swap_geo` (T-259): None = tracker por defecto (fila `padel-tracker`); True/False = brazo explícito, con
    `tracker_kw = {"swap_geo": ...}` y el modelo `padel-tracker[swap_geo=on|off]`. `team_fix` (T-306): fila
    `padel-tracker[team_fix=on]`."""
    est = estimated_b_y(datasets_json)
    paths: list[Path] = []
    seeds = {"simdet": simdet.SEED, "bootstrap": tracking.BOOTSTRAP_SEED}
    kw = None if swap_geo is None else {"swap_geo": swap_geo}
    if team_fix:
        kw = {"team_fix": True}
    model = b02.model_ours(swap_geo, team_fix)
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
            dpath = det_path(data, c, lv)
            det_header, frames = read_detections(dpath)
            sim_meta = {"simdet": {"fp_counts": det_header.meta.get("fp_counts")}}  # conteo de FP por tipo (T-240)
            ours_meta = {**sim_meta, "detections_sha256": sha256_file(dpath), "status_checks": checks}  # T-259
            main = b02.score_prediction(clip, ident, b02.track_ours(clip, frames, b_main, kw), b_main, excluded,
                                        n_boot, classify=(lv == "cero"), pairs=True)
            row = b02.build_row(level=lv, tracker_name=model["name"], model=model, b_y=b_main,
                                metrics=main["metrics"], outside=main["outside"], diag=main["diag"],
                                extra_more={"frames_evaluated": main["frames"], **ours_meta}, **common)
            paths.append(resm.write_result(out, row, day))
            if lv == "cero":  # (e): la misma fila con el `b_y` estimado de T-234
                alt = b02.score_prediction(clip, ident, b02.track_ours(clip, frames, b_est, kw), b_est, excluded,
                                           n_boot, pairs=True)
                row = b02.build_row(level=lv, tracker_name=model["name"], model=model, b_y=b_est,
                                    metrics=alt["metrics"], outside=alt["outside"], diag=alt["diag"],
                                    b_y_label=f"-by{b_est:g}",
                                    extra_more={"frames_evaluated": alt["frames"], **ours_meta,
                                                "origin_control": b02.origin_control(main, alt, b_main, b_est)},
                                    **common)
                paths.append(resm.write_result(out, row, day))
            if bytetrack:
                paths.append(resm.write_result(out, _bytetrack_row(data, c, lv, clip, ident, excluded, n_boot,
                                                                   b_main, common, sim_meta), day))
    return paths


def _bytetrack_row(data, c, lv, clip, ident, excluded, n_boot, b_main, common, sim_meta) -> dict:
    p = det_path(data, c, lv, "trackers-bytetrack")
    model = {"name": BYTETRACK_NAME, "kind": "model", "trained_on": [], "weights_sha256": None}
    if not p.is_file():
        cause = f"no medido: no existe {_rel(p)} (venv de trackers==2.7.1 no creado o `bytetrack` no ejecutado)"
        checks = {k: list(v) for k, v in common["checks"].items()}
        checks.setdefault("incomplete", []).append(cause)
        return b02.build_row(level=lv, tracker_name=BYTETRACK_NAME, model=model, b_y=b_main, metrics={},
                             outside=b02.outside_extent_counts(clip), diag={},
                             extra_more={"not_measured": cause, **sim_meta}, **{**common, "checks": checks})
    header, frames = read_detections(p)
    info = header.meta.get("trackers", {})
    model.update(version=info.get("version"), license=info.get("license"),
                 pip_freeze_sha256=info.get("pip_freeze_sha256"))
    res = b02.score_prediction(clip, ident, b02.track_external(clip, frames, b_main), b_main, excluded, n_boot)
    return b02.build_row(level=lv, tracker_name=BYTETRACK_NAME, model=model, b_y=b_main, metrics=res["metrics"],
                         outside=res["outside"], diag=res["diag"],
                         extra_more={"frames_evaluated": res["frames"], **sim_meta,
                                     "reid_relabel": "no medido: fuera del alcance de T-132"}, **common)


# ------------------------------------------------------------------------------------------------ tablas


def _num(v, nd: int = 3) -> str:
    return "n/d" if v is None else f"{v:.{nd}f}".replace(".", ",")


def _cell(m: dict | None, nd: int = 3) -> str:
    if not m or m.get("value") is None:
        return "n/d"
    ci = m.get("ci95")
    star = "*" if (m.get("ci_diag") or {}).get("point_outside") else ""  # IC que no contiene el punto: no es evidencia
    return f"{_num(m['value'], nd)}" + (f" [{_num(ci[0], nd)}; {_num(ci[1], nd)}]{star}" if ci else " [sin IC]")


def _key(r: dict) -> tuple:
    lv = simdet.LEVEL_ORDER.index(r["level"]) if r["level"] in simdet.LEVEL_ORDER else 9
    return (r["suite"].split("-")[3], lv, not b02.is_ours(r["model"]["name"]), r["b_y"])


AVISO_GT = ("> **Aviso:** con la GT discontinua de PT100 (identidades derivadas, saltos > 1,5 m/f) IDF1, HOTA e IDsw "
            "no miden calidad de tracking ni ordenan trackers (control (f) no cumplido). `*` = el IC95 no contiene el "
            "punto (`ci_diag.point_outside`): no citarlo como evidencia.")


AVISO_TRAMOS = ("> **Aviso:** identidad por tramos continuos de la GT derivada (cada tramo, entre saltos > 1,5 m/f, con su "
                "propia biyección): mide si el tracker mantiene la identidad DENTRO de cada tramo, no entre tramos, y no ve un "
                "intercambio que coincida con un salto. IC95 condicionados a la biyección y al alineamiento de la secuencia "
                "completa. `*` = el IC95 no contiene el punto (`ci_diag.point_outside`): no citarlo como evidencia. FP incluye "
                "los falsos positivos simulados dentro de pista. Resultados `incomplete` (manifiesto sin pHash).")


def markdown(results: list[dict]) -> str:
    """Tablas de `BASELINE_RESULTS.md` a partir de los JSON de `benchmarks/results/` (las mismas cifras)."""
    rows = sorted((r for r in results if r["suite"].startswith(b02.SUITE_PREFIX)), key=_key)
    out: list[str] = []
    has_tramos = any("track_IDF1[tramos]" in r["metrics"] for r in rows)
    for clip in sorted({r["suite"].split("-")[3] for r in rows}):
        rs = [r for r in rows if r["suite"].split("-")[3] == clip]
        if has_tramos:
            for suffix, title in (("[tramos]", "todos los fotogramas"),
                                  ("[tramos,excl15]", "excluyendo ±15 f de cada fotograma ambiguo o con ≠ 4")):
                out += [(f"**{clip} — por tramos continuos `{suffix}`, {title}** (IDF1, HOTA, MOTA en [0, 1]; IDsw y FP "
                        "en cuenta; IC95 por bloques de 900 f)"), "", AVISO_TRAMOS, "",
                        "| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | FP | MOTA |", "|---|---|---|---|---|---|---|---|"]
                for r in rs:
                    m = r["metrics"]
                    if not m:
                        out.append(f"| {r['level']} | {r['model']['name']} | {r['b_y']:g} | "
                                   + " | ".join(["no medido"] * 5) + " |")
                        continue
                    out.append(f"| {r['level']} | {r['model']['name']} | {r['b_y']:g} | {_cell(m[f'track_IDF1{suffix}'])} | "
                               f"{_cell(m[f'track_HOTA{suffix}'])} | {_cell(m[f'track_IDSW{suffix}'], 0)} | "
                               f"{_cell(m[f'track_FP{suffix}'], 0)} | {_cell(m[f'track_MOTA{suffix}'])} |")
                out.append("")
        for suffix, title in (("", "todos los fotogramas"), ("[excl15]", "excluyendo ±15 f de cada fotograma ambiguo o con ≠ 4")):
            if has_tramos:
                out += [(f"**{clip} — referencia, biyección global, {title}** (IDF1 en [0, 1]; IDsw en cuenta; IC95 por "
                        "bloques de 900 f; NO mide calidad de tracking: se conserva para trazabilidad con T-132)"), "",
                        AVISO_GT, "", "| Nivel | Tracker | `b_y` | IDF1 | IDsw |", "|---|---|---|---|---|"]
            else:
                out += [f"**{clip} — {title}** (IDF1, HOTA, MOTA en [0, 1]; IDsw en cuenta; IC95 por bloques de 900 f)", "",
                        AVISO_GT, "",
                        "| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | MOTA |", "|---|---|---|---|---|---|---|"]
            for r in rs:
                m = r["metrics"]
                if not m:
                    out.append(f"| {r['level']} | {r['model']['name']} | {r['b_y']:g} | "
                               + " | ".join(["no medido"] * (2 if has_tramos else 4)) + " |")
                    continue
                if has_tramos:
                    out.append(f"| {r['level']} | {r['model']['name']} | {r['b_y']:g} | {_cell(m[f'track_IDF1{suffix}'])} | "
                               f"{_cell(m[f'track_IDSW{suffix}'], 0)} |")
                    continue
                out.append(f"| {r['level']} | {r['model']['name']} | {r['b_y']:g} | {_cell(m[f'track_IDF1{suffix}'])} | "
                           f"{_cell(m[f'track_HOTA{suffix}'])} | {_cell(m[f'track_IDSW{suffix}'], 0)} | "
                           f"{_cell(m[f'track_MOTA{suffix}'])} |")
            out.append("")
    out += ["**Identidad GT derivada por clip** (método de imagen; acuerdo = IDF1 frente al enlace métrico)", "",
            ("| Clip | Fotogramas | ≠ 4 jug. | Ambiguos < 1 m | Excluidos (±15 f) | Cortes iou / margen / hueco / salto | "
            "Fuera de ventanas | Sin etiqueta | Discontinuidades GT (> 1,5 m/f): total (consecutivas / a través de huecos) | "
            "Tramos: n (mín. / mediana / < 30 f) | Semilla | Acuerdo |"),
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for r in rows:
        clip = r["suite"].split("-")[3]
        if clip in seen or r["model"]["name"] != "padel-tracker" or r["level"] != "cero" or r["b_y"] != pt100.B_Y_CANONICAL:
            continue
        seen.add(clip)
        g = r["gt_identity"]
        c, o = g["cuts_by_cause"], g["cuts_outside_windows_by_cause"]
        sg = g.get("gt_segments") or {}
        out.append(f"| {clip} | {g['frames']} | {g['frames_not_4_players']} | {g['frames_ambiguous_lt_1m']} | "
                   f"{g['frames_excluded_by_windows']} | {c['iou']} / {c['margen']} / {c['hueco']} / {c.get('salto', 'n/d')} | "
                   f"{g['cuts_outside_windows']} ({o['iou']} / {o['margen']} / {o['hueco']} / {o.get('salto', 'n/d')}) | "
                   f"{g['unlabeled_players']} | {g['gt_discontinuities']} "
                   f"({g.get('gt_discontinuities_consecutive', 'n/d')} / {g.get('gt_discontinuities_across_gaps', 'n/d')}) | "
                   f"{sg.get('n', 'n/d')} ({sg.get('min_len', 'n/d')} / {sg.get('median_len', 'n/d')} / "
                   f"{sg.get('lt_30f', 'n/d')}) | {g['seed_frame']} | {_num(g['agreement_idf1_vs_metric_link'], 4)} |")
    out += ["", "**Posiciones fuera de `extent`** (zona ignorada) y hechos del clip", "",
            ("| Clip | Posiciones GT | Fuera de `extent` | Fracción | Fotogramas de vídeo | Imágenes JSON pose | "
            "Imágenes JSON homografía |"), "|---|---|---|---|---|---|---|"]
    seen = set()
    for r in rows:
        clip = r["suite"].split("-")[3]
        if clip in seen:
            continue
        seen.add(clip)
        o, f = r["outside_extent"], r["clip"]
        out.append(f"| {clip} | {o['gt_positions']} | {o['outside_extent']} | {_num(o['fraction_outside'], 4)} | "
                   f"{f['video_frames_at_30fps']} | {f['images_pose_json']} | {f['images_homography_json']} |")
    out += ["", ("**Nuestro tracker: diagnóstico** (cámara recuperada, detecciones con punto de apoyo `None`, error de "
            "posición frente a la GT emparejada, cambios de lado detectados)"), "",
            ("| Clip | Nivel | `b_y` | Cámara | `None` / detecciones | Error mediana / p95 (m) | Cambios de lado tracker | "
            "Cambios de lado GT |"), "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not b02.is_ours(r["model"]["name"]):
            continue
        d = r["tracker_diag"]
        e = d["position_error_m"]
        out.append(f"| {r['suite'].split('-')[3]} | {r['level']} | {r['b_y']:g} | {d['camera_recovered']} | "
                   f"{d['ground_position_none']} / {d['detections']} | {_num(e['median'], 3)} / {_num(e['p95'], 3)} | "
                   f"{len(d['side_changes'])} | {len(d['gt_side_changes'])} |")
    out += ["", "**Control (f) y origen (e)**", "",
            ("| Clip | IDF1 [excl15] `b_y` = 20 | IDF1 [excl15] `b_y` estimado | ΔIDF1 (todos) | ΔIDF1 [excl15] | "
            "IDF1 [excl15] por tramos (diagnóstico) | IDsw (nivel cero) por causa |"), "|---|---|---|---|---|---|---|"]
    for r in rows:
        oc = r.get("origin_control")
        if not oc:
            continue
        clip = r["suite"].split("-")[3]
        main = next(x for x in rows if x["suite"] == f"{b02.SUITE_PREFIX}-{clip}-cero" and x["model"]["name"] == "padel-tracker")
        ex = oc["track_IDF1[excl15]"]
        seg = main["tracker_diag"].get("segmented_idf1", {})
        causes = ", ".join(f"{k}: {v}" for k, v in main["tracker_diag"].get("idsw_causes", {}).items())
        out.append(f"| {clip} | {_num(ex['main'], 4)} | {_num(ex['estimated'], 4)} (`b_y` = {oc['b_y_estimated']:g}) | "
                   f"{_num(oc['track_IDF1']['delta'], 4)} | {_num(ex['delta'], 4)} | "
                   f"{_num(seg.get('idf1_excl15'), 4)} ({seg.get('segments')} tramos) | {causes} |")
    if has_tramos:
        out += ["", ("**Control (c) y origen (e)** (T-240: IDF1 por tramos `[tramos,excl15]`, umbral 0,95, sólo nivel cero con "
                "`b_y` = 20 y nuestro tracker; ΔIDF1 por tramos con el `b_y` estimado)"), "",
                ("| Clip | Control (c): IDF1 `[tramos,excl15]` | Umbral | Cumplido | IDF1 `[tramos,excl15]` `b_y` estimado | "
                 "ΔIDF1 `[tramos]` | ΔIDF1 `[tramos,excl15]` | IDsw nivel cero por causa (por tramos) |"),
                "|---|---|---|---|---|---|---|---|"]
        for r in rows:  # la fila principal lleva el control (c); la de `b_y` estimado, `origin_control`
            cc = r.get("control_c")
            if not (cc and cc["applies"]):
                continue
            clip = r["suite"].split("-")[3]
            est = next((x for x in rows if x["suite"].split("-")[3] == clip and x.get("origin_control")), None)
            oc = est["origin_control"] if est else None
            ex, ts = (oc["track_IDF1[tramos,excl15]"], oc["track_IDF1[tramos]"]) if oc else ({}, {})
            causes = ", ".join(f"{k}: {v}" for k, v in r["tracker_diag"].get("idsw_causes_tramos", {}).items())
            by = f" (`b_y` = {oc['b_y_estimated']:g})" if oc else ""
            out.append(f"| {clip} | {_num(cc['value'], 4)} | {_num(cc['threshold'], 2)} | "
                       f"{'sí' if cc['met'] else 'no'} | {_num(ex.get('estimated'), 4)}{by} | "
                       f"{_num(ts.get('delta'), 4)} | {_num(ex.get('delta'), 4)} | {causes} |")
        out += ["", ("**Falsos positivos simulados por tipo** (`extra.simdet.fp_counts`: fuera de pista / reflejo / dentro "
                "de pista)"), "", "| Clip | Nivel | Fuera | Reflejo | Dentro |", "|---|---|---|---|---|"]
        for r in rows:
            fc = (r.get("simdet") or {}).get("fp_counts")
            if r["model"]["name"] != "padel-tracker" or r["b_y"] != pt100.B_Y_CANONICAL or not fc:
                continue
            out.append(f"| {r['suite'].split('-')[3]} | {r['level']} | {fc['fuera']} | {fc['reflejo']} | {fc['dentro']} |")
    return "\n".join(out) + "\n"


def cmd_table(results: Path) -> int:
    rs = [json.loads(p.read_text()) for p in sorted(results.glob("*B-02-PT100*.json"))]
    if not rs:
        print(f"sin resultados B-02 en {results}", file=sys.stderr)
        return EXIT_DATA
    sys.stdout.write(markdown(rs))
    return EXIT_OK


# ------------------------------------------------------------------------------------------------ decide (T-259)

DECIDE_NOTE = ("> **Aviso:** resultados `incomplete` por falta de pHash (manifiesto sin vídeo, ADR-021): comparación "
               "pareada de `swap_geo` (mismo commit, manifiesto y `detections` por SHA-256; ADR-027), NO es línea "
               "base. IC95 condicionados (no son IC de la diferencia pareada) y no entran en la regla. `*` = el IC95 "
               "no contiene el punto. IDsw y IDF1 por tramos de la GT derivada.")


def _arm(r: dict) -> str:
    return "on" if r["model"]["name"].endswith("[swap_geo=on]") else "off"


def decide_table(rows: list[dict]) -> str:
    """Tabla de (a) de T-259: una fila por celda y brazo (más las de `b_y` estimado, informativas)."""
    out = [DECIDE_NOTE, "",
           ("| Clip | Nivel | `b_y` | `swap_geo` | IDF1 `[tramos,excl15]` | HOTA `[tramos,excl15]` | IDsw `[tramos]` | "
            "compañeros `[tramos]` | rivales `[tramos]` | compañeros (global) | swaps | provisionales cambiados |"),
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def key(r: dict) -> tuple:
        return (r["suite"].split("-")[3], simdet.LEVEL_ORDER.index(r["level"]), r["b_y"] != 20.0, _arm(r))

    for r in sorted(rows, key=key):
        m, d = r["metrics"], r["tracker_diag"]
        pt, pg = d["idsw_pairs_tramos"], d["idsw_pairs"]
        out.append(f"| {r['suite'].split('-')[3]} | {r['level']} | {r['b_y']:g} | {_arm(r)} | "
                   f"{_cell(m['track_IDF1[tramos,excl15]'])} | {_cell(m['track_HOTA[tramos,excl15]'])} | "
                   f"{_cell(m['track_IDSW[tramos]'], 0)} | {pt['companeros']} | {pt['rivales']} | {pg['companeros']} | "
                   f"{d['swaps']} | {d['provisional_frames_changed']} |")
    cero = [r for r in sorted(rows, key=key)
            if r["level"] == "cero" and r["b_y"] == 20.0 and "idsw_causes_tramos" in r["tracker_diag"]]
    if cero:
        out += ["", "**IDsw por causa `[tramos]` (`classify_idsw`, nivel cero)**", "",
                "| Clip | `swap_geo` | " + " | ".join(b02.IDSW_CAUSES) + " |", "|---|---|" + "---|" * len(b02.IDSW_CAUSES)]
        for r in cero:
            c = r["tracker_diag"]["idsw_causes_tramos"]
            out.append(f"| {r['suite'].split('-')[3]} | {_arm(r)} | " + " | ".join(str(c[k]) for k in b02.IDSW_CAUSES) + " |")
    return "\n".join(out) + "\n"


def cmd_decide(results: Path, day: str) -> int:
    """Imprime la tabla de (a) y el veredicto de (b); 0 con veredicto, 2 si los datos no permiten decidir."""
    rows = [json.loads(p.read_text()) for p in sorted(results.glob(f"{day}_B-02-PT100-*padel-tracker-swap-geo-*.json"))]
    off = [r for r in rows if r["model"]["name"].endswith("[swap_geo=off]")]
    on = [r for r in rows if r["model"]["name"].endswith("[swap_geo=on]")]
    if rows:
        sys.stdout.write(decide_table(rows) + "\n")
    v = b02.swap_geo_verdict(off, on)
    print(f"**Veredicto: {v['verdict']}**")
    if v["verdict"] == "no_decidible":
        for m in v["reasons"]:
            print(f"- {m}")
        return EXIT_BAD
    for f in v["fails"]:
        print(f"- falla {f['rule']}: " + ", ".join(f"{k}={x}" for k, x in f.items() if k != "rule"))
    return EXIT_OK


# ------------------------------------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "pt100")
    ap.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sp = sub.add_parser("specs")
    sp.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "specs")
    tb = sub.add_parser("table")
    tb.add_argument("--results", type=Path, default=ROOT / "benchmarks" / "results")
    dc = sub.add_parser("decide")
    dc.add_argument("--results", type=Path, default=ROOT / "benchmarks" / "results")
    dc.add_argument("--day", required=True)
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
            arms = s.add_mutually_exclusive_group()
            arms.add_argument("--swap-geo", choices=("on", "off"), default=None,
                              help="brazo explícito de la corrección geométrica (T-259); sin él, el tracker por defecto")
            arms.add_argument("--team-fix", choices=("on",), default=None,
                              help="deshacer la mezcla de parejas encendida (T-306); usar con --out fuera de "
                                   "benchmarks/results/")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return cmd_prepare(a.data, a.datasets_json)
    if a.cmd == "specs":
        return cmd_specs(a.data, a.out)
    if a.cmd == "table":
        return cmd_table(a.results)
    if a.cmd == "decide":
        return cmd_decide(a.results, a.day)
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
                           n_boot=a.n_boot, day=day, bytetrack=not a.no_bytetrack,
                           swap_geo=None if a.swap_geo is None else a.swap_geo == "on",
                           team_fix=a.team_fix == "on"):
            print(p)
    except (manm.SpecError, OSError, ValueError, gi.NoSeedError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
