"""`padel bench b03 report`: las tablas del informe de B-03 en Markdown, sacadas de los ficheros de resultado (T-289).

Así ninguna cifra se copia a mano: cada valor es el del JSON a 4 decimales y cada fichero se cita con su SHA-256. CPU, sin
torch ni OpenCV, y sólo lee. La regla para comparar las dos semillas se fijó antes de medirlas.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from padel.detection.ball_models import SPECS

LABEL_RULE = "labeled-range/v1"
PAIR = ("tracknetv2bg@288x512", "wasb@288x512")  # los dos con segunda semilla
SEED_METRIC = "ball_f1@8px[f1opt]"
MISSING = "—"
FIXED_576 = "RTX 4090 con tope de 26 h, ampliado de 12 h por decisión del usuario"
LIMITS = (
    ("Dos semillas no dan un intervalo entre semillas. El IC95 de cada fila es de los fotogramas del partido, no del "
     "entrenamiento."),
    "Un solo partido de test, misma sede y cámara de TV que el de entrenamiento; no es nuestra cámara.",
    "`tracknetv2@288x512` queda a 1,37 puntos del primero y sólo tiene una semilla: no está descartado.",
    "Se publican las dos semillas de cada modelo; nunca sólo la mejor ni sólo la media. `tracker` es informativo.",
    "Ningún veredicto elige detector para T-031: el protocolo (§1) no deja decidir sólo con PT100.",
)


def seed_verdict(values: dict[str, dict[int, float | None]], pair: tuple[str, str] = PAIR) -> str:
    """Veredicto de semillas sobre `ball_f1@8px[f1opt]`, `raw`, rango etiquetado. `values[modelo][semilla]`."""
    missing = [f"{m} semilla {s}" for s in (0, 1) for m in pair if values.get(m, {}).get(s) is None]
    if missing:
        return "sin ganador: falta " + " y ".join(missing)
    a, b = pair
    diffs = [round(values[a][s] - values[b][s], 12) for s in (0, 1)]
    if diffs[0] * diffs[1] <= 0:  # cambia el orden, o hay empate en alguna semilla
        return "no hay ganador entre los dos"
    between_seeds = max(round(abs(values[m][0] - values[m][1]), 12) for m in pair)
    if min(abs(d) for d in diffs) <= between_seeds:
        return "el orden se repite, pero no se distingue de la variación entre semillas"
    first, second = (a, b) if diffs[0] > 0 else (b, a)
    return f"{first} queda por delante de {second} en las dos semillas, en este partido"


def _num(v: Any) -> str:
    if v is None:
        return MISSING
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _get(doc: Any, *keys: str) -> Any:
    for k in keys:
        doc = doc.get(k) if isinstance(doc, dict) else None
    return doc


def _metric(doc: dict, name: str) -> str:
    return _num(_get(doc, "metrics", name, "value"))


def _ci(doc: dict, name: str) -> str:
    ci = _get(doc, "metrics", name, "ci95")
    return f"{_num(ci[0])}–{_num(ci[1])}" if ci else MISSING


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(r) + " |" for r in rows), ""]


def _load(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Las filas, comprobadas. Cualquier fila que no se pueda comparar → `ValueError` sin imprimir nada."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        data = Path(path).read_bytes()
        doc = json.loads(data)
        name, mode = _get(doc, "model", "name"), _get(doc, "selection", "mode")
        if not name or not mode:
            raise ValueError(f"{path}: no es un fichero de resultado de B-03")
        if str(doc.get("status")).startswith("invalid_"):
            raise ValueError(f"{path}: estado {doc.get('status')}")
        if _get(doc, "label_rule", "name") != LABEL_RULE:
            raise ValueError(f"{path}: sin la regla {LABEL_RULE}")
        seed = int(_get(doc, "training", "seed") or 0)
        base = name.removesuffix(f"-{mode}").removesuffix(f"-s{seed}")
        rows.append({"path": str(path), "sha": hashlib.sha256(data).hexdigest(), "doc": doc, "name": name,
                     "base": base, "seed": seed, "mode": mode})
    if not rows:
        raise ValueError("no hay ningún --result")
    first = rows[0]["doc"]
    seen: set[str] = set()
    for r in rows:
        doc = r["doc"]
        if doc.get("suite") != first.get("suite"):
            raise ValueError(f"{r['path']}: es de otra suite ({doc.get('suite')})")
        if any(_get(doc, "gt", k) != _get(first, "gt", k) for k in ("version", "test_sha256", "val_sha256")):
            raise ValueError(f"{r['path']}: es de otra GT")
        if r["name"] in seen:
            raise ValueError(f"{r['path']}: fila repetida ({r['name']})")
        seen.add(r["name"])
    order = list(SPECS)
    return sorted(rows, key=lambda r: (order.index(r["base"]) if r["base"] in order else len(order), r["base"],
                                       r["seed"], r["mode"]))


def _head(r: dict) -> list[str]:
    return [r["base"], str(r["seed"]), r["mode"]]


def _main_rows(rows: list[dict], tag: str) -> list[list[str]]:
    """Cifras de una variante (`f1opt`, `strict`, `lax`) en el rango etiquetado."""
    out = []
    for r in rows:
        d = r["doc"]
        out.append([*_head(r), str(d.get("status") or MISSING), _num(_get(d, "thresholds", tag, "threshold")),
                    _metric(d, f"ball_precision@8px[{tag}]"), _metric(d, f"ball_recall@8px[{tag}]"),
                    _metric(d, f"ball_f1@8px[{tag}]"), _ci(d, f"ball_f1@8px[{tag}]"),
                    _metric(d, f"ball_precision@4px[{tag}]"), _metric(d, f"ball_recall@4px[{tag}]"),
                    _metric(d, f"ball_f1@4px[{tag}]"), _ci(d, f"ball_f1@4px[{tag}]")])
    return out


def render(paths: Sequence[str | Path]) -> str:
    rows = _load(paths)
    first = rows[0]["doc"]
    main = ["modelo", "semilla", "selección", "estado", "umbral", "P@8", "R@8", "F1@8", "IC95 F1@8", "P@4", "R@4", "F1@4",
            "IC95 F1@4"]
    key = ["modelo", "semilla", "selección"]
    out = [f"### Informe de {first.get('suite')} (GT {_get(first, 'gt', 'version') or MISSING})", ""]
    for tag, title in (("f1opt", "Nota principal: rango etiquetado, umbral f1opt (`ball_f1@8px` principal, `@4px` secundaria)"),
                       ("strict", "Rango etiquetado, umbral estricto"), ("lax", "Rango etiquetado, umbral laxo")):
        out += [f"#### {title}", ""] + _table(main, _main_rows(rows, tag))

    out += ["#### Con y sin pelota (rango etiquetado)", ""]
    split_rows = []
    for r in rows:
        d = r["doc"]
        for tag in ("f1opt", "strict", "lax"):
            split_rows.append([*_head(r), tag, _metric(d, f"ball_precision@8px[con_pelota,{tag}]"),
                               _metric(d, f"ball_recall@8px[con_pelota,{tag}]"),
                               _metric(d, f"ball_f1@8px[con_pelota,{tag}]"),
                               _metric(d, f"ball_fp_per_1000[sin_pelota,{tag}]"),
                               _ci(d, f"ball_fp_per_1000[sin_pelota,{tag}]")])
    out += _table([*key, "umbral", "P@8 con pelota", "R@8 con pelota", "F1@8 con pelota", "FP/1000 vacíos",
                   "IC95 FP/1000"], split_rows)

    out += ["#### Clip entero, al lado (no es la nota principal)", ""]
    full_rows = []
    for r in rows:
        d = r["doc"]
        outside = _get(d, "labeled_range", "test", "outside")
        full_rows.append([*_head(r), _num(sum(outside.values()) if outside else None),
                          *(_metric(d, f"ball_{m}[clip_completo,f1opt]") for m in
                            ("precision@8px", "recall@8px", "f1@8px", "precision@4px", "recall@4px", "f1@4px")),
                          _metric(d, "ball_fp_per_1000[sin_pelota,clip_completo,f1opt]")])
    out += _table([*key, "fotogramas sin etiqueta fuera del rango", "P@8", "R@8", "F1@8", "P@4", "R@4", "F1@4",
                   "FP/1000 sin pelota"], full_rows)
    out += [("Los fotogramas fuera del rango etiquetado están **sin etiqueta**: en el clip entero toda detección en "
             "ellos cuenta como falso positivo, la haya o no."), ""]
    notes = sorted({r["doc"]["decision_note"] for r in rows if r["doc"].get("decision_note")})
    out += [f"Cuándo se decidió la regla: {n}" for n in notes] + [""]

    out += ["#### Entrenamiento, latencia y VRAM", ""]
    cost = []
    for r in rows:
        d = r["doc"]
        cost.append([*_head(r), *(_num(_get(d, "training", k)) for k in
                                  ("epochs_done", "epoch_chosen", "batch", "stop_reason", "wall_minutes", "wall_cap_h",
                                   "device")),
                     *(_num(_get(d, "latency_ms", k)) for k in ("p50", "p95", "n_samples")),
                     _num(d.get("latency_host")), _num(_get(d, "vram_inference", "peak_mb"))])
    out += _table([*key, "épocas", "época elegida", "micro-lote", "motivo de parada", "minutos", "tope (h)", "GPU",
                   "latencia p50 (ms)", "p95 (ms)", "muestras", "host de latencia", "VRAM pico (MB)"], cost)
    out += ["La latencia va con su número de muestras (clip entero o 5 400 fotogramas): no se ordenan modelos con ella.", ""]
    if any(r["base"] == "wasb@576x1024" for r in rows):
        out += [f"{FIXED_576}.", ""]
    for r in rows:
        stop = str(_get(r["doc"], "training", "stop_reason") or "")
        if stop.startswith("tope") and r["mode"] == "raw":
            out.append(f"{r['base']} (semilla {r['seed']}) paró por tope: {_num(_get(r['doc'], 'training', 'epochs_done'))} "
                       f"épocas ({stop}).")
    for m in SPECS:
        if all(r["base"] != m for r in rows):
            out.append(f"{m}: no medido (sin fichero de resultado en este informe).")

    values: dict[str, dict[int, float | None]] = {}
    for r in rows:
        if r["mode"] == "raw":
            values.setdefault(r["base"], {})[r["seed"]] = _get(r["doc"], "metrics", SEED_METRIC, "value")
    out += ["", "#### Semillas", ""]
    out += _table(["modelo", "semilla 0", "semilla 1"],
                  [[m, _num(values.get(m, {}).get(0)), _num(values.get(m, {}).get(1))] for m in PAIR])
    out += [f"Veredicto (`{SEED_METRIC}`, `raw`): {seed_verdict(values)}.", "", "#### Límites", ""]
    out += [f"- {t}" for t in LIMITS]
    out += ["", "#### Notas sobre la verdad de terreno", ""]
    for field in ("gt_noise_floor", "gt_bias_note", "validation_note"):
        out += [f"- {t}" for t in sorted({str(r["doc"].get(field) or MISSING) for r in rows})]
    out += ["", "#### Ficheros", ""]
    out += _table(["fichero", "SHA-256"], [[f"`{r['path']}`", r["sha"]] for r in rows])
    return "\n".join(out)


def report(paths: Sequence[str | Path]) -> int:
    print(render(paths))
    return 0
