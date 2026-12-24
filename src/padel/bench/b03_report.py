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
NOT_REQUIRED = "wasb@576x1024"  # se mide fuera de `pc3080`: sin su nota hay pareja (R-b, T-289)
SEED_GAP = 3.0  # puntos de F1: a esta distancia o más, la precisión 7 no pide segunda semilla
# lo que tiene que coincidir entre las dos semillas de cada modelo de la pareja (R-b)
COMPARABLE = (("training", "batch"), ("training", "train_indices_sha256"), ("training", "cache_sha256"),
              ("validation", "indices_sha256"))
TRAIN_MANIFEST = ("training", "train_manifest")  # sólo si consta en las dos semillas
SEED_METRIC = "ball_f1@8px[f1opt]"
# lo que tiene que coincidir entre todas las filas para que sus cifras se puedan poner juntas
SCORING = (("tolerances_px",), ("selection", "max_gap"), ("selection", "gate_px"))
ADVISORY = "orientativo: hay filas que no son `valid` (§6 del protocolo)"
MISSING = "—"
FIXED_576 = "RTX 4090 con tope de 26 h, ampliado de 12 h por decisión del usuario"
LIMITS = (
    ("Dos semillas no dan un intervalo entre semillas. El IC95 de cada fila es de los fotogramas del partido, no del "
     "entrenamiento."),
    "Un solo partido de test, misma sede y cámara de TV que el de entrenamiento; no es nuestra cámara.",
    "Se publican las dos semillas de cada modelo; nunca sólo la mejor ni sólo la media. `tracker` es informativo.",
    "Ningún veredicto elige detector para T-031: el protocolo (§1) no deja decidir sólo con PT100.",
)


Values = dict[str, dict[int, float | None]]  # `values[modelo][semilla]`


def _missing_seed0(values: Values) -> list[str]:
    return [m for m in SPECS if m != NOT_REQUIRED and values.get(m, {}).get(0) is None]


def seed_pair(values: Values) -> tuple[str, str] | None:
    """Los dos mejores en la nota de semilla 0 (empate: orden de `SPECS`). `None` si falta la nota de semilla 0 de algún
    candidato de `pc3080`."""
    if _missing_seed0(values):
        return None
    ranked = sorted((m for m in SPECS if values.get(m, {}).get(0) is not None), key=lambda m: -values[m][0])
    return ranked[0], ranked[1]


def _points(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _gap(first: float, other: float) -> float:
    """Distancia en puntos de F1, sin el ruido de la resta en coma flotante."""
    return round((first - other) * 100.0, 9)


def seed_verdict(values: Values) -> str:
    """Veredicto de semillas sobre `ball_f1@8px[f1opt]`, `raw`, rango etiquetado, entre los dos modelos de `seed_pair`."""
    pair = seed_pair(values)
    if pair is None:
        return "sin veredicto: falta la nota de semilla 0 de " + " y ".join(_missing_seed0(values))
    a, b = pair
    missing = [f"{m} semilla 1" for m in pair if values[m].get(1) is None]
    if missing:
        gap = _gap(values[a][0], values[b][0])
        if gap >= SEED_GAP:
            return (f"{a} queda por delante de {b} con una sola semilla, a {_points(gap)} puntos (la regla de segunda "
                    "semilla pide menos de 3), en este partido")
        return "sin ganador: falta " + " y ".join(missing)
    diffs = [round(values[a][s] - values[b][s], 12) for s in (0, 1)]
    if diffs[0] * diffs[1] <= 0:  # cambia el orden, o hay empate en alguna semilla
        return "no hay ganador entre los dos"
    between_seeds = max(round(abs(values[m][0] - values[m][1]), 12) for m in pair)
    if min(abs(d) for d in diffs) <= between_seeds:
        return "el orden se repite, pero no se distingue de la variación entre semillas"
    first, second = (a, b) if diffs[0] > 0 else (b, a)
    return f"{first} queda por delante de {second} en las dos semillas, en este partido"


def comparability(docs: dict[tuple[str, int], dict], pair: tuple[str, str]) -> tuple[str | None, list[str]]:
    """¿Se pueden comparar las dos semillas de cada modelo de la pareja? `(motivo de «sin veredicto» o None, notas de lo
    que no consta y no se exige)`. `docs[(modelo, semilla)]` es el fichero de la fila `raw`."""
    problem, notes = None, []
    for m in pair:
        if (m, 0) not in docs or (m, 1) not in docs:
            continue
        for path in (*COMPARABLE, TRAIN_MANIFEST):
            a, b = (_get(docs[(m, s)], *path) for s in (0, 1))
            if path == TRAIN_MANIFEST and (a is None or b is None):
                notes.append(f"`{m}`: `{'.'.join(path)}` no consta en las dos semillas: no se comprueba.")
            elif a is None or b is None or a != b:
                problem = problem or f"sin veredicto: semillas no comparables ({m}: {'.'.join(path)})"
    return problem, notes


def _pair_limits(values: Values, docs: dict[tuple[str, int], dict]) -> list[str]:
    """Los límites que dependen de las notas (R-b): quién no está descartado, solape de IC95 y elección sobre test."""
    out: list[str] = []
    pair = seed_pair(values)
    if values.get(NOT_REQUIRED, {}).get(0) is None:
        out.append(f"`{NOT_REQUIRED}` no entró en la elección de la pareja: no tiene nota de semilla 0.")
    if pair is None:
        return out
    top = values[pair[0]][0]
    for m in SPECS:
        v = values.get(m, {})
        if m not in pair and v.get(0) is not None and v.get(1) is None and _gap(top, v[0]) < SEED_GAP:
            out.append(f"`{m}` queda a {_points(_gap(top, v[0]))} puntos del primero y sólo tiene una semilla: no está "
                       "descartado.")
    a, b = pair
    lines = []
    for s in (0, 1):
        ci = [_get(docs.get((m, s)), "metrics", SEED_METRIC, "ci95") for m in pair]
        if all(ci):
            overlap = ci[0][0] <= ci[1][1] and ci[1][0] <= ci[0][1]
            lines.append(f"Semilla {s}: los IC95 de F1@8 de `{a}` y `{b}` {'' if overlap else 'no '}se solapan.")
        else:
            lines.append(f"Semilla {s}: falta algún IC95 de F1@8 de la pareja.")
    out.append("No hay prueba pareada entre modelos. " + " ".join(lines))
    out.append("La pareja se eligió por su nota de **test** con semilla 0: esa nota puede ser optimista para los dos "
               "elegidos.")
    return out


def _status_limits(rows: list[dict[str, Any]]) -> list[str]:
    """Las filas que no son `valid`, contadas por estado: el protocolo (§6) no deja decidir con ellas."""
    bad = [str(r["doc"].get("status") or MISSING) for r in rows if r["doc"].get("status") != "valid"]
    if not bad:
        return []
    counts = ", ".join(f"`{s}`: {bad.count(s)}" for s in sorted(set(bad)))
    return [(f"{len(bad)} de {len(rows)} filas no son `valid` ({counts}): el protocolo de benchmarks (§6) no permite "
             "decidir con ellas (un resultado con manifiesto no coincidente, entorno incompleto o fuga detectada se "
             "guarda con `status` distinto de `valid` y no se usa para decidir).")]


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
        for keys in SCORING:
            if _get(doc, *keys) != _get(first, *keys):
                raise ValueError(f"{r['path']}: puntuada con otro `{'.'.join(keys)}`")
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
    out += [("La latencia va con su número de muestras, que son las que quedan tras descartar el calentamiento (de una "
             "pasada del clip entero o de 5 400 fotogramas): no se ordenan modelos con ella."), ""]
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

    docs = {(r["base"], r["seed"]): r["doc"] for r in rows if r["mode"] == "raw"}
    values: Values = {}
    for (m, seed), d in docs.items():
        values.setdefault(m, {})[seed] = _get(d, "metrics", SEED_METRIC, "value")
    pair = seed_pair(values)
    problem, notes = comparability(docs, pair) if pair else (None, [])
    out += ["", "#### Semillas", ""]
    out += _table(["modelo", "semilla 0", "semilla 1"],
                  [[m, _num(values[m].get(0)), _num(values[m].get(1))] for m in dict.fromkeys(r["base"] for r in rows)
                   if m in values])
    out += [f"Veredicto (`{SEED_METRIC}`, `raw`): {problem or seed_verdict(values)}.", ""]
    both = pair is not None and all((m, s) in docs for m in pair for s in (0, 1))
    if both and any(r["doc"].get("status") != "valid" for r in rows):
        out += [ADVISORY, ""]
    out += ["#### Límites", ""]
    out += [f"- {t}" for t in (*_status_limits(rows), *LIMITS[:2], *_pair_limits(values, docs), *notes, *LIMITS[2:])]
    out += [f"- `{m}` semilla {seed}: `training.effective_batch` no consta (anterior a la sonda v2) y no se exige."
            for (m, seed), d in docs.items() if _get(d, "training", "effective_batch") is None]
    out.append("- Commit del último tramo de entrenamiento de cada semilla (`train_status.commit`; no el de todos los "
               "tramos): " + "; ".join(
        f"`{m}` semilla {seed}: {_get(d, 'training', 'commit') or 'no consta en su fichero (va en el diario)'}"
        for (m, seed), d in docs.items()) + ".")
    out += ["", "#### Notas sobre la verdad de terreno", ""]
    for field in ("gt_noise_floor", "gt_bias_note", "validation_note"):
        out += [f"- {t}" for t in sorted({str(r["doc"].get(field) or MISSING) for r in rows})]
    out += ["", "#### Ficheros", ""]
    out += _table(["fichero", "SHA-256"], [[f"`{r['path']}`", r["sha"]] for r in rows])
    return "\n".join(out)


def report(paths: Sequence[str | Path]) -> int:
    print(render(paths))
    return 0
