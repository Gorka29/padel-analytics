"""Revisión humana de los puntos en vídeo real: hoja y puntuación (T-294, D6 y D7). Sólo biblioteca estándar.

La hoja son dos CSV que rellena una persona (`revision.csv`, una fila por corte, y `no_detectados.csv`) y un
`points.json` que no se toca: los datos del sistema salen siempre de él, y del CSV sólo el id y las columnas de la
persona. La lectura tolera la forma (BOM, `;` o `,`, CRLF, espacios, mayúsculas, filas vacías) y es estricta en el
contenido: una hoja no válida da `SheetError` con todas las filas malas y ninguna cifra. Los errores nunca repiten lo
que la persona escribió.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

POINTS_SCHEMA = "padel.points_review/1"
POINTS_NAME, SHEET_NAME, MISSED_NAME = "points.json", "revision.csv", "no_detectados.csv"
SYSTEM_COLUMNS = ("id", "corte", "inicio_video", "fin_video", "inicio_corte", "fin_corte", "causa", "regla",
                  "mitad_ganadora")
USER_COLUMNS = ("veredicto", "n_puntos", "id_otro_corte", "nota")
SHEET_COLUMNS = (*SYSTEM_COLUMNS, *USER_COLUMNS)
MISSED_COLUMNS = ("inicio", "nota")
ALONE = ("bien", "no_es_punto", "repetido")
VERDICTS = (*ALONE, "inicio_desplazado", "fin_desplazado", "ganador_mal", "varios_puntos")
NEAR, FAR, UNKNOWN = "cercana", "lejana", "desconocido"
_START = re.compile(r"(\d{1,2}):(\d{2})(?:[,.](\d))?")


class SheetError(ValueError):
    """Hoja no válida: `errors` = `[(fichero, fila, motivo)]` (fila 0 = el fichero entero)."""

    def __init__(self, errors: list[tuple[str, int, str]]):
        super().__init__("\n".join(f"{f}, fila {r}: {why}" for f, r, why in errors))
        self.errors = errors


class SheetExistsError(FileExistsError):
    """Ya hay una hoja: nunca se pisa el trabajo de la persona."""


@dataclass(frozen=True)
class Mark:
    verdicts: frozenset[str]
    n: int | None = None
    other: str | None = None


@dataclass
class Sheet:
    doc: dict[str, Any]
    marks: dict[str, Mark]
    undetected: int


# ------------------------------------------------------------------------------------------ escritura
def fmt_time(seconds: float) -> str:
    """`mm:ss,s`."""
    tenths = max(math.floor(seconds * 10 + 0.5), 0)
    minutes, rest = divmod(tenths, 600)
    return f"{minutes:02d}:{rest // 10:02d},{rest % 10}"


def sheet_rows(doc: dict[str, Any]) -> list[dict[str, str]]:
    """Una fila por corte, con las columnas de la persona vacías."""
    rows = []
    for p in doc["points"]:
        first = p["clip_t_first_s"]
        rows.append({
            "id": p["id"], "corte": p["clip"],
            "inicio_video": fmt_time(p["start_s"]), "fin_video": fmt_time(p["end_s"]),
            "inicio_corte": fmt_time(p["start_s"] - first), "fin_corte": fmt_time(p["end_s"] - first),
            "causa": p["cause"], "regla": p["rule"], "mitad_ganadora": p["winner_half"],
            **dict.fromkeys(USER_COLUMNS, ""),
        })
    return rows


def _num(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def rules_text(doc: dict[str, Any]) -> list[str]:
    """Reglas que van en la cabecera de la hoja (sin comillas: una hoja de cálculo las reharía)."""
    tol = doc["tolerances"]
    return [
        f"Revisión de puntos {doc['label']}",
        f"Tolerancias: ±{_num(tol['start_s'])} s en el inicio y ±{_num(tol['end_s'])} s en el fin, borde incluido.",
        ("Veredicto por corte: bien, no_es_punto, repetido, inicio_desplazado, fin_desplazado, ganador_mal o "
        "varios_puntos. Varios a la vez se escriben con +."),
        ("Cada punto real cuenta en un solo corte: el que contiene su mayor parte y, si empatan, el primero. Se mira "
        "entre el inicio y el fin del corte, sin el margen añadido al vídeo."),
        "varios_puntos: en el corte cuentan n puntos (n = 2 o más), que se apunta en n_puntos.",
        ("repetido: el corte sólo contiene parte de puntos que ya cuentan en otro corte, cuyo id se apunta en "
        "id_otro_corte (si son varios, uno de ellos)."),
        "no_es_punto: el corte no contiene parte de ningún punto.",
        ("bien, no_es_punto y repetido van solos. inicio_desplazado y fin_desplazado se combinan entre sí y con "
        "ganador_mal o varios_puntos (inicio del primer punto y fin del último). ganador_mal no va con varios_puntos "
        "(el ganador ya cuenta como fallo) ni con un ganador desconocido."),
        ("Inicio: el impacto de la raqueta en el saque que pone la pelota en juego (si el primer saque es falta, el "
        "segundo)."),
        ("Fin: cuando se decide el punto (segundo bote, bote o toque en la red que lo acaba, pared o reja directa, o "
        "bote fuera). Si no se ve, el último momento claro de juego."),
        "Un primer saque fallado suelto no es un punto. Una doble falta sí lo es: empieza en el segundo saque.",
        "La mitad ganadora es la de la pareja que gana el punto: cercana o lejana a la cámara.",
        "El comienzo del partido (cortes de plano hasta el segundo 13) se juzga igual que el resto.",
    ]


def _csv_text(comments: list[str], columns: tuple[str, ...], rows: list[dict[str, str]]) -> str:
    out = io.StringIO()
    out.writelines(f"# {c}\n" for c in comments)
    w = csv.writer(out, delimiter=";", lineterminator="\n")
    w.writerow(columns)
    w.writerows([row[c] for c in columns] for row in rows)
    return out.getvalue()


def write_sheet(folder: str | Path, doc: dict[str, Any]) -> None:
    """Escribe `points.json`, `revision.csv` y `no_detectados.csv`. `SheetExistsError` si ya hay alguna hoja."""
    folder = Path(folder)
    refuse_existing(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / POINTS_NAME).write_text(
        json.dumps(doc, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    missed = [f"Puntos que no están en ningún corte, ni en parte {doc['label']}",
              "Una fila por punto: inicio aproximado en el vídeo entero (mm:ss) y, si se quiere, una nota."]
    (folder / SHEET_NAME).write_text(_csv_text(rules_text(doc), SHEET_COLUMNS, sheet_rows(doc)), encoding="utf-8-sig")
    (folder / MISSED_NAME).write_text(_csv_text(missed, MISSED_COLUMNS, []), encoding="utf-8-sig")


def refuse_existing(folder: str | Path) -> None:
    for name in (SHEET_NAME, MISSED_NAME):
        if (Path(folder) / name).exists():
            raise SheetExistsError(f"ya existe {name}: no se pisa la hoja del usuario")


# ------------------------------------------------------------------------------------------ lectura
def _table(folder: Path, name: str, columns: tuple[str, ...],
           errors: list[tuple[str, int, str]]) -> list[tuple[int, dict[str, str]]]:
    """Filas `(fila del fichero, {columna: texto})` sin comentarios ni filas vacías."""
    try:
        text = (folder / name).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        errors.append((name, 0, "el fichero no es UTF-8 (guárdalo como CSV UTF-8)"))
        return []
    except OSError as e:
        errors.append((name, 0, f"no se puede leer ({e.strerror or type(e).__name__})"))
        return []
    header = next((ln for ln in text.splitlines()
                   if ln.strip(' ;,"\t') and not ln.lstrip(' "').startswith("#")), "")
    delimiter = ";" if header.count(";") >= header.count(",") else ","
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    names: list[str] | None = None
    rows: list[tuple[int, dict[str, str]]] = []
    last = 0
    try:
        for cells in reader:
            row, last = last + 1, reader.line_num
            cells = [c.strip() for c in cells]
            if not any(cells) or cells[0].startswith("#"):
                continue
            if names is None:
                names = [c.lower() for c in cells]
                lacking = [c for c in columns if c not in names]
                if lacking:
                    errors.append((name, row, f"falta la columna {', '.join(lacking)}"))
                    return []
                continue
            values = dict.fromkeys(columns, "")
            values.update((k, v) for k, v in zip(names, cells, strict=False) if k in values)
            rows.append((row, values))
    except csv.Error:
        errors.append((name, last + 1, "CSV ilegible (¿unas comillas sin cerrar?)"))
        return []
    if names is None:
        errors.append((name, 0, f"falta la columna {', '.join(columns)}"))
    return rows


def _parse_mark(values: dict[str, str], winner_half: str) -> tuple[Mark | None, str | None]:
    """`(marca, None)` o `(None, motivo)` con las reglas de una sola fila."""
    cell = values["veredicto"].lower()
    if not cell:
        return None, "veredicto vacío"
    parts = [p.strip() for p in cell.split("+")]
    if any(p not in VERDICTS for p in parts):
        return None, "veredicto desconocido"
    verdicts = frozenset(parts)
    if len(verdicts) != len(parts):
        return None, "veredicto repetido en la celda"
    if len(verdicts) > 1 and verdicts & set(ALONE):
        return None, "bien, no_es_punto y repetido van solos"
    if {"ganador_mal", "varios_puntos"} <= verdicts:
        return None, "ganador_mal no va con varios_puntos"
    if "ganador_mal" in verdicts and winner_half == UNKNOWN:
        return None, "ganador_mal no va con un ganador desconocido"
    n_text, other = values["n_puntos"], values["id_otro_corte"].lower() or None
    n = None
    if "varios_puntos" in verdicts:
        if not re.fullmatch(r"\d{1,4}", n_text) or int(n_text) < 2:
            return None, "varios_puntos necesita n_puntos entero de 2 o más"
        n = int(n_text)
    elif n_text:
        return None, "n_puntos sin varios_puntos"
    if "repetido" in verdicts and other is None:
        return None, "repetido necesita id_otro_corte"
    if "repetido" not in verdicts and other is not None:
        return None, "id_otro_corte sin repetido"
    return Mark(verdicts, n, other), None


def _read_marks(folder: Path, doc: dict[str, Any], errors: list[tuple[str, int, str]]) -> dict[str, Mark]:
    rows = _table(folder, SHEET_NAME, SHEET_COLUMNS, errors)
    if errors:
        return {}
    winners = {p["id"]: p["winner_half"] for p in doc["points"]}
    marks: dict[str, Mark] = {}
    at: dict[str, int] = {}
    for row, values in rows:
        pid = values["id"].lower()
        if pid not in winners:
            errors.append((SHEET_NAME, row, "el id de la fila no existe en points.json"))
            continue
        if pid in at:
            errors.append((SHEET_NAME, row, f"id {pid} repetido (ya está en la fila {at[pid]})"))
            continue
        at[pid] = row
        mark, why = _parse_mark(values, winners[pid])
        if why:
            errors.append((SHEET_NAME, row, why))
        else:
            marks[pid] = mark
    errors.extend((SHEET_NAME, 0, f"falta la fila del corte {pid}") for pid in winners if pid not in at)
    for pid, mark in marks.items():
        if mark.other is None:
            continue
        target = marks.get(mark.other)
        why = None
        if mark.other not in winners:
            why = "id_otro_corte no existe"
        elif mark.other == pid:
            why = "id_otro_corte es el del propio corte"
        elif target is not None and target.verdicts & {"no_es_punto", "repetido"}:
            why = "id_otro_corte es de un corte no_es_punto o repetido"
        if why:
            errors.append((SHEET_NAME, at[pid], why))
    return marks


def _read_missed(folder: Path, duration_s: float, errors: list[tuple[str, int, str]]) -> int:
    count = 0
    for row, values in _table(folder, MISSED_NAME, MISSED_COLUMNS, errors):
        if not values["inicio"] and not values["nota"]:
            continue
        m = _START.fullmatch(values["inicio"])
        if not m or int(m[2]) >= 60 or int(m[1]) * 60 + int(m[2]) + int(m[3] or 0) / 10 > duration_s:
            errors.append((MISSED_NAME, row, "inicio no válido (m:ss o mm:ss, dentro del vídeo)"))
            continue
        count += 1
    return count


def read_sheet(folder: str | Path) -> Sheet:
    """Lee `points.json` y los dos CSV de `folder`; `SheetError` con todas las filas malas."""
    folder = Path(folder)
    try:
        doc = json.loads((folder / POINTS_NAME).read_text(encoding="utf-8"))
        if doc.get("schema") != POINTS_SCHEMA:
            raise SheetError([(POINTS_NAME, 0, "schema desconocido")])
    except (OSError, ValueError, AttributeError) as e:
        if isinstance(e, SheetError):
            raise
        raise SheetError([(POINTS_NAME, 0, "no se puede leer")]) from e
    errors: list[tuple[str, int, str]] = []
    marks = _read_marks(folder, doc, errors)
    missed_errors: list[tuple[str, int, str]] = []
    undetected = _read_missed(folder, doc["video"]["duration_s"], missed_errors)
    errors += missed_errors
    if errors:
        raise SheetError(errors)
    return Sheet(doc, marks, undetected)
