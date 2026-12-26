"""Lector de las marcas de puntos del usuario (T-300, diseño D10).

UTF-8 (con o sin BOM), CRLF o LF, separador `;`; las líneas que empiezan por `#` se ignoran; la primera que no lo
hace es la cabecera exacta. Ante cualquier fallo se lanza `MarksError` con la primera fila mala (número de línea del
fichero) y la columna, y no se devuelve nada. Los mensajes nunca llevan el valor de la celda (los datos son
`research_only`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ("n", "inicio", "fin", "ganador", "motivo", "golpe", "nota")
WINNERS = ("cercana", "lejana")
REASONS = ("winner", "doble_bote", "red", "fuera", "pared_directa", "doble_falta", "otro")
_TIME = re.compile(r"(\d{1,3}):([0-5]\d)(?:,(\d{1,2}))?")


@dataclass(frozen=True)
class PointMark:
    n: int
    inicio: float  # s sobre el vídeo entero
    fin: float
    ganador: str
    motivo: str
    golpe: str
    nota: str


class MarksError(ValueError):
    def __init__(self, fila: int, columna: str, causa: str):
        super().__init__(f"marcas: fila {fila}, columna {columna}: {causa}")
        self.fila = fila
        self.columna = columna
        self.causa = causa


def _time(text: str, fila: int, columna: str) -> float:
    m = _TIME.fullmatch(text)
    if m is None:
        raise MarksError(fila, columna, "tiempo mal escrito (se espera m:ss o m:ss,cc)")
    minutes, seconds, dec = m.groups()
    return int(minutes) * 60 + int(seconds) + (int(dec) / 10 ** len(dec) if dec else 0.0)


def read_marks(path: str | Path) -> list[PointMark]:
    try:
        lines = Path(path).read_bytes().decode("utf-8-sig").split("\n")
    except UnicodeDecodeError as e:
        fila = e.object[: e.start].count(b"\n") + 1
        raise MarksError(fila, "-", "el fichero no es UTF-8") from None
    out: list[PointMark] = []
    seen: set[int] = set()
    header = False
    for fila, raw in enumerate(lines, start=1):
        line = raw.rstrip("\r")
        if line.startswith("#") or not line.strip():
            continue
        if not header:
            if line != ";".join(COLUMNS):
                raise MarksError(fila, "cabecera", f"se espera {';'.join(COLUMNS)}")
            header = True
            continue
        cells = line.split(";")
        if len(cells) != len(COLUMNS):
            # la columna que falta, o la última si sobran celdas
            columna = COLUMNS[min(len(cells), len(COLUMNS) - 1)]
            raise MarksError(fila, columna, f"la fila tiene {len(cells)} celdas, no {len(COLUMNS)}")
        n_text, start_text, end_text, winner, reason, shot, note = cells
        if not (n_text.isascii() and n_text.isdigit()):
            raise MarksError(fila, "n", "no es un entero")
        n = int(n_text)
        if n in seen:
            raise MarksError(fila, "n", "número de punto repetido")
        start = _time(start_text, fila, "inicio")
        end = _time(end_text, fila, "fin")
        if not start < end:
            raise MarksError(fila, "fin", "el fin no es posterior al inicio")
        if out and start < out[-1].fin:
            raise MarksError(fila, "inicio", "el punto empieza antes de que acabe el anterior")
        if winner not in WINNERS:
            raise MarksError(fila, "ganador", f"se espera {' o '.join(WINNERS)}")
        if reason and reason not in REASONS:
            raise MarksError(fila, "motivo", "motivo fuera de la lista")
        seen.add(n)
        out.append(PointMark(n, start, end, winner, reason, shot, note))
    if not header:
        raise MarksError(1, "cabecera", "el fichero no tiene cabecera")
    return out
