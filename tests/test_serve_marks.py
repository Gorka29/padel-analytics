"""T-300 (e): lector del formato de marcas del usuario, sólo con ficheros sintéticos."""

from __future__ import annotations

import pytest

from padel.bench.serve_marks import MarksError, PointMark, read_marks

HEADER = "n;inicio;fin;ganador;motivo;golpe;nota"
ROW1 = "1;0:05;0:12,5;cercana;winner;remate;bien"
ROW2 = "2;1:02,50;1:10,05;lejana;;;"


def _write(tmp_path, lines, sep="\n", bom=False):
    path = tmp_path / "marcas.csv"
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + (sep.join(lines) + sep).encode("utf-8"))
    return path


@pytest.mark.parametrize("sep,bom", [("\n", False), ("\r\n", True)])
def test_sc13_fichero_valido(tmp_path, sep, bom):
    path = _write(tmp_path, ["# reglas", "#otra", HEADER, ROW1, "# entre filas", ROW2], sep, bom)
    assert read_marks(path) == [PointMark(1, 5.0, 12.5, "cercana", "winner", "remate", "bien"),
                                PointMark(2, 62.5, 70.05, "lejana", "", "", "")]


@pytest.mark.parametrize(
    "rows,fila,columna",
    [
        ([HEADER, "1;1:2,5;1:10;cercana;;;"], 2, "inicio"),
        ([HEADER, "1;0:05;1:60;cercana;;;"], 2, "fin"),
        ([HEADER, "1;a:00;1:00;cercana;;;"], 2, "inicio"),
        ([HEADER, "1;0:05;0:09,123;cercana;;;"], 2, "fin"),
        ([HEADER, "x7;0:05;0:09;cercana;;;"], 2, "n"),
        (["n;inicio;fin;ganador;golpe;nota", ROW1], 1, "cabecera"),
        (["n;inicio;fin;ganador;motivo;golpe", ROW1], 1, "cabecera"),
        ([HEADER, ROW1, "2;0:20;0:25;lejana;;"], 3, "nota"),
        ([HEADER, ROW1, "2;0:20;0:25;lejana;;;x;sobra"], 3, "nota"),
        ([HEADER, ROW1, "2;0:20"], 3, "fin"),
        ([HEADER, "1;0:05;0:09;norte;;;"], 2, "ganador"),
        ([HEADER, "1;0:05;0:09;;;;"], 2, "ganador"),
        ([HEADER, "1;0:05;0:09;cercana;inventado;;"], 2, "motivo"),
        ([HEADER, ROW1, "1;0:20;0:25;lejana;;;"], 3, "n"),
        ([HEADER, "1;0:09;0:09;cercana;;;"], 2, "fin"),
        ([HEADER, ROW1, "2;0:10;0:25;lejana;;;"], 3, "inicio"),
        ([HEADER, ROW1, "2;0:01;0:03;lejana;;;"], 3, "inicio"),
        (["# nada"], 1, "cabecera"),
    ],
)
def test_sc13_fichero_malo_da_fila_y_columna_sin_el_valor(tmp_path, rows, fila, columna):
    with pytest.raises(MarksError) as err:
        read_marks(_write(tmp_path, rows))
    assert (err.value.fila, err.value.columna) == (fila, columna)
    msg = str(err.value)
    for value in ("1:2,5", "1:60", "a:00", "0:09", "0:05", "norte", "inventado", "x7", "0:10", "sobra"):
        assert value not in msg


def test_sc13_la_primera_fila_mala_manda_y_los_comentarios_cuentan_como_fila(tmp_path):
    with pytest.raises(MarksError) as err:
        read_marks(_write(tmp_path, ["# a", HEADER, ROW1, "2;mal;0:25;lejana;;;", "3;peor;x;;;;"]))
    assert (err.value.fila, err.value.columna) == (4, "inicio")
