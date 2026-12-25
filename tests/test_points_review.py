"""Hoja de revisión de puntos y su puntuación (T-294, D6 y D7): SC1-SC6 con hojas sintéticas de resultado conocido."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from padel.bench import points_review as pr

ROOT = Path(__file__).resolve().parents[1]
LABEL = "con detector provisional (tracknetv2bg@288x512, semilla 0; B-03 sin ganador)"


def doc_of(winners: list[str]) -> dict:
    """`points.json` sintético: un corte por punto, cada 20 s, con la mitad ganadora de `winners`."""
    points = [{"id": f"p{k:03d}", "clip": f"rally_{k:03d}.mp4", "start_s": 20.0 * k, "end_s": 20.0 * k + 6.25,
               "clip_t_first_s": 20.0 * k - 2.0, "cause": "net", "rule": "net_fall", "winner_half": w}
              for k, w in enumerate(winners, start=1)]
    return {"schema": pr.POINTS_SCHEMA, "label": LABEL, "video": {"duration_s": 1798.4333},
            "tolerances": {"start_s": 1.0, "end_s": 1.0}, "margins": {"before_s": 2.0, "after_s": 2.0},
            "report_sha256": "0" * 64, "points": points}


def fill(folder: Path, marks: dict[str, tuple], missed: list[tuple[str, str]] = ()) -> None:
    """Rellena las columnas del usuario: `marks[id] = (veredicto, n_puntos, id_otro_corte, nota)`."""
    path = folder / pr.SHEET_NAME
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    head = [ln for ln in lines if ln.startswith("#")]
    rows = list(csv.reader([ln for ln in lines if not ln.startswith("#")], delimiter=";"))
    cols = rows[0]
    out = io.StringIO()
    w = csv.writer(out, delimiter=";", lineterminator="\n")
    w.writerow(cols)
    for row in rows[1:]:
        values = dict(zip(cols, row, strict=True))
        if values["id"] in marks:
            values.update(zip(("veredicto", "n_puntos", "id_otro_corte", "nota"),
                              (*marks[values["id"]], "", "", "")[:4], strict=True))
        w.writerow([values[c] for c in cols])
    path.write_text("\n".join(head) + "\n" + out.getvalue(), encoding="utf-8-sig")
    miss = folder / pr.MISSED_NAME
    extra = "".join(f"{a};{b}\n" for a, b in missed)
    miss.write_text(miss.read_text(encoding="utf-8-sig") + extra, encoding="utf-8-sig")


def sheet(tmp: Path, winners: list[str], marks: dict, missed=()) -> Path:
    folder = tmp / "review"
    pr.write_sheet(folder, doc_of(winners))
    fill(folder, marks, missed)
    return folder


# la hoja obligatoria de (e)
MARKS_E = {"p001": ("bien",), "p002": ("varios_puntos", "2"), "p003": ("fin_desplazado",),
           "p004": ("repetido", "", "p003"), "p005": ("no_es_punto",), "p006": ("ganador_mal",)}
WINNERS_E = ["cercana", "lejana", "cercana", "lejana", "cercana", "lejana"]
MISSED_E = [("12:34,5", "")]


# ------------------------------------------------------------------------------------------ configuración
def test_config_fixes_the_values_of_the_design():
    cfg = json.loads((ROOT / "benchmarks" / "points" / "t294.json").read_text(encoding="utf-8"))
    assert cfg["label"] == LABEL
    assert cfg["detector"]["threshold"] == 0.5 and cfg["detector"]["selection"] == "raw"
    assert cfg["clips"]["before_s"] == 2.0 and cfg["clips"]["after_s"] == 2.0
    assert cfg["sheet"] == {"tolerance_start_s": 1.0, "tolerance_end_s": 1.0}
    assert cfg["calib"]["tolerance_m"] == 0.1 and cfg["calib"]["scale_range"] == [0.95, 1.05]


# ------------------------------------------------------------------------------------------ escritura
def test_time_format():
    assert pr.fmt_time(0.0) == "00:00,0"
    assert pr.fmt_time(59.96) == "01:00,0"
    assert pr.fmt_time(754.54) == "12:34,5"


def test_sheet_layout(tmp_path):
    folder = tmp_path / "review"
    pr.write_sheet(folder, doc_of(["cercana", "desconocido"]))
    for name in (pr.SHEET_NAME, pr.MISSED_NAME):
        assert (folder / name).read_bytes().startswith(b"\xef\xbb\xbf")
    lines = (folder / pr.SHEET_NAME).read_text(encoding="utf-8-sig").splitlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    text = " ".join(comments)
    assert LABEL.split(";")[0] in text and "±1,0 s" in text
    for word in ("bien", "no_es_punto", "repetido", "inicio_desplazado", "fin_desplazado", "ganador_mal",
                 "varios_puntos", "falta", "lejana"):
        assert word in text
    assert not any('"' in c for c in comments)
    body = [ln for ln in lines if not ln.startswith("#")]
    assert body[0] == ("id;corte;inicio_video;fin_video;inicio_corte;fin_corte;causa;regla;mitad_ganadora;"
                       "veredicto;n_puntos;id_otro_corte;nota")
    assert body[1] == "p001;rally_001.mp4;00:20,0;00:26,3;00:02,0;00:08,3;net;net_fall;cercana;;;;"
    assert len(body) == 3
    missed = [ln for ln in (folder / pr.MISSED_NAME).read_text(encoding="utf-8-sig").splitlines()
              if not ln.startswith("#")]
    assert missed == ["inicio;nota"]
    assert json.loads((folder / pr.POINTS_NAME).read_text(encoding="utf-8")) == doc_of(["cercana", "desconocido"])


@pytest.mark.parametrize("name", ["revision.csv", "no_detectados.csv"])
def test_existing_sheet_is_never_overwritten(tmp_path, name):
    (tmp_path / name).write_bytes(b"trabajo del usuario")
    with pytest.raises(pr.SheetExistsError):
        pr.write_sheet(tmp_path, doc_of(["cercana"]))
    assert (tmp_path / name).read_bytes() == b"trabajo del usuario"
    assert sorted(p.name for p in tmp_path.iterdir()) == [name]


# ------------------------------------------------------------------------------------------ lectura
def test_read_back(tmp_path):
    got = pr.read_sheet(sheet(tmp_path, WINNERS_E, MARKS_E, MISSED_E))
    assert got.undetected == 1
    assert got.marks["p002"] == pr.Mark(frozenset({"varios_puntos"}), 2, None)
    assert got.marks["p004"] == pr.Mark(frozenset({"repetido"}), None, "p003")


# ------------------------------------------------------------------------------------------ SC3: hoja no válida
OK = {f"p{k:03d}": ("bien",) for k in range(1, 5)}
WIN4 = ["cercana", "desconocido", "lejana", "cercana"]

BAD_MARKS = {
    "veredicto vacío": {"p003": ("",)},
    "veredicto desconocido": {"p003": ("regular",)},
    "bien combinado": {"p003": ("bien+fin_desplazado",)},
    "no_es_punto combinado": {"p003": ("no_es_punto+ganador_mal",)},
    "repetido combinado": {"p003": ("repetido+inicio_desplazado", "", "p001")},
    "ganador_mal con varios": {"p003": ("ganador_mal+varios_puntos", "2")},
    "ganador_mal desconocido": {"p002": ("ganador_mal",)},
    "varios sin n": {"p003": ("varios_puntos",)},
    "varios con n = 1": {"p003": ("varios_puntos", "1")},
    "varios con n no entero": {"p003": ("varios_puntos", "2,5")},
    "n sin varios": {"p003": ("bien", "2")},
    "repetido sin id": {"p003": ("repetido",)},
    "id sin repetido": {"p003": ("bien", "", "p001")},
    "id que no existe": {"p003": ("repetido", "", "p099")},
    "id propio": {"p003": ("repetido", "", "p003")},
    "id de un no_es_punto": {"p001": ("no_es_punto",), "p003": ("repetido", "", "p001")},
    "id de un repetido": {"p001": ("repetido", "", "p002"), "p003": ("repetido", "", "p001")},
    "veredicto repetido en la celda": {"p003": ("fin_desplazado+fin_desplazado",)},
}


def errors_of(folder: Path) -> list[tuple[str, int, str]]:
    with pytest.raises(pr.SheetError) as exc:
        pr.read_sheet(folder)
    return exc.value.errors


def row_of(folder: Path, name: str, start: str) -> int:
    lines = (folder / name).read_text(encoding="utf-8-sig").splitlines()
    return next(i for i, ln in enumerate(lines, start=1) if ln.startswith(start))


@pytest.mark.parametrize("case", list(BAD_MARKS))
def test_sc3_invalid_marks(tmp_path, case):
    folder = sheet(tmp_path, WIN4, {**OK, **BAD_MARKS[case]})
    errors = errors_of(folder)
    assert [(f, r) for f, r, _ in errors] == [(pr.SHEET_NAME, row_of(folder, pr.SHEET_NAME, "p003;"
                                               if "p003" in BAD_MARKS[case] else "p002;"))]


@pytest.mark.parametrize("start", ["", "12", "1:60", "30:00", "00:12:34", "1:2", "-1:00", "1:00,55"])
def test_sc3_invalid_start_of_a_missed_point(tmp_path, start):
    folder = sheet(tmp_path, WIN4, OK, [(start, "secreto del usuario")])
    errors = errors_of(folder)
    assert [(f, r) for f, r, _ in errors] == [(pr.MISSED_NAME, row_of(folder, pr.MISSED_NAME, f"{start};secreto"))]
    assert "secreto" not in str(errors)


def rewrite(folder: Path, name: str, edit) -> None:
    path = folder / name
    path.write_text("\n".join(edit(path.read_text(encoding="utf-8-sig").splitlines())) + "\n", encoding="utf-8-sig")


@pytest.mark.parametrize("case, edit, reason", [
    ("falta un id", lambda ls: [ln for ln in ls if not ln.startswith("p002;")], "falta"),
    ("sobra un id", lambda ls: [*ls, "p009" + next(ln for ln in ls if ln.startswith("p002;"))[4:]], "no existe"),
    ("id repetido", lambda ls: [*ls, next(ln for ln in ls if ln.startswith("p002;"))], "repetid"),
    ("falta una columna", lambda ls: [ln.rsplit(";", 1)[0] if not ln.startswith("#") else ln for ln in ls],
     "columna"),
])
def test_sc3_rows_and_columns(tmp_path, case, edit, reason):
    folder = sheet(tmp_path, WIN4, OK)
    rewrite(folder, pr.SHEET_NAME, edit)
    errors = errors_of(folder)
    assert any(f == pr.SHEET_NAME and reason in why for f, _, why in errors), errors


def test_sc3_all_bad_rows_are_listed(tmp_path):
    folder = sheet(tmp_path, WIN4, {"p001": ("",), "p002": ("otra",)}, [("9:99", "")])
    files = [f for f, _, _ in errors_of(folder)]
    assert files == [pr.SHEET_NAME] * 4 + [pr.MISSED_NAME]


def test_sc3_not_utf8(tmp_path):
    folder = sheet(tmp_path, WIN4, OK)
    (folder / pr.MISSED_NAME).write_bytes("inicio;nota\n1:00;acción\n".encode("latin-1"))
    assert [f for f, _, _ in errors_of(folder)] == [pr.MISSED_NAME]
