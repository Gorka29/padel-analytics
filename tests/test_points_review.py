"""Hoja de revisión de puntos y su puntuación (T-294, D6 y D7): SC1-SC6 con hojas sintéticas de resultado conocido."""

from __future__ import annotations

import csv
import io
import itertools
import json
import random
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


def test_both_headers_warn_of_line_breaks_and_repeated_starts(tmp_path):
    """Las dos cosas son error al puntuar: quien rellena la hoja tiene que saberlo antes."""
    folder = tmp_path / "review"
    pr.write_sheet(folder, doc_of(["cercana"]))
    for name in (pr.SHEET_NAME, pr.MISSED_NAME):
        lines = (folder / name).read_text(encoding="utf-8-sig").splitlines()
        text = " ".join(ln for ln in lines if ln.startswith("#"))
        assert "saltos de línea" in text and "no se repite un inicio" in text and '"' not in text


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


# ------------------------------------------------------------------------------------------ SC1, SC2, SC5, SC6
def counts(v: dict) -> tuple[int, int, int]:
    return v["tp"], v["fp"], v["fn"]


def ratio(m: dict) -> tuple[int, int]:
    return m["num"], m["den"]


def check_sheet_e(score: dict) -> None:
    """Las cifras de la hoja obligatoria de (e), exactas."""
    normal, strict, win = score["normal"], score["strict"], score["winner"]
    assert counts(normal) == (4, 2, 2) and counts(strict) == (2, 4, 4)
    for key in ("precision", "recall"):
        assert ratio(normal[key]) == (4, 6) and ratio(strict[key]) == (2, 6)
    assert normal["f1"] == pytest.approx(4 / 6) and strict["f1"] == pytest.approx(2 / 6)
    assert (win["emitted"], win["correct"], win["unknown"], win["tp"]) == (4, 2, 0, 4)
    assert ratio(win["precision"]) == (2, 4) and ratio(win["recall"]) == (2, 6)
    assert win["f1"] == pytest.approx(0.4)
    assert (score["n_clips"], score["n_real"], score["label"]) == (6, 6, LABEL)


def test_sc1_mandatory_sheet(tmp_path):
    score = pr.score_sheet(pr.read_sheet(sheet(tmp_path, WINNERS_E, MARKS_E, MISSED_E)))
    check_sheet_e(score)
    assert score["classes"]["p003"] == {"normal": "tp", "strict": "fp"}
    assert score["classes"]["p006"] == {"normal": "tp", "strict": "tp"}
    assert score["classes"]["p004"] == {"normal": "fp", "strict": "fp"}


def test_sc2_unknown_winner(tmp_path):
    marks = {"p001": ("bien",), "p002": ("bien",), "p003": ("bien",), "p004": ("no_es_punto",)}
    winners = ["cercana", "lejana", "desconocido", "desconocido"]
    win = pr.score_sheet(pr.read_sheet(sheet(tmp_path, winners, marks)))["winner"]
    assert (win["tp"], win["emitted"], win["unknown"]) == (3, 2, 1)
    assert ratio(win["unknown_pct"]) == (1, 3)
    assert ratio(win["precision"]) == (2, 2) and ratio(win["recall"]) == (2, 3)
    assert win["f1"] == pytest.approx(0.8)


@pytest.mark.parametrize("k, n, lo, hi", [(4, 6, 0.3000, 0.9032), (0, 5, 0.0, 0.4345), (5, 5, 0.5655, 1.0)])
def test_sc5_wilson(k, n, lo, hi):
    got = pr.wilson(k, n)
    assert got == pytest.approx((lo, hi), abs=1e-4)
    assert 0.0 <= got[0] <= got[1] <= 1.0


def test_sc5_no_denominator(tmp_path):
    assert pr.wilson(0, 0) is None
    marks = {"p001": ("no_es_punto",), "p002": ("no_es_punto",)}
    score = pr.score_sheet(pr.read_sheet(sheet(tmp_path, ["cercana", "lejana"], marks)))
    normal, win = score["normal"], score["winner"]
    assert counts(normal) == (0, 2, 0)
    assert normal["precision"]["value"] == 0.0
    assert normal["recall"] == {"num": 0, "den": 0, "value": None, "ci95": None} and normal["f1"] is None
    assert win["unknown_pct"]["value"] is None and win["precision"]["value"] is None and win["f1"] is None
    text = "\n".join(pr.format_score(score))
    assert "no medible" in text and LABEL in text and "nan" not in text.lower()


def test_sc5_f1_zero_when_both_are_zero(tmp_path):
    marks = {"p001": ("no_es_punto",)}
    score = pr.score_sheet(pr.read_sheet(sheet(tmp_path, ["cercana"], marks, [("1:00", "")])))
    assert score["normal"]["f1"] == 0.0


def test_sc6_tolerant_form_same_figures(tmp_path):
    folder = sheet(tmp_path, WINNERS_E, MARKS_E, MISSED_E)
    lines = (folder / pr.SHEET_NAME).read_text(encoding="utf-8-sig").splitlines()
    rows = list(csv.reader([ln for ln in lines if not ln.startswith("#")], delimiter=";"))
    out = io.StringIO()
    w = csv.writer(out, delimiter=",", lineterminator="\r\n")
    for ln in lines:
        if ln.startswith("#"):
            w.writerow([ln, "", ""])  # así la reescribe una hoja de cálculo
    w.writerow([f" {c.upper()} " for c in rows[0]] + [""])
    for row in rows[1:]:
        row[1:9] = ["otra cosa", "0:00:20", "26.3", "", "1", "x", "y", "z"]  # columnas del sistema alteradas
        row[0], row[9] = f" {row[0].upper()} ", " " + row[9].upper().replace("+", " + ") + " "
        row[11] = row[11].upper()
        w.writerow([*row, ""])
        w.writerow([""] * 14)
    (folder / pr.SHEET_NAME).write_bytes(out.getvalue().encode("utf-8"))  # sin BOM
    missed = (folder / pr.MISSED_NAME).read_text(encoding="utf-8-sig").replace(";", " , ").replace("\n", "\r\n")
    (folder / pr.MISSED_NAME).write_bytes(b"\xef\xbb\xbf" + missed.encode("utf-8"))
    check_sheet_e(pr.score_sheet(pr.read_sheet(folder)))


# ------------------------------------------------------------------------------------------ SC4: invariante
EDGE = ("inicio_desplazado", "fin_desplazado")
COMBOS = [("bien",), ("no_es_punto",), ("repetido",)] + [
    c for r in range(1, 5) for c in itertools.combinations((*EDGE, "ganador_mal", "varios_puntos"), r)
    if not {"ganador_mal", "varios_puntos"} <= set(c)]


def test_sc4_invariant_on_random_sheets(tmp_path):
    assert len(COMBOS) == 14
    rng = random.Random(294)
    seen: set = set()
    for case in range(200):
        n_clips = rng.randint(1, 8)
        ids = [f"p{k:03d}" for k in range(1, n_clips + 1)]
        winners = [rng.choice(["cercana", "lejana", "desconocido"]) for _ in ids]
        chosen = {pid: rng.choice([c for c in COMBOS if not (win == "desconocido" and "ganador_mal" in c)])
                  for pid, win in zip(ids, winners, strict=True)}
        targets = [p for p in ids if chosen[p][0] not in ("no_es_punto", "repetido")]
        marks, n_points = {}, {}
        for pid in ids:
            if chosen[pid] == ("repetido",) and not targets:
                chosen[pid] = ("no_es_punto",)
            seen.add(chosen[pid])
            several = "varios_puntos" in chosen[pid]
            n_points[pid] = rng.randint(2, 4) if several else 1
            other = rng.choice(targets) if chosen[pid] == ("repetido",) else ""
            verdict = "+".join(rng.sample(chosen[pid], len(chosen[pid])))
            marks[pid] = (verdict, str(n_points[pid]) if several else "", other)
        missed = [(f"0:{30 + k}", "") for k in range(rng.randint(0, 3))]
        score = pr.score_sheet(pr.read_sheet(sheet(tmp_path / str(case), winners, marks, missed)))

        # recuento independiente
        tp = [p for p in ids if chosen[p][0] not in ("no_es_punto", "repetido")]
        real = len(missed) + sum(n_points[p] for p in tp)
        strict = [p for p in tp if not set(chosen[p]) & {*EDGE, "varios_puntos"}]
        for key, hits in (("normal", tp), ("strict", strict)):
            v = score[key]
            assert counts(v) == (len(hits), n_clips - len(hits), real - len(hits)), (case, key)
            assert v["tp"] + v["fp"] == n_clips and v["tp"] + v["fn"] == real
        emitted = [p for p in tp if winners[ids.index(p)] != "desconocido"]
        good = [p for p in emitted if not set(chosen[p]) & {"ganador_mal", "varios_puntos"}]
        win = score["winner"]
        assert (win["emitted"], win["correct"], win["emitted"] + win["unknown"]) == (len(emitted), len(good), len(tp))
    assert len(seen) == 14


@pytest.mark.parametrize("delta", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
def test_sc4_injected_error_in_the_totals_raises(tmp_path, monkeypatch, delta):
    read = pr.read_sheet(sheet(tmp_path, WINNERS_E, MARKS_E, MISSED_E))
    real = pr._tally
    monkeypatch.setattr(pr, "_tally", lambda *a: tuple(x + d for x, d in zip(real(*a), delta, strict=True)))
    with pytest.raises(pr.InvariantError):
        pr.score_sheet(read)


# ------------------------------------------------------------------------------------------ revisión adversarial
def set_missed(folder: Path, *rows: str) -> None:
    (folder / pr.MISSED_NAME).write_text("inicio;nota\n" + "".join(f"{r}\n" for r in rows), encoding="utf-8")


@pytest.mark.parametrize("rows, row", [
    (['1:00;"globo', "2:00;otra", "3:00;mas"], 2),  # comilla sin cerrar: se tragaba dos puntos
    (['1:00;"globo', '2:00;otra"', "3:00;mas"], 2),  # cerrada más abajo: salto dentro de la celda
    (['"1:00', '";x'], 2),  # el salto queda al final de la celda: recortarla lo escondería
])
def test_unclosed_quote_in_the_missed_list_is_an_error(tmp_path, rows, row):
    folder = sheet(tmp_path, WIN4, OK)
    set_missed(folder, *rows)
    errors = errors_of(folder)
    assert [(f, r) for f, r, _ in errors] == [(pr.MISSED_NAME, row)]
    assert "globo" not in str(errors)


@pytest.mark.parametrize("note", ['"sin cerrar', '"dos\nlineas"'])
def test_unclosed_quote_in_the_sheet_is_an_error(tmp_path, note):
    folder = sheet(tmp_path, WIN4, OK)
    rewrite(folder, pr.SHEET_NAME, lambda ls: [ln + note if ln.startswith("p002;") else ln for ln in ls])
    errors = errors_of(folder)
    assert errors[0][:2] == (pr.SHEET_NAME, row_of(folder, pr.SHEET_NAME, "p002;"))


def test_a_quote_inside_a_cell_is_text(tmp_path):
    folder = sheet(tmp_path, WIN4, OK)
    set_missed(folder, '1:00;globo de 12" del fondo', '2:00;"con ; y ""comillas"""')
    assert pr.read_sheet(folder).undetected == 2


@pytest.mark.parametrize("row", [";;12:34", "1:00;nota;2:00", ",;x;12:34"])
def test_content_outside_the_missed_columns_is_an_error(tmp_path, row):
    folder = sheet(tmp_path, WIN4, OK)
    set_missed(folder, row)
    assert [(f, r) for f, r, _ in errors_of(folder)] == [(pr.MISSED_NAME, 2)]


def test_repeated_missed_start_is_an_error(tmp_path):
    folder = sheet(tmp_path, WIN4, OK)
    set_missed(folder, "1:00;a", "1:00,1;otro punto", "01:00,0;b")
    errors = errors_of(folder)
    assert [(f, r) for f, r, _ in errors] == [(pr.MISSED_NAME, 4)] and "fila 2" in errors[0][2]


def test_missed_rows_read_are_reported(tmp_path):
    folder = sheet(tmp_path, WINNERS_E, MARKS_E, [("1:00", ""), ("2:00", ""), ("", "")])
    score = pr.score_sheet(pr.read_sheet(folder))
    assert score["n_missed_rows"] == 2
    assert "filas de no detectados leídas: 2" in pr.format_score(score)


@pytest.mark.parametrize("cut_at", [0, 1])
def test_a_cut_while_writing_leaves_no_half_sheet(tmp_path, monkeypatch, cut_at):
    real_link, calls = pr.os.link, []

    def link(src, dst):
        if len(calls) == cut_at:
            raise KeyboardInterrupt
        calls.append(dst)
        real_link(src, dst)

    monkeypatch.setattr(pr.os, "link", link)
    with pytest.raises(KeyboardInterrupt):
        pr.write_sheet(tmp_path, doc_of(["cercana"]))
    assert not [p for p in tmp_path.iterdir() if p.suffix != ".json"]
    pr.refuse_existing(tmp_path)  # no bloquea la siguiente pasada


def test_a_sheet_that_appears_while_writing_is_kept(tmp_path, monkeypatch):
    real_link = pr.os.link

    def link(src, dst):
        if Path(dst).name == pr.MISSED_NAME:
            Path(dst).write_bytes(b"trabajo del usuario")
        real_link(src, dst)

    monkeypatch.setattr(pr.os, "link", link)
    with pytest.raises(pr.SheetExistsError):
        pr.write_sheet(tmp_path, doc_of(["cercana"]))
    assert (tmp_path / pr.MISSED_NAME).read_bytes() == b"trabajo del usuario"
    assert not (tmp_path / pr.SHEET_NAME).exists()
