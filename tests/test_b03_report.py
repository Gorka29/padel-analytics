"""T-289, informe de B-03: veredicto de semillas (SC-J6) y `padel bench b03 report` sobre los ficheros versionados
(SC-J7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from padel import cli
from padel.bench.b03_report import PAIR, seed_verdict

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results"
FILES = sorted(p for p in RESULTS.glob("2026-12-23_B-03-PT100-M-FM_*_mac.json"))
A, B = PAIR


@pytest.mark.parametrize(("values", "text"), [
    ({A: {0: 0.9}, B: {0: 0.8, 1: 0.8}}, f"sin ganador: falta {A} semilla 1"),
    ({A: {0: 0.9}, B: {0: 0.8}}, f"sin ganador: falta {A} semilla 1 y {B} semilla 1"),
    ({A: {0: 0.9, 1: 0.79}, B: {0: 0.8, 1: 0.8}}, "no hay ganador entre los dos"),
    ({A: {0: 0.9, 1: 0.8}, B: {0: 0.8, 1: 0.8}}, "no hay ganador entre los dos"),
    ({A: {0: 0.90, 1: 0.85}, B: {0: 0.89, 1: 0.84}},
     "el orden se repite, pero no se distingue de la variación entre semillas"),
    ({A: {0: 0.90, 1: 0.88}, B: {0: 0.88, 1: 0.86}},
     "el orden se repite, pero no se distingue de la variación entre semillas"),
    ({A: {0: 0.90, 1: 0.89}, B: {0: 0.80, 1: 0.81}}, f"{A} queda por delante de {B} en las dos semillas, en este partido"),
    ({A: {0: 0.80, 1: 0.81}, B: {0: 0.90, 1: 0.89}}, f"{B} queda por delante de {A} en las dos semillas, en este partido"),
], ids=["falta_una", "faltan_dos", "orden_cambiado", "empate", "menor", "igual", "mayor_a", "mayor_b"])
def test_sc_j6_veredicto_de_semillas(values, text):
    assert seed_verdict(values) == text


def _report(paths) -> int:
    return cli.main(["bench", "b03", "report", *(x for p in paths for x in ("--result", str(p)))])


def test_sc_j7_cada_cifra_es_la_del_json_y_cada_fichero_lleva_su_sha(capsys):
    assert len(FILES) == 8  # cuatro modelos × `raw` y `tracker`
    assert _report(FILES) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    for p in FILES:
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert any(str(p) in line and hashlib.sha256(p.read_bytes()).hexdigest() in line for line in lines), p.name
        base = doc["model"]["name"].rsplit("-", 1)[0]
        head = f"| {base} | 0 | {doc['selection']['mode']} |"
        row = next(line for line in lines if line.startswith(head))  # la tabla principal es la primera
        for name in ("ball_precision@8px", "ball_recall@8px", "ball_f1@8px", "ball_f1@4px"):
            assert f" {doc['metrics'][f'{name}[f1opt]']['value']:.4f} " in row, (p.name, name)
        low, high = doc["metrics"]["ball_f1@8px[f1opt]"]["ci95"]
        assert f"{low:.4f}–{high:.4f}" in row
    assert "sin etiqueta" in out and "32480" in out and "wasb@576x1024: no medido" in out
    assert f"sin ganador: falta {A} semilla 1 y {B} semilla 1" in out
    assert "no está descartado" in out and "no deja decidir sólo con PT100" in out


def _edit(tmp_path: Path, src: Path, change) -> Path:
    doc = json.loads(src.read_text(encoding="utf-8"))
    change(doc)
    path = tmp_path / f"mal_{src.name}"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@pytest.mark.parametrize("change", [
    lambda d: d.update(status="invalid_leak"),
    lambda d: d.pop("label_rule"),
    lambda d: d["gt"].update(test_sha256="0" * 64),
    lambda d: d.update(suite="B-03-PT100-F-MF"),
    None,
], ids=["invalida", "sin_regla", "otra_gt", "otra_suite", "repetida"])
def test_sc_j7_una_fila_mala_sale_con_2_sin_tabla(tmp_path, capsys, change):
    good, other = FILES[0], FILES[2]
    bad = good if change is None else _edit(tmp_path, other, change)
    assert _report([good, bad]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "error:" in captured.err


def test_sc_j7_un_campo_ausente_sale_como_raya(tmp_path, capsys):
    path = _edit(tmp_path, FILES[0], lambda d: (d.pop("latency_ms"), d.pop("vram_inference")))
    assert _report([path]) == 0
    assert "| — | — | — |" in capsys.readouterr().out
