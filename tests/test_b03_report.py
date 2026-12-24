"""T-289, informe de B-03: veredicto de semillas (SC-J6) y `padel bench b03 report` sobre los ficheros versionados
(SC-J7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from test_b03_cli import _argv, score_env  # noqa: F401  (fixture)

from padel import cli
from padel.bench import b03_result
from padel.bench.b03_report import seed_pair, seed_verdict

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results"
ALL_FILES = sorted(p for p in RESULTS.glob("2026-12-23_B-03-PT100-M-FM_*_mac.json"))
# SC-J7 es sobre los ocho ficheros de T-290; los de `wasb@576x1024` llegaron después y tienen su propio test
FILES = [p for p in ALL_FILES if "_wasb-576x1024-" not in p.name]
BG, WASB, WASB576 = "tracknetv2bg@288x512", "wasb@288x512", "wasb@576x1024"
TN, YOLO = "tracknetv2@288x512", "yolo11s@1280"
A, B = BG, WASB  # la pareja de las notas de semilla 0 versionadas
REST = {TN: {0: 0.1}, YOLO: {0: 0.1}}  # los otros dos candidatos de pc3080, lejos


@pytest.mark.parametrize(("values", "text"), [
    ({A: {0: 0.81}, B: {0: 0.80, 1: 0.80}}, f"sin ganador: falta {A} semilla 1"),
    ({A: {0: 0.81}, B: {0: 0.80}}, f"sin ganador: falta {A} semilla 1 y {B} semilla 1"),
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
    assert seed_verdict({**REST, **values}) == text


TODAY = {BG: {0: 0.8873}, WASB: {0: 0.8799}, TN: {0: 0.8736}, YOLO: {0: 0.7790}}


@pytest.mark.parametrize(("values", "pair", "text"), [
    (TODAY, (BG, WASB), f"sin ganador: falta {BG} semilla 1 y {WASB} semilla 1"),
    ({**TODAY, BG: {0: 0.9}, WASB576: {0: 0.8701}, WASB: {0: 0.86}, TN: {0: 0.85}}, (BG, WASB576),
     f"sin ganador: falta {BG} semilla 1 y {WASB576} semilla 1"),
    ({**TODAY, BG: {0: 0.9}, WASB576: {0: 0.87}, WASB: {0: 0.86}, TN: {0: 0.85}}, (BG, WASB576),
     (f"{BG} queda por delante de {WASB576} con una sola semilla, a 3,00 puntos (la regla de segunda semilla pide menos "
      "de 3), en este partido")),
    ({**TODAY, WASB576: {0: 0.87}}, (BG, WASB), f"sin ganador: falta {BG} semilla 1 y {WASB} semilla 1"),
    ({**TODAY, BG: {0: 0.9}, WASB: {0: 0.86, 1: 0.86}, TN: {0: 0.85}, YOLO: {}}, None,
     f"sin veredicto: falta la nota de semilla 0 de {YOLO}"),
    ({**TODAY, BG: {0: 0.88}, WASB: {0: 0.88}}, (WASB, BG), f"sin ganador: falta {WASB} semilla 1 y {BG} semilla 1"),
], ids=["hoy", "576_a_2.99", "576_a_3", "576_tercero", "falta_otro", "empate_en_orden_de_specs"])
def test_sc_j6b_la_pareja_se_calcula(values, pair, text):
    assert seed_pair(values) == pair
    assert seed_verdict(values) == text


def test_sc_j6b_a_3_puntos_con_las_dos_semillas_es_la_regla_normal():
    values = {**TODAY, BG: {0: 0.93, 1: 0.93}, WASB: {0: 0.88, 1: 0.88}, TN: {0: 0.85}}
    assert seed_verdict(values) == f"{BG} queda por delante de {WASB} en las dos semillas, en este partido"


def _report(paths) -> int:
    return cli.main(["bench", "b03", "report", *(x for p in paths for x in ("--result", str(p)))])


def _assert_row(lines: list[str], base: str, doc: dict) -> None:
    """Las celdas de la fila de `base` en la tabla principal (la primera) son las del JSON."""
    head = f"| {base} | 0 | {doc['selection']['mode']} |"
    row = next(line for line in lines if line.startswith(head))
    for name in ("ball_precision@8px", "ball_recall@8px", "ball_f1@8px", "ball_f1@4px"):
        assert f" {doc['metrics'][f'{name}[f1opt]']['value']:.4f} " in row, (head, name)
    low, high = doc["metrics"]["ball_f1@8px[f1opt]"]["ci95"]
    assert f"{low:.4f}–{high:.4f}" in row, head


def test_sc_j7_cada_cifra_es_la_del_json_y_cada_fichero_lleva_su_sha(capsys):
    assert len(FILES) == 8  # cuatro modelos × `raw` y `tracker`
    assert _report(FILES) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    for p in FILES:
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert any(str(p) in line and hashlib.sha256(p.read_bytes()).hexdigest() in line for line in lines), p.name
        base = doc["model"]["name"].rsplit("-", 1)[0]
        _assert_row(lines, base, doc)
    assert "sin etiqueta" in out and "32480" in out and "wasb@576x1024: no medido" in out
    assert f"sin ganador: falta {A} semilla 1 y {B} semilla 1" in out
    assert f"`{TN}` queda a 1,37 puntos del primero y sólo tiene una semilla: no está descartado." in out
    assert "no deja decidir sólo con PT100" in out and "No hay prueba pareada entre modelos" in out
    assert f"Semilla 0: los IC95 de F1@8 de `{A}` y `{B}` se solapan." in out
    assert "puede ser optimista para los dos elegidos" in out and "va en el diario" in out
    assert f"`{WASB576}` no entró en la elección de la pareja" in out
    assert "tras descartar el calentamiento" in out
    seeds = out.split("#### Semillas")[1].split("Veredicto")[0]
    assert all(f"| {m} |" in seeds for m in (BG, WASB, TN, YOLO))  # todos los medidos, no sólo la pareja


def test_sc_j7_con_wasb_576_la_pareja_cambia_y_sale_la_frase_del_tope(capsys):
    assert len(ALL_FILES) == 10  # cinco modelos × `raw` y `tracker`
    assert _report(ALL_FILES) == 0
    out = capsys.readouterr().out
    assert f"sin ganador: falta {WASB576} semilla 1 y {BG} semilla 1" in out
    assert "RTX 4090 con tope de 26 h, ampliado de 12 h por decisión del usuario." in out
    assert f"`{WASB}` queda a 1,31 puntos del primero" in out and f"{WASB576}: no medido" not in out
    for p in (p for p in ALL_FILES if p not in FILES):
        doc = json.loads(p.read_text(encoding="utf-8"))
        _assert_row(out.splitlines(), WASB576, doc)
    doc = json.loads(next(p for p in ALL_FILES if "_wasb-576x1024-raw_" in p.name).read_text(encoding="utf-8"))
    want = {"wall_cap_h": 26.0, "wall_cap_default_h": 12.0, "host": "runpod", "stop_reason": "30 épocas"}
    assert {k: doc["training"][k] for k in want} == want and doc["training"]["wall_cap_reason"]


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


# --- T-292 · SC-V12: notas LOW del PR #245 ---------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda d: d.update(tolerances_px=[4.0, 8.0]),
    lambda d: d["selection"].update(max_gap=6),
    lambda d: d["selection"].update(gate_px=90.0),
], ids=["tolerancias", "max_gap", "gate_px"])
def test_sc_v12_filas_puntuadas_con_otros_parametros_salen_con_2_sin_tabla(tmp_path, capsys, change):
    bad = _edit(tmp_path, FILES[2], change)
    assert _report([FILES[0], bad]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "error:" in captured.err


def test_sc_v12_los_diez_ficheros_versionados_dan_la_salida_del_diario(monkeypatch, capsys):
    root = RESULTS.parents[1]
    monkeypatch.chdir(root)  # el diario cita rutas relativas
    assert _report([p.relative_to(root) for p in ALL_FILES]) == 0
    diary = (root / "docs/progress/T-289.md").read_text(encoding="utf-8")
    assert capsys.readouterr().out.rstrip("\n") + "\n" in diary


NOTE = "orientativo: hay filas que no son `valid` (§6 del protocolo)"


def test_sc_v12_con_dos_semillas_y_filas_no_validas_el_veredicto_es_orientativo(tmp_path, capsys):
    paths = _seeds(tmp_path)  # los versionados son `incomplete`
    lines = _verdict(capsys, paths).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("Veredicto ("))
    assert lines[at].endswith(f"{WIN}.") and lines[at + 1 : at + 3] == ["", NOTE]
    valid = []
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        valid.append(tmp_path / f"v_{p.name}")
        valid[-1].write_text(json.dumps({**doc, "status": "valid"}), encoding="utf-8")
    out = _verdict(capsys, valid)
    assert WIN in out and NOTE not in out
    assert NOTE not in _verdict(capsys, FILES)  # con una sola semilla no hay veredicto de dos que matizar


# --- SC-J7b: las dos semillas tienen que ser comparables -------------------------------------------------------------
FIELDS = ("training.batch", "training.train_indices_sha256", "training.cache_sha256", "validation.indices_sha256")
RAW = {m: RESULTS / f"2026-12-23_B-03-PT100-M-FM_{m.replace('@', '-')}-raw_mac.json" for m in (BG, WASB)}
WIN = f"{BG} queda por delante de {WASB} en las dos semillas, en este partido"


def _seeds(tmp_path: Path, change0=None, change1=None) -> list[Path]:
    """Los ocho ficheros más la semilla 1 (cruda) de la pareja, hecha a partir de la semilla 0. `change*` edita el de
    WASB de esa semilla."""
    paths = [p for p in FILES if p != RAW[WASB]]
    for m, src in RAW.items():
        for seed, change in ((0, change0), (1, change1)):
            if seed == 0 and m != WASB:
                continue
            doc = json.loads(src.read_text(encoding="utf-8"))
            if seed:
                doc["model"]["name"] = b03_result.model_name(m, "raw", seed)
                doc["training"]["seed"] = seed
            if change and m == WASB:
                change(doc)
            path = tmp_path / f"s{seed}_{src.name}"
            path.write_text(json.dumps(doc), encoding="utf-8")
            paths.append(path)
    return paths


def _with_status(tmp_path: Path, statuses: list[str]) -> list[Path]:
    """Copias de los ocho ficheros con el estado cambiado, en orden."""
    out = []
    for i, (src, status) in enumerate(zip(FILES, statuses, strict=True)):
        doc = json.loads(src.read_text(encoding="utf-8"))
        doc["status"] = status
        out.append(tmp_path / f"{i}_{src.name}")
        out[-1].write_text(json.dumps(doc), encoding="utf-8")
    return out


def test_sc_j7_las_filas_no_validas_salen_en_los_limites(tmp_path, capsys):
    assert _report(_with_status(tmp_path, ["incomplete"] * 3 + ["valid"] * 5)) == 0
    limits = capsys.readouterr().out.split("#### Límites")[1].split("####")[0]
    assert "3 de 8 filas no son `valid` (`incomplete`: 3)" in limits
    assert "no permite decidir con ellas" in limits and "§6" in limits


def test_sc_j7_con_todas_validas_no_sale_ese_limite(tmp_path, capsys):
    assert _report(_with_status(tmp_path, ["valid"] * 8)) == 0
    out = capsys.readouterr().out
    assert "no son `valid`" not in out and "no permite decidir con ellas" not in out


def _verdict(capsys, paths) -> str:
    assert _report(paths) == 0
    out = capsys.readouterr().out
    assert "#### Entrenamiento, latencia y VRAM" in out and "#### Ficheros" in out  # las tablas se publican igual
    return out


def test_sc_j7b_comparables_hay_veredicto_y_declara_lo_que_no_consta(tmp_path, capsys):
    out = _verdict(capsys, _seeds(tmp_path))
    assert WIN in out
    assert f"`{WASB}`: `training.train_manifest` no consta en las dos semillas: no se comprueba." in out
    assert f"`{WASB}` semilla 0: `training.effective_batch` no consta" in out


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("how", ["distinto", "ausente_0", "ausente_1"])
def test_sc_j7b_un_campo_distinto_o_ausente_deja_sin_veredicto(tmp_path, capsys, field, how):
    section, key = field.split(".")

    def change(doc):
        if how == "distinto":
            doc[section][key] = "otro"
        else:
            del doc[section][key]

    changes = {"change0": change} if how == "ausente_0" else {"change1": change}
    out = _verdict(capsys, _seeds(tmp_path, **changes))
    assert f"sin veredicto: semillas no comparables ({WASB}: {field})" in out and WIN not in out


@pytest.mark.parametrize(("m0", "m1", "ok"), [(None, "PT100-FM@v1", True), ("PT100-FM@v1", "PT100-FM@v1", True),
                                              ("PT100-FM@v1", "PT100-FM@v2", False)])
def test_sc_j7b_manifiesto_de_entrenamiento(tmp_path, capsys, m0, m1, ok):
    def put(value):
        return lambda doc: None if value is None else doc["training"].update(train_manifest=value)

    # `tracknetv2bg` no lleva manifiesto en ninguna semilla: se declara y no impide el veredicto
    out = _verdict(capsys, _seeds(tmp_path, change0=put(m0), change1=put(m1)))
    assert (WIN in out) is ok
    if not ok:
        assert f"sin veredicto: semillas no comparables ({WASB}: training.train_manifest)" in out
    assert (f"`{WASB}`: `training.train_manifest` no consta en las dos semillas" in out) is (m0 is None)


def test_sc_j7b_el_commit_no_impide_el_veredicto(tmp_path, capsys):
    out = _verdict(capsys, _seeds(tmp_path, change1=lambda d: d["training"].update(commit="abc1234")))
    assert WIN in out and f"`{WASB}` semilla 1: abc1234" in out
    assert "Commit del último tramo de entrenamiento de cada semilla" in out


def test_sc_j7b_score_lleva_el_manifiesto_y_el_commit_de_entrenamiento(score_env, tmp_path):  # noqa: F811
    (score_env.run / "train_status.json").write_text(json.dumps({**score_env.status, "commit": "abc1234"}))
    out = tmp_path / "res"
    assert cli.main(_argv(score_env, out)) == 0
    for f in out.glob("*.json"):
        tr = json.loads(f.read_text())["training"]
        assert tr["train_manifest"] == "PT100-t-FM@v1" and tr["commit"] == "abc1234"
