"""T-307: evaluador de la prueba con los clips (h), coste (g) y medidas de `clothing_eval.py`."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from clothing_scenarios import CALIB, describe_frames, tracked
from player_scenarios import gate_side_change

from padel.detections_io import DetectionsHeader, read_detections, write_detections
from padel.tracking.clothing import ClothingDecision
from padel.tracking.players import PlayerTrack
from padel.types import PLAYER_IDS

ROOT = Path(__file__).resolve().parents[1]


def _load_eval():
    spec = importlib.util.spec_from_file_location("clothing_eval", ROOT / "scripts" / "experiments" / "clothing_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load_eval()
N = 600
SAME = (0, 1, 2, 3)


def output(changes: list[tuple[int, tuple[int, ...]]]) -> PlayerTrack:
    """Salida sintética: `changes` = [(desde qué fotograma, persona que hay detrás de P1..P4)]."""
    person = np.tile(np.arange(4), (N, 1))
    for start, who in changes:
        person[start:] = who
    boxes = np.array([[[100 * p, k, 100 * p + 50, k + 80] for p in range(4)] for k in range(N)], float)
    return PlayerTrack(times=np.arange(N) / 30, frames=np.arange(N), positions={}, side_changes=[],
                       bboxes={pid: boxes[np.arange(N), person[:, i]] for i, pid in enumerate(PLAYER_IDS)})


def key(*values) -> dict:
    return dict(zip(PLAYER_IDS, values, strict=True))


def clip(n: int, start: int, end: int) -> dict:
    return {"clip": n, "start": start, "end": end}


# ------------------------------------------------------------------ SC16: el evaluador


CLIPS = [clip(1, 0, 90), clip(2, 100, 200), clip(3, 220, 300), clip(4, 320, 400), clip(5, 420, 500),
         clip(6, 520, 599)]
# la clave dice quién es cada etiqueta del final de la salida SIN ropa (casa con las personas de `WITHOUT`)
KEY = {
    "1": key("P1", "P2", "P3", "P4"),  # con ropa se cruzan P1 y P2 dentro del clip: empeora
    "2": key("P3", "P2", "P1", "P4"),  # sin ropa, P1 y P3 se cruzan dentro del clip
    "3": key("P1", "P2", None, None),  # dos personas resueltas: sin poder decidir
    "4": key("P1", "P2", "P3", "P4"),  # sin ropa la corrección es en 350; con ropa, en 330
    "5": key("P2", "P1", "P3", None),  # tres resueltas: la cuarta sale por descarte
    "6": key("P2", "P1", "P3", "P4"),  # con ropa desaparece el cruce que sin ropa se da en 550
}
WITHOUT = [(150, (2, 1, 0, 3)), (210, SAME), (350, (1, 0, 2, 3)), (370, SAME), (460, (1, 0, 2, 3)),
           (510, SAME), (550, (1, 0, 2, 3))]
WITH = [(50, (1, 0, 2, 3)), (95, SAME), (330, (1, 0, 2, 3)), (370, SAME), (460, (2, 1, 0, 3)), (510, SAME)]


def decision(cut: int, end: int, pair: bool, mates=(False, False)) -> ClothingDecision:
    return ClothingDecision(cut, cut, end, PLAYER_IDS, pair, {"T1": mates[0], "T2": mates[1]}, "similar", False)


def test_sc16_los_cuatro_resultados_y_correcciones_que_se_mueven_o_desaparecen():
    decisions = [decision(150, 190, True), decision(460, 499, True, (True, True))]
    rows = ev.judge(output(WITHOUT), output(WITH), decisions, CLIPS, KEY)
    assert [(r["clip"], r["sin"], r["con"]) for r in rows] == [
        (1, "bien", "compañeros cambiados"),
        (2, "parejas cambiadas", "bien"),
        (3, "sin poder decidir", "sin poder decidir"),
        (4, "bien", "bien"),  # la corrección que cambia de fotograma
        (5, "compañeros cambiados", "parejas cambiadas"),
        (6, "compañeros cambiados", "bien"),  # la corrección que desaparece
    ]
    assert rows[1]["pareja"] == "asegurada" and rows[1]["T1"] == "no se sabe"
    assert rows[0]["pareja"] == "sin decisión"
    assert [r["contradice"] for r in rows] == [False, False, False, False, True, False]


def test_sc16_asegurar_companeros_falsos_contradice_la_clave():
    without, with_ = output([]), output([(460, (1, 0, 2, 3))])
    rows = ev.judge(without, with_, [decision(450, 499, True, (True, False))], [CLIPS[4]],
                    {"5": key("P1", "P2", "P3", "P4")})
    assert (rows[0]["con"], rows[0]["contradice"]) == ("compañeros cambiados", True)


def test_sc16_informe_pone_primero_lo_que_empeora_y_no_lleva_rutas_ni_minutos():
    rows = ev.judge(output(WITHOUT), output(WITH), [decision(460, 499, True)], CLIPS, KEY)
    text = ev.report(rows, "abc123")
    lines = text.splitlines()
    assert lines[0] == "Estaban bien y dejan de estarlo: 1"
    assert lines[1] == "Aseguradas por la ropa que contradicen la clave: 5"
    assert "sin ropa: bien 2, parejas cambiadas 1, compañeros cambiados 2, sin poder decidir 1" in text
    assert "con ropa: bien 3, parejas cambiadas 1, compañeros cambiados 1, sin poder decidir 1" in text
    assert "abc123" in text and "z_min=5.0" in text and "delta_min=0.25" in text
    assert "/" not in text and "fotograma" not in text


def test_sc16_clave_no_valida_es_error():
    with pytest.raises(ValueError, match="clave"):
        ev.judge(output([]), output([]), [], [CLIPS[0]], {"1": key("P1", "P1", "P3", "P4")})
    with pytest.raises(ValueError, match="clave"):
        ev.judge(output([]), output([]), [], [CLIPS[0]], {})


def test_sc16_identidad_ausente_al_principio_del_clip_no_tapa_un_cambio_de_pareja():
    """P3 no se ve en los primeros 50 fotogramas y la ropa cruza P1 y P3 desde el 50: dos personas tienen el mismo
    nombre al principio y ninguna de las dos se puede perder."""
    without = output([])
    without.bboxes["P3"][:50] = np.nan
    with_ = output([(50, (2, 1, 0, 3))])
    with_.bboxes["P1"][:50] = without.bboxes["P1"][:50]
    with_.bboxes["P3"][:50] = np.nan
    decisions = [decision(50, 99, True, (True, False))]
    (row,) = ev.judge(without, with_, decisions, [clip(1, 0, 99)], {"1": key(*PLAYER_IDS)})
    assert (row["sin"], row["con"], row["contradice"]) == ("bien", "parejas cambiadas", True)


@pytest.mark.parametrize(("clips", "key_"), [
    ([CLIPS[0]], []),
    ([CLIPS[0]], {"1": []}),
    ([CLIPS[0]], {"1": {"P1": ["P1"]}}),
    ({"clip": 1}, {}),
    ([[1, 0, 90]], {}),
    ([{"clip": 1, "start": "a", "end": 90}], {"1": key(*PLAYER_IDS)}),
    ([{"clip": 1}], {"1": key(*PLAYER_IDS)}),
], ids=["clave-lista", "clip-de-clave-lista", "nombre-no-texto", "clips-objeto", "clip-lista", "fotograma-texto",
        "sin-fotogramas"])
def test_sc16_forma_equivocada_es_error_limpio(tmp_path, capsys, clips, key_):
    paths, argv, _ = _write_inputs(tmp_path)
    paths["clips"].write_text(json.dumps(clips))
    paths["key"].write_text(json.dumps(key_))
    assert ev.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "Traceback" not in err and str(tmp_path) not in err


@pytest.mark.parametrize("size", [None, 3], ids=["sin-descriptores", "de-otro-tamano"])
def test_sc16_detecciones_sin_descriptores_de_ropa_es_error(tmp_path, capsys, size):
    paths, argv, _ = _write_inputs(tmp_path)
    head, rows = read_detections(paths["detections"])
    for fd in rows:
        for p in fd.players:
            p.embedding = None if size is None else p.embedding[:size]
    write_detections(paths["detections"], head, rows)
    assert ev.main(argv) == 2
    captured = capsys.readouterr()
    assert "descriptores" in captured.err and "| 1 |" not in captured.out


def _write_inputs(tmp_path: Path):
    t, truth, observed, _ = gate_side_change(19, "a2")  # T-306 corrige aquí con el intercambio equivocado
    frames, _, fixes = tracked(t, observed, 19, 2.0)
    described = describe_frames(frames, truth, 19, "contaminado")
    for fd in described:
        for p in fd.players:
            p.embedding = p.embedding[:6]  # el tamaño que lee la cadena
    paths = {n: tmp_path / f"{n}.json" for n in ("detections", "calib", "clips", "key", "expected")}
    write_detections(paths["detections"], DetectionsHeader(30.0, (1280, 720)), described)
    CALIB.save(paths["calib"])
    paths["clips"].write_text(json.dumps([clip(1, 0, len(frames) - 1)]))
    paths["key"].write_text(json.dumps({"1": key(*PLAYER_IDS)}))
    paths["expected"].write_text(json.dumps([{"frame": f.frame, "pids": list(f.pids), "sure": f.sure}
                                             for f in fixes]))
    argv = ["clips"] + [a for n, p in paths.items() for a in (f"--{n}", str(p))]
    return paths, argv, fixes


def test_sc16_orden_clips_evalua_y_para_si_las_correcciones_no_son_las_esperadas(tmp_path, capsys):
    paths, argv, fixes = _write_inputs(tmp_path)
    assert fixes
    before = sorted(tmp_path.iterdir())
    assert ev.main(argv) == 0
    out = capsys.readouterr().out
    assert hashlib.sha256(paths["key"].read_bytes()).hexdigest() in out
    assert "| 1 |" in out and str(tmp_path) not in out
    assert sorted(tmp_path.iterdir()) == before  # no escribe nada
    wrong = json.loads(paths["expected"].read_text())
    wrong[0]["sure"] = not wrong[0]["sure"]
    paths["expected"].write_text(json.dumps(wrong))
    assert ev.main(argv) == 1
    captured = capsys.readouterr()
    assert "no son las esperadas" in captured.err and "| 1 |" not in captured.out


def test_sc16_entrada_ilegible_no_imprime_rutas(tmp_path, capsys):
    paths, argv, _ = _write_inputs(tmp_path)
    paths["clips"].unlink()
    assert ev.main(argv) == 2
    assert str(tmp_path) not in capsys.readouterr().err


# ------------------------------------------------------------------ SC14, SC15: coste


def test_sc14_la_revision_no_pasa_de_la_mitad_del_tracker():
    tracker_s, review_s, ratio = ev.cpu_ratio(seconds=60.0, repetitions=3)
    assert tracker_s > 0 and review_s > 0
    assert ratio == pytest.approx((tracker_s + review_s) / tracker_s)
    assert ratio <= 1.5


def test_sc15_tamano_del_fichero_con_y_sin_descriptor():
    without, with_ = ev.megabytes_per_hour(seconds=2.0)
    # 4 personas, 30 fps, una hora: cada descriptor son 6 números de ~7 caracteres en lugar de «null»
    assert with_ > without
    assert 10 < with_ - without < 35


# ------------------------------------------------------------------ medidas de desarrollo


def test_medida_de_una_semilla_separa_parejas_y_companeros():
    row = ev.measure_seed((19, 2.0))
    assert row["a2"]["main"] == "parejas" and row["a2"]["ropa"] == "bien"
    assert row["a1"]["main"] == "parejas" and row["a1"]["ropa"] == "bien"
    assert row["false"] == 0 and row["blind_changed"] == 0 and row["legit_corrections"] == 0
    assert row["p1p2"]["pair"] and not row["p1p2"]["t1_secured"]
    assert row["all"]["identical"] and row["all"]["unknown"]
    assert row["side_changes_bad"] == 0 and row["ref_after_gap"] == 0


def test_la_reserva_es_de_las_semillas_500_a_519_y_dev_de_0_a_19():
    assert list(ev.DEV_SEEDS) == list(range(20))
    assert list(ev.RESERVE_SEEDS) == list(range(500, 520))
