"""T-141 SC13: `decorte_audio_eval.py` con CSV falsos en `tmp_path`: falla cerrado (código 2, nada escrito).

El audio es sintético (`stage1` sustituido): no hace falta Decorte. Ningún test escribe en `datasets/`.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
from audio_synth import synth_cache

ROOT = Path(__file__).resolve().parents[1]
FAKE_TOURNAMENTS = {"AAA": (1, 2), "BBB": (4, 5), "CCC": (6, 7), "DDD": (9, 10)}


def _load():
    spec = importlib.util.spec_from_file_location(
        "decorte_audio_eval", ROOT / "scripts" / "research" / "decorte_audio_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["decorte_audio_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def ev(monkeypatch):
    mod = _load()
    names = {f"20230101_{t}_{i:02d}.mp4": s for t, seeds in FAKE_TOURNAMENTS.items() for i, s in enumerate(seeds)}
    wins = {n: [(float(t) - 0.1, float(t) + 0.1) for t, _ in [(w[0], 0) for w in synth_cache(s, True)[1]]]
            for n, s in names.items()}
    monkeypatch.setattr(mod, "EXPECTED_TOURNAMENTS", {t: len(s) for t, s in FAKE_TOURNAMENTS.items()})
    monkeypatch.setattr(mod, "EXPECTED_RALLIES", len(names))
    monkeypatch.setattr(mod, "EXPECTED_WINDOWS", sum(len(w) for w in wins.values()))

    def fake_stage1(path, sha, cache_dir, tag):
        return synth_cache(names[Path(path).name], True)[0], {
            "cpu_decode_s": 0.1, "cpu_feat_s": 0.2, "native_sr": 48000.0, "channels": 1.0}

    monkeypatch.setattr(mod, "stage1", fake_stage1)
    mod.NAMES, mod.WINS = names, wins
    return mod


def _write_data(ev, root: Path, wins=None, header=None, clips=True) -> Path:
    wins = ev.WINS if wins is None else wins
    (root / "metadata").mkdir(parents=True)
    (root / "rallies").mkdir()
    lines = [",".join(header or ev.HITS_HEADER)]
    lines += [f"{n},{s:.4f},{e:.4f},hit,0" for n, w in wins.items() for s, e in w]
    (root / "metadata" / "hits.csv").write_text("\n".join(lines) + "\n")
    rows = ["filename,start,end"]
    rows += [f"2023{n[8:12]}_{t}.mp4,00:{k * 10 + 1:02d}.50,00:{k * 10 + 9:02d}.25"
             for k, (n, t) in enumerate((n, n.split("_")[1]) for n in wins)]
    (root / "metadata" / "rallies.csv").write_text("\n".join(rows) + "\n")
    if clips:
        for n in wins:
            (root / "rallies" / n).write_bytes(b"")
    return root


def _run(ev, data: Path, out: Path, extra=()):
    return ev.main(["--data", str(data), "--out", str(out), "--cache", str(out / "cache"), "--boot", "50", *extra])


def _fails(ev, data, out, capsys, fragment):
    """Código 2, con la causa esperada en stderr y nada escrito en `out`."""
    assert _run(ev, data, out) == 2
    assert fragment in capsys.readouterr().err
    assert not out.exists()


def test_sc13_camino_feliz_escribe_agregados_y_es_determinista(ev, tmp_path):
    data = _write_data(ev, tmp_path / "d")
    assert _run(ev, data, tmp_path / "o1") == 0
    assert _run(ev, data, tmp_path / "o2") == 0
    a = (tmp_path / "o1" / "t141_eval.json").read_bytes()
    assert a == (tmp_path / "o2" / "t141_eval.json").read_bytes()
    text = a.decode()
    assert '"verdict"' in text and '"reference_center_pm50ms"' in text and '"window_width_s"' in text
    assert (tmp_path / "o1" / "t141_cpu.json").exists()
    # sólo agregados: ningún nombre de clip ni ventana por golpe
    assert "20230101_" not in text
    w0 = ev.WINS[next(iter(ev.WINS))][0][0]
    assert f"{w0:.4f}" not in text


def test_sc13_cabecera_desconocida(ev, tmp_path, capsys):
    data = _write_data(ev, tmp_path / "d", header=["file", "start", "end", "class", "class_id"])
    _fails(ev, data, tmp_path / "o", capsys, "cabecera de hits.csv desconocida")


def test_sc13_una_ventana_de_menos(ev, tmp_path, capsys):
    wins = {n: list(w) for n, w in ev.WINS.items()}
    wins[next(iter(wins))].pop()
    data = _write_data(ev, tmp_path / "d", wins=wins)
    _fails(ev, data, tmp_path / "o", capsys, "ventanas (se esperan")


def test_sc13_ventana_fuera_del_clip(ev, tmp_path, capsys):
    wins = {n: list(w) for n, w in ev.WINS.items()}
    first = next(iter(wins))
    wins[first][-1] = (500.0, 500.3)
    data = _write_data(ev, tmp_path / "d", wins=wins)
    _fails(ev, data, tmp_path / "o", capsys, "fuera del clip")


def test_sc13_recuentos_por_torneo_distintos(ev, tmp_path, capsys):
    # mismo total de ventanas y de rallies pero un rally pasa de torneo: BBB queda con 1 y AAA con 3
    moved = {}
    for n, w in ev.WINS.items():
        moved[n.replace("_BBB_00", "_AAA_09") if n.endswith("BBB_00.mp4") else n] = w
    data = _write_data(ev, tmp_path / "d", wins=moved)
    _fails(ev, data, tmp_path / "o", capsys, "recuentos por torneo")


def test_sc13_sin_clip_falla_cerrado(ev, tmp_path, capsys):
    data = _write_data(ev, tmp_path / "d", clips=False)
    _fails(ev, data, tmp_path / "o", capsys, "falta el clip")


def test_sc13_out_dentro_del_repo_sin_ignorar_es_2_y_no_escribe(ev, tmp_path, capsys):
    data = _write_data(ev, tmp_path / "d")
    bad = ROOT / "docs" / "t141_out_no_ignorada"
    try:
        _fails(ev, data, bad, capsys, "no ignorada por git")
    finally:
        shutil.rmtree(bad, ignore_errors=True)


def test_sc13_out_dentro_del_repo_ignorado_se_admite(ev):
    assert ev.is_git_ignored(ROOT / "datasets" / "decorte" / "out" / "x")
    ev.check_out_path(ROOT / "datasets" / "decorte" / "out")  # no lanza


def test_clip_sin_audio_cuenta_como_fallo_y_sus_ventanas_son_fn(ev, tmp_path, monkeypatch):
    import json

    from padel.audio.decode import AudioError

    data = _write_data(ev, tmp_path / "d")
    bad = next(iter(ev.WINS))
    ok_stage1 = ev.stage1

    def stage1(path, sha, cache_dir, tag):
        if Path(path).name == bad:
            raise AudioError("sin stream de audio")
        return ok_stage1(path, sha, cache_dir, tag)

    monkeypatch.setattr(ev, "stage1", stage1)
    assert _run(ev, data, tmp_path / "o") == 0
    res = json.loads((tmp_path / "o" / "t141_eval.json").read_text())
    n_bad = len(ev.WINS[bad])
    n_all = sum(len(w) for w in ev.WINS.values())
    assert res["data"]["failed_clips"] == 1
    for k in ("method", "baseline"):
        t = res[k]["total"]
        assert t["n_hits"] == n_all and t["tp"] + t["fn"] == n_all  # no se salta en silencio
        assert t["fn"] >= n_bad and t["tp"] <= n_all - n_bad  # sus ventanas son FN seguras


def test_schema_imprime_cabeceras_y_tipos_sin_valores(ev, tmp_path, capsys):
    data = _write_data(ev, tmp_path / "d")
    assert ev.main(["--data", str(data), "--schema"]) == 0
    out = capsys.readouterr().out
    assert '"filename": "str"' in out and '"start": "float"' in out and '"start": "mm:ss.ff"' in out
    assert "AAA" not in out and "hit\"" not in out
