"""T-289 · 12d: copias en la carpeta del modelo, `score` desde la carpeta de `--weights` (SC-K7) y `list-cards`
(SC-J8). CPU: los candidatos salen de la verdad de `padel.sim` (`score_env`)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from test_b03_cli import _argv, score_env  # noqa: F401  (fixture)
from test_b03_predict_resume import Bench, two_scores

from padel import cli
from padel.detection import ball_predict as bp
from padel.detection import ball_train as bt
from padel.detection import st_io

FILES = ("train_status.json", "candidates_val.jsonl.gz", "candidates_test.jsonl.gz", "latency.json", "vram.json")


@pytest.fixture()
def k7(score_env, tmp_path):  # noqa: F811
    """`--run-dir` completo (con latencia y VRAM), pesos cuyo SHA-256 declara `train_status` y su resultado de
    referencia."""
    two_scores(score_env.run / "candidates_val.jsonl.gz")
    weights = b"pesos"
    wsha = hashlib.sha256(weights).hexdigest()
    status = {**score_env.status, "weights_sha256": wsha}
    (score_env.run / "train_status.json").write_text(json.dumps(status))
    (score_env.run / "latency.json").write_text(json.dumps({"repetitions_ms": [[200.0] * 5000] * 3}))
    (score_env.run / "vram.json").write_text(json.dumps({"host": "pc3080", "peak_mb": 12.0}))
    mdir = tmp_path / "model"
    mdir.mkdir()
    (mdir / "weights.safetensors").write_bytes(weights)
    score_env.mdir, score_env.full = mdir, tmp_path / "full"
    shutil.copytree(score_env.run, score_env.full)
    return score_env


def _score(e, out: Path) -> int:
    return cli.main([*_argv(e, out), "--weights", str(e.mdir / "weights.safetensors")])


def _facts(out: Path) -> list[tuple]:
    docs = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    assert len(docs) == 2
    return [(d["selection"]["mode"], d["metrics"], d["latency_ms"], d["vram_inference"], d["candidates_sha256"],
             d["training"]) for d in docs]


@pytest.mark.parametrize("moved", [FILES, ("train_status.json", "latency.json"), ("candidates_test.jsonl.gz",)],
                         ids=["todo", "repartido", "solo_candidatos"])
def test_sc_k7_score_toma_de_la_carpeta_de_los_pesos_lo_que_falta(k7, tmp_path, moved):
    assert _score(k7, tmp_path / "ref") == 0
    for name in moved:
        (k7.run / name).rename(k7.mdir / name)
    if "candidates_test.jsonl.gz" in moved and len(moved) == 1:
        for name in ("latency.json", "vram.json"):
            (k7.run / name).rename(k7.mdir / name)
    assert _score(k7, tmp_path / "res") == 0
    assert _facts(tmp_path / "res") == _facts(tmp_path / "ref")


def test_sc_k7_con_otros_pesos_sale_con_2_sin_resultado(k7, tmp_path, capsys):
    (k7.run / "candidates_val.jsonl.gz").rename(k7.mdir / "candidates_val.jsonl.gz")
    (k7.mdir / "weights.safetensors").write_bytes(b"otros pesos")
    assert _score(k7, tmp_path / "res") == 2
    assert not (tmp_path / "res").exists() and "no se puntúa" in capsys.readouterr().err


def test_sc_k7_run_dir_manda_sobre_la_carpeta_del_modelo(k7, tmp_path):
    assert _score(k7, tmp_path / "ref") == 0
    for name in FILES:
        (k7.mdir / name).write_bytes(b"basura")
    assert _score(k7, tmp_path / "res") == 0
    assert _facts(tmp_path / "res") == _facts(tmp_path / "ref")


def test_sc_k7_predict_deja_la_copia_en_la_carpeta_del_modelo(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch, n=600)
    order: list[str] = []
    real = st_io.write_atomic

    def spy(path, data):
        if Path(path).parent == bench.mdir:
            order.append(Path(path).name)
        return real(path, data)

    monkeypatch.setattr(st_io, "write_atomic", spy)
    assert bench.predict(None) == 0
    for name in ("candidates_test.jsonl.gz", "latency.json", "vram.json"):
        assert (bench.mdir / name).read_bytes() == (bench.out / name).read_bytes()
    assert order[-1] == "candidates_test.jsonl.gz" and not bench.part.exists()


@pytest.mark.parametrize("how", ["descartar", "borrar"])
def test_sc_k7_las_copias_no_sobreviven_a_un_reentrenamiento(tmp_path, how):
    mdir = tmp_path / "s0"
    mdir.mkdir()
    for name in (*bt.COPIES, bt.WEIGHTS, "probe.json"):
        (mdir / name).write_text(name)
    if how == "descartar":
        dest = bt._discard(mdir, {}, "prueba")
        assert dest.name == "descartado-1" and all((dest / n).read_text() == n for n in (*bt.COPIES, bt.WEIGHTS))
    else:
        bt.clear_run(mdir)
    assert sorted(p.name for p in mdir.iterdir() if p.is_file()) == ["probe.json"]
    assert bp.PART in bt.COPIES


# --- SC-J8 ---------------------------------------------------------------------------------------------------------
def test_sc_j8_list_cards_una_entrada_por_ficha_la_rota_con_su_error_y_sin_rutas(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    good = data / "b03" / "FM" / "wasb-288x512" / "s1"
    bad = data / "b03" / "FM" / "tracknetv2bg-288x512" / "s0"
    sha = st_io.export_weights(good / "weights.safetensors", {}, name="wasb@288x512", training_commit="abc123")
    bad.mkdir(parents=True)
    (bad / "weights.safetensors.card.json").write_text("{rota")
    before = sorted(p for p in data.rglob("*"))
    assert cli.main(["bench", "b03", "list-cards", "--data", str(data), "--out", str(out)]) == 0
    text = (out / "cards.json").read_text()
    by = {e["model"]: e for e in json.loads(text)["entries"]}
    assert len(by) == 2
    assert by["wasb@288x512"] | {"path": None} == {
        "path": None, "fold": "FM", "model": "wasb@288x512", "seed": 1, "name": "wasb@288x512",
        "usage": "research_only", "weights_sha256": sha, "training_commit": "abc123"}
    assert by["tracknetv2bg@288x512"]["error"] == "JSONDecodeError" and by["tracknetv2bg@288x512"]["seed"] == 0
    assert str(tmp_path) not in text + capsys.readouterr().out
    assert sorted(p for p in data.rglob("*")) == before  # sólo lee
    assert cli.main(["bench", "b03", "list-cards", "--data", str(tmp_path / "no"), "--out", str(out)]) == 2


def test_resume_sin_ckpt_no_hereda_copias_de_otro_entrenamiento(tmp_path):
    for name in (bt.BEST, bt.WEIGHTS, "probe.json", *bp.COPIES):
        (tmp_path / name).write_bytes(b"viejo")
    assert bt.resume_source(tmp_path, resume=True, batch=8, train_fp="x", n_batches=1) == ("fresh", None)
    assert sorted(q.name for q in tmp_path.iterdir()) == ["probe.json"]
