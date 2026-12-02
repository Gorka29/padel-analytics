"""T-214: SC7–SC9, worktree por SHA y secretos fuera del entorno del trabajo."""

import csv
import json
import os
import subprocess
import sys

import pytest
from gpuq_helpers import job, make_cfg, result, state_of

from padel.gpuq import Queue, Worker

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}


def git(repo, *args):
    env = dict(os.environ, **GIT_ENV)
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "pod" / "repo"
    r.mkdir(parents=True)
    git(r, "init", "-q", "-b", "main")
    (r / "solo_primero.txt").write_text("contenido-del-primer-commit")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "uno")
    first = git(r, "rev-parse", "HEAD")
    (r / "solo_primero.txt").unlink()
    (r / "segundo.txt").write_text("2")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "dos")
    return r, first


def mkq(tmp_path, repo_path):
    return Queue(make_cfg(tmp_path / "pod" / "queue", repo=repo_path))


PROBE = ("import os, json;"
         "open(os.path.join(os.environ['GPUQ_OUTPUT_DIR'], 'probe.json'), 'w').write("
         "json.dumps({'cwd': os.path.realpath(os.getcwd()), "
         "'txt': open('solo_primero.txt').read()}))")


def run_one(q):
    w = Worker(q)
    return w.run_once()


def test_sc7_trabajo_corre_en_el_worktree_del_sha_y_se_reutiliza(tmp_path, repo):
    r, first = repo
    q = mkq(tmp_path, r)
    spec = {"command": [sys.executable, "-c", PROBE], "max_gpu_minutes": 100, "commit": first}
    j1 = q.submit(spec)
    assert run_one(q) == j1 and state_of(q, j1) == "done"
    probe = json.loads((q.config.runs / j1 / "out" / "probe.json").read_text())
    wt = tmp_path / "pod" / "worktrees" / first
    assert probe["cwd"] == os.path.realpath(wt)
    assert probe["txt"] == "contenido-del-primer-commit"
    n1 = len(git(r, "worktree", "list").splitlines())
    j2 = q.submit(spec)
    assert run_one(q) == j2 and state_of(q, j2) == "done"
    assert len(git(r, "worktree", "list").splitlines()) == n1 == 2  # sin nuevo `worktree add`


def test_sc7_sha_inexistente_falla_con_checkout_en_el_log_y_se_cobra(tmp_path, repo):
    r, _ = repo
    q = mkq(tmp_path, r)
    bad = "0123456789abcdef0123456789abcdef01234567"
    jid = q.submit({"command": [sys.executable, "-c", "pass"], "max_gpu_minutes": 100,
                    "commit": bad, "retries": 0})
    assert run_one(q) == jid and state_of(q, jid) == "failed"
    res = result(q, jid, "failed")
    assert res["reason"] == "exit_code" and res["exit_code"] == 3
    assert any("checkout" in ln for ln in q.logs(jid))
    with open(q.root / "ledger.csv") as f:
        rows = list(csv.DictReader(f))
    assert [row["job_id"] for row in rows] == [jid]


def test_sc8_commit_no_sha_con_repo_configurado_es_invalid_spec_sin_gasto(tmp_path, repo):
    r, _ = repo
    q = mkq(tmp_path, r)
    marker = tmp_path / "ran.txt"
    jid = q.submit(job("--record", str(marker), commit="main"))
    run_one(q)
    assert state_of(q, jid) == "failed"
    res = result(q, jid, "failed")
    assert res["reason"] == "invalid_spec" and res["eur"] == 0
    assert not marker.exists()
    ledger = q.root / "ledger.csv"
    assert not ledger.exists() or jid not in ledger.read_text()


def test_sin_repo_el_comportamiento_no_cambia(tmp_path):
    q = Queue(make_cfg(tmp_path / "q"))
    jid = q.submit(job(commit="main"))
    run_one(q)
    assert state_of(q, jid) == "done"


def test_sc9_las_claves_no_llegan_al_entorno_del_trabajo(tmp_path, monkeypatch):
    names = ["RUNPOD_API_KEY", "TS_AUTHKEY", "GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR",
             "GPUQ_WEEKLY_BUDGET_EUR"]
    for n in names:
        monkeypatch.setenv(n, "valor-secreto-" + n)
    q = Queue(make_cfg(tmp_path / "q"))
    code = ("import os, json; open(os.path.join(os.environ['GPUQ_OUTPUT_DIR'], 'env.json'), 'w')"
            ".write(json.dumps(dict(os.environ)))")
    jid = q.submit({"command": [sys.executable, "-c", code], "max_gpu_minutes": 100})
    assert run_one(q) == jid and state_of(q, jid) == "done"
    seen = json.loads((q.config.runs / jid / "out" / "env.json").read_text())
    assert [n for n in names if n in seen] == []
    assert not any("valor-secreto" in v for v in seen.values())
