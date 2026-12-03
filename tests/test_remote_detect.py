"""T-217: SC9–SC12. `remote_detect.sh` envía la detección como trabajo de la cola.

`ssh`/`rsync` falsos, un `padel` falso y un `Worker` real contra la cola local del «pod». Nada de red ni GPU.
Los fixtures `pod`, `sh`... vienen de test_gpuq_remote.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from gpuq_helpers import make_cfg, wait_for
from test_gpuq_autostop import Clock, FakeApi
from test_gpuq_remote import pod as pod_base  # noqa: F401  (fixture reutilizado)
from test_gpuq_remote import sh

from padel.gpuq import Queue, Worker
from padel.gpuq.autostop import AutoStop
from padel.gpuq.config import BudgetNotConfigured, sync_env_to_file
from padel.gpuq.runpod import RunPodClient

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "pipeline" / "remote_detect.sh"
BASHES = ["bash", *(["/bin/bash"] if Path("/bin/bash").exists() else [])]
VIDEO_TEXT = '{"frame": 0}\n{"frame": 1}\n'

FAKE_PADEL = """#!/bin/sh
d="$(dirname "$0")/ctl"
[ "$1" = detect ] || exit 2
if [ "$2" = "--help" ]; then [ ! -e "$d/nodetect" ]; exit; fi
echo "detectando $2"
while [ -e "$d/hold" ]; do sleep 0.05; done
if [ -e "$d/fail" ]; then echo "boom-detect" >&2; exit 1; fi
if [ -e "$d/noout" ]; then exit 0; fi
if [ -e "$d/empty" ]; then : > "$4"; exit 0; fi
cp "$2" "$4"
"""


@pytest.fixture
def pod(pod_base):  # noqa: F811
    return pod_base


class Env:
    pass


@pytest.fixture
def det(pod, tmp_path):
    """Todo lo de `remote_detect.sh`: padel falso, `gpuq` local, vídeo con espacio y comilla, `job.json`."""
    e = Env()
    e.pod, e.tmp = pod, tmp_path
    fake_dir = tmp_path / "fake bin"
    (fake_dir / "ctl").mkdir(parents=True)
    padel = fake_dir / "padel"
    padel.write_text(FAKE_PADEL)
    padel.chmod(0o755)
    e.ctl = fake_dir / "ctl"
    text = pod.env.read_text() + f'REMOTE_PADEL="{padel}"\n'
    pod.env.write_text(text)
    own = tmp_path / "pod dir" / "data" / "own"
    own.mkdir(parents=True)
    sync_env_to_file(pod.queue.root, {"GPUQ_OWN_DATA_DIR": str(own)})
    e.own = own
    e.flaky = tmp_path / "flaky"
    e.lost_ack = tmp_path / "lost_ack"
    e.bad_ack = tmp_path / "bad_ack"
    local = tmp_path / "gpuq local"
    local.write_text(f'#!/bin/sh\nif [ "$2" = status ] && [ -e {shlex.quote(str(e.flaky))} ]; then\n'
                     '  echo "gpuq: ERROR no se puede conectar" >&2; exit 3\nfi\n'
                     f'if [ "$2" = submit ] && [ -e {shlex.quote(str(e.lost_ack))} ]; then\n'
                     f'  {shlex.quote(sys.executable)} -m padel.gpuq "$@" >/dev/null; echo "gpuq: ERROR conexión cortada" >&2; exit 3\nfi\n'
                     f'if [ "$2" = submit ] && [ -e {shlex.quote(str(e.bad_ack))} ]; then\n'
                     f'  {shlex.quote(sys.executable)} -m padel.gpuq "$@" >/dev/null; echo "ok"; exit 0\nfi\n'
                     f'exec {shlex.quote(sys.executable)} -m padel.gpuq "$@"\n')
    local.chmod(0o755)
    e.local = local
    video = tmp_path / "mi partido's v.mp4"
    video.write_text(VIDEO_TEXT)
    e.video = video
    e.job_dir = tmp_path / "runs" / "job con espacio"
    e.job_dir.mkdir(parents=True)
    (e.job_dir / "job.json").write_text(json.dumps({"video": str(video), "stage": "pending"}))
    e.env = {**os.environ, "PADEL_REMOTE_ENV": str(pod.env), "LOCAL_GPUQ": str(local),
             "DETECT_POLL_S": "0.05"}
    e.stop = threading.Event()
    e.threads = []
    yield e
    e.stop.set()
    for t in e.threads:
        t.join(timeout=10)


def start_worker(e, queue=None):
    w = Worker(queue or e.pod.queue)

    def loop():
        while not e.stop.is_set():
            try:
                w.run_once()
            except BudgetNotConfigured:  # el hilo sigue
                time.sleep(0.05)
            time.sleep(0.02)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    e.threads.append(t)


def run_script(e, bash="bash", extra=None, timeout=120):
    env = {**e.env, **(extra or {})}
    return subprocess.run([bash, str(SCRIPT), str(e.job_dir)], capture_output=True, text=True, check=False,
                          env=env, timeout=timeout)


def job_json(e):
    return json.loads((e.job_dir / "job.json").read_text())


def all_jobs(e):
    return e.pod.queue.status()


# -- SC9 ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bash", BASHES)
def test_sc9_detect_va_por_la_cola_y_trae_detections(det, bash):
    start_worker(det)
    r = run_script(det, bash)
    assert r.returncode == 0, r.stderr
    jobs = all_jobs(det)
    assert [j.state for j in jobs] == ["done"]
    spec = json.loads((det.pod.queue.root / "done" / jobs[0].id / "job.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{40}", spec["commit"])
    # ninguna orden `detect` por SSH fuera de la cola, salvo la comprobación `--help`
    detects = [c["argv"][-1] for c in sh(det.pod, "ssh") if re.search(r"\bdetect\b", c["argv"][-1])]
    assert len(detects) == 1 and "--help" in detects[0]
    assert (det.job_dir / "detections.jsonl").read_text() == VIDEO_TEXT
    (up,) = list(det.own.iterdir())
    assert (up / det.video.name).read_text() == VIDEO_TEXT and (up / "upload.json").is_file()
    jj = job_json(det)
    assert jj["stage"] == "detected" and jj["gpuq_id"] == jobs[0].id
    assert jj["remote_video"].endswith(f"{up.name}/{det.video.name}") and int(jj["gpu_seconds"]) >= 0
    assert (det.job_dir / "detect.log").is_file() and "detectando" in (det.job_dir / "detect.log").read_text()
    assert not list(det.job_dir.glob(".detections*"))


# -- SC10 -----------------------------------------------------------------------------------------------
def test_sc10_el_trabajo_enviado_cuenta_como_actividad_en_pending_y_running(det, monkeypatch):
    for k in ("GPUQ_IDLE_STOP_MINUTES", "GPUQ_ACTIVITY_TTL_MINUTES"):
        monkeypatch.delenv(k, raising=False)
    (det.ctl / "hold").write_text("")
    p = subprocess.Popen(["bash", str(SCRIPT), str(det.job_dir)], env=det.env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    try:
        wait_for(lambda: [j for j in all_jobs(det) if j.state == "pending"], timeout=60)
        api = FakeApi()
        clock = Clock()
        a = AutoStop(det.pod.queue, RunPodClient("rpa_K12345678", "abc123", transport=api),
                     idle_s=30 * 60, now=clock, sleep=lambda s: None)
        clock.t += 5 * 3600
        assert a.tick() == "active" and api.posts == []
        start_worker(det)
        wait_for(lambda: [j for j in all_jobs(det) if j.state == "running"], timeout=60)
        clock.t += 5 * 3600
        assert a.tick() == "active" and api.posts == []
    finally:
        (det.ctl / "hold").unlink()
        _out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err


# -- SC11 -----------------------------------------------------------------------------------------------
def test_sc11_conexion_caida_sale_con_3_y_relanzar_reanuda_sin_subir_ni_enviar(det):
    start_worker(det)
    det.flaky.write_text("")
    r = run_script(det)
    assert r.returncode == 3, r.stderr
    jj = job_json(det)
    assert jj["gpuq_id"] and jj["remote_video"]
    det.flaky.unlink()
    r = run_script(det)
    assert r.returncode == 0, r.stderr
    assert len(all_jobs(det)) == 1
    uploads = [c for c in sh(det.pod, "rsync") if any("data/own" in a for a in c["argv"])]
    submits = [c for c in sh(det.pod, "ssh") if " submit " in c["argv"][-1]]
    assert len(uploads) == 1 and len(submits) == 1
    assert (det.job_dir / "detections.jsonl").read_text() == VIDEO_TEXT


def test_sc11_trabajo_fallido_sale_con_1_con_el_log_y_empieza_de_cero(det):
    start_worker(det)
    (det.ctl / "fail").write_text("")
    r = run_script(det)
    assert r.returncode == 1, r.stderr
    jj = job_json(det)
    assert jj["gpuq_id"] == "" and jj["remote_video"] == ""
    assert "boom-detect" in (det.job_dir / "detect.log").read_text()
    assert not (det.job_dir / "detections.jsonl").exists()
    (det.ctl / "fail").unlink()  # la siguiente vez empieza de cero y funciona
    assert run_script(det).returncode == 0
    assert len([j for j in all_jobs(det)]) == 2


def test_sc11_bloqueado_por_presupuesto_sale_con_1_con_el_motivo_sin_esperar(det):
    start_worker(det, Queue(make_cfg(det.pod.queue.root, daily_budget_eur=0.01)))
    r = run_script(det, timeout=60)
    assert r.returncode == 1, r.stderr
    (job,) = all_jobs(det)
    assert job.state == "pending" and job.reason
    assert job.reason in r.stderr and job_json(det)["gpuq_id"] == job.id  # sigue en la cola: reanudable


def test_sc11_salida_vacia_sale_con_1_y_sin_detections(det):
    start_worker(det)
    (det.ctl / "empty").write_text("")
    r = run_script(det)
    assert r.returncode == 1, r.stderr
    assert not (det.job_dir / "detections.jsonl").exists()
    assert "vacío" in r.stderr


# -- SC12 -----------------------------------------------------------------------------------------------
def test_sc12_dry_run_no_toca_ssh_ni_rsync_ni_job_json(det):
    before = (det.job_dir / "job.json").read_bytes()
    r = run_script(det, extra={"DRY_RUN": "1"})
    assert r.returncode == 0, r.stderr
    assert sh(det.pod, "ssh") == [] and sh(det.pod, "rsync") == []
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("DRY:")]
    assert len(lines) == 3 and "push" in lines[0] and "submit" in lines[1] and "fetch" in lines[2]
    assert (det.job_dir / "job.json").read_bytes() == before


@pytest.mark.parametrize("bash", BASHES)
def test_sc12_dry_run_con_bash_del_sistema(det, bash):
    r = run_script(det, bash, extra={"DRY_RUN": "1"})
    assert r.returncode == 0, r.stderr


def test_sc12_sin_padel_detect_sale_con_3_sin_subir_nada(det):
    (det.ctl / "nodetect").write_text("")
    r = run_script(det)
    assert r.returncode == 3 and "padel detect" in r.stderr
    assert sh(det.pod, "rsync") == [] and len(sh(det.pod, "ssh")) == 1
    assert list(det.own.iterdir()) == []


def test_sc11_salida_antigua_en_el_job_dir_no_se_acepta_como_nueva(det):
    start_worker(det)
    stale = det.job_dir / "gpuq" / "out"
    stale.mkdir(parents=True)
    (stale / "detections.jsonl").write_text("VIEJO\n")
    (det.ctl / "noout").write_text("")  # el trabajo acaba `done` sin escribir salida
    r = run_script(det)
    assert r.returncode == 1, r.stderr
    assert not (det.job_dir / "detections.jsonl").exists()
    assert (stale / "detections.jsonl").read_text() == "VIEJO\n"  # no se borra nada ajeno


def _aviso_duplicado(err):
    low = err.lower()
    return "puede haber quedado en la cola" in low and "gpuq remote status" in low and "cancel" in low


def test_sc11_submit_aceptado_y_cliente_sale_con_3_avisa_del_duplicado_y_no_guarda_id(det):
    det.lost_ack.write_text("")
    r = run_script(det)
    assert r.returncode == 3, r.stderr
    assert len(all_jobs(det)) == 1  # el pod sí lo aceptó
    assert _aviso_duplicado(r.stderr), r.stderr
    assert not job_json(det).get("gpuq_id")


def test_sc11_respuesta_inesperada_de_la_cola_avisa_del_duplicado_y_no_guarda_id(det):
    det.bad_ack.write_text("")
    r = run_script(det)
    assert r.returncode == 1, r.stderr
    assert len(all_jobs(det)) == 1
    assert _aviso_duplicado(r.stderr), r.stderr
    assert not job_json(det).get("gpuq_id")
