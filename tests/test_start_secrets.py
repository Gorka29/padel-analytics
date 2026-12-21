"""T-218 (a), SC1-SC5: `docker/runpod_start.sh` no deja `RUNPOD_API_KEY` ni `TS_AUTHKEY` en el `environ` de ningún
proceso que arranca (el trabajo de la cola lee `/proc/<pid>/environ` de todos los de su usuario).

Se ejecuta una copia del script real con las rutas del contenedor sustituidas por `tmp_path`, `service`,
`tailscaled`, `tailscale`, `mlflow` y `sleep` falsos y el `gpuq` real. Un trabajo ya encolado espera a que todo esté
arrancado y vuelca `environ` de cada proceso de su usuario que lleve el directorio de la prueba (Linux).
En Mac (sin `/proc`) la comprobación equivalente la hacen los volcados de entorno de los falsos y de `gpuq`; esa
afirmación se hace también en Linux.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from gpuq_helpers import make_cfg, wait_for

from padel.gpuq import Queue

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "docker" / "runpod_start.sh"
RUNPOD_S = "rpa_SENTINEL_RUNPOD_KEY_0001"
TS_S = "tskey-auth-SENTINEL_TS_0002"
SENTINELS = (RUNPOD_S, TS_S)
WAIT_S = 120.0  # tope de la espera del trabajo y de la prueba: >= 10x lo medido (unos segundos)
IS_LINUX = Path("/proc/self/environ").exists()

PARSE = r'''
def parse_cmdline(raw):
    # /proc/PID/cmdline termina en NUL: sin quitarlo, argv acaba en "" y " ".join(argv) en un espacio
    return raw.decode("utf-8", "replace").rstrip("\0").split("\0")
'''

PROBE = r'''
import json, os, sys, time
from pathlib import Path
''' + PARSE + r'''

out = Path(os.environ["GPUQ_OUTPUT_DIR"])
dump = Path(os.environ["T218_DUMP"])
needle = os.environ["T218_NEEDLE"]
root = Path(os.environ["GPUQ_JOB_DIR"]).parent.parent
(out / "pid").write_text(f"{os.getpid()} {os.getpgid(0)}")
need = [root / "autostop.json", dump / "tailscaled.env", dump / "mlflow.env",
        dump / "gpuq-worker.env", dump / "gpuq-autostop.env"]
deadline = time.monotonic() + float(os.environ["T218_WAIT"])
while not all(p.exists() for p in need):
    if time.monotonic() > deadline:
        sys.exit(3)
    time.sleep(0.05)
time.sleep(0.3)  # los falsos hacen `exec` justo después de volcar su entorno
procs = []
proc = Path("/proc")
if (proc / "self" / "environ").exists():
    def ppid(pid):
        txt = (proc / str(pid) / "stat").read_text()
        return int(txt[txt.rindex(")") + 2:].split()[1])
    chain, p = [], os.getpid()
    while p > 1:
        chain.append(p)
        try:
            p = ppid(p)
        except (OSError, ValueError):
            break
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = parse_cmdline((d / "cmdline").read_bytes())
            environ = (d / "environ").read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue  # de otro usuario, o ya terminado
        if needle in " ".join(argv) or needle in "\0".join(environ):
            procs.append({"pid": int(d.name), "argv": argv, "environ": environ})
    (out / "sweep.json").write_text(json.dumps({"procs": procs, "chain": chain}))
else:
    (out / "sweep.json").write_text(json.dumps({"procs": None, "chain": []}))
'''


@dataclass
class Result:
    rc: int | None
    stdout: str
    stderr: str
    base: Path
    pod: Path
    dumps: dict[str, str] = field(default_factory=dict)
    sweep: dict | None = None
    root_pid: int = 0
    job_id: str = ""
    job_state: str | None = None
    autostop: dict = field(default_factory=dict)
    tailscale_args: str = ""
    body_runs: int = 0


def make_script(base: Path, text: str) -> Path:
    """Copia con `/root/`, `/var/log/`, `/etc/ssh` y `/workspace` dentro de `base`; cada sustitución comprobada."""
    for old in ("/root/", "/var/log/", "/etc/ssh", "/workspace"):
        assert old in text, old
    text = text.replace("/root/", f"{base}/root/").replace("/var/log/", f"{base}/log/")
    text = text.replace("/etc/ssh", f"{base}/etc/ssh").replace("/workspace", f"{base}/workspace")
    for old in ("/root/", "/var/log/", "/etc/ssh", "/workspace"):
        assert not re.search(rf"(?<!{re.escape(str(base))}){re.escape(old)}", text), f"queda {old} fuera de tmp_path"
    path = base / "runpod_start_test.sh"
    path.write_text(text, encoding="utf-8")
    return path


def make_fakes(base: Path) -> tuple[Path, Path]:
    bindir, dump = base / "bin", base / "dumps"
    bindir.mkdir()
    dump.mkdir()
    py = sys.executable

    def fake(name: str, body: str) -> None:
        f = bindir / name
        f.write_text("#!/bin/sh\n" + body)
        f.chmod(0o755)

    fake("service", f'echo x >> "{dump}/service.count"\nexit 0\n')
    fake("tailscale", f'printf \'%s\\n\' "$@" > "{dump}/tailscale.args"\nexit 0\n')
    for name in ("tailscaled", "mlflow"):  # quedan vivos
        fake(name, f'env > "{dump}/{name}.env"\n'
                   f'exec "{py}" -c "import time; time.sleep(600)" {name}\n')
    fake("sleep", 'case "$1" in 1|2) exec /bin/sleep 0.05;; *) exec /bin/sleep 5;; esac\n')
    fake("gpuq", f'case "$1" in worker|autostop) env > "{dump}/gpuq-$1.env";; esac\n'
                 f'exec "{py}" -m padel.gpuq "$@"\n')
    return bindir, dump


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def run_start(tmp: Path, script_text: str, *, with_ts: bool = True, with_job: bool = True) -> Result:
    base = tmp / "t"  # sin espacios: el volcado de Linux busca este directorio en argv y environ
    base.mkdir()
    (base / "log").mkdir()
    (base / "etc" / "ssh").mkdir(parents=True)  # /etc/ssh falso y vacío, como la imagen de T-256 (sin claves)
    script = make_script(base, script_text)
    bindir, dump = make_fakes(base)
    pod = base / "pod"
    q = Queue(make_cfg(pod / "queue"))
    jid = ""
    if with_job:
        probe = base / "probe.py"
        probe.write_text(PROBE, encoding="utf-8")
        jid = q.submit({"command": [sys.executable, str(probe)], "max_gpu_minutes": 100,
                        "env": {"T218_DUMP": str(dump), "T218_NEEDLE": str(base), "T218_WAIT": str(WAIT_S)}})
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "HOME": str(base), "REMOTE_DIR": str(pod),
        "RUNPOD_API_KEY": RUNPOD_S, "RUNPOD_POD_ID": "INVALIDO!", "SSH_PUBLIC_KEY": "ssh-ed25519 AAAAtest t218",
        "GPUQ_EUR_PER_GPU_HOUR": "0.6", "GPUQ_DAILY_BUDGET_EUR": "4", "GPUQ_TOTAL_BUDGET_EUR": "1000",
        "TS_HOSTNAME": "padel-test",
    }
    if with_ts:
        env["TS_AUTHKEY"] = TS_S
    out_f, err_f = (base / "stdout.txt").open("wb"), (base / "stderr.txt").open("wb")
    proc = subprocess.Popen(["bash", str(script)], env=env, stdout=out_f, stderr=err_f, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    job_pgid = 0
    rc = None
    try:
        if with_job:
            done, failed = pod / "queue" / "done" / jid, pod / "queue" / "failed" / jid
            wait_for(lambda: done.exists() or failed.exists(), timeout=WAIT_S + 30, step=0.1)
            pidf = pod / "queue" / "runs" / jid / "out" / "pid"
            if pidf.exists():
                job_pgid = int(pidf.read_text().split()[1])
        else:
            try:
                rc = proc.wait(timeout=WAIT_S)
            except subprocess.TimeoutExpired:
                rc = None
    finally:
        _kill_group(proc.pid)
        if job_pgid:
            _kill_group(job_pgid)
        proc.wait()
        out_f.close()
        err_f.close()
        assert wait_for(lambda: not _group_alive(proc.pid), timeout=20), "quedan procesos del arranque"
        if job_pgid:
            assert wait_for(lambda: not _group_alive(job_pgid), timeout=20), "queda el grupo del trabajo"
    res = Result(rc=rc, stdout=(base / "stdout.txt").read_text(errors="replace"),
                 stderr=(base / "stderr.txt").read_text(errors="replace"), base=base, pod=pod,
                 root_pid=proc.pid, job_id=jid)
    res.dumps = {p.name: p.read_text(errors="replace") for p in dump.glob("*.env")}
    ta = dump / "tailscale.args"
    res.tailscale_args = ta.read_text() if ta.exists() else ""
    cnt = dump / "service.count"  # `service ssh start` corre síncrono, una vez por ejecución del cuerpo
    res.body_runs = len(cnt.read_text().split()) if cnt.exists() else 0
    if with_job:
        res.job_state = next((s for s in ("done", "failed") if (pod / "queue" / s / jid).exists()), None)
        sw = pod / "queue" / "runs" / jid / "out" / "sweep.json"
        res.sweep = json.loads(sw.read_text()) if sw.exists() else None
    a = pod / "queue" / "autostop.json"
    res.autostop = json.loads(a.read_text()) if a.exists() else {}
    return res


def leaks(res: Result) -> list[str]:
    """Procesos cuyo `environ` lleva un centinela: los volcados de los falsos/`gpuq` (las dos plataformas) y el barrido."""
    found = [name for name, txt in res.dumps.items() if any(s in txt for s in SENTINELS)]
    if res.sweep and res.sweep["procs"]:
        for p in res.sweep["procs"]:
            if any(s in "\0".join(p["environ"]) for s in SENTINELS):
                found.append(f"pid {p['pid']}: {' '.join(p['argv'])[:80]}")
    return found


@pytest.fixture(scope="module")
def full(tmp_path_factory) -> Result:
    return run_start(tmp_path_factory.mktemp("start"), SCRIPT.read_text(encoding="utf-8"))


def test_sc2_arranque_completo_sin_centinelas_en_ningun_entorno(full):
    assert full.job_state == "done", full.sweep
    assert sorted(full.dumps) == ["gpuq-autostop.env", "gpuq-worker.env", "mlflow.env", "tailscaled.env"]
    assert all("PATH=" in t for t in full.dumps.values())  # los volcados no están vacíos
    assert leaks(full) == []
    assert f"--authkey={TS_S}" in full.tailscale_args  # tailscale up sí recibió el valor
    assert "RUNPOD_POD_ID inválido" in full.autostop.get("disabled", "")  # la clave llegó a autostop


def test_sc5_ningun_centinela_en_salidas_logs_ni_cola(full):
    seen = [full.stdout, full.stderr]
    for p in [*full.pod.rglob("*"), *(full.base / "log").rglob("*")]:
        if p.is_file():
            seen.append(p.read_text(errors="replace"))
    assert len(seen) > 6
    assert not any(s in txt for txt in seen for s in SENTINELS)


def test_t226_sc5_la_clave_privada_de_host_se_guarda_y_no_sale_en_salidas_ni_logs(full):
    names = ("ssh_host_ecdsa_key", "ssh_host_ed25519_key", "ssh_host_rsa_key")
    saved_dir = full.pod / "ssh_host_keys"
    assert sorted(p.name for p in saved_dir.iterdir()) == sorted(names)  # primer arranque: se generaron y guardaron
    body = []
    for n in names:
        priv = full.base / "etc" / "ssh" / n
        assert priv.read_bytes() == (saved_dir / n).read_bytes() and (priv.stat().st_mode & 0o777) == 0o600
        body += [ln for ln in priv.read_text().splitlines() if ln and not ln.startswith("-----")]
    assert body
    seen = [full.stdout, full.stderr]
    for p in [*full.pod.rglob("*"), *(full.base / "log").rglob("*")]:
        if p.is_file() and p.parent != saved_dir:
            seen.append(p.read_text(errors="replace"))
    assert not any("+---[" in txt for txt in seen)
    assert not any(ln in txt for txt in seen for ln in body)


def test_sc1_linux_barrido_de_proc_ve_los_cinco_procesos_sin_centinelas(full):
    if IS_LINUX:
        assert full.sweep and full.sweep["procs"], "el barrido de /proc no devolvió nada"
        procs = full.sweep["procs"]

        def find(pred):
            return [p for p in procs if pred(" ".join(p["argv"]))]

        wanted = {
            "worker": find(lambda a: " -m padel.gpuq worker" in a),
            "autostop": find(lambda a: " -m padel.gpuq autostop" in a),
            "tailscaled": find(lambda a: a.endswith("tailscaled")),
            "mlflow": find(lambda a: a.endswith("mlflow")),
            "bash raíz": [p for p in procs if p["pid"] == full.root_pid],
        }
        assert all(wanted.values()), {k: len(v) for k, v in wanted.items()}
        assert full.root_pid in full.sweep["chain"]  # la cadena de padres del trabajo llega al bash raíz
        assert leaks(full) == []
    else:
        # Mac: sin /proc, el barrido no existe y se afirma que no existe (nada de un `return` que cuente como verde);
        # las mismas cuatro comprobaciones por volcados están en test_sc2.
        assert full.sweep == {"procs": None, "chain": []}
        assert len(full.dumps) == 4 and leaks(full) == []


def test_parseo_de_cmdline_sin_argumento_vacio_final_en_las_dos_plataformas():
    ns: dict = {}
    exec(PARSE, ns)  # noqa: S102 (constante de este fichero); el mismo código que corre la sonda
    raw = b"/usr/bin/python3\0-c\0import time\0tailscaled\0"  # así lo entrega /proc/PID/cmdline
    argv = ns["parse_cmdline"](raw)
    assert argv == ["/usr/bin/python3", "-c", "import time", "tailscaled"]
    assert " ".join(argv).endswith("tailscaled")
    assert ns["parse_cmdline"](b"bash\0/x/s.sh\0") == ["bash", "/x/s.sh"]
    assert ns["parse_cmdline"](b"") == [""]


def test_sc3_el_detector_ve_los_centinelas_si_el_script_no_quita_las_variables(tmp_path):
    text = SCRIPT.read_text(encoding="utf-8")
    assert "exec env -u RUNPOD_API_KEY -u TS_AUTHKEY bash" in text
    mutated = text.replace("exec env -u RUNPOD_API_KEY -u TS_AUTHKEY bash", "exec bash")
    res = run_start(tmp_path, mutated)
    assert res.job_state == "done"
    assert len(leaks(res)) >= 1, "el detector no detecta nada: el test no prueba lo que dice"


def test_sc5_sin_ts_authkey_falla_con_mensaje_y_sin_bucle(tmp_path):
    res = run_start(tmp_path, SCRIPT.read_text(encoding="utf-8"), with_ts=False, with_job=False)
    assert res.rc is not None and res.rc != 0
    assert "falta TS_AUTHKEY" in res.stderr
    assert res.body_runs == 1  # una sola ejecución del cuerpo: el re-exec no se repite
    assert not any(s in res.stderr + res.stdout for s in SENTINELS)

