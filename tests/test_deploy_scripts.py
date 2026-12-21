"""T-214: SC19–SC22, scripts de despliegue del pod, imagen y workflow (pruebas de texto: no hay pod)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
START = ROOT / "docker" / "runpod_start.sh"
DOCKERFILE = ROOT / "docker" / "Dockerfile.gpu"
EXAMPLE = ROOT / "configs" / "remote.env.example"
WORKFLOW = ROOT / ".github" / "workflows" / "gpu-image.yml"
SHELL_SCRIPTS = [START, *sorted((ROOT / "scripts" / "pipeline").glob("*.sh"))]
SCANNED = [*sorted((ROOT / "docker").glob("*")), *sorted((ROOT / "scripts" / "pipeline").glob("*")),
           EXAMPLE, WORKFLOW, ROOT / ".dockerignore"]
SECRET_PATTERNS = [r"tskey-", r"rpa_", r"ghp_", r"github_pat_", r"AKIA", r"-----BEGIN .*PRIVATE KEY"]
NEW_VARS = ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
            "GPUQ_TOTAL_BUDGET_EUR", "GPUQ_IDLE_STOP_MINUTES", "RUNPOD_API_KEY", "RUNPOD_POD_ID", "REMOTE_GPUQ")


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_sc19_bash_n(script):
    r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_sc19_ningun_secreto_en_los_ficheros_de_despliegue():
    hits = []
    for f in SCANNED:
        if not f.is_file():
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        hits += [f"{f.name}: {p}" for p in SECRET_PATTERNS if re.search(p, text)]
    assert hits == []


def _example_vars() -> dict[str, str]:
    from padel.gpuq.remote import parse_env_file  # el parser real, el mismo que usa `gpuq remote`
    return parse_env_file(EXAMPLE)


def test_sc19_variables_nuevas_del_ejemplo_van_sin_valor():
    env = _example_vars()
    assert all(k in env for k in NEW_VARS)
    assert [k for k in NEW_VARS if env[k] != ""] == []


def test_sc20_ejemplo_coherente_con_gpuq():
    text = EXAMPLE.read_text()
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_IDLE_STOP_MINUTES",
              "RUNPOD_API_KEY"):
        assert k in _example_vars()
    assert "USD" not in text
    assert "4 EUR/día" in text


def _triggers(text: str) -> list[str]:
    lines = text.splitlines()
    i = lines.index("on:")
    out = []
    for ln in lines[i + 1:]:
        if ln and not ln.startswith(" "):
            break
        if ln.strip() and not ln.strip().startswith("#"):
            out.append(ln.strip().rstrip(":"))
    return out


def test_sc21_workflow_solo_manual_y_solo_github_token():
    text = WORKFLOW.read_text()
    assert _triggers(text) == ["workflow_dispatch"]
    assert set(re.findall(r"secrets\.(\w+)", text)) == {"GITHUB_TOKEN"}
    assert re.search(r"^permissions:\n  contents: read\n  packages: write$", text, re.MULTILINE)
    assert "docker/Dockerfile.gpu" in text and "ghcr.io" in text


def test_sc21_dockerfile_instala_gpuq_sin_secretos():
    text = DOCKERFILE.read_text()
    assert "gpuq --help" in text
    decl = [ln for ln in text.splitlines() if re.match(r"\s*(ARG|ENV)\b", ln)]
    assert [ln for ln in decl if re.search(r"KEY|TOKEN|SECRET|PASSWORD|AUTH", ln, re.IGNORECASE)] == []
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    for pat in ("configs/remote.env", ".env*", ".git", ".venv", "runs/", "datasets/", "*.mp4"):
        assert pat in ignore or pat.replace("*", "") in ignore, pat


# -- T-285 SC14: la imagen comprueba sus importaciones al construir ----------------------------------------------
def _instructions(text: str) -> list[str]:
    """Instrucciones del Dockerfile: une las líneas que acaban en `\\` y descarta comentarios y blancos."""
    out: list[str] = []
    cur = ""
    for raw in text.splitlines():
        ln = raw.strip()
        if not cur and (not ln or ln.startswith("#")):
            continue
        if ln.endswith("\\"):
            cur += ln[:-1].strip() + " "
            continue
        out.append((cur + ln).strip())
        cur = ""
    if cur:
        out.append(cur.strip())
    return out


def _check_import_run(ins: list[str]) -> None:
    """AssertionError si no hay un `RUN` de importación de cv2, torch y mlflow, posterior a todo `pip install`
    y que rompa la construcción si falla (sin `||`, `; true`, `set +e`; sin exigir CUDA)."""
    pips = [i for i, s in enumerate(ins) if "pip install" in s]
    assert pips, "el Dockerfile ya no instala nada"
    runs = [i for i, s in enumerate(ins)
            if s.startswith("RUN ") and re.search(r"\bimport\b", s)
            and all(re.search(rf"\b{m}\b", s) for m in ("cv2", "torch", "mlflow"))]
    assert runs, "falta el RUN que importa cv2, torch y mlflow"
    i = runs[0]
    assert i > max(pips), "el RUN de importación debe ir después de todo pip install"
    for bad in ("||", "; true", "set +e", "is_available"):
        assert bad not in ins[i], bad


def _mutations(ins: list[str]) -> dict[str, list[str]]:
    i = next(k for k, s in enumerate(ins) if s.startswith("RUN ") and "import cv2" in s)
    trt = next(k for k, s in enumerate(ins) if "tensorrt" in s)

    def with_run(new: str) -> list[str]:
        return [*ins[:i], new, *ins[i + 1:]]

    moved = [s for k, s in enumerate(ins) if k != i]
    moved.insert(trt, ins[i])
    return {
        "antes_de_tensorrt": moved,
        "con_or_true": with_run(ins[i] + " || true"),
        "con_or_echo": with_run(ins[i] + " || echo x"),
        "sin_mlflow": with_run(ins[i].replace("mlflow", "yaml")),
        "fusionado_con_pip": [*ins[:trt], ins[trt] + " && " + ins[i].removeprefix("RUN "),
                              *[s for k, s in enumerate(ins) if k > trt and k != i]],
        "con_cuda": with_run(ins[i] + "; python -c 'import torch; torch.cuda.is_available()'"),
    }


def test_sc14_dockerfile_importa_cv2_torch_y_mlflow_tras_los_pip_install():
    ins = _instructions(DOCKERFILE.read_text())
    _check_import_run(ins)  # el real pasa
    assert any(s.startswith("RUN pip install tensorrt") and "|| echo" in s for s in ins)  # fuera del criterio
    assert any("gpuq --help" in s for s in ins)


def test_sc14_las_variantes_mutadas_no_pasan():
    ins = _instructions(DOCKERFILE.read_text())
    for name, mutated in _mutations(ins).items():
        try:
            _check_import_run(mutated)
        except AssertionError:
            continue
        pytest.fail(f"la variante «{name}» pasa la comprobación")


def test_sc12_arranque_y_ejemplo_nombran_el_tope_total():
    text = START.read_text()
    head = text[:text.index("set -euo pipefail")]
    assert "GPUQ_TOTAL_BUDGET_EUR" in head
    loop = text[text.index("worker_supervisor()"):text.index("worker_supervisor &")]
    assert "GPUQ_TOTAL_BUDGET_EUR" in loop and "presupuesto sin configurar" in loop and "ledger.csv" in loop
    assert not re.search(r"GPUQ_TOTAL_BUDGET_EUR(:-|=)", text)
    assert _example_vars()["GPUQ_TOTAL_BUDGET_EUR"] == ""
    assert "sin reinicio" in EXAMPLE.read_text()


def test_sc22_orden_de_arranque_y_supervisor_del_worker():
    text = START.read_text()
    ts_up = text.index("tailscale up")
    unset = text.index("unset TS_AUTHKEY")
    worker = text.index("gpuq worker")
    assert ts_up < unset < worker
    assert text.index("service ssh start") < ts_up
    assert text.index("gpuq retention") < worker  # barrido inicial antes de reclamar nada
    loop = text[text.index("worker_supervisor()"):text.index("worker_supervisor &")]
    assert "-eq 2" in loop and "presupuesto sin configurar" in loop
    assert "sleep 60" in loop and "sleep 10" in loop
    assert "grep -qxF" in text  # authorized_keys idempotente
    assert "gpuq autostop" in text
    # las órdenes por SSH no heredan el entorno: se persiste antes de barrer y de reclamar (H1)
    assert text.index("gpuq config-sync") < text.index("gpuq retention") < worker
    # sin valores por defecto de presupuesto en el script
    assert not re.search(r"GPUQ_(EUR_PER_GPU_HOUR|DAILY_BUDGET_EUR)(:-|=)", text)


def test_m1_autostop_con_supervisor_con_pausa():
    text = START.read_text()
    assert "autostop_supervisor()" in text and "autostop_supervisor &" in text
    loop = text[text.index("autostop_supervisor()"):text.index("autostop_supervisor &")]
    assert "gpuq autostop" in loop and "sleep" in loop


# -- T-220: clave de despliegue (SC13, SC14) -----------------------------------------------------------
import os
import stat

KEY_TEXT = "-----BEGIN-FAKE-----\nSECRETO-DE-PRUEBA-123\n"


def _function_text() -> str:
    m = re.search(r"^setup_deploy_key\(\) \{\n.*?^\}\n", START.read_text(), re.MULTILINE | re.DOTALL)
    assert m, "falta setup_deploy_key en runpod_start.sh"
    return m.group(0)


def _run_setup(src, ssh_dir, repo):
    script = (f"set -euo pipefail\n{_function_text()}\n"
              'setup_deploy_key "$1" "$2" "$3" || echo "AVISO-FALLO rc=$?"\necho FIN\n')
    return subprocess.run(["bash", "-c", script, "x", str(src), str(ssh_dir), str(repo)],
                          capture_output=True, text=True, check=False)


def _git_repo(path):
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def _ssh_command(repo) -> str:
    return subprocess.run(["git", "-C", str(repo), "config", "core.sshCommand"], capture_output=True,
                          text=True, check=True).stdout.strip()


def _mode(p) -> int:
    return stat.S_IMODE(os.stat(p).st_mode)


def test_sc13_copia_la_clave_con_modo_600_y_configura_el_repo(tmp_path):
    vol = tmp_path / "vol"
    vol.mkdir()
    src = vol / "deploy_key"
    src.write_text(KEY_TEXT)
    src.chmod(0o666)
    ssh_dir, repo = tmp_path / "ssh", _git_repo(tmp_path / "repo")
    for _ in range(2):  # idempotente
        r = _run_setup(src, ssh_dir, repo)
        assert r.returncode == 0 and "FIN" in r.stdout and "AVISO-FALLO" not in r.stdout
        copy = ssh_dir / "padel_deploy_key"
        assert copy.read_text() == KEY_TEXT and _mode(copy) == 0o600 and _mode(ssh_dir) == 0o700
        assert _mode(src) == 0o666 and src.read_text() == KEY_TEXT  # origen intacto
        cmd = _ssh_command(repo)
        assert str(copy) in cmd and "IdentitiesOnly=yes" in cmd and "BatchMode=yes" in cmd
        assert f"UserKnownHostsFile='{vol}/known_hosts'" in cmd and "accept-new" in cmd
        assert "SECRETO-DE-PRUEBA" not in r.stdout + r.stderr
    src.write_text(KEY_TEXT + "NUEVA\n")  # rotación: la nueva sustituye a la vieja
    assert _run_setup(src, ssh_dir, repo).returncode == 0
    assert (ssh_dir / "padel_deploy_key").read_text().endswith("NUEVA\n")
    assert _mode(ssh_dir / "padel_deploy_key") == 0o600


def test_sc14_sin_clave_no_toca_nada(tmp_path):
    repo = _git_repo(tmp_path / "repo")
    r = _run_setup(tmp_path / "no_existe", tmp_path / "ssh", repo)
    assert r.returncode == 0 and "FIN" in r.stdout and "AVISO-FALLO" not in r.stdout
    assert not (tmp_path / "ssh").exists()
    assert subprocess.run(["git", "-C", str(repo), "config", "core.sshCommand"], capture_output=True,
                          check=False).returncode == 1


def test_sc14_sin_repo_copia_y_avisa(tmp_path):
    src = tmp_path / "deploy_key"
    src.write_text(KEY_TEXT)
    r = _run_setup(src, tmp_path / "ssh", tmp_path / "sin_clon")
    assert r.returncode == 0 and "FIN" in r.stdout and "AVISO-FALLO" not in r.stdout
    assert (tmp_path / "ssh" / "padel_deploy_key").read_text() == KEY_TEXT
    assert "clon" in r.stdout + r.stderr
    assert "SECRETO-DE-PRUEBA" not in r.stdout + r.stderr


def test_sc14_repo_corrupto_y_ssh_dir_no_creable_avisan_sin_abortar(tmp_path):
    src = tmp_path / "deploy_key"
    src.write_text(KEY_TEXT)
    bad = tmp_path / "bad"
    (bad / ".git").mkdir(parents=True)
    (bad / ".git" / "config").write_text("[core\nbasura")
    r = _run_setup(src, tmp_path / "ssh", bad)
    assert "AVISO-FALLO" in r.stdout and "FIN" in r.stdout
    blocker = tmp_path / "fichero"
    blocker.write_text("x")
    r = _run_setup(src, blocker / "ssh", _git_repo(tmp_path / "repo2"))
    assert "AVISO-FALLO" in r.stdout and "FIN" in r.stdout
    assert "SECRETO-DE-PRUEBA" not in r.stdout + r.stderr


def test_sc14_la_llamada_del_script_no_aborta_y_va_antes_del_worker():
    text = START.read_text()
    call = re.search(r'^setup_deploy_key "[^"]+" "[^"]+" "[^"]+" \|\| echo ', text, re.MULTILINE)
    assert call, "la llamada debe llevar `|| echo` para no abortar bajo set -e"
    assert "/deploy_key" in call.group(0)
    assert text.index('export GPUQ_REPO=') < call.start() < text.index("gpuq retention") < text.index("gpuq worker")


# -- T-220: runbook (SC17) ----------------------------------------------------------------------------
def test_sc17_runbook_sin_url_v1_y_con_todos_los_puntos():
    runbook = ROOT / "docs" / "architecture" / "GPU_EXECUTION.md"
    text = runbook.read_text()
    for f in [runbook, *(ROOT / "src").rglob("*.py")]:
        assert "rest.runpod.io" not in f.read_text(), f
    for needle in ("api.runpod.io/v2/pods/{id}/action", "brew install rsync", "Tailscale conectada",
                   "Python ≥ 3.11", "read:packages", "30 GB", "50 GB", "MooseFS", "sin puertos expuestos",
                   "REMOTE_GPUQ=/opt/conda/bin/gpuq", "core.sshCommand", "`commit`", "no admite\n   `name`",
                   "locked", "reintenta hasta confirmar", "ADR-016"):
        assert needle in text, needle
    assert "pendiente de comprobar en T-162" not in text and "disco local) montado" not in text
    assert "queda `stopped` con `gpu.lock`\n  retenido (el worker no reclama y el pod sigue cobrando)" not in text


# -- T-218: runbook paso 3 (SC13) y límites documentados (SC15) --------------------------------------------
def _runbook() -> str:
    return (ROOT / "docs" / "architecture" / "GPU_EXECUTION.md").read_text()


def _paso3(text: str) -> str:
    return text[text.index("3. **Repositorio en el pod.**"):text.index("4. **Prueba de humo (T-162).**")]


def test_sc13_paso3_copia_la_clave_antes_del_git_clone():
    paso = _paso3(_runbook())
    assert paso.count("install -m 600") == 1
    assert paso.index("install -m 600") < paso.index("git clone")
    assert "install -d -m 700 /root/.ssh" in paso and "(antes, copia" not in paso


def test_sc13_el_test_de_orden_detecta_el_texto_anterior():
    antiguo = ("3. **Repositorio en el pod.** clona con\n   `git clone -c x`\n   (antes, copia la clave a "
               "`/root/.ssh/padel_deploy_key` con modo 600)\n4. **Prueba de humo (T-162).**")
    paso = _paso3(antiguo)
    assert "install -m 600" not in paso  # el test de orden falla con el texto de antes de T-218


def test_sc15_limites_documentados_con_quien_lee_y_la_orden_de_t162():
    text = _runbook()
    for needle in ("ptrace", "/proc/<pid>/mem", "PID 1", "`docker exec`", "tailscale up --authkey",
                   "`printf`", "root",
                   "tr '\\0' '\\n' </proc/1/environ | cut -d= -f1 | grep -xE 'RUNPOD_API_KEY|TS_AUTHKEY'"):
        assert needle in text, needle
    assert "no usa `--safe-links`" not in text and "van por tag" not in text
    assert "`fetch` con `--safe-links`" in text


# -- T-226: huella SSH estable (SC1-SC4) ---------------------------------------------------------------
KEY_FILES = ("ssh_host_ecdsa_key", "ssh_host_ed25519_key", "ssh_host_rsa_key")
KEY_KINDS = ("ecdsa", "ed25519", "rsa")


def _host_function() -> str:
    """Las tres funciones de claves de host de runpod_start.sh (T-226 y T-256)."""
    out = []
    for name in ("gen_host_keys", "setup_host_keys", "ensure_host_keys"):
        m = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", START.read_text(), re.MULTILINE | re.DOTALL)
        assert m, f"falta {name} en runpod_start.sh"
        out.append(m.group(0))
    return "\n".join(out)


HOST_SCRIPT = ('setup_host_keys "$1" "$2" || echo "AVISO-FALLO rc=$?"\n'
               'ensure_host_keys "$2" || echo "AVISO-ENSURE rc=$?"\necho FIN\n')


def _assert_no_key_leak(r, *dirs) -> None:
    """SC5 de T-256: ninguna línea del cuerpo de una privada de `dirs` sale por stdout/stderr, ni randomart."""
    out = r.stdout + r.stderr
    assert "+---[" not in out and "BEGIN OPENSSH PRIVATE KEY" not in out
    for d in dirs:
        if not Path(d).is_dir():
            continue
        for p in Path(d).rglob("ssh_host_*_key"):
            if p.is_file():
                for ln in p.read_text(errors="replace").splitlines():
                    assert len(ln) < 40 or ln.startswith("-----") or ln not in out, "fuga del cuerpo de una privada"


def _run_host(saved, etc, fakebin=None):
    script = f"set -euo pipefail\n{_host_function()}\n{HOST_SCRIPT}"
    env = os.environ if fakebin is None else {**os.environ, "PATH": f"{fakebin}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run(["bash", "-c", script, "x", str(saved), str(etc)], capture_output=True, text=True,
                       check=False, env=env)
    _assert_no_key_leak(r, saved, etc)  # SC5: vale para todos los escenarios que pasan por aquí
    return r


def _gen_keys(d: Path, comment: str | None = None) -> dict[str, bytes]:
    """Claves de host nuevas (los tres tipos) en `d`; devuelve nombre -> bytes de la privada."""
    d.mkdir(parents=True, exist_ok=True)
    for name, kind in zip(KEY_FILES, KEY_KINDS, strict=True):
        cmd = ["ssh-keygen", "-q", "-t", kind, "-N", "", "-f", str(d / name)]
        if kind == "rsa":
            cmd += ["-b", "2048"]
        if comment:
            cmd += ["-C", comment]
        subprocess.run(cmd, check=True)
    return {n: (d / n).read_bytes() for n in KEY_FILES}


def _fp(p) -> str:
    return subprocess.run(["ssh-keygen", "-lf", str(p)], capture_output=True, text=True, check=True).stdout.split()[1]


def _comment(p) -> str:
    f = subprocess.run(["ssh-keygen", "-lf", str(p)], capture_output=True, text=True, check=True).stdout.split()
    return " ".join(f[2:-1])


def _bodies(keys: dict[str, bytes]) -> list[str]:
    return [ln for k in keys.values() for ln in k.decode().splitlines() if ln and not ln.startswith("-----")]


def _tree(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def _final(r) -> None:
    assert "FIN" in r.stdout  # nunca aborta


def _empty_volume(tmp_path, name, empty_dir):
    etc, saved = tmp_path / f"etc-{name}", tmp_path / f"vol-{name}" / "ssh_host_keys"
    etc.mkdir()
    if empty_dir:
        saved.mkdir(parents=True)
    else:
        saved.parent.mkdir()
    return saved, etc


@pytest.mark.parametrize("empty_dir", [False, True])
def test_t256_sc2_volumen_vacio_genera_guarda_e_instala(tmp_path, empty_dir):
    saved, etc = _empty_volume(tmp_path, "a", empty_dir)
    r = _run_host(saved, etc)
    assert r.returncode == 0 and "FIN" in r.stdout, r.stdout + r.stderr
    assert "aviso" not in r.stdout.lower() and "AVISO" not in r.stdout
    assert sorted(p.name for p in saved.iterdir()) == sorted(KEY_FILES)  # sin .pub ni saved.tmp
    assert not (saved.parent / "ssh_host_keys.tmp").exists()
    assert sorted(p.name for p in etc.iterdir()) == sorted([*KEY_FILES, *(f"{n}.pub" for n in KEY_FILES)])
    for n in KEY_FILES:
        assert (etc / n).read_bytes() == (saved / n).read_bytes() and _mode(etc / n) == 0o600
        assert _mode(etc / f"{n}.pub") == 0o644
        assert _fp(etc / n) == _fp(etc / f"{n}.pub")
        assert _comment(etc / f"{n}.pub") == "padel-gpu-host"
    assert not any(b in r.stdout + r.stderr for b in _bodies({n: (saved / n).read_bytes() for n in KEY_FILES}))


def test_t256_sc2b_las_claves_de_la_imagen_no_se_copian(tmp_path):
    saved, etc = tmp_path / "vol" / "ssh_host_keys", tmp_path / "etc"
    saved.parent.mkdir()
    image = _gen_keys(etc, comment="root@buildkitsandbox")
    image_fps = {_fp(etc / n) for n in image}
    r = _run_host(saved, etc)
    assert r.returncode == 0 and "AVISO" not in r.stdout, r.stdout + r.stderr
    new = {_fp(saved / n) for n in KEY_FILES} | {_fp(etc / n) for n in KEY_FILES}
    assert not (new & image_fps)
    for n in KEY_FILES:
        assert (etc / n).read_bytes() == (saved / n).read_bytes() != image[n]
    for p in [*saved.iterdir(), *etc.iterdir()]:
        assert b"buildkitsandbox" not in p.read_bytes(), p


def test_t256_sc4_dos_volumenes_vacios_dan_claves_distintas(tmp_path):
    fps = []
    for name in ("a", "b"):
        saved, etc = _empty_volume(tmp_path, name, False)
        assert _run_host(saved, etc).returncode == 0
        fps += [_fp(etc / n) for n in KEY_FILES]
    assert len(fps) == 6 and len(set(fps)) == 6


def test_sc2_segundo_y_tercer_arranque_reutilizan_las_guardadas(tmp_path):
    saved_dir = tmp_path / "vol" / "ssh_host_keys"
    saved = _gen_keys(saved_dir)
    for p in saved_dir.iterdir():
        p.chmod(0o666)  # MooseFS
    before = _tree(saved_dir)
    for i in range(3):
        etc = tmp_path / f"etc{i}"  # contenedor nuevo con otras claves
        assert _gen_keys(etc) != saved
        r = _run_host(saved_dir, etc)
        assert r.returncode == 0 and "AVISO-FALLO" not in r.stdout, r.stdout + r.stderr
        for n in KEY_FILES:
            assert (etc / n).read_bytes() == saved[n] and _mode(etc / n) == 0o600
            assert _mode(etc / f"{n}.pub") == 0o644
            assert _fp(etc / n) == _fp(etc / f"{n}.pub") == _fp(saved_dir / n)
        assert sorted(p.name for p in etc.iterdir()) == sorted([*KEY_FILES, *(f"{n}.pub" for n in KEY_FILES)])
        assert _tree(saved_dir) == before and all(_mode(p) == 0o666 for p in saved_dir.iterdir())
        assert not any(b in r.stdout + r.stderr for b in _bodies(saved))


@pytest.mark.parametrize("broken", [b"", b"-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n"])
def test_sc3_clave_guardada_invalida_no_instala_ninguna(tmp_path, broken):
    saved, etc = tmp_path / "saved", tmp_path / "etc"
    good = _gen_keys(saved)
    (saved / "ssh_host_rsa_key").write_bytes(broken)
    container = _gen_keys(etc)
    before_saved, before_etc = _tree(saved), _tree(etc)
    r = _run_host(saved, etc)
    _final(r)
    assert "no es válida" in r.stdout and "ssh_host_rsa_key" in r.stdout
    assert _tree(saved) == before_saved and _tree(etc) == before_etc
    assert (etc / "ssh_host_ed25519_key").read_bytes() == container["ssh_host_ed25519_key"]
    assert container["ssh_host_ed25519_key"] != good["ssh_host_ed25519_key"]
    assert [p.name for p in etc.iterdir() if p.name.startswith(".")] == []


def test_sc3_saved_ajeno_fichero_etc_sin_claves_y_etc_fichero(tmp_path):
    # saved con sólo un fichero ajeno: aviso y no se toca
    etc, saved = tmp_path / "e1", tmp_path / "v1" / "ssh_host_keys"
    _gen_keys(etc)
    saved.mkdir(parents=True)
    (saved / "otro.txt").write_text("x")
    r = _run_host(saved, etc)
    _final(r)
    assert "AVISO-FALLO" in r.stdout and "no se toca" in r.stdout
    assert [p.name for p in saved.iterdir()] == ["otro.txt"] and not (saved.parent / "ssh_host_keys.tmp").exists()
    # saved es un fichero; etc sin claves: claves temporales
    (tmp_path / "v2").mkdir()
    (tmp_path / "v2" / "ssh_host_keys").write_text("x")
    (tmp_path / "e2").mkdir()
    r = _run_host(tmp_path / "v2" / "ssh_host_keys", tmp_path / "e2")
    _final(r)
    assert "AVISO-FALLO" in r.stdout and (tmp_path / "v2" / "ssh_host_keys").read_text() == "x"
    assert "temporales" in r.stdout and "AVISO-ENSURE" not in r.stdout
    assert sorted(p.name for p in (tmp_path / "e2").glob("ssh_host_*_key")) == sorted(KEY_FILES)
    assert all(_mode(tmp_path / "e2" / n) == 0o600 for n in KEY_FILES)
    # etc que es un fichero, con claves guardadas: no aborta, saved intacto
    saved4 = tmp_path / "v4" / "ssh_host_keys"
    _gen_keys(saved4)
    (tmp_path / "e4").write_text("x")
    before = _tree(saved4)
    r = _run_host(saved4, tmp_path / "e4")
    _final(r)
    assert "AVISO-FALLO" in r.stdout and _tree(saved4) == before and (tmp_path / "e4").read_text() == "x"


def _fake_keygen(tmp_path) -> Path:
    """`ssh-keygen` falso: falla al generar (`-t`) y delega en el real con `-y`/`-l`."""
    real = shutil.which("ssh-keygen")
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    (fakebin / "ssh-keygen").write_text(f'#!/bin/sh\ncase " $* " in *" -t "*) exit 1;; esac\nexec "{real}" "$@"\n')
    (fakebin / "ssh-keygen").chmod(0o755)
    return fakebin


def test_t256_sc6_ssh_keygen_roto_avisa_sin_crear_nada_y_llega_a_fin(tmp_path):
    saved, etc = _empty_volume(tmp_path, "a", False)
    r = _run_host(saved, etc, _fake_keygen(tmp_path))
    _final(r)
    assert "AVISO-FALLO" in r.stdout and "AVISO-ENSURE" in r.stdout
    assert not saved.exists() and not (saved.parent / "ssh_host_keys.tmp").exists()
    assert list(etc.iterdir()) == []


def test_t256_sc6_mv_que_falla_deja_claves_temporales_y_saved_sin_crear(tmp_path):
    saved, etc = _empty_volume(tmp_path, "a", False)
    fakebin = tmp_path / "mvbin"
    fakebin.mkdir()
    (fakebin / "mv").write_text("#!/bin/sh\nexit 1\n")
    (fakebin / "mv").chmod(0o755)
    r = _run_host(saved, etc, fakebin)
    _final(r)
    assert "AVISO-FALLO" in r.stdout and "temporales" in r.stdout and "AVISO-ENSURE" not in r.stdout
    assert not saved.exists() and not (saved.parent / "ssh_host_keys.tmp").exists()
    assert sorted(p.name for p in etc.glob("ssh_host_*_key")) == sorted(KEY_FILES)
    assert all(_mode(etc / n) == 0o600 for n in KEY_FILES)
    assert [p.name for p in etc.iterdir() if p.name.startswith(".")] == []


def test_t256_sc6_ensure_no_toca_un_etc_con_claves(tmp_path):
    saved, etc = tmp_path / "vol" / "ssh_host_keys", tmp_path / "etc"
    _gen_keys(etc)
    before = _tree(etc)
    script = f"set -euo pipefail\n{_host_function()}\nensure_host_keys \"$1\"\necho FIN\n"
    r = subprocess.run(["bash", "-c", script, "x", str(etc)], capture_output=True, text=True, check=False)
    _final(r)
    _assert_no_key_leak(r, etc)
    assert r.returncode == 0 and "temporales" not in r.stdout and _tree(etc) == before
    assert not saved.exists()


def test_t256_sc5_el_detector_de_fugas_ve_el_cuerpo_y_la_randomart(tmp_path):
    keys = tmp_path / "k"
    _gen_keys(keys)
    body = next(ln for ln in (keys / "ssh_host_ed25519_key").read_text().splitlines()
                if len(ln) >= 40 and not ln.startswith("-----"))
    clean = subprocess.CompletedProcess([], 0, stdout="todo bien\n", stderr="")
    _assert_no_key_leak(clean, keys)
    for leak in (body, "+---[ED25519 256]----+"):
        with pytest.raises(AssertionError):
            _assert_no_key_leak(subprocess.CompletedProcess([], 0, stdout=f"x\n{leak}\n", stderr=""), keys)


def test_sc3_escritura_en_etc_que_falla_no_mezcla_claves(tmp_path):
    # `mv` falso que siempre falla: la escritura en etc falla también para root
    saved, etc = tmp_path / "v" / "ssh_host_keys", tmp_path / "etc"
    _gen_keys(saved)
    container = _gen_keys(etc)
    before, before_etc = _tree(saved), _tree(etc)
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    (fakebin / "mv").write_text("#!/bin/sh\nexit 1\n")
    (fakebin / "mv").chmod(0o755)
    script = (f"set -euo pipefail\n{_host_function()}\n"
              'setup_host_keys "$1" "$2" || echo "AVISO-FALLO rc=$?"\necho FIN\n')
    r = subprocess.run(["bash", "-c", script, "x", str(saved), str(etc)], capture_output=True, text=True,
                       check=False, env={**os.environ, "PATH": f"{fakebin}{os.pathsep}{os.environ['PATH']}"})
    _final(r)
    _assert_no_key_leak(r, saved, etc)
    assert "AVISO-FALLO" in r.stdout and _tree(saved) == before
    assert {n: (etc / n).read_bytes() for n in KEY_FILES} == container
    assert _tree(etc) == before_etc and [p.name for p in etc.iterdir() if p.name.startswith(".")] == []


def test_sc3_resto_tmp_de_un_corte_se_borra_y_se_guarda_normal(tmp_path):
    etc, vol = tmp_path / "etc", tmp_path / "vol"
    etc.mkdir()
    (vol / "ssh_host_keys.tmp").mkdir(parents=True)
    (vol / "ssh_host_keys.tmp" / "ssh_host_rsa_key").write_text("a medias")
    r = _run_host(vol / "ssh_host_keys", etc)
    assert r.returncode == 0 and "AVISO" not in r.stdout, r.stdout
    assert sorted(p.name for p in (vol / "ssh_host_keys").iterdir()) == sorted(KEY_FILES)
    assert _fp(vol / "ssh_host_keys" / "ssh_host_rsa_key") == _fp(etc / "ssh_host_rsa_key")
    assert not (vol / "ssh_host_keys.tmp").exists()


def test_t256_sc8_runbook_rota_las_claves_de_la_imagen_antigua_en_orden():
    text = _runbook()
    sec = text[text.index("## Pod sobre Network Volume (T-227)"):]
    assert "imagen privada: riesgo bajo" not in sec
    for needle in ("claves temporales", "padel-gpu-host", "una sola vez", "resuelto por T-256"):
        assert needle in sec, needle
    rot = sec[sec.index("Rotar las claves de la imagen antigua"):]
    pasos = [rot.index(f"\n  {n}. ") for n in range(1, 6)]
    assert pasos == sorted(pasos)
    rot = rot[:rot.index("\n- **Qué bastaba")]
    assert rot.index("Publicar la imagen nueva") < rot.index("borrar `/workspace/padel/ssh_host_keys/`")
    for needle in ("ssh-keygen -R padel-gpu", "ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub", "padel-gpu-host",
                   "una sola vez", "Stop/Start", "**Antes**"):
        assert needle in rot, needle


def test_t256_sc7_orden_de_las_llamadas_y_sin_volcar_claves():
    text = START.read_text()
    pat = (r'^setup_host_keys "\$REMOTE_DIR/ssh_host_keys" "/etc/ssh" \|\| echo ',
           r'^ensure_host_keys "/etc/ssh" \|\| echo ',
           r'^service ssh start \|\| echo ',
           r'^tailscaled --tun')
    pos = []
    for p in pat:
        m = re.search(p, text, re.MULTILINE)
        assert m, p
        pos.append(m.start())
    assert pos == sorted(pos)
    assert "cat " not in _host_function()  # nada imprime la clave


def test_t226_sc8_runbook_network_volume_con_todos_los_puntos_y_pasos_en_orden():
    text = _runbook()
    head = "## Pod sobre Network Volume (T-227)"
    sec = text[text.index(head):]
    for needle in ("`padel-data`", "US-IL-1", "**sin** «Volume disk»", "RTX 4090", "RTX A5000", "ADR-015",
                   "Si no hay ninguna libre", "Un solo pod por cola", "pararlo no basta", "no** autoriza dos pods",
                   "grep ' /workspace ' /proc/self/mounts", "/opt/conda/bin/gpuq fscheck --root /workspace/padel/queue",
                   "ssh-keygen -R padel-gpu", "ssh-keygen -lf", "una sola vez", "0666", "borra ese directorio",
                   "Medido en T-227", "Si un Start ofrece migrar"):
        assert needle in sec, needle
    pasos = [sec.index(f"\n  {n}. ") for n in range(1, 6)]
    assert pasos == sorted(pasos)
    # ADR-016 enmendada por T-227: el volumen se admite, pero nunca dos pods sobre la misma cola
    assert "`padel-data`" in text and "nunca dos pods" in text
    example = EXAMPLE.read_text()
    assert "padel-data" in example and "nunca dos pods" in example


# -- T-256: claves de host generadas en el primer arranque, no en la imagen ------------------------------
def _dockerfile_runs() -> list[str]:
    """Instrucciones `RUN` del Dockerfile, con las continuaciones `\\` unidas."""
    joined = re.sub(r"\\\n\s*", " ", DOCKERFILE.read_text())
    return [ln for ln in joined.splitlines() if ln.startswith("RUN ")]


def test_t256_sc1_la_imagen_borra_las_claves_de_host_en_la_misma_capa():
    runs = _dockerfile_runs()
    idx = [i for i, r in enumerate(runs) if "openssh-server" in r]
    assert len(idx) == 1, "un único RUN instala openssh-server"
    run = runs[idx[0]]
    assert "rm -f /etc/ssh/ssh_host_*" in run
    assert run.index("apt-get install") < run.index("rm -f /etc/ssh/ssh_host_*")
    for later in runs[idx[0] + 1:]:
        assert not any(w in later for w in ("apt-get install", "openssh", "dpkg-reconfigure")), later
    assert "ssh-keygen" not in DOCKERFILE.read_text()
