"""T-214: SC19–SC22, scripts de despliegue del pod, imagen y workflow (pruebas de texto: no hay pod)."""

import re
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
            "GPUQ_IDLE_STOP_MINUTES", "RUNPOD_API_KEY", "RUNPOD_POD_ID", "REMOTE_GPUQ")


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
    out = {}
    for ln in EXAMPLE.read_text().splitlines():
        if ln.strip() and not ln.lstrip().startswith("#") and "=" in ln:
            k, _, v = ln.partition("=")
            out[k.strip()] = re.split(r"\s+#", v, maxsplit=1)[0].strip()
    return out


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


def test_remote_detect_sube_a_data_own_y_registra():
    text = (ROOT / "scripts" / "pipeline" / "remote_detect.sh").read_text()
    assert "data/own/$UPLOAD_ID" in text and "retention --register" in text
    assert "jobs/$JOB_ID/video" not in text


def test_m1_autostop_con_supervisor_con_pausa():
    text = START.read_text()
    assert "autostop_supervisor()" in text and "autostop_supervisor &" in text
    loop = text[text.index("autostop_supervisor()"):text.index("autostop_supervisor &")]
    assert "gpuq autostop" in loop and "sleep" in loop
