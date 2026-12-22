"""T-140 · RP3c · SC-RP9: `padel bench b03 pod-send-labels` con `ssh` y `rsync` falsos en el PATH (sin red, sin pod)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from gpuq_helpers import make_cfg

from padel import cli
from padel.bench import b03_pod
from padel.gpuq import Queue

FAKES = Path(__file__).parent / "fakes"
F_GT = b'{"who": "F"}'
M_GT = b'{"who": "M"}'


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, raw in members.items():
            z.writestr(name, raw)
    return buf.getvalue()


LAB = _zip({"labels/2022_BCN_FinalF_1_ball.json": F_GT, "labels/2022_BCN_FinalM_1_ball.json": M_GT})
SHA = hashlib.sha256(LAB).hexdigest()


class Pod:
    def __init__(self, root: Path, log: Path, data: Path, datasets: Path, zip_path: Path):
        self.root, self.log, self.data, self.datasets, self.zip = root, log, data, datasets, zip_path

    def calls(self) -> list[dict]:
        return [json.loads(ln) for ln in self.log.read_text().splitlines()] if self.log.exists() else []

    def tools(self, tool: str) -> list[dict]:
        return [c for c in self.calls() if c["tool"] == tool]

    @property
    def final(self) -> Path:
        return self.data / "pt100" / "z17020011" / "labels.zip"

    def run(self, capsys, *extra: str):
        rc = cli.main(["bench", "b03", "pod-send-labels", "--zip", str(self.zip),
                       "--datasets-json", str(self.datasets), *extra])
        cap = capsys.readouterr()
        return rc, cap.out, cap.err


@pytest.fixture
def pod(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "rsync"):
        f = bindir / name
        f.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(FAKES / f"fake_{name}.py"))} "$@"\n')
        f.chmod(0o755)
    log = tmp_path / "fake.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(log))
    for k in ("FAKE_SSH_MODE", "FAKE_RSYNC_MODE", "FAKE_RSYNC_VERSION", "FAKE_RSYNC_EXIT"):
        monkeypatch.delenv(k, raising=False)
    remote_dir = tmp_path / "pod dir"
    gpuq = f"{shlex.quote(sys.executable)} -m padel.gpuq"
    env_file = tmp_path / "remote.env"
    env_file.write_text(f'RUNPOD_HOST=padel-gpu\nRUNPOD_USER=root\nREMOTE_DIR="{remote_dir}"\n'
                        f'RUNPOD_SSH_KEY=~/.ssh/id_x\nREMOTE_GPUQ="{gpuq}"\n')
    monkeypatch.setenv("PADEL_REMOTE_ENV", str(env_file))
    monkeypatch.chdir(tmp_path)
    Queue(make_cfg(remote_dir / "queue"))  # el directorio de la cola del pod falso
    data = tmp_path / "pod-data"  # hace de `/workspace/padel/data`
    monkeypatch.setattr(b03_pod, "POD_DATA", str(data))
    datasets = tmp_path / "datasets.json"
    datasets.write_text(json.dumps({"datasets": [{"id": "padeltracker100", "previous_version": {"files": []},
                                                  "files": [{"name": "labels.zip", "bytes": len(LAB), "sha256": SHA}]}]}))
    z = tmp_path / "mac" / "labels.zip"
    z.parent.mkdir()
    z.write_bytes(LAB)
    return Pod(tmp_path, log, data, datasets, z)


def _kind(cmd: str) -> str:
    """Nombre de la orden remota: `activity start|end` (la CLI de la cola) o el programa (`mkdir`, `sha256sum`…)."""
    tokens = shlex.split(cmd)
    return f"activity {tokens[-2]}" if "activity" in tokens else tokens[0]


def test_sc_rp9_bueno_sube_verifica_y_deja_el_fichero_igual(pod, monkeypatch, capsys):
    seen = []
    real = subprocess.run

    def spy(args, *a, **kw):
        seen.append((args, kw))
        return real(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    rc, out, err = pod.run(capsys)
    assert rc == 0, err
    assert pod.final.read_bytes() == LAB
    assert out.strip().splitlines()[-1] == str(pod.final)
    assert not list(pod.data.rglob("*.part"))
    assert seen and all(isinstance(a, list) and kw.get("shell") is False for a, kw in seen)
    ssh_cmds = [c["argv"][-1] for c in pod.tools("ssh")]
    kinds = []
    for c in pod.calls():
        if c["tool"] == "rsync":
            kinds.append("rsync")
        else:
            cmd = c["argv"][-1]
            kinds.append(_kind(cmd))
    assert kinds == ["activity start", "mkdir", "rsync", "sha256sum", "mv", "activity end"], ssh_cmds
    part = f"{pod.final}.part"
    assert shlex.split(ssh_cmds[1]) == ["mkdir", "-p", "--", str(pod.final.parent)]
    assert shlex.split(ssh_cmds[2]) == ["sha256sum", "--", part]
    assert shlex.split(ssh_cmds[3]) == ["mv", "-f", "--", part, str(pod.final)]
    rs = pod.tools("rsync")[0]["argv"]
    assert rs[:4] == ["-a", "--partial", "--timeout=60", "-s"] and "--safe-links" not in rs
    assert rs[-2].endswith(str(pod.zip)) and rs[-1].endswith(part) and rs[-3] == "--"


def test_sc_rp9_no_sube_nada_a_data_own_ni_usa_push(pod, capsys):
    rc, _, err = pod.run(capsys)
    assert rc == 0, err
    assert not any("retention" in c["argv"][-1] or "/data/own" in c["argv"][-1] for c in pod.tools("ssh"))


def _bad_sha(pod):
    pod.zip.write_bytes(LAB[:-1] + bytes([LAB[-1] ^ 1]))  # mismo tamaño, otro SHA-256


def _extra_bytes(pod):
    pod.zip.write_bytes(LAB + b"\0")


def _no_f(pod):
    raw = _zip({"labels/2022_BCN_FinalM_1_ball.json": M_GT})
    pod.zip.write_bytes(raw)
    entry = json.loads(pod.datasets.read_text())
    f = entry["datasets"][0]["files"][0]
    f["bytes"], f["sha256"] = len(raw), hashlib.sha256(raw).hexdigest()  # el SHA-256 casa; falta el miembro de F
    pod.datasets.write_text(json.dumps(entry))


def _twice_f(pod):
    raw = _zip({"a/2022_BCN_FinalF_1_ball.json": F_GT, "b/2022_BCN_FinalF_1_ball.json": F_GT})
    pod.zip.write_bytes(raw)
    entry = json.loads(pod.datasets.read_text())
    f = entry["datasets"][0]["files"][0]
    f["bytes"], f["sha256"] = len(raw), hashlib.sha256(raw).hexdigest()
    pod.datasets.write_text(json.dumps(entry))


def _missing(pod):
    pod.zip.unlink()


def _not_zip(pod):
    raw = b"no soy un zip" * 5
    pod.zip.write_bytes(raw)
    entry = json.loads(pod.datasets.read_text())
    f = entry["datasets"][0]["files"][0]
    f["bytes"], f["sha256"] = len(raw), hashlib.sha256(raw).hexdigest()
    pod.datasets.write_text(json.dumps(entry))


def _symlink(pod):
    real = pod.root / "real.zip"
    real.write_bytes(LAB)
    pod.zip.unlink()
    pod.zip.symlink_to(real)


@pytest.mark.parametrize("breaker", [_bad_sha, _extra_bytes, _no_f, _twice_f, _missing, _not_zip, _symlink])
def test_sc_rp9_comprobacion_local_mala_es_codigo_2_sin_ssh_ni_rsync(pod, capsys, breaker):
    breaker(pod)
    rc, _, err = pod.run(capsys)
    assert rc == 2 and err.strip()
    assert pod.calls() == [] and not pod.data.exists()


def test_sc_rp9_sha256_remoto_distinto_es_codigo_1_sin_final_ni_part_y_cierra_la_actividad(pod, tmp_path, monkeypatch, capsys):
    bindir = tmp_path / "bin"
    shim = bindir / "sha256sum"  # el `sha256sum` del «pod» devuelve otro hash
    shim.write_text('#!/bin/sh\necho 0000000000000000000000000000000000000000000000000000000000000000  "$2"\n')
    shim.chmod(0o755)
    rc, _, err = pod.run(capsys)
    assert rc == 1 and "SHA-256" in err
    assert not pod.final.exists() and not list(pod.data.rglob("*.part"))
    cmds = [c["argv"][-1] for c in pod.tools("ssh")]
    assert _kind(cmds[-1]) == "activity end" and any(shlex.split(c)[:2] == ["rm", "-f"] for c in cmds)
    assert not any(shlex.split(c)[0] == "mv" for c in cmds)


def test_sc_rp9_conexion_caida_en_el_rsync_es_codigo_3_con_una_sola_llamada(pod, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_RSYNC_MODE", "down")
    rc, _, err = pod.run(capsys)
    assert rc == 3, err
    assert len(pod.tools("rsync")) == 1
    assert not pod.final.exists()
    cmds = [c["argv"][-1] for c in pod.tools("ssh")]
    assert _kind(cmds[-1]) == "activity end" and not any(c.startswith("sha256sum") for c in cmds)


def test_sc_rp9_h_destino_con_punto_punto_es_codigo_2_sin_ssh_ni_rsync(pod, monkeypatch, capsys):
    monkeypatch.setattr(b03_pod, "POD_DATA", "/workspace/padel/../data")
    rc, _, err = pod.run(capsys)
    assert rc == 2 and ".." in err
    assert pod.calls() == [] and not pod.data.exists()


@pytest.mark.parametrize("rel", [("..", "labels.zip"), ("z17020011", "a/b.zip")])
def test_sc_rp9_h_labels_zip_rel_no_simple_es_codigo_2_sin_ssh_ni_rsync(pod, monkeypatch, capsys, rel):
    monkeypatch.setattr(b03_pod, "LABELS_ZIP_REL", rel)
    rc, _, err = pod.run(capsys)
    assert rc == 2 and err.strip()
    assert pod.calls() == [] and not pod.data.exists()


def test_sc_rp9_i_volumen_lleno_quita_el_part_y_devuelve_1(pod, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_RSYNC_MODE", "full")
    rc, _, err = pod.run(capsys)
    assert rc == 1 and err.strip()
    assert not pod.final.exists() and not list(pod.data.rglob("*.part"))
    assert len(pod.tools("rsync")) == 1
    kinds = [_kind(c["argv"][-1]) if c["tool"] == "ssh" else "rsync" for c in pod.calls()]
    assert kinds == ["activity start", "mkdir", "rsync", "rm", "activity end"]
    cleanup = [shlex.split(c["argv"][-1]) for c in pod.tools("ssh") if shlex.split(c["argv"][-1])[0] == "rm"]
    assert cleanup == [["rm", "-f", "--", f"{pod.final}.part"]]


def test_sc_rp9_i_bis_si_el_borrado_del_part_pierde_la_conexion_sigue_el_codigo_1_y_el_mensaje_de_rsync(
        pod, monkeypatch, capsys):
    from padel.gpuq.remote import Remote, RemoteError

    real = Remote.ssh

    def ssh(self, cmd, *a, **kw):
        if shlex.split(cmd)[0] == "rm":  # el `rm` de limpieza: conexión caída (255 → RemoteError con código 3)
            raise RemoteError("ssh: connect to host x port 22: Connection refused", 3)
        return real(self, cmd, *a, **kw)

    monkeypatch.setattr(Remote, "ssh", ssh)
    monkeypatch.setenv("FAKE_RSYNC_MODE", "full")
    rc, _, err = pod.run(capsys)
    assert rc == 1, err
    assert "No space left on device" in err and "AVISO no se pudo borrar" in err


@pytest.mark.parametrize("data", ["workspace/padel/data", "/workspace/padel/..", "/workspace/../padel/data", "/a/b/../../c"])
def test_sc_rp9_h_pod_data_no_valido_es_codigo_2_sin_ssh_ni_rsync(pod, monkeypatch, capsys, data):
    monkeypatch.setattr(b03_pod, "POD_DATA", data)
    rc, _, err = pod.run(capsys)
    assert rc == 2 and err.strip()
    assert pod.calls() == []


@pytest.mark.parametrize("bad", ["", ".", ".."])
@pytest.mark.parametrize("pos", [0, 1])
def test_sc_rp9_h_partes_vacias_punto_o_punto_punto_de_labels_zip_rel(pod, monkeypatch, capsys, bad, pos):
    rel = list(("z17020011", "labels.zip"))
    rel[pos] = bad
    monkeypatch.setattr(b03_pod, "LABELS_ZIP_REL", tuple(rel))
    rc, _, err = pod.run(capsys)
    assert rc == 2 and err.strip()
    assert pod.calls() == []


@pytest.mark.parametrize("version", ["rsync version 2.6.9 compatible", "openrsync: protocol version 29"])
def test_sc_rp9_rsync_de_macos_es_codigo_4_sin_subir(pod, monkeypatch, capsys, version):
    monkeypatch.setenv("FAKE_RSYNC_VERSION", version)
    rc, _, err = pod.run(capsys)
    assert rc == 4 and "brew install rsync" in err
    assert pod.calls() == [] and not pod.data.exists()


def test_sc_rp9_sin_remote_env_es_codigo_4(pod, monkeypatch, capsys):
    monkeypatch.setenv("PADEL_REMOTE_ENV", str(pod.root / "no-existe.env"))
    rc, _, err = pod.run(capsys)
    assert rc == 4 and "no-existe.env" in err and pod.calls() == []


def test_sc_rp9_no_importa_torch_ni_opencv_y_la_orden_esta_registrada(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["bench", "b03", "pod-send-labels", "--help"])
    assert e.value.code == 0 and "--zip" in capsys.readouterr().out
    code = ("import padel.bench.b03_pod, sys;"
            "sys.exit(1 if [m for m in ('torch', 'cv2', 'mlflow', 'ultralytics') if m in sys.modules] else 0)")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
