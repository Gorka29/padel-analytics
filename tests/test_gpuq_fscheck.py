"""T-226 (SC5-SC7): `gpuq fscheck` comprueba `flock` entre procesos, `rename` y `replace` en disco local.

Los fallos se inyectan (flock nulo, rename sin efecto, tope de reloj mínimo) para probar que detecta.
"""

from __future__ import annotations

import fcntl
import hashlib
import subprocess
import sys
from pathlib import Path

from gpuq_helpers import job, make_cfg

from padel.gpuq import Queue, fscheck
from padel.gpuq.cli import main

HOLDER = ("import fcntl, sys\n"
          "f = open(sys.argv[1], 'a+')\n"
          "fcntl.flock(f, fcntl.LOCK_EX)\n"
          "print('locked', flush=True)\n"
          "sys.stdin.read()\n")


def snapshot(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "<dir>"
    return out


def leftovers(root: Path) -> list[str]:
    return [p.name for p in root.iterdir() if p.name.startswith(".fscheck-")]


def lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_sc5_ok_en_disco_local_sin_tocar_cola_ni_ledger(tmp_path, capsys):
    root = tmp_path / "queue"
    q = Queue(make_cfg(root))
    q.submit(job())
    (root / "running" / "j-run").mkdir(parents=True, exist_ok=True)
    (root / "running" / "j-run" / "spec.json").write_text("{}")
    (root / "done" / "j-done").mkdir(parents=True, exist_ok=True)
    (root / "done" / "j-done" / "result.json").write_text("{}")
    (root / "ledger.csv").write_text("id,eur\nx,1\n")
    (root / "gpu.lock").write_text("")
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(root / "gpu.lock")], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        before = snapshot(root)
        rc = main(["fscheck", "--root", str(root)])
        out = lines(capsys)
        assert rc == 0
        assert out[0] == f"raíz: {root}"
        for name in ("flock", "rename", "replace"):
            assert f"{name}: OK" in out
        assert out[-1] == "fscheck: OK"
        assert snapshot(root) == before and leftovers(root) == []
    finally:
        holder.stdin.close()
        holder.wait(timeout=10)


def test_sc6_flock_que_no_excluye_falla_solo_flock(tmp_path, capsys):
    root = tmp_path
    rc = fscheck.run(root, flock=lambda f, op: None)
    out = lines(capsys)
    assert rc == 1
    assert any(ln.startswith("flock: FALLO (") and "obtuvo" in ln for ln in out)
    assert "rename: OK" in out and "replace: OK" in out and out[-1] == "fscheck: FALLO"
    assert list(root.iterdir()) == []


def test_sc6_flock_que_nunca_se_suelta(tmp_path, capsys):
    def flock(f, op):
        if op & fcntl.LOCK_UN:
            return
        fcntl.flock(f, op)

    rc = fscheck.run(tmp_path, flock=flock)
    out = lines(capsys)
    assert rc == 1
    assert any(ln.startswith("flock: FALLO (") and "no se liberó" in ln for ln in out)
    assert "rename: OK" in out and "replace: OK" in out and list(tmp_path.iterdir()) == []


def test_sc6_hijo_que_no_responde_por_tope_de_reloj(tmp_path, capsys):
    rc = fscheck.run(tmp_path, child_timeout=0.001)  # el arranque de Python tarda más que esto
    out = lines(capsys)
    assert rc == 1
    assert any(ln.startswith("flock: FALLO (") and "no respondió" in ln for ln in out)
    assert "rename: OK" in out and "replace: OK" in out and list(tmp_path.iterdir()) == []


def test_sc6_rename_sin_efecto_y_con_oserror(tmp_path, capsys):
    def noop(src, dst):  # no mueve nada
        return None

    rc = fscheck.run(tmp_path, rename=noop)
    out = lines(capsys)
    assert rc == 1 and "flock: OK" in out and "replace: OK" in out
    assert any(ln.startswith("rename: FALLO (") for ln in out) and out[-1] == "fscheck: FALLO"
    assert list(tmp_path.iterdir()) == []

    def boom(src, dst):
        raise OSError(18, "Invalid cross-device link")

    rc = fscheck.run(tmp_path, rename=boom)
    out = lines(capsys)
    assert rc == 1 and "flock: OK" in out and "replace: OK" in out
    assert any(ln.startswith("rename: FALLO (") and "cross-device" in ln for ln in out)
    assert list(tmp_path.iterdir()) == []


def test_sc6_rename_que_deja_bytes_no_utf8_es_fallo_sin_traceback(tmp_path, capsys):
    def corrupto(src, dst):  # mueve, pero deja contenido ilegible como UTF-8
        Path(src).rename(dst)
        (Path(dst) / "f").write_bytes(b"\xff\xfe\xfa")

    rc = fscheck.run(tmp_path, rename=corrupto)
    captured = capsys.readouterr()
    out = [ln for ln in captured.out.splitlines() if ln]
    assert rc == 1 and "Traceback" not in captured.out + captured.err
    assert any(ln.startswith("rename: FALLO (") for ln in out)
    assert "replace: OK" in out and out[-1] == "fscheck: FALLO"
    assert list(tmp_path.iterdir()) == []


def test_sc6_replace_sin_efecto(tmp_path, capsys):
    rc = fscheck.run(tmp_path, replace=lambda src, dst: None)
    out = lines(capsys)
    assert rc == 1 and "flock: OK" in out and "rename: OK" in out
    assert any(ln.startswith("replace: FALLO (") for ln in out) and list(tmp_path.iterdir()) == []


def test_sc7_raiz_inexistente_o_fichero_no_se_crea_nada(tmp_path, capsys):
    missing = tmp_path / "no_existe"
    assert main(["fscheck", "--root", str(missing)]) == 1
    cap = capsys.readouterr()
    assert "ERROR" in cap.err and "Traceback" not in cap.err + cap.out and not missing.exists()
    f = tmp_path / "fichero"
    f.write_text("x")
    assert main(["fscheck", "--root", str(f)]) == 1
    cap = capsys.readouterr()
    assert "ERROR" in cap.err and f.read_text() == "x" and sorted(p.name for p in tmp_path.iterdir()) == ["fichero"]


def test_sc7_raiz_no_escribible(tmp_path, capsys, monkeypatch):
    root = tmp_path / "ro"
    root.mkdir()

    def denied(*a, **k):  # la creación del temporal falla también para root
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(fscheck.tempfile, "mkdtemp", denied)
    assert main(["fscheck", "--root", str(root)]) == 1
    cap = capsys.readouterr()
    assert "ERROR" in cap.err and "Traceback" not in cap.err and list(root.iterdir()) == []


def test_sc7_raiz_vacia_queda_vacia(tmp_path, capsys):
    root = tmp_path / "vacia"
    root.mkdir()
    assert main(["fscheck", "--root", str(root)]) == 0
    assert lines(capsys)[-1] == "fscheck: OK"
    assert list(root.iterdir()) == []  # ni directorios de estado ni restos
