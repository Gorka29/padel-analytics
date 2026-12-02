"""T-214: SC16–SC18, retención de grabaciones propias con reloj inyectado."""

import hashlib
import os
from pathlib import Path

import pytest

from padel.gpuq import retention
from padel.gpuq.retention import RetentionError, register, sweep

DAY = 86400
T0 = 1_800_000_000.0
UID = "20261201T100000-aabbccdd"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def pod(tmp_path):
    remote = tmp_path / "padel"
    own = remote / "data" / "own"
    q = remote / "queue"
    (q / "runs" / "J1" / "out").mkdir(parents=True)
    own.mkdir(parents=True)
    (q / "runs" / "J1" / "out" / "detections.jsonl").write_text("{}\n")
    return remote, own, q


def upload(own: Path, uid: str = UID, now: float = T0) -> Path:
    d = own / uid
    d.mkdir()
    (d / "match.mp4").write_bytes(b"video")
    register(own, uid, now)
    return d


def kw(pod):
    remote, _own, q = pod
    return {"protected": [q, q / "runs", remote / "repo", remote / "worktrees"],
            "remote_dir": remote}


def test_sc16_borra_a_los_7_dias_exactos_y_no_antes(pod):
    _remote, own, q = pod
    d = upload(own)
    assert sweep(own, T0 + 6 * DAY, **kw(pod)) == []
    assert d.exists()
    assert sweep(own, T0 + 7 * DAY - 1, **kw(pod)) == []
    assert d.exists()
    assert sweep(own, T0 + 7 * DAY, **kw(pod)) == [UID]
    assert not d.exists()
    assert (q / "runs" / "J1" / "out" / "detections.jsonl").exists()  # derivados se conservan


def test_sc16_enlaces_se_borran_sin_tocar_el_destino(pod):
    remote, own, q = pod
    outside = remote / "secreto.txt"
    outside.write_text("no me borres")
    target = q / "runs" / "J1" / "out"
    (own / "a").symlink_to(target)
    (own / "b").symlink_to(outside)
    before = sha(target / "detections.jsonl"), sha(outside)
    sweep(own, T0, **kw(pod))
    assert not (own / "a").is_symlink() and not (own / "b").is_symlink()
    assert (sha(target / "detections.jsonl"), sha(outside)) == before


def test_sc16_no_usa_mtime_ni_borra_otra_licencia(pod):
    _remote, own, _q = pod
    d = upload(own)
    old = T0 - 40 * DAY
    os.utime(d / "match.mp4", (old, old))
    os.utime(d, (old, old))
    assert sweep(own, T0 + DAY, **kw(pod)) == []
    meta = d / "upload.json"
    meta.write_text(meta.read_text().replace(retention.OWN_LICENSE, "LicenseRef-otra"))
    assert sweep(own, T0 + 30 * DAY, **kw(pod)) == []
    assert d.exists()


def test_sc16_dry_run_no_borra(pod):
    _remote, own, _q = pod
    d = upload(own)
    assert sweep(own, T0 + 8 * DAY, dry_run=True, **kw(pod)) == [UID]
    assert d.exists()


def test_sc17_sin_upload_json_se_cuenta_desde_la_primera_vez_vista(pod):
    _remote, own, _q = pod
    d = own / "job-manual"
    d.mkdir()
    f = d / "v.mp4"
    f.write_bytes(b"x")
    old = T0 - 30 * DAY
    os.utime(f, (old, old))
    os.utime(d, (old, old))
    assert sweep(own, T0, **kw(pod)) == []
    assert d.exists() and (d / "upload.json").exists()
    assert sweep(own, T0 + 7 * DAY - 1, **kw(pod)) == []
    assert sweep(own, T0 + 7 * DAY, **kw(pod)) == ["job-manual"]
    assert not d.exists()


def test_sc17_fichero_suelto_pasa_a_un_directorio_con_registro(pod):
    _remote, own, _q = pod
    (own / "suelto.mp4").write_bytes(b"x")
    assert sweep(own, T0, **kw(pod)) == []
    assert not (own / "suelto.mp4").exists()
    (d,) = [p for p in own.iterdir()]
    assert (d / "suelto.mp4").exists()
    assert sweep(own, T0 + 7 * DAY, **kw(pod)) == [d.name]


@pytest.mark.parametrize("which", ["root", "remote", "queue", "parent_of_runs", "runs", "repo"])
def test_sc18_own_dir_peligroso_no_borra_nada(pod, which):
    remote, own, q = pod
    victim = upload(own)
    (remote / "repo").mkdir()
    target = {"root": Path("/"), "remote": remote, "queue": q, "parent_of_runs": q,
              "runs": q / "runs", "repo": remote / "repo"}[which]
    with pytest.raises(RetentionError):
        sweep(target, T0 + 30 * DAY, **kw(pod))
    assert victim.exists()
    assert (q / "runs" / "J1" / "out" / "detections.jsonl").exists()


def test_register_valida_el_id_y_escribe_la_hora_del_pod(pod):
    _remote, own, _q = pod
    with pytest.raises(RetentionError):
        register(own, "../x", T0)
    d = upload(own, now=T0 + 5)
    import json
    meta = json.loads((d / "upload.json").read_text())
    assert meta["uploaded_at"] == T0 + 5 and meta["license"] == retention.OWN_LICENSE
    assert meta["files"] == ["match.mp4"]


def test_cli_retention_barre_y_registra(pod, monkeypatch, capsys):
    from padel.gpuq import cli
    _remote, own, q = pod
    monkeypatch.setenv("GPUQ_OWN_DATA_DIR", str(own))
    d = own / UID
    d.mkdir()
    (d / "v.mp4").write_bytes(b"x")
    assert cli.main(["retention", "--root", str(q), "--register", UID]) == 0
    assert (d / "upload.json").exists()
    assert cli.main(["retention", "--root", str(q), "--dry-run"]) == 0
    assert d.exists()


def test_cli_retention_own_dir_peligroso_sale_con_2(pod, monkeypatch, capsys):
    from padel.gpuq import cli
    remote, _own, q = pod
    monkeypatch.setenv("GPUQ_OWN_DATA_DIR", str(remote))
    assert cli.main(["retention", "--root", str(q)]) == 2
    assert "REMOTE_DIR" in capsys.readouterr().err
    monkeypatch.delenv("GPUQ_OWN_DATA_DIR")
    assert cli.main(["retention", "--root", str(q)]) == 2


def test_barrido_aisla_errores_por_entrada_y_sigue(pod, monkeypatch):
    UA, UB = "20261201T100000-aaaaaaaa", "20261201T100000-bbbbbbbb"
    import shutil
    _remote, own, _q = pod
    a = upload(own, UA)
    b = upload(own, UB)
    real = shutil.rmtree

    def flaky(p, *a_, **k):
        if Path(p).name == UA:
            raise OSError("boom")
        return real(p, *a_, **k)

    monkeypatch.setattr(retention.shutil, "rmtree", flaky)
    errors: list[str] = []
    assert sweep(own, T0 + 8 * DAY, errors=errors, **kw(pod)) == [UB]
    assert a.exists() and not b.exists()
    assert len(errors) == 1 and UA in errors[0]
    with pytest.raises(RetentionError, match=UA):
        sweep(own, T0 + 8 * DAY, **kw(pod))


def test_cli_retention_error_en_una_entrada_sigue_y_sale_con_1(pod, monkeypatch, capsys):
    import shutil

    from padel.gpuq import cli
    _remote, own, q = pod
    monkeypatch.setenv("GPUQ_OWN_DATA_DIR", str(own))
    ua, ub = "20261201T100000-aaaaaaaa", "20261201T100000-bbbbbbbb"
    da, db = upload(own, ua), upload(own, ub)
    real = shutil.rmtree
    monkeypatch.setattr(retention.shutil, "rmtree",
                        lambda p, *a, **k: (_ for _ in ()).throw(OSError("boom"))
                        if Path(p).name == ua else real(p, *a, **k))
    monkeypatch.setattr(cli.time, "time", lambda: T0 + 8 * DAY)
    assert cli.main(["retention", "--root", str(q)]) == 1
    out = capsys.readouterr()
    assert da.exists() and not db.exists()
    assert f"borrado {ub}" in out.out and ua in out.err
