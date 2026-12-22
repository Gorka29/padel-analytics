"""T-140 · RP3 · SC-RP5: `padel bench b03 pod-setup` con un abridor falso (sin red) y zips pequeños."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from padel import cli
from padel.bench import b03_pod

F_VIDEO = b"VIDEO-F-" * 200
M_VIDEO = b"VIDEO-M-" * 300
F_GT = json.dumps({"images": [], "annotations": [], "who": "F"}).encode()
M_GT = json.dumps({"images": [], "annotations": [], "who": "M"}).encode()
U_VID, U_LAB = "https://zenodo.org/records/14653706/files/padel-data-labels.zip?download=1", \
    "https://zenodo.org/records/17020011/files/labels.zip?download=1"


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, raw in members.items():
            z.writestr(name, raw)
    return buf.getvalue()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


BIG = _zip({"padel-data-labels/2022_BCN_FinalF_1.mp4": F_VIDEO, "padel-data-labels/2022_BCN_FinalM_1.mp4": M_VIDEO,
            "padel-data-labels/2022_BCN_FinalF_1_sample.mp4": b"sample"})
LAB = _zip({"labels/2022_BCN_FinalF_1_ball.json": F_GT, "labels/2022_BCN_FinalM_1_ball.json": M_GT,
            "labels/otra.json": b"{}"})


class Resp:
    def __init__(self, raw: bytes, final: str):
        self._b, self._final = io.BytesIO(raw), final
        self.headers = {"Content-Type": "application/zip"}

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def read(self, n=-1):
        return self._b.read(n)

    def geturl(self):
        return self._final


class Opener:
    def __init__(self, redirect_to: str | None = None):
        self.calls: list[str] = []
        self.redirect_to = redirect_to

    def __call__(self, url: str):
        self.calls.append(url)
        raw = BIG if "padel-data-labels" in url else LAB
        return Resp(raw, self.redirect_to or url)


@pytest.fixture()
def env(tmp_path):
    inv = {"datasets": [{"id": "padeltracker100",
                         "previous_version": {"files": [
                             {"name": "padel-data-labels.zip", "bytes": len(BIG), "sha256": _sha(BIG)},
                             {"name": "2022_BCN_FinalF_1.mp4", "bytes": len(F_VIDEO), "sha256": _sha(F_VIDEO)}]},
                         "files": [{"name": "labels.zip", "bytes": len(LAB), "sha256": _sha(LAB)}]}]}
    (tmp_path / "datasets.json").write_text(json.dumps(inv))
    (tmp_path / "gt_check.json").write_text(json.dumps({"gt_sha256": _sha(F_GT), "video_sha256": _sha(F_VIDEO)}))
    (tmp_path / "tmp").mkdir()
    (tmp_path / "vol").mkdir()
    return tmp_path


def run(env: Path, opener, **kw):
    msgs: list[str] = []
    args = {"datasets_json": env / "datasets.json", "gt_check": env / "gt_check.json", "volume": env / "vol",
            "opener": opener, "tmp_root": env / "tmp", "shm": env, "min_shm_bytes": 1, "limit_bytes": 10**9,
            "needed_bytes": 1000, "import_check": list, "host_check": list, "echo": msgs.append}
    args.update(kw)
    return b03_pod.pod_setup(env / "vol" / "data", **args), msgs


def files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def assert_clean_failure(env: Path):
    data = env / "vol" / "data"
    assert not (data / "pt100").exists()  # nada en `{data}/pt100`
    assert not [p for p in env.rglob("*.zip")] and not list((env / "tmp").iterdir())  # ni un zip en ningún sitio


def test_sc_rp5_bueno_deja_solo_el_video_y_la_gt_de_f_y_ningun_zip(env):
    op = Opener()
    code, msgs = run(env, op)
    assert code == 0, msgs
    data = env / "vol" / "data"
    assert files(data) == {"pt100/2022_BCN_FinalF_1.mp4", "pt100/z17020011/labels/2022_BCN_FinalF_1_ball.json"}
    assert (data / "pt100" / "2022_BCN_FinalF_1.mp4").read_bytes() == F_VIDEO
    assert (data / "pt100/z17020011/labels/2022_BCN_FinalF_1_ball.json").read_bytes() == F_GT
    assert not any(M_VIDEO in p.read_bytes() or M_GT in p.read_bytes() for p in env.rglob("*") if p.is_file()
                   and p.suffix != ".zip")  # el partido M no llega al volumen
    assert not [p for p in env.rglob("*.zip")] and not list((env / "tmp").iterdir())
    assert op.calls == [U_VID, U_LAB]
    assert not (data / "b03" / "pod-setup-check.db").exists()


def test_sc_rp5_segunda_vez_no_vuelve_a_bajar_el_video(env):
    run(env, Opener())
    op = Opener()
    code, msgs = run(env, op)  # RP3b: con la GT de F ya en su ruta tampoco se pide labels.zip
    assert code == 0 and op.calls == [] and any("ya está" in m for m in msgs)


def test_sc_rp5_sha256_malo_del_zip_es_codigo_2_y_no_deja_nada(env):
    inv = json.loads((env / "datasets.json").read_text())
    inv["datasets"][0]["previous_version"]["files"][0]["sha256"] = "0" * 64
    (env / "datasets.json").write_text(json.dumps(inv))
    code, msgs = run(env, Opener())
    assert code == 2 and any("SHA-256" in m for m in msgs)
    assert_clean_failure(env)


def test_sc_rp5_sha256_malo_del_video_extraido_no_deja_fichero(env):
    inv = json.loads((env / "datasets.json").read_text())
    inv["datasets"][0]["previous_version"]["files"][1]["sha256"] = "1" * 64
    (env / "datasets.json").write_text(json.dumps(inv))
    code, _ = run(env, Opener())
    assert code == 2
    assert_clean_failure(env)


def test_sc_rp5_otro_host_se_rechaza_antes_de_abrir_nada(env):
    for urls in ({"videos": "https://evil.example/x.zip", "labels": U_LAB}, {"videos": U_VID, "labels": "http://zenodo.org/a"},
                 {"videos": U_VID, "labels": "https://zenodo.org.evil.example/a"}):
        op = Opener()
        code, msgs = run(env, op, urls=urls)
        assert code == 2 and op.calls == [] and any("zenodo.org" in m for m in msgs)
        assert_clean_failure(env)


def test_sc_rp5_una_redireccion_a_otro_host_tambien_falla(env):
    op = Opener(redirect_to="https://cdn.example.com/x.zip")
    code, _ = run(env, op)
    assert code == 2 and len(op.calls) == 1
    assert_clean_failure(env)


def test_sc_rp5_importacion_que_falla_no_descarga(env):
    op = Opener()
    code, msgs = run(env, op, import_check=lambda: ["no se puede importar cv2: boom"])
    assert code == 2 and op.calls == [] and any("cv2" in m for m in msgs)
    assert_clean_failure(env)


def test_sc_rp5_volumen_lleno_no_descarga(env):
    (env / "vol" / "relleno.bin").write_bytes(b"x" * 5000)
    op = Opener()
    code, msgs = run(env, op, limit_bytes=5500, needed_bytes=1000)  # 5000 + 1000 > 5500
    assert code == 2 and op.calls == [] and any("volumen" in m for m in msgs)
    assert_clean_failure(env)
    code, _ = run(env, Opener(), limit_bytes=6000, needed_bytes=1000)  # control: en el borde cabe (5000 + 1000 ≤ 6000)
    assert code == 0


def test_sc_rp5_shm_pequeno_y_sqlite_que_falla_no_descargan(env):
    op = Opener()
    code, msgs = run(env, op, min_shm_bytes=10**18)
    assert code == 2 and op.calls == [] and any("/dev/shm" in m or str(env) in m for m in msgs)
    shutil.rmtree(env / "vol" / "data")  # lo que dejó la comprobación anterior
    (env / "vol" / "data").mkdir()
    (env / "vol" / "data" / "b03").write_bytes(b"soy un fichero")  # `b03` no puede ser carpeta: SQLite no puede crear nada
    code, msgs = run(env, op)
    assert code == 2 and op.calls == [] and any("SQLite" in m for m in msgs), msgs


def test_sc_rp5_gt_distinta_de_la_aprobada_no_se_deja(env):
    (env / "gt_check.json").write_text(json.dumps({"gt_sha256": "2" * 64, "video_sha256": _sha(F_VIDEO)}))
    code, _ = run(env, Opener())
    assert code == 2
    assert not (env / "vol" / "data" / "pt100" / "z17020011").exists()
    assert not [p for p in env.rglob("*.zip")] and not list((env / "tmp").iterdir())


def test_sc_rp5_solo_se_prepara_el_partido_de_entrenamiento(env):
    op = Opener()
    code = b03_pod.pod_setup(env / "vol" / "data", "FinalM_1", opener=op, echo=lambda _m: None)
    assert code == 2 and op.calls == []


def test_sc_rp5_la_orden_esta_registrada_y_el_modulo_no_importa_torch_ni_opencv(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["bench", "b03", "pod-setup", "--help"])
    assert e.value.code == 0 and "--data" in capsys.readouterr().out
    code = ("import padel.bench.b03_pod, sys;"
            "sys.exit(1 if [m for m in ('torch', 'cv2', 'mlflow', 'ultralytics') if m in sys.modules] else 0)")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_medium3_el_preflight_exige_linux_y_runpod_pod_id_antes_de_descargar(env, monkeypatch):
    op = Opener()
    code, msgs = run(env, op, host_check=lambda: b03_pod.host_failures("darwin", {"RUNPOD_POD_ID": "abc"}))
    assert code == 2 and op.calls == [] and any("Linux" in m for m in msgs)
    assert_clean_failure(env)
    code, msgs = run(env, op, host_check=lambda: b03_pod.host_failures("linux", {}))
    assert code == 2 and op.calls == [] and any("RUNPOD_POD_ID" in m for m in msgs)
    assert_clean_failure(env)
    assert b03_pod.host_failures("linux", {"RUNPOD_POD_ID": "abc"}) == []  # control: en un pod no falla
    # la comprobación por defecto lee el entorno real: sin la variable, `pod_setup` falla cerrado
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    op2 = Opener()
    args = {"datasets_json": env / "datasets.json", "gt_check": env / "gt_check.json", "volume": env / "vol",
            "opener": op2, "tmp_root": env / "tmp", "shm": env, "min_shm_bytes": 1, "limit_bytes": 10**9,
            "needed_bytes": 1000, "import_check": list, "echo": lambda _m: None}
    assert b03_pod.pod_setup(env / "vol" / "data", **args) == 2 and op2.calls == []


def test_l1_la_descarga_se_corta_si_llegan_mas_bytes_de_los_esperados(tmp_path):
    class Big(Resp):
        reads = 0

        def read(self, n=-1):
            Big.reads += 1
            return b"x" * 100

    target = tmp_path / "f.zip"
    with pytest.raises(b03_pod.SetupError, match="más de 250"):
        b03_pod.download(U_VID, target, lambda _u: Big(b"", U_VID), expect_sha256="0" * 64, expect_bytes=250)
    assert Big.reads == 3 and not target.exists()  # se cortó al pasar de 250 (100+100+100), no leyó hasta el final


# --- T-140 · RP3b · SC-RP5b: `labels.zip` subido desde el Mac ------------------------------------------------------
class NoCall(Opener):
    """Abridor que registra la llamada y falla: con el zip subido no debe abrirse ninguna conexión."""

    def __call__(self, url: str):
        self.calls.append(url)
        raise AssertionError(f"no debe abrirse ninguna conexión (se pidió {url})")


GT_F = Path("pt100/z17020011/labels/2022_BCN_FinalF_1_ball.json")


def _put_video(env: Path) -> None:
    v = env / "vol" / "data" / "pt100" / "2022_BCN_FinalF_1.mp4"
    v.parent.mkdir(parents=True)
    v.write_bytes(F_VIDEO)


def _zip_path(env: Path) -> Path:
    return env / "vol" / "data" / "pt100" / Path(*b03_pod.LABELS_ZIP_REL)


def _put_zip(env: Path, raw: bytes = LAB) -> Path:
    z = _zip_path(env)
    z.parent.mkdir(parents=True, exist_ok=True)
    z.write_bytes(raw)
    return z


def _flip(raw: bytes) -> bytes:
    i = raw.index(b"FinalF")  # un byte dentro del nombre de un miembro: mismo tamaño, otro SHA-256
    return raw[:i] + b"X" + raw[i + 1:]


def _extra(raw: bytes) -> bytes:
    return raw + b"\0"


def test_sc_rp5b_i_zip_subido_bueno_no_abre_conexion_y_se_borra(env):
    _put_video(env)
    z = _put_zip(env)
    op = NoCall()
    code, msgs = run(env, op)
    assert code == 0, msgs
    data = env / "vol" / "data"
    assert op.calls == [] and not z.exists()
    assert (data / GT_F).read_bytes() == F_GT
    assert files(data) == {"pt100/2022_BCN_FinalF_1.mp4", GT_F.as_posix()}  # la GT de M no llega al volumen
    assert any("labels.zip ya está en el volumen" in m and "no se baja de Zenodo" in m for m in msgs)


@pytest.mark.parametrize("raw_of", [_flip, _extra], ids=["byte_cambiado", "bytes_de_mas"])
def test_sc_rp5b_ii_iii_zip_malo_es_codigo_2_sin_descarga_y_se_borra(env, raw_of):
    _put_video(env)
    z = _put_zip(env, raw_of(LAB))
    op = NoCall()
    code, msgs = run(env, op)
    assert code == 2 and op.calls == [] and not z.exists()
    assert not (env / "vol" / "data" / GT_F).exists()
    assert not list((env / "vol").rglob("*.part"))
    assert any("labels.zip" in m for m in msgs)


def test_sc_rp5b_iv_zip_bueno_cuya_gt_no_casa_con_gt_check(env):
    _put_video(env)
    z = _put_zip(env)
    (env / "gt_check.json").write_text(json.dumps({"gt_sha256": "3" * 64, "video_sha256": _sha(F_VIDEO)}))
    op = NoCall()
    code, _ = run(env, op)
    assert code == 2 and op.calls == [] and not z.exists()
    assert not (env / "vol" / "data" / GT_F).exists() and not list((env / "vol").rglob("*.part"))


def test_sc_rp5b_v_sin_zip_y_con_la_gt_de_f_ya_puesta_no_hace_nada_de_red(env):
    _put_video(env)
    gt = env / "vol" / "data" / GT_F
    gt.parent.mkdir(parents=True)
    gt.write_bytes(F_GT)
    op = NoCall()
    code, msgs = run(env, op)
    assert code == 0 and op.calls == [] and gt.read_bytes() == F_GT, msgs


def test_sc_rp5b_v_bis_con_la_gt_ya_puesta_un_zip_subido_ni_se_lee_y_se_borra(env):
    _put_video(env)
    gt = env / "vol" / "data" / GT_F
    gt.parent.mkdir(parents=True)
    gt.write_bytes(F_GT)
    z = _put_zip(env, b"basura que no es un zip")  # si se leyera, fallaría
    code, msgs = run(env, NoCall())
    assert code == 0, msgs
    assert not z.exists()


def test_sc_rp5b_vi_sin_zip_ni_gt_descarga_labels_como_antes(env):
    _put_video(env)
    op = Opener()
    code, _ = run(env, op)
    assert code == 0 and op.calls == [U_LAB]
    assert (env / "vol" / "data" / GT_F).read_bytes() == F_GT


def test_sc_rp5b_vii_si_falla_preflight_no_toca_el_zip(env):
    _put_video(env)
    z = _put_zip(env)
    op = NoCall()
    code, _ = run(env, op, import_check=lambda: ["no se puede importar cv2: boom"])
    assert code == 2 and op.calls == [] and z.read_bytes() == LAB


def test_sc_rp5b_viii_un_enlace_simbolico_no_se_sigue(env, tmp_path):
    _put_video(env)
    real = tmp_path / "fuera.zip"
    real.write_bytes(LAB)  # bueno: si se siguiera el enlace, pasaría
    link = _zip_path(env)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(real)
    op = NoCall()
    code, msgs = run(env, op)
    assert code == 2 and op.calls == [] and any("enlace" in m for m in msgs)
    assert not (env / "vol" / "data" / GT_F).exists() and real.read_bytes() == LAB


def test_sc_rp5b_ix_volumen_lleno_antes_de_empezar_deja_el_zip_intacto(env):
    _put_video(env)
    z = _put_zip(env)
    (env / "vol" / "relleno.bin").write_bytes(b"x" * 5000)
    op = NoCall()
    code, msgs = run(env, op, limit_bytes=5500, needed_bytes=1000)  # 5000 + zip + 1000 > 5500
    assert code == 2 and op.calls == [] and any("volumen" in m for m in msgs), msgs
    assert z.read_bytes() == LAB
    assert not (env / "vol" / "data" / GT_F).exists() and not list((env / "vol").rglob("*.part"))


def test_sc_rp5b_x_volumen_lleno_a_mitad_limpia_el_part_y_borra_el_zip(env, monkeypatch):
    import errno

    _put_video(env)
    z = _put_zip(env)
    real = b03_pod.extract_member

    def lleno(zpath, basename, dest, **kw):
        if basename == b03_pod.GT_NAME:  # escribe parte del `.part` y se queda sin sitio
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.with_name(dest.name + ".part").write_bytes(F_GT[:5])
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(zpath, basename, dest, **kw)

    monkeypatch.setattr(b03_pod, "extract_member", lleno)
    op = NoCall()
    code, msgs = run(env, op)
    assert code == 2 and op.calls == [], msgs
    assert not (env / "vol" / "data" / GT_F).exists() and not list((env / "vol").rglob("*.part"))
    assert not z.exists()


def test_sc_rp5b_xi_data_con_punto_punto_es_codigo_2_sin_preflight_ni_cambios(env):
    _put_video(env)
    z = _put_zip(env)
    before = files(env / "vol")
    llamadas: list[int] = []

    def import_check():
        llamadas.append(1)
        return []

    op = NoCall()
    msgs: list[str] = []
    data = env / "vol" / ".." / "vol" / "data"  # resuelve a la misma carpeta, donde está el zip bueno
    code = b03_pod.pod_setup(data, datasets_json=env / "datasets.json", gt_check=env / "gt_check.json",
                             volume=env / "vol", opener=op, tmp_root=env / "tmp", shm=env, min_shm_bytes=1,
                             limit_bytes=10**9, needed_bytes=1000, import_check=import_check, host_check=list,
                             echo=msgs.append)
    assert code == 2 and op.calls == [] and llamadas == [], msgs
    assert any(".." in m for m in msgs)
    assert z.read_bytes() == LAB and files(env / "vol") == before


@pytest.mark.parametrize("data", ["../vol/data", "vol/data/..", "vol/../data"])
def test_sc_rp5b_xi_bis_data_relativo_con_punto_punto_es_codigo_2_sin_preflight(env, data):
    llamadas: list[int] = []
    op = NoCall()
    code = b03_pod.pod_setup(data, datasets_json=env / "datasets.json", gt_check=env / "gt_check.json",
                             volume=env / "vol", opener=op, tmp_root=env / "tmp", shm=env, min_shm_bytes=1,
                             limit_bytes=10**9, needed_bytes=1000, import_check=lambda: llamadas.append(1) or [],
                             host_check=list, echo=lambda _m: None)
    assert code == 2 and op.calls == [] and llamadas == []


def test_sc_rp5b_xi_ter_ruta_absoluta_pura_no_se_rechaza(env):
    code, msgs = run(env, Opener())  # `env/vol/data`: absoluta y sin `..`
    assert code == 0, msgs


def test_sc_rp5b_pod_data_es_el_data_de_rp_setup():
    spec = json.loads((Path(__file__).parents[1] / "benchmarks" / "b03" / "jobs" / "rp-setup.json").read_text())
    cmd = spec["command"]
    assert cmd[cmd.index("--data") + 1] == b03_pod.POD_DATA == "/workspace/padel/data"
    assert b03_pod.LABELS_ZIP_REL == ("z17020011", "labels.zip")
