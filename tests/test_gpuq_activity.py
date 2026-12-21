"""T-217: SC1–SC8. Marcadores de actividad (subidas) frente a la parada por inactividad.

Reloj, API, `ssh` y `rsync` falsos; sin GPU ni red. Los fixtures `pod`, `sh` y `run` vienen de test_gpuq_remote.
"""

import json
import os
import re
import shlex
import sys
from pathlib import Path

import pytest
from gpuq_helpers import make_cfg
from test_gpuq_autostop import Clock, FakeApi
from test_gpuq_remote import pod as pod_base  # noqa: F401  (fixture reutilizado)
from test_gpuq_remote import run, sh

from padel.gpuq import Queue, activity
from padel.gpuq import remote as remote_mod
from padel.gpuq.autostop import AutoStop
from padel.gpuq.config import QueueConfig, sync_env_to_file
from padel.gpuq.runpod import RunPodClient

MIN = 60.0
KEY = "rpa_SENTINELKEY123456"
AID = "20261202T010101-aabbccdd"
AID2 = "20261202T010102-aabbccde"
ENV_KEYS = ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
            "GPUQ_TOTAL_BUDGET_EUR", "GPUQ_ACTIVITY_TTL_MINUTES", "GPUQ_IDLE_STOP_MINUTES")


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    q = Queue(make_cfg(tmp_path / "q"))
    clock, api = Clock(), FakeApi()
    return q, clock, api, RunPodClient(KEY, "abc123", transport=api)


def mk(env, idle_min=30, q=None, **kw):
    q0, clock, api, client = env
    return AutoStop(q or q0, client, idle_s=idle_min * MIN, now=clock, sleep=lambda s: None, **kw), clock, api


@pytest.fixture
def pod(pod_base):  # noqa: F811
    return pod_base


def put(q, marker_id, started_at):
    activity.start(q.root, marker_id, started_at)


# -- SC1–SC3: `push` ---------------------------------------------------------------------------------------
def pod_activity_dir(pod):
    return pod.queue.root / "activity"


def markers(pod):
    d = pod_activity_dir(pod)
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


def vid(tmp_path):
    v = tmp_path / "mi partido.mp4"
    v.write_bytes(b"video")
    return v


def own_dir(pod, tmp_path):
    own = tmp_path / "pod dir" / "data" / "own"
    own.mkdir(parents=True)
    sync_env_to_file(pod.queue.root, {"GPUQ_OWN_DATA_DIR": str(own)})
    return own


def cmds(pod):
    """Secuencia (herramienta, orden remota o 'rsync') de las llamadas."""
    out = []
    for c in pod.calls():
        out.append(("rsync", "") if c["tool"] == "rsync" else ("ssh", c["argv"][-1]))
    return out


def test_sc1_push_correcto_marcador_antes_del_rsync_y_retirado_al_acabar(pod, tmp_path, monkeypatch, capsys):
    own_dir(pod, tmp_path)
    monkeypatch.setenv("FAKE_RSYNC_ACTIVITY_DIR", str(pod_activity_dir(pod)))
    rc, _, err = run(["push", str(vid(tmp_path))], capsys)
    assert rc == 0, err
    (rs,) = sh(pod, "rsync")
    assert len(rs["activity"]) == 1 and re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{8}\.json", rs["activity"][0])
    assert markers(pod) == []
    seq = cmds(pod)
    kinds = ["activity start" if "activity" in c and "start" in c else
             "activity end" if "activity" in c and "end" in c else
             "register" if "--register" in c else "mkdir" if c.startswith("mkdir") else "rsync"
             for _, c in seq]
    assert kinds == ["activity start", "mkdir", "rsync", "register", "activity end"]
    start_id = re.search(r"start (\S+)", seq[0][1]).group(1)
    assert rs["activity"][0] == f"{start_id}.json"


def _fail_mkdir(pod, tmp_path):
    (tmp_path / "pod dir").mkdir(exist_ok=True)
    (tmp_path / "pod dir" / "data").write_text("soy un fichero")  # `mkdir -p data/own/...` falla


@pytest.mark.parametrize("case,rc_expected", [("rsync23", 1), ("rsync255", 3), ("mkdir", 1), ("register", 2)])
def test_sc2_fallos_dejan_cero_marcadores_y_el_mismo_codigo(pod, tmp_path, monkeypatch, capsys, case,
                                                           rc_expected):
    if case not in ("register", "mkdir"):
        own_dir(pod, tmp_path)
    if case == "rsync23":
        monkeypatch.setenv("FAKE_RSYNC_EXIT", "23")
    elif case == "rsync255":
        monkeypatch.setenv("FAKE_RSYNC_MODE", "down")
    elif case == "mkdir":
        _fail_mkdir(pod, tmp_path)
    # `register`: sin own_data_dir, `retention --register` sale con 2
    rc, _, err = run(["push", str(vid(tmp_path))], capsys)
    assert rc == rc_expected, err
    assert markers(pod) == []
    assert len(sh(pod, "ssh")) >= 2  # hubo `activity start` y `activity end`


def test_sc2_keyboardinterrupt_en_rsync_se_propaga_y_retira_el_marcador(pod, tmp_path, monkeypatch, capsys):
    own_dir(pod, tmp_path)

    def boom(self, src, dst, check_code=True):
        assert len(markers(pod)) == 1  # el marcador existía cuando se interrumpe
        raise KeyboardInterrupt

    monkeypatch.setattr(remote_mod.Remote, "rsync", boom)
    with pytest.raises(KeyboardInterrupt):
        run(["push", str(vid(tmp_path))], capsys)
    assert markers(pod) == []


def set_gpuq(pod, tmp_path, body):
    """`REMOTE_GPUQ` apunta a un envoltorio que delega en la CLI real salvo en lo que diga `body`."""
    w = tmp_path / "gpuq wrapper"
    w.write_text(f'#!/bin/sh\n{body}\nexec {shlex.quote(sys.executable)} -m padel.gpuq "$@"\n')
    w.chmod(0o755)
    text = pod.env.read_text()
    text = re.sub(r"(?m)^REMOTE_GPUQ=.*$", f'REMOTE_GPUQ="{shlex.quote(str(w))}"', text)
    pod.env.write_text(text)


def test_sc3_start_falla_con_host_caido_una_sola_llamada(pod, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_SSH_MODE", "down")
    rc, _, err = run(["push", str(vid(tmp_path))], capsys)
    assert rc == 3 and "no se puede conectar" in err
    assert len(sh(pod, "ssh")) == 1 and sh(pod, "rsync") == []


def test_sc3_start_falla_en_pod_sin_activity_no_sube_ni_llama_a_end(pod, tmp_path, capsys):
    set_gpuq(pod, tmp_path, 'if [ "$1" = activity ]; then echo "invalid choice: activity" >&2; exit 2; fi')
    rc, _, err = run(["push", str(vid(tmp_path))], capsys)
    assert rc == 2 and "sin `gpuq activity`" in err
    assert len(sh(pod, "ssh")) == 1 and sh(pod, "rsync") == []


def test_sc3_end_falla_tras_subida_buena_avisa_y_sale_con_0(pod, tmp_path, capsys):
    own_dir(pod, tmp_path)
    set_gpuq(pod, tmp_path, 'if [ "$1" = activity ] && [ "$4" = end ]; then echo "no puedo" >&2; exit 1; fi')
    rc, out, err = run(["push", str(vid(tmp_path))], capsys)
    assert rc == 0 and "AVISO" in err and "caducará solo" in err and out.strip()
    ends = [c for _, c in cmds(pod) if " end " in c]
    assert len(ends) == 1  # un solo intento
    assert len(markers(pod)) == 1  # queda y caducará solo


def test_sc3_end_falla_tras_rsync_fallido_conserva_el_codigo_del_rsync(pod, tmp_path, monkeypatch, capsys):
    own_dir(pod, tmp_path)
    monkeypatch.setenv("FAKE_RSYNC_EXIT", "23")
    set_gpuq(pod, tmp_path, 'if [ "$1" = activity ] && [ "$4" = end ]; then exit 1; fi')
    rc, _, err = run(["push", str(vid(tmp_path))], capsys)
    assert rc == 1 and "rsync: fallo simulado" in err and "AVISO" in err


# -- CLI en el pod --------------------------------------------------------------------------------------------
def test_cli_activity_start_end_e_id_invalido(tmp_path, capsys):
    from padel.gpuq import cli
    root = tmp_path / "q"
    assert cli.main(["activity", "--root", str(root), "start", AID]) == 0
    assert (root / "activity" / f"{AID}.json").is_file()
    assert cli.main(["activity", "--root", str(root), "end", AID]) == 0
    assert cli.main(["activity", "--root", str(root), "end", AID]) == 0  # idempotente
    assert not (root / "activity" / f"{AID}.json").exists()
    victim = root / "activity" / f"{AID2}.json"
    activity.start(root, AID2, 1.0)
    for bad in ("../x", "x", AID + "\n", ""):
        assert cli.main(["activity", "--root", str(root), "start", bad]) == 1
        assert cli.main(["activity", "--root", str(root), "end", bad]) == 1
    assert sorted(p.name for p in (root / "activity").iterdir()) == [victim.name]


# -- SC4: autostop con marcador ---------------------------------------------------------------------------
@pytest.mark.parametrize("retira_min,para_min", [(60, 90), (None, 150)])
def test_sc4_cola_vacia_con_marcador_no_para_hasta_retirado_o_caducado(env, retira_min, para_min):
    a, clock, api = mk(env)
    q = env[0]
    t0 = clock.t
    put(q, AID, t0)
    stopped_at = None
    for k in range(200 * 2):
        clock.t = t0 + k * 30
        if retira_min is not None and clock.t >= t0 + retira_min * MIN:
            activity.end(q.root, AID)
        a.tick()
        if api.posts:
            stopped_at = k * 30 / MIN
            break
    assert stopped_at == para_min and len(api.posts) == 1
    # justo antes: ninguna llamada (el bucle sólo llega a POST en el tick `para_min`)


# -- SC5: borde exacto de la caducidad ---------------------------------------------------------------------
@pytest.mark.parametrize("ttl_min", [None, 7])
def test_sc5_edad_ttl_menos_1s_activa_y_ttl_ociosa(tmp_path, monkeypatch, ttl_min):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    kw = {} if ttl_min is None else {"activity_ttl_minutes": ttl_min}
    q = Queue(make_cfg(tmp_path / "q", **kw))
    api = FakeApi()
    clock = Clock()
    a = AutoStop(q, RunPodClient(KEY, "abc123", transport=api), idle_s=30 * MIN, now=clock,
                 sleep=lambda s: None)
    ttl = (ttl_min or 120) * MIN
    assert a.activity_ttl_s == ttl
    put(q, AID, clock.t)
    t0 = clock.t
    clock.t = t0 + ttl - 1
    assert a.tick() == "active"
    clock.t = t0 + ttl
    assert a.tick() == "idle" and api.posts == []


# -- SC6: marcadores dudosos cuentan como ausentes -----------------------------------------------------------
def _mk_file(content: bytes):
    def build(d: Path):
        (d / f"{AID}.json").write_bytes(content)
    return build


def _valid(t):
    return json.dumps({"started_at": t}).encode()


def _link(d: Path):
    real = d.parent / "otro" / "real.json"
    real.parent.mkdir()
    real.write_bytes(_valid(1_800_000_000.0))
    (d / f"{AID}.json").symlink_to(real)


def _dir(d: Path):
    (d / f"{AID}.json").mkdir()


def _fifo(d: Path):
    os.mkfifo(d / f"{AID}.json")


def _badname(d: Path):
    (d / "no-es-un-id.json").write_bytes(_valid(1_800_000_000.0))
    (d / f"{AID2}.json.bak").write_bytes(_valid(1_800_000_000.0))
    (d / f"{AID2}").write_bytes(_valid(1_800_000_000.0))


T0 = 1_800_000_000.0
HOSTILE = {
    "roto": _mk_file(b'{"started_at": '),
    "vacio": _mk_file(b""),
    "utf8": _mk_file(b'\xff\xfe{"started_at": 1}'),
    "anidado-4k": _mk_file(b"[" * 4000),
    "anidado-200000": _mk_file(b"[" * 200_000),
    "null": _mk_file(b'{"started_at": null}'),
    "true": _mk_file(b'{"started_at": true}'),
    "cadena": _mk_file(b'{"started_at": "1800000000"}'),
    "nan": _mk_file(b'{"started_at": NaN}'),
    "infinito": _mk_file(b'{"started_at": Infinity}'),
    "entero-400": _mk_file(b'{"started_at": 1' + b"0" * 399 + b"}"),
    "lista": _mk_file(b"[1800000000]"),
    "sin-clave": _mk_file(b"{}"),
    "mas-de-4k": _mk_file(_valid(T0 + 1_000_000_000) .replace(b"}", b"") + b" " * 5000 + b"}"),
    "mas-de-4k-vigente": _mk_file(b'{"started_at": ' + str(T0).encode() + b"}" + b" " * 5000),
    "enlace": _link,
    "directorio": _dir,
    "fifo": _fifo,
    "nombre-invalido": _badname,
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_sc6_marcador_dudoso_no_impide_parar(env, name):
    q, clock, api, client = env
    clock.t = T0
    d = q.root / "activity"
    d.mkdir()
    HOSTILE[name](d)
    a = AutoStop(q, client, idle_s=30 * MIN, now=clock, sleep=lambda s: None)
    clock.t = T0 + 30 * MIN  # mismo tick que sin marcador: para
    assert activity.active(q.root, clock.t, 120 * MIN) is False
    assert a.tick() == "stopped" and len(api.posts) == 1


def test_sc6_control_positivo_el_mismo_fichero_valido_si_cuenta(env):
    q, clock, api, client = env
    clock.t = T0
    put(q, AID, T0)
    a = AutoStop(q, client, idle_s=30 * MIN, now=clock, sleep=lambda s: None)
    clock.t = T0 + 30 * MIN
    assert a.tick() == "active" and api.posts == []


# -- SC6b: hora futura ------------------------------------------------------------------------------------
@pytest.mark.parametrize("future_s", [1, 10 * 86400])
@pytest.mark.parametrize("restart", [False, True])
def test_sc6b_marcador_futuro_cuenta_a_lo_sumo_el_ttl_y_nunca_antes_de_su_hora(tmp_path, monkeypatch, future_s,
                                                                                restart):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    q = Queue(make_cfg(tmp_path / "q"))
    clock = Clock(T0)
    api = FakeApi(post=[(500, b"no")])  # la API de parada no confirma: el marcador es lo único que decide
    client = RunPodClient(KEY, "abc123", transport=api)

    def new():
        return AutoStop(q, client, idle_s=10 ** 9, now=clock, sleep=lambda s: None)

    a = new()
    put(q, AID, T0 + future_s)
    ttl_s = 120 * MIN
    end = T0 + future_s + ttl_s + 600
    active_ticks = 0
    k = 0
    while T0 + k * 30 <= end:
        clock.t = T0 + k * 30
        if restart and clock.t >= T0 + future_s + ttl_s / 2 and a is not None:
            a, restart = new(), False  # un `autostop` nuevo a mitad del marcador
        res = a.tick()
        if res == "active":
            active_ticks += 1
            assert clock.t >= T0 + future_s  # nunca activo antes de su hora
        k += 1
        if future_s > 86400 and clock.t < T0 + future_s - 600:
            k = int((T0 + future_s - 600 - T0) // 30)  # salto: sin marcador vigente no hay nada que medir
    assert 0 < active_ticks * 30 <= ttl_s


# -- SC7: configuración -------------------------------------------------------------------------------------
def load(tmp_path, environ=None, file=None):
    root = tmp_path / "cfg"
    root.mkdir(exist_ok=True)
    if file is not None:
        (root / "config.json").write_text(json.dumps(file))
    return QueueConfig.load(root, environ or {})


@pytest.mark.parametrize("environ,file,ttl,warn", [
    ({}, None, None, False),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "45"}, None, 45.0, False),
    ({}, {"activity_ttl_minutes": 45}, 45.0, False),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "30"}, {"activity_ttl_minutes": 45}, 30.0, False),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "0"}, None, None, True),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "abc"}, None, None, True),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "inf"}, None, None, True),
    ({}, {"activity_ttl_minutes": True}, None, True),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "361"}, None, None, True),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "360"}, None, 360.0, False),
    ({"GPUQ_ACTIVITY_TTL_MINUTES": "0.5"}, None, None, True),
])
def test_sc7_configuracion_de_la_caducidad(tmp_path, environ, file, ttl, warn):
    cfg = load(tmp_path, environ, file)
    assert cfg.activity_ttl_minutes == ttl
    assert bool(cfg.activity_ttl_warning) is warn


def test_sc7_ttl_efectivo_en_autostop_valida_o_por_defecto(tmp_path):
    api = FakeApi()
    for ttl, eff in ((None, 120 * MIN), (45.0, 45 * MIN)):
        kw = {} if ttl is None else {"activity_ttl_minutes": ttl}
        q = Queue(make_cfg(tmp_path / f"q{ttl}", **kw))
        a = AutoStop(q, RunPodClient(KEY, "abc123", transport=api))
        assert a.activity_ttl_s == eff


def test_sc7_autostop_imprime_el_aviso(tmp_path, monkeypatch, capsys):
    from padel.gpuq import cli
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setenv("GPUQ_ACTIVITY_TTL_MINUTES", "999")
    assert cli.main(["autostop", "--once", "--root", str(tmp_path / "q")]) == 0
    assert "activity_ttl_minutes inválido" in capsys.readouterr().err


def test_sc7_config_sync_copia_solo_claves_ausentes_y_validas(tmp_path):
    root = tmp_path / "q"
    assert sync_env_to_file(root, {"GPUQ_ACTIVITY_TTL_MINUTES": "45"}) == ["activity_ttl_minutes"]
    assert json.loads((root / "config.json").read_text())["activity_ttl_minutes"] == 45.0
    assert sync_env_to_file(root, {"GPUQ_ACTIVITY_TTL_MINUTES": "90"}) == []  # no pisa lo escrito
    assert json.loads((root / "config.json").read_text())["activity_ttl_minutes"] == 45.0
    for i, bad in enumerate(("0", "abc", "inf", "361", "")):
        root2 = tmp_path / f"q{i}"
        assert sync_env_to_file(root2, {"GPUQ_ACTIVITY_TTL_MINUTES": bad}) == []
        assert not (root2 / "config.json").exists()


# -- SC8: el marcador aparece entre las dos comprobaciones ------------------------------------------------
def test_sc8_marcador_entre_la_primera_y_la_segunda_comprobacion_no_para_y_suelta_el_lock(env, monkeypatch):
    import fcntl

    from padel.gpuq import autostop as autostop_mod
    q, clock, api, client = env
    a = AutoStop(q, client, idle_s=30 * MIN, now=clock, sleep=lambda s: None)
    real = activity.active
    calls = []
    lock_held = []

    def spy(root, now, ttl_s):
        calls.append(1)
        if len(calls) == 2:  # segunda comprobación: ya con el lock tomado
            fd = os.open(root / "gpu.lock", os.O_RDWR)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    lock_held.append(False)
                except BlockingIOError:
                    lock_held.append(True)
            finally:
                os.close(fd)
            put(q, AID, now)  # aparece justo antes de leer
        return real(root, now, ttl_s)

    monkeypatch.setattr(autostop_mod.activity, "active", spy)
    clock.t += 30 * MIN
    assert a.tick() == "active"
    assert len(calls) == 2 and lock_held == [True] and api.posts == []
    fd = os.open(q.root / "gpu.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # libre al volver
    os.close(fd)


# -- SC14: documentación -------------------------------------------------------------------------------
def test_sc14_gpu_execution_documenta_los_marcadores_y_sus_residuales():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "architecture" / "GPU_EXECUTION.md").read_text()
    flat = " ".join(doc.split())
    assert "no cuentan como actividad" not in flat  # la afirmación vieja ya no está
    for needle in ("GPUQ_ACTIVITY_TTL_MINUTES", "120", "caducidad + inactividad", "a mano", "como trabajo de la cola",
                   "no entra en el ledger", "segunda comprobación", "padel` falso"):
        assert needle in flat, needle
    example = (Path(__file__).resolve().parents[1] / "configs" / "remote.env.example").read_text()
    assert re.search(r"(?m)^GPUQ_ACTIVITY_TTL_MINUTES=\s*(#.*)?$", example)
