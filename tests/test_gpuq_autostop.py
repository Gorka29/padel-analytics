"""T-214: SC10–SC15 (parada por inactividad con reloj y API falsos, sin hilos ni sleep real)."""

import itertools
import json
import logging
import os
import threading

import pytest
from gpuq_helpers import job, make_cfg, wait_for

from padel.gpuq import Queue, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.autostop import AutoStop
from padel.gpuq.runpod import RunPodClient, RunPodError

KEY = "rpa_SENTINELKEY123456"
MIN = 60.0


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeApi:
    """Transporte falso: registra las llamadas; `mode` = ok | 500 | urlerror."""

    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body, timeout))
        if self.mode == "urlerror":
            import urllib.error
            raise urllib.error.URLError(f"fallo con {headers['Authorization']}")
        if self.mode == "500":
            return 500, f"error interno {KEY}".encode()
        return 200, b"{}"


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR"):
        monkeypatch.delenv(k, raising=False)
    q = Queue(make_cfg(tmp_path / "q"))
    clock, api = Clock(), FakeApi()
    client = RunPodClient(KEY, "abc123", transport=api)
    return q, clock, api, client


def mk(env, idle_min=30):
    q, clock, api, client = env
    return AutoStop(q, client, idle_s=idle_min * MIN, now=clock, sleep=lambda s: None), clock, api


def test_sc10_para_a_los_30_min_exactos(env):
    a, clock, api = mk(env)
    t0 = clock.t
    clock.t = t0 + 30 * MIN - 1
    assert a.tick() == "idle" and api.calls == []
    clock.t = t0 + 30 * MIN
    assert a.tick() == "stopped" and len(api.calls) == 1
    method, url, headers, _, _ = api.calls[0]
    assert method == "POST" and url.endswith("/pods/abc123/stop")
    assert headers["Authorization"] == f"Bearer {KEY}" and KEY not in url
    a.tick()
    assert len(api.calls) == 1  # una sola parada
    stopped = json.loads((env[0].root / "autostop.json").read_text())
    assert "stopped_at" in stopped and KEY not in json.dumps(stopped)


def test_sc11_trabajo_en_running_nunca_para(env):
    a, clock, api = mk(env)
    q = env[0]
    (q.root / "running" / "J1").mkdir()
    for _ in range(240):  # 2 h en pasos de 30 s
        clock.t += 30
        assert a.tick() == "active"
    assert api.calls == []


def test_sc11_lock_tomado_por_un_worker_real_no_para_y_el_trabajo_termina(env):
    a, clock, api = mk(env, idle_min=1)
    q = env[0]
    jid = q.submit(job("--sleep", "0.6", minutes=100))
    w = Worker(q)
    th = threading.Thread(target=w.run_once, daemon=True)
    th.start()
    wait_for(lambda: (q.root / "running" / jid).exists())
    for _ in range(240):
        clock.t += 30
        assert a.tick() in ("active", "busy")
    th.join(20)
    assert api.calls == []
    res = json.loads((q.root / "done" / jid / "result.json").read_text())
    assert res["signal"] is None


def test_sc11_lock_ocupado_sin_running_devuelve_busy(env):
    import fcntl
    a, clock, api = mk(env)
    q = env[0]
    fd = os.open(q.root / "gpu.lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        clock.t += 31 * MIN
        assert a.tick() == "busy" and api.calls == []
    finally:
        os.close(fd)


def test_sc12_parada_no_antes_de_fin_de_trabajo_mas_n(env):
    a, clock, api = mk(env)
    q = env[0]
    t0 = clock.t
    jid = q.submit(job("--sleep", "0", minutes=1))
    first = None
    for step in range(200):  # ticks cada minuto, 200 min
        clock.t = t0 + step * MIN
        if step == 50:  # el trabajo termina a los 50 min
            os.rename(q.root / "pending" / jid, q.root / "running" / jid)
        if step == 51:
            os.rename(q.root / "running" / jid, q.root / "done" / jid)
        a.tick()
        if api.calls and first is None:
            first = step
    # la inactividad cuenta desde el primer tick que ve la cola vacía (51): nunca antes de fin + 30 min
    assert first == 51 + 30


def test_sc13_pendiente_bloqueado_no_mantiene_encendido(env):
    a, clock, api = mk(env)
    q = env[0]
    jid = q.submit(job("--sleep", "0", minutes=1))
    (q.root / "pending" / jid / "blocked.json").write_text('{"reason": "budget_exhausted"}')
    clock.t += 30 * MIN
    assert a.tick() == "stopped" and len(api.calls) == 1


def test_sc14_api_con_error_reintenta_con_espera_exponencial_y_sin_filtrar_la_clave(
        tmp_path, monkeypatch, caplog, capsys):
    for mode in ("500", "urlerror"):
        q = Queue(make_cfg(tmp_path / f"q{mode}"))
        clock, api = Clock(), FakeApi(mode)
        client = RunPodClient(KEY, "abc123", transport=api)
        a = AutoStop(q, client, idle_s=30 * MIN, now=clock, sleep=lambda s: None)
        t0 = clock.t
        times = []
        with caplog.at_level(logging.DEBUG):
            for s in range(0, 3 * 3600, 30):
                clock.t = t0 + s
                n = len(api.calls)
                a.tick()
                if len(api.calls) > n:
                    times.append(s)
        gaps = [b - a_ for a_, b in itertools.pairwise(times)]
        assert times[0] == 30 * MIN
        assert gaps[0] >= 60 and gaps == sorted(gaps) and max(gaps) <= 900
        assert gaps[-1] == 900 and gaps[1] > gaps[0]
        out = capsys.readouterr()
        blob = "\n".join([caplog.text, out.out, out.err, repr(client),
                          (q.root / "autostop.json").read_text()])
        assert KEY not in blob
        with pytest.raises(RunPodError) as ei:
            client.stop_pod()
        assert KEY not in str(ei.value)
        caplog.clear()


def test_sc14_la_clave_no_va_en_la_url(env):
    api = FakeApi()
    RunPodClient(KEY, "abc123", transport=api).stop_pod()
    assert KEY not in api.calls[0][1]


def test_sc15_sin_pod_id_desactiva_y_avisa(env, monkeypatch, capsys, tmp_path):
    q = env[0]
    clock = env[1]
    a = AutoStop(q, None, idle_s=30 * MIN, now=clock, sleep=lambda s: None,
                 disabled_reason="falta RUNPOD_POD_ID")
    clock.t += 5 * 3600
    assert a.tick() == "disabled"
    data = json.loads((q.root / "autostop.json").read_text())
    assert data["disabled"] == "falta RUNPOD_POD_ID"
    monkeypatch.setenv("GPUQ_ROOT", str(q.root))
    gpuq_cli.main(["status", "--root", str(q.root)])
    assert "AVISO: parada por inactividad desactivada: falta RUNPOD_POD_ID" in capsys.readouterr().out


def test_cli_autostop_sin_variables_queda_desactivado(env, monkeypatch, capsys):
    q = env[0]
    for k in ("RUNPOD_POD_ID", "RUNPOD_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert gpuq_cli.main(["autostop", "--root", str(q.root), "--once"]) == 0
    assert "disabled" in capsys.readouterr().out
    assert "falta RUNPOD_POD_ID" in json.loads((q.root / "autostop.json").read_text())["disabled"]


def test_idle_invalido_usa_30_min_con_aviso(tmp_path, monkeypatch):
    from padel.gpuq import QueueConfig
    monkeypatch.setenv("GPUQ_IDLE_STOP_MINUTES", "0")
    cfg = QueueConfig.load(tmp_path)
    assert cfg.idle_stop_minutes is None and "30" in cfg.idle_stop_warning
    monkeypatch.setenv("GPUQ_IDLE_STOP_MINUTES", "abc")
    assert QueueConfig.load(tmp_path).idle_stop_minutes is None
    monkeypatch.setenv("GPUQ_IDLE_STOP_MINUTES", "5")
    assert QueueConfig.load(tmp_path).idle_stop_minutes == 5.0
    q = Queue(make_cfg(tmp_path / "q2"))
    assert AutoStop(q, None).idle_s == 30 * MIN


def test_runpod_client_valida_pod_id_y_repr():
    with pytest.raises(ValueError):
        RunPodClient(KEY, "../x")
    assert KEY not in repr(RunPodClient(KEY, "abc"))


# -- ronda de revisión 1 ---------------------------------------------------------------------------
def test_m4_busy_no_reinicia_la_inactividad(env):
    import fcntl
    a, clock, api = mk(env)
    q = env[0]
    fd = os.open(q.root / "gpu.lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    clock.t += 31 * MIN
    assert a.tick() == "busy"
    os.close(fd)  # el worker ocioso soltó el lock: no había trabajo real
    clock.t += 30
    assert a.tick() == "stopped" and len(api.calls) == 1  # no hacen falta otros 30 min


def test_m1_json_anidado_en_la_retencion_no_tumba_el_tick_ni_la_parada(env, tmp_path):
    a, clock, api = mk(env)
    q = env[0]
    own = tmp_path / "pod" / "own"
    up = own / "20260101T000000-aaaaaaaa"
    up.mkdir(parents=True)
    (up / "upload.json").write_text("[" * 200000 + "]" * 200000)  # RecursionError al parsear
    object.__setattr__(q.config, "own_data_dir", own)
    clock.t += 31 * MIN
    assert a.tick() == "stopped" and len(api.calls) == 1


def test_m1_run_sobrevive_a_una_excepcion_del_tick(env, caplog):
    a, _, _ = mk(env)
    calls = []

    def boom():
        calls.append(1)
        raise RuntimeError("fallo inesperado")

    class Stop(Exception):
        pass

    def sleep(s):
        if len(calls) >= 3:
            raise Stop

    a.tick = boom
    a.sleep = sleep
    with caplog.at_level(logging.ERROR), pytest.raises(Stop):
        a.run()
    assert len(calls) == 3 and "fallo inesperado" in caplog.text


def test_nota_disabled_se_limpia_al_arrancar_habilitado(env):
    a, _, _ = mk(env)
    q = env[0]
    (q.root / "autostop.json").write_text(json.dumps({"disabled": "falta RUNPOD_API_KEY"}))
    assert a.tick() == "idle"
    assert "disabled" not in json.loads((q.root / "autostop.json").read_text())


def test_autostop_json_hostil_muy_anidado_no_rompe_el_tick(env):
    a, _, _ = mk(env)
    q = env[0]
    (q.root / "autostop.json").write_text("[" * 100000 + "]" * 100000)
    assert a.tick() == "idle"
    assert a.tick() == "idle"


def test_low1_barrido_incompleto_registra_borrados_y_fallos(env, tmp_path, monkeypatch, caplog):
    from padel.gpuq import autostop as autostop_mod
    a, _, _ = mk(env)
    object.__setattr__(env[0].config, "own_data_dir", tmp_path / "own")

    def fake_sweep(cfg, now, dry_run=False, errors=None):
        errors.append("20260101T000000-aaaaaaaa: fallo simulado")
        return ["20260101T000000-bbbbbbbb"]

    monkeypatch.setattr(autostop_mod, "sweep_config", fake_sweep)
    with caplog.at_level(logging.INFO):
        a._sweep()
    msgs = [r.getMessage() for r in caplog.records]
    assert any("borrado 20260101T000000-bbbbbbbb" in m for m in msgs)
    assert any("barrido incompleto" in m and "20260101T000000-aaaaaaaa" in m for m in msgs)
