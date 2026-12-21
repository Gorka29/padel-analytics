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
from padel.gpuq.config import BudgetNotConfigured
from padel.gpuq.ledger import make_row
from padel.gpuq.runpod import RunPodClient, RunPodError
from padel.gpuq.spec import iso

KEY = "rpa_SENTINELKEY123456"
MIN = 60.0


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def pod_json(status="EXITED", **extra):
    return json.dumps({"id": "abc123", "status": status, **extra}).encode()


class FakeApi:
    """Transporte falso por método. `post`/`get`: listas de respuestas `(código, cuerpo)`, excepciones (se
    lanzan) o callables; se consumen en orden y la última se repite. `on_call(method)` se ejecuta antes de
    responder (adelanta el reloj, etc.). `mode` (T-214) = ok | 500 | urlerror."""

    def __init__(self, mode="ok", post=None, get=None, on_call=None):
        self.calls = []
        self.on_call = on_call
        self.script = {"POST": list(post) if post is not None else [(200, b"{}")],
                       "GET": list(get) if get is not None else [(200, pod_json())]}
        if mode == "500":
            self.script["POST"] = [(500, f"error interno {KEY}".encode())]
        elif mode == "urlerror":
            self.script["POST"] = [None]
        self.mode = mode

    @property
    def posts(self):
        return [c for c in self.calls if c[0] == "POST"]

    @property
    def gets(self):
        return [c for c in self.calls if c[0] == "GET"]

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body, timeout))
        if self.on_call:
            self.on_call(method)
        q = self.script[method]
        item = q.pop(0) if len(q) > 1 else q[0]
        if item is None:
            import urllib.error
            raise urllib.error.URLError(f"fallo con {headers['Authorization']}")
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
              "GPUQ_TOTAL_BUDGET_EUR"):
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
    assert a.tick() == "idle" and api.posts == []
    clock.t = t0 + 30 * MIN
    assert a.tick() == "stopped" and len(api.posts) == 1
    method, url, headers, _, _ = api.calls[0]
    assert method == "POST" and url.endswith("/pods/abc123/action")
    assert headers["Authorization"] == f"Bearer {KEY}" and KEY not in url
    a.tick()
    assert len(api.posts) == 1  # una sola parada
    stopped = json.loads((env[0].root / "autostop.json").read_text())
    assert "stopped_at" in stopped and KEY not in json.dumps(stopped)


def test_sc11_trabajo_en_running_nunca_para(env):
    a, clock, api = mk(env)
    q = env[0]
    (q.root / "running" / "J1").mkdir()
    for _ in range(240):  # 2 h en pasos de 30 s
        clock.t += 30
        assert a.tick() == "active"
    assert api.posts == []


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
    assert api.posts == []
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
        assert a.tick() == "busy" and api.posts == []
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
        if api.posts and first is None:
            first = step
    # la inactividad cuenta desde el primer tick que ve la cola vacía (51): nunca antes de fin + 30 min
    assert first == 51 + 30


def test_sc13_pendiente_bloqueado_no_mantiene_encendido(env):
    a, clock, api = mk(env)
    q = env[0]
    jid = q.submit(job("--sleep", "0", minutes=1))
    (q.root / "pending" / jid / "blocked.json").write_text('{"reason": "budget_exhausted"}')
    clock.t += 30 * MIN
    assert a.tick() == "stopped" and len(api.posts) == 1


def sc13_autostop(env, tmp_path, name, total):
    """Cola propia con el tope total `total` y un AutoStop con el reloj y la API falsos de la fixture."""
    _, clock, api, client = env
    q = Queue(make_cfg(tmp_path / name, total_budget_eur=total))
    return q, AutoStop(q, client, idle_s=30 * MIN, now=clock, sleep=lambda s: None), clock, api


def test_sc13_bloqueado_por_el_total_no_mantiene_encendido(env, tmp_path):
    """T-285 SC13 (i): un pendiente que el worker bloquea con `total_budget` deja parar el pod."""
    q, a, clock, api = sc13_autostop(env, tmp_path, "qt", 35.0)
    t = clock.t
    q.ledger.append(make_row("old", t - 3 * 86400, t - 3 * 86400 + 1, 1.0, 0.6, "done", "monotonic", 34.99))
    jid = q.submit(job("--sleep", "0", minutes=1))
    assert Worker(q).run_once() is None
    blocked = json.loads((q.root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "total_budget"
    clock.t += 30 * MIN
    assert a.tick() == "stopped" and len(api.posts) == 1


def test_sc13_ledger_perdido_no_mantiene_encendido(env, tmp_path):
    """SC13 (ii): con el ledger borrado el worker bloquea con `budget_not_configured` y el pod puede parar."""
    q, a, clock, api = sc13_autostop(env, tmp_path, "ql", 1000.0)
    done = q.submit(job(minutes=100))
    assert Worker(q).run_once() == done
    (q.root / "ledger.csv").unlink()
    jid = q.submit(job("--sleep", "0", minutes=1))
    with pytest.raises(BudgetNotConfigured):
        Worker(q).run_once()
    blocked = json.loads((q.root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "budget_not_configured" and "ledger" in blocked["invalid"]
    clock.t += 30 * MIN
    assert a.tick() == "stopped" and len(api.posts) == 1


def test_sc13_control_pendiente_sin_bloqueo_mantiene_encendido(env, tmp_path):
    q, a, clock, api = sc13_autostop(env, tmp_path, "qc", 35.0)
    q.submit(job("--sleep", "0", minutes=1))
    clock.t += 30 * MIN
    assert a.tick() == "active" and api.posts == []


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
                n = len(api.posts)
                a.tick()
                if len(api.posts) > n:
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


@pytest.mark.parametrize(("stdin", "flag", "pod", "expected"), [
    ("rpa_CLAVE\n", True, "INVALIDO!", "inválido"),  # la clave llegó por stdin: la comprobación de clave pasa
    ("\n", True, "abc123", "falta RUNPOD_API_KEY"),  # vacía: no se mira el entorno (que sí la tiene)
    ("", True, "abc123", "falta RUNPOD_API_KEY"),  # EOF
    ("rpa_OTRA\n", False, "INVALIDO!", "inválido"),  # sin el indicador: el entorno, como antes
])
def test_t218_autostop_api_key_stdin(env, monkeypatch, capsys, stdin, flag, pod, expected):
    import io
    q = env[0]
    monkeypatch.setenv("RUNPOD_POD_ID", pod)
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_DEL_ENTORNO")
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    argv = ["autostop", "--root", str(q.root), "--once", *(["--api-key-stdin"] if flag else [])]
    assert gpuq_cli.main(argv) == 0
    assert "disabled" in capsys.readouterr().out
    assert expected in json.loads((q.root / "autostop.json").read_text())["disabled"]


def test_t218_autostop_con_clave_por_stdin_y_sin_ella_en_el_entorno_arranca(env, monkeypatch, capsys):
    import io
    q = env[0]
    monkeypatch.setenv("RUNPOD_POD_ID", "abc123")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO("rpa_CLAVE\n"))
    assert gpuq_cli.main(["autostop", "--root", str(q.root), "--once", "--api-key-stdin"]) == 0
    assert "disabled" not in capsys.readouterr().out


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
    assert a.tick() == "stopped" and len(api.posts) == 1  # no hacen falta otros 30 min


def test_m1_json_anidado_en_la_retencion_no_tumba_el_tick_ni_la_parada(env, tmp_path):
    a, clock, api = mk(env)
    q = env[0]
    own = tmp_path / "pod" / "own"
    up = own / "20260101T000000-aaaaaaaa"
    up.mkdir(parents=True)
    (up / "upload.json").write_text("[" * 200000 + "]" * 200000)  # RecursionError al parsear
    object.__setattr__(q.config, "own_data_dir", own)
    clock.t += 31 * MIN
    assert a.tick() == "stopped" and len(api.posts) == 1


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


# -- T-220: parada por la API v2 (SC1–SC10, SC12) -------------------------------------------------
import fcntl
import shutil
import urllib.error

ENVKEY = "ENVSECRET_zzz999"
POST_URL = "https://api.runpod.io/v2/pods/abc123/action"
GET_URL = "https://api.runpod.io/v2/pods/abc123"


def lock_free(q) -> bool:
    fd = os.open(q.root / "gpu.lock", os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def mk2(tmp_path, **api_kw):
    q = Queue(make_cfg(tmp_path / "q"))
    clock = Clock()
    api = FakeApi(**api_kw)
    a = AutoStop(q, RunPodClient(KEY, "abc123", transport=api), idle_s=30 * MIN, now=clock,
                 sleep=lambda s: None)
    clock.t += 30 * MIN
    return a, q, clock, api


def last_error(q):
    return json.loads((q.root / "autostop.json").read_text()).get("last_error", "")


def test_sc1_post_y_get_exactos_y_stopped_retiene_el_lock(tmp_path):
    a, q, _clock, api = mk2(tmp_path)
    assert a.tick() == "stopped"
    assert [c[0] for c in api.calls] == ["POST", "GET"]
    m, url, headers, body, _ = api.calls[0]
    assert (m, url, body) == ("POST", POST_URL, b'{"action": "stop"}')
    assert headers == {"Authorization": f"Bearer {KEY}", "Accept": "application/json",
                       "Content-Type": "application/json"}
    m, url, headers, body, _ = api.calls[1]
    assert (m, url, body) == ("GET", GET_URL, None)
    assert headers == {"Authorization": f"Bearer {KEY}", "Accept": "application/json"}
    assert not lock_free(q)
    assert a.tick() == "stopped" and len(api.calls) == 2
    data = json.loads((q.root / "autostop.json").read_text())
    assert "stopped_at" in data and "last_error" not in data


def test_sc2_get_en_marcha_reintenta_con_el_lock_libre_hasta_confirmar(tmp_path):
    a, q, clock, api = mk2(tmp_path, get=[(200, pod_json("RUNNING")), (200, pod_json("RUNNING")),
                                          (200, pod_json("EXITED"))])
    t0, times, results = clock.t, [], []
    for s in range(0, 600, 30):
        clock.t = t0 + s
        n = len(api.posts)
        r = a.tick()
        if len(api.posts) > n:
            times.append(s)
            results.append(r)
            if r == "retry":
                assert lock_free(q)
        if r == "stopped":
            break
    assert results == ["retry", "retry", "stopped"]
    assert [b - a_ for a_, b in itertools.pairwise(times)] == [60, 120]
    assert not lock_free(q)


NOT_STOPPED = [pod_json(s) for s in ("PROVISIONING", "STARTING", "RUNNING", "ERROR", "TERMINATED",
                                     "exited", " EXITED", "NUEVO", "", None, 3, ["EXITED"])] + [
    b'{"id": "abc123"}', b'["EXITED"]', b'"EXITED"', b"", b"{roto", b'{"status": "\xff\xfe"}',
    b"[" * 200000 + b"]" * 200000]


@pytest.mark.parametrize("body", NOT_STOPPED, ids=lambda b: b[:40].decode("latin1"))
def test_sc3_cualquier_otro_status_cuenta_como_en_marcha(tmp_path, body):
    a, q, _clock, _api = mk2(tmp_path, get=[(200, body)])
    assert a.tick() == "retry"
    assert lock_free(q)
    assert "stopped_at" not in json.loads((q.root / "autostop.json").read_text())


@pytest.mark.parametrize("get", [urllib.error.URLError("sin red"), TimeoutError("lento"), (302, b""),
                                 (401, b"no"), (404, b"no"), (429, b"no"), (500, b"no")],
                         ids=str)
def test_sc4_get_fallido_reintenta(tmp_path, get):
    a, q, _clock, api = mk2(tmp_path, get=[get])
    assert a.tick() == "retry" and lock_free(q)
    assert len(api.gets) == 1


@pytest.mark.parametrize("post", [(400, b""), (401, b""), (404, b""), (429, b""), (500, b""),
                                  urllib.error.URLError("sin red")], ids=str)
def test_sc5_post_fallido_no_consulta(tmp_path, post):
    a, q, _clock, api = mk2(tmp_path, post=[post])
    assert a.tick() == "retry" and lock_free(q)
    assert len(api.posts) == 1 and api.gets == []


@pytest.mark.parametrize("get,expected", [((200, pod_json("EXITED")), "stopped"),
                                          ((200, pod_json("RUNNING")), "retry"),
                                          ((500, b"x"), "retry")])
def test_sc6_409_se_resuelve_con_el_get(tmp_path, get, expected):
    a, _q, _clock, api = mk2(tmp_path, post=[(409, b'{"error": "conflict"}')], get=[get])
    assert a.tick() == expected
    assert len(api.gets) == 1


@pytest.mark.parametrize("post,get,what", [((403, b"prohibido"), (200, pod_json()), "parar"),
                                           ((200, b"{}"), (403, b"prohibido"), "consultar")])
def test_sc7_403_queda_como_fallo_de_permisos(tmp_path, post, get, what):
    a, q, _clock, _api = mk2(tmp_path, post=[post], get=[get])
    assert a.tick() == "retry" and lock_free(q)
    err = last_error(q)
    assert "sin permisos" in err and "403" in err and what in err


CAUSES = {
    "500": {"post": [(500, b"x")]},
    "running": {"get": [(200, pod_json("RUNNING"))]},
    "red": {"post": [urllib.error.URLError("sin red")]},
}


@pytest.mark.parametrize("cause", CAUSES)
def test_sc8_diez_fallos_no_abandonan_y_la_espera_no_pasa_de_15_min(tmp_path, cause):
    a, _q, clock, api = mk2(tmp_path, **CAUSES[cause])
    t0, times = clock.t, []
    s = 0
    while len(times) < 10:
        clock.t = t0 + s
        n = len(api.posts)
        assert a.tick() in ("retry", "idle")
        if len(api.posts) > n:
            times.append(s)
        s += 30
    assert [b - a_ for a_, b in itertools.pairwise(times)] == [60, 120, 240, 480, 900, 900, 900, 900, 900]
    api.script["POST"] = [(200, b"{}")]
    api.script["GET"] = [(200, pod_json())]
    clock.t = t0 + s + 900
    assert a.tick() == "stopped"


def test_sc8_contador_enorme_no_desborda(tmp_path):
    a, _q, clock, api = mk2(tmp_path, post=[(500, b"x")])
    a.failures = 1500
    assert a.tick() == "retry"
    assert a.next_try - clock.t == 900
    api.script["POST"] = [(200, b"{}")]
    clock.t += 900
    assert a.tick() == "stopped"


@pytest.mark.parametrize("kind", ["pending", "running"])
def test_sc9_trabajo_entre_intentos_bloquea_y_exige_idle_completo(tmp_path, kind):
    a, q, clock, api = mk2(tmp_path, get=[(200, pod_json("RUNNING"))])
    assert a.tick() == "retry"
    clock.t += 5 * MIN
    path = q.root / "pending" / q.submit(job("--sleep", "0", minutes=1)) if kind == "pending" else (
        q.root / "running" / "J1")
    path.mkdir(exist_ok=True)
    n = len(api.posts)
    for _ in range(10):
        clock.t += 30
        assert a.tick() == "active"
    assert len(api.posts) == n
    shutil.rmtree(path)
    assert a.tick() == "idle"
    clock.t += 30 * MIN - 30
    assert a.tick() == "idle" and len(api.posts) == n
    clock.t += 30
    assert a.tick() == "retry" and len(api.posts) == n + 1


def test_sc10_la_espera_cuenta_desde_que_vuelve_la_llamada(tmp_path):
    box = {}
    a, _q, clock, api = mk2(tmp_path, get=[(200, pod_json("RUNNING"))],
                           on_call=lambda m: box["c"].__setattr__("t", box["c"].t + 60))
    box["c"] = clock
    starts, t_ret = [], None
    orig = api.on_call
    api.on_call = lambda m: (starts.append(clock.t) if m == "POST" else None, orig(m))
    for _ in range(60):
        n = len(api.posts)
        a.tick()
        if len(api.posts) > n:
            if t_ret is not None:
                assert starts[-1] >= t_ret + 60
            t_ret = clock.t
        clock.t += 30
        if len(starts) == 3:
            break
    assert len(starts) == 3


def test_sc12_la_clave_no_aparece_en_ninguna_salida(tmp_path, caplog, capsys):
    long_body = ("A" * 190 + KEY + "B" * 50).encode()
    scenarios = [
        {"post": [(500, long_body)]},
        {"post": [(403, long_body)]},
        {"post": [urllib.error.URLError(f"x {KEY}")]},
        {"get": [(200, pod_json("RUNNING", env={"SECRET": ENVKEY, "K": KEY}))]},
        {"get": [(200, pod_json(KEY + "x", env={"SECRET": ENVKEY}))]},
        {"get": [(500, long_body)]},
        {"get": [(200, b'{"env": {"S": "' + ENVKEY.encode() + b'"}')]},
    ]
    for i, sc in enumerate(scenarios):
        a, q, _clock, api = mk2(tmp_path / str(i), **sc)
        with caplog.at_level(logging.DEBUG):
            assert a.tick() == "retry"
        out = capsys.readouterr()
        blob = "\n".join([caplog.text, out.out, out.err, repr(a.client),
                          (q.root / "autostop.json").read_text(), *(c[1] for c in api.calls)])
        with pytest.raises(RunPodError) as ei:
            a.client.stop_pod()
        blob += str(ei.value) + repr(ei.value)
        assert KEY not in blob and ENVKEY not in blob, i
        caplog.clear()


# -- T-225: constancia de la parada antes del POST ---------------------------------------------------------
REQ_KEYS = ("stop_requested_at", "reason", "idle_minutes")


def _auto(q):
    return json.loads((q.root / "autostop.json").read_text())


def _req(d):
    return {k: d[k] for k in REQ_KEYS}


def _seen_at_post(q, seen, **api_kw):
    """FakeApi que, al llegar el POST, copia lo que hay en autostop.json (y la raíz)."""
    def on_call(m):
        if m == "POST":
            seen.append((_auto(q), sorted(p.name for p in q.root.iterdir())))
    return FakeApi(on_call=on_call, **api_kw)


def _mk225(tmp_path, api=None, clock=None, q=None):
    q = q or Queue(make_cfg(tmp_path / "q"))
    clock = clock or Clock()
    api = api or FakeApi()
    a = AutoStop(q, RunPodClient(KEY, "abc123", transport=api), idle_s=30 * MIN, now=clock,
                 sleep=lambda s: None)
    return a, q, clock, api


def _stop_with_fail(tmp_path, exc_method):
    q = Queue(make_cfg(tmp_path / "q"))
    clock = Clock()
    api = FakeApi(post=[SystemExit()] if exc_method == "POST" else None,
                  get=[SystemExit()] if exc_method == "GET" else None)
    a, q, clock, api = _mk225(tmp_path, api, clock, q)
    clock.t += 31.5 * MIN
    with pytest.raises(SystemExit):
        a.tick()
    return q, clock


def test_t225_sc1_constancia_antes_del_post(tmp_path):
    q = Queue(make_cfg(tmp_path / "q"))
    seen: list = []
    a, q, clock, _api = _mk225(tmp_path, _seen_at_post(q, seen), q=q)
    t0 = clock.t
    clock.t = t0 + 31.5 * MIN
    assert a.tick() == "stopped"
    (data, names), = seen
    assert data == {"stop_requested_at": iso(clock.t),
        "reason": "inactivo 30 min", "idle_minutes": 31.5}
    assert not any(n.startswith(".") and n.endswith(".tmp") for n in names)


@pytest.mark.parametrize("where", ["POST", "GET"])
def test_t225_sc2_si_el_proceso_muere_el_fichero_ya_esta(tmp_path, where):
    q, _clock = _stop_with_fail(tmp_path, where)
    d = _auto(q)
    assert set(d) == set(REQ_KEYS) and d["idle_minutes"] == 31.5 and KEY not in json.dumps(d)


def test_t225_sc3_rearranque_conserva_la_constancia(tmp_path):
    q, clock = _stop_with_fail(tmp_path, "POST")
    before = _req(_auto(q))
    a, q, _c, _ = _mk225(tmp_path, q=q)
    assert a.tick() == "idle"
    assert _req(_auto(q)) == before
    off = AutoStop(q, None, now=clock, sleep=lambda s: None, disabled_reason="falta RUNPOD_API_KEY")
    assert off.tick() == "disabled"
    d = _auto(q)
    assert _req(d) == before and d["disabled"] == "falta RUNPOD_API_KEY"
    a2, _, _, _ = _mk225(tmp_path, q=q)
    a2.tick()
    d = _auto(q)
    assert _req(d) == before and "disabled" not in d


@pytest.mark.parametrize("extra", [{"last_error": "x", "failures": 2}, {"stopped_at": "2027-01-01T00:00:00Z"}])
def test_t225_sc3_rearranque_conserva_last_error_y_stopped_at(tmp_path, extra):
    q = Queue(make_cfg(tmp_path / "q"))
    base = {"stop_requested_at": "2027-01-01T00:00:00Z", "reason": "inactivo 30 min", "idle_minutes": 30.0}
    (q.root / "autostop.json").write_text(json.dumps({**base, **extra, "otra": "x", "anidado": {"a": 1}}))
    off = AutoStop(q, None, now=Clock(), sleep=lambda s: None, disabled_reason="falta RUNPOD_API_KEY")
    off.tick()
    d = _auto(q)
    assert {k: d[k] for k in (*base, *extra)} == {**base, **extra}
    assert "otra" not in d and "anidado" not in d and d["disabled"]


@pytest.mark.parametrize("old", [{"stopped_at": "2026-01-01T00:00:00Z"},
                                 {"last_error": "viejo", "failures": 3, "updated_at": "x"}])
def test_t225_sc4_otra_solicitud_reemplaza_la_anterior(tmp_path, old):
    q = Queue(make_cfg(tmp_path / "q"))
    (q.root / "autostop.json").write_text(json.dumps(
        {"stop_requested_at": "2026-01-01T00:00:00Z", "reason": "viejo", "idle_minutes": 1, **old}))
    seen: list = []
    a, q, clock, _api = _mk225(tmp_path, _seen_at_post(q, seen), q=q)
    clock.t += 3600 + 30 * MIN
    a.tick()
    (data, _), = seen
    assert data["stop_requested_at"] != "2026-01-01T00:00:00Z" and data["reason"] == "inactivo 30 min"
    assert not {"stopped_at", "last_error", "failures"} & set(data)


@pytest.mark.parametrize(("kw", "res"), [
    ({"post": [(403, b"no")]}, "retry"), ({"post": [(500, b"no")]}, "retry"),
    ({"post": [None]}, "retry"), ({"get": [(403, b"no")]}, "retry"), ({"get": [(500, b"no")]}, "retry"),
    ({"get": [(200, pod_json("RUNNING"))]}, "retry"), ({}, "stopped")])
def test_t225_sc5_fichero_final(tmp_path, kw, res):
    a, q, clock, _api = _mk225(tmp_path, FakeApi(**kw))
    clock.t += 31.5 * MIN
    assert a.tick() == res
    d = _auto(q)
    assert set(REQ_KEYS) <= set(d) and d["idle_minutes"] == 31.5 and KEY not in json.dumps(d)
    if res == "retry":
        assert {"last_error", "failures", "updated_at"} <= set(d) and "stopped_at" not in d
    else:
        assert "stopped_at" in d and "last_error" not in d


def test_t225_sc6_fallo_al_escribir_no_impide_parar(tmp_path, monkeypatch, caplog):
    q = Queue(make_cfg(tmp_path / "q"))
    old = {"stopped_at": "2026-01-01T00:00:00Z"}
    (q.root / "autostop.json").write_text(json.dumps(old))
    seen: list = []
    a, q, clock, api = _mk225(tmp_path, _seen_at_post(q, seen), q=q)

    def boom(*_a, **_k):
        raise OSError("disco lleno")
    monkeypatch.setattr(os, "replace", boom)
    clock.t += 31 * MIN
    with caplog.at_level(logging.WARNING):
        assert a.tick() == "stopped"
    assert len(api.posts) == 1 and seen[0][0] == old
    assert "no se pudo escribir autostop.json" in caplog.text


def test_t225_sc8_la_clave_no_esta_en_el_fichero_ni_en_logs(tmp_path, caplog, capsys):
    q = Queue(make_cfg(tmp_path / "q"))
    seen: list = []
    api = _seen_at_post(q, seen, post=[(500, f"error {KEY}".encode())])
    a, q, clock, api = _mk225(tmp_path, api, q=q)
    clock.t += 31 * MIN
    with caplog.at_level(logging.DEBUG):
        a.tick()
    out = capsys.readouterr()
    assert KEY not in json.dumps(seen) + (q.root / "autostop.json").read_text() + caplog.text + out.out + out.err
