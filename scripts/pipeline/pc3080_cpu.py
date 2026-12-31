"""Medidas largas de CPU en el Linux (WSL) del PC `pc3080`, lanzadas desde el Mac (T-319, ADR-050).

    .venv/bin/python scripts/pipeline/pc3080_cpu.py launch --minutes 90 -- scripts/experiments/sides_eval.py dev …
    .venv/bin/python scripts/pipeline/pc3080_cpu.py status RUN_ID
    .venv/bin/python scripts/pipeline/pc3080_cpu.py fetch RUN_ID
    .venv/bin/python scripts/pipeline/pc3080_cpu.py diag RUN_ID      # sólo lectura, tras un 82 inesperado

Lee `configs/remote.env` como `pc3080.py`, más PC3080_WSL_PYTHON. No reintenta ni relanza nada. Toda línea impresa
y todo fichero recogido se redactan. La página de uso, con los códigos de salida, es `docs/harness/PC_MEASURES.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

from padel.gpuq.remote import default_env_path, parse_env_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import pc3080 as pc
import pc3080_cpu_agent as agent

CONTROL_TIMEOUT_S = 45.0  # es lo que detecta el PC apagado: nunca más de 60 s
LAUNCH_TIMEOUT_S = agent.START_TIMEOUT_S + 60
# `diag` espera a `count` (30 s) y, además, a que arranquen la conexión, Python y `wsl.exe`; nunca más de 60 s
DIAG_TIMEOUT_S = agent.COUNT_TIMEOUT_S + 25
EXIT_BUSY, EXIT_VERSIONS, EXIT_CUT, EXIT_RUNNING, EXIT_BROKEN = 76, 79, 80, 81, 82
MAX_REAL_CODE = 69  # de 70 en adelante son códigos de esta orden
MAC_HINT = "puedes hacerla en el Mac"
AGAIN = "no se reanuda: hay que repetirla entera con otro launch"
AGENT_FILES = ("pc3080_cpu_agent.py", "pc3080_agent.py")


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # un argumento mal escrito es configuración (78), no el 2 de argparse
        raise pc.Fail(pc.EXIT_CONFIG, message)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="pc3080_cpu.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch", help="lanza una medida (tras `--`) y sale cuando ha arrancado")
    la.add_argument("--minutes", help="duración máxima, obligatoria: al cumplirse la corta el propio PC")
    sub.add_parser("status", help="en qué quedó una ejecución").add_argument("run_id")
    sub.add_parser("fetch", help="trae las salidas de una medida terminada").add_argument("run_id")
    sub.add_parser("diag", help="qué dejó una ejecución en el PC (sólo lectura)").add_argument("run_id")
    return p


def _session(environ, root: Path, control: float, transfer: float, *tools: str) -> tuple[pc.Session, str]:
    path = default_env_path(environ)
    if not path.is_file():
        raise pc.Fail(pc.EXIT_CONFIG, "falta remote.env (copia configs/remote.env.example)")
    env = parse_env_file(path)
    cfg = pc.load_config(env)
    wsl = env.get("PC3080_WSL_PYTHON", "")
    if not wsl:
        raise pc.Fail(pc.EXIT_CONFIG, "falta PC3080_WSL_PYTHON en remote.env")
    if (not pc.SAFE.fullmatch(wsl) or wsl.startswith("/") or "\\" in wsl or ":" in wsl
            or ".." in wsl.split("/")):
        raise pc.Fail(pc.EXIT_CONFIG, "PC3080_WSL_PYTHON tiene que ser relativo a la carpeta personal de Linux, "
                                      "sin `..` ni espacios")
    for tool in tools:
        if not shutil.which(tool):
            raise pc.Fail(pc.EXIT_CONFIG, f"no se encuentra `{tool}` en el PATH")
    return pc.Session(cfg, root, control, transfer), wsl if "/" in wsl else f"./{wsl}"


def _say(s: pc.Session, message: str, *, out: bool = False) -> None:
    s.say(f"pc3080-cpu: {message}", out=out)


def _local_dir(s: pc.Session, run_id: str) -> Path:
    return s.root / "runs" / "pc3080-cpu" / run_id


def _remote(s: pc.Session, run_id: str) -> tuple[str, str, str]:
    """(carpeta de la ejecución, agente subido, job.json), en el PC."""
    run, _, jobf = pc._paths(s.cfg, run_id)
    return run, jobf.removesuffix("job.json") + AGENT_FILES[0], jobf


def _marker(out: str, nonce: str) -> dict | None:
    return next((m for line in out.splitlines() if (m := pc.parse_marker(line, nonce))), None)


# --- launch -----------------------------------------------------------------------------------------------


def _upload(s: pc.Session, files: list[Path], run: str,
            unreachable: str = "la medida no se ha lanzado") -> None:
    """`mkdir` y `scp`: si algo falla aquí, no se ha lanzado nada."""
    try:
        s.control(pc.ssh_argv(s.cfg, pc.remote_cmd("mkdir", run)), "mkdir", s.control_timeout)
        rc, out = s.call(pc.scp_argv(s.cfg, [str(f) for f in files], f"{s.cfg.host}:{pc.scp_path(run)}/"),
                         s.transfer_timeout)
        if rc == 255:
            raise s.blocked("pc3080 no responde (subida)")
        if rc != 0:
            raise pc.Fail(pc.EXIT_PREPARE, f"ERROR preparación: scp de subida falló: {s.red(out)[:300]}")
    except pc.Fail as e:
        if e.code != pc.EXIT_BLOCKED:
            raise
        raise pc.Fail(e.code, f"{e.message}; {unreachable}; {MAC_HINT}") from None


def _cmd_launch(a: argparse.Namespace, cmd: list[str], root: Path, environ, control: float,
                transfer: float) -> int:
    # Todo lo que se puede negar, antes de conectar.
    try:
        agent.check_measure(cmd)
    except agent.Reject as e:
        raise pc.Fail(pc.EXIT_CONFIG, str(e)) from None
    if a.minutes is None or not re.fullmatch(r"[1-9]\d{0,6}", a.minutes, re.ASCII):
        raise pc.Fail(pc.EXIT_CONFIG, "falta --minutes N (entero >= 1): la duración máxima es obligatoria")
    s, wsl_python = _session(environ, root, control, transfer, "ssh", "scp", "git")
    if pc._git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise pc.Fail(pc.EXIT_CONFIG, "hay cambios sin commit o ficheros sin seguimiento: haz commit antes de lanzar")
    sha = pc._git(root, "rev-parse", "HEAD")
    run_id, minutes = pc.new_run_id(), int(a.minutes)
    local = _local_dir(s, run_id)
    local.mkdir(parents=True)
    # Antes de conectar: el identificador no se pierde con la conexión.
    (local / "launch.json").write_text(
        json.dumps({"run_id": run_id, "sha": sha, "minutes": minutes, "cmd": cmd}), encoding="utf-8")
    _say(s, f"run_id {run_id} (SHA {sha}, se corta a los {minutes} min)", out=True)

    run, agent_path, jobf = _remote(s, run_id)
    nonce = secrets.token_hex(8)
    job = {"run_id": run_id, "nonce": nonce, "run_dir": run, "base_dir": s.cfg.dir, "wsl_python": wsl_python,
           "sha": sha, "cmd": cmd, "limit_s": minutes * 60, "versions": agent.versions()}
    staging = Path(tempfile.mkdtemp(prefix="pc3080-cpu-"))
    try:
        (staging / "job.json").write_text(json.dumps(job), encoding="utf-8")
        for name in AGENT_FILES:
            shutil.copyfile(HERE / name, staging / name)
        pc._git(root, "bundle", "create", str(staging / "repo.bundle"), "HEAD")
        _upload(s, [staging / n for n in (*AGENT_FILES, "job.json", "repo.bundle")], run)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    unsure = f"no se sabe si arrancó; consúltalo con `status {run_id}`; {MAC_HINT}"
    try:
        rc, out = s.call(pc.ssh_argv(s.cfg, pc.remote_cmd(s.cfg.python, agent_path, "launch", jobf)),
                         max(LAUNCH_TIMEOUT_S, control))
    except pc.Fail as e:
        if e.code != pc.EXIT_BLOCKED:
            raise
        raise pc.Fail(e.code, f"blocked: pc3080 no responde: {unsure}") from None
    reply = _marker(out, nonce)
    if reply is None:
        if "can't open file" in out:  # lo único que asegura que el agente no se ejecutó
            raise pc.Fail(pc.EXIT_PREPARE, f"ERROR preparación: el agente no se pudo abrir; no se ha lanzado: "
                                           f"{s.red(out)[-300:]}")
        raise pc.Fail(pc.EXIT_BLOCKED, f"blocked: sin respuesta del agente (ssh {rc}): {s.red(out)[-300:]}; {unsure}")
    code, reason = reply.get("code"), s.red(str(reply.get("reason", "")))
    if code == 0:
        _say(s, f"arrancada. Consulta con `status {run_id}` y recoge con `fetch {run_id}`")
        return 0
    if code == EXIT_BUSY:
        raise pc.Fail(EXIT_BUSY, f"ocupado con otra medida o con un trabajo del runner: no se ha lanzado; {MAC_HINT}")
    if code == EXIT_VERSIONS:
        diff = "; ".join(reply.get("diff", []))
        raise pc.Fail(EXIT_VERSIONS, f"versiones distintas ({diff}): no se ha lanzado; {MAC_HINT}")
    if code == pc.EXIT_BLOCKED:
        raise pc.Fail(code, f"{reason}: {unsure}")
    if code == pc.EXIT_CONFIG:
        raise pc.Fail(code, reason)
    raise pc.Fail(pc.EXIT_PREPARE, f"ERROR preparación: {reason}; no se ha lanzado")


# --- status y fetch ---------------------------------------------------------------------------------------


def report(doc: dict) -> tuple[int, str]:
    """Código de salida y mensaje de lo que dice el PC de una ejecución."""
    state = doc.get("state")
    why = ""  # sólo en los 82: si hay resultado en el PC y, si lo hay, su motivo
    if doc.get("result") is False:
        why = "; no hay resultado en el PC"
    elif doc.get("reason"):
        why = f"; motivo: {str(doc['reason'])[:300]}"
    left, count = "", doc.get("leftover")
    if count:
        left = "; aviso: puede quedar algún proceso de la medida en el PC"
    elif count is None and state in ("done", "cut", "broken", "incomplete"):
        left = "; aviso: no se ha comprobado si quedan procesos de la medida: puede quedar alguno en el PC"
    if state == "done":
        rc = doc["rc"]
        if 0 <= rc <= MAX_REAL_CODE:
            return rc, f"terminada con código {rc}{left}"
        return 1, f"terminada con código {rc} (fuera de 0-{MAX_REAL_CODE}: se sale con 1){left}"
    if state == "running":
        return EXIT_RUNNING, "en curso"
    if state == "cut":
        return EXIT_CUT, f"cortada por tiempo: {AGAIN}{left}"
    if state == "broken":
        return EXIT_BROKEN, f"cortada (apagón o proceso muerto) o salida incompleta: {AGAIN}{why}{left}"
    if state == "incomplete":
        return EXIT_BROKEN, f"salida incompleta (el código cambió durante la medida): {AGAIN}{why}{left}"
    if state == "unknown":
        return EXIT_BROKEN, f"no consta que arrancara: {AGAIN}{why}"
    if state == "versions":
        return EXIT_VERSIONS, f"versiones distintas ({'; '.join(doc.get('diff', []))}): no arrancó; {MAC_HINT}"
    return pc.EXIT_PREPARE, f"ERROR preparación: {doc.get('reason', 'sin motivo')}; no arrancó"


def _query(s: pc.Session, run_id: str) -> dict:
    """Una sola llamada: el agente de esa ejecución dice en qué quedó."""
    _, agent_path, _ = _remote(s, run_id)
    nonce = secrets.token_hex(8)
    try:
        rc, out = s.call(pc.ssh_argv(s.cfg, pc.remote_cmd(s.cfg.python, agent_path, "status", nonce)),
                         s.control_timeout)
    except pc.Fail as e:
        if e.code != pc.EXIT_BLOCKED:
            raise
        raise pc.Fail(e.code, f"{e.message}; {MAC_HINT}") from None
    reply = _marker(out, nonce)
    if reply and isinstance(reply.get("status"), dict):
        return reply["status"]
    if rc == 255 or rc < 0:  # conexión perdida, o `ssh` muerto por una señal
        raise pc.Fail(pc.EXIT_BLOCKED, f"blocked: pc3080 no responde; {MAC_HINT}")
    if "can't open file" in out:  # no hay agente: esa ejecución nunca llegó al PC
        return {"state": "unknown"}
    raise pc.Fail(pc.EXIT_PREPARE, f"ERROR preparación: el agente terminó sin resultado: {s.red(out)[-300:]}")


def _checked_run_id(run_id: str) -> str:
    if not pc.RUN_ID.fullmatch(run_id):
        raise pc.Fail(pc.EXIT_CONFIG, "run_id inválido")
    return run_id


def _cmd_status(s: pc.Session, run_id: str) -> int:
    code, message = report(_query(s, run_id))
    _say(s, f"{run_id}: {message}", out=True)
    return code


def _diag_lines(doc: dict) -> list[str]:
    def shown(v) -> str:
        return "-" if v is None else {True: "sí", False: "no"}[v] if isinstance(v, bool) else str(v)

    lines = [f"launch.json: {shown(doc.get('launch'))}", f"result.json: {shown(doc.get('result'))}",
             f"leftover: {shown(doc.get('leftover'))}", f"salidas casan: {shown(doc.get('outputs_match'))}",
             f"run.lock: {shown(doc.get('run_lock'))}"]
    lines += [f"{name}: {f['bytes']} bytes, a {shown(f['t'])} s de launch.json"
              for name, f in doc.get("files", {}).items()]
    lines += [f"traza: {step}" for step in doc.get("trace", [])]
    lines += [f"{label}: {str(doc[key])[:300]}" for key, label in
              (("reason", "motivo"), ("wsl_err", "última línea de wsl.err"),
               ("supervisor_err", "última línea de supervisor.err")) if doc.get(key)]
    found = doc.get("processes")  # con texto explícito: un hueco no puede leerse como 0
    if found is None:
        why = doc.get("processes_reason")
        found = "no se pudo comprobar" + (f" (motivo: {str(why)[:300]})" if why else "")
    lines.append(f"procesos en Linux: {found}")
    return lines


def _cmd_diag(s: pc.Session, target: str) -> int:
    """Sube los agentes actuales a una carpeta nueva (la ejecución consultada lleva los suyos) y mira desde ella."""
    run, agent_path, _ = _remote(s, pc.new_run_id())
    staging = Path(tempfile.mkdtemp(prefix="pc3080-cpu-"))
    try:
        for name in AGENT_FILES:
            shutil.copyfile(HERE / name, staging / name)
        _upload(s, [staging / n for n in AGENT_FILES], run,
                "no se ha podido diagnosticar (la medida puede seguir viva)")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    nonce = secrets.token_hex(8)
    try:
        rc, out = s.call(pc.ssh_argv(s.cfg, pc.remote_cmd(s.cfg.python, agent_path, "diag", target, nonce)),
                         max(s.control_timeout, DIAG_TIMEOUT_S))
    except pc.Fail as e:
        if e.code != pc.EXIT_BLOCKED:
            raise
        raise pc.Fail(e.code, f"{e.message}; {MAC_HINT}") from None
    reply = _marker(out, nonce)
    if not reply or not isinstance(reply.get("diag"), dict):
        if rc == 255 or rc < 0:
            raise pc.Fail(pc.EXIT_BLOCKED, f"blocked: pc3080 no responde; {MAC_HINT}")
        raise pc.Fail(pc.EXIT_PREPARE, f"ERROR preparación: el diagnóstico terminó sin resultado: {s.red(out)[-300:]}")
    if not reply["diag"].get("exists"):
        _say(s, f"{target}: no existe esa ejecución en el PC")
        return EXIT_BROKEN
    for line in _diag_lines(reply["diag"]):
        _say(s, f"{target}: {s.red(line)}", out=True)
    return 0 if reply["diag"].get("processes") is not None else pc.EXIT_PREPARE


def _cmd_fetch(s: pc.Session, run_id: str) -> int:
    doc = _query(s, run_id)
    code, message = report(doc)
    if doc.get("state") != "done":
        _say(s, f"{run_id}: {message}")
        return code
    run, _, _ = _remote(s, run_id)
    local = _local_dir(s, run_id)
    local.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local) as tmp:
        try:
            rc, out = s.call(pc.scp_argv(s.cfg, [f"{s.cfg.host}:{pc.scp_path(run)}/out"], tmp + "/", True),
                             s.transfer_timeout)
        except pc.Fail as e:
            if e.code != pc.EXIT_BLOCKED:
                raise
            raise pc.Fail(e.code, f"{e.message}; repite `fetch {run_id}`; {MAC_HINT}") from None
        if rc == 255 or rc < 0:
            raise pc.Fail(pc.EXIT_BLOCKED, f"blocked: pc3080 no responde; repite `fetch {run_id}`; {MAC_HINT}")
        if rc != 0:
            raise pc.Fail(pc.EXIT_PREPARE, f"ERROR preparación: no se pudieron traer las salidas: "
                                           f"{s.red(out)[:200]}")
        folder = Path(tmp) / "out"
        if not agent.verify_outputs(folder, doc.get("outputs")):
            raise pc.Fail(EXIT_BROKEN, f"salida incompleta (tamaño o SHA-256 distintos): {AGAIN}")
        for name in agent.OUTPUTS:
            # `surrogateescape`: los bytes que no sean UTF-8 vuelven tal cual
            text = (folder / name).read_bytes().decode("utf-8", "surrogateescape")
            changed = doc["outputs"][name]["redactions"]
            if s.red.leaks(text):
                (folder / name).write_bytes(s.red(text).encode("utf-8", "surrogateescape"))
                changed = max(changed, 1)
            if changed:
                _say(s, f"aviso: {name} no es idéntico byte a byte (se han sustituido datos del PC; el original "
                        "se queda en el PC)")
            os.replace(folder / name, local / name)
    (local / "result.json").write_text(s.red(json.dumps(doc)), encoding="utf-8")
    _say(s, f"{run_id}: {message}; salidas en runs/pc3080-cpu/{run_id}/")
    return code


def main(argv: list[str] | None = None, *, root: Path | None = None, environ=os.environ,
         control_timeout: float = CONTROL_TIMEOUT_S, transfer_timeout: float = pc.TRANSFER_TIMEOUT_S) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    try:
        a = _parser().parse_args(argv)
        root = root or ROOT
        if a.cmd == "launch":
            return _cmd_launch(a, cmd, root, environ, control_timeout, transfer_timeout)
        if cmd:
            raise pc.Fail(pc.EXIT_CONFIG, "sobran argumentos tras `--`")
        run_id = _checked_run_id(a.run_id)
        s, _ = _session(environ, root, control_timeout, transfer_timeout, "ssh", "scp")
        return {"status": _cmd_status, "fetch": _cmd_fetch, "diag": _cmd_diag}[a.cmd](s, run_id)
    except pc.Fail as e:  # los mensajes ya van redactados o sólo nombran claves
        print(f"pc3080-cpu: {e.message}", file=sys.stderr, flush=True)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
