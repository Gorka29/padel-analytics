"""Repartidor de carriles (`lanes.py run`): lanza en paralelo pasos de `/sprint next --item X --row R`.

La decisión de qué hace cada carril es de `lanes_core` (pura). Aquí va la E/S: el bloqueo de la carpeta
principal, la foto, los procesos `claude -p` de cada carril, los logs, el ledger, los avisos y el aparcamiento.

Variables de entorno (las compartidas con `dev_loop.sh` significan lo mismo):
  LANES, POLL (`lanes.count`, `lanes.poll`), STALL_ROUNDS (`lanes.stallRounds`), PARK_SLEEP (900),
  PARK_MAX_CHECKS (0 = sin límite), LIMIT_SLEEP (1800), MAX_FAILS (2),
  WEEKLY_TURN_BUDGET, PERMISSION_MODE (acceptEdits), MODEL, NOTIFY_CMD, NTFY_TOPIC, ALLOW_TAGS,
  AUTH_PROBE_CMD (`claude auth status`), SNAPSHOT_CMD (orden de shell que imprime la foto JSON) y CLAUDE_BIN.

  ITER_TIMEOUT (3600): en el repartidor es el plazo SIN PROGRESO de un paso (no un tope absoluto como en
  `dev_loop.sh`): hay progreso si el log crece o cambia el estado git del carril; cada uno renueva el plazo.
  STEP_MAX (4 × ITER_TIMEOUT, >= ITER_TIMEOUT): tope absoluto de un paso, haya progreso o no.
  MAX_CUTS (6): cortes seguidos con progreso comprometido (la rama de la tarea avanzó) tras los que se aparta
  la tarea; esos cortes no cuentan para MAX_FAILS.
  KILL_GRACE (10): segundos entre el INT y el KILL de un paso que vence ITER_TIMEOUT o que se corta al salir.
  HOLD_MAX (2 × ITER_TIMEOUT): segundos que puede durar el freno tras un merge (esperando el CI de la base) antes
  de aparcar con aviso; el motivo lleva el último error de fetch o el estado de la base. También es el tope de la
  espera al CI de un PR abierto (fila 23) cuando no hay nada más que lanzar: esa espera no cuenta como vuelta
  parada ni aparca, mira cada POLL y relanza en cuanto el CI termina.

Salidas: 0 STOP; 1 error de arranque; 3 presupuesto semanal; 4 aparcado sin cambios tras PARK_MAX_CHECKS;
6 bloqueo ocupado o perdido; 128 + señal al cortarlo: 130 SIGINT (Ctrl-C), 143 SIGTERM, 129 SIGHUP.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import harnesslib as hl
import lanes
import lanes_core as core
import ledger
import sprint_lock

TICK = 0.2  # s máximos entre comprobaciones mientras se espera
POLL_MIN = 0.01  # mínimo de POLL y de `lanes.poll`
EXIT_STOP, EXIT_BUDGET, EXIT_PARK, EXIT_LOCK = 0, 3, 4, 6
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# Veredictos que cuentan como fallo de la tarea: `idle` y `locked` de un carril se relanzarían sin fin si no
# contaran. `stale` lleva su propia cuenta (sólo seguidas y con la misma huella; ver `finish`).
FAIL_VERDICTS = ("blocked", "failed", "idle", "locked")
PASSTHROUGH = {"4": ["--add", "needs-human"], "13b": ["--ready"]}
_TASK_BRANCH = re.compile(r"^task/(T-\d+)")


def _number(env, name: str, default, cast=float, minimum: float = 0):
    raw = env.get(name, "")
    if raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError:
        raise hl.Refusal("usage", f"{name} debe ser un número (recibido «{raw}»)") from None
    if value < minimum:
        raise hl.Refusal("usage", f"{name} debe ser >= {minimum} (recibido «{raw}»)")
    return value


@dataclass
class Knobs:
    """Parámetros del bucle, de la configuración y del entorno."""

    poll: float
    park_sleep: float
    park_max_checks: int
    limit_sleep: float
    iter_timeout: float
    hold_max: float
    max_fails: int
    stall_rounds: int
    weekly_budget: int | None
    permission_mode: str
    model: str
    auth_probe: str
    snapshot_cmd: str
    claude_bin: str
    kill_grace: float
    step_max: float = 14400.0
    max_cuts: int = 6

    @classmethod
    def from_env(cls, env, cfg: dict) -> Knobs:
        lc = hl.lanes_config(cfg)
        if lc["poll"] < POLL_MIN:
            raise hl.Refusal("usage", f"lanes.poll debe ser >= {POLL_MIN} (recibido «{lc['poll']:g}»)")
        budget = _number(env, "WEEKLY_TURN_BUDGET", None, int, 1)
        iter_timeout = _number(env, "ITER_TIMEOUT", 3600.0, float, 0.01)
        step_max = _number(env, "STEP_MAX", 4 * iter_timeout, float, 0.01)
        if step_max < iter_timeout:
            raise hl.Refusal("usage", f"STEP_MAX ({step_max:g}) debe ser >= ITER_TIMEOUT ({iter_timeout:g})")
        return cls(
            poll=_number(env, "POLL", lc["poll"], float, POLL_MIN),
            park_sleep=_number(env, "PARK_SLEEP", 900.0),
            park_max_checks=_number(env, "PARK_MAX_CHECKS", 0, int),
            limit_sleep=_number(env, "LIMIT_SLEEP", 1800.0),
            iter_timeout=iter_timeout,
            hold_max=_number(env, "HOLD_MAX", 2 * iter_timeout, float, 0.01),
            max_fails=_number(env, "MAX_FAILS", 2, int, 1),
            stall_rounds=_number(env, "STALL_ROUNDS", lc["stallRounds"], int, 1),
            weekly_budget=budget,
            permission_mode=env.get("PERMISSION_MODE") or "acceptEdits",
            model=env.get("MODEL", ""),
            auth_probe=env.get("AUTH_PROBE_CMD") or "claude auth status",
            snapshot_cmd=env.get("SNAPSHOT_CMD", ""),
            claude_bin=env.get("CLAUDE_BIN") or "claude",
            kill_grace=_number(env, "KILL_GRACE", 10.0),
            step_max=step_max,
            max_cuts=_number(env, "MAX_CUTS", 6, int, 1),
        )


@dataclass
class LaneProc:
    """Un paso en curso en el carril `k`."""

    k: int
    cand: core.Candidate
    popen: subprocess.Popen
    started: float
    log: Path
    lane: Path
    step: str
    fps: dict[str, str | None] = field(default_factory=dict)
    int_sent: float | None = None
    timed_out: bool = False
    last_progress: float = 0.0  # última vez que el log creció o cambió el estado git del carril
    log_size: int = 0
    lane_state: str | None = None  # huella (HEAD + `status --porcelain`) del carril en la última muestra
    lane_checked: float = 0.0
    state_err_logged: bool = False
    branch0: dict[str, str] = field(default_factory=dict)  # SHA de las ramas `task/*` al lanzar
    cut_reason: str | None = None  # "idle" | "max"


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def _signal(p: LaneProc, sig: int) -> None:
    """Señal al grupo del paso (cada `claude` arranca en su propia sesión); si no, al proceso."""
    try:
        os.killpg(p.popen.pid, sig)
    except (ProcessLookupError, PermissionError):
        try:
            p.popen.send_signal(sig)
        except ProcessLookupError:
            pass


class Dispatcher:
    """Estado y bucle del repartidor. `loop()` devuelve el código de salida."""

    def __init__(self, root: Path, cfg: dict, count: int, allow: str, knobs: Knobs, env, token: str):
        self.root, self.cfg, self.count, self.allow, self.k, self.env = root, cfg, count, allow, knobs, env
        self.token = token
        self.state_dir = root / ".harness"
        self.logs = self.state_dir / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.lock = self.state_dir / "sprint.lock"
        self.ledger = self.state_dir / "ledger.csv"
        self.blocked = self.state_dir / "BLOCKED.md"
        self.st = core.DispatchState(running={}, parked={})
        self.procs: dict[int, LaneProc] = {}
        self.n = 0
        self.stall = 0
        self.stall_fp: str | None = None
        self.fails: dict[str, tuple[int, str | None]] = {}
        self.stales: dict[str, tuple[int, str | None]] = {}
        self.cuts: dict[str, int] = {}  # cortes seguidos con progreso comprometido por tarea
        self.park_why: dict[str, str] = {}
        self.pending_park: set[str] = set()
        self.last_result: dict[str, str] = {}
        self.human_notified: set[tuple[int, str]] = set()  # (PR, cabeza) ya avisados por `needs-human`
        self.last_snap_error: str | None = None
        self.shas: dict[str, str] | None = None  # ramas de tarea leídas con la última foto buena
        self.last_facts: dict = {}  # `facts` de la última foto buena (para `BLOCKED.md`)
        self.merge_pending = False
        self.hold_since: float | None = None  # desde cuándo espera el CI de la base tras el merge
        self.hold_reason = "el CI de la base aún no ha terminado"
        self.ci_prs: list = []  # PR con checks pendientes de la última foto (fila 23)
        self.ci_since: float | None = None  # desde cuándo sólo queda esperar ese CI
        self.ci_logged: list = []
        self.mode = "run"  # run | park | auth
        self.park_fp: str | None = None
        self.park_checks = 0
        self.next_check = 0.0
        self.interrupted = False
        self.signum = signal.SIGINT
        self.stopping = False
        self.budget_hit = False
        self.release_lock = True

    # ------------------------------------------------------------ utilidades

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            with (self.state_dir / "lanes.log").open("a") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def notify(self, title: str, msg: str) -> None:
        """Igual que `notify()` de `dev_loop.sh`; un fallo se anota y nunca para el bucle."""
        cmd = self.env.get("NOTIFY_CMD", "")
        try:
            if cmd:
                if subprocess.run([cmd, title, msg], check=False, capture_output=True, timeout=60).returncode != 0:
                    self.log("  AVISO: NOTIFY_CMD falló")
            elif shutil.which("osascript"):
                script = ['-e', 'on run argv', '-e', ('display notification (item 2 of argv) with title '
                          '(item 1 of argv) sound name "Glass"'), '-e', 'end run']
                if subprocess.run(["osascript", *script, title, msg], check=False, capture_output=True,
                                  timeout=60).returncode != 0:
                    self.log("  AVISO: osascript no pudo notificar")
        except (OSError, subprocess.SubprocessError) as e:
            self.log(f"  AVISO: no pude notificar ({e})")
        topic = self.env.get("NTFY_TOPIC", "")
        if topic and shutil.which("curl"):
            try:
                rc = subprocess.run(["curl", "-fsS", "-m", "15", "-H", "Title: padel-analytics harness",
                                     "--data-binary", f"{title}: {msg}", f"https://ntfy.sh/{topic}"],
                                    check=False, capture_output=True, timeout=30).returncode
            except (OSError, subprocess.SubprocessError):
                rc = 1
            if rc != 0:
                self.log("  AVISO: ntfy.sh no respondió")

    def git_out(self, *args: str) -> str:
        return self.git_run(*args)[1]

    def git_run(self, *args: str) -> tuple[int, str, str]:
        """(código, stdout, stderr) de git en la carpeta principal; un fallo al lanzarlo es el código -1."""
        try:
            p = subprocess.run(["git", "-C", str(self.root), *args], check=False, capture_output=True, text=True,
                               timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            return -1, "", str(e)
        return p.returncode, p.stdout, p.stderr

    def keys_of(self, c: core.Candidate) -> list[str]:
        """Tareas del candidato; uno sin tareas (p. ej. el PO sin elementos) cuenta como `fila-<fila>`."""
        return sorted(c.keys) or [f"fila-{c.row}"]

    @staticmethod
    def fp_of(key: str, item_fps: dict[str, str], gfp: str) -> str | None:
        return gfp if key.startswith("fila-") else item_fps.get(key)

    # ------------------------------------------------------------ arranque

    def prepare_main(self) -> None:
        """Carpeta principal separada en el `origin/main` recién traído (los carriles abren las ramas).

        Así la foto se toma con el mismo código que usan los carriles. Antes comprueba que es seguro: sin cambios
        rastreados y sin commits que sólo alcance su HEAD separado (se perderían de vista); si no, `Refusal`.
        """
        status = subprocess.run(["git", "-C", str(self.root), "status", "--porcelain", "--untracked-files=no"],
                                check=False, capture_output=True, text=True)
        if status.returncode != 0:
            raise hl.Refusal("git", (status.stderr or "").strip() or "git status falló")
        if status.stdout.strip():
            raise hl.Refusal("dirty", "la carpeta principal tiene cambios rastreados sin confirmar: commit o stash")
        branch = self.git_out("branch", "--show-current").strip()
        if not branch and lanes._git(self.root, "rev-list", "-n1", "HEAD", "--not", "--exclude=HEAD",
                                     "--all").strip():
            raise hl.Refusal("dirty", "la carpeta principal tiene commits sin rama en HEAD separado: crea una rama")
        lanes.fetch_origin(self.root)
        lanes._git(self.root, "switch", "-q", "--detach", "origin/main")
        sha = self.git_out("rev-parse", "--short=7", "HEAD").strip()
        self.log(f"Carpeta principal: separada en origin/main ({sha})" + (f"; suelto la rama {branch}" if branch
                                                                          else ""))

    # ------------------------------------------------------------ foto

    def snapshot_argv(self) -> list[str]:
        """Orden de la foto: lleva `--allow` y las tareas apartadas (`--parked`, T-260)."""
        cmd = [str(self.root / ".venv/bin/python"), str(self.root / "scripts/harness/snapshot.py"), "--json"]
        cmd += ["--allow", self.allow] if self.allow else []
        parked = core.parked_tasks(self.st)
        return cmd + (["--parked", ",".join(parked)] if parked else [])

    def take_snapshot(self) -> tuple[dict | None, str]:
        """(foto o None, huella global). Una foto fallida tiene su propia huella, estable mientras falle.

        No poder leer las ramas de tarea (`shas`) es también una foto fallida: así, al recuperarse git, la huella
        cambia y un repartidor aparcado por ese fallo reanuda.
        """
        self.shas = None
        refs = self.git_out("for-each-ref", "--format=%(refname) %(objectname)", "refs/heads", "refs/remotes")
        if self.k.snapshot_cmd:
            cmd, shell = self.k.snapshot_cmd, True
        else:
            cmd, shell = self.snapshot_argv(), False
        try:
            p = subprocess.run(cmd, shell=shell, cwd=self.root, check=False, capture_output=True, text=True, timeout=600)
            if p.returncode != 0:
                tail = (p.stderr or "").strip().splitlines()[-1:] or [""]
                raise ValueError(f"sale con {p.returncode} {tail[0][:200]}".strip())
            snap = json.loads(p.stdout)
            core.validate_snapshot(snap)  # basura (p. ej. una acción sin `items`) = foto fallida
        except (OSError, subprocess.SubprocessError, ValueError, TypeError) as e:
            self.last_snap_error = str(e) or type(e).__name__
            self.log(f"foto fallida: {self.last_snap_error}")
            return None, "snapshot-error\n" + refs
        self.shas = self.branch_shas()
        if self.shas is None:
            self.log(f"foto fallida: {self.last_snap_error}")
            return None, "snapshot-error\n" + refs
        self.last_snap_error = None
        self.last_facts = snap.get("facts") or {}
        self.notify_human_prs(self.last_facts)
        return snap, core.global_fingerprint(snap, refs)

    def notify_human_prs(self, facts: dict) -> None:
        """Avisa una vez por PR y cabeza en cuanto un PR pide a una persona (`needs-human`)."""
        for number, sha, url in core.human_prs(facts):
            if (number, sha) in self.human_notified:
                continue
            self.human_notified.add((number, sha))
            self.log(f"PR #{number} espera a una persona (needs-human): {url}")
            self.notify(f"Harness: PR #{number} te necesita", f"needs-human: revísalo y decide. {url}")

    def branch_shas(self) -> dict[str, str] | None:
        """SHA de la rama de cada tarea; None si git falla (un `{}` pasaría por un cambio en todas las huellas)."""
        rc, refs, err = self.git_run("for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads/task/")
        if rc != 0:
            self.last_snap_error = f"git no pudo leer las ramas ({rc}) {(err.strip().splitlines() or [''])[-1][:200]}"
            return None
        out: dict[str, str] = {}
        for line in refs.splitlines():
            name, _, sha = line.partition(" ")
            m = _TASK_BRANCH.match(name)
            if m:
                out.setdefault(m.group(1), sha)
        return out

    def passthrough(self, actions: list[dict], facts: dict | None = None) -> None:
        """Filas de paso (4 y 13b) con `pr_labels.py` en la carpeta principal. La 1 ya la cubre el arranque."""
        py = self.root / ".venv/bin/python"
        script = self.root / "scripts/harness/pr_labels.py"
        for a in actions:
            args = PASSTHROUGH.get(a.get("row"))
            if not args:
                continue
            for item in a.get("items") or []:
                desc = f"de paso fila {a['row']}: pr_labels.py {item} {' '.join(args)}"
                try:
                    p = subprocess.run([str(py), str(script), str(item), *args], cwd=self.root,
                                       check=False, capture_output=True, text=True, timeout=120)
                    tail = ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1][:200]
                    self.log(f"{desc} → " + ("ok" if p.returncode == 0 else f"falló ({p.returncode}) {tail}"))
                except (OSError, subprocess.SubprocessError) as e:
                    self.log(f"{desc} → falló ({e})")
                    continue
                if a.get("row") == "4" and p.returncode == 0:
                    self.comment_needs_human(item, a.get("why") or "", facts or {})

    def comment_needs_human(self, number, why: str, facts: dict) -> None:
        """Deja en el PR el motivo del `needs-human` y cómo seguir (T-260): registro visible en GitHub.

        Un fallo se anota y nunca para el bucle.
        """
        head = next((p.get("headSha") or "" for p in facts.get("prs") or [] if str(p.get("number")) == str(number)),
                    "")
        body = (f"Este PR pasa a `needs-human`: {why or 'el harness lo escala a una persona'}.\n\n"
                "Para seguir: una persona publica un comentario cuya primera línea sea `HUMAN-DECISION <sha>` "
                "(la cabeza que ha revisado; el resto del texto, el motivo) y quita `needs-human`. La decisión "
                "reinicia la cuenta de fallos de QA y de rondas de revisión (METHODOLOGY.md).\n")
        tmp = self.state_dir / "tmp"
        path = tmp / f"needs-human-{number}-{head[:12] or 'sin-cabeza'}.md"
        desc = f"de paso fila 4: comentario en el PR {number}"
        try:
            tmp.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
            p = subprocess.run([str(self.root / ".venv/bin/python"),
                                str(self.root / "scripts/harness/post_pr_comment.py"), "sprint", str(number),
                                str(path)], cwd=self.root, check=False, capture_output=True, text=True, timeout=120)
            tail = ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1][:200]
            self.log(f"{desc} → " + ("ok" if p.returncode == 0 else f"falló ({p.returncode}) {tail}"))
        except (OSError, subprocess.SubprocessError) as e:
            self.log(f"{desc} → falló ({e})")

    # ------------------------------------------------------------ lanzar y recoger

    def launch(self, k: int, c: core.Candidate, fps: dict[str, str | None]) -> bool:
        lane = lanes.lane_path(self.root, self.cfg, k)
        try:
            lanes.ensure_lane(self.root, lane, install=False, fetch=False)
        except hl.Refusal as e:
            self.log(f"L{k}: no puedo preparar el carril: {e}")
            return False
        self.clear_lane_lock(k, lane, "antes de lanzar")
        self.n += 1
        step = f"L{k}:{self.n}"
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-lane{k}-{_safe(c.row)}-{_safe(c.item) or 'sin-elemento'}"
        log_path = self.logs / f"{name}.jsonl"
        if log_path.exists():
            log_path = self.logs / f"{name}-{self.n}.jsonl"
        # Antes de montar el prompt: en las filas 20, 21 y 22c la foto del carril no pide una tarea que siga en
        # `--parked`, y la sesión acabaría en `stale`.
        for key in self.keys_of(c):
            self.unpark_if_changed(key, fps.get(key))
        prompt = "/sprint next" + (f" --item {c.item}" if c.item else "") + f" --row {c.row}"
        prompt += f" --allow {self.allow}" if self.allow else ""
        parked = core.parked_tasks(self.st)
        prompt += f" --parked {','.join(parked)}" if parked else ""
        argv = [self.k.claude_bin, "-p", prompt, "--permission-mode", self.k.permission_mode,
                "--output-format", "stream-json", "--verbose"]
        argv += ["--model", self.k.model] if self.k.model else []
        try:
            with log_path.open("wb") as fh:
                popen = subprocess.Popen(argv, cwd=lane, stdout=fh, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            self.log(f"L{k}: no pude lanzar {argv[0]}: {e}")
            return False
        started = time.time()
        self.procs[k] = LaneProc(k, c, popen, started, log_path, lane, step, fps, last_progress=started,
                                 lane_checked=started, branch0=self.branch_shas() or {})
        self.procs[k].lane_state = self.lane_fingerprint(self.procs[k])
        if c.row == "15":
            self.merge_pending = True
            self.st.hold = True
            self.hold_since = None  # el plazo de HOLD_MAX empieza al terminar el merge
        self.log(f"L{k} lanza {step}: fila {c.row} {c.action} {c.item or '-'} → {log_path.name}")
        return True

    def lane_fingerprint(self, p: LaneProc) -> str | None:
        """Huella del estado git del carril (HEAD y `status --porcelain`); None si git falla.

        `--no-optional-locks`: sin él `git status` puede tomar `index.lock` y hacer fallar un `git commit`
        concurrente de la sesión.
        """
        try:
            head = subprocess.run(["git", "-C", str(p.lane), "rev-parse", "HEAD"], check=False,
                                  capture_output=True, text=True, timeout=30)
            status = subprocess.run(["git", "-C", str(p.lane), "--no-optional-locks", "status", "--porcelain"],
                                    check=False, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            err = str(e)
        else:
            if head.returncode == 0 and status.returncode == 0:
                return hashlib.sha256((head.stdout + "\n" + status.stdout).encode()).hexdigest()
            err = (status.stderr or head.stderr).strip()
        if not p.state_err_logged:
            p.state_err_logged = True
            self.log(f"  L{p.k}: no pude mirar el estado git del carril ({err[:200]}): sin esa señal de progreso")
        return None

    def sample_progress(self, p: LaneProc, now: float, force_git: bool = False) -> None:
        """Renueva `last_progress` si el log ha crecido o ha cambiado el estado del carril."""
        try:
            size = p.log.stat().st_size
        except OSError:
            size = p.log_size
        if size > p.log_size:
            p.log_size = size
            p.last_progress = now
        interval = min(self.k.iter_timeout / 4, 60.0)
        if force_git or now - p.lane_checked >= interval:
            p.lane_checked = now
            fp = self.lane_fingerprint(p)
            if fp is not None and fp != p.lane_state:
                p.lane_state = fp
                p.last_progress = now

    def reap(self) -> None:
        """Recoge los pasos terminados y vigila los plazos.

        Un paso se corta (INT; KILL tras KILL_GRACE) a ITER_TIMEOUT s sin progreso o a STEP_MAX s en total.
        """
        now = time.time()
        for k, p in list(self.procs.items()):
            if p.popen.poll() is None:
                if p.int_sent is None:
                    self.sample_progress(p, now)
                    reason = core.step_cut(now, p.started, p.last_progress, self.k.iter_timeout, self.k.step_max)
                    if reason == "idle":  # antes de cortar, mira el estado del carril aunque no toque
                        self.sample_progress(p, now, force_git=True)
                        reason = core.step_cut(now, p.started, p.last_progress, self.k.iter_timeout,
                                               self.k.step_max)
                    if reason:
                        p.timed_out = True
                        p.int_sent = now
                        p.cut_reason = reason
                        why = (f"tope STEP_MAX {self.k.step_max:g} s" if reason == "max"
                               else f"sin progreso en {self.k.iter_timeout:g} s")
                        self.log(f"L{k} timeout ({why}): envío INT a {p.step}")
                        _signal(p, signal.SIGINT)
                elif p.int_sent is not None and now - p.int_sent > self.k.kill_grace:
                    self.log(f"L{k}: {p.step} sigue vivo tras INT: KILL")
                    _signal(p, signal.SIGKILL)
                continue
            del self.procs[k]
            self.finish(p)

    def save_leftovers(self, lane: Path, step: str) -> None:
        try:
            if lanes._is_dirty(lane):
                name = f"harness: paso {step} interrumpido {time.strftime('%Y-%m-%d %H:%M:%S')}"
                lanes._git(lane, "stash", "push", "-q", "-m", name)
                self.log(f"  {lane.name}: cambios rastreados sin confirmar guardados en el stash «{name}»")
        except hl.Refusal as e:
            self.log(f"  {lane.name}: no pude guardar los restos: {e}")

    def append_ledger(self, step: str, verdict: str, log_path: Path | None) -> None:
        try:
            ledger.append_row(self.ledger, step, verdict, log_path)
        except OSError as e:
            self.log(f"  AVISO: no pude escribir en ledger.csv ({e})")

    def clear_lane_lock(self, k: int, lane: Path, when: str) -> None:
        """Borra el `sprint.lock` del carril, siempre: al terminar cada paso y antes de lanzar el siguiente.

        El repartidor tiene el carril en exclusiva (y el bloqueo de la carpeta principal), así que ningún bloqueo
        del carril es legítimo fuera de un paso en curso. No se mira su `pid`: es el del `sprint_lock.py acquire`
        de la sesión, que ya ha salido, así que no dice nada del dueño real.
        """
        lock = lane / ".harness" / "sprint.lock"
        try:
            lock.unlink()
        except FileNotFoundError:
            return
        except OSError as e:
            self.log(f"  L{k}: no pude borrar {lock}: {e}")
            return
        self.log(f"  L{k}: borro el sprint.lock del carril ({when})")

    def finish(self, p: LaneProc) -> None:
        if p.int_sent is not None:
            # Paso cortado (timeout o salida): KILL al grupo para no dejar nietos vivos.
            _signal(p, signal.SIGKILL)
        self.clear_lane_lock(p.k, p.lane, f"fin de {p.step}")
        out = core.classify_log(p.log)
        verdict = "failed" if p.timed_out else out.verdict
        self.append_ledger(p.step, verdict, p.log)
        self.save_leftovers(p.lane, p.step)
        try:
            lanes.ensure_lane(self.root, p.lane, install=False, fetch=False)
        except hl.Refusal as e:
            self.log(f"  L{p.k}: no pude devolver el carril a origin/main: {e}")
        line = out.line.removeprefix("RESULT:").strip() if out.line else "(sin RESULT)"
        extra = ", timeout" if p.timed_out else ""
        self.log(f"L{p.k} RESULT: {line} [{verdict}{extra}] {p.step} turnos={out.turns} min={out.minutes}")
        keys = self.keys_of(p.cand)
        for key in keys:
            self.last_result[key] = f"{line} [{verdict}]"
        now = time.time()
        if p.cand.row == "15":
            self.merge_pending = True
            self.st.hold = True
            self.hold_since = now
            self.hold_reason = "el CI de la base aún no ha terminado"
        if verdict == "limit":
            until = out.reset + 60 if out.reset and out.reset > now else now + self.k.limit_sleep
            self.st.paused_until = max(self.st.paused_until, until)
            self.log(f"  Límite de uso: no lanzo nada hasta {time.strftime('%H:%M:%S', time.localtime(until))}")
        elif verdict == "auth":
            self.enter_auth_park()
        elif verdict in FAIL_VERDICTS or verdict == "stale":
            # Un `stale` suelto no es un fallo, pero MAX_FAILS seguidos con la misma huella sí: la foto de la
            # carpeta principal y la del carril no se ponen de acuerdo y se relanzaría sin fin. Cada clase lleva
            # su propia racha: un fallo corta la de `stale` y al revés.
            counts, other = (self.stales, self.fails) if verdict == "stale" else (self.fails, self.stales)
            now_shas = (self.branch_shas() or {}) if p.timed_out else {}
            for key in keys:
                sha0, sha1 = p.branch0.get(key), now_shas.get(key)
                if p.timed_out and sha1 and sha1 != sha0:
                    # Corte con progreso comprometido: no es un fallo (la rama avanzó), pero tiene su propia
                    # racha para no relanzar sin fin un paso que sólo comprometa basura.
                    self.fails.pop(key, None)
                    self.stales.pop(key, None)
                    n = self.cuts.get(key, 0) + 1
                    self.cuts[key] = n
                    self.log(f"  {key}: cortado con progreso comprometido ({(sha0 or '-')[:7]}→{sha1[:7]}): "
                             f"no cuenta como fallo ({n}/{self.k.max_cuts})")
                    if n >= self.k.max_cuts:
                        self.park_why[key] = f"{n} cortes seguidos con progreso comprometido"
                        self.pending_park.add(key)
                    continue
                self.cuts.pop(key, None)
                other.pop(key, None)
                count, fp0 = counts.get(key, (0, None))
                fp = p.fps.get(key)
                count = count + 1 if count and fp0 == fp else 1
                counts[key] = (count, fp)
                self.log(f"  {key}: {verdict} {count}/{self.k.max_fails} con la misma huella")
                if count >= self.k.max_fails:
                    self.pending_park.add(key)
        elif verdict in ("ok", "waiting"):
            for key in keys:
                self.fails.pop(key, None)
                self.stales.pop(key, None)
                self.cuts.pop(key, None)
                # Una fila sin elementos que dice que espera no tiene nada que hacer hasta que cambie el
                # estado: se aparta con la huella global del lanzamiento (sin aviso; no es un fallo). Si no,
                # se relanzaría cada pocos segundos para volver a decir que espera.
                if verdict == "waiting" and key.startswith("fila-"):
                    self.st.parked[key] = p.fps.get(key) or ""
                    self.log(f"  {key} espera: no la relanzo hasta que cambie el estado")

    def park_task(self, key: str, fp: str | None) -> None:
        self.pending_park.discard(key)
        self.st.parked[key] = fp or ""
        result = self.last_result.get(key, "(sin RESULT)")
        why = self.park_why.pop(key, None) or f"{self.k.max_fails} fallos (o stale) seguidos con la misma huella"
        self.log(f"{key} apartada tras {why}: {result}")
        self.notify("Harness: tarea apartada", f"{key}: {why}: {result}")

    # ------------------------------------------------------------ reparto

    def unpark_if_changed(self, key: str, new: str | None) -> bool:
        """Devuelve al reparto `key`, con sus contadores a cero, si su huella `new` no es la que se guardó.

        Sólo si cambió de verdad: una desconocida cuenta como la misma, igual que en `assign`.
        """
        old = self.st.parked.get(key)
        if old is None or new is None or new == old:
            return False
        del self.st.parked[key]
        self.fails.pop(key, None)
        self.stales.pop(key, None)
        self.cuts.pop(key, None)
        self.log(f"{key} vuelve al reparto: su huella ha cambiado")
        return True

    def dispatch(self, snap: dict | None, gfp: str) -> bool:
        """Pasos de paso, apartadas, frenos y asignación de una foto. Devuelve si lanzó algo o soltó una apartada."""
        if snap is None:
            return False
        # Las que leyó `take_snapshot` con esta foto: una sola lectura por vuelta.
        shas = self.shas if self.shas is not None else self.branch_shas()
        if shas is None:  # como una foto fallida: ni soltar, ni apartar, ni lanzar
            self.log(f"foto fallida: {self.last_snap_error}")
            return False
        facts = snap.get("facts") or {}
        self.ci_prs = sorted({i for a in snap["actions"] if a.get("row") == "23" for i in a.get("items") or []},
                             key=str)
        self.passthrough(snap["actions"], facts)
        pending = [k for k in self.pending_park if k.startswith("T-")]
        item_fps = core.item_fingerprints(facts, shas, extra=core.parked_tasks(self.st) + pending)
        for key in sorted(self.pending_park):
            self.park_task(key, self.fp_of(key, item_fps, gfp))
        # Una apartada cuya huella no se conocía al apartarla guarda la primera que se conozca: no es un cambio.
        for key in core.parked_tasks(self.st):
            self.st.parked[key] = self.st.parked[key] or item_fps.get(key, "")
        released = [k for k in core.changed_parked(self.st, facts, item_fps) if self.unpark_if_changed(k, item_fps[k])]
        actions = snap["actions"]
        if released:  # la foto daba por bloqueada a la que vuelve: sus 22b y 22c ya no valen
            actions = [a for a in actions if a.get("row") not in ("22b", "22c")]
        merge_running = any(p.cand.row == "15" for p in self.procs.values())
        if self.merge_pending and not merge_running and self.base_ci_done(facts.get("base") or {}):
            self.merge_pending = False
            self.hold_since = None
            self.log("CI de la base terminado tras el merge: vuelvo a lanzar")
        self.st.hold = merge_running or self.merge_pending
        cands = []
        for c in core.expand(actions, facts):
            key = f"fila-{c.row}"
            if not c.keys and key in self.st.parked and self.st.parked[key] == gfp:
                continue  # sin tareas y apartada: espera a que cambie la huella global
            cands.append(c)
        self.st.running = {k: p.cand for k, p in self.procs.items()}
        plan = core.assign(cands, self.st, list(range(1, self.count + 1)), item_fps, time.time())
        if not plan:
            return bool(released)
        try:
            lanes.fetch_origin(self.root)
        except hl.Refusal as e:
            self.log(f"no pude actualizar origin/main: {e}")
            return bool(released)
        launched = False
        for k, c in plan:
            fps = {key: self.fp_of(key, item_fps, gfp) for key in self.keys_of(c)}
            if self.launch(k, c, fps):
                launched = True
                if c.row == "15":
                    break  # tras un merge no se lanza nada nuevo hasta que termine el CI de la base
        self.st.running = {k: p.cand for k, p in self.procs.items()}
        return launched or bool(released)

    def base_ci_done(self, base: dict) -> bool:
        """El CI de la base terminó tras el merge: su `headSha` es el `origin/main` recién traído y no está en curso.

        Justo tras el push el run de la base aún no existe o está en cola, y la foto lo da por terminado con el
        SHA anterior: por eso no basta `inProgress == False`. Falla cerrado: si el `fetch` falla, el
        `origin/main` local puede ser el de antes del merge (y casar con el último run terminado), así que el
        freno sigue puesto.
        """
        if base.get("inProgress"):
            self.hold_reason = f"el CI de la base sigue en curso (base.headSha {base.get('headSha') or '?'})"
            return False
        rc, _, err = self.git_run("fetch", "-q", "origin")
        if rc != 0:
            tail = (err.strip().splitlines() or [""])[-1][:200]
            self.hold_reason = f"git fetch falló ({rc}) {tail}".strip()
            self.log(f"git fetch falló ({rc}) {tail}: mantengo el freno del merge")
            return False
        rc, out, err = self.git_run("rev-parse", "origin/main")
        head = out.strip()
        if rc == 0 and head and base.get("headSha") == head:
            return True
        got = base.get("headSha") or "ausente: ¿gh falla, Actions apagado o el workflow mal configurado?"
        self.hold_reason = f"la foto no da por terminado el CI de origin/main {head or '?'} (base.headSha {got})"
        return False

    # ------------------------------------------------------------ aparcar

    def write_blocked(self, reason: str) -> None:
        lines = [f"# Repartidor aparcado {time.strftime('%Y-%m-%d %H:%M:%S')}", "", f"Motivo: {reason}", "",
                 "Último resultado de cada tarea:", ""]
        keys = sorted(set(self.last_result) | set(self.st.parked))
        for key in keys:
            mark = " (apartada)" if key in self.st.parked else ""
            lines.append(f"- {key}{mark}: {self.last_result.get(key, '(sin RESULT)')}")
        if not keys:
            lines.append("- (ningún paso todavía)")
        lines += [""] + core.blocked_report(self.last_facts, core.parked_tasks(self.st))
        lines += [(f"Arréglalo: el repartidor lo detecta solo (cada {self.k.park_sleep:g} s) y sigue. "
                   "Para pararlo: touch .harness/STOP"), ""]
        try:
            self.blocked.write_text("\n".join(lines))
        except OSError as e:
            self.log(f"  AVISO: no pude escribir BLOCKED.md ({e})")

    def enter_park(self, reason: str, fp: str) -> None:
        self.mode, self.park_fp, self.park_checks = "park", fp, 0
        self.next_check = time.time() + self.k.park_sleep
        self.write_blocked(reason)
        self.log(f"APARCADO: {reason}. Detalle en .harness/BLOCKED.md; compruebo cada {self.k.park_sleep:g} s.")
        self.notify("Harness parado: necesita tu ayuda", reason)

    def enter_auth_park(self) -> None:
        if self.mode == "auth":
            return
        reason = "la sesión de Claude ha caducado: inicia sesión con claude auth login o CLAUDE_CODE_OAUTH_TOKEN"
        self.mode, self.park_checks = "auth", 0
        self.next_check = time.time() + self.k.park_sleep
        self.write_blocked(reason)
        self.log(f"APARCADO: {reason}. Compruebo cada {self.k.park_sleep:g} s.")
        self.notify("Harness parado: inicia sesión", "claude auth login o CLAUDE_CODE_OAUTH_TOKEN")

    def resume(self, msg: str) -> None:
        self.blocked.unlink(missing_ok=True)
        self.mode, self.stall, self.stall_fp = "run", 0, None
        if self.merge_pending and self.hold_since is not None:
            self.hold_since = time.time()  # el freno sigue: HOLD_MAX vuelve a contar desde aquí
        self.log(f"Reanudo: {msg}")
        self.notify("Harness reanudado", msg)

    def check_park(self) -> tuple[int | None, tuple[dict | None, str] | None]:
        """Una comprobación aparcado: (código de salida o None, foto con la que reanudar o None)."""
        self.park_checks += 1
        if self.mode == "auth":
            try:
                ok = subprocess.run(["bash", "-c", self.k.auth_probe], check=False, capture_output=True,
                                    timeout=120).returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
            if ok:
                self.resume("La sesión de Claude vuelve a valer; sigo con el sprint.")
                return None, None
        else:
            self.git_out("fetch", "-q", "origin")
            snap, fp = self.take_snapshot()
            if fp != self.park_fp:
                self.resume("El estado cambió; sigo con el sprint.")
                return None, (snap, fp)
        if self.k.park_max_checks and self.park_checks >= self.k.park_max_checks:
            self.log(f"Sin cambios tras {self.park_checks} comprobaciones aparcado. Fin.")
            return EXIT_PARK, None
        self.next_check = time.time() + self.k.park_sleep
        return None, None

    def _snap_note(self) -> str:
        return f"; última foto fallida: {self.last_snap_error}" if self.last_snap_error else ""

    def check_stall(self, gfp: str, launched: bool) -> None:
        """`launched` es lo que devuelve `dispatch`: lanzó o soltó una apartada (las dos cosas son movimiento)."""
        now = time.time()
        merge_running = any(p.cand.row == "15" for p in self.procs.values())
        if (self.merge_pending and not merge_running and self.hold_since is not None
                and now - self.hold_since > self.k.hold_max):
            # Freno del merge eterno (fetch que falla siempre, Actions apagado, workflow mal configurado): aviso.
            self.stall, self.stall_fp = 0, None
            self.enter_park(f"el freno del merge dura más de HOLD_MAX ({self.k.hold_max:g} s): "
                            f"{self.hold_reason}{self._snap_note()}", gfp)
            return
        if launched or self.procs or self.st.hold or self.st.paused_until > now:
            self.stall, self.stall_fp, self.ci_since, self.ci_logged = 0, None, None, []
            return
        if self.ci_prs:
            # Sólo queda esperar el CI de uno o más PR: no es un bloqueo. Se sigue mirando cada POLL (no cada
            # PARK_SLEEP) para relanzar en cuanto termine; con HOLD_MAX de tope por si el CI no acaba nunca.
            self.stall, self.stall_fp = 0, None
            prs = ", ".join(f"#{n}" for n in self.ci_prs)
            if self.ci_since is None:
                self.ci_since = now
            if self.ci_prs != self.ci_logged:
                self.ci_logged = list(self.ci_prs)
                self.log(f"espero el CI del PR {prs}: no hay nada más que lanzar")
            if now - self.ci_since > self.k.hold_max:
                self.ci_since, self.ci_logged = None, []
                self.enter_park(f"el CI del PR {prs} dura más de HOLD_MAX ({self.k.hold_max:g} s)"
                                f"{self._snap_note()}", gfp)
            return
        self.ci_since, self.ci_logged = None, []
        self.stall =self.stall + 1 if gfp == self.stall_fp else 1
        self.stall_fp = gfp
        if self.stall >= self.k.stall_rounds:
            self.stall, self.stall_fp = 0, None
            self.enter_park(f"{self.k.stall_rounds} vueltas sin nada que lanzar y sin cambios en el estado"
                            f"{self._snap_note()}", gfp)

    # ------------------------------------------------------------ esperas y salida

    def budget_reached(self) -> bool:
        if self.k.weekly_budget is None:
            return False
        try:
            used, _ = ledger.turns_since(self.ledger, datetime.now().astimezone() - timedelta(days=7))
        except (OSError, ValueError) as e:
            self.log(f"  AVISO: no pude leer ledger.csv para WEEKLY_TURN_BUDGET ({e}); sigo")
            return False
        if used >= self.k.weekly_budget:
            self.log(f"Presupuesto semanal de turnos agotado ({used}/{self.k.weekly_budget} en 7 días): "
                     "no lanzo más y espero a los carriles en curso.")
            return True
        return False

    def wait(self, until: float | None = None) -> None:
        """Duerme hasta POLL s (o `until`); vuelve antes si termina un carril, vence un plazo o llega Ctrl-C."""
        now = time.time()
        deadline = min(now + self.k.poll, until if until is not None else float("inf"))
        for p in self.procs.values():
            if p.int_sent is None:
                due = min(p.last_progress + self.k.iter_timeout, p.started + self.k.step_max)
            else:
                due = p.int_sent + self.k.kill_grace
            deadline = min(deadline, due + 0.01)
        while True:
            if self.interrupted or any(p.popen.poll() is not None for p in self.procs.values()):
                return
            left = deadline - time.time()
            if left <= 0:
                return
            time.sleep(min(TICK, left))

    def on_signal(self, signum, frame) -> None:
        """SIGINT, SIGTERM o SIGHUP: marca la salida y reenvía INT a los pasos en curso."""
        if not self.interrupted:
            self.signum = signum
        self.interrupted = True
        for p in list(self.procs.values()):
            if p.int_sent is None:
                p.int_sent = time.time()
            _signal(p, signal.SIGINT)

    def shutdown(self, code: int) -> int:
        """Corta los carriles en curso (INT, KILL a los 10 s) sin tocar sus worktrees; devuelve `code`."""
        if not self.procs:
            return code
        now = time.time()
        for p in self.procs.values():
            if p.int_sent is None:
                p.int_sent = now
                _signal(p, signal.SIGINT)
        deadline = max(p.int_sent for p in self.procs.values()) + self.k.kill_grace
        while time.time() < deadline and any(p.popen.poll() is None for p in self.procs.values()):
            time.sleep(0.05)
        for p in self.procs.values():
            if p.popen.poll() is None:
                _signal(p, signal.SIGKILL)
                p.popen.wait()
            _signal(p, signal.SIGKILL)  # nietos que sobrevivieran al INT
            self.clear_lane_lock(p.k, p.lane, f"{p.step} interrumpido")
            self.append_ledger(p.step, "interrupted", p.log)
            self.log(f"L{p.k}: {p.step} interrumpido (el worktree queda como está)")
        self.procs.clear()
        return code

    # ------------------------------------------------------------ bucle

    def loop(self) -> int:
        stop_file = self.state_dir / "STOP"
        # Cada vuelta es secuencial: las llamadas bloqueantes largas (git y `pr_labels.py`/gh con timeout de
        # 120 s, la foto con 600 s, la sonda de auth con 120 s, NOTIFY_CMD con 60 s) retrasan el latido del
        # bloqueo y la reacción a señales (el manejador sólo marca; se actúa al volver aquí). El TTL del bloqueo
        # (`sprint.lockStaleMinutes`) debe cubrir con holgura POLL más la suma de esas esperas en una vuelta.
        while True:
            if self.interrupted:
                name = signal.Signals(self.signum).name
                self.log(f"{name}: corto los carriles en curso y salgo.")
                return self.shutdown(128 + int(self.signum))
            if stop_file.exists() and not self.stopping:
                self.stopping = True
                self.log("STOP encontrado: no lanzo nada más y espero a los carriles en curso.")
            try:
                sprint_lock.heartbeat(self.lock, self.token)
            except hl.Refusal as e:
                self.log(f"Perdí el bloqueo de la carpeta principal ({e}). Fin sin liberarlo.")
                self.release_lock = False
                return self.shutdown(EXIT_LOCK)
            self.reap()
            if self.interrupted:
                continue
            if self.stopping or self.budget_hit:
                if not self.procs:
                    if self.stopping:
                        stop_file.unlink(missing_ok=True)
                        self.log("Carriles vacíos tras STOP. Fin.")
                        return EXIT_STOP
                    return EXIT_BUDGET
                self.wait()
                continue
            pre = None
            if self.mode != "run":
                if time.time() < self.next_check:
                    self.wait(until=self.next_check)
                    continue
                code, pre = self.check_park()
                if code is not None:
                    return self.shutdown(code)
                if self.mode != "run":
                    continue
            if self.budget_reached():
                self.budget_hit = True
                continue
            snap, gfp = pre if pre is not None else self.take_snapshot()
            launched = self.dispatch(snap, gfp)
            if self.mode == "run":
                self.check_stall(gfp, launched)
            self.wait()


def run(root: Path, cfg: dict, count: int, allow: str, env=None) -> int:
    """`lanes.py run`: toma el bloqueo de la carpeta principal, la deja separada y reparte hasta salir."""
    env = os.environ if env is None else env
    knobs = Knobs.from_env(env, cfg)
    if env.get("ANTHROPIC_API_KEY") and env.get("ALLOW_API_KEY") != "1":
        raise hl.Refusal("api-key", "ANTHROPIC_API_KEY está definida: Claude Code facturaría por API "
                                    "(haz unset o ALLOW_API_KEY=1)")
    if not shutil.which(knobs.claude_bin, path=env.get("PATH")):
        raise hl.Refusal("claude", f"no encuentro «{knobs.claude_bin}» en el PATH")
    # Cada carril prueba su propio código: sin un venv que importe `padel` desde su `src/` no se arranca.
    bad = [f"lane-{k}" for k in range(1, count + 1) if not lanes.venv_ok(lanes.lane_path(root, cfg, k))]
    if bad:
        raise hl.Refusal("venv", f"{', '.join(bad)} sin un venv válido (padel desde su src/, pytest, xdist y "
                                 f"pytest_timeout): ejecuta scripts/harness/lanes.py setup --count {count}")
    lock = root / ".harness" / "sprint.lock"
    got = sprint_lock.acquire(lock, cfg["sprint"]["lockStaleMinutes"])
    if not got["acquired"]:
        print(f"FAIL locked: otra ejecución tiene {lock} (desde hace {got['heldSinceMinutes']} min)",
              file=sys.stderr)
        return EXIT_LOCK
    d = None
    old: dict = {}
    try:
        d = Dispatcher(root, cfg, count, allow, knobs, env, got["token"])
        for sig in STOP_SIGNALS:
            old[sig] = signal.signal(sig, d.on_signal)
        if got.get("tookOver"):
            d.log("Bloqueo caducado de una ejecución cortada: lo tomo.")
        d.prepare_main()
        d.log(f"Repartidor: {count} carriles, etiquetas: {allow or 'ninguna'}, modo {knobs.permission_mode}")
        return d.loop()
    finally:
        if d is not None:
            d.shutdown(0)
        for sig, handler in old.items():
            signal.signal(sig, handler)
        if d is None or d.release_lock:
            try:
                sprint_lock.release(lock, got["token"])
            except hl.Refusal:
                pass
