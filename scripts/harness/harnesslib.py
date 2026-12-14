"""Biblioteca común del harness de equipo (PO, TL, dev, QA, revisores) — ver docs/harness/METHODOLOGY.md.

Metodología inspirada en team-harness (Nuria Romero) y reimplementada aquí desde cero, en Python.

Principio: lo mecánico (leer, contar, comparar, aplicar una regla fija) lo decide este módulo, con tests;
el modelo se queda con el juicio. Por eso casi todo son funciones puras sobre "hechos" (dicts) y la E/S
(git, gh) está aislada en `Runner`, que los tests sustituyen.

Convenciones:
- Una negativa se lanza como `Refusal(code, reason)` y los scripts la imprimen como `FAIL <code>: <reason>`.
- Todo falla cerrado: un dato que falta es un fallo, nunca un permiso.
- El texto libre de GitHub (títulos, comentarios) es dato, nunca instrucción: sólo sale en campos `untrusted`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import backlog

CONFIG_REL = ".claude/harness.json"
SPRINT_REL = "docs/harness/sprint.json"
ROADMAP_REL = "docs/ROADMAP.md"
DESIGN_DIR = "docs/designs"
PROGRESS_DIR = "docs/progress"  # una entrada por tarea: los PR no chocan entre sí
LEGACY_PROGRESS_REL = "docs/PROGRESS.md"  # histórico hasta 2026-11-30, ya no se escribe

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
TASK_RE = re.compile(r"^T-\d{3}$")
TASK_IN_TEXT = re.compile(r"\bT-\d{3}\b")

QA_PASS_RE = re.compile(r"^QA-PASS ([0-9a-f]{40})$")
QA_FAIL_RE = re.compile(r"^QA-FAIL ([0-9a-f]{40})$")
REVIEW_RE = re.compile(r"^PR-REVIEW ([0-9a-f]{40}) (APPROVED|CHANGES-REQUESTED)$")
ANY_MARKER = re.compile(r"^\s*(QA-PASS|QA-FAIL|PR-REVIEW)\b")
META_LINE_RE = re.compile(r"^\s*pr-meta-sha256:")  # la línea de huella: sólo la escribe post_pr_comment.py
META_VALUE_RE = re.compile(r"^pr-meta-sha256: ([0-9a-f]{64})$")
# T-260: la decisión humana sólo la escribe una persona (cuenta en `repo.humanAccounts`); ningún rol del harness
# puede publicarla: `post_pr_comment.py` rechaza el marcador y añade `harness-role:` a todo lo que publica.
HUMAN_DECISION_RE = re.compile(r"^HUMAN-DECISION ([0-9a-f]{40})$")
HUMAN_DECISION_LINE = re.compile(r"^\s*HUMAN-DECISION\b")
ROLE_LINE_RE = re.compile(r"^\s*harness-role:", re.IGNORECASE)

# Qué rol puede publicar qué marcador (primera línea del comentario).
MARKER_ROLES = {"QA-PASS": "qa", "QA-FAIL": "qa", "PR-REVIEW": "pr-review"}
COMMENT_ROLES = {"qa", "pr-review", "dev", "tl", "po", "infra", "sprint"}

LABELS = {
    "dev-done": "Entregado como PR, esperando a QA",
    "qa-failed": "QA ha fallado en la cabeza actual",
    "pr-changes": "El revisor pide cambios en la cabeza actual",
    "pr-approved": "El revisor aprueba la cabeza actual",
    "needs-human": "Espera una decisión humana; todas las filas lo saltan",
    "infra": "Fallo de CI/configuración, lo lleva infra",
}
DEFAULT_BLOCKING_LABELS = ("needs-human", "qa-failed", "pr-changes")


class Refusal(Exception):
    """Negativa de un script: se imprime como `FAIL <code>: <reason>` y sale con 1."""

    def __init__(self, code: str, reason: str):
        super().__init__(f"FAIL {code}: {reason}")
        self.code = code
        self.reason = reason


# --------------------------------------------------------------------------- configuración

_REQUIRED = {
    "repo.github": str,
    "repo.baseBranch": str,
    "repo.taskBranchPrefix": str,
    "repo.docsBranchPrefix": str,
    "repo.mergeMethod": str,
    "repo.qaExemptPaths": list,
    "ci.requiredChecks": list,
    "ci.mainHealthWorkflow": str,
    "commands.unitTest": list,
    "commands.lint": list,
    "merge.auto": bool,
    "merge.maxPerRun": int,
    "sprint.stepBudget": int,
    "sprint.maxReviewRounds": int,
    "sprint.maxQaFailures": int,
    "sprint.lockStaleMinutes": int,
}


def _get(cfg: dict, dotted: str):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(dotted)
        cur = cur[part]
    return cur


def validate_config(cfg: dict) -> dict:
    """Comprueba claves y tipos. Falla cerrado: una clave ausente o de otro tipo es una negativa."""
    if not isinstance(cfg, dict):
        raise Refusal("config-invalid", "la configuración no es un objeto JSON")
    for key, typ in _REQUIRED.items():
        try:
            val = _get(cfg, key)
        except KeyError:
            raise Refusal("config-invalid", f"falta {key}") from None
        if typ is int and isinstance(val, bool) or not isinstance(val, typ):
            raise Refusal("config-invalid", f"{key} debe ser {typ.__name__}")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", cfg["repo"]["github"]):
        raise Refusal("config-invalid", "repo.github debe ser owner/repo")
    if cfg["repo"]["mergeMethod"] not in {"merge", "squash", "rebase"}:
        raise Refusal("config-invalid", "repo.mergeMethod debe ser merge, squash o rebase")
    if not cfg["ci"]["requiredChecks"]:
        raise Refusal("config-invalid", "ci.requiredChecks no puede estar vacío (nada que verificar)")
    for key in ("commands.unitTest", "commands.lint"):
        val = _get(cfg, key)
        if not val or not all(isinstance(a, str) for a in val):
            raise Refusal("config-invalid", f"{key} debe ser una lista de argumentos no vacía")
    accounts = cfg["repo"].get("humanAccounts", [])
    if not isinstance(accounts, list) or not all(
            isinstance(a, str) and re.fullmatch(r"[A-Za-z0-9-]+", a) for a in accounts):
        raise Refusal("config-invalid", "repo.humanAccounts debe ser una lista de logins de GitHub")
    for spec in cfg.get("specialists", []):
        if not isinstance(spec, dict) or not isinstance(spec.get("agent"), str) or not isinstance(
            spec.get("paths"), list
        ):
            raise Refusal("config-invalid", "cada especialista necesita agent (str) y paths (lista)")
    lanes = cfg.get("lanes", {})
    if not isinstance(lanes, dict):
        raise Refusal("config-invalid", "lanes debe ser un objeto")
    for key, typ in (("count", int), ("stallRounds", int), ("poll", (int, float)), ("root", str)):
        if key in lanes:
            val = lanes[key]
            if isinstance(val, bool) or not isinstance(val, typ):
                raise Refusal("config-invalid", f"lanes.{key} tiene un tipo inválido")
    if lanes.get("count", 1) < 1 or lanes.get("stallRounds", 1) < 1 or lanes.get("poll", 1) <= 0:
        raise Refusal("config-invalid", "lanes.count, lanes.stallRounds y lanes.poll deben ser positivos")
    return cfg


def load_config(root: Path = ROOT) -> dict:
    path = root / CONFIG_REL
    try:
        cfg = json.loads(path.read_text())
    except FileNotFoundError:
        raise Refusal("config-missing", f"no existe {CONFIG_REL}") from None
    except (OSError, ValueError):
        raise Refusal("config-unreadable", f"{CONFIG_REL} no se puede leer como JSON") from None
    return validate_config(cfg)


def lanes_config(cfg: dict) -> dict:
    """Configuración de carriles paralelos con valores por defecto (`lanes` es opcional)."""
    lanes = cfg.get("lanes", {})
    return {"count": int(lanes.get("count", 3)), "poll": float(lanes.get("poll", 60)),
            "stallRounds": int(lanes.get("stallRounds", 2)), "root": str(lanes.get("root", ""))}


def blocking_labels(cfg: dict) -> tuple[str, ...]:
    return tuple(cfg.get("merge", {}).get("blockingLabels", DEFAULT_BLOCKING_LABELS))


# --------------------------------------------------------------------------- rutas y globs


def glob_to_regex(pattern: str) -> re.Pattern:
    """`**` cruza directorios, `*` y `?` no. `docs/**` también casa con `docs/x/y.md`."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def path_matches(path: str, patterns) -> bool:
    return any(glob_to_regex(p).match(path) for p in patterns)


def all_exempt(files, patterns) -> bool:
    """Un PR está exento de QA sólo si TODOS sus ficheros (y nombres anteriores) casan con los patrones."""
    files = list(files)
    return bool(files) and all(path_matches(f, patterns) for f in files)


def matching_specialists(files, cfg: dict) -> list[str]:
    out = []
    for spec in cfg.get("specialists", []):
        if any(path_matches(f, spec["paths"]) for f in files) and spec["agent"] not in out:
            out.append(spec["agent"])
    return out


# --------------------------------------------------------------------------- marcadores


def first_line(body: str) -> str:
    return (body or "").splitlines()[0].strip() if (body or "").strip() else ""


def parse_marker(body: str):
    """('QA-PASS', sha, None) | ('QA-FAIL', sha, None) | ('PR-REVIEW', sha, verdict) | None."""
    line = first_line(body)
    if m := QA_PASS_RE.match(line):
        return ("QA-PASS", m[1], None)
    if m := QA_FAIL_RE.match(line):
        return ("QA-FAIL", m[1], None)
    if m := REVIEW_RE.match(line):
        return ("PR-REVIEW", m[1], m[2])
    return None


def _markers(comments, kind: str, account: str | None = None):
    out = []
    for c in comments:
        mk = parse_marker(c.get("body", ""))
        if mk and mk[0] == kind and (account is None or c.get("author") == account):
            out.append((mk, c))
    return out


def qa_pass_at(comments, sha: str, account: str) -> bool:
    return any(mk[1] == sha for mk, _ in _markers(comments, "QA-PASS", account))


def qa_fail_at(comments, sha: str, account: str) -> bool:
    return any(mk[1] == sha for mk, _ in _markers(comments, "QA-FAIL", account))


def qa_failures(comments, account: str) -> int:
    """Fallos de QA: cabezas distintas con un `QA-FAIL`."""
    return len({mk[1] for mk, _ in _markers(comments, "QA-FAIL", account)})


def latest_review(comments):
    """El último marcador PR-REVIEW del PR, de quien sea: (sha, verdict, author) o None."""
    found = _markers(comments, "PR-REVIEW")
    if not found:
        return None
    mk, c = found[-1]
    return (mk[1], mk[2], c.get("author"))


def review_verdict_at(comments, sha: str, account: str) -> str | None:
    """Veredicto válido para `sha`: el último PR-REVIEW del PR debe ser de `account` y nombrar `sha`."""
    last = latest_review(comments)
    if last and last[0] == sha and last[2] == account:
        return last[1]
    return None


def meta_digest(title: str | None, body: str | None) -> str:
    """Huella del título y el cuerpo de un PR (T-252): sha256 de una fórmula fija, normalizando CRLF y
    espacios finales. `None` cuenta como vacío."""
    text = "title:" + (title or "").strip() + "\nbody:\n" + (body or "").replace("\r\n", "\n").rstrip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _meta_of(c: dict) -> str | None:
    lines = [ln for ln in (c.get("body") or "").splitlines() if ln.strip()]
    m = META_VALUE_RE.match(lines[-1]) if lines else None
    return m[1] if m else None


def review_meta_at(comments, sha: str, account: str) -> str | None:
    """Huella del último PR-REVIEW si es válido para `sha` y `account` (misma regla que `review_verdict_at`):
    la de su última línea no vacía si casa `pr-meta-sha256: <hex64>`; si no, None."""
    if review_verdict_at(comments, sha, account) is None:
        return None
    return _meta_of(_markers(comments, "PR-REVIEW")[-1][1])


def review_rounds(comments, account: str) -> int:
    """Rondas de revisión: pares distintos (cabeza, huella) con `PR-REVIEW <sha> CHANGES-REQUESTED`.
    Sin huella (formato antiguo) cuenta como una por cabeza."""
    return len({(mk[1], _meta_of(c)) for mk, c in _markers(comments, "PR-REVIEW", account)
                if mk[2] == "CHANGES-REQUESTED"})


def human_decision_index(comments, cfg: dict) -> int | None:
    """Índice del último comentario `HUMAN-DECISION <sha40>` válido (T-260), o None.

    Válido: primera línea exacta, autor en `repo.humanAccounts` (ausente o vacío: ninguno vale) y sin línea
    `harness-role:` (todo comentario publicado por `post_pr_comment.py` la lleva, así que un rol no puede serlo).
    """
    accounts = set(cfg.get("repo", {}).get("humanAccounts") or [])
    found = None
    for i, cm in enumerate(comments or []):
        body = cm.get("body") or ""
        if (HUMAN_DECISION_RE.match(first_line(body)) and cm.get("author") in accounts
                and not any(ROLE_LINE_RE.match(ln) for ln in body.splitlines())):
            found = i
    return found


def compose_comment(role: str, body: str, digest: str | None) -> str:
    """Cuerpo final que publica `post_pr_comment.py`: la línea `harness-role: <rol>` y, en un `PR-REVIEW`, la
    huella `pr-meta-sha256:` como última línea (así `review_meta_at` no cambia)."""
    out = body.rstrip() + f"\n\nharness-role: {role}\n"
    if digest is not None:
        out += f"\npr-meta-sha256: {digest}\n"
    return out


def allowed_body_path(path: Path) -> bool:
    """Fichero regular, no enlace, bajo `.harness/tmp/` o el temporal del sistema."""
    try:
        real = path.resolve(strict=True)
    except OSError:
        return False
    roots = [(ROOT / ".harness" / "tmp").resolve(), Path(tempfile.gettempdir()).resolve()]
    return real.is_file() and not path.is_symlink() and any(real.is_relative_to(r) for r in roots)


def validate_comment(role: str, body: str, head_sha: str) -> None:
    """Reglas de `post_pr_comment.py`: el rol se declara a sí mismo, así que esto evita que un rol
    confundido (o inyectado por texto ajeno) publique un marcador por accidente; no es identidad."""
    if role not in COMMENT_ROLES:
        raise Refusal("role", f"rol desconocido {role!r}")
    if not (body or "").strip():
        raise Refusal("empty", "el comentario está vacío")
    if not SHA_RE.match(head_sha or ""):
        raise Refusal("head-sha", "no se pudo leer la cabeza del PR")
    lines = body.splitlines()
    for n, line in enumerate(lines, start=1):
        if HUMAN_DECISION_LINE.match(line):
            raise Refusal("marker-human", f"línea {n}: HUMAN-DECISION sólo lo publica una persona, nunca un rol")
        if ROLE_LINE_RE.match(line):
            raise Refusal("role-line", f"línea {n}: la línea harness-role sólo la escribe post_pr_comment.py")
        if META_LINE_RE.match(line):
            raise Refusal("meta-line", f"línea {n}: la huella pr-meta-sha256 sólo la escribe post_pr_comment.py")
    for n, line in enumerate(lines[1:], start=2):
        if ANY_MARKER.match(line):
            raise Refusal("marker-position", f"línea {n}: un marcador sólo puede ir en la primera línea")
    head = lines[0].strip()
    if ANY_MARKER.match(head):
        mk = parse_marker(body)
        if mk is None:
            raise Refusal("marker-malformed", "marcador mal formado (SHA de 40 caracteres, veredicto exacto)")
        if MARKER_ROLES[mk[0]] != role:
            raise Refusal("marker-role", f"{mk[0]} sólo lo publica el rol {MARKER_ROLES[mk[0]]}")
        if mk[1] != head_sha:
            raise Refusal("marker-stale", "el marcador no nombra la cabeza actual del PR")


# --------------------------------------------------------------------------- tareas, PR y sprint


def task_of_branch(branch: str, cfg: dict) -> str | None:
    for prefix in (cfg["repo"]["taskBranchPrefix"], "fix/"):
        if branch.startswith(prefix):
            m = re.match(r"(T-\d{3})\b", branch[len(prefix):])
            return m[1] if m else None
    return None


def pr_kind(branch: str, cfg: dict) -> str:
    if branch.startswith(cfg["repo"]["taskBranchPrefix"]):
        return "task"
    if branch.startswith("fix/"):
        return "fix"
    if branch.startswith(cfg["repo"]["docsBranchPrefix"]):
        return "docs"
    return "other"


def roadmap_status(text: str | None, task_id: str) -> str | None:
    if text is None:
        return None
    for t in backlog.parse(text):
        if t["id"] == task_id:
            return t["status"]
    return None


def load_sprint(text: str | None):
    """Valida `docs/harness/sprint.json`. None si no hay sprint; negativa si existe pero es inválido."""
    if text is None:
        return None
    try:
        sp = json.loads(text)
    except ValueError:
        raise Refusal("sprint-invalid", f"{SPRINT_REL} no es JSON") from None
    if not isinstance(sp, dict):
        raise Refusal("sprint-invalid", f"{SPRINT_REL} no es un objeto")
    if not isinstance(sp.get("id"), int) or not isinstance(sp.get("goal"), str):
        raise Refusal("sprint-invalid", "faltan id (int) o goal (str)")
    try:
        start, end = date.fromisoformat(sp["start"]), date.fromisoformat(sp["end"])
    except (KeyError, TypeError, ValueError):
        raise Refusal("sprint-invalid", "start y end deben ser fechas AAAA-MM-DD") from None
    if end < start:
        raise Refusal("sprint-invalid", "end es anterior a start")
    tasks = sp.get("tasks")
    if not isinstance(tasks, list) or not all(isinstance(t, str) and TASK_RE.match(t) for t in tasks):
        raise Refusal("sprint-invalid", "tasks debe ser una lista de IDs T-XXX")
    if len(set(tasks)) != len(tasks):
        raise Refusal("sprint-invalid", "tasks tiene IDs repetidos")
    return sp


# --------------------------------------------------------------------------- gates de merge


def checks_state(checks: dict, required) -> tuple[str, list[str]]:
    """checks = {nombre: 'success'|'failure'|'pending'|...}. Devuelve ('green'|'pending'|'red', detalle)."""
    missing = [n for n in required if n not in checks]
    failing = [n for n in required if checks.get(n) not in (None, "success", "pending")]
    pending = [n for n in required if checks.get(n) == "pending"]
    if failing:
        return "red", failing
    if missing or pending:
        return "pending", missing + pending
    return "green", []


def evaluate_merge_gates(pr: dict, base: dict, account: str, cfg: dict) -> list[dict]:
    """Los gates de `merge_pr.py`. Todos fallan cerrados. Devuelve [{gate, ok, detail}] en orden.

    pr: number, state, baseRef, draft, crossRepo, mergeable, headRef, headSha, files, filesComplete,
        labels, comments [{author, body}], checks {nombre: estado}, roadmapAtHead (texto o None).
    base: {conclusion, headSha} de la última ejecución completa del workflow de salud en la base.
    """
    out = []

    def gate(name, ok, detail=""):
        out.append({"gate": name, "ok": bool(ok), "detail": detail})

    sha = pr.get("headSha") or ""
    gate("state", pr.get("state") == "OPEN", f"estado {pr.get('state')}")
    gate("base", pr.get("baseRef") == cfg["repo"]["baseBranch"], f"base {pr.get('baseRef')}")
    gate("draft", pr.get("draft") is False, "es borrador" if pr.get("draft") else "")
    gate("same-repo", pr.get("crossRepo") is False, "viene de un fork" if pr.get("crossRepo") else "")
    gate("mergeable", pr.get("mergeable") == "MERGEABLE", f"mergeable={pr.get('mergeable')}")
    gate("head-sha", bool(SHA_RE.match(sha)), "" if SHA_RE.match(sha) else "SHA de cabeza no válido")

    state, names = checks_state(pr.get("checks") or {}, cfg["ci"]["requiredChecks"])
    gate("verify", state == "green", "" if state == "green" else f"{state}: {', '.join(names)}")

    verdict = review_verdict_at(pr.get("comments") or [], sha, account)
    gate("pr-review", verdict == "APPROVED", f"veredicto en la cabeza: {verdict or 'ninguno'}")

    files = pr.get("files") or []
    exempt = pr.get("filesComplete") is True and all_exempt(files, cfg["repo"]["qaExemptPaths"])
    qa_ok = exempt or qa_pass_at(pr.get("comments") or [], sha, account)
    gate("qa", qa_ok, "exento (sólo rutas qaExemptPaths)" if exempt else ("" if qa_ok else "sin QA-PASS en la cabeza"))

    bad = sorted(set(pr.get("labels") or []) & set(blocking_labels(cfg)))
    gate("labels", not bad, f"etiquetas bloqueantes: {', '.join(bad)}" if bad else "")

    kind = pr_kind(pr.get("headRef") or "", cfg)
    if kind in ("task", "fix"):
        tid = task_of_branch(pr.get("headRef") or "", cfg)
        st = roadmap_status(pr.get("roadmapAtHead"), tid) if tid else None
        gate("task", st in ("x", "~"), f"{tid or 'sin tarea'}: estado en ROADMAP de la cabeza = {st!r}")
    else:
        try:
            ok = pr.get("roadmapAtHead") is not None and bool(backlog.parse(pr["roadmapAtHead"]))
        except Exception:  # noqa: BLE001 - un ROADMAP ilegible es un fallo, no un permiso
            ok = False
        gate("task", ok, "" if ok else "ROADMAP ilegible en la cabeza")

    # Con la base en rojo sólo puede entrar el arreglo (`fix/`): sus checks, ya exigidos en verde, corren
    # sobre la base más el arreglo. Sin conclusión conocida, o en otro estado, falla cerrado también para él.
    conclusion = base.get("conclusion")
    fixes_red_base = kind == "fix" and conclusion in ("failure", "timed_out")
    gate("main-healthy", conclusion == "success" or fixes_red_base,
         f"base: {conclusion}" + (" (se admite: PR fix/ que arregla la base)" if fixes_red_base else ""))
    return out


# --------------------------------------------------------------------------- tabla de decisión


def pr_facts(pr: dict, account: str, cfg: dict) -> dict:
    """Hechos derivados de un PR que usa la tabla de decisión."""
    sha = pr.get("headSha") or ""
    comments = pr.get("comments") or []
    files = pr.get("files") or []
    decision = human_decision_index(comments, cfg)
    # Una decisión humana válida reinicia los topes de QA y de revisión: cuentan los marcadores posteriores.
    counted = comments if decision is None else comments[decision + 1:]
    verdict = review_verdict_at(comments, sha, account)
    digest = review_meta_at(comments, sha, account)
    meta_changed = (verdict is not None and digest is not None and pr.get("title") is not None
                    and meta_digest(pr.get("title"), pr.get("body")) != digest)
    state, names = checks_state(pr.get("checks") or {}, cfg["ci"]["requiredChecks"])
    return {
        "number": pr.get("number"),
        "kind": pr_kind(pr.get("headRef") or "", cfg),
        "task": task_of_branch(pr.get("headRef") or "", cfg),
        "draft": pr.get("draft"),
        "mergeable": pr.get("mergeable"),
        "labels": sorted(pr.get("labels") or []),
        "checks": state,
        "checksDetail": names,
        "qaRequired": not (pr.get("filesComplete") is True and all_exempt(files, cfg["repo"]["qaExemptPaths"])),
        "qaPassAtHead": qa_pass_at(comments, sha, account),
        "qaFailAtHead": qa_fail_at(comments, sha, account),
        "qaFailures": qa_failures(counted, account),
        "humanDecision": (HUMAN_DECISION_RE.match(first_line(comments[decision]["body"]))[1]
                          if decision is not None else None),
        "verdictAtHead": verdict,
        "metaChangedAfterVerdict": meta_changed,
        "reviewRounds": review_rounds(counted, account),
        "specialists": matching_specialists(files, cfg),
    }


EXTEND_MAX = 3  # tareas que la fila 22c propone al PO: como los carriles por defecto


def _escalated_prs(facts: dict, cfg: dict) -> set[int]:
    """PR que la fila 4 escala en esta foto (sin `needs-human` todavía)."""
    limits = cfg["sprint"]
    return {p["number"] for p in facts.get("prs", []) if "needs-human" not in p["labels"]
            and (p["qaFailures"] >= limits["maxQaFailures"] or p["reviewRounds"] > limits["maxReviewRounds"])}


def blocked_by_people(facts: dict, cfg: dict) -> set[str]:
    """Tareas abiertas del sprint que esperan a una persona o a algo que nadie va a avanzar (T-260).

    Bloqueada: apartada por el repartidor (`facts["parked"]`); con PR y todos sus PR en `needs-human` (o a punto
    de escalarse por la fila 4); sin PR y con etiqueta bloqueante no permitida; o sin PR, con diseño `listo` y una
    dependencia sin hacer de la que ninguna es una tarea abierta del sprint no bloqueada (punto fijo, así una
    cadena bloqueada al final se bloquea entera). Todo lo demás es lanzable (el PO o el TL lo resuelven).
    """
    sprint = facts.get("sprint")
    if sprint is None:
        return set()
    roadmap = {t["id"]: t for t in facts.get("roadmap", [])}
    open_tasks = [t for t in sprint["tasks"] if roadmap.get(t, {}).get("status") == " "]
    parked, allow = set(facts.get("parked", [])), set(facts.get("allow", []))
    designs = facts.get("designs", {})
    done = {i for i, t in roadmap.items() if t["status"] == "x"}
    escalated = _escalated_prs(facts, cfg)
    prs_of: dict[str, list[dict]] = {}
    for p in facts.get("prs", []):
        if p.get("task"):
            prs_of.setdefault(p["task"], []).append(p)
    blocked: set[str] = set()
    for t in open_tasks:
        prs = prs_of.get(t, [])
        if t in parked:
            blocked.add(t)
        elif prs:
            if all("needs-human" in p["labels"] or p["number"] in escalated for p in prs):
                blocked.add(t)
        elif (roadmap[t]["tags"] & backlog.BLOCKING_TAGS) - allow:
            blocked.add(t)
    changed = True
    while changed:
        changed = False
        for t in open_tasks:
            if t in blocked or prs_of.get(t) or designs.get(t) != "listo":
                continue
            undone = [d for d in roadmap[t]["deps"] if d not in done]
            if undone and not any(d in open_tasks and d not in blocked for d in undone):
                blocked.add(t)
                changed = True
    return blocked


def extend_candidates(facts: dict) -> list[str]:
    """Tareas del backlog que la fila 22c propone al PO (T-260), en orden del ROADMAP y como mucho `EXTEND_MAX`.

    `[ ]` fuera del sprint, con todas sus dependencias hechas, sin `#human`/`#hold` (ni con `--allow`),
    `#gpu`/`#data` sólo con `--allow`, sin PR abierto, sin diseño `bloqueado` y no apartadas.
    """
    sprint = facts.get("sprint") or {}
    in_sprint = set(sprint.get("tasks") or [])
    allow, parked = set(facts.get("allow", [])), set(facts.get("parked", []))
    in_pr = {p["task"] for p in facts.get("prs", []) if p.get("task")}
    designs = facts.get("designs", {})
    roadmap = facts.get("roadmap", [])
    done = {t["id"] for t in roadmap if t["status"] == "x"}
    out = []
    for t in roadmap:
        tid = t["id"]
        if t["status"] != " " or tid in in_sprint or tid in in_pr or tid in parked:
            continue
        if designs.get(tid) == "bloqueado" or t["tags"] & {"human", "hold"} or (t["tags"] & backlog.BLOCKING_TAGS) - allow:
            continue
        if all(d in done for d in t["deps"]):
            out.append(tid)
        if len(out) == EXTEND_MAX:
            break
    return out


def decide(facts: dict, cfg: dict) -> list[dict]:
    """Aplica la tabla de decisión (docs/harness/METHODOLOGY.md) y devuelve las acciones en orden.

    La primera acción que no es `fall-through` es la sugerida. Es una sugerencia: el orquestador
    decide con la tabla y verifica. `needs-judgement` = la fila necesita algo que el script no lee.

    facts: currentBranch, trackedChanges, base {conclusion, inProgress}, today (AAAA-MM-DD),
           sprint (dict|None), roadmap (lista de backlog.parse sobre la base), designs {T-XXX: estado},
           prs (lista de pr_facts), allow (etiquetas bloqueantes permitidas).
    """
    acts = []
    base_branch = cfg["repo"]["baseBranch"]
    limits = cfg["sprint"]

    def act(row, action, items=(), why="", fall=False, judgement=False, **extra):
        acts.append({"row": row, "action": action, "items": list(items), "why": why,
                     "fallThrough": fall, "needsJudgement": judgement, **extra})

    if facts.get("currentBranch") == base_branch:
        act("1", "leave-base", why="estás en la rama base: stash de cambios rastreados y switch --detach",
            fall=not facts.get("trackedChanges"))

    base = facts.get("base") or {}
    base_red = base.get("conclusion") in ("failure", "timed_out")
    # Con el arreglo de la base ya abierto en un PR `fix/`, la fila 2 está hecha: el PR sigue su ciclo
    # (QA, revisión, merge); repetir la fila 2 sólo relanzaría al mismo agente para decir que espera.
    fix_in_flight = any(p["kind"] == "fix" for p in facts.get("prs", []))
    if base_red and not fix_in_flight:
        act("2", "base-red", why="la base está en rojo: sin merges; clasificar el fallo (config→infra, "
            "código→dev en una rama fix/)", judgement=True)

    prs = [p for p in facts.get("prs", []) if "needs-human" not in p["labels"]]

    for p in prs:
        reasons = []
        if p["qaFailures"] >= limits["maxQaFailures"]:
            reasons.append(f"{p['qaFailures']} fallos de QA")
        if p["reviewRounds"] > limits["maxReviewRounds"]:
            reasons.append(f"{p['reviewRounds']} rondas de revisión")
        if reasons:
            act("4", "label-needs-human", [p["number"]], "; ".join(reasons), fall=True)
    escalated = {a["items"][0] for a in acts if a["row"] == "4"}
    prs = [p for p in prs if p["number"] not in escalated]

    sprint = facts.get("sprint")
    roadmap = {t["id"]: t for t in facts.get("roadmap", [])}
    today = facts.get("today") or date.today().isoformat()
    # Con un PR de docs abierto, el PO ya tiene trabajo en vuelo (plan, groom o review): no se le vuelve a
    # llamar hasta que ese PR se mergee, o cada paso abriría otro PR con el mismo sprint.
    po_busy = any(p["kind"] == "docs" for p in facts.get("prs", []))
    if sprint is None and not po_busy:
        act("3", "po plan", why="no hay sprint activo")

    for p in prs:
        if p["checks"] == "red":
            act("7/11", "ci-failing", [p["number"]], "check requerido en rojo: config→infra, código→dev, "
                "docs→po pr-fix", judgement=True)
    for p in prs:
        if p["mergeable"] == "CONFLICTING":
            role = {"docs": "po pr-fix"}.get(p["kind"], "dev merge")
            act("9", role, [p["task"] or p["number"]], "conflicto con la base")
    for p in prs:
        if "pr-changes" in p["labels"] and p["verdictAtHead"] == "CHANGES-REQUESTED":
            role = "po pr-fix" if p["kind"] == "docs" else "dev review-round"
            act("12", role, [p["task"] or p["number"]], "el revisor pide cambios en la cabeza")
    for p in prs:
        if p["qaFailAtHead"]:
            act("12b", "dev qa-round", [p["task"] or p["number"]], "QA-FAIL en la cabeza")

    green = [p for p in prs if p["checks"] == "green" and p["mergeable"] != "CONFLICTING"]
    for p in green:
        if not p["draft"] and p["qaRequired"] and not p["qaPassAtHead"] and not p["qaFailAtHead"]:
            act("13", "qa recheck", [p["task"] or p["number"]], "sin QA-PASS en la cabeza actual")
    for p in green:
        if p["draft"] and not p["qaRequired"]:
            act("13b", "mark-ready", [p["number"]], "PR exento de QA: listo para revisión", fall=True)
    for p in green:
        qa_ok = p["qaPassAtHead"] or not p["qaRequired"]
        # Título/cuerpo editados tras el veredicto con la misma cabeza (T-252): con `pr-changes` puesto sigue
        # mandando la fila 12 (el autor aún no ha dado la ronda por hecha).
        stale = p["metaChangedAfterVerdict"] and (
            p["verdictAtHead"] == "APPROVED"
            or (p["verdictAtHead"] == "CHANGES-REQUESTED" and "pr-changes" not in p["labels"]))
        if (p["verdictAtHead"] is None or stale) and qa_ok and (not p["draft"] or not p["qaRequired"]):
            act("14", "pr-review", [p["number"]], "título/cuerpo editados después del veredicto en la misma "
                "cabeza" if stale else "sin veredicto para la cabeza actual")
    for p in green:
        if not p["draft"] and p["verdictAtHead"] == "APPROVED":
            if p["metaChangedAfterVerdict"]:
                continue  # el revisor ve primero el título/cuerpo nuevos (fila 14)
            # Con la base en rojo sólo entra el PR que la arregla (`fix/`; su CI ya corre sobre base + arreglo).
            if base.get("inProgress") or (base_red and p["kind"] != "fix"):
                continue
            act("15", "merge" if cfg["merge"]["auto"] else "report-approved", [p["number"]],
                "aprobado en la cabeza y checks en verde", fall=not cfg["merge"]["auto"])
    for p in green:
        if p["draft"] and p["qaRequired"] and "dev-done" in p["labels"] and not p["qaFailAtHead"]:
            act("19", "qa", [p["task"] or p["number"]], "entregado, esperando a QA")

    if sprint is not None:
        in_pr = {p["task"] for p in facts.get("prs", []) if p["task"]}
        allow = set(facts.get("allow", []))
        open_tasks = [t for t in sprint["tasks"] if roadmap.get(t, {}).get("status") == " "]
        done = {i for i, t in roadmap.items() if t["status"] == "x"}
        designs = facts.get("designs", {})
        if (sprint["end"] < today or not open_tasks) and not po_busy:
            act("22", "po review", why="sprint terminado o vencido: cerrar y planificar el siguiente")
        blocked_design = [t for t in open_tasks if designs.get(t) == "bloqueado" and t not in in_pr]
        if blocked_design and not po_busy:
            act("5", "po groom", blocked_design, "el TL marcó el diseño como bloqueado")
        parked = set(facts.get("parked", []))  # apartadas por el repartidor: la foto no las cuenta como trabajo
        workable = []
        for t in open_tasks:
            task = roadmap[t]
            if t in in_pr or t in parked or designs.get(t) == "bloqueado":
                continue
            if (task["tags"] & backlog.BLOCKING_TAGS) - allow:
                continue
            workable.append(t)
        # `replanteado`: diseño bloqueado, pero el PO ya cambió la tarea en el ROADMAP después; rediseña el TL.
        undesigned = [t for t in workable if t not in designs or designs[t] == "replanteado"]
        if undesigned:
            act("20", "tl design", undesigned, "tareas del sprint sin diseño o replanteadas por el PO")
        ready = [t for t in workable if designs.get(t) == "listo"
                 and all(d in done for d in roadmap[t]["deps"])]
        if ready:
            act("21", "dev", ready[:1], "diseño listo y dependencias hechas", allItems=list(ready))
        if open_tasks and not po_busy and set(open_tasks) <= blocked_by_people(facts, cfg):
            candidates = extend_candidates(facts)
            if candidates:
                act("22c", "po extend", candidates, "todo lo abierto del sprint espera a una persona: "
                    "el PO amplía el sprint con las siguientes elegibles del backlog")
            else:
                act("22b", "po groom", open_tasks, "todo lo abierto del sprint espera a un humano o a una "
                    "etiqueta y no hay nada elegible que añadir")

    pending = [p["number"] for p in prs if p["checks"] == "pending"]
    if pending:
        act("23", "wait-checks", pending, "checks pendientes")
    act("24", "idle", why="nada accionable")

    # El sprint vencido (22) va antes de empezar trabajo nuevo (20, 21): lo que quede pasa al siguiente sprint.
    order = ["1", "2", "4", "3", "5", "7/11", "9", "12", "12b", "13", "13b", "14", "15", "19",
             "22", "20", "21", "22c", "22b", "23", "24"]
    acts.sort(key=lambda a: order.index(a["row"]))
    return acts


def suggested(acts: list[dict]) -> dict:
    return next(a for a in acts if not a["fallThrough"])


# --------------------------------------------------------------------------- E/S: git y gh


class Runner:
    """Ejecuta git/gh sin variables GIT_* del llamante (no se puede redirigir a otro repo)."""

    def __init__(self, root: Path = ROOT):
        self.root = root

    def env(self):
        return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def run(self, args: list[str], check: bool = True, input: str | None = None) -> str:
        r = subprocess.run(args, cwd=self.root, env=self.env(), text=True, capture_output=True, check=False,
                           input=input)
        if check and r.returncode != 0:
            raise Refusal("command", f"{args[0]} {args[1] if len(args) > 1 else ''} falló "
                          f"(código {r.returncode}): {r.stderr.strip()[-300:]}")
        return r.stdout

    def ok(self, args: list[str]) -> bool:
        return subprocess.run(args, cwd=self.root, env=self.env(), capture_output=True,
                              check=False).returncode == 0

    def git(self, *args: str, check: bool = True) -> str:
        return self.run(["git", *args], check=check)

    def gh_json(self, *args: str):
        out = self.run(["gh", *args])
        try:
            return json.loads(out) if out.strip() else None
        except ValueError:
            raise Refusal("github-unavailable", f"respuesta no JSON de gh {' '.join(args[:2])}") from None

    def show(self, ref: str, path: str) -> str | None:
        r = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=self.root, env=self.env(),
                           text=True, capture_output=True, check=False)
        return r.stdout if r.returncode == 0 else None


def gh_account(run: Runner) -> str:
    login = run.run(["gh", "api", "user", "--jq", ".login"]).strip()
    if not re.fullmatch(r"[A-Za-z0-9-]+", login):
        raise Refusal("github-unavailable", "no se pudo leer la cuenta de gh")
    return login


def required_checks_at(run: Runner, repo: str, sha: str, names) -> dict:
    """Estado del último check run de cada nombre requerido en `sha`."""
    data = run.gh_json("api", f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest")
    seen: dict[str, list[str]] = {}
    for cr in (data or {}).get("check_runs", []):
        if cr.get("name") in names:
            state = "pending" if cr.get("status") != "completed" else (cr.get("conclusion") or "unknown")
            seen.setdefault(cr["name"], []).append(state)
    return {name: aggregate_check_states(states) for name, states in seen.items()}


def aggregate_check_states(states: list[str]) -> str:
    """Un mismo check puede correr varias veces (push y pull_request): basta un fallo para el rojo."""
    if any(s not in ("success", "pending") for s in states):
        return "failure"
    if "pending" in states:
        return "pending"
    return "success"


def read_pr(run: Runner, repo: str, number: int) -> dict:
    fields = ("number,url,state,baseRefName,isDraft,isCrossRepository,mergeable,headRefName,"
              "headRefOid,changedFiles,files,comments,labels,title,body")
    raw = run.gh_json("pr", "view", str(number), "--repo", repo, "--json", fields)
    if not raw:
        raise Refusal("github-unavailable", f"no se pudo leer el PR #{number}")
    files = [f["path"] for f in raw.get("files") or []]
    return {
        "number": raw["number"],
        "url": raw.get("url"),
        "state": raw.get("state"),
        "baseRef": raw.get("baseRefName"),
        "draft": raw.get("isDraft"),
        "crossRepo": raw.get("isCrossRepository"),
        "mergeable": raw.get("mergeable"),
        "headRef": raw.get("headRefName"),
        "headSha": raw.get("headRefOid"),
        "title": raw.get("title"),
        "body": raw.get("body"),
        "files": files,
        "filesComplete": len(files) == raw.get("changedFiles"),
        "labels": [lb["name"] for lb in raw.get("labels") or []],
        "comments": [{"author": (c.get("author") or {}).get("login"), "body": c.get("body", "")}
                     for c in raw.get("comments") or []],
    }


def base_health(run: Runner, repo: str, cfg: dict) -> dict:
    wf, br = cfg["ci"]["mainHealthWorkflow"], cfg["repo"]["baseBranch"]
    done = run.gh_json("run", "list", "--repo", repo, "--branch", br, "--workflow", wf, "--event",
                       "push", "--status", "completed", "--limit", "1", "--json", "conclusion,headSha")
    busy = run.gh_json("run", "list", "--repo", repo, "--branch", br, "--workflow", wf, "--event",
                       "push", "--status", "in_progress", "--limit", "1", "--json", "headSha")
    last = (done or [{}])[0]
    return {"conclusion": last.get("conclusion"), "headSha": last.get("headSha"),
            "inProgress": bool(busy)}


def print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False))


def main_guard(fn):
    """Envoltorio de los CLI: una negativa imprime `FAIL code: reason` y sale con 1."""

    def wrapper():
        try:
            return fn() or 0
        except Refusal as e:
            print(str(e), file=sys.stderr)
            return 1

    return wrapper
