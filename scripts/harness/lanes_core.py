"""Lógica pura del repartidor de carriles: qué carril ejecuta qué acción de `/sprint next`.

Sin E/S. Recibe las acciones de `snapshot.py --json` (`actions`, con `allItems` en la fila 21) y los
`facts`, y decide qué candidatos arrancan en qué carriles libres. La regla central: dos carriles nunca
trabajan la misma tarea (un PR cuenta como su tarea; un PR sin tarea, como `PR-<número>`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

# Tipo de cada fila de la tabla de decisión:
# - barrier: sólo arranca con todos los carriles vacíos y, mientras corre, no se lanza nada más (el PO);
# - global: como mucho una en curso (base en rojo, merge, TL);
# - item: trabajo sobre una tarea o PR concreto, en paralelo con otras tareas;
# - inline: la hace el repartidor sin sesión;
# - none: no lanza nada.
ROW_KIND: dict[str, str] = {
    "3": "barrier", "5": "barrier", "22": "barrier", "22b": "barrier",
    "22c": "barrier",
    "2": "global", "15": "global", "20": "global",
    "7/11": "item", "9": "item", "12": "item", "12b": "item", "13": "item", "14": "item",
    "19": "item", "21": "item",
    "1": "inline", "4": "inline", "13b": "inline",
    "23": "none", "24": "none",
}


@dataclass(frozen=True)
class Candidate:
    """Un paso lanzable: fila, acción, lo que se pasa a `--item` y las tareas que ocupa."""

    row: str
    action: str
    item: str
    keys: frozenset[str]


@dataclass
class DispatchState:
    """Estado del repartidor: carriles en curso, tareas apartadas (tarea → huella) y frenos."""

    running: dict[int, Candidate]
    parked: dict[str, str]
    hold: bool = False
    paused_until: float = 0.0


def step_cut(now: float, started: float, last_progress: float, iter_timeout: float, step_max: float) -> str | None:
    """Motivo por el que hay que cortar un paso: `"max"` (tope absoluto), `"idle"` (sin progreso) o None.

    `"max"` gana si coinciden. Pura: el reloj lo inyecta quien llama (T-246, ADR-023).
    """
    if now - started >= step_max:
        return "max"
    if now - last_progress >= iter_timeout:
        return "idle"
    return None


def validate_snapshot(snap: object) -> None:
    """Comprueba la forma de la foto que usan `expand`, `item_fingerprints` y el repartidor.

    Lanza `TypeError` con el primer defecto: así una foto con basura cuenta como foto fallida y no rompe el bucle.
    """
    if not isinstance(snap, dict):
        raise TypeError("la foto no es un objeto JSON")
    actions = snap.get("actions")
    if not isinstance(actions, list):
        raise TypeError("la foto no trae `actions`")
    for i, a in enumerate(actions):
        if not isinstance(a, dict):
            raise TypeError(f"actions[{i}] no es un objeto")
        if not isinstance(a.get("row"), str) or not isinstance(a.get("action"), str):
            raise TypeError(f"actions[{i}] sin `row` o `action` de texto")
        if not isinstance(a.get("items"), list):
            raise TypeError(f"actions[{i}] sin lista `items`")
        if "allItems" in a and not isinstance(a["allItems"], list):
            raise TypeError(f"actions[{i}].allItems no es una lista")
    facts = snap.get("facts", {})
    if not isinstance(facts, dict):
        raise TypeError("`facts` no es un objeto")
    prs = facts.get("prs") or []
    if not isinstance(prs, list) or not all(isinstance(p, dict) and isinstance(p.get("number"), int)
                                            and not isinstance(p.get("number"), bool) for p in prs):
        raise TypeError("`facts.prs` debe ser una lista de PR con `number` entero")
    roadmap = facts.get("roadmap") or []
    if not isinstance(roadmap, list) or not all(isinstance(t, dict) for t in roadmap):
        raise TypeError("`facts.roadmap` debe ser una lista de objetos")
    sprint = facts.get("sprint") or {}
    if not isinstance(sprint, dict) or not isinstance(sprint.get("tasks") or [], list):
        raise TypeError("`facts.sprint.tasks` debe ser una lista")
    for name in ("designs", "base"):
        if not isinstance(facts.get(name) or {}, dict):
            raise TypeError(f"`facts.{name}` no es un objeto")


def task_key(item: str | int, prs: list[dict]) -> str:
    """Tarea que ocupa un elemento: un número de PR pasa a su tarea (o `PR-<n>`); un ID de tarea se queda."""
    text = str(item)
    if not text.isdigit():
        return text
    number = int(text)
    for p in prs:
        if p.get("number") == number:
            return p.get("task") or f"PR-{number}"
    return f"PR-{number}"


def expand(actions: list[dict], facts: dict) -> list[Candidate]:
    """Convierte las acciones en candidatos, en el orden de `actions`.

    La fila 21 da uno por cada elemento de `allItems`; la 20 y las barreras, uno solo con los elementos
    unidos por comas que ocupa todas sus tareas (sin elementos, `item=""`); el resto, uno por elemento. Se
    omiten las filas `inline` y `none`.
    """
    prs = facts.get("prs") or []
    out: list[Candidate] = []
    for a in actions:
        row, action = a["row"], a["action"]
        kind = ROW_KIND.get(row, "none")
        if kind in ("inline", "none"):
            continue
        items = a.get("allItems", a["items"]) if row == "21" else a["items"]
        if row == "20" or kind == "barrier":
            keys = frozenset(task_key(i, prs) for i in items)
            out.append(Candidate(row, action, ",".join(str(i) for i in items), keys))
        elif not items:
            out.append(Candidate(row, action, "", frozenset()))
        else:
            out.extend(Candidate(row, action, str(i), frozenset({task_key(i, prs)})) for i in items)
    return out


def _parked(c: Candidate, st: DispatchState, item_fps: dict[str, str]) -> bool:
    """Sigue apartado si alguna de sus tareas está apartada y su huella no ha cambiado (o no se conoce)."""
    return any(k in st.parked and item_fps.get(k, st.parked[k]) == st.parked[k] for k in c.keys)


def assign(cands: list[Candidate], st: DispatchState, free_lanes: list[int], item_fps: dict[str, str],
           now: float) -> list[tuple[int, Candidate]]:
    """Asigna candidatos a carriles libres, en orden, sin repetir tarea.

    Nada arranca con `hold` o con la pausa vigente, ni con una barrera en curso. Una barrera sólo arranca
    con todos los carriles vacíos y sin nada asignado antes en esta llamada; la primera barrera que no puede
    arrancar corta el recorrido para que nada se le cuele por detrás. Una barrera con alguna tarea apartada
    (misma huella) no es lanzable y se salta sin cortar. Como mucho una global en curso.
    """
    if st.hold or st.paused_until > now:
        return []
    if any(ROW_KIND.get(c.row) == "barrier" for c in st.running.values()):
        return []
    busy = set().union(*(c.keys for c in st.running.values()))
    global_on = any(ROW_KIND.get(c.row) == "global" for c in st.running.values())
    # Sin duplicados (conservando el orden) y sin carriles que ya estén ocupados.
    lanes = [k for k in dict.fromkeys(free_lanes) if k not in st.running]
    out: list[tuple[int, Candidate]] = []
    for c in cands:
        if not lanes:
            break
        kind = ROW_KIND.get(c.row, "none")
        if kind == "barrier":
            if _parked(c, st, item_fps):
                continue  # apartada con la misma huella: no lanzable, como una barrera sin elementos filtrada
            if not st.running and not out:
                out.append((lanes.pop(0), c))
            break
        if kind not in ("global", "item"):
            continue
        if c.keys & busy or _parked(c, st, item_fps):
            continue
        if kind == "global":
            if global_on:
                continue
            global_on = True
        out.append((lanes.pop(0), c))
        busy |= c.keys
    return out


# ---------------------------------------------------------------- huellas

_PR_FP_FIELDS = ("headSha", "labels", "checks", "mergeable", "verdictAtHead", "qaPassAtHead", "qaFailAtHead",
                  "humanDecision")


def _sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def global_fingerprint(snapshot: dict, refs: str) -> str:
    """Huella del estado global: los mismos campos que `fingerprint()` de `dev_loop.sh` más el texto de `refs`.

    Entran sprint, designs, prs, base, trackedChanges, los pares (id, estado) del ROADMAP y `suggested`;
    no `today` ni `currentBranch`.
    """
    f = snapshot.get("facts", {})
    keep = {k: f.get(k) for k in ("sprint", "designs", "prs", "base", "trackedChanges")}
    keep["roadmap"] = [(t.get("id"), t.get("status")) for t in f.get("roadmap", [])]
    keep["suggested"] = snapshot.get("suggested")
    return _sha([keep, refs])


def item_fingerprints(facts: dict, branch_shas: dict[str, str], extra=()) -> dict[str, str]:
    """Huella por tarea (o `PR-<n>`): su PR, su entrada del ROADMAP, el estado de sus dependencias, su diseño
    y el SHA de su rama.

    De la entrada entran estado, título, dependencias y etiquetas: un groom que la reescribe cambia la huella.
    El estado de cada dependencia también, para que una tarea apartada por esperarla vuelva al reparto cuando
    la dependencia cambia. Hay una entrada por cada tarea del sprint, por cada PR y por cada clave de `extra`
    (que añade claves que calcular, no contenido); cambiar el PR de una tarea no toca las demás.
    """
    prs = facts.get("prs") or []
    roadmap = {t.get("id"): t for t in facts.get("roadmap", [])}
    designs = facts.get("designs") or {}
    keys = list((facts.get("sprint") or {}).get("tasks") or [])
    keys += [task_key(p["number"], prs) for p in prs]
    keys += list(facts.get("extendable") or [])  # candidatas de la fila 22c (las apartadas no están: van en `extra`)
    keys += list(extra)
    out: dict[str, str] = {}
    for k in dict.fromkeys(keys):
        pr_facts = [{f: p.get(f) for f in _PR_FP_FIELDS} for p in prs if task_key(p["number"], prs) == k]
        task = roadmap.get(k) or {}
        entry = {f: task.get(f) for f in ("status", "title", "deps", "tags")}
        deps = [(d, (roadmap.get(d) or {}).get("status")) for d in task.get("deps") or []]
        out[k] = _sha([pr_facts, entry, deps, designs.get(k), branch_shas.get(k)])
    return out


def human_prs(facts: dict) -> list[tuple[int, str, str]]:
    """PR abiertos que esperan a una persona (etiqueta `needs-human`): (número, SHA de cabeza, URL)."""
    return [(p["number"], p.get("headSha") or "", p.get("url") or f"PR #{p['number']}")
            for p in facts.get("prs") or [] if "needs-human" in (p.get("labels") or [])]


def parked_tasks(st: DispatchState) -> list[str]:
    """Claves `T-XXX` apartadas, ordenadas (las `fila-N` y `PR-N` no son tareas del ROADMAP)."""
    return sorted(k for k in st.parked if re.fullmatch(r"T-\d+", k))


def changed_parked(st: DispatchState, facts: dict, item_fps: dict[str, str]) -> list[str]:
    """Tareas apartadas, sin PR abierto, cuya huella de hoy se conoce y es distinta de la guardada (T-322).

    Una huella guardada vacía no se compara. Las que tienen PR se comparan cuando una fila las ofrece (`assign`):
    su huella lleva campos como `mergeable`, que cambian solos tras cada merge.
    """
    with_pr = {p.get("task") for p in facts.get("prs") or []}
    return [k for k in parked_tasks(st)
            if k not in with_pr and st.parked[k] and item_fps.get(k, st.parked[k]) != st.parked[k]]


def blocked_report(facts: dict, parked: list[str]) -> list[str]:
    """Líneas de `BLOCKED.md` sobre a quién se espera: tareas abiertas del sprint apartadas y PR `needs-human`."""
    roadmap = {t.get("id"): t for t in facts.get("roadmap") or []}
    sprint = (facts.get("sprint") or {}).get("tasks") or []
    open_parked = [t for t in sprint if t in parked and (roadmap.get(t) or {}).get("status") == " "]
    lines: list[str] = []
    humans = human_prs(facts)
    if humans:
        lines += ["PR que esperan a una persona (`needs-human`):", ""]
        lines += [f"- #{n}: {url}" for n, _, url in humans]
        lines += ["", "Decide, publica un comentario `HUMAN-DECISION <sha>` y quita `needs-human` (METHODOLOGY.md).", ""]
    if open_parked:
        lines += ["Tareas del sprint bloqueadas (apartadas por el repartidor):", ""]
        lines += [f"- {t}: {(roadmap.get(t) or {}).get('title') or ''}".rstrip(": ") for t in open_parked]
        lines.append("")
    return lines


# ---------------------------------------------------------------- resultado de una sesión

_VERDICT_RE = re.compile(r"—\s*(idle|locked|ok|waiting|blocked|stale)\b")
_LIMIT_RE = re.compile(r"(usage|rate) limit|limit reached|out of extra usage", re.IGNORECASE)
_RESET_RE = re.compile(r"usage limit reached\|(\d+)", re.IGNORECASE)
_AUTH_RE = re.compile(r"Failed to authenticate|claude auth login|setup-token")


@dataclass
class Outcome:
    """Resultado de una sesión `claude -p`: veredicto, línea resumen, fin del límite (epoch) y consumo."""

    verdict: str
    line: str
    reset: int | None
    turns: int
    minutes: float


def classify_log(path: Path) -> Outcome:
    """Clasifica el log de una sesión (`classify_result` y `summary_line` de `dev_loop.sh`).

    `auth` sólo sin `result` (líneas sueltas) o con el último `result` en error; `limit` sólo si el último
    `result` no trae un `RESULT:` válido; si no, manda la línea `RESULT:` (y `is_error` es `failed`). Sin evento `result`, `failed`. Turnos y
    minutos se suman de todos los eventos `result`.
    """
    results: list[dict] = []
    stray: list[str] = []
    try:
        lines = Path(path).read_text(errors="ignore").splitlines()
    except OSError:
        lines = []
    for raw in lines:
        try:
            ev = json.loads(raw)
        except ValueError:
            stray.append(raw)
            continue
        if isinstance(ev, dict) and ev.get("type") == "result":
            results.append(ev)
        elif not isinstance(ev, dict):
            stray.append(raw)
    texts = [str(e.get("result", "")) for e in results]
    turns = sum(e.get("num_turns") or 0 for e in results)
    minutes = round(sum(e.get("duration_ms") or 0 for e in results) / 60000, 1)
    result_lines = [ln for t in texts for ln in t.splitlines() if ln.startswith("RESULT:")]
    lasts = [t.strip().splitlines()[-1] for t in texts if t.strip()]
    line = (result_lines[-1] if result_lines else lasts[-1] if lasts else "")[:300]

    if not results:
        auth = _AUTH_RE.search("\n".join(stray))
        return Outcome("auth" if auth else "failed", line, None, turns, minutes)
    last = results[-1]
    last_text = texts[-1] + " " + str(last.get("subtype", ""))
    if last.get("is_error") and _AUTH_RE.search(last_text):
        return Outcome("auth", line, None, turns, minutes)
    last_valid = any(_VERDICT_RE.search(ln) for ln in texts[-1].splitlines() if ln.startswith("RESULT:"))
    if not last_valid:
        m = _RESET_RE.search(last_text)
        if m:
            return Outcome("limit", line, int(m.group(1)), turns, minutes)
        if _LIMIT_RE.search(last_text):
            return Outcome("limit", line, None, turns, minutes)
    if last.get("is_error") or not result_lines:
        return Outcome("failed", line, None, turns, minutes)
    v = _VERDICT_RE.findall(result_lines[-1])
    return Outcome(v[-1] if v else "failed", line, None, turns, minutes)
