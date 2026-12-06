"""Lógica pura del repartidor de carriles: qué carril ejecuta qué acción de `/sprint next`.

Sin E/S. Recibe las acciones de `snapshot.py --json` (`actions`, con `allItems` en la fila 21) y los
`facts`, y decide qué candidatos arrancan en qué carriles libres. La regla central: dos carriles nunca
trabajan la misma tarea (un PR cuenta como su tarea; un PR sin tarea, como `PR-<número>`).
"""

from __future__ import annotations

from dataclasses import dataclass

# Tipo de cada fila de la tabla de decisión:
# - barrier: sólo arranca con todos los carriles vacíos y, mientras corre, no se lanza nada más (el PO);
# - global: como mucho una en curso (base en rojo, merge, TL);
# - item: trabajo sobre una tarea o PR concreto, en paralelo con otras tareas;
# - inline: la hace el repartidor sin sesión;
# - none: no lanza nada.
ROW_KIND: dict[str, str] = {
    "3": "barrier", "5": "barrier", "22": "barrier", "22b": "barrier",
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
    arrancar corta el recorrido para que nada se le cuele por detrás. Como mucho una global en curso.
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
