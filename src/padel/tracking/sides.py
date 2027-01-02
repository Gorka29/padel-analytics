"""El lado de cada compañero como suposición, en un paso POSTERIOR al tracker y a la ropa (T-312, ADR-044). Sólo numpy.

*Lado* es izquierda o derecha vista desde la propia mitad. `review_sides` aprende el de los dos jugadores de cada pareja
con juego acumulado y supone que lo conservan: si tras una duda (hueco o los dos muy juntos) salen cambiados de forma
sostenida, intercambia sus dos nombres. No es una prueba de identidad, decide cada pareja sin mirar a la otra y nunca
intercambia a dos rivales. Si el comienzo no deja saber cuál era el lado, se calla en vez de corregir (T-315, ADR-047).

**La regla depende de la duración del vídeo (T-318, ADR-049).** En los de 20 minutos o menos (`is_short_video`), un
cambio de lado cuyo cruce se vio entero deja de atribuirse a una duda que está a ≥ `SEEN_COST_S` de evidencia: se anota
como cambio visto y conserva los nombres. Un signo que cambia por lo indicado a mano no es un cruce visto. Y si tras un
cambio conservado así (`real`) saldría una corrección (`assumed`), la pareja entera se calla (`unknown`): lo que se iba
a corregir puede ser su vuelta de verdad.

**En los de más de 20 minutos ese paso no se ejecuta y el fallo sigue:** una pérdida de detecciones cerca de un cambio
real puede «corregirlo» y dejar a la pareja con los nombres cambiados. El mismo juego puede decidirse distinto en un
vídeo de 19 minutos y en uno de 21.

Límites de la regla de los cortos:

- una duda a < 5 s de evidencia de un cambio visto se sigue corrigiendo, quizá en falso;
- si la duda tapa el cambio o los dos no se ven, no hay cruce que mirar;
- un error de nombres en una duda durante un cruce de saque que acaba ≥ 5 s después deja de corregirse: el cruce de
  vuelta parece un cambio visto, la pareja se calla y el error queda como lo dio el tracker;
- un error real a ≥ 5 s de su duda con un cruce a la vista deja de corregirse;
- un error real posterior a un cambio conservado no se corrige y la pareja se calla;
- un `real` sin ninguna duda cerca seguido de una vuelta real junto a una duda barata deja mal el resto del vídeo (es
  de la regla anterior y sigue igual);
- con posiciones ruidosas, un paso de ruido que acaba donde podía estar el compañero o excede lo andable en más de `SEEN_HARD_M` impide reconocer el cruce, y más fácilmente si el compañero lleva un rato sin verse;
  entonces decide la regla anterior, con su fallo;
- **los errores de nombres que ocurren con los compañeros juntos o sin verse suelen parecer un cruce visto:** no dan
  ningún salto. Lo que evita dejarlos sin corregir es el coste mínimo de `SEEN_COST_S`;
- **un intercambio a la vista con los compañeros a menos de 1,1 m a 10 fps o 0,7 m a 30 cabe en lo que puede andar una persona y pasa por cruce.** Si a los dos les faltan fotogramas, el límite sube 6 m por cada segundo
  entre dos observaciones (2,3 m con 0,3 s).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from padel.court import NET_Y
from padel.tracking.clothing import ClothingDecision, side_changes
from padel.tracking.players import PlayerTrack
from padel.types import PLAYER_IDS, TEAMS

SWITCH_S = 22.0  # s: coste de cada cambio de estado en los tramos
DOUBT_TOL_S = 14.0  # s de evidencia que puede costar llevar un cambio hasta una duda
NEAR_M = 0.5  # m: con los compañeros más juntos hay duda
CLEAR_MIN = 0.50  # acuerdo mínimo en ventanas para decir que la pareja tiene lados
MAX_SEEN = 2  # con tantos cambios no debidos a una duda, «no se sabe»
RELEARN_S = 75.0  # s netos para aprender un lado nuevo que no llega hasta el final
REF_S = 12.0  # s netos del tramo de referencia
START_S = 5.0  # s netos del lado contrario a la referencia que hacen dudoso el comienzo (T-315)
GAP_S = 0.3  # s sin ver a uno a partir de los que hay duda
# s sobre los que se promedia la separación (5 fotogramas a 30 fps). Por debajo de 12 fps en la ventana sólo entra un
# fotograma y no se promedia nada: uno suelto con un compañero encima del otro cuenta como duda
NEAR_SMOOTH_S = 1.0 / 6.0
BLOCK_S = 1.0  # s por bloque de evidencia
LATERAL_M = 3.0  # m de diferencia lateral que valen evidencia plena
DT_MAX_S = 0.3  # s: tope de lo que aporta un fotograma
WINDOW_S = 20.0  # s de las ventanas del acuerdo
JUMP_M = 1.0  # m: el compañero aparece donde se perdió (o volvió) el que falta
CROSS_MPS = 6.0  # m/s: velocidad a la que pudieron cruzarse sin verse
CROSS_SLACK_M = 0.5  # m de margen sobre esa distancia
SEEN_COST_S = 5.0  # s de evidencia desde los que un cambio cuyo cruce se vio ya no va a una duda (T-318)
SHORT_MAX_S = 1200.0  # s: duración del vídeo hasta la que vale esa regla (T-318)
SEEN_HARD_M = 1.5  # m sobre lo andable desde los que un paso es un salto vaya adonde vaya (T-318)

CONSTANTS = {"switch_s": SWITCH_S, "doubt_tol_s": DOUBT_TOL_S, "near_m": NEAR_M, "clear_min": CLEAR_MIN,
             "max_seen": MAX_SEEN, "relearn_s": RELEARN_S, "ref_s": REF_S, "gap_s": GAP_S,
             "near_smooth_s": NEAR_SMOOTH_S, "block_s": BLOCK_S, "lateral_m": LATERAL_M, "dt_max_s": DT_MAX_S,
             "window_s": WINDOW_S, "jump_m": JUMP_M, "cross_mps": CROSS_MPS, "cross_slack_m": CROSS_SLACK_M,
             "start_s": START_S, "seen_cost_s": SEEN_COST_S, "short_max_s": SHORT_MAX_S, "seen_hard_m": SEEN_HARD_M}


@dataclass
class SideDecision:
    """Decisión sobre una pareja. **Ninguna es segura.**

    - `assumed`: nombres intercambiados en `[cut_frame, end_frame)`. Puede ser FALSA. Formas conocidas: la pareja cambió
      de lado sin que se la viera; la referencia se aprendió con los nombres cambiados y lo que se deshace es su vuelta
      correcta (la vuelta de la jugada inicial quedó tapada por la duda, la jugada inicial duró ≥ `SWITCH_S` netos, los
      nombres estaban cambiados desde el principio, un error empezó a la vista antes de `START_S` o después de
      `RELEARN_S`, o la pareja empezó cruzada, volvió un rato corto a la vista, se cruzó otra vez y hubo una duda, de
      modo que la vuelta corta no llega a ser un tramo); el último tramo, que con una duda al empezar sólo necesita unos
      11 s netos, es una jugada corta; una jugada larga a la vista quedó entre dos dudas; o un cambio visto tenía una
      duda cerca, antes o después, a no más de `DOUBT_TOL_S` de evidencia (unos 14 s). En los vídeos de 20 minutos o
      menos, sólo a menos de `SEEN_COST_S` (5 s) si el cruce se vio entero, sin contar un giro indicado a mano
      (T-318).
    - `real`: cambio de lado visto sin duda; se conservan los nombres. También puede ser FALSO: un error de nombres largo
      que empieza sin duda se aprende como cambio. `play`: jugada larga; no se toca (entre dos dudas sale `assumed`).
    - `unknown`: la pareja no tiene lados claros, o (vídeos de 20 minutos o menos, T-318) detrás de un `real` que se
      conservó pese a tener una duda salía una corrección. Nada cambia (única anotación, más las `manual`).
    - `unclear_start`: había algo que corregir, pero el comienzo del vídeo no deja saber cuál era el lado, y la pareja se
      calla entera (única anotación, más las `manual`; nada cambia). El comienzo es dudoso si (1) hasta el final del
      tramo de referencia hubo ≥ `START_S` netos del lado contrario, contados desde el principio; (2) la referencia tiene
      < `SWITCH_S` netos, su final se atribuye a una duda y entre el cambio y la duda hay más de `BLOCK_S / 2` de
      evidencia (el cambio cae en el borde de un bloque de `BLOCK_S`: contado desde la vuelta de verdad, el margen va de
      0,5 a cerca de 1 s); o (3) se anota un cambio `real` cuando el lado anterior sumaba < `RELEARN_S` netos, sin contar
      los tramos ya corregidos (ni suman ni restan). Indicar a mano el minuto de la vuelta quita el silencio.
      `cut_frame` es el primer fotograma y `evidence_s`, los segundos netos de la referencia.
    - `manual`: cambio indicado por el usuario, desde `cut_frame`.
    - `blocked`: la corrección contradecía lo que la ropa asegura y se ha descartado entera.

    `cut_frame` y `end_frame` son números de fotograma del vídeo (`end_frame=None`: hasta el final). `evidence_s` son
    los segundos netos de evidencia del tramo tal como salió de los dos estados, antes de llevar sus cortes a las dudas:
    no tienen por qué ser los de `[cut_frame, end_frame)` (en `unknown`, los brutos de todo el vídeo; en `manual`,
    0)."""

    team: str
    kind: str
    cut_frame: int
    end_frame: int | None
    evidence_s: float


def is_short_video(times: np.ndarray) -> bool:
    """¿El vídeo dura 20 minutos o menos? La duración es la del informe (`duration_s`): del primer instante al último
    más un periodo, así que no depende de dónde empiece `times` y los huecos sin filas también cuentan."""
    if len(times) < 2:
        return True
    return bool(times[-1] - times[0] + np.median(np.diff(times)) <= SHORT_MAX_S + 1e-6)


def _lateral(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Diferencia lateral en metros, positiva si `a` está a la derecha de `b` vista desde su mitad; `NaN` si están en
    mitades distintas o falta uno."""
    with np.errstate(invalid="ignore"):
        near = (pa[:, 1] < NET_Y) & (pb[:, 1] < NET_Y)
        far = (pa[:, 1] >= NET_Y) & (pb[:, 1] >= NET_Y)
        return np.where(near, pa[:, 0] - pb[:, 0], np.where(far, pb[:, 0] - pa[:, 0], np.nan))


def _evidence(times: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Evidencia por fotograma (s): positiva si `a` está a la derecha de `b`, vista desde su mitad."""
    dt = np.zeros(len(times))
    if len(times) > 1:
        dt[1:] = np.minimum(np.diff(times), DT_MAX_S)
        dt[0] = dt[1]
    return np.clip(np.nan_to_num(_lateral(pa, pb)) / LATERAL_M, -1.0, 1.0) * dt


def _states(net: np.ndarray) -> np.ndarray:
    """Programación dinámica de dos estados sobre los bloques: 0 (`a` a la izquierda) paga `+net`, 1 paga `−net`, y
    cada cambio `SWITCH_S`. En los empates no se cambia."""
    n = len(net)
    back = np.zeros((n, 2), int)
    cost = np.array([net[0], -net[0]])
    for j in range(1, n):
        new = np.empty(2)
        for s in (0, 1):
            other = 1 - s
            move = cost[other] + SWITCH_S < cost[s]
            back[j, s] = other if move else s
            new[s] = (cost[other] + SWITCH_S if move else cost[s]) + (net[j] if s == 0 else -net[j])
        cost = new
    states = np.empty(n, int)
    states[-1] = int(cost[1] < cost[0])
    for j in range(n - 1, 0, -1):
        states[j - 1] = back[j, states[j]]
    return states


def _agreement(net: np.ndarray, gross: np.ndarray) -> float:
    """Acuerdo en ventanas deslizantes: Σ|neta| / Σ bruta."""
    width = min(round(WINDOW_S / BLOCK_S), len(net))
    kernel = np.ones(width)
    total = float(np.convolve(gross, kernel, mode="valid").sum())
    return float(np.abs(np.convolve(net, kernel, mode="valid")).sum()) / total if total > 0 else 0.0


def _names_could_cross(times: np.ndarray, x: np.ndarray, y: np.ndarray, seen_y: np.ndarray, i0: int,
                       i1: int) -> bool:
    """¿Puede el hueco de `x` entre `i0` (última vez) e `i1` (reaparición) explicar un cruce de nombres con `y`?
    O bien `y` apareció en el sitio donde se perdió `x` o donde vuelve, o bien faltaron los dos y les dio tiempo a
    cruzarse: `y` pasa más de `GAP_S` sin verse entre dos observaciones seguidas `a < b` (que le falte un fotograma
    suelto no es faltar) y se llega de `x[i0]` a `y[b]` y de `y[a]` a `x[i1]`."""
    during = seen_y[np.searchsorted(seen_y, i0) : np.searchsorted(seen_y, i1, side="right")]
    if len(during) and np.linalg.norm(y[during][:, None, :] - x[[i0, i1]][None], axis=2).min() <= JUMP_M:
        return True
    first = max(int(np.searchsorted(seen_y, i0, side="right")) - 1, 0)  # la última en `i0` o antes, si la hay
    window = seen_y[first : np.searchsorted(seen_y, i1) + 1]  # hasta la primera en `i1` o después, si la hay
    a, b = window[:-1], window[1:]
    apart = times[b] - times[a] > GAP_S + 1e-9
    a, b = a[apart], b[apart]
    to_b = np.linalg.norm(y[b] - x[i0], axis=1) <= CROSS_MPS * (times[b] - times[i0]) + CROSS_SLACK_M
    from_a = np.linalg.norm(y[a] - x[i1], axis=1) <= CROSS_MPS * (times[i1] - times[a]) + CROSS_SLACK_M
    return bool((to_b & from_a).any())


def _doubts(times: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> list[int]:
    """Índices de las dudas de la pareja: la reaparición tras un hueco > `GAP_S` que puede explicar un cruce de nombres
    (`_names_could_cross`, con cada uno de los dos como el que falta) y el fotograma de mayor cercanía de cada tramo
    con los dos a < `NEAR_M` (diferencia promediada en `NEAR_SMOOTH_S`)."""
    found: set[int] = set()
    for x, y in ((pa, pb), (pb, pa)):
        seen = np.flatnonzero(np.isfinite(x[:, 0]))
        seen_y = np.flatnonzero(np.isfinite(y[:, 0]))
        found.update(int(i1) for i0, i1 in pairwise(seen)
                     if times[i1] - times[i0] > GAP_S + 1e-9 and _names_could_cross(times, x, y, seen_y, i0, i1))
    diff = pa - pb
    ok = np.isfinite(diff).all(axis=1)
    total = np.vstack([np.zeros((1, 2)), np.cumsum(np.where(ok[:, None], diff, 0.0), axis=0)])
    count = np.r_[0, np.cumsum(ok)]
    lo = np.searchsorted(times, times - NEAR_SMOOTH_S / 2 - 1e-9, side="left")
    hi = np.searchsorted(times, times + NEAR_SMOOTH_S / 2 + 1e-9, side="right")
    mean = (total[hi] - total[lo]) / np.maximum(count[hi] - count[lo], 1)[:, None]
    dist = np.where(ok, np.linalg.norm(mean, axis=1), np.inf)
    edges = np.flatnonzero(np.diff(np.r_[False, dist < NEAR_M, False].astype(int)))
    found.update(int(a + np.argmin(dist[a:b])) for a, b in zip(edges[::2], edges[1::2], strict=True))
    return sorted(found)


def _attribute(changes: list[int], states: list[int], doubts: list[int], favor: np.ndarray, times: np.ndarray,
               n: int) -> list[int | None]:
    """Duda a la que se debe cada cambio de estado, o `None` si se vio. `changes[i]` es el primer fotograma del estado
    nuevo, `states[i]` el estado que termina ahí y `favor` la suma acumulada de la evidencia a favor del estado 0.
    Llevar el cambio hasta la duda `d` cuesta la evidencia que hay entre medias a favor del estado que se pisa.

    De izquierda a derecha, y la duda de un cambio va después del corte y del cambio anteriores y antes del cambio
    siguiente: los cortes salen estrictamente crecientes."""
    out: list[int | None] = []
    for i, k in enumerate(changes):
        lo = 0
        if i:
            lo = max(changes[i - 1], changes[i - 1] if out[i - 1] is None else out[i - 1])
        hi = changes[i + 1] if i + 1 < len(changes) else n
        sign = 1.0 if states[i] == 0 else -1.0  # a favor del estado anterior
        best = None
        for d in doubts:
            if not lo < d < hi:
                continue
            between = favor[k] - favor[d] if d < k else favor[d] - favor[k]
            cost = sign * between if d < k else -sign * between
            key = (max(float(cost), 0.0), abs(float(times[d] - times[k])), d)
            if best is None or key < best:
                best = key
        out.append(best[2] if best is not None and best[0] <= DOUBT_TOL_S + 1e-9 else None)
    return out


def _crossing_fault(times: np.ndarray, pa: np.ndarray, pb: np.ndarray, toward: np.ndarray, turn: np.ndarray,
                    k: int) -> str | None:
    """`None` si se vio entero el cruce del cambio que empieza en `k`; si no, la condición que falla. `toward` es la
    diferencia lateral con el signo puesto a favor del lado nuevo. El cruce va de `a`, la última observación ≥
    `LATERAL_M / 2` en el lado viejo, a `b`, la primera ≥ `LATERAL_M / 2` en el nuevo desde un bloque antes del cambio;
    sin una de las dos, `"sin tramo"`. Con un cambio indicado a mano en `(a, b]` (ahí `turn` cambia de signo),
    `"manual"`: la diferencia lateral se vuelve porque lo dice el usuario, no porque se viera un cruce.

    `"salto"`: entre dos observaciones seguidas `p` y `q` de uno de los dos, un paso más largo de lo que puede andar (un
    intercambio de nombres da un salto) que además acaba donde podía estar el compañero o excede lo
    andable en más de `SEEN_HARD_M`. *Donde podía estar*: a menos de lo que mide el paso, más lo que pudo andar el
    compañero entre su última observación (en `p` o antes) y `p`. Ir hacia él no basta: un paso largo que se
    queda lejos del compañero es ruido de posición y no cuenta."""
    half = LATERAL_M / 2
    lo = int(np.searchsorted(times, times[k] - BLOCK_S - 1e-9))
    with np.errstate(invalid="ignore"):
        new = np.flatnonzero(toward[lo:] >= half)
        if not len(new):
            return "sin tramo"
        b = lo + int(new[0])
        old = np.flatnonzero(toward[:b] <= -half)
    if not len(old):
        return "sin tramo"
    a = int(old[-1])
    if (turn[a : b + 1] != turn[b]).any():
        return "manual"
    for x, y in ((pa, pb), (pb, pa)):
        seen = a + np.flatnonzero(np.isfinite(x[a : b + 1, 0]))
        step = np.linalg.norm(np.diff(x[seen], axis=0), axis=1)
        walk = CROSS_MPS * np.diff(times[seen])
        long = np.flatnonzero(step > walk + CROSS_SLACK_M)
        if not len(long):
            continue
        seen_y = np.flatnonzero(np.isfinite(y[:, 0]))  # en todo el vídeo, también antes de `a` (en `a` están los dos)
        last = seen_y[np.searchsorted(seen_y, seen[long], side="right") - 1]
        away = CROSS_MPS * (times[seen[long]] - times[last])  # lo que pudo andar el compañero desde que se le vio
        to_partner = np.linalg.norm(x[seen[long + 1]] - y[last], axis=1) < step[long] + away
        if (to_partner | (step[long] > walk[long] + SEEN_HARD_M)).any():
            return "salto"
    return None


def _change_figures(i: int, changes: list[int], states: list[int], favor: np.ndarray,
                    d: int | None) -> tuple[float | None, float]:
    """Del cambio `i`: los segundos de evidencia que cuesta llevarlo a la duda `d` (`None` sin duda) y los netos del
    tramo anterior, medido entre los cambios de `_states`, sin mover. Los usan la regla y sus medidas."""
    k = changes[i]
    sign = 1.0 if states[i] == 0 else -1.0  # a favor del estado anterior
    cost = None
    if d is not None:
        cost = max(float(sign * (favor[k] - favor[d]) if d < k else -sign * (favor[d] - favor[k])), 0.0)
    return cost, float(sign * (favor[k] - favor[changes[i - 1] if i else 0]))


def _keep_seen(due: list[int | None], changes: list[int], states: list[int], favor: np.ndarray, times: np.ndarray,
               pa: np.ndarray, pb: np.ndarray, turn: np.ndarray) -> list[int | None]:
    """Los cambios de `due` que se quedan como vistos (`None`): llevarlos a su duda cuesta ≥ `SEEN_COST_S`, el tramo
    anterior tiene ≥ `SWITCH_S` netos (medidos entre los cambios de `_states`, sin mover) y el cruce se vio entero.
    `turn` es −1 desde cada cambio indicado a mano, como en la evidencia. Se decide con todos los cambios ya atribuidos
    y no se busca otra duda."""
    out = list(due)
    lateral = _lateral(pa, pb) * turn
    for i, (k, d) in enumerate(zip(changes, due, strict=True)):
        if d is None:
            continue
        sign = 1.0 if states[i] == 0 else -1.0  # a favor del estado anterior
        cost, previous = _change_figures(i, changes, states, favor, d)
        if (cost >= SEEN_COST_S - 1e-9 and previous >= SWITCH_S - 1e-9
                and _crossing_fault(times, pa, pb, sign * lateral, turn, k) is None):
            out[i] = None
    return out


def _review_team(team: str, times: np.ndarray, frames: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                 manual: list[float]) -> tuple[list[SideDecision], list[tuple[int, int]]]:
    """Decisiones de una pareja e intervalos `[a, b)` (índices) en los que se intercambian sus nombres."""
    n = len(times)
    evidence = _evidence(times, pa, pb)
    told = []
    turn = np.ones(n)
    for k in sorted({int(np.searchsorted(times, t)) for t in manual}):  # en el mismo fotograma, una sola vez
        evidence[k:] *= -1.0
        turn[k:] *= -1.0
        told.append(SideDecision(team, "manual", int(frames[k]), None, 0.0))

    ids = np.floor((times - times[0]) / BLOCK_S + 1e-9).astype(int)
    net = np.bincount(ids, weights=evidence)
    gross = np.bincount(ids, weights=np.abs(evidence))
    unknown = [SideDecision(team, "unknown", int(frames[0]), None, float(gross.sum())), *told], []
    states = _states(net)[ids]
    changes = [int(k) for k in np.flatnonzero(np.diff(states)) + 1]
    bounds = [0, *changes, n]
    runs = [int(states[a]) for a in bounds[:-1]]
    favor = np.r_[0.0, np.cumsum(-evidence)]  # a favor del estado 0 (`a` a la izquierda)

    def strength(a: int, b: int, state: int) -> float:
        value = float(favor[b] - favor[a])
        return value if state == 0 else -value

    reference = next((i for i, s in enumerate(runs) if strength(bounds[i], bounds[i + 1], s) >= REF_S), None)
    if reference is None or _agreement(net, gross) < CLEAR_MIN:
        return unknown

    doubts = _doubts(times, pa, pb)
    due = _attribute(changes, runs, doubts, favor, times, n)  # due[i]: el cambio entre los tramos i e i+1
    first = due  # antes de `_keep_seen`: dice qué cambios tenían duda
    if is_short_video(times):  # T-318; en los de más de 20 minutos no cambia nada
        due = _keep_seen(due, changes, runs, favor, times, pa, pb, turn)
    cuts = [0, *(k if d is None else d for k, d in zip(changes, due, strict=True)), n]
    expected = runs[reference]
    start_a, start_b = bounds[reference], bounds[reference + 1]
    reference_s = strength(start_a, start_b, expected)
    # comienzo dudoso: ≥ `START_S` netos del lado contrario antes de que acabe la referencia,
    against = favor[: start_b + 1] * (-1.0 if expected == 0 else 1.0)
    unclear = bool(against.max() >= START_S - 1e-9)
    # o una referencia corta cuyo final se vio fuera de la duda a la que se atribuye
    if reference < len(due) and due[reference] is not None and reference_s < SWITCH_S - 1e-9:
        unclear |= abs(float(favor[start_b] - favor[due[reference]])) > BLOCK_S / 2 + 1e-9
    decisions: list[SideDecision] = []
    swaps: list[tuple[int, int]] = []
    kept = quiet = False  # T-318: hubo un `real` descartado de su duda; y detrás, una corrección
    for i in range(reference + 1, len(runs)):
        if runs[i] == expected:
            continue
        start, end = due[i - 1], due[i] if i < len(changes) else None
        to_end = i == len(runs) - 1
        a, b = cuts[i], cuts[i + 1]
        net_s = strength(bounds[i], bounds[i + 1], runs[i])
        if start is not None and (to_end or end is not None):
            # entre los cortes ya movidos a las dudas tiene que seguir mandando el estado cambiado
            kind = "assumed" if strength(a, b, runs[i]) > 1e-9 else "play"
            if kind == "assumed":
                swaps.append((a, b))
                quiet |= kept
        elif start is None and (to_end or net_s >= RELEARN_S):
            kind = "real"
            # o un lado nuevo aprendido cuando el anterior no estaba asentado
            settled_s = strength(start_a, bounds[i], expected) - sum(strength(u, v, expected) for u, v in swaps)
            unclear |= settled_s < RELEARN_S - 1e-9
            expected = runs[i]
            kept |= first[i - 1] is not None  # aquí `start` ya es `None`: tenía duda y se descartó
        else:
            kind = "play"
        decisions.append(SideDecision(team, kind, int(frames[a]), None if to_end else int(frames[b]), net_s))
    if sum(d.kind in ("real", "play") for d in decisions) >= MAX_SEEN:
        return unknown
    if unclear and swaps:  # sólo se calla si había algo que corregir
        return [SideDecision(team, "unclear_start", int(frames[0]), None, reference_s), *told], []
    if quiet:  # lo que se iba a corregir puede ser la vuelta de verdad: dejaría mal el resto del vídeo
        return unknown
    return [*decisions, *told], swaps


def _secured(team: str, clothing: list[ClothingDecision]) -> list[tuple[int, int]]:
    """Intervalos de fotogramas `[desde, hasta]` en los que la ropa asegura a los compañeros de `team`."""
    out = [(d.cut_frame, d.end_frame) for d in clothing if d.mates[team]]
    if out and any(d.ref_after_gap for d in clothing):
        out.append((clothing[0].cut_frame, clothing[0].end_frame))  # contiene la referencia
    return out


def review_sides(track: PlayerTrack, side_change_min_s: float, clothing: list[ClothingDecision] | None = None,
                 manual: dict[str, list[float]] | None = None) -> tuple[PlayerTrack, list[SideDecision]]:
    """Revisa por el lado la salida del tracker (o la de `review_clothing`, con sus decisiones en `clothing`). `manual`
    son los instantes, en segundos del vídeo, en que cada pareja cambió de lado según el usuario.

    Devuelve `(salida, decisiones)`; la entrada no se muta. Sin correcciones, posiciones, cajas y `side_changes` son
    idénticos a los de entrada. Ninguna decisión es segura: `assumed` y `real` pueden ser falsas (formas conocidas, en
    `SideDecision`). `side_change_min_s` es el del tracker y sólo se usa si hay correcciones. `ValueError` con una
    pareja desconocida o un instante no finito o fuera del vídeo."""
    times = np.asarray(track.times, float)
    frames = np.asarray(track.frames)
    manual = manual or {}
    for team, instants in manual.items():
        if team not in TEAMS:
            raise ValueError(f"pareja desconocida: {team!r}")
        for t in instants:
            if not (np.isfinite(t) and len(times) and times[0] <= t <= times[-1]):
                raise ValueError(f"instante de cambio de lado no finito o fuera del vídeo: {t!r}")
    positions = [track.positions[p].copy() for p in PLAYER_IDS]
    bboxes = [track.bboxes[p].copy() for p in PLAYER_IDS]
    decisions: list[SideDecision] = []
    corrected = False
    for team, pids in TEAMS.items():
        if len(times) == 0:
            break
        i, j = (PLAYER_IDS.index(p) for p in pids)
        found, swaps = _review_team(team, times, frames, track.positions[pids[0]], track.positions[pids[1]],
                                    list(manual.get(team, ())))
        secured = _secured(team, clothing or [])
        for a, b in swaps:
            cut, end = int(frames[a]), None if b == len(times) else int(frames[b])
            if any(cut <= hi and (end is None or end > lo) for lo, hi in secured):
                for d in found:
                    if d.kind == "assumed" and d.cut_frame == cut:
                        d.kind = "blocked"
                continue
            for arrays in (positions, bboxes):
                first = arrays[i][a:b].copy()
                arrays[i][a:b] = arrays[j][a:b]
                arrays[j][a:b] = first
            corrected = True
        decisions += found
    changes = side_changes(track, positions, side_change_min_s) if corrected else list(track.side_changes)
    out = PlayerTrack(times=track.times, frames=track.frames,
                      positions=dict(zip(PLAYER_IDS, positions, strict=True)), side_changes=changes,
                      bboxes=dict(zip(PLAYER_IDS, bboxes, strict=True)))
    return out, decisions
