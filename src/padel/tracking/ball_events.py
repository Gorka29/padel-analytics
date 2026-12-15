"""Eventos de pelota (bote / pared / golpe) con un modelo balístico por tramos (ADR-005).

Entre dos contactos la pelota sigue un arco con sólo gravedad (por defecto; con `EventParams.drag_k` > 0, T-027
y ADR-028, un arrastre cuadrático CONOCIDO linealizado por tramo: v̇ = −c·v − g·ẑ con c = k·ŝ y ŝ la rapidez media
del tramo, sin incógnitas nuevas). Con la cámara completa
derivada de la calibración del suelo:

* un arco 3D *libre* está mal condicionado (la gravedad apenas fija la profundidad), pero
* una **cadena de arcos unidos por contactos con planos conocidos** (suelo z=0, paredes
  x=0/10, y=0/20) sí lo está: cada contacto ancla un punto en un plano.

Modelo (para instantes de contacto, planos y factor tangencial κ fijos, todo es lineal):
  incógnitas  z = [p0 (3), v0 (3), una componente normal de salida por contacto con plano,
                   3 velocidades nuevas por contacto "libre" (golpe de pala)]
  restricción el punto de cada contacto con plano está en su plano (igualdad lineal)
  rebote      v_salida = v_entrada con las tangenciales × κ y la normal libre
  residuo     reproyección (filas algebraicas re-ponderadas por la profundidad)

Segmentación:
  1. Candidatos por GLR 2D (una cuadrática en la imagen frente a dos) con supresión de no máximos.
  2. Descenso por coordenadas: para cada contacto se prueba cada plano, "libre" o quitarlo, y
     el instante en una rejilla sub-fotograma, manteniendo los demás fijos. Se acepta la
     opción de menor RSS + penalización por parámetros (BIC) que sea físicamente válida
     (componente normal invertida, contacto dentro del plano real).

Lo publicado es el instante, el tipo y la posición en el suelo (bote) o del contacto con la
pared. Alturas y velocidades 3D del ajuste son internas y no se exponen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import minimize_scalar

from padel.court import COURT_LENGTH, COURT_WIDTH, G, PinholeCamera
from padel.tracking._chain_kernel import fit_chain_drag_kernel, fit_chain_kernel

# plano: (eje normal, valor, signo de la normal hacia dentro de la pista)
PLANES: dict[str, tuple[int, float, int]] = {
    "floor": (2, 0.0, +1),
    "left": (0, 0.0, +1),
    "right": (0, COURT_WIDTH, -1),
    "back_near": (1, 0.0, +1),
    "back_far": (1, COURT_LENGTH, -1),
}
FREE = "free"  # contacto sin plano: golpe de pala u otro cambio no físico


@dataclass
class EventParams:
    k: int = 5  # observaciones por lado para el GLR 2D
    max_window: int = 8  # fotogramas máximos por lado
    min_side: int = 3
    glr_threshold: float = 12.0
    nms_frames: int = 2
    search_frames: float = 3.0  # el instante se busca a ± esto alrededor del candidato
    coarse_step: float = 0.25  # fotogramas (búsqueda)
    # en los barridos el contacto ya está cerca: rejilla más corta y gruesa (el instante fino lo
    # da `refine_new` en las mejores propuestas); T-028: ~3,5× menos ajustes sin perder aciertos
    sweep_frames: float = 1.5
    sweep_step: float = 0.5
    fine_step: float = 0.05  # fotogramas (refinado final, ± coarse_step)
    pair_gap_frames: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5)  # separaciones de un par de contactos
    # T-181: dos contactos con plano seguidos (pared lejana + bote, bote + pared lateral...) a 2–13
    # fotogramas; ninguno se puede insertar solo (el arco siguiente no explicaría el otro)
    insert_pair_gaps: tuple[float, ...] = (3.0, 6.0, 12.0)  # fotogramas entre los dos
    insert_pair_top: int = 5  # propuestas de par que pasan a `refine_new`
    # un par sólo se propone con alguno de sus dos contactos a menos de esto (fotogramas) de un candidato 2D
    # (los candidatos del GLR quedan a ≲ 4 f del contacto real aun con contactos muy seguidos)
    insert_pair_cand_frames: float = 3.0
    # T-205: los pares sólo se prueban en una segunda pasada, si ninguna estrategia sin pares explica los
    # datos; con un candidato 2D ruidoso (ruido/pérdidas altos) un par malo entraba antes que la búsqueda
    # sin pares y la dejaba en otro valle. False = comportamiento de T-181.
    insert_pairs_second_pass: bool = True
    # T-205: rechazo de outliers que pasan `remove_outliers` (≲ 25 px). Se quita, de uno en uno y reajustando,
    # el punto cuyo residuo de la cadena final supera `outlier_k` σ robustos (σ de la mediana de los residuos: el
    # σ del GLR se infla con los propios outliers), con un tope de `max(outlier_max, outlier_max_frac · n)`
    # puntos, y se resegmenta una vez. 0 desactiva. P(r > 5σ) ≈ 4·10⁻⁶ por punto con ruido gaussiano.
    outlier_k: float = 5.0
    outlier_max: int = 5
    outlier_max_frac: float = 0.05
    # T-211: ráfagas de L = 3–12 fotogramas consecutivos desplazados un Δ constante (el detector se engancha a
    # otra cosa y vuelve). Entran y salen con un escalón de posición ≤ `max_jump_px` y dentro cada punto tiene
    # vecinos coherentes, así que ni `remove_outliers` ni el rechazo de T-205 las ven. `_find_bursts` las busca
    # antes de segmentar y las anula (NaN en una copia). `burst_k` = |Δ| mínimo en σ (0 desactiva y reproduce
    # T-205 bit a bit); `burst_max_frames` = longitud máxima de la ráfaga; `burst_glr` = ganancia mínima (σ²)
    # de «ráfaga» frente a «física» y frente a «dos contactos libres»; `burst_inner_k` = residuo máximo (σ) dentro
    # de la caja (el desplazamiento es constante); `burst_nms_frames` = NMS de los picos de borde (1: con 2 se
    # suprimen los bordes de ráfagas cortas). `burst_max_frames`, los bordes ±1 y el NMS van en fotogramas, así
    # que dependen de los fps. Valores del prototipo del diseño, sin ajustar contra el barrido.
    burst_k: float = 6.0
    burst_max_frames: int = 12
    burst_glr: float = 25.0
    burst_inner_k: float = 4.0
    burst_nms_frames: int = 1
    # T-215: base polinómica de los modelos de ráfaga (3 = cúbica; 2 reproduce T-211: con pocos puntos a cada lado
    # el Δ constante absorbía la curvatura de la proyección perspectiva) y tope de la fracción de observaciones
    # válidas del tramo que pueden anular las cajas (adimensional; ≤ 0 lo desactiva).
    burst_poly_deg: int = 3
    burst_max_frac: float = 0.25
    # T-219: suelo del tope. El tope es `burst_max_frac` · max(válidas del tramo, `burst_cap_min_valid`), así que
    # en tramos de menos de `burst_cap_min_valid` válidas cabe una caja real larga (48 = 4·`burst_max_frames`:
    # la caja más larga posible, 12 válidas, cabe bajo el tope 0,25 en cualquier tramo). 0 reproduce `main`
    # (tope por fracción pura). Se cuenta en observaciones, no en segundos: depende de los fps igual que
    # `burst_max_frames` (48 válidas ≈ 1,6 s a 30 fps, 0,8 s a 60 fps). Sin ajustar contra (d)/(g): sale de 4·12.
    burst_cap_min_valid: int = 48
    # T-223: ráfaga con el detector enganchado a una posición FIJA (no un desplazamiento Δ de la trayectoria):
    # `_burst_score` prueba además «polinomio sin pico libre + posición constante en la caja» (con ≥ `min_side`
    # válidas dentro y a cada lado, así que ninguna caja toca el primer ni el último fotograma del tramo).
    # False reproduce T-215 bit a bit en la misma plataforma (ruta de código idéntica).
    burst_static: bool = True
    # T-228: guarda del cúbico (sólo con `burst_poly_deg` >= 3; False reproduce `main` en la misma ruta de código).
    # (1) σ de una pareja de picos = mediana de los σ locales de las fronteras cuyas dos ventanas NO mezclan la caja
    # (con >= 5 así; si no, el σ global): el σ global se infla con la propia ráfaga en tramos cortos. (2) Con la
    # mejor caja, σ_b = min(σ global, σ local si el residuo de H1 (σ_h1) <= `burst_sigma_tol`·σ local, si no σ_h1) y la
    # puntuación se reescala (σ/σ_b)²; las puertas Δ y residuo usan σ_b. (3) Las cajas de >= `burst_subframe_min_frames`
    # fotogramas deben ganar además a «dos contactos libres con instante fraccionario» (nudos a ±0,1…0,9 f de los
    # bordes), que el control de nudos enteros no ve. `burst_sigma_tol` = 1,5 se eligió viendo (c) de T-228 (el diario
    # mide 1,0 y 2,0). Los fotogramas de `burst_subframe_min_frames`, la rejilla y las ventanas dependen de los fps.
    burst_cubic_guard: bool = True
    burst_subframe_min_frames: int = 6
    burst_sigma_tol: float = 1.5
    # T-229: guarda de coherencia de la caja (False reproduce `main` en la misma ruta de código). Con la mejor caja
    # (a, b] que ya pasó la puerta de score/Δ/residuo: (1) lado corto: una caja de >= `min_side` fotogramas se
    # rechaza si, más allá de `burst_side_gap` fotogramas de cada borde (<= a - gap o > b + gap), un lado tiene
    # < `min_side` válidas (el cúbico, el pico libre y el Δ se confunden: la caja absorbe un bote o el final del
    # tramo); (2) coherencia: se repite el ajuste de `_burst_score` en una ventana que excluye `burst_coherence_gap`
    # fotogramas junto a cada borde (el lado que se quedara con < `min_side` válidas conserva su ventana) y la caja
    # sólo se acepta si más de la mitad de sus válidas están a >= Δ/2 de la trayectoria sin la columna de caja: una
    # «caja» de datos buenos entre dos outliers aislados deja de ver desplazados los bordes que la fabricaban. Los dos
    # huecos van en fotogramas (dependen de los fps, como `burst_max_frames`) y se eligieron viendo (c) y (g) en la
    # precriba del diseño; el ½ y `min_side` no se ajustaron. `burst_side_gap` es 1 y no 2: con 2 la regla de lado
    # corto rechaza una ráfaga real de 12 f al inicio de un tramo corto (test de T-219) y con 1 no; el coste es que
    # no se resuelven i=469 (bote en 2,8 al inicio del tramo) ni i=273 de `burst_short --outliers 2`.
    # T-236 la ENCIENDE por defecto: la guarda de T-229 pierde ráfagas reales de 3 f de `neigh` (pelota de la pista
    # vecina) y `mirror` (reflejo) porque un fotograma de la propia ráfaga que queda dentro de la ventana dobla el
    # ajuste; `burst_coherence_gap_max` amplía el hueco de la coherencia, pero sólo si lo que quita de más son
    # outliers, así que la caja de datos buenos entre outliers aislados sigue rechazada. Con
    # `burst_coherence_gap_max <= burst_coherence_gap` es la guarda de T-229 bit a bit; con False, `main` previo.
    burst_coherence_guard: bool = True
    burst_coherence_gap: int = 1
    # T-236: hueco máximo (fotogramas, por lado; como `burst_max_frames` depende de los fps) de la coherencia.
    burst_coherence_gap_max: int = 3
    burst_side_gap: int = 1
    # T-233: continuidad de la caja (False reproduce `main` bit a bit, sin entrar en la rama nueva; sólo actúa con
    # `burst_coherence_guard`). Una «caja» de datos buenos entre outliers en un tramo corto sigue la trayectoria que
    # une sus dos lados: con un hueco (g1, g2) junto a los bordes (de `burst_coherence_gap` a `burst_continuity_gap_max`
    # fotogramas, y distinto de (g, g) sólo si lo que quita de más son outliers) se ajustan, sólo con los dos lados,
    # P = polinomio de grado `burst_poly_deg` y K = P + un pico libre con el nudo dentro de un lado (nunca en la caja);
    # se rechaza la caja si, con los DOS modelos, más de la mitad de sus válidas están a < Δ/2 de la trayectoria
    # interpolada (la ráfaga real queda a Δ). Los dos modelos a la vez, el hueco sólo sobre outliers y el máximo 2 se
    # eligieron viendo (c), la reserva 104-107 y `burst_count` (con 3 la reserva L10 baja a 33); el ½·Δ y la mayoría
    # son los de T-229. El hueco va en fotogramas (depende de los fps, como `burst_max_frames`).
    burst_continuity_guard: bool = True
    burst_continuity_gap_max: int = 2
    # Factor tangencial κ del rebote (rozamiento) que se prueba en la búsqueda. Con (1.0,)
    # (sin rozamiento, como el simulador) se cumple T-003; con rozamiento real el recall de
    # botes cae (κ=0,85 → ~45 %, κ=0,7 → ~35 %) y ni dejar libres las tangenciales ni una
    # rejilla de κ lo arreglaron (medido en T-003): pendiente en T-027.
    kappas: tuple[float, ...] = (1.0,)
    min_sigma_px: float = 1.0
    plane_margin: float = 0.5  # m fuera de los límites del plano admitidos
    max_wall_height: float = 6.0
    min_dv: float = 1.0  # m/s mínimos de cambio en un contacto con plano
    bic_per_param: float | None = None  # σ² por parámetro; None = ln(n_filas)
    # Coste extra (σ²) de un contacto "libre": sin jugador cerca, un cambio de velocidad
    # arbitrario en el aire es muy improbable; sin esto absorbe ruido y modelos casi correctos.
    free_penalty: float = 30.0
    sweeps: int = 3
    insert_rounds: int = 6  # inserciones de contactos que faltan (sin candidato 2D)
    insert_step: float = 1.0  # fotogramas entre posiciones probadas al insertar
    insert_min_gain: float = 15.0  # σ²: mejora mínima (además del BIC) para insertar un contacto
    insert_horizon_frames: float = 12.0  # horizonte para puntuar una inserción
    merge_frames: float = 5.0  # dos contactos a menos de esto se prueban fusionados en uno
    # T-213: dos contactos del mismo plano (no libre) a menos de esto son «gemelos»: un mínimo local
    # donde dos botes a ~1 f compensan un vecino mal situado, que `merge_close` (vecinos fijos) no
    # corrige. Se prueba quitar cada uno y recolocar el resto. Mismo valor que `merge_frames`, sin
    # ajustar contra métricas; 0 lo desactiva (resultado idéntico a antes de T-213).
    twin_repair_frames: float = 5.0
    noise_fit_ratio: float = 1.5  # RSS/σ² ≤ esto × g.d.l. = la cadena explica los datos
    plausible_margin: float = 1.0  # m: margen del filtro de plausibilidad de planos (T-028)
    reweight_iters: int = 1  # una reponderación por profundidad basta (mismo RSS que 2; T-028)
    split_gap_frames: int = 8  # un hueco más largo sin pelota parte la serie en tramos
    # T-212: tope de entradas de la memoria de costes de cada segmentador (`_Segmenter._cost`). La búsqueda
    # repite la mitad de sus ajustes (la 2.ª pasada de pares rehace el prefijo de la 1.ª); se guarda sólo el
    # coste (un flotante) por (corte, contactos exactos). Al llegar al tope se vacía (sigue siendo exacto: sólo
    # se recalcula). Medido hasta 85 871 entradas por tramo (outliers=3; SC7 de T-212) a ~0,45 KB/entrada
    # (tracemalloc): ~39 MB por tramo y ~90 MB en el tope de 200 k. 0 = sin memoria (referencia).
    cost_memo_max: int = 200_000
    # T-027 (ADR-028): arrastre cuadrático del aire CONOCIDO, k (m⁻¹; `padel.court.BALL_DRAG_K`), linealizado por
    # tramo: en cada tramo |v| se aproxima por una constante ŝ (media de Simpson del estado ajustado) y c = k·ŝ.
    # APAGADO por defecto (0 = el modelo de sólo gravedad de main, por el núcleo de main, bit a bit): con datos
    # sin arrastre encenderlo es un k erróneo, y en vídeo real k no se conoce (con k a ±25 % el escenario de la
    # medida da 12-15 falsos positivos en 80 golpes). No añade incógnitas (BIC y g.d.l. no cambian). `drag_iters` =
    # reajustes con la c actualizada (medido: 1 también cumple, sin ahorrar CPU). Encenderlo por defecto exige
    # vídeo real y robustez a k desconocido (decisión del PO).
    drag_k: float = 0.0
    drag_iters: int = 2

    def __post_init__(self):
        _check_drag(self.drag_k, self.drag_iters)


def _check_drag(drag_k, drag_iters) -> None:
    """`drag_k` finito y ≥ 0 (m⁻¹) y `drag_iters` entero ≥ 0 (0 = sin reajustes: gravedad sola); si no, ValueError."""
    if isinstance(drag_k, bool) or not isinstance(drag_k, (int, float, np.integer, np.floating)) \
            or not (math.isfinite(drag_k) and drag_k >= 0):
        raise ValueError(f"drag_k debe ser un número finito >= 0, no {drag_k!r}")
    if isinstance(drag_iters, bool) or not isinstance(drag_iters, (int, np.integer)) or drag_iters < 0:
        raise ValueError(f"drag_iters debe ser un entero >= 0, no {drag_iters!r}")


@dataclass
class Contact:
    t: float
    plane: str  # nombre de PLANES o FREE
    kappa: float = 1.0  # factor tangencial del rebote (1 = sin rozamiento)
    point: np.ndarray | None = None  # (x, y, z) del ajuste (interno)
    v_in: np.ndarray | None = None  # interno
    v_out: np.ndarray | None = None  # interno


@dataclass
class ChainFit:
    contacts: list[Contact]
    rss: float
    n_rows: int
    ok: bool = True
    drag_c: np.ndarray | None = None  # T-027: c (s⁻¹) usada en cada tramo (len(contacts) + 1); None sin arrastre


# ---------------------------------------------------------------- modelo lineal por tramos
def _n_unknowns(contacts: list[Contact]) -> int:
    return 6 + sum(3 if c.plane == FREE else 1 for c in contacts)


def _encode_contacts(contacts: list[Contact]):
    """Contactos → arrays del núcleo (instante, eje del plano o -1 si libre, valor del plano, κ).
    Una sola fuente de verdad para `fit_chain` y `_fit_cost`."""
    m = len(contacts)
    ct = np.empty(m)
    caxis = np.empty(m, np.int64)
    cval = np.zeros(m)
    ckap = np.empty(m)
    for k, c in enumerate(contacts):
        ct[k], ckap[k] = c.t, c.kappa
        if c.plane == FREE:
            caxis[k] = -1
        else:
            caxis[k], cval[k], _ = PLANES[c.plane]
    return ct, caxis, cval, ckap


def fit_chain(cam: PinholeCamera, t: np.ndarray, uv: np.ndarray, contacts: list[Contact],
              iters: int = 2, *, P: np.ndarray | None = None, drag_k: float = 0.0,
              drag_iters: int = 2) -> ChainFit:
    """Ajusta la cadena de arcos a las observaciones (t, uv) sin NaN; `contacts` ordenados.

    Usa el núcleo compilado (`_chain_kernel`, T-028); `_fit_chain_numpy` es la referencia.
    `P` (= `cam.P`, contigua) se puede pasar ya calculada: en la búsqueda se llama miles de veces.
    `drag_k` > 0 (T-027): arrastre conocido linealizado por tramo (`fit_chain_drag_kernel`; referencia
    `_fit_chain_drag_numpy`); con 0 se llama al núcleo de siempre, sin cambios."""
    _check_drag(drag_k, drag_iters)
    ct, caxis, cval, ckap = _encode_contacts(contacts)
    P = cam.P if P is None else P
    tt, uu = np.ascontiguousarray(t, dtype=float), np.ascontiguousarray(uv, dtype=float)
    if drag_k == 0.0:
        ok, rss, n_rows, pts, vin, vout = fit_chain_kernel(P, tt, uu, ct, caxis, cval, ckap, iters, G)
        cseg = None
    else:
        ok, rss, n_rows, pts, vin, vout, cseg = fit_chain_drag_kernel(
            P, tt, uu, ct, caxis, cval, ckap, iters, G, float(drag_k), int(drag_iters))
    if not ok:
        return ChainFit(contacts, np.inf, n_rows, ok=False, drag_c=cseg)
    out = [Contact(c.t, c.plane, c.kappa, pts[k], vin[k], vout[k]) for k, c in enumerate(contacts)]
    return ChainFit(out, rss, n_rows, drag_c=cseg)


def _fit_cost(P: np.ndarray, t: np.ndarray, uv: np.ndarray, contacts: list[Contact], prm: EventParams):
    """`(ok, rss)` de la cadena SIN crear `Contact` (T-212): equivale exactamente a
    `fit_chain(...)` seguido de `all(contact_valid(c, prm))` (mismo núcleo, mismas expresiones y mismo
    orden de comprobación sobre los arrays `pts/vin/vout`). `ok` es False si el ajuste falla o algún
    contacto con plano no es válido; entonces `rss` es `inf`. `P` = `cam.P` contigua."""
    ct, caxis, cval, ckap = _encode_contacts(contacts)
    if prm.drag_k == 0.0:
        ok, rss, _n_rows, pts, vin, vout = fit_chain_kernel(
            P, np.ascontiguousarray(t, dtype=float), np.ascontiguousarray(uv, dtype=float),
            ct, caxis, cval, ckap, prm.reweight_iters, G)
    else:
        _check_drag(prm.drag_k, prm.drag_iters)  # `prm` es mutable: se revalida aquí (rama con arrastre)
        ok, rss, _n_rows, pts, vin, vout, _cseg = fit_chain_drag_kernel(
            P, np.ascontiguousarray(t, dtype=float), np.ascontiguousarray(uv, dtype=float),
            ct, caxis, cval, ckap, prm.reweight_iters, G, float(prm.drag_k), int(prm.drag_iters))
    if not ok:
        return False, np.inf
    pts, vin, vout = pts.tolist(), vin.tolist(), vout.tolist()
    mg = prm.plane_margin
    for k, c in enumerate(contacts):
        if c.plane == FREE:
            continue
        axis, _, sign = PLANES[c.plane]
        if not (sign * vin[k][axis] < 0 < sign * vout[k][axis]):
            return False, np.inf
        d0, d1, d2 = (vout[k][i] - vin[k][i] for i in range(3))
        if math.sqrt(d0 * d0 + d1 * d1 + d2 * d2) < prm.min_dv:
            return False, np.inf
        x, y, z = pts[k]
        if not (-mg <= x <= COURT_WIDTH + mg and -mg <= y <= COURT_LENGTH + mg):
            return False, np.inf
        if not (c.plane == "floor" or -mg <= z <= prm.max_wall_height):
            return False, np.inf
    return True, rss


def _fit_chain_numpy(cam: PinholeCamera, t: np.ndarray, uv: np.ndarray, contacts: list[Contact],
                     iters: int = 2) -> ChainFit:
    """Versión de referencia en numpy de `fit_chain` (la de T-003), para los tests de equivalencia."""
    P = cam.P
    n_z = _n_unknowns(contacts)
    # estado al inicio de cada tramo como función lineal de z: pos = Pm z + pb, vel = Vm z + vb
    Pm = np.zeros((3, n_z))
    Pm[:, 0:3] = np.eye(3)
    Vm = np.zeros((3, n_z))
    Vm[:, 3:6] = np.eye(3)
    seg_start = [float(t[0])]
    seg_state = [(Pm, np.zeros(3), Vm, np.zeros(3))]
    cons_rows, cons_rhs, contact_state = [], [], []
    col = 6
    for c in contacts:
        Pm_s, pb_s, Vm_s, vb_s = seg_state[-1]
        d = c.t - seg_start[-1]
        Pc = Pm_s + Vm_s * d
        pc = pb_s + vb_s * d + np.array([0, 0, -0.5 * G * d * d])
        Vc = Vm_s
        vc = vb_s + np.array([0, 0, -G * d])
        Vo = np.zeros_like(Vc)
        vo = np.zeros(3)
        if c.plane == FREE:
            Vo[:, col : col + 3] = np.eye(3)
            col += 3
        else:
            axis, value, _ = PLANES[c.plane]
            cons_rows.append(Pc[axis])
            cons_rhs.append(value - pc[axis])
            Vo[axis, col] = 1.0
            col += 1
            for i in range(3):
                if i != axis:
                    Vo[i] = Vc[i] * c.kappa
                    vo[i] = vc[i] * c.kappa
        contact_state.append((Pc, pc, Vc, vc, Vo, vo))
        seg_start.append(c.t)
        seg_state.append((Pc, pc, Vo, vo))

    seg_idx = np.searchsorted(np.array(seg_start[1:]), t, side="right")
    a = t - np.array(seg_start)[seg_idx]
    SP, Sp, SV, Sv = (np.array(x) for x in zip(*seg_state))  # (n_tramos, ...)
    Mx = SP[seg_idx] + SV[seg_idx] * a[:, None, None]  # (n, 3, n_z)
    bx = Sp[seg_idx] + Sv[seg_idx] * a[:, None]
    bx[:, 2] -= 0.5 * G * a * a
    av_u = uv[:, :1] * P[2] - P[0]  # (n,4)
    av_v = uv[:, 1:2] * P[2] - P[1]
    rows = np.empty((2 * len(t), n_z))
    rhs = np.empty(2 * len(t))
    rows[0::2] = np.einsum("ni,nij->nj", av_u[:, :3], Mx)
    rows[1::2] = np.einsum("ni,nij->nj", av_v[:, :3], Mx)
    rhs[0::2] = -(np.einsum("ni,ni->n", av_u[:, :3], bx) + av_u[:, 3])
    rhs[1::2] = -(np.einsum("ni,ni->n", av_v[:, :3], bx) + av_v[:, 3])

    if cons_rows:
        # restricciones C z = d: z = z0 + N y, con N base del núcleo de C (QR de Cᵀ)
        C = np.array(cons_rows)
        m = len(C)
        Q, R = np.linalg.qr(C.T, mode="complete")
        if np.abs(np.diag(R[:m])).min() < 1e-12:
            return ChainFit(contacts, np.inf, 2 * len(t), ok=False)
        z0 = Q[:, :m] @ np.linalg.solve(R[:m].T, np.array(cons_rhs))
        N = Q[:, m:]
    else:
        z0 = np.zeros(n_z)
        N = np.eye(n_z)
    w = np.ones(len(rhs))
    RN = rows @ N
    r0 = rhs - rows @ z0
    for _ in range(iters + 1):
        y = np.linalg.lstsq(RN * w[:, None], r0 * w, rcond=None)[0]
        z = z0 + N @ y
        X = Mx @ z + bx
        depth = X @ P[2, :3] + P[2, 3]
        if np.any(depth <= 0.1):
            if not cons_rows:  # sin anclajes el arco libre puede salir detrás de la cámara
                depth = np.maximum(depth, 1.0)
            else:
                return ChainFit(contacts, np.inf, len(rhs), ok=False)
        w = np.repeat(1.0 / depth, 2)
    uvw = X @ P[:, :3].T + P[:, 3]
    rss = float(np.sum((uvw[:, :2] / uvw[:, 2:3] - uv) ** 2))
    out = [Contact(c.t, c.plane, c.kappa, Pc @ z + pc, Vc @ z + vc, Vo @ z + vo)
           for c, (Pc, pc, Vc, vc, Vo, vo) in zip(contacts, contact_state)]
    return ChainFit(out, rss, len(rhs))


def _e12v(c, tau):
    """(E1, E2, e^{−cτ}) del arrastre lineal v̇ = −c·v (vectorizado), igual que `_chain_kernel._e12`: serie en
    x = c·τ si |x| < 1e-3 (con c = 0: E1 = τ, E2 = τ²/2, decaimiento 1) y `expm1` fuera (sin cancelación)."""
    c, tau = np.broadcast_arrays(np.asarray(c, float), np.asarray(tau, float))
    x = c * tau
    ex = np.exp(-x)
    small = np.abs(x) < 1e-3
    cs = np.where(small, 1.0, c)
    e1_big = -np.expm1(-x) / cs
    e1 = np.where(small, tau * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0))), e1_big)
    e2 = np.where(small, tau * tau * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))),
                  (tau - e1_big) / cs)
    return e1, e2, ex


def _fit_chain_drag_numpy(cam: PinholeCamera, t: np.ndarray, uv: np.ndarray, contacts: list[Contact],
                          iters: int = 2, drag_k: float = 0.0, drag_iters: int = 2) -> ChainFit:
    """Versión de referencia en numpy de `fit_chain(..., drag_k=...)` (T-027, ADR-012): arrastre conocido
    linealizado por tramo. Mismo esquema que `_fit_chain_numpy` con E1/E2/decaimiento por tramo; c⁰ = 0 y
    `drag_iters` reajustes con c = k·ŝ (ŝ = media de Simpson de |v| del tramo). Devuelve la c usada."""
    P = cam.P
    n_z = _n_unknowns(contacts)
    m = len(contacts)
    t_end = float(t[-1])

    def fit_once(cseg: np.ndarray):
        Pm = np.zeros((3, n_z))
        Pm[:, 0:3] = np.eye(3)
        Vm = np.zeros((3, n_z))
        Vm[:, 3:6] = np.eye(3)
        seg_start = [float(t[0])]
        seg_state = [(Pm, np.zeros(3), Vm, np.zeros(3))]
        cons_rows, cons_rhs, contact_state = [], [], []
        col = 6
        for k, c in enumerate(contacts):
            Pm_s, pb_s, Vm_s, vb_s = seg_state[-1]
            d = c.t - seg_start[-1]
            e1, e2, ex = (float(x) for x in _e12v(cseg[k], d))
            Pc = Pm_s + Vm_s * e1
            pc = pb_s + vb_s * e1 + np.array([0, 0, -G * e2])
            Vc = Vm_s * ex
            vc = vb_s * ex + np.array([0, 0, -G * e1])
            Vo = np.zeros_like(Vc)
            vo = np.zeros(3)
            if c.plane == FREE:
                Vo[:, col : col + 3] = np.eye(3)
                col += 3
            else:
                axis, value, _ = PLANES[c.plane]
                cons_rows.append(Pc[axis])
                cons_rhs.append(value - pc[axis])
                Vo[axis, col] = 1.0
                col += 1
                for i in range(3):
                    if i != axis:
                        Vo[i] = Vc[i] * c.kappa
                        vo[i] = vc[i] * c.kappa
            contact_state.append((Pc, pc, Vc, vc, Vo, vo))
            seg_start.append(c.t)
            seg_state.append((Pc, pc, Vo, vo))

        seg_idx = np.searchsorted(np.array(seg_start[1:]), t, side="right")
        a = t - np.array(seg_start)[seg_idx]
        SP, Sp, SV, Sv = (np.array(x) for x in zip(*seg_state))
        e1, e2, _ex = _e12v(cseg[seg_idx], a)
        Mx = SP[seg_idx] + SV[seg_idx] * e1[:, None, None]
        bx = Sp[seg_idx] + Sv[seg_idx] * e1[:, None]
        bx[:, 2] -= G * e2
        av_u = uv[:, :1] * P[2] - P[0]
        av_v = uv[:, 1:2] * P[2] - P[1]
        rows = np.empty((2 * len(t), n_z))
        rhs = np.empty(2 * len(t))
        rows[0::2] = np.einsum("ni,nij->nj", av_u[:, :3], Mx)
        rows[1::2] = np.einsum("ni,nij->nj", av_v[:, :3], Mx)
        rhs[0::2] = -(np.einsum("ni,ni->n", av_u[:, :3], bx) + av_u[:, 3])
        rhs[1::2] = -(np.einsum("ni,ni->n", av_v[:, :3], bx) + av_v[:, 3])
        if cons_rows:
            C = np.array(cons_rows)
            mc = len(C)
            Q, R = np.linalg.qr(C.T, mode="complete")
            if np.abs(np.diag(R[:mc])).min() < 1e-12:
                return None
            z0 = Q[:, :mc] @ np.linalg.solve(R[:mc].T, np.array(cons_rhs))
            N = Q[:, mc:]
        else:
            z0 = np.zeros(n_z)
            N = np.eye(n_z)
        w = np.ones(len(rhs))
        RN = rows @ N
        r0 = rhs - rows @ z0
        for _ in range(iters + 1):
            y = np.linalg.lstsq(RN * w[:, None], r0 * w, rcond=None)[0]
            z = z0 + N @ y
            X = Mx @ z + bx
            depth = X @ P[2, :3] + P[2, 3]
            if np.any(depth <= 0.1):
                if not cons_rows:
                    depth = np.maximum(depth, 1.0)
                else:
                    return None
            w = np.repeat(1.0 / depth, 2)
        uvw = X @ P[:, :3].T + P[:, 3]
        rss = float(np.sum((uvw[:, :2] / uvw[:, 2:3] - uv) ** 2))
        out = [Contact(c.t, c.plane, c.kappa, Pc @ z + pc, Vc @ z + vc, Vo @ z + vo)
               for c, (Pc, pc, Vc, vc, Vo, vo) in zip(contacts, contact_state)]
        vstart = np.array([sv_m @ z + sv_b for (_, _, sv_m, sv_b) in seg_state])
        return rss, out, vstart, 2 * len(t)

    cseg = np.zeros(m + 1)
    res = fit_once(cseg)
    for _ in range(drag_iters):
        if res is None:
            break
        vstart = res[2]
        edges = [float(t[0]), *(c.t for c in contacts), t_end]
        cnew = np.empty(m + 1)
        for s in range(m + 1):
            d = max(edges[s + 1] - edges[s], 0.0)
            tot = 0.0
            for wgt, tau in ((1.0, 0.0), (4.0, 0.5 * d), (1.0, d)):
                e1, _e2, ex = (float(x) for x in _e12v(cseg[s], tau))
                v = vstart[s] * ex
                v[2] -= G * e1
                tot += wgt * float(np.linalg.norm(v))
            cnew[s] = drag_k * tot / 6.0
        cseg = cnew
        res = fit_once(cseg)
    if res is None:
        return ChainFit(contacts, np.inf, 2 * len(t), ok=False, drag_c=cseg)
    rss, out, _vs, n_rows = res
    return ChainFit(out, rss, n_rows, drag_c=cseg)


def contact_valid(c: Contact, prm: EventParams) -> bool:
    if c.plane == FREE:
        return True
    axis, _, sign = PLANES[c.plane]
    if not (sign * c.v_in[axis] < 0 < sign * c.v_out[axis]):
        return False
    dv = c.v_out - c.v_in
    if math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]) < prm.min_dv:
        return False
    x, y, z = c.point
    m = prm.plane_margin
    if not (-m <= x <= COURT_WIDTH + m and -m <= y <= COURT_LENGTH + m):
        return False
    return c.plane == "floor" or -m <= z <= prm.max_wall_height


# ---------------------------------------------------------------- candidatos 2D
def _poly_rss(t: np.ndarray, uv: np.ndarray, deg: int = 2) -> float:
    tt = t - t.mean()
    rss = 0.0
    for d in range(2):
        coef = np.polyfit(tt, uv[:, d], deg)
        rss += float(np.sum((np.polyval(coef, tt) - uv[:, d]) ** 2))
    return rss


def candidate_scores(t: np.ndarray, uv: np.ndarray, prm: EventParams):
    """GLR 2D por frontera i|i+1: una cuadrática en la imagen para ambos lados frente a una por
    lado. Devuelve (glr, σ en px estimado de los residuos locales)."""
    glr, sigma, _ = _candidate_scores_impl(t, uv, prm, False)
    return glr, sigma


def _candidate_scores_full(t: np.ndarray, uv: np.ndarray, prm: EventParams):
    """Como `candidate_scores` (T-228) y además, por frontera con σ local, `(left[0], left[-1], right[0], right[-1],
    σ local)` en un array (n, 5): `_find_bursts` los usa para el σ de una pareja de picos. Mismas operaciones y mismo
    orden que `candidate_scores` (los dos comparten `_candidate_scores_impl`): `(glr, σ)` idénticos bit a bit."""
    return _candidate_scores_impl(t, uv, prm, True)


def _candidate_scores_impl(t: np.ndarray, uv: np.ndarray, prm: EventParams, want_local: bool):
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    n = len(t)
    glr_num = np.full(n, np.nan)
    sig = []
    loc = []
    for i in range(n - 1):
        left = idx[(idx <= i) & (idx > i - prm.max_window)][-prm.k :]
        right = idx[(idx > i) & (idx <= i + prm.max_window)][: prm.k]
        if len(left) < prm.min_side + 1 or len(right) < prm.min_side + 1:
            continue
        both = np.r_[left, right]
        rl, rr = _poly_rss(t[left], uv[left]), _poly_rss(t[right], uv[right])
        glr_num[i] = _poly_rss(t[both], uv[both]) - rl - rr
        dof = 2 * (len(left) - 3) + 2 * (len(right) - 3)
        if dof > 0:
            s_loc = np.sqrt((rl + rr) / dof)
            sig.append(s_loc)
            if want_local:
                loc.append((left[0], left[-1], right[0], right[-1], s_loc))
    sigma = max(prm.min_sigma_px, float(np.median(sig)) if sig else prm.min_sigma_px)
    return glr_num / sigma**2, sigma, (np.array(loc, float) if loc else np.zeros((0, 5)))


def _peaks(score: np.ndarray, threshold: float, nms: int) -> list[int]:
    # Desempate determinista (T-237): a igualdad exacta de GLR gana el índice menor (`kind="stable"`). El empate es
    # estructural: un fotograma NaN entre dos válidos hace que `glr[i]` y `glr[i + 1]` separen los mismos dos
    # fotogramas válidos y valgan lo mismo; la regla elige la frontera pegada al último fotograma válido. El
    # `argsort` por defecto lo resolvía según la plataforma (macOS y Linux daban picos distintos). Con esta regla
    # las cifras de (c) y (g) son las fijadas en los tests de T-237 y cumplen los umbrales con el margen que fijó
    # el PO (las de T-228/T-229 se midieron con el `argsort` por defecto y difieren algo). Los casi-empates (`np.isclose`) no se tratan: moverían picos sin motivo medido.
    order = np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable")
    taken = np.zeros(len(score), bool)
    out = []
    for i in order:
        if np.isnan(score[i]) or score[i] < threshold:
            break
        if taken[max(0, i - nms) : i + nms + 1].any():
            continue
        taken[i] = True
        out.append(int(i))
    return sorted(out)


# ---------------------------------------------------------------- ráfagas de outliers correlados (T-211)
def _batch_lsq(A: np.ndarray, Y: np.ndarray):
    """Mínimos cuadrados en lote: A (nb, m, p), Y (m, 2) -> (rss (nb,), coef (nb, p, 2), residuos (nb, m, 2)).

    Ecuaciones normales apiladas (un bucle de `lstsq` cuesta ~8× más de CPU); el diseño es el mismo para u y v."""
    AtA = np.einsum("bmp,bmq->bpq", A, A)
    AtY = np.einsum("bmp,mk->bpk", A, Y)
    AtA += 1e-9 * np.eye(A.shape[2])
    coef = np.linalg.solve(AtA, AtY)
    r = Y[None] - A @ coef
    return np.einsum("bmk,bmk->b", r, r), coef, r


def _burst_base(tt: np.ndarray, deg: int) -> np.ndarray:
    """Base polinómica `[1, τ, …, τ^deg]` (m, deg + 1) de los modelos de ráfaga."""
    return np.stack([tt**d for d in range(deg + 1)], 1)


def _burst_window(t, idx, a: int, b: int, prm: EventParams, gap: tuple[int, int] = (0, 0)):
    """Observaciones válidas de la caja (a, b] y hasta `k` a cada lado, o None si faltan.

    `gap = (gl, gr)` (T-229): excluye las observaciones de `a - gl + 1 … a` y de `b + 1 … b + gr` (la ventana de
    coherencia deja fuera los fotogramas junto a la caja). Con (0, 0) es la ventana de siempre."""
    inbox = idx[(idx > a) & (idx <= b)]
    left = idx[idx <= a - gap[0]][-prm.k :]
    right = idx[idx > b + gap[1]][: prm.k]
    if len(inbox) < 1 or len(left) < prm.min_side or len(right) < prm.min_side:
        return None
    return inbox, np.r_[left, inbox, right]


def _burst_score(t, uv, idx, a: int, b: int, dt: float, prm: EventParams, sigma: float):
    """Puntuación de la caja (a, b]: (score, |Δ|, residuo máximo dentro de la caja, ventana, tt, Y, H, rss del modelo).

    «Ráfaga» (H1) = polinomio con un pico libre + Δ constante en la caja. Con `burst_static` (T-223) y al menos
    `min_side` observaciones válidas dentro de la caja se prueba además H1s: polinomio SIN pico libre fuera de la
    caja y una posición constante `c` dentro (detector enganchado a un punto fijo; Δ = mediana de ‖c − trayectoria‖).
    H1s sustituye a H1 sólo si a la vez gana en RSS, Δs ≥ `burst_k`·σ y los residuos dentro y fuera de la caja son
    ≤ `burst_inner_k`·σ; si no, se devuelve H1 intacto. Nunca se mezclan campos de los dos modelos."""
    win = _burst_window(t, idx, a, b, prm)
    if win is None:
        return None
    inbox, w = win
    tt, Y, H, B, A0, _box, (rss, delta, rin, _traj) = _burst_fit(uv, w, inbox, t, dt, prm, sigma)
    # H0 (física): sin pico, un pico libre o dos picos en los bordes de la caja
    ta = (t[a] - t[w].mean()) / dt + 0.5
    tb = (t[b] - t[w].mean()) / dt + 0.5
    ha, hb = np.maximum(tt - ta, 0), np.maximum(tt - tb, 0)
    Ae = np.concatenate([B, np.stack([ha, ha * ha, hb, hb * hb], 1)], 1)[None]
    r0 = min(_batch_lsq(A0, Y)[0].min(), _batch_lsq(Ae, Y)[0][0])
    return (r0 - rss) / sigma**2, delta, rin, tt, Y, H, rss


def _burst_fit(uv, w, inbox, t, dt: float, prm: EventParams, sigma: float):
    """Ajuste de «ráfaga» sobre la ventana `w` (T-229: sale de `_burst_score` para que la coherencia use el mismo).

    Devuelve `(tt, Y, H, B, A0, box, (rss, |Δ|, residuo máximo dentro de la caja, trayectoria))`: el modelo es H1 o,
    si `burst_static` y se cumplen las cuatro condiciones de `_burst_score`, H1s. La trayectoria (m_caja, 2) es la del
    modelo sin la columna de caja, en las filas de la caja."""
    tt = (t[w] - t[w].mean()) / dt
    Y = uv[w]
    m = len(w)
    box = np.isin(w, inbox).astype(float)
    cs = np.unique(tt)
    ks = (cs[:-1] + cs[1:]) / 2  # puntos medios entre observaciones: posiciones del pico libre
    H = np.maximum(tt[None, :] - ks[:, None], 0)  # (nk, m)
    B = _burst_base(tt, prm.burst_poly_deg)
    base = np.broadcast_to(B, (len(ks), m, B.shape[1]))
    A0 = np.concatenate([base, H[..., None], (H * H)[..., None]], 2)  # polinomio con un pico libre
    A1 = np.concatenate([A0, np.broadcast_to(box[None, :, None], (len(ks), m, 1))], 2)  # + caja
    r1s, c1, rr1 = _batch_lsq(A1, Y)
    j = int(np.argmin(r1s))
    delta = float(np.linalg.norm(c1[j, -1]))  # Δ: última columna de A1, sea cual sea el grado
    rin = float(np.linalg.norm(rr1[j][box > 0], axis=1).max())
    model = (float(r1s[j]), delta, rin, (A0[j] @ c1[j, :-1])[box > 0])
    if prm.burst_static and len(inbox) >= prm.min_side:
        keep = (box == 0)[:, None]
        As = np.concatenate([B * keep, box[:, None]], 1)[None]  # polinomio fuera de la caja + constante dentro
        rss_s, cs_, rr_s = _batch_lsq(As, Y)
        traj = B[box > 0] @ cs_[0, :-1]
        delta_s = float(np.median(np.linalg.norm(cs_[0, -1] - traj, axis=1)))
        res = np.linalg.norm(rr_s[0], axis=1)
        rin_s, rext_s = float(res[box > 0].max()), float(res[box == 0].max())
        lim = prm.burst_inner_k * sigma
        if float(rss_s[0]) < model[0] and delta_s >= prm.burst_k * sigma and rin_s <= lim and rext_s <= lim:
            model = (float(rss_s[0]), delta_s, rin_s, traj)
    return tt, Y, H, B, A0, box, model


_SUBFRAME_DELTAS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])  # fracciones de fotograma de los nudos (T-228)


def _local_sigma(local: np.ndarray, ia: int, ib: int, sigma: float, prm: EventParams) -> float:
    """σ_e de la pareja de picos (ia, ib) (T-228): mediana de los σ locales de las fronteras sin ningún lado
    «mezclado» (un lado mezclado contiene índices <= ia y > ia, o <= ib y > ib: abarca un borde de la caja y su σ
    incluye el salto). Con < 5 fronteras así, σ. Nunca sube de σ ni baja de `min_sigma_px`."""
    if len(local) == 0:
        return sigma
    l0, l1, r0, r1, s = local.T
    mixed = ((l0 <= ia) & (l1 > ia)) | ((l0 <= ib) & (l1 > ib)) | ((r0 <= ia) & (r1 > ia)) | ((r0 <= ib) & (r1 > ib))
    keep = ~mixed
    if int(keep.sum()) < 5:
        return sigma
    return max(prm.min_sigma_px, min(sigma, float(np.median(s[keep]))))


def _subframe_two_contacts(t, idx, a: int, b: int, dt: float, prm: EventParams, tt: np.ndarray, Y: np.ndarray,
                           r1: float, sigma: float) -> float:
    """Ganancia (σ_b²) de la ráfaga (a, b] frente a «dos contactos libres con instante fraccionario» (T-228): dos
    picos con nudos a `t[a]` y `t[b]` más δ fotogramas, δ en `_SUBFRAME_DELTAS`, con ta < tb. El control de nudos
    enteros de `_find_bursts` no ve un bote + pared a fracciones de fotograma de los bordes."""
    w = _burst_window(t, idx, a, b, prm)[1]
    tbar = t[w].mean()
    ta = (t[a] - tbar) / dt + _SUBFRAME_DELTAS
    tb = (t[b] - tbar) / dt + _SUBFRAME_DELTAS
    TA, TB = np.meshgrid(ta, tb, indexing="ij")
    TA, TB = TA.ravel(), TB.ravel()
    ok = TA < TB
    TA, TB = TA[ok], TB[ok]
    B = _burst_base(tt, prm.burst_poly_deg)
    ha = np.maximum(tt[None, :] - TA[:, None], 0)
    hb = np.maximum(tt[None, :] - TB[:, None], 0)
    base = np.broadcast_to(B, (len(TA), len(tt), B.shape[1]))
    A = np.concatenate([base, ha[..., None], (ha * ha)[..., None], hb[..., None], (hb * hb)[..., None]], 2)
    return float((_batch_lsq(A, Y)[0].min() - r1) / sigma**2)


def _coherent_with_gap(t, uv, idx, a: int, b: int, dt: float, prm: EventParams, sigma: float, delta: float,
                       gl: int, gr: int) -> bool:
    """¿Es coherente la caja (a, b] con la trayectoria ajustada sin `gl`/`gr` fotogramas junto a cada borde? (T-229).
    Ajusta el modelo de `_burst_score` (H1 o H1s) en esa ventana y mide d_i = ‖Y_i − trayectoria sin la columna de caja‖
    en las válidas de la caja; se acepta si más de la mitad tienen d_i >= Δ/2. Sin ventana posible no se juzga (True)."""
    win = _burst_window(t, idx, a, b, prm, (gl, gr))
    if win is None:
        return True
    inbox, w = win
    traj = _burst_fit(uv, w, inbox, t, dt, prm, sigma)[6][3]
    d = np.linalg.norm(uv[inbox] - traj, axis=1)
    return int((d >= 0.5 * delta).sum()) > 0.5 * len(d)


def _gap_frames_are_outliers(t, uv, idx, a: int, b: int, dt: float, prm: EventParams, delta: float,
                             g: int, g1: int, g2: int) -> bool:
    """¿Son todos los fotogramas que el hueco (g1, g2) quita de más que el hueco `g` outliers? (T-236). `extra` =
    válidas de (a − g1, a − g] y (b + g, b + g2]; el polinomio de grado `burst_poly_deg` se ajusta a las `k` válidas
    anteriores a a − g1 y las `k` posteriores a b + g2 (cada lado con >= `min_side`, sin vuelta a 0) y cada fotograma
    de `extra` debe quedar a >= Δ/2 de él. Sin `extra` o sin ventana limpia, False."""
    extra = idx[((idx > a - g1) & (idx <= a - g)) | ((idx > b + g) & (idx <= b + g2))]
    if len(extra) == 0:
        return False
    left = idx[idx <= a - g1][-prm.k :]
    right = idx[idx > b + g2][: prm.k]
    if len(left) < prm.min_side or len(right) < prm.min_side:
        return False
    w = np.r_[left, right]
    tbar = t[w].mean()
    B = _burst_base((t[w] - tbar) / dt, prm.burst_poly_deg)
    coef = np.linalg.lstsq(B, uv[w], rcond=None)[0]
    pred = _burst_base((t[extra] - tbar) / dt, prm.burst_poly_deg) @ coef
    return bool((np.linalg.norm(uv[extra] - pred, axis=1) >= 0.5 * delta).all())


def _box_coherent(t, uv, idx, a: int, b: int, dt: float, prm: EventParams, sigma: float, delta: float) -> bool:
    """¿Es coherente la caja (a, b]? (T-229, T-236). Con `g = burst_coherence_gap` ajusta el modelo de `_burst_score`
    sin los `g` fotogramas junto a cada borde (el lado que se quedara con < `min_side` válidas conserva el hueco 0) y
    acepta si más de la mitad de las válidas de la caja tienen d_i >= Δ/2, con Δ el de la caja ya puntuada. Sin ventana
    posible no se juzga (True).

    T-236: si no es coherente, se prueban huecos mayores (g1, g2), `g <= g1, g2 <= burst_coherence_gap_max`, pero sólo
    si todos los fotogramas que quitan de más son outliers de la trayectoria limpia (`_gap_frames_are_outliers`): una
    ráfaga de la que la caja es un trozo (pelota vecina, reflejo) deja fuera del hueco `g` otros fotogramas de la
    ráfaga; una caja de datos buenos entre dos outliers aislados no, y sigue rechazada."""
    g = prm.burst_coherence_gap
    gl = g if int((idx <= a - g).sum()) >= prm.min_side else 0
    gr = g if int((idx > b + g).sum()) >= prm.min_side else 0
    if _burst_window(t, idx, a, b, prm, (gl, gr)) is None:
        return True
    if _coherent_with_gap(t, uv, idx, a, b, dt, prm, sigma, delta, gl, gr):
        return True
    gmax = prm.burst_coherence_gap_max
    for g1 in range(g, gmax + 1):
        for g2 in range(g, gmax + 1):
            if (g1, g2) == (g, g):
                continue
            if (_gap_frames_are_outliers(t, uv, idx, a, b, dt, prm, delta, g, g1, g2)
                    and _coherent_with_gap(t, uv, idx, a, b, dt, prm, sigma, delta, g1, g2)):
                return True
    return False


def _box_on_trajectory(t, uv, idx, a: int, b: int, dt: float, prm: EventParams, delta: float) -> bool:
    """¿Rechazar la caja (a, b] porque sus válidas siguen la trayectoria interpolada entre sus dos lados? (T-233).
    True = rechazar. Para cada hueco (g1, g2), `g <= g1, g2 <= burst_continuity_gap_max` (los distintos de (g, g) sólo
    si lo que quitan de más son outliers, `_gap_frames_are_outliers`), ajusta con las `k` válidas de cada lado P
    (polinomio de grado `burst_poly_deg`) y K (P + pico libre con el nudo entre dos válidas del mismo lado, el de menor
    RSS) y rechaza si, con los dos, más de la mitad de las válidas de la caja están a < Δ/2. Un lado con
    < `min_side` válidas no se juzga (se salta la combinación)."""
    g = prm.burst_coherence_gap
    gmax = prm.burst_continuity_gap_max
    inbox = idx[(idx > a) & (idx <= b)]
    if len(inbox) == 0:
        return False
    for g1 in range(g, gmax + 1):
        for g2 in range(g, gmax + 1):
            if (g1, g2) != (g, g) and not _gap_frames_are_outliers(t, uv, idx, a, b, dt, prm, delta, g, g1, g2):
                continue
            nl_all = int((idx <= a - g1).sum())
            nr_all = int((idx > b + g2).sum())
            if nl_all < prm.min_side or nr_all < prm.min_side:
                continue
            left = idx[idx <= a - g1][-prm.k :]
            right = idx[idx > b + g2][: prm.k]
            s = np.r_[left, right]
            tbar = t[s].mean()
            ts = (t[s] - tbar) / dt
            tq = (t[inbox] - tbar) / dt
            B = _burst_base(ts, prm.burst_poly_deg)
            Bq = _burst_base(tq, prm.burst_poly_deg)
            Y = uv[s]
            half = 0.5 * len(inbox)
            pred_p = Bq @ np.linalg.lstsq(B, Y, rcond=None)[0]
            if int((np.linalg.norm(uv[inbox] - pred_p, axis=1) < 0.5 * delta).sum()) <= half:
                continue
            nl = len(left)
            knots = np.r_[(ts[: nl - 1] + ts[1:nl]) / 2, (ts[nl:-1] + ts[nl + 1 :]) / 2]
            best_rss, best_pred = np.inf, None
            for kn in knots:
                h = np.maximum(ts - kn, 0.0)
                hq = np.maximum(tq - kn, 0.0)
                A = np.column_stack([B, h, h**2])
                c = np.linalg.lstsq(A, Y, rcond=None)[0]
                rss = float(((A @ c - Y) ** 2).sum())
                if rss < best_rss:
                    best_rss, best_pred = rss, np.column_stack([Bq, hq, hq**2]) @ c
            if best_pred is None:
                continue
            if int((np.linalg.norm(uv[inbox] - best_pred, axis=1) < 0.5 * delta).sum()) > half:
                return True
    return False


def _find_bursts(t: np.ndarray, uv: np.ndarray, prm: EventParams, glr: np.ndarray | None = None,
                 sigma: float | None = None, local: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Intervalos `(a, b]` (índices de fotograma del tramo) de ráfagas de outliers correlados a anular.

    Una ráfaga es un salto de posición Δ a la entrada, −Δ a la salida y el mismo Δ dentro; un contacto
    real deja la posición continua y cambia la velocidad. Para cada pareja de picos del GLR 2D separados
    ≤ `burst_max_frames` se compara «física» (polinomio con ≤ 1 pico libre, o dos picos en los bordes)
    con «ráfaga» (polinomio con un pico libre + Δ constante en la caja); se acepta si gana por
    > `burst_glr`, |Δ| ≥ `burst_k`·σ, el residuo dentro de la caja es ≤ `burst_inner_k`·σ y además gana por
    > `burst_glr` a «dos contactos libres» (pared + bote o dos paredes seguidas parecen un escalón en 2D).
    Con `burst_static` (T-223) «ráfaga» también puede ser posición fija en la caja (ver `_burst_score`).
    Los modelos usan un polinomio de grado `burst_poly_deg` (T-215) y la caja mide ≤ `burst_max_frames`.
    Con solapes se queda la de mayor puntuación y las cajas no anulan más de `burst_max_frac` de las observaciones
    válidas del tramo, contando al menos `burst_cap_min_valid` (T-219: suelo para tramos cortos; `_select_bursts`). `burst_k = 0` desactiva (devuelve []).

    Con `burst_cubic_guard` y `burst_poly_deg >= 3` (T-228) actúa además la guarda del cúbico (ver `EventParams`): σ local
    de la pareja (`local` = σ locales de `_candidate_scores_full`; si llega None se calcula aquí), σ_b de la caja
    y control de dos contactos con fracciones de fotograma. Apagada, el camino es el de `main`.

    Con `burst_coherence_guard` (T-229) cada caja que pasa la puerta de score/Δ/residuo se rechaza además si tiene un
    lado corto (cajas de >= `min_side` f) o si no es coherente con una trayectoria ajustada sin los fotogramas junto a
    sus bordes (`_box_coherent`); va antes del control de dos contactos. La guarda sólo rechaza candidatas (no mueve
    ni añade cajas), pero al rechazar una puede dejar entrar otra que antes solapaba en `_select_bursts` (p. ej.
    `shots(20, seed=13, outliers=3)[6]`: con guarda `[(49, 50)]`, apagada `[(49, 53)]`). Además sólo juzga la
    mejor caja entre los desplazamientos ±1 de la pareja: si la rechaza no prueba la siguiente. T-236: la coherencia
    amplía el hueco sólo sobre outliers (`_box_coherent`). T-233: tras la coherencia, `_box_on_trajectory` rechaza la
    caja cuyas válidas siguen la trayectoria interpolada entre sus lados (con `burst_continuity_guard`; con
    `burst_coherence_guard=False` tampoco se aplica)."""
    if prm.burst_k <= 0:
        return []
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    if len(idx) < 4 * prm.min_side:
        return []
    guard = prm.burst_cubic_guard and prm.burst_poly_deg >= 3
    if guard and local is None:
        g_, s_, local = _candidate_scores_full(t, uv, prm)
        if glr is None or sigma is None:
            glr, sigma = g_, s_
    elif glr is None or sigma is None:
        glr, sigma = candidate_scores(t, uv, prm)
    pk = _peaks(glr, prm.glr_threshold, prm.burst_nms_frames)
    if len(pk) < 2:
        return []
    dt = float(np.median(np.diff(t)))
    shifts = [(0, 0)] + [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]
    found = []
    for ia in pk:
        for ib in pk:
            if not 1 <= ib - ia <= prm.burst_max_frames:
                continue
            best = None
            sig_e = _local_sigma(local, ia, ib, sigma, prm) if guard else sigma  # T-228
            for sa, sb in shifts:
                # los picos GLR pueden caer ±1 f del borde real; sólo se prueban si (0, 0) no dio nada
                # (None: p. ej. sin vecinos junto a un hueco) o ya da un Δ grande
                if (sa, sb) != (0, 0) and best is not None and best[1] < prm.burst_k * sig_e:
                    break
                a, b = ia + sa, ib + sb
                if not (0 <= a < b < len(t)) or b - a > prm.burst_max_frames:
                    continue
                sc = _burst_score(t, uv, idx, a, b, dt, prm, sigma)
                if sc is not None and (best is None or sc[0] > best[0][0]):
                    best = (sc, sc[1], a, b)
            if best is None:
                continue
            (score, delta, rin, tt, Y, H, r1), _d, a, b = best
            sig_b = sigma
            if guard:
                # T-228: σ_b <= σ; con σ_h1 (residuo de H1) <= tol·σ_e se usa σ_e, si no σ_h1
                sig_h1 = float(np.sqrt(r1 / max(1, 2 * len(Y) - 2 * (prm.burst_poly_deg + 4))))
                sig_b = max(prm.min_sigma_px,
                            min(sigma, sig_e if sig_h1 <= prm.burst_sigma_tol * sig_e else sig_h1))
                score *= (sigma / sig_b) ** 2
            if not (score > prm.burst_glr and delta >= prm.burst_k * sig_b and rin <= prm.burst_inner_k * sig_b):
                continue
            if prm.burst_coherence_guard:  # T-229
                sg = prm.burst_side_gap
                if b - a >= prm.min_side and (int((idx <= a - sg).sum()) < prm.min_side
                                              or int((idx > b + sg).sum()) < prm.min_side):
                    continue
                if not _box_coherent(t, uv, idx, a, b, dt, prm, sigma, delta):
                    continue
                if prm.burst_continuity_guard and _box_on_trajectory(t, uv, idx, a, b, dt, prm, delta):  # T-233
                    continue
            # control de dos contactos: la ráfaga también debe ganar a dos picos libres
            nk, m = H.shape
            i1, i2 = np.triu_indices(nk, 1)
            B = _burst_base(tt, prm.burst_poly_deg)
            base = np.broadcast_to(B, (len(i1), m, B.shape[1]))
            A2 = np.concatenate([base, H[i1][..., None], (H[i1] ** 2)[..., None],
                                 H[i2][..., None], (H[i2] ** 2)[..., None]], 2)
            score = min(score, (_batch_lsq(A2, Y)[0].min() - r1) / sig_b**2)
            if guard and score > prm.burst_glr and b - a >= prm.burst_subframe_min_frames:
                score = min(score, _subframe_two_contacts(t, idx, a, b, dt, prm, tt, Y, r1, sig_b))
            if score > prm.burst_glr:
                found.append((score, a, b))
    return _select_bursts(found, ~np.isnan(uv[:, 0]), prm)


def _select_bursts(found: list[tuple[float, int, int]], valid: np.ndarray,
                   prm: EventParams) -> list[tuple[int, int]]:
    """De mayor a menor puntuación, acepta la caja `(a, b]` si no solapa con las aceptadas y las observaciones
    válidas anuladas en total no superan `burst_max_frac` · max(válidas del tramo, `burst_cap_min_valid`)
    (≤ 0: sin tope; el suelo sólo sube el tope y con `burst_cap_min_valid=0` es la fórmula de T-215). Nunca recorta."""
    cap = (prm.burst_max_frac * max(int(valid.sum()), prm.burst_cap_min_valid)
           if prm.burst_max_frac > 0 else np.inf)
    out: list[tuple[int, int]] = []
    used = 0
    for _score, a, b in sorted(found, reverse=True):
        if not all(b <= a2 or a >= b2 for a2, b2 in out):
            continue
        n = int(valid[a + 1 : b + 1].sum())
        if used + n > cap:
            continue
        out.append((a, b))
        used += n
    return out


# ---------------------------------------------------------------- segmentación
def _n_params(contacts: list[Contact]) -> int:
    """Parámetros por contacto: el instante + sus incógnitas de velocidad."""
    return sum(4 if c.plane == FREE else 2 for c in contacts)


class _Segmenter:
    """Búsqueda de la mejor cadena de contactos.

    Las propuestas (añadir, cambiar o quitar un contacto) se ordenan con ajustes LOCALES (sólo
    las observaciones entre los contactos vecinos, rápido), pero un cambio sólo se acepta si
    mejora el coste GLOBAL de toda la trayectoria: una decisión buena dentro de su ventana
    puede romper la coherencia de la cadena completa.
    """

    def __init__(self, cam, tv, uvv, sigma, fps, prm):
        self.cam, self.tv, self.uvv, self.sigma, self.dt, self.prm = cam, tv, uvv, sigma, 1.0 / fps, prm
        self.per = prm.bic_per_param if prm.bic_per_param is not None else np.log(2 * len(tv))
        self._kinv = np.linalg.inv(cam.K)
        self._P = np.ascontiguousarray(cam.P)
        self._plaus_cache: dict[tuple[str, int], bool] = {}
        # resultado final por (plano, instante exacto): la búsqueda repite los mismos instantes
        # de la rejilla miles de veces y el cálculo completo costaba ~20 % del total (T-028)
        self._plaus_exact: dict[tuple[str, float], bool] = {}
        # resultado de la búsqueda de pares por cadena de contactos: las tres estrategias y
        # `replace_free` llegan a menudo a la misma cadena (T-181)
        self._pair_cache: dict[tuple, tuple[list[Contact], float] | None] = {}
        # T-212: costes ya calculados, por (corte, contactos exactos) y por contactos (`fits_noise`)
        self._cost_memo: dict[tuple, float] = {}
        self._fits_memo: dict[tuple, bool] = {}
        self._cand = np.empty(0)  # candidatos 2D (los fija `run`)
        self._pairs_enabled = prm.insert_pairs_second_pass is False  # T-205: `run` lo activa en la 2ª pasada

    # ------------------------------------------------------------ plausibilidad (T-028)
    def plausible(self, plane: str, ts: float) -> bool:
        """¿Puede la pelota tocar `plane` en el instante ts? Se corta el rayo del píxel de la
        pelota (interpolado) con el plano y se exige caer dentro de sus límites reales (con
        margen). Descarta sin ajustar la mayoría de hipótesis imposibles (p. ej. la pared
        izquierda con la pelota en el centro de la pista)."""
        if plane == FREE:
            return True
        hit = self._plaus_exact.get((plane, ts))
        if hit is None:
            hit = self._plaus_exact[(plane, ts)] = self._plausible(plane, ts)
        return hit

    def _plausible(self, plane: str, ts: float) -> bool:
        # lejos de toda observación (hueco por oclusión en el contacto) la interpolación corta la
        # esquina de la "V" del rebote y puede caer fuera del plano real: no se filtra
        k = np.searchsorted(self.tv, ts)
        nearest = min(abs(ts - self.tv[max(k - 1, 0)]), abs(self.tv[min(k, len(self.tv) - 1)] - ts))
        if nearest > self.dt * 1.01:
            return True
        key = (plane, round(ts / self.dt * 4))  # resolución de ¼ de fotograma
        hit = self._plaus_cache.get(key)
        if hit is not None:
            return hit
        uv = np.array([np.interp(ts, self.tv, self.uvv[:, 0]), np.interp(ts, self.tv, self.uvv[:, 1]), 1.0])
        d = self.cam.R.T @ (self._kinv @ uv)
        axis, value, _ = PLANES[plane]
        m = self.prm.plausible_margin
        ok = False
        if abs(d[axis]) > 1e-12:
            s = (value - self.cam.C[axis]) / d[axis]
            if s > 0:
                x, y, z = self.cam.C + s * d
                ok = (-m <= x <= COURT_WIDTH + m and -m <= y <= COURT_LENGTH + m
                      and -m <= z <= self.prm.max_wall_height + m)
        self._plaus_cache[key] = ok
        return ok

    # ------------------------------------------------------------ costes
    def _cost(self, contacts: list[Contact], m: slice) -> float:
        """Coste de la cadena sobre el corte `m`. T-212: memoriza el resultado por (corte, contactos con sus
        flotantes exactos). Vale porque `tv`, `uvv`, `sigma`, `per` y `prm` no cambian en la vida del
        segmentador (si alguien cambia `sigma` a mitad de búsqueda hay que vaciar `_cost_memo`)."""
        cap = self.prm.cost_memo_max
        if cap > 0:
            key = (m.start, m.stop, tuple([(c.t, c.plane, c.kappa) for c in contacts]))
            hit = self._cost_memo.get(key)
            if hit is not None:
                return hit
        cost = self._cost_uncached(contacts, m)
        if cap > 0:
            if len(self._cost_memo) >= cap:
                self._cost_memo.clear()
            self._cost_memo[key] = cost
        return cost

    def _cost_uncached(self, contacts: list[Contact], m: slice) -> float:
        tv = self.tv[m]
        if len(tv) < 4 or any(c.t <= tv[0] or c.t >= tv[-1] for c in contacts):
            return np.inf  # un contacto necesita observaciones a ambos lados
        ok, rss = _fit_cost(self._P, tv, self.uvv[m], contacts, self.prm)
        if not ok:
            return np.inf
        n_free = sum(c.plane == FREE for c in contacts)
        return rss / self.sigma**2 + self.per * _n_params(contacts) + self.prm.free_penalty * n_free

    def local_cost(self, contacts: list[Contact], lo: float, hi: float) -> float:
        # tv está ordenado: lo < tv < hi es un corte (vista, sin copiar) en lugar de una máscara
        i = int(np.searchsorted(self.tv, lo, side="right"))
        j = int(np.searchsorted(self.tv, hi, side="left"))
        return self._cost([c for c in contacts if lo < c.t < hi], slice(i, j))

    def global_cost(self, contacts: list[Contact]) -> float:
        return self._cost(contacts, slice(None))

    def window(self, contacts: list[Contact], t_new: float, min_obs: int = 3) -> tuple[float, float]:
        """Ventana local: entre el 2º contacto vecino a cada lado (o los extremos), ampliada
        mientras el contacto más externo de dentro no tenga `min_obs` observaciones al otro lado
        (con contactos muy seguidos la ventana se quedaba sin datos y todo costaba infinito)."""
        before = [c.t for c in contacts if c.t < t_new]
        after = [c.t for c in contacts if c.t > t_new]
        start, end = self.tv[0] - self.dt, self.tv[-1] + self.dt
        nb = min(2, len(before))
        while True:
            lo = before[-nb] if nb and nb <= len(before) else start
            inner = before[-nb + 1] if nb >= 2 else t_new
            if lo == start or ((self.tv > lo) & (self.tv < inner)).sum() >= min_obs:
                break
            nb += 1
            if nb > len(before):
                lo = start
                break
        na = min(2, len(after))
        while True:
            hi = after[na - 1] if na and na <= len(after) else end
            inner = after[na - 2] if na >= 2 else t_new
            if hi == end or ((self.tv > inner) & (self.tv < hi)).sum() >= min_obs:
                break
            na += 1
            if na > len(after):
                hi = end
                break
        return lo, hi

    def _neighbors(self, others, t):
        before = [c.t for c in others if c.t < t]
        after = [c.t for c in others if c.t > t]
        return (before[-1] if before else self.tv[0]), (after[0] if after else self.tv[-1])

    # ------------------------------------------------------------ propuestas
    def _grid(self, center, span, step, nlo, nhi):
        grid = np.arange(center - span * self.dt, center + span * self.dt + 1e-9, step * self.dt)
        return grid[(grid > nlo + 0.5 * self.dt) & (grid < nhi - 0.5 * self.dt)]

    def single_options(self, center, nlo, nhi, span, step, kappas=None, free=True):
        kappas = self.prm.kappas if kappas is None else kappas
        for plane in (*PLANES, FREE) if free else PLANES:
            for kappa in (kappas if plane != FREE else (1.0,)):
                for ts in self._grid(center, span, step, nlo, nhi):
                    if self.plausible(plane, ts):
                        yield [Contact(float(ts), plane, kappa)]

    def pair_options(self, center, nlo, nhi):
        for gap in self.prm.pair_gap_frames:
            for first in PLANES:
                for second in PLANES:
                    if first == second:
                        continue
                    for off in np.arange(-1.0, 1.0 + 1e-9, 0.25):
                        t1 = center + (off - gap / 2) * self.dt
                        t2 = t1 + gap * self.dt
                        if (t1 > nlo + 0.5 * self.dt and t2 < nhi - 0.5 * self.dt
                                and self.plausible(first, t1) and self.plausible(second, t2)):
                            yield [Contact(float(t1), first, 1.0), Contact(float(t2), second, 1.0)]

    def _near_candidate(self, ts: float) -> bool:
        """¿Hay un candidato 2D a ≤ `insert_pair_cand_frames` fotogramas de `ts`?"""
        k = int(np.searchsorted(self._cand, ts))
        d = min((abs(ts - self._cand[j]) for j in (k - 1, k) if 0 <= j < len(self._cand)), default=np.inf)
        return d <= self.prm.insert_pair_cand_frames * self.dt

    def insert_pair_options(self, a, b):
        """Pares de contactos con plano nuevos dentro del intervalo (a, b) entre contactos
        vecinos (T-181): pared→suelo, suelo→pared y pared→pared distintas (nunca suelo→suelo:
        dos botes seguidos a tan pocos fotogramas no ocurren). Rejilla de `insert_step`
        fotogramas para el primero y separaciones de `insert_pair_gaps` fotogramas."""
        prm = self.prm
        near = self._near_candidate
        walls = [pl for pl in PLANES if pl != "floor"]
        combos = ([("floor", w) for w in walls] + [(w, "floor") for w in walls]
                  + [(w1, w2) for w1 in walls for w2 in walls if w1 != w2])
        for t1 in np.arange(a + self.dt, b - 0.5 * self.dt, prm.insert_step * self.dt):
            n1 = near(t1)
            for gap in prm.insert_pair_gaps:
                t2 = t1 + gap * self.dt
                if t2 >= b - 0.5 * self.dt:
                    break
                if not (n1 or near(t2)):
                    continue
                for first, second in combos:
                    if self.plausible(first, float(t1)) and self.plausible(second, float(t2)):
                        yield [Contact(float(t1), first, 1.0), Contact(float(t2), second, 1.0)]

    def _try(self, contacts, cur_global, proposals, lo, hi, top=3, min_gain=1e-9):
        """Ordena `proposals` (listas completas de contactos) por coste local y acepta la
        primera de las `top` mejores que mejore el coste global. Devuelve (contactos, coste)."""
        scored = []
        for trial in proposals:
            c = self.local_cost(trial, lo, hi)
            if np.isfinite(c):
                scored.append((c, trial))
        scored.sort(key=lambda x: x[0])
        for _, trial in scored[:top]:
            trial, g = self.refine_new(trial, contacts)
            if g < cur_global - min_gain:
                return trial, g
        return contacts, cur_global

    def refine_new(self, trial: list[Contact], original: list[Contact]):
        """Ajuste continuo (búsqueda acotada en 1D) del instante de los contactos nuevos de
        `trial`: con la pelota rápida o cerca de la cámara el coste es muy puntiagudo en t y
        una rejilla puede caer fuera del valle. Devuelve (contactos, coste global)."""
        trial = list(trial)
        for k, c in enumerate(trial):
            if any(c is o for o in original):
                continue
            lo = trial[k - 1].t + 0.25 * self.dt if k > 0 else self.tv[0] + 0.5 * self.dt
            hi = trial[k + 1].t - 0.25 * self.dt if k + 1 < len(trial) else self.tv[-1] - 0.5 * self.dt
            a = max(lo, c.t - self.prm.coarse_step * self.dt)
            b = min(hi, c.t + self.prm.coarse_step * self.dt)
            if b - a <= 1e-9:
                continue

            def cost_at(ts, k=k, c=c):
                tr = trial[:k] + [Contact(float(ts), c.plane, c.kappa)] + trial[k + 1 :]
                v = self.global_cost(tr)
                return v if np.isfinite(v) else 1e18

            res = minimize_scalar(cost_at, bounds=(a, b), method="bounded",
                                  options={"xatol": 0.01 * self.dt, "maxiter": 20})
            if res.fun < cost_at(c.t):
                trial[k] = Contact(float(res.x), c.plane, c.kappa)
        return trial, self.global_cost(trial)

    # ------------------------------------------------------------ fases
    def fits_noise(self, contacts: list[Contact]) -> bool:
        """¿La cadena explica los datos al nivel del ruido? (RSS/σ² ≲ grados de libertad)."""
        cap = self.prm.cost_memo_max
        if cap > 0:
            key = tuple([(c.t, c.plane, c.kappa) for c in contacts])
            hit = self._fits_memo.get(key)
            if hit is not None:
                return hit
        fit = fit_chain(self.cam, self.tv, self.uvv, contacts, self.prm.reweight_iters,
                        drag_k=self.prm.drag_k, drag_iters=self.prm.drag_iters)
        dof = 2 * len(self.tv) - _n_unknowns(contacts) - len(contacts)
        res = bool(fit.ok and fit.rss / self.sigma**2 <= self.prm.noise_fit_ratio * dof)
        if cap > 0:
            if len(self._fits_memo) >= cap:
                self._fits_memo.clear()
            self._fits_memo[key] = res
        return res

    def run(self, cand_times: list[float]) -> list[Contact]:
        """Arranques múltiples con escalado: se para en el primero que explica los datos al
        nivel del ruido; si ninguno lo hace, se queda el de menor coste global."""
        best, best_cost = [], self.global_cost([])
        self._cand = np.sort(np.asarray(cand_times, float))
        # T-205: primero sin pares; sólo si nada explica los datos se repite con ellos
        two = self.prm.insert_pairs_second_pass and bool(self.prm.insert_pair_gaps)
        passes = (False, True) if two else (self._pairs_enabled,)
        for pairs in passes:
            self._pairs_enabled = pairs
            for strategy in ("planes", "with_free", "insert_only"):
                contacts = self.run_strategy(cand_times, strategy)
                cost = self.global_cost(contacts)
                if cost < best_cost:
                    best, best_cost = contacts, cost
                # una cadena con contactos "libres" casi siempre encaja (son muy flexibles): sólo
                # se para antes si encaja con contactos físicos
                if np.isfinite(best_cost) and all(c.plane != FREE for c in best) and self.fits_noise(best):
                    return best
        return best

    def run_strategy(self, cand_times: list[float], strategy: str) -> list[Contact]:
        contacts = self._run_strategy_core(cand_times, strategy)
        if self.prm.twin_repair_frames > 0 and self._twins(contacts):
            contacts, _ = self.repair_twins(contacts, self.global_cost(contacts))
        return contacts

    def _twins(self, contacts: list[Contact]) -> list[tuple[int, int]]:
        """Pares de índices de contactos consecutivos del mismo plano (no libre) a menos de
        `twin_repair_frames` fotogramas."""
        lim = self.prm.twin_repair_frames
        return [(j, j + 1) for j in range(len(contacts) - 1)
                if contacts[j].plane == contacts[j + 1].plane and contacts[j].plane != FREE
                and (contacts[j + 1].t - contacts[j].t) / self.dt <= lim]

    def repair_twins(self, contacts, cur):
        """Contactos gemelos: para cada par prueba quitar uno de los dos y recolocar el resto
        (insertar, barrer, podar, refinar); acepta la mejor prueba si su coste global es
        estrictamente menor. Repite hasta que no haya gemelos o nada mejore."""
        for _ in range(max(1, len(contacts))):
            best, best_cost = None, cur
            for pair in self._twins(contacts):
                for j in pair:
                    trial = contacts[:j] + contacts[j + 1 :]
                    trial_cost = self.global_cost(trial)
                    trial, trial_cost = self.insert_missing(trial, trial_cost)
                    trial, trial_cost = self.sweep(trial, trial_cost)
                    trial, trial_cost = self.prune(trial, trial_cost)
                    trial = self.refine(trial, trial_cost)
                    trial_cost = self.global_cost(trial)
                    if np.isfinite(trial_cost) and trial_cost < best_cost - 1e-9:
                        best, best_cost = trial, trial_cost
            if best is None:
                break
            contacts, cur = best, best_cost
        return contacts, cur

    def _run_strategy_core(self, cand_times: list[float], strategy: str) -> list[Contact]:
        prm = self.prm
        contacts: list[Contact] = []
        cur = self.global_cost(contacts)
        # 1. selección hacia delante, del candidato 2D más fuerte al más débil
        for tc in (cand_times if strategy != "insert_only" else []):
            lo, hi = self.window(contacts, tc)
            nlo, nhi = self._neighbors(contacts, tc)
            # sólo planos: con la cadena aún incompleta el desajuste es grande y un contacto
            # "libre" (más flexible) lo absorbería mejor que el plano correcto
            props = (sorted(contacts + o, key=lambda c: c.t)
                     for o in self.single_options(tc, nlo, nhi, prm.search_frames, prm.coarse_step,
                                                  free=strategy == "with_free"))
            contacts, cur = self._try(contacts, cur, props, lo, hi)
        # caso común: la selección ya explica los datos al nivel del ruido con contactos físicos
        # → sin barridos ni inserciones (T-028: es lo que más tiempo costaba y no aportaba)
        for _ in range(2):
            if self._done(contacts, cur):
                # dos contactos casi juntos alrededor de uno real también encajan al ruido: se
                # fusionan/podan antes de salir (eran los falsos positivos de la salida temprana)
                contacts, cur, _ = self.merge_close(contacts, cur)
                contacts, cur = self.prune(contacts, cur)
                return self.refine(contacts, cur)
            contacts, cur = self.insert_missing(contacts, cur)
            contacts, cur = self.sweep(contacts, cur)
            contacts, cur = self.prune(contacts, cur)
        contacts, cur = self.replace_free(contacts, cur)
        return self.refine(contacts, cur)

    def _done(self, contacts, cur) -> bool:
        return (np.isfinite(cur) and all(c.plane != FREE for c in contacts)
                and self.fits_noise(contacts))

    def prune(self, contacts, cur):
        """Elimina, de uno en uno, el contacto cuya ausencia más reduce el coste global (las
        inserciones provisionales pueden dejar contactos sobrantes)."""
        while contacts:
            best_cost, best_j = cur, None
            for j in range(len(contacts)):
                g = self.global_cost(contacts[:j] + contacts[j + 1 :])
                if g < best_cost - 1e-9:
                    best_cost, best_j = g, j
            if best_j is None:
                break
            contacts, cur = contacts[:best_j] + contacts[best_j + 1 :], best_cost
        return contacts, cur

    def replace_free(self, contacts, cur):
        """Un contacto "libre" que queda suele tapar uno o varios contactos con plano mal
        situados: se quita, se vuelven a insertar contactos con plano y se acepta si mejora."""
        for c in [c for c in contacts if c.plane == FREE]:
            if c not in contacts:
                continue
            trial = [x for x in contacts if x is not c]
            trial_cost = self.global_cost(trial)
            trial, trial_cost = self.insert_missing(trial, trial_cost)
            trial, trial_cost = self.sweep(trial, trial_cost)
            if trial_cost < cur:
                contacts, cur = trial, trial_cost
        return contacts, cur

    def insert_missing(self, contacts, cur):
        """Inserta contactos con plano que faltan (sin candidato 2D).

        Cada inserción se puntúa con un horizonte limitado (`insert_horizon_frames` tras el
        contacto nuevo): si faltan dos contactos seguidos, insertar sólo el primero puede dejar
        la cadena global inválida (el arco siguiente aún tiene que explicar el que falta) y
        ninguna inserción aislada mejoraría el coste global. Se acepta si mejora el coste
        global o, si la cadena queda provisionalmente inválida, si la mejora en el horizonte es
        clara (> 2×`insert_min_gain`); la elección final entre estrategias usa el coste global."""
        prm = self.prm
        best_contacts, best_cost = contacts, cur  # nunca se devuelve algo peor que la entrada
        for _ in range(prm.insert_rounds):
            bounds = [self.tv[0]] + [c.t for c in contacts] + [self.tv[-1]]
            scored = []
            for a, b in pairwise(bounds):
                if b - a < 2 * self.dt:
                    continue
                lo, hi = self.window(contacts, (a + b) / 2)
                base_cache: dict[float, float] = {}
                for ts in np.arange(a + self.dt, b - 0.5 * self.dt, prm.insert_step * self.dt):
                    he = min(hi, ts + prm.insert_horizon_frames * self.dt)
                    he = max(he, min(hi, ts + 4 * self.dt))
                    key = round(he, 6)
                    if key not in base_cache:
                        base_cache[key] = self.local_cost(contacts, lo, he)
                    base = base_cache[key]
                    for plane, kappa in ((pl, k) for pl in PLANES for k in prm.kappas):
                        if not self.plausible(plane, ts):
                            continue
                        trial = sorted(contacts + [Contact(float(ts), plane, kappa)], key=lambda c: c.t)
                        gain = base - self.local_cost(trial, lo, he)
                        if gain > prm.insert_min_gain:
                            scored.append((gain, trial))
            scored.sort(key=lambda x: -x[0])
            # a. inserción individual con coste global finito que mejora
            new = None
            provisional = None
            for gain, trial in scored[:5]:
                trial, g = self.refine_new(trial, contacts)
                if g < cur - prm.insert_min_gain:
                    new = (trial, g)
                    break
                if provisional is None and not np.isfinite(g) and gain > 2 * prm.insert_min_gain:
                    provisional = (trial, g)
            # b. dos contactos con plano a la vez (T-181), sólo con coste global finito
            if new is None and self._pairs_enabled:
                new = self._insert_pair(contacts, cur, bounds)
            # c. aceptación provisional (cadena inválida pero mejora clara en el horizonte)
            if new is None:
                new = provisional
            if new is None:
                break
            contacts, cur = new
            if cur < best_cost:
                best_contacts, best_cost = contacts, cur
        return best_contacts, best_cost

    def _insert_pair(self, contacts, cur, bounds):
        """Mejor par de contactos con plano nuevos (T-181): se puntúa localmente con el mismo
        horizonte que las inserciones individuales (contado desde el segundo contacto), se
        refinan las `insert_pair_top` mejores y se acepta la primera cuya cadena global es
        válida (coste finito) y mejora en más de `insert_min_gain`. Devuelve (contactos, coste)
        o None. Sólo se proponen pares con algún contacto cerca de un candidato 2D
        (`insert_pair_cand_frames`): sin ese filtro el coste en CPU subía ~45 % (T-181)."""
        if np.isfinite(cur) and self.fits_noise(contacts):
            return None  # la cadena ya explica los datos al nivel del ruido: no falta nada
        key = tuple((c.plane, round(c.t, 9)) for c in contacts)
        if key not in self._pair_cache:
            self._pair_cache[key] = self._search_pair(contacts, cur, bounds)
        return self._pair_cache[key]

    def _search_pair(self, contacts, cur, bounds):
        prm = self.prm
        scored = []
        for a, b in pairwise(bounds):
            if b - a < 3 * self.dt:
                continue
            lo, hi = self.window(contacts, (a + b) / 2)
            base_cache: dict[float, float] = {}
            for pair in self.insert_pair_options(a, b):
                t2 = pair[1].t
                he = min(hi, t2 + prm.insert_horizon_frames * self.dt)
                he = max(he, min(hi, t2 + 4 * self.dt))
                key = round(he, 6)
                if key not in base_cache:
                    base_cache[key] = self.local_cost(contacts, lo, he)
                gain = base_cache[key] - self.local_cost(sorted(contacts + pair, key=lambda c: c.t), lo, he)
                if gain > prm.insert_min_gain:
                    scored.append((gain, pair))
        scored.sort(key=lambda x: -x[0])
        for _, pair in scored[: prm.insert_pair_top]:
            trial, g = self.refine_new(sorted(contacts + pair, key=lambda c: c.t), contacts)
            if np.isfinite(g) and g < cur - prm.insert_min_gain:
                return trial, g
        return None

    def sweep(self, contacts, cur):
        """Cambia el plano o el instante de cada contacto, o lo quita; para los "libres" prueba
        también un par de contactos con plano. Tras la primera pasada sólo se revisitan los
        contactos cuyo vecindario ha cambiado (T-028)."""
        prm = self.prm
        dirty = {id(c) for c in contacts}
        for _ in range(prm.sweeps):
            changed = False
            j = 0
            while j < len(contacts):
                c = contacts[j]
                if id(c) not in dirty:
                    j += 1
                    continue
                dirty.discard(id(c))
                others = contacts[:j] + contacts[j + 1 :]
                lo, hi = self.window(others, c.t)
                nlo, nhi = self._neighbors(others, c.t)
                props = [others] + [sorted(others + o, key=lambda x: x.t)
                                    for o in self.single_options(c.t, nlo, nhi, prm.sweep_frames, prm.sweep_step)]
                if c.plane == FREE:
                    props += [sorted(others + o, key=lambda x: x.t) for o in self.pair_options(c.t, nlo, nhi)]
                new, new_cost = self._try(contacts, cur, props, lo, hi, top=5)
                if new is not contacts:
                    changed = True
                    removed = len(new) < len(contacts)
                    old_ids = {id(x) for x in contacts}
                    contacts, cur = new, new_cost
                    # revisitar lo nuevo y sus vecinos
                    for k, x in enumerate(contacts):
                        if id(x) not in old_ids:
                            dirty.update(id(contacts[i]) for i in range(max(0, k - 1), min(len(contacts), k + 2)))
                    if removed:
                        dirty.update(id(contacts[i]) for i in range(max(0, j - 1), min(len(contacts), j + 1)))
                        continue
                j += 1
            contacts, cur, merged = self.merge_close(contacts, cur)
            if merged:
                dirty.update(id(x) for x in contacts)
            if not changed and not merged or not dirty:
                break
        return contacts, cur

    def merge_close(self, contacts, cur):
        """Prueba a sustituir dos contactos consecutivos cercanos por uno solo (p. ej. dos
        botes a 2–3 fotogramas alrededor de un único bote real): ninguna operación de un solo
        contacto puede corregirlo, porque quitar cualquiera de los dos empeora."""
        prm = self.prm
        merged_any = False
        j = 0
        while j + 1 < len(contacts):
            a, b = contacts[j], contacts[j + 1]
            if (b.t - a.t) * (1.0 / self.dt) > prm.merge_frames:
                j += 1
                continue
            others = contacts[:j] + contacts[j + 2 :]
            center = 0.5 * (a.t + b.t)
            lo, hi = self.window(others, center)
            nlo, nhi = self._neighbors(others, center)
            span = 0.5 * (b.t - a.t) / self.dt + 1.0
            props = [sorted(others + o, key=lambda x: x.t)
                     for o in self.single_options(center, nlo, nhi, span, prm.coarse_step)]
            new, new_cost = self._try(contacts, cur, props, lo, hi, top=5)
            if new is not contacts:
                contacts, cur, merged_any = new, new_cost, True
                continue
            j += 1
        return contacts, cur, merged_any

    def refine(self, contacts, cur):
        """Refinado fino del instante y del factor tangencial κ con el plano elegido."""
        prm = self.prm
        for j in range(len(contacts)):
            c = contacts[j]
            others = contacts[:j] + contacts[j + 1 :]
            nlo, nhi = self._neighbors(others, c.t)
            for kappa in (prm.kappas if c.plane != FREE else (1.0,)):
                for ts in self._grid(c.t, prm.coarse_step, prm.fine_step, nlo, nhi):
                    trial = sorted(others + [Contact(float(ts), c.plane, kappa)], key=lambda x: x.t)
                    g = self.global_cost(trial)
                    if g < cur - 1e-9:
                        contacts, cur = trial, g
            # el contacto refinado sigue en la posición j (los vecinos no se mueven)
        return contacts


def split_runs(uv: np.ndarray, max_gap: int) -> list[slice]:
    """Tramos de la serie separados por huecos de más de `max_gap` fotogramas sin pelota
    (entre puntos, fuera de cámara...): cada tramo es una cadena de arcos independiente."""
    idx = np.flatnonzero(~np.isnan(uv[:, 0]))
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]] + 1
    return [slice(int(a), int(b)) for a, b in zip(starts, ends)]


def segment(cam: PinholeCamera, t: np.ndarray, uv: np.ndarray, fps: float,
            prm: EventParams | None = None, workers: int = 1) -> tuple[list[Contact], float]:
    """Segmenta la trayectoria (uv con NaN donde no hay detección) en arcos y contactos.

    La serie se parte en tramos por los huecos largos (`split_gap_frames`) y cada tramo se
    segmenta por separado: una sola cadena para un partido entero sería inviable (memoria y
    tiempo) y un golpe dentro de un hueco nunca se podría proponer. Devuelve también el σ (px)
    mediano de los tramos."""
    prm = prm or EventParams()
    runs = split_runs(uv, prm.split_gap_frames)
    jobs = [(cam, t[r], uv[r], fps, prm) for r in runs]
    if workers > 1 and len(jobs) > 1:
        # Los tramos (≈ puntos) son independientes: en un partido se reparten entre procesos.
        # Usa el contexto por defecto de multiprocessing (fork en Linux, spawn en macOS/Windows,
        # donde hace falta `if __name__ == "__main__"`); no llamar con workers > 1 desde un
        # proceso "daemonic" (p. ej. un worker de multiprocessing.Pool o Celery prefork).
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_segment_run_job, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    else:
        results = [_segment_run(*j) for j in jobs]
    contacts = [c for cs, _ in results for c in cs]
    sigmas = [sig for _, sig in results]
    return contacts, float(np.median(sigmas)) if sigmas else prm.min_sigma_px


def _segment_run_job(job):
    return _segment_run(*job)


def chain_residuals(cam: PinholeCamera, t: np.ndarray, uv: np.ndarray, contacts: list[Contact],
                    drag_c: np.ndarray | None = None) -> np.ndarray:
    """Norma (px) del residuo 2D de cada observación respecto a la cadena ajustada (`fit_chain`).

    Reconstruye la trayectoria balística por tramos desde `point`/`v_in` (antes del primer contacto) y
    `point`/`v_out` de cada contacto. Σ r² coincide con `ChainFit.rss`. Exige ≥ 1 contacto ajustado.
    Con `drag_c` (`ChainFit.drag_c`, T-027) cada tramo sigue v̇ = −c·v − g·ẑ (c del tramo; antes del primer
    contacto se retrocede con τ < 0, la solución es la misma): p = p_c + v·E1 − g·ẑ·E2."""
    ct = np.array([c.t for c in contacts])
    k = np.searchsorted(ct, t, side="right") - 1  # contacto anterior (−1: antes del primero)
    pos = np.empty((len(t), 3))
    for i, (ti, ki) in enumerate(zip(t, k)):
        if ki < 0:
            c, v = contacts[0], contacts[0].v_in
        else:
            c, v = contacts[ki], contacts[ki].v_out
        d = ti - c.t
        if drag_c is None:
            pos[i] = c.point + v * d + np.array([0.0, 0.0, -0.5 * G * d * d])
        else:
            e1, e2, _ex = (float(x) for x in _e12v(drag_c[ki + 1], d))
            pos[i] = c.point + v * e1 + np.array([0.0, 0.0, -G * e2])
    h = pos @ cam.P[:, :3].T + cam.P[:, 3]
    return np.linalg.norm(h[:, :2] / h[:, 2:3] - uv, axis=1)


def _reject_outliers(cam, tv, uvv, final: ChainFit, prm: EventParams):
    """Quita, de uno en uno y reajustando, los puntos con residuo > `outlier_k` σ robustos.
    Devuelve la máscara de puntos conservados (todos True si no se quita ninguno)."""
    keep = np.ones(len(tv), bool)
    limit = max(prm.outlier_max, math.ceil(prm.outlier_max_frac * len(tv)))
    fit = final
    for _ in range(limit):
        # Suelo de 4·min_side (= 12 puntos con min_side=3), más exigente que los «4 puntos» del diseño:
        # una serie tan corta no admite que el residuo robusto decida qué es outlier (sólo hay
        # tramos de ≥ min_side puntos por lado de contacto). Desviación anotada en docs/progress/T-205.md
        if keep.sum() < 4 * prm.min_side:
            break
        r = chain_residuals(cam, tv[keep], uvv[keep], fit.contacts, drag_c=fit.drag_c)
        sigma = max(prm.min_sigma_px, float(np.median(r)) / 1.1774)
        worst = int(np.argmax(r))
        if r[worst] <= prm.outlier_k * sigma:
            break
        trial = keep.copy()
        trial[np.flatnonzero(keep)[worst]] = False
        refit = fit_chain(cam, tv[trial], uvv[trial], fit.contacts, prm.reweight_iters,
                          drag_k=prm.drag_k, drag_iters=prm.drag_iters)
        if not refit.ok:
            break
        keep, fit = trial, refit
    return keep


def _segment_obs(cam, t, uv, fps, prm, scores=None):
    """Segmenta una serie ya sin tramos: (contactos, σ, segmentador, tv, uvv) o None si hay pocos puntos.
    `scores` = (glr, σ) ya calculados sobre estos mismos datos (ahorro de CPU)."""
    valid = ~np.isnan(uv[:, 0])
    if valid.sum() < 2 * prm.min_side:
        return None
    tv, uvv = t[valid], uv[valid]
    glr, sigma = scores if scores is not None else candidate_scores(t, uv, prm)
    dt = 1.0 / fps
    peaks = _peaks(glr, prm.glr_threshold, prm.nms_frames)
    peaks.sort(key=lambda i: -glr[i])
    cand_times = [float(t[i]) + 0.5 * dt for i in peaks if tv[0] < t[i] + 0.5 * dt < tv[-1]]
    seg = _Segmenter(cam, tv, uvv, sigma, fps, prm)
    return seg.run(cand_times), sigma, seg, tv, uvv


def _segment_run(cam: PinholeCamera, t: np.ndarray, uv: np.ndarray, fps: float,
                 prm: EventParams) -> tuple[list[Contact], float]:
    scores = None
    if prm.burst_k > 0:
        if prm.burst_cubic_guard and prm.burst_poly_deg >= 3:  # T-228: una sola pasada da (glr, σ) y los σ locales
            glr, sig, local = _candidate_scores_full(t, uv, prm)
            scores = (glr, sig)
            boxes = _find_bursts(t, uv, prm, glr, sig, local)
        else:
            scores = candidate_scores(t, uv, prm)
            boxes = _find_bursts(t, uv, prm, *scores)
        if boxes:
            # T-211: los fotogramas de las ráfagas pasan a NaN en una copia (nunca valores corregidos)
            uv = uv.copy()
            for a, b in boxes:
                uv[a + 1 : b + 1] = np.nan
            scores = None
    res = _segment_obs(cam, t, uv, fps, prm, scores)
    if res is None:
        return [], prm.min_sigma_px
    contacts, sigma, _seg, tv, uvv = res
    if not contacts:
        return [], sigma
    final = fit_chain(cam, tv, uvv, contacts, prm.reweight_iters, drag_k=prm.drag_k, drag_iters=prm.drag_iters)
    if not final.ok:
        return contacts, sigma
    if prm.outlier_k > 0:
        keep = _reject_outliers(cam, tv, uvv, final, prm)
        if not keep.all():
            # una única resegmentación con las observaciones limpias (los quitados pasan a NaN)
            uv2 = uv.copy()
            gone = np.isin(t, tv[~keep])
            uv2[gone] = np.nan
            res2 = _segment_obs(cam, t, uv2, fps, prm)
            if res2 is not None:
                contacts2, sigma2, seg2, tv2, uvv2 = res2
                # misma comparación sobre los datos limpios y con el segmentador nuevo (empate → nueva)
                if seg2.global_cost(contacts2) <= seg2.global_cost(contacts):
                    final2 = (fit_chain(cam, tv2, uvv2, contacts2, prm.reweight_iters, drag_k=prm.drag_k,
                                        drag_iters=prm.drag_iters) if contacts2 else None)
                    if final2 is None:
                        return [], sigma2
                    return (final2.contacts if final2.ok else contacts2), sigma2
                final = fit_chain(cam, tv2, uvv2, contacts, prm.reweight_iters, drag_k=prm.drag_k,
                                  drag_iters=prm.drag_iters)
    return (final.contacts if final.ok else contacts), sigma
