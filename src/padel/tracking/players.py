"""Tracking persistente de los 4 jugadores en coordenadas reales de pista.

Estrategia (deliberadamente simple y robusta; el re-id con apariencia es opcional):
  1. Proyectar el punto de apoyo de cada detección al suelo con la homografía.
  2. Descartar personas fuera de la pista (público, árbitro, jugadores de pistas vecinas).
  3. Inicializar con un fotograma que tenga 2 jugadores en cada mitad:
     mitad cercana → P1 (izq) y P2 (der) = pareja T1; mitad lejana → P3, P4 = pareja T2.
  4. Asociación fotograma a fotograma con algoritmo húngaro. El coste es la -log verosimilitud
     gaussiana de la detección dada la predicción del track (velocidad constante, extrapolada
     como mucho `max_extrapolate_s`), con una covarianza física:
       Σ = ruido de proyección en ese punto (`meas_noise_px` llevados a metros con la
           calibración: 1 px son ~1,5 cm cerca de la cámara y ~12 cm en el fondo lejano)
         + incertidumbre de movimiento (`motion_sigma` m/s × tiempo sin ver al jugador).
     Así un track visto hace un fotograma no puede quedarse una detección a 1 m de él, y uno
     perdido 1 s tampoco gana por estar "cerca" de alguien que se ve en todo momento.
     Se suman la penalización por cruzar la red y la de apariencia. La puerta dura
     (`gate_m` + `max_speed`·dt) sólo descarta lo físicamente imposible.
  4b. Detecciones fuera de las líneas (más allá del ruido de proyección en ese punto;
     pasillos, puertas; dentro de `court_margin`) sólo
     continúan un track que se vio hace muy poco y está físicamente al alcance: así un
     jugador que sale a por la pelota se sigue, pero el público no hereda la identidad de
     un jugador que ha dejado de verse. Excepción (T-248): un track perdido con su caja solapada con la de otro
     jugador asignado («ocluido») sigue `occluded_max_gap_s` (0,5 s), pero no hereda, en ningún momento del hueco
     (T-255: tampoco en los primeros 0,2 s), a nadie que ya estuviera libre fuera de las líneas, sin asignar, en el
     fotograma en que se perdió y en el anterior.
  5. Cambios de lado: una pareja cambia de mitad y se mantiene allí un tiempo mínimo.
  6. Apariencia opcional (T-009; hay que pedirla con `appearance=True` y las detecciones deben
     traer descriptor; está APAGADA por defecto. Sin descriptores no se ejecuta nada de esto, y
     con `appearance=False` se ignoran):
       - cada identidad tiene un prototipo unitario que sólo aprende de asociaciones fiables
         (nadie a menos de `appearance_iso_m`, fuera de un episodio de ambigüedad);
       - se suma al coste `w_eff · warm · (1 − cos)`, DESPUÉS de la puerta y del clutter: sólo
         desempata entre lo que la geometría admite. `w_eff` se apaga si los prototipos no se
         distinguen entre sí (descriptores no informativos);
       - dos compañeros a menos de `swap_amb_m` abren un episodio; al separarse `swap_post_s`
         segundos, si la evidencia posterior de apariencia apunta a un cruce, se intercambian sus
         identidades desde el punto de cambio más verosímil (CUSUM) y se reetiqueta la historia.
         La evidencia mínima se da en segundos (`swap_min_obs_s`) y se convierte con el periodo medido en
         `fd.t` (T-243 (9)); un track perdido más de `max_missing_s` no bloquea el aprendizaje de los demás
         (aislamiento de `_learn`, T-243 (1)) pero SÍ mantiene abierto el episodio con su compañero (revisión de
         T-243, H1). Pasados `swap_lost_learn_s` desde la última asignación de ese compañero, su pareja vuelve a
         aprender, pero el episodio decide con los prototipos copiados al abrirse y, si intercambia, los restaura
         (T-249); la puerta de separación (`_weight_eff`) también usa la copia mientras el episodio está abierto,
         para que lo aprendido en la ausencia no apague la apariencia de la otra pareja (T-254); una detección sin
         descriptor recibe el coste mediano de la fila, ni premio ni castigo (T-243 (7));
       - dos compañeros presentes a menos de `appearance_mate_neutral_m` (0,5 m) en el fotograma anterior que se
         disputan dos detecciones admisibles a menos de esa distancia entre sí tienen la misma fila de coste de
         apariencia (la media de las dos): la apariencia no decide entre ellos y lo corrige el episodio al
         separarse (T-247, punto (13) de T-243). Con una sola detección para los dos decide como siempre.

CONTRATO (T-243 (5)): un `PlayerTracker` es de FLUJO CONTINUO: prototipos, episodios, historia y la dimensión de los
descriptores viven en el objeto. Si el llamador trocea el vídeo, debe alimentar el MISMO objeto (con `result()` entre
trozos si quiere); un tracker nuevo por trozo pierde el estado. `track_players` hace una sola pasada.

  7. Corrección geométrica retroactiva entre compañeros (T-253, ADR-025; `swap_geo`, APAGADA por defecto: la
     enciende `PlayerTracker(calib, swap_geo=True)` y decide T-259; no usa descriptores): al cerrarse un episodio de cercanía, ANTES de la decisión de apariencia, se ajusta por mínimos
     cuadrados la trayectoria de cada compañero a cada lado de cada punto de cambio candidato y se intercambian las
     identidades desde el punto en que la continuidad de posición y velocidad es claramente mejor con las etiquetas
     cruzadas, si estaban claramente separados al principio y al final de la ventana (`_geo_close`). La apariencia
     decide después, sobre la evidencia ya reetiquetada.

  8. Mezcla de las dos parejas (T-306, ADR-042; `team_fix`, APAGADA por defecto): si durante `team_fix_s` segundos
     cada mitad tiene a un jugador de cada pareja, se intercambian dos rivales desde el último hueco de los dos; sin
     hueco reciente en ambos no se toca nada. Al asignar, un relevo da al compañero que se estaba viendo la detección
     que se llevaba el que reaparece. Todo queda anotado (`team_fixes`, `relays`); `sure` es un indicio, no una
     garantía. No corrige las dos parejas enteras cambiadas, dos compañeros cambiados ni el reparto 3-1, y empeora
     cuando el detector pierde muchas detecciones.

SEMÁNTICA de `update`: lo que devuelve es PROVISIONAL, porque un intercambio (geométrico, de apariencia o de `team_fix`)
reetiqueta fotogramas pasados. La salida definitiva es `result()` (`track_players` la usa).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from padel.court import (
    ANKLE_HEIGHT,
    COURT_LENGTH,
    COURT_WIDTH,
    LENS_INPUT_MSG,
    NET_Y,
    CourtCalibration,
    PinholeCamera,
    distort_points,
    in_court,
    side_of,
    undistort_bbox,
    undistort_points,
)
from padel.types import PLAYER_IDS, TEAMS, FrameDetections, PlayerDetection, partner_of, team_of

_LENS_MSG = LENS_INPUT_MSG

INF_COST = 1e6  # los costes válidos pueden ser negativos (2·ln σ con σ < 1 m)


PERSON_WIDTH = 0.7  # m: ancho típico del bbox de un jugador (con brazos), para bboxes recortados
PERSON_HEIGHT = 1.8  # m
# Supuestos de cuerpo de `ground_position` (T-038; la fusión con los tobillos se decide con datos reales en T-039):
# T-039: radio de apoyo r = (p* − m)·d̂ (p* = punto del cuerpo que fija la base del bbox, m = punto medio de los tobillos
# bajado al suelo, d̂ = de m hacia la cámara) medido en el mocap Xsens de PadelVic con `Camera.default()`, cerca y lejos
# juntas: mediana 0,2364 m (IC95 0,2337–0,2391; 144 bloques de 30 s); 0,1033 m cerca y 0,3184 m lejos (en `lejos` la
# base la fija la punta en el 95 %). El supuesto de aquí es r = BODY_DEPTH/2 = 0,02 m. Es el pie MVN (End Site de la punta
# a 0,25 m del tobillo), no el bbox de un detector: la constante NO cambia (tarea aparte, docs/progress/T-039.md).
# Derivado de PadelVic, «research only» (docs/research/LICENSE_AUDIT.md): antes del SaaS, consultar a PadelVic o
# recalibrar con datos propios (LicenseRef-padel-own).
BODY_DEPTH = 0.04  # m: fondo supuesto del cuerpo en la plantilla (no se observa con el bbox)
ANKLE_FUSE_GAIN = 0.5  # fracción de (z_b − ANKLE_HEIGHT) que se aplica a la altura del tobillo (fusión opcional)
# m: tope de z_b − ANKLE_HEIGHT, que se recorta ANTES de aplicar la ganancia: la altura aplicada queda en
# ANKLE_HEIGHT ± GAIN·CAP = 0,065 a 0,095 m (no llega a 0,11 m)
ANKLE_FUSE_CAP = 0.03
# T-039 (fusión `fuse_bbox_base`, APAGADA por defecto): con el mocap de PadelVic baja la mediana
# y el p95 del error del pie en las 4 celdas primarias, pero eso mide sobre todo subir la altura:
# en `default:0px` la fusión satura el 97 % y equivale a fijar la altura a 0,095 m (diferencia de
# medianas 0,0000) y en `corner:0px` es peor que esa constante (+0,0144 m). No hay evidencia a
# favor de la fusión; PT100 no la puede medir (su caja sale de los keypoints: veredicto
# `no_decidible`). Decide la tarea B del ROADMAP («T-275», ID provisional). Esto NO sube
# `ANKLE_HEIGHT` a 0,095: la altura no cambia (ver `ANKLE_HEIGHT` en `court.py`).
# Cifras en docs/progress/T-039.md.
_BBOX_ITERS = 4  # iteraciones de la autosimulación de `_bbox_ground`
_SEP_SPAN = 0.3  # anchura de la rampa de la puerta por separación de prototipos (1 − cos)
EDGE_PX = 1.0  # bbox a ≤ 1 px del borde = recortado (detectores que recortan a w−1); más margen confunde bboxes legítimos
_GEO_DEG = 2  # T-253: grado del polinomio de los ajustes de la corrección geométrica

# T-306 (ADR-042), sólo con `team_fix`
TEAM_NET_HYST_M = 0.5  # m a cada lado de la red antes de dar a una identidad por pasada a la otra mitad
TEAM_GAP_S = 0.3  # s sin verse a partir de los que hay «hueco»
TEAM_SEEN_S = 0.5  # s: para revisar, los cuatro se han visto hace como mucho esto
TEAM_WINDOW_S = 20.0  # s: sólo cuentan los huecos cerrados en esta ventana (y las copias de estado)
TEAM_SURE_SEP_M = 0.5  # m: separación a los rivales de la identidad testigo de `sure`


def _person_box_uv(cam: PinholeCamera, xy) -> np.ndarray:
    """Esquinas en imagen de la caja de una persona típica de pie en (x, y)."""
    x, y = xy
    w, h = PERSON_WIDTH / 2, PERSON_HEIGHT
    return cam.project([[x - w, y, 0.0], [x + w, y, 0.0], [x - w, y, h], [x + w, y, h]])


def _axis_u(x1, y1, x2, y2, v: float, cam: PinholeCamera) -> float:
    """u del eje vertical del jugador (recta centro del bbox – punto de fuga) a la altura v."""
    return _axis_through((x1 + x2) / 2.0, (y1 + y2) / 2.0, v, cam)


def _axis_through(uc: float, vc: float, v: float, cam: PinholeCamera) -> float:
    """u en la fila v de la recta vertical de la imagen que pasa por (uc, vc) (hacia el punto de fuga)."""
    vp = cam.vertical_vanishing_point()
    if abs(vp[2]) > 1e-12 and abs(vp[1] / vp[2] - vc) > 1e-6:
        vu, vv = vp[0] / vp[2], vp[1] / vp[2]
        return uc + (v - vc) * (vu - uc) / (vv - vc)
    if abs(vp[1]) > 1e-12:  # punto de fuga en el infinito (cámara sin inclinación)
        return uc + (v - vc) * vp[0] / vp[1]
    return uc


def _foot_from_bbox(x1, y1, x2, y2, cam: PinholeCamera, calib: CourtCalibration) -> np.ndarray:
    """Pie = corte de la base del bbox con el eje vertical del jugador."""
    return calib.to_court((_axis_u(x1, y1, x2, y2, y2, cam), y2))[0]


def _at_height(calib: CourtCalibration, cam: PinholeCamera, uv, z: float) -> np.ndarray:
    """(x, y) del punto a altura z que se ve en los píxeles uv.

    Se usa la homografía (exacta en el suelo, no depende de los intrínsecos supuestos) y de la
    cámara sólo su centro óptico: el punto del suelo G y el punto buscado están en el mismo rayo
    desde C, así que A = G + (C_xy − G)·z/C_z. Con el rayo de la cámara recuperada el error era
    de 7–15 cm si el punto principal real no está en el centro de la imagen (revisión de T-007).
    """
    g = calib.to_court(uv)
    return g + (cam.C[:2] - g) * (z / cam.C[2])


def _ground_P(calib: CourtCalibration, cam: PinholeCamera) -> np.ndarray:
    """Proyección híbrida 3 × 4 (T-038): suelo exacto con la homografía y, de la cámara recuperada, sólo la
    dirección vertical (columna z de `cam.P`). α pone la homografía en la escala de `cam.P` (mínimos
    cuadrados). Mismo principio que `_at_height` (ADR-005): el supuesto de punto principal centrado sólo
    afecta a lo vertical."""
    H = calib.H_court2img
    B = cam.P[:, [0, 1, 3]]
    alpha = float((H * B).sum() / (H * H).sum())
    return np.c_[alpha * H[:, 0], alpha * H[:, 1], cam.P[:, 2], alpha * H[:, 2]]


def _edges(bbox, calib: CourtCalibration) -> tuple[bool, bool, bool, bool]:
    """(izquierda, derecha, arriba, abajo): lados del bbox recortados por el borde del fotograma. Sin lente, a ≤
    `EDGE_PX` del borde. Con la vista sin distorsión (T-270) la caja ya viene con los lados recortados fijados al
    marco (`undistort_detection_bbox`): se decide por igualdad con él, no con `EDGE_PX` en el espacio sin distorsión
    (con k1 > 0 el jacobiano baja de 1 y confundiría cajas a 1–1,6 px del borde)."""
    x1, y1, x2, y2 = bbox
    if calib.lens is None:
        W, H = calib.image_size
        return x1 <= EDGE_PX, x2 >= W - EDGE_PX, y1 <= EDGE_PX, y2 >= H - EDGE_PX
    fx0, fy0, fx1, fy1 = calib.lens.frame
    return x1 <= fx0, x2 >= fx1, y1 <= fy0, y2 >= fy1


def undistort_detection_bbox(bbox, calib: CourtCalibration) -> tuple[float, float, float, float]:
    """Caja de una detección (píxeles reales) en el espacio sin distorsión de la vista `calib` (T-270, ADR-033):
    envolvente exacta (`undistort_bbox`) y cada lado recortado por el borde real (regla de `EDGE_PX`) fijado al
    marco del fotograma. `NaN` en las cuatro si algún punto cae fuera del dominio del modelo. Sin lente, la caja."""
    if calib.lens is None:
        return tuple(float(v) for v in bbox)
    W, H = calib.image_size
    x1, y1, x2, y2 = (float(v) for v in bbox)
    ux1, uy1, ux2, uy2 = undistort_bbox((x1, y1, x2, y2), calib.lens.k1, calib.image_size)
    if np.isnan(ux1):
        return (float("nan"),) * 4
    fx0, fy0, fx1, fy1 = calib.lens.frame
    return (fx0 if x1 <= EDGE_PX else ux1, fy0 if y1 <= EDGE_PX else uy1,
            fx1 if x2 >= W - EDGE_PX else ux2, fy1 if y2 >= H - EDGE_PX else uy2)


_TEMPLATE_PAIRS = np.array([(i, j) for i in range(8) for j in range(i + 1, 8)])  # los 28 segmentos
_TEMPLATE_T = np.linspace(0.0, 1.0, 17)[None, :, None]


def _template_bbox(P: np.ndarray, calib: CourtCalibration, G, w: float, h: float) -> tuple[float, float, float, float]:
    """Bbox previsto, recortado a la imagen, de la plantilla `w × BODY_DEPTH × h` con la base centrada en G
    (ancho en x, fondo en y: jugador mirando a la red). Con la vista sin distorsión (T-270) es la misma
    transformación que la de la caja observada: silueta curvada (segmentos muestreados) → píxeles reales →
    recorte → `undistort_detection_bbox`."""
    gx, gy = float(G[0]), float(G[1])
    pts = np.array([[gx + sx * w / 2, gy + sy * BODY_DEPTH / 2, z, 1.0]
                    for z in (0.0, h) for sx in (-1, 1) for sy in (-1, 1)])
    if calib.lens is not None:
        seg = (pts[_TEMPLATE_PAIRS[:, 0]][:, None, :] * (1.0 - _TEMPLATE_T)
               + pts[_TEMPLATE_PAIRS[:, 1]][:, None, :] * _TEMPLATE_T).reshape(-1, 4)
        uvw = seg @ P.T
        with np.errstate(all="ignore"):
            uv = distort_points(uvw[:, :2] / uvw[:, 2:3], calib.lens.k1, calib.image_size)
        if not np.isfinite(uv).all():
            return (float("nan"),) * 4
        W, H = calib.image_size
        x1, x2 = np.clip([uv[:, 0].min(), uv[:, 0].max()], 0.0, W)
        y1, y2 = np.clip([uv[:, 1].min(), uv[:, 1].max()], 0.0, H)
        return undistort_detection_bbox((float(x1), float(y1), float(x2), float(y2)), calib)
    uvw = pts @ P.T
    uv = uvw[:, :2] / uvw[:, 2:3]
    W, H = calib.image_size
    x1, x2 = np.clip([uv[:, 0].min(), uv[:, 0].max()], 0.0, W)
    y1, y2 = np.clip([uv[:, 1].min(), uv[:, 1].max()], 0.0, H)
    return float(x1), float(y1), float(x2), float(y2)


def _bbox_ground(bbox, calib: CourtCalibration, cam: PinholeCamera) -> np.ndarray:
    """Punto de apoyo (x, y) sólo con el bbox, por autosimulación de una plantilla (T-038).

    `F(bbox)` es el corte de la base con el eje vertical por el centro del bbox. Ese centro no es el eje del
    cuerpo si la caja no es simétrica (alabeo, cámara oblicua, recorte). Se busca el G cuya plantilla, proyectada
    y recortada como el observado, da el mismo `F`: G ← G + (T − F(previsto(G))) con T = F(observado). El tamaño
    de la plantilla se reescala con los lados no recortados (si no, 1,8 × 0,7 m). Con algo no finito o una
    corrección total > 1 m devuelve T (el método anterior sin reconstrucción). El fondo del cuerpo no se observa:
    se supone `BODY_DEPTH`. La pala extendida mueve el centro de la caja a un lado desconocido: límite físico."""
    x1, y1, x2, y2 = bbox
    T = _foot_from_bbox(x1, y1, x2, y2, cam, calib)
    left, right, top, _ = _edges(bbox, calib)
    side = left or right
    P = _ground_P(calib, cam)
    G = np.array(T, float)
    w, h = PERSON_WIDTH, PERSON_HEIGHT
    ratio = PERSON_WIDTH / PERSON_HEIGHT
    with np.errstate(all="ignore"):
        for _ in range(_BBOX_ITERS):
            px1, py1, px2, py2 = _template_bbox(P, calib, G, w, h)
            if (not top and not py2 - py1 > 0) or (not side and not px2 - px1 > 0):
                return T  # la plantilla cae fuera de la imagen: sin tamaño que reescalar
            if not top:
                h *= (y2 - y1) / (py2 - py1)
            if not side:
                w *= (x2 - x1) / (px2 - px1)
            if side and not top:
                w = ratio * h
            elif top and not side:
                h = w / ratio
            elif top and side:
                w, h = PERSON_WIDTH, PERSON_HEIGHT
            pb = _template_bbox(P, calib, G, w, h)
            G = G + (T - _foot_from_bbox(*pb, cam, calib))
            if not np.all(np.isfinite(G)) or not np.isfinite(w * h):
                return T
    if float(np.linalg.norm(G - T)) > 1.0:
        return T
    return G


def _axis_u_through(calib: CourtCalibration, cam: PinholeCamera, G, v: float) -> float:
    """u, en la fila v, del eje vertical de la imagen que pasa por el punto del suelo G (recta imagen de G y
    punto de fuga de las verticales, como `_axis_u`)."""
    q = calib.to_image(G)[0]
    return _axis_through(float(q[0]), float(q[1]), v, cam)


def _ankle_height_from_base(calib: CourtCalibration, cam: PinholeCamera, good, y2: float) -> float | None:
    """Altura z_b del tobillo coherente con la base del bbox (`y2`), sólo con la homografía y el centro óptico C.

    g = punto medio de los tobillos llevado al suelo. El pie está en la recta de suelo C→g; se toma el G_v de
    esa recta cuya base de plantilla (G ± PERSON_WIDTH/2 en x, z = 0) tiene su v máxima en `y2` (corte de la recta
    imagen del eje con v = objetivo, y corrección del objetivo con el desfase de la esquina más baja). De ahí:
    z_b = C_z · (1 − proyección de (G_v − C) sobre (g − C) / |g − C|²). None si algo no es finito."""
    g = calib.to_court(good).mean(axis=0)
    c, cz = cam.C[:2], float(cam.C[2])
    n = float(np.linalg.norm(g - c))
    if not n > 1e-6 or not cz > 0:
        return None
    a = g + (c - g) * (ANKLE_HEIGHT / cz)
    qa, qg = calib.to_image(np.array([a, g]))
    dv = qg[1] - qa[1]
    if not abs(dv) > 1e-9:
        return None
    hw = PERSON_WIDTH / 2

    def cut(target: float) -> np.ndarray:
        return calib.to_court(qa + (qg - qa) * ((target - qa[1]) / dv))[0]

    Gv = cut(y2)
    vs = calib.to_image(np.array([[Gv[0] - hw, Gv[1]], [Gv[0] + hw, Gv[1]], Gv]))[:, 1]
    Gv = cut(y2 - (vs[:2].max() - vs[2]))
    z_b = cz * (1.0 - float((Gv - c) @ (g - c)) / n / n)
    return z_b if np.isfinite(z_b) else None


def ground_position(det: PlayerDetection, calib: CourtCalibration, cam: PinholeCamera | None = None,
                    min_kp_conf: float = 0.5, *, fuse_bbox_base: bool = False) -> np.ndarray | None:
    """Posición en pista (x, y) del punto de apoyo de un jugador detectado, o None si no es
    fiable (bbox recortado por abajo: los pies están fuera de la imagen).

    Con la cámara (calibración con `image_size`, ADR-005, T-038):
      1. dos tobillos fiables → su punto medio a la altura del tobillo (`ANKLE_HEIGHT`, 8 cm;
         proyectarlos al suelo los alejaría ~27 cm en el fondo lejano). Con la configuración por defecto
         es exactamente `_at_height(..., ANKLE_HEIGHT).mean(axis=0)`. Sensibilidad: si el tobillo real está
         a 5 u 11 cm el error medio es ~6,8 cm (máx. ~12 cm). Con `fuse_bbox_base=True` (APAGADO por defecto)
         y el bbox no recortado, la altura del tobillo se corrige con la base del bbox
         (`_ankle_height_from_base`; ganancia `ANKLE_FUSE_GAIN`, tope `ANKLE_FUSE_CAP`): < 5 cm también con el
         tobillo a 5 u 11 cm o con el cuerpo de 0,3 m de fondo, en `padel.sim`. Pero T-039 no encontró
         evidencia a favor con datos reales: en el mocap de PadelVic equivale a la constante 0,095 m en
         `default:0px` y es peor en `corner:0px`; decide la tarea B del ROADMAP («T-275», ID provisional);
      2. un solo tobillo fiable → su altura v en la imagen y la u del eje vertical que pasa por el punto de
         apoyo `_bbox_ground` (un tobillo está ~13 cm a un lado del centro). Límites medidos en `padel.sim`
         (T-038): con la cámara en esquina el error medio es 6,51 cm (máx. 8,54; ya era así antes de T-038) y con
         alabeo ±5° 2,77–2,82 cm (máx. 5,36); con el tobillo desplazado ±0,15 m en y (zancada) el error medio
         llega a 15,9–20,2 cm (máx. 32,31 con la cámara por defecto, 26,23 en esquina);
      3. sin tobillos → `_bbox_ground`: autosimulación de una plantilla de persona (tamaño de los lados
         visibles si el bbox está recortado a un lado o arriba, `BODY_DEPTH` de fondo) para que el alabeo,
         la cámara oblicua y los recortes no sesguen el eje vertical del bbox.
    Supuestos: jugador de pie mirando a la red, detecciones en el espacio sin distorsión (con `k1 ≠ 0` pásalas por
    `padel.tracking.lens_input.prepare` y usa la vista que devuelve; con la calibración original, `ValueError`). Límites físicos medidos en `padel.sim`
    (T-038): con la pala extendida 0,6 m sólo con bbox el error medio es ~26 cm (el bbox no dice de qué lado
    está la pala; no se elige lado con ninguna constante); el fondo del cuerpo no se observa con el bbox.
    El suelo siempre con la homografía. Sin cámara se usa el método antiguo (homografía del `foot_point()`).
    """
    if calib.k1 != 0.0:
        raise ValueError(_LENS_MSG)
    if cam is None:
        return calib.to_court(det.foot_point())[0]
    x1, y1, x2, y2 = det.bbox
    left, right, top, bottom = _edges(det.bbox, calib)
    if bottom:
        return None  # pies fuera de la imagen: cualquier estimación sería de metros
    kps = det.keypoints
    if kps is not None and len(kps) >= 17:
        good = [(u, v) for u, v, c in (kps[15], kps[16]) if c >= min_kp_conf]
        if len(good) == 2:
            z = ANKLE_HEIGHT
            if fuse_bbox_base and not (left or right or top):
                z_b = _ankle_height_from_base(calib, cam, good, y2)
                if z_b is not None:
                    z = ANKLE_HEIGHT + ANKLE_FUSE_GAIN * float(
                        np.clip(z_b - ANKLE_HEIGHT, -ANKLE_FUSE_CAP, ANKLE_FUSE_CAP))
            return _at_height(calib, cam, good, z).mean(axis=0)
        if len(good) == 1:
            v = good[0][1]
            Gb = _bbox_ground((x1, y1, x2, y2), calib, cam)
            return _at_height(calib, cam, [(_axis_u_through(calib, cam, Gb, v), v)], ANKLE_HEIGHT)[0]
    return _bbox_ground((x1, y1, x2, y2), calib, cam)


@dataclass
class _Track:
    pid: str
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_t: float = 0.0
    embedding: np.ndarray | None = None  # prototipo de apariencia (unitario)
    n_emb: int = 0  # observaciones fiables que lleva el prototipo (tope `appearance_n_max`)
    # T-248: perdido con su caja solapada con la de otro jugador asignado; y las personas libres fuera de las líneas
    # que se veían en ese fotograma y en el anterior (T-255: no pueden ser él en ningún fotograma del hueco).
    occluded: bool = False
    free_outside: list[np.ndarray] = field(default_factory=list)


@dataclass
class _Episode:
    """Cercanía de dos compañeros (< `swap_amb_m`): la geometría sola no distingue quién es quién."""

    start: int  # índice de fotograma (de la historia grabada) en que se abrió
    ev: list[tuple[int, float]] = field(default_factory=list)  # (fotograma, evidencia de intercambio)
    sep_t: float | None = None  # desde cuándo están separados (None = cerca)
    post_from: int = 0  # índice en `ev` donde empieza la evidencia "posterior" (ya separados)
    # Copia de los prototipos (y su `n_emb`) al abrir el episodio (T-249): la evidencia y las guardas del cierre usan
    # la copia, y un intercambio la restaura. Sin tope, con el episodio abierto el prototipo vivo no cambia.
    pa0: np.ndarray | None = None
    pb0: np.ndarray | None = None
    na0: int = 0
    nb0: int = 0


@dataclass
class SideChange:
    t: float
    frame: int
    team: str
    new_side: str


@dataclass
class TeamFix:
    """Corrección de una mezcla de parejas (T-306): en `frame` se decide intercambiar las identidades `pids` (dos
    rivales) desde `cut_frame` (números de fotograma del vídeo). `sure`: la geometría apunta a una sola pareja
    posible y una tercera identidad hizo de testigo; es un indicio, NO garantiza que la corrección sea correcta."""

    frame: int
    cut_frame: int
    pids: tuple[str, str]
    sure: bool


@dataclass
class TeamRelay:
    """Relevo entre compañeros (T-306): en `frame`, la detección que el coste daba a `from_pid` (reaparecía) se dio a
    `to_pid`, su compañero, al que se estaba viendo. Etiquetas de ese momento: una corrección posterior no las cambia."""

    frame: int
    from_pid: str
    to_pid: str


@dataclass
class _TeamSnapshot:
    """Estado antes de asociar el fotograma `k` de la historia, en el que se cerró un hueco (T-306)."""

    k: int
    protos: dict[str, tuple[np.ndarray | None, int]]
    team_side: dict[str, str]
    pending_side: dict[str, tuple[str, float, int]]
    n_side_changes: int
    last_y: dict[str, float]


def _side_change_step(t: float, frame: int, y: dict[str, float], team_side: dict[str, str],
                      pending: dict[str, tuple[str, float, int]], changes: list, min_s: float) -> None:
    """Un fotograma de la regla de cambio de lado, sobre la última `y` vista de cada identidad (modifica
    `team_side`, `pending` y `changes`)."""
    for team, (a, b) in TEAMS.items():
        mean_y = (y[a] + y[b]) / 2
        # Ambos jugadores deben estar claramente en la otra mitad.
        sides = {side_of(y[a]), side_of(y[b])}
        if len(sides) != 1 or abs(mean_y - NET_Y) < 1.0:
            pending.pop(team, None)
            continue
        side = sides.pop()
        if side == team_side[team]:
            pending.pop(team, None)
            continue
        if team not in pending:
            pending[team] = (side, t, frame)
        pside, t0, f0 = pending[team]
        if t - t0 >= min_s:
            team_side[team] = pside
            changes.append(SideChange(t0, f0, team, pside))
            del pending[team]


@dataclass
class PlayerTrack:
    """Salida: posición por fotograma de cada jugador (NaN cuando no se observó)."""

    times: np.ndarray  # (N,)
    frames: np.ndarray  # (N,)
    positions: dict[str, np.ndarray]  # pid -> (N, 2)
    side_changes: list[SideChange]
    # pid -> (N, 4) en píxeles del espacio de análisis (sin distorsión con `k1 ≠ 0`, ver `lens_input.prepare`)
    bboxes: dict[str, np.ndarray] = field(default_factory=dict)


class PlayerTracker:
    """Tracker persistente P1–P4 de flujo continuo (ver el docstring del módulo).

    Correctores de intercambios entre compañeros: con la configuración por defecto la APARIENCIA (`appearance`, si
    llegan descriptores) es el único; `swap_geo` (T-253, ADR-025) es una corrección geométrica retroactiva, sin
    descriptores, APAGADA por defecto: con `swap_geo=False` el tracker es byte a byte el de `main`. Si `swap_geo`, al
    cerrarse un episodio de cercanía corrige primero la geometría y después decide la apariencia. Sus límites están
    medidos en la batería «límites conocidos» (`tests/test_tracking_players.py`): puede empeorar semillas sueltas
    (adelantamiento lejano, compañeros que se acercan y se dan la vuelta). Es retroactiva: lo que devuelve `update`
    es provisional y la salida definitiva es `result()`. Encenderla por defecto lo decide T-259 con B-02.

    `team_fix` (T-306, ADR-042; apagada por defecto) es el único corrector entre RIVALES: deshace hacia atrás una mezcla
    2-2 sostenida y anota `team_fixes` y `relays`. Encenderla por defecto lo decide el usuario con el partido real.
    """

    def __init__(
        self,
        calib: CourtCalibration,
        court_margin: float = 1.0,
        gate_m: float = 1.5,
        max_speed: float = 8.0,
        max_missing_s: float = 3.0,
        appearance_weight: float = 2.0,
        net_cross_penalty: float = 1.5,
        side_change_min_s: float = 5.0,
        vel_smoothing: float = 0.5,
        max_extrapolate_s: float = 1.0,
        outside_max_gap_s: float = 0.2,
        outside_gate_m: float = 0.2,
        occluded_max_gap_s: float = 0.5,  # T-248: hueco máximo fuera de las líneas de un track ocluido por un jugador
        meas_noise_px: float = 4.0,  # conservador: ~2× el ruido real esperado del detector
        motion_sigma: float = 2.5,
        clutter_inside: float = 1e-4,
        clutter_outside: float = 0.05,
        # False (por defecto) = ignorar los descriptores (geometría pura). Apagado en T-009: con descriptores
        # engañosos el diseño (peso 2) no cumple el control (e) en las 9 celdas; ver docs/progress/T-009.md.
        appearance: bool = False,
        appearance_iso_m: float = 1.0,  # el prototipo sólo aprende si nadie más está a menos de esto
        appearance_n_max: int = 30,  # tope de la media incremental del prototipo
        appearance_warm: int = 10,  # observaciones para que el prototipo pese entero
        appearance_sep_lo: float = 0.3,  # separación (1 − cos) entre prototipos bajo la que no se usa
        swap_amb_m: float = 1.0,  # compañeros a menos de esto: episodio de ambigüedad
        swap_post_s: float = 0.5,  # s separados para cerrar el episodio
        swap_min_obs_s: float = 1 / 3,  # s de evidencia posterior mínimos para intercambiar (T-243 (9): antes 10 fotogramas)
        swap_min_mean: float = 0.1,  # evidencia media posterior mínima
        # s sin asignar al compañero, con episodio abierto, tras los que su pareja vuelve a aprender (T-249); inf = nunca
        swap_lost_learn_s: float = 4.5,
        appearance_mate_neutral_m: float = 0.5,  # compañeros a menos de esto: la apariencia no decide entre ellos (T-247)
        # T-253: corrección geométrica retroactiva de intercambios entre compañeros muy juntos (ADR-025)
        # APAGADA por defecto (opción B del PO): con el valor por defecto el tracker es el de `main`; la enciende T-259
        swap_geo: bool = False,
        swap_geo_win_s: float = 0.5,  # s de ajuste a cada lado del punto de cambio
        swap_geo_min_frac: float = 0.6,  # fracción mínima de la ventana observada, por identidad y lado
        swap_geo_margin: float = 4.0,  # mejora mínima del coste de empalme (χ²) para aceptar un cambio
        swap_geo_q_pos_m: float = 0.03,  # m: holgura de posición del empalme
        swap_geo_q_vel_ms: float = 0.25,  # m/s: holgura de velocidad del empalme
        swap_geo_sep_m: float = 0.3,  # m: separación mínima entre compañeros, en los extremos de la ventana
        swap_geo_sep_sigma: float = 1.0,  # σ restadas a esa separación (incertidumbre del ajuste)
        swap_geo_max: int = 4,  # intercambios geométricos máximos al cerrar un episodio
        # T-306 (ADR-042): deshacer la mezcla de las dos parejas y relevo entre compañeros. APAGADA por defecto
        team_fix: bool = False,
        team_fix_s: float = 5.0,  # s de reparto 2-2 mezclado antes de revisar
    ):
        if not np.isfinite(team_fix_s) or not 0 < team_fix_s <= 10:
            raise ValueError(f"team_fix_s debe estar en (0, 10], no {team_fix_s!r}")
        if not swap_lost_learn_s > 0:
            raise ValueError(f"swap_lost_learn_s debe ser > 0 (inf vale), no {swap_lost_learn_s!r}")
        if not np.isfinite(swap_geo_win_s) or not swap_geo_win_s > 0:
            raise ValueError(f"swap_geo_win_s debe ser finito y > 0, no {swap_geo_win_s!r}")
        if not 0 < swap_geo_min_frac <= 1:
            raise ValueError(f"swap_geo_min_frac debe estar en (0, 1], no {swap_geo_min_frac!r}")
        for name, val in (("swap_geo_margin", swap_geo_margin), ("swap_geo_q_pos_m", swap_geo_q_pos_m),
                          ("swap_geo_q_vel_ms", swap_geo_q_vel_ms)):
            if not np.isfinite(val) or not val > 0:
                raise ValueError(f"{name} debe ser finito y > 0, no {val!r}")
        for name, val in (("swap_geo_sep_m", swap_geo_sep_m), ("swap_geo_sep_sigma", swap_geo_sep_sigma)):
            if not np.isfinite(val) or not val >= 0:
                raise ValueError(f"{name} debe ser finito y >= 0, no {val!r}")
        if (isinstance(swap_geo_max, bool) or not np.isfinite(swap_geo_max) or int(swap_geo_max) != swap_geo_max
                or swap_geo_max < 1):
            raise ValueError(f"swap_geo_max debe ser un entero >= 1, no {swap_geo_max!r}")
        self.swap_geo = swap_geo
        self.swap_geo_win_s = swap_geo_win_s
        self.swap_geo_min_frac = swap_geo_min_frac
        self.swap_geo_margin = swap_geo_margin
        self.swap_geo_q_pos_m = swap_geo_q_pos_m
        self.swap_geo_q_vel_ms = swap_geo_q_vel_ms
        self.swap_geo_sep_m = swap_geo_sep_m
        self.swap_geo_sep_sigma = swap_geo_sep_sigma
        self.swap_geo_max = int(swap_geo_max)
        if calib.k1 != 0.0:
            raise ValueError(_LENS_MSG)
        self.calib = calib
        # cámara completa si la calibración la permite (punto de apoyo sin sesgo, T-007)
        self.cam = None
        if calib.image_size is not None:
            try:
                self.cam = calib.camera()
            except ValueError as e:  # p. ej. cámara cenital: la focal no se puede recuperar
                warnings.warn(f"sin cámara completa ({e}): punto de apoyo por el método antiguo", stacklevel=2)
        self.court_margin = court_margin
        self.gate_m = gate_m
        self.max_speed = max_speed
        self.max_missing_s = max_missing_s
        self.appearance_weight = appearance_weight
        self.net_cross_penalty = net_cross_penalty
        self.side_change_min_s = side_change_min_s
        self.vel_smoothing = vel_smoothing
        self.max_extrapolate_s = max_extrapolate_s
        self.outside_max_gap_s = outside_max_gap_s
        self.outside_gate_m = outside_gate_m
        if occluded_max_gap_s < outside_max_gap_s:
            raise ValueError("occluded_max_gap_s no puede ser menor que outside_max_gap_s")
        self.occluded_max_gap_s = occluded_max_gap_s
        self.meas_noise_px = meas_noise_px
        self.motion_sigma = motion_sigma
        self.appearance = appearance
        self._warned_dim = False  # avisa una sola vez al descartar un descriptor de otra dimensión
        self._emb_dim: int | None = None  # dimensión del flujo de descriptores (la fija el primero válido)
        self.appearance_iso_m = appearance_iso_m
        self.appearance_n_max = appearance_n_max
        self.appearance_warm = appearance_warm
        self.appearance_sep_lo = appearance_sep_lo
        self.swap_amb_m = swap_amb_m
        self.swap_post_s = swap_post_s
        self.swap_min_obs_s = swap_min_obs_s
        self.swap_min_mean = swap_min_mean
        self.swap_lost_learn_s = swap_lost_learn_s
        self.appearance_mate_neutral_m = appearance_mate_neutral_m
        self._episodes: dict[str, _Episode] = {}  # por pareja (clave de TEAMS)
        self.swaps: list[tuple[str, int, int]] = []  # intercambios decididos: (pareja, fotograma de cambio, de cierre)
        # Prueba de verosimilitud frente a detecciones espurias (público, recogepelotas...): se
        # asigna sólo si N(r; Σ) supera su densidad por m², muy baja dentro de las líneas y alta
        # en los pasillos (ahí está el público). Sin ella un espectador a 10 cm de la línea
        # heredaba la identidad de un jugador ausente a 7,5 m: un track perdido 1 s tiene Σ muy
        # ancha y la asignación nunca elegía "nadie". Un track continuo (Σ estrecha) pasa siempre.
        self._max_cost_in = -np.log(clutter_inside) - np.log(2 * np.pi)
        self._max_cost_out = -np.log(clutter_outside) - np.log(2 * np.pi)

        self.tracks: dict[str, _Track] = {}
        self._times: list[float] = []
        self._frames: list[int] = []
        self._pos: dict[str, list[tuple[float, float]]] = {p: [] for p in PLAYER_IDS}
        self._bb: dict[str, list[tuple]] = {p: [] for p in PLAYER_IDS}
        self._team_side: dict[str, str] = {}
        self._pending_side: dict[str, tuple[str, float, int]] = {}
        self.side_changes: list[SideChange] = []
        # T-255: personas fuera de las líneas sin asignar en el fotograma anterior (para filtrar las «persistentes»)
        self._free_outside_prev: list[np.ndarray] = []
        # T-306: anotaciones y estado de la revisión (vacíos con `team_fix=False`)
        self.team_fix = team_fix
        self.team_fix_s = team_fix_s
        self.team_fixes: list[TeamFix] = []
        self.relays: list[TeamRelay] = []
        self._half: dict[str, str] = {}
        self._mixed_since: float | None = None
        self._review_blocked = False  # ya se revisó esta mezcla sin corregir: esperar a que se cierre otro hueco
        self._snapshots: list[_TeamSnapshot] = []

    # ------------------------------------------------------------------ utilidades
    def _meas_cov(self, xy) -> np.ndarray:
        """Covarianza (m²) en el suelo de un error de `meas_noise_px` píxeles en la imagen
        alrededor de `xy`: jacobiano local imagen→pista de la homografía."""
        if self.calib.lens is not None:
            # metros por píxel REAL: `meas_noise_px` es ruido del detector (T-270)
            k1, size = self.calib.lens.k1, self.calib.image_size
            uv = distort_points(self.calib.to_image(xy), k1, size)[0]
            pts = self.calib.to_court(undistort_points(np.array([uv, uv + (1.0, 0.0), uv + (0.0, 1.0)]), k1, size))
            if not np.isfinite(pts).all():
                # `xy` (p. ej. una posición predicha fuera de pista) cae fuera del dominio de la lente (k1 > 0):
                # sin lente en ese punto, jacobiano de la homografía sobre píxeles sin distorsión (nunca NaN)
                uv = self.calib.to_image(xy)[0]
                pts = self.calib.to_court(np.array([uv, uv + (1.0, 0.0), uv + (0.0, 1.0)]))
        else:
            uv = self.calib.to_image(xy)[0]
            pts = self.calib.to_court(np.array([uv, uv + (1.0, 0.0), uv + (0.0, 1.0)]))
        J =np.column_stack([pts[1] - pts[0], pts[2] - pts[0]])  # metros por píxel
        return (J @ J.T) * self.meas_noise_px**2

    def _inside_lines(self, xy) -> bool:
        """Dentro de las líneas salvo por el ruido de proyección (2σ por eje en ese punto)."""
        sx, sy = 2.0 * np.sqrt(np.diag(self._meas_cov(xy)))
        x, y = float(xy[0]), float(xy[1])
        return -sx <= x <= COURT_WIDTH + sx and -sy <= y <= COURT_LENGTH + sy

    def _clean_embedding(self, raw) -> np.ndarray | None:
        """Descriptor unitario, o None («sin descriptor») si es nulo, no finito (inf/NaN) o de
        otra dimensión que la del primer descriptor válido del flujo (no se mezclan espacios)."""
        emb = np.asarray(raw, float)
        if emb.ndim != 1 or emb.size == 0 or not np.isfinite(emb).all():
            return None
        if self._emb_dim is not None and emb.size != self._emb_dim:
            if not self._warned_dim:
                self._warned_dim = True
                warnings.warn(
                    f"descriptor de dimensión {emb.size} distinta de {self._emb_dim}: se descarta (sin descriptor)",
                    stacklevel=2,
                )
            return None
        norm = float(np.linalg.norm(emb))
        if not np.isfinite(norm) or norm <= 1e-12:  # descriptor nulo (o norma desbordada) = sin descriptor
            return None
        self._emb_dim = emb.size
        return emb / norm

    def _project(self, fd: FrameDetections):
        out = []
        for det in fd.players:
            xy = ground_position(det, self.calib, self.cam)
            if xy is not None and in_court(xy, self.court_margin):
                emb = None
                if self.appearance and det.embedding is not None:
                    emb = self._clean_embedding(det.embedding)
                out.append((xy, det.conf, emb, det.bbox, self._inside_lines(xy)))
        return out

    @property
    def initialized(self) -> bool:
        return len(self.tracks) == 4

    def _try_init(self, dets, t: float) -> bool:
        dets = sorted((d for d in dets if d[4]), key=lambda d: -d[1])[:4]
        if len(dets) < 4:
            return False
        near = sorted([d for d in dets if side_of(d[0][1]) == "near"], key=lambda d: d[0][0])
        far = sorted([d for d in dets if side_of(d[0][1]) == "far"], key=lambda d: d[0][0])
        if len(near) != 2 or len(far) != 2:
            return False
        self._init_bboxes = {}
        for pid, (xy, _, emb, bb, _inside) in zip(PLAYER_IDS, near + far):
            self.tracks[pid] = _Track(pid, np.array(xy), last_t=t, embedding=emb, n_emb=int(emb is not None))
            self._init_bboxes[pid] = bb
        self._team_side = {"T1": "near", "T2": "far"}
        return True

    # ------------------------------------------------------------------ bucle principal
    def update(self, fd: FrameDetections) -> dict[str, tuple[float, float] | None]:
        dets = self._project(fd)
        result: dict[str, tuple[float, float] | None] = {p: None for p in PLAYER_IDS}

        if not self.initialized:
            bbs = {}
            if self._try_init(dets, fd.t):
                result = {p: tuple(self.tracks[p].pos) for p in PLAYER_IDS}
                bbs = self._init_bboxes
            self._record(fd, result, bbs)
            return result

        pids = list(self.tracks)
        bbs: dict[str, tuple] = {}
        assigned: dict[str, np.ndarray] = {}  # descriptor de la detección que tomó cada identidad
        has_proto = any(tr.embedding is not None for tr in self.tracks.values())
        prev_t = self._times[-1] if self._times else None
        snapshot = self._team_snapshot() if self.team_fix else None  # antes de asociar nada
        gap_closed = False
        if dets:
            cost = np.full((len(pids), len(dets)), INF_COST)
            for i, pid in enumerate(pids):
                tr = self.tracks[pid]
                dt = max(fd.t - tr.last_t, 1e-6)
                if dt > self.max_missing_s:
                    pred, gate = tr.pos, self.gate_m + self.max_speed * min(dt, 10.0)
                else:
                    pred = tr.pos + tr.vel * min(dt, self.max_extrapolate_s)
                    gate = self.gate_m + self.max_speed * dt
                cov = self._meas_cov(pred) + np.eye(2) * (self.motion_sigma * min(dt, 10.0)) ** 2
                cov_inv = np.linalg.inv(cov)
                log_det = float(np.log(np.linalg.det(cov)))
                for j, (xy, _, emb, _bb, inside) in enumerate(dets):
                    d = float(np.linalg.norm(xy - pred))
                    if d > gate:
                        continue
                    if not inside:
                        if dt > (self.occluded_max_gap_s if tr.occluded else self.outside_max_gap_s):
                            continue
                        if float(np.linalg.norm(xy - tr.pos)) > self.outside_gate_m + self.max_speed * dt:
                            continue
                        if any(
                            float(np.linalg.norm(xy - f)) <= self.outside_gate_m + self.max_speed * dt
                            for f in tr.free_outside
                        ):
                            continue  # un ocluido no hereda, en todo el hueco, a quien ya estaba libre fuera (T-248, T-255)
                    r = xy - pred
                    c = 0.5 * float(r @ cov_inv @ r) + 0.5 * log_det  # -log verosimilitud
                    if c > (self._max_cost_in if in_court(xy) else self._max_cost_out):
                        continue  # menos probable que una detección espuria: no asignar
                    if side_of(xy[1]) != side_of(tr.pos[1]):
                        c += self.net_cross_penalty
                    cost[i, j] = c
            # La apariencia se suma DESPUÉS de la puerta y de la prueba contra clutter: sólo
            # desempata entre entradas que la geometría ya admite.
            any_emb = any(d[2] is not None for d in dets)
            pre_pos = {p: self.tracks[p].pos.copy() for p in pids} if any_emb else {}
            absent = {p for p in pids if self._absent(self.tracks[p], fd.t)} if any_emb else set()
            if has_proto and any_emb:
                finite = cost < INF_COST
                cost[finite] += self._appearance_cost(pids, dets, pre_pos, absent, finite)[finite]
            rows, cols = linear_sum_assignment(cost)
            pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < INF_COST]
            if self.team_fix:  # antes de `matched` y de `_learn`: la apariencia ve ya la asignación final
                pairs = self._relay(fd, pids, pairs, dets)
                gap_closed = any(fd.t - self.tracks[pids[i]].last_t > TEAM_GAP_S + 1e-9 for i, _ in pairs)
            # T-249: identidades cuyo compañero no se ha asignado en este fotograma y lleva más de `swap_lost_learn_s`
            # sin asignarse: su pareja vuelve a aprender aunque el episodio siga abierto. Se calcula ANTES del bucle (no
            # depende del orden de `pids`): en el fotograma en que el compañero reaparece ya está en `matched`.
            mate_lost: frozenset[str] = frozenset()
            if any_emb:
                matched = {pids[i] for i, _ in pairs}
                mate_lost = frozenset(
                    p for p in pids
                    if partner_of(p) not in matched
                    and fd.t - self.tracks[partner_of(p)].last_t > self.swap_lost_learn_s
                )
            for i, j in pairs:
                tr = self.tracks[pids[i]]
                xy, _, emb, bb, _inside = dets[j]
                bbs[tr.pid] = bb
                dt = max(fd.t - tr.last_t, 1e-6)
                new_vel = (xy - tr.pos) / dt if dt <= self.max_missing_s else np.zeros(2)
                a = self.vel_smoothing
                tr.vel = a * tr.vel + (1 - a) * new_vel
                tr.pos = np.asarray(xy, float)
                tr.last_t = fd.t
                if emb is not None:
                    assigned[tr.pid] = emb
                    self._learn(tr, emb, j, dets, pre_pos, absent, mate_lost)
                tr.occluded, tr.free_outside = False, []
                result[tr.pid] = (float(xy[0]), float(xy[1]))
            if self.cam is not None and prev_t is not None:
                self._mark_occluded(fd, dets, bbs, prev_t)
            self._free_outside_prev = self._free_outside(dets, bbs) if self.cam is not None else []
        else:
            self._free_outside_prev = []

        if has_proto or assigned:
            self._update_swap_episodes(fd, result, bbs, assigned)
        elif self.swap_geo:
            self._update_geo_episodes(fd, result, bbs)
        self._check_side_change(fd)
        self._record(fd, result, bbs)
        if self.team_fix:
            self._team_step(fd, result, snapshot if gap_closed else None)
        return result

    @staticmethod
    def _free_outside(dets, bbs: dict[str, tuple]) -> list[np.ndarray]:
        """Posiciones de las detecciones fuera de las líneas que quedaron sin asignar en este fotograma."""
        assigned_bb = {tuple(bb) for bb in bbs.values()}
        return [np.asarray(d[0], float) for d in dets if not d[4] and tuple(d[3]) not in assigned_bb]

    def _mark_occluded(self, fd: FrameDetections, dets, bbs: dict[str, tuple], prev_t: float) -> None:
        """T-248: un track asignado en el fotograma anterior y no en éste cuya caja predicha se solapa con la de una
        detección asignada queda «ocluido» (sin condición de profundidad: con ruido no es fiable). Guarda las
        personas libres fuera de las líneas de este fotograma que ya estaban libres en el anterior («persistentes»,
        T-255: a ≤ `outside_gate_m` + `max_speed`·dt de alguna de `_free_outside_prev`): en todo el hueco no pueden
        ser él. Una detección sin asignar sólo en este fotograma (p. ej. el propio jugador o su compañero fuera de las
        líneas) no entra en la lista."""
        taken = [np.asarray(bb, float) for bb in bbs.values()]
        reach = self.outside_gate_m + self.max_speed * max(fd.t - prev_t, 1e-6)
        free = [
            f for f in self._free_outside(dets, bbs)
            if any(float(np.linalg.norm(f - p)) <= reach for p in self._free_outside_prev)
        ]
        for pid, tr in self.tracks.items():
            if pid in bbs or tr.last_t != prev_t:
                continue
            dt = max(fd.t - tr.last_t, 1e-6)
            box = _person_box_uv(self.cam, tr.pos + tr.vel * min(dt, self.max_extrapolate_s))
            x0, y0 = box.min(axis=0)
            x1, y1 = box.max(axis=0)
            for bb in taken:
                if min(x1, bb[2]) > max(x0, bb[0]) and min(y1, bb[3]) > max(y0, bb[1]):
                    tr.occluded, tr.free_outside = True, free
                    break

    # ------------------------------------------------------------------ apariencia (T-009)
    def _weight_eff(self) -> float:
        """Peso de la apariencia, apagado si los prototipos de las identidades no se distinguen
        (descriptores no informativos o ropa igual): con ellos sólo metería ruido.

        T-254: mientras el episodio de una pareja está abierto, sus dos prototipos para esta puerta son la copia de
        apertura (`pa0`, `pb0`), no los vivos: lo que la pareja aprende tras el tope de T-249 (compañero ausente) puede
        ser la apariencia del otro y haría caer la separación a 0, apagando la apariencia también de la otra pareja.
        Antes del tope la copia es idéntica al vivo (nadie aprende con el episodio abierto), así que la salida no
        cambia. Los `None` se filtran. El coste de asignación (`_appearance_cost`) sigue con el prototipo vivo."""
        protos = []
        for team, pids in TEAMS.items():
            ep = self._episodes.get(team)
            embs = (ep.pa0, ep.pb0) if ep is not None else tuple(
                self.tracks[p].embedding for p in pids if p in self.tracks
            )
            protos.extend(e for e in embs if e is not None)
        if len(protos) < 2:
            return self.appearance_weight
        sep = 1.0 - max(float(protos[i] @ protos[k]) for i in range(len(protos)) for k in range(i))
        return self.appearance_weight * float(np.clip((sep - self.appearance_sep_lo) / _SEP_SPAN, 0.0, 1.0))

    def _appearance_cost(self, pids: list[str], dets, pre_pos=None, absent=frozenset(), admissible=None) -> np.ndarray:
        """Coste de apariencia (filas = identidades, columnas = detecciones):
        `w_eff · warm · (1 − cos)` con el prototipo de la identidad. Una detección sin descriptor recibe el coste
        MEDIANO de la fila (T-243 (7): ni premio ni castigo frente a las que sí traen descriptor), con TODAS las
        columnas con descriptor, también las que la puerta geométrica excluye. Restringirla a las admisibles se
        midió y empeora `test_c3` (semilla 0, 50 % de descriptores: `origin` 136 frente a 68 de la geometría), así
        que no se adopta (revisión de T-243, M1). Con una sola detección con descriptor la fila queda plana (la
        mediana es ese coste): la apariencia no desempata esa fila.

        Neutralidad entre compañeros (T-247, punto (13) de T-243): con `pre_pos` (posiciones del fotograma anterior)
        y dos compañeros de `TEAMS` presentes (ninguno en `absent`) a menos de `appearance_mate_neutral_m` que se
        disputan dos detecciones admisibles (`admissible`: coste geométrico finito, para los dos) a menos de esa
        distancia entre sí, sus dos filas se sustituyen por su media. Cualquier permutación entre ellos cuesta lo
        mismo: la apariencia no decide entre ellos (lo corrige el episodio) y sigue pesando frente a los rivales. Con
        una sola detección para los dos, o con dos ya separadas, la apariencia decide como siempre (el episodio no
        tiene evidencia para corregir quién se queda la única detección). Sin `pre_pos` o sin `admissible`, no se
        neutraliza."""
        out = np.zeros((len(pids), len(dets)))
        w = self._weight_eff()
        for i, pid in enumerate(pids):
            tr = self.tracks[pid]
            if tr.embedding is None:
                continue
            warm = min(1.0, tr.n_emb / self.appearance_warm)
            has = [j for j, d in enumerate(dets) if d[2] is not None]
            for j in has:
                out[i, j] = w * warm * (1.0 - float(dets[j][2] @ tr.embedding))
            if has and len(has) < len(dets):
                neutral = float(np.median(out[i, has]))
                for j in range(len(dets)):
                    if dets[j][2] is None:
                        out[i, j] = neutral
        x = self.appearance_mate_neutral_m
        if x > 0 and pre_pos is not None and admissible is not None:
            for a, b in TEAMS.values():
                if a not in pids or b not in pids or a in absent or b in absent:
                    continue
                if float(np.linalg.norm(pre_pos[a] - pre_pos[b])) >= x:
                    continue
                ia, ib = pids.index(a), pids.index(b)
                shared = [j for j in range(len(dets)) if admissible[ia, j] and admissible[ib, j]]
                if any(float(np.linalg.norm(np.asarray(dets[j][0]) - np.asarray(dets[k][0]))) < x
                       for n, j in enumerate(shared) for k in shared[:n]):
                    out[ia] = out[ib] = 0.5 * (out[ia] + out[ib])
        return out

    def _absent(self, tr: _Track, t: float) -> bool:
        """Track perdido: sin asignar desde hace más de `max_missing_s` (el mismo umbral con que `update` lo da
        por perdido). Su posición es la última vista, no la actual."""
        return t - tr.last_t > self.max_missing_s

    def _in_episode(self, pid: str) -> bool:
        return any(pid in TEAMS[team] for team in self._episodes)

    def _learn(self, tr: _Track, emb: np.ndarray, j: int, dets, pre_pos, absent=frozenset(),
               mate_lost=frozenset()) -> None:
        """Actualiza el prototipo sólo con asociaciones fiables: nadie más cerca (detecciones ni
        tracks, `appearance_iso_m`) y fuera de un episodio de ambigüedad. Media incremental
        (peso 1/n, n ≤ `appearance_n_max`). Un track ausente (`absent`: perdido más de `max_missing_s`) no
        cuenta en el aislamiento: su posición rancia no dice dónde está (T-243 (1)). Si la media sale nula
        (descriptor antipodal con n = 2) no se aprende nada (T-243 (12)). Con el episodio de su pareja abierto no
        aprende, salvo que esté en `mate_lost` (su compañero lleva más de `swap_lost_learn_s` sin asignarse, T-249);
        el resto de guardas (aislamiento, norma) se mantienen."""
        if self._in_episode(tr.pid) and tr.pid not in mate_lost:
            return
        xy = dets[j][0]
        if any(m != j and float(np.linalg.norm(d[0] - xy)) < self.appearance_iso_m for m, d in enumerate(dets)):
            return
        me = pre_pos[tr.pid]
        if any(q != tr.pid and q not in absent and float(np.linalg.norm(p - me)) < self.appearance_iso_m
               for q, p in pre_pos.items()):
            return
        if tr.embedding is None:
            tr.embedding, tr.n_emb = emb, 1
            return
        n = min(tr.n_emb + 1, self.appearance_n_max)
        p = tr.embedding + (emb - tr.embedding) / n
        norm = float(np.linalg.norm(p))
        if norm <= 1e-12:
            return
        tr.embedding, tr.n_emb = p / norm, n

    def _update_swap_episodes(self, fd: FrameDetections, result, bbs, assigned) -> None:
        """Contabilidad de episodios entre compañeros (sólo pares de `TEAMS`).

        Un episodio se abre cuando los dos están a menos de `swap_amb_m`; guarda, fotograma a
        fotograma, la evidencia de que las etiquetas están cruzadas
        `ev = (ea·pb + eb·pa) − (ea·pa + eb·pb)` (e = descriptor asignado, p = prototipo). Se cierra
        tras `swap_post_s` s seguidos separados; si lo posterior apunta a un cruce, se intercambian
        las identidades desde el punto de cambio más verosímil (`_close_episode`). Un compañero ausente
        (> `max_missing_s`) NO cierra el episodio: se queda abierto hasta que reaparece y se separan, porque la
        evidencia posterior es la que corrige el intercambio geométrico de la parada (revisión de T-243, H1:
        cerrarlo sin evidencia subía `origin` de 362 a 2698 fotogramas). Un compañero que no vuelve ya no deja a su
        pareja sin aprender (T-249): pasados `swap_lost_learn_s` desde su última asignación, la pareja aprende
        (`mate_lost` en `update`) con el episodio todavía abierto. Para que eso no contamine la decisión, el episodio
        copia al abrirse los prototipos y su `n_emb` (`pa0`, `pb0`, `na0`, `nb0`): la evidencia y las guardas del
        cierre usan la copia, y si se decide un intercambio `_close_episode` la restaura (lo aprendido en la
        ausencia venía de la etiqueta equivocada). El coste de asignación sí usa el prototipo vivo; la puerta de
        separación (`_weight_eff`) usa la copia mientras el episodio está abierto (T-254)."""
        self._episodes_step(fd, result, bbs, assigned)

    def _update_geo_episodes(self, fd: FrameDetections, result, bbs) -> None:
        """Contabilidad de episodios sin descriptores (T-253): igual que `_update_swap_episodes` con `assigned` vacío, de
        modo que no se ejecuta ningún camino de apariencia y el episodio sólo acumula tiempo y separación."""
        self._episodes_step(fd, result, bbs, {})

    def _episodes_step(self, fd: FrameDetections, result, bbs, assigned) -> None:
        """Cuerpo común de la contabilidad de episodios (ver `_update_swap_episodes`); `assigned` vacío = sin
        evidencia de apariencia. Al cerrar un episodio la geometría corrige primero (`_close_episode`)."""
        idx = len(self._times)  # índice del fotograma que se va a grabar
        for team, (a, b) in TEAMS.items():
            ta, tb = self.tracks[a], self.tracks[b]
            # Un compañero ausente NO cierra el episodio: su posición rancia sigue siendo el sitio del cruce y al
            # reaparecer la evidencia posterior puede corregir el intercambio geométrico (revisión de T-243, H1).
            dist = float(np.linalg.norm(ta.pos - tb.pos))
            ep = self._episodes.get(team)
            if ep is None:
                if dist >= self.swap_amb_m:
                    continue
                ep = self._episodes[team] = _Episode(
                    start=idx, pa0=None if ta.embedding is None else ta.embedding.copy(),
                    pb0=None if tb.embedding is None else tb.embedding.copy(), na0=ta.n_emb, nb0=tb.n_emb)
            if dist >= self.swap_amb_m:
                if ep.sep_t is None:
                    ep.sep_t, ep.post_from = fd.t, len(ep.ev)
            else:
                ep.sep_t = None  # vuelven a acercarse: lo posterior se pone a cero
            pa, pb = ep.pa0, ep.pb0
            if pa is not None and pb is not None and a in assigned and b in assigned:
                ea, eb = assigned[a], assigned[b]
                ep.ev.append((idx, float(ea @ pb + eb @ pa - ea @ pa - eb @ pb)))
            if ep.sep_t is not None and fd.t - ep.sep_t >= self.swap_post_s:
                self._close_episode(team, ep, result, bbs)

    def _swap_min_obs(self, start: int) -> int:
        """Observaciones de evidencia posterior que equivalen a `swap_min_obs_s` segundos con el periodo REAL
        del flujo (mediana de `np.diff` de los tiempos grabados desde `start`): a 30 fps son 10, a 25 fps 8 y a
        15 fps 5. Suelo de 2. Sólo cuentan los intervalos finitos y > 0 (duplicados, tiempos no crecientes o NaN no
        falsean el periodo); si no queda ninguno, 10 (los 30 fps de siempre). (`appearance_warm` y
        `appearance_n_max` siguen en observaciones: son el número de muestras de una media, no un tiempo.)"""
        dts = np.diff(np.asarray(self._times[start:], float))
        dts = dts[np.isfinite(dts) & (dts > 0)]
        if dts.size == 0:
            return 10
        return max(2, round(self.swap_min_obs_s / float(np.median(dts))))

    def _close_episode(self, team: str, ep: _Episode, result, bbs) -> None:
        """Cierra el episodio. PRIMERO corrige la geometría (T-253, `_geo_close`: intercambios retroactivos por
        continuidad de posición y velocidad, sin descriptores); DESPUÉS decide la apariencia, sobre la evidencia ya
        reetiquetada, con la copia de apertura de los prototipos; si intercambia, además de pos/vel/last_t y la historia
        restaura prototipos y `n_emb` a la copia (T-249). Sin intercambio se conserva lo aprendido. Lo que devolvió
        `update` antes del cierre es provisional; la salida definitiva es `result()`."""
        del self._episodes[team]
        if self.swap_geo:
            self._geo_close(team, ep, result, bbs)
        pa, pb = ep.pa0, ep.pb0  # copia de apertura: lo aprendido durante una ausencia no decide (T-249)
        post = [e for _, e in ep.ev[ep.post_from:]]
        if pa is None or pb is None or 1.0 - float(pa @ pb) < self.appearance_sep_lo:
            return
        if min(ep.na0, ep.nb0) < self.appearance_warm:
            return  # prototipos inmaduros (p. ej. compañeros juntos desde el inicio): no se decide
        if len(post) < self._swap_min_obs(ep.start) or float(np.mean(post)) <= self.swap_min_mean:
            return
        # punto de cambio (CUSUM): el fotograma desde el que la suma de evidencia hasta el final es máxima
        evs = np.array([e for _, e in ep.ev])
        s = ep.ev[int(np.argmax(np.cumsum(evs[::-1])[::-1]))][0]
        self._apply_swap(team, s, result, bbs, ep)

    def _geo_window(self, start: int) -> tuple[int, int]:
        """`(w, need)`: fotogramas de cada lado del punto de cambio y observaciones mínimas por identidad y lado.
        `w` sale del periodo REAL del flujo (mediana de los intervalos finitos y > 0 de los tiempos grabados desde
        `start`; 1/30 si no hay): 15 a 30 fps, 12 a 25 y 8 a 15."""
        dts = np.diff(np.asarray(self._times[start:], float))
        dts = dts[np.isfinite(dts) & (dts > 0)]
        per = float(np.median(dts)) if dts.size else 1 / 30
        w = max(3, round(self.swap_geo_win_s / per))
        return w, max(4, int(np.ceil(self.swap_geo_min_frac * w)))

    def _geo_fit(self, T: np.ndarray, P: np.ndarray, idx: np.ndarray, t_e: float, white: np.ndarray):
        """Ajuste de mínimos cuadrados ponderados de un polinomio de grado `_GEO_DEG` por eje en `t − t_e` a las
        posiciones `P[idx]` (covarianza de medida de cada punto, blanqueada en `white`). Devuelve `(theta, cov)` con
        `theta = (x, y, vx, vy, ax/2, ay/2)` (coeficientes del polinomio en `t_e`) y su covarianza (6×6), o `None` si el
        ajuste no está determinado."""
        tau = T[idx] - t_e
        m = len(idx)
        H = np.zeros((m, 2, 2 * (_GEO_DEG + 1)))
        for d in range(_GEO_DEG + 1):
            H[:, 0, 2 * d] = tau**d
            H[:, 1, 2 * d + 1] = tau**d
        A = np.einsum("mij,mjk->mik", white[idx], H).reshape(2 * m, -1)
        z = np.einsum("mij,mj->mi", white[idx], P[idx]).reshape(-1)
        try:
            cov = np.linalg.inv(A.T @ A)
        except np.linalg.LinAlgError:
            return None
        return cov @ (A.T @ z), cov

    @staticmethod
    def _geo_pos(fit, tau: float) -> tuple[np.ndarray, np.ndarray]:
        """Posición y covarianza (2×2) de un ajuste evaluado en `tau` s respecto a su `t_e`."""
        theta, cov = fit
        g = np.zeros((2, len(theta)))
        for d in range(_GEO_DEG + 1):
            g[0, 2 * d] = g[1, 2 * d + 1] = tau**d
        return g @ theta, g @ cov @ g.T

    def _geo_close(self, team: str, ep: _Episode, result, bbs) -> None:
        """Corrección geométrica retroactiva (T-253, ADR-025; sólo si `swap_geo`) al cerrar el episodio de una pareja.

        Para cada punto de cambio candidato `k` de la historia grabada se ajusta, por identidad y por lado
        (`[k − w, k)` y `[k, k + w)`), una parábola por eje a las posiciones observadas, ponderada con la covarianza de
        medida de cada punto, y se compara el estado (posición y velocidad) de los dos lados en el empalme: si con las
        etiquetas cruzadas la continuidad mejora al menos `swap_geo_margin` (`Δ`) y los dos estaban claramente
        separados (`swap_geo_sep_m`, menos `swap_geo_sep_sigma` σ) al principio y al final de la ventana, se
        intercambian desde el `k` de mayor `Δ`. Se repite sobre la historia ya intercambiada hasta `swap_geo_max`
        veces. Si no estaban separados en los extremos, la geometría no distingue quién es quién y se abstiene
        (paradas juntas). Todo es retroactivo: lo que devolvió `update` es provisional (`result()` es lo definitivo).

        Límites conocidos: un episodio todavía abierto al terminar el flujo no se corrige (sólo se cierra con
        `swap_post_s` de separación); y con ruido grande (lado lejano) la geometría no distingue un adelantamiento de
        dos compañeros que se acercan y se separan (ver el diario de T-253)."""
        a, b = TEAMS[team]
        for _ in range(self.swap_geo_max):
            n = len(self._times)
            w, need = self._geo_window(ep.start)
            lo, hi = max(ep.start, w), n - w
            if hi < lo:
                return
            # sólo se convierte la historia que usan los candidatos, [lo − w, n): el coste no crece con la duración
            # del flujo; los índices de abajo son locales a ese tramo (`s0` los pasa a absolutos)
            s0 = lo - w
            T = np.asarray(self._times[s0:], float)
            A = np.asarray(self._pos[a][s0:], float).reshape(-1, 2)
            B = np.asarray(self._pos[b][s0:], float).reshape(-1, 2)
            oa, ob = np.isfinite(A).all(axis=1), np.isfinite(B).all(axis=1)
            ca, cb = np.concatenate([[0], np.cumsum(oa)]), np.concatenate([[0], np.cumsum(ob)])
            cache: dict[tuple[float, float], np.ndarray] = {}
            white = [np.zeros((n - s0, 2, 2)), np.zeros((n - s0, 2, 2))]
            for P, o, wh in ((A, oa, white[0]), (B, ob, white[1])):
                for f in np.flatnonzero(o):
                    key = (float(P[f, 0]), float(P[f, 1]))
                    if key not in cache:
                        cache[key] = np.linalg.cholesky(np.linalg.inv(self._meas_cov(P[f]))).T
                    wh[f] = cache[key]
            q = np.diag([self.swap_geo_q_pos_m**2] * 2 + [self.swap_geo_q_vel_ms**2] * 2)
            best_k, best = -1, -np.inf
            for k in range(w, hi - s0 + 1):
                if not (oa[k] or ob[k]):
                    continue
                if min(ca[k] - ca[k - w], cb[k] - cb[k - w], ca[k + w] - ca[k], cb[k + w] - cb[k]) < need:
                    continue
                t_e = 0.5 * (T[k - 1] + T[k])
                pre, post = np.arange(k - w, k), np.arange(k, k + w)
                fits = []
                for P, o in ((A, oa), (B, ob)):
                    for side in (pre, post):
                        fits.append(self._geo_fit(T, P, side[o[side]], t_e, white[0] if P is A else white[1]))
                if any(f is None for f in fits):
                    continue
                fa0, fa1, fb0, fb1 = fits
                clear = True
                for fa, fb, tt in ((fa0, fb0, T[k - w]), (fa1, fb1, T[k + w - 1])):
                    pa, ca_ = self._geo_pos(fa, tt - t_e)
                    pb, cb_ = self._geo_pos(fb, tt - t_e)
                    d = pa - pb
                    s = float(np.linalg.norm(d))
                    if s <= 0:
                        clear = False
                        break
                    u = d / s
                    sigma = float(np.sqrt(u @ (ca_ + cb_) @ u))
                    if s - self.swap_geo_sep_sigma * sigma < self.swap_geo_sep_m:
                        clear = False
                        break
                if not clear:
                    continue

                def cost(f0, f1, q=q):
                    d = f0[0][:4] - f1[0][:4]
                    return float(d @ np.linalg.solve(f0[1][:4, :4] + f1[1][:4, :4] + q, d))

                delta = cost(fa0, fa1) + cost(fb0, fb1) - cost(fa0, fb1) - cost(fb0, fa1)
                if delta > best:
                    best_k, best = k, delta
            if best_k < 0 or best < self.swap_geo_margin:
                return
            best_k += s0
            self._apply_swap(team, best_k, result, bbs, ep)
            ep.ev = [(i, -e if i >= best_k else e) for i, e in ep.ev]

    def _apply_swap(self, team: str, s: int, result, bbs, ep: _Episode) -> None:
        """Intercambia las identidades de la pareja desde el fotograma `s` de la historia (estado de los tracks,
        historia `_pos`/`_bb`, salida del fotograma en curso y `bbs`), restaura la copia de apertura de los prototipos
        (T-249) y lo anota en `swaps`. Lo usan la corrección geométrica y la de apariencia."""
        a, b = TEAMS[team]
        ta, tb = self.tracks[a], self.tracks[b]
        for attr in ("pos", "vel", "last_t"):
            va, vb = getattr(ta, attr), getattr(tb, attr)
            setattr(ta, attr, vb)
            setattr(tb, attr, va)
        for hist in (self._pos, self._bb):
            hist[a][s:], hist[b][s:] = hist[b][s:], hist[a][s:]
        result[a], result[b] = result[b], result[a]
        ba, bb_ = bbs.pop(a, None), bbs.pop(b, None)
        if bb_ is not None:
            bbs[a] = bb_
        if ba is not None:
            bbs[b] = ba
        # lo aprendido durante la ausencia venía de la detección que seguía a ese track, que el intercambio dice que era
        # la del compañero: etiqueta equivocada; se restaura la copia de apertura (T-249)
        ta.embedding, ta.n_emb = ep.pa0, ep.na0
        tb.embedding, tb.n_emb = ep.pb0, ep.nb0
        self.swaps.append((team, s, len(self._times)))

    def _record(self, fd: FrameDetections, result, bbs) -> None:
        self._times.append(fd.t)
        self._frames.append(fd.frame)
        for p in PLAYER_IDS:
            self._pos[p].append(result[p] if result[p] is not None else (np.nan, np.nan))
            self._bb[p].append(tuple(bbs[p]) if p in bbs else (np.nan,) * 4)

    def _check_side_change(self, fd: FrameDetections) -> None:
        _side_change_step(fd.t, fd.frame, {p: tr.pos[1] for p, tr in self.tracks.items()}, self._team_side,
                          self._pending_side, self.side_changes, self.side_change_min_s)

    # ------------------------------------------------------------------ mezcla de parejas (T-306, ADR-042)
    def _relay(self, fd: FrameDetections, pids: list[str], pairs: list[tuple[int, int]], dets) -> list[tuple[int, int]]:
        """Relevo: si una identidad con hueco toma una detección y su compañero, visto en todos los fotogramas de los
        últimos `TEAM_SEEN_S`, se queda sin ninguna y la detección está a su alcance, la detección es del compañero."""
        taken = {pids[i] for i, _ in pairs}
        out = []
        for i, j in pairs:
            tr = self.tracks[pids[i]]
            mate = partner_of(tr.pid)
            if fd.t - tr.last_t > TEAM_GAP_S + 1e-9 and mate not in taken and self._seen_all(mate, fd.t):
                other = self.tracks[mate]
                sigma = float(np.sqrt(np.linalg.eigvalsh(self._meas_cov(other.pos))[-1]))
                reach = self.outside_gate_m + self.max_speed * (fd.t - other.last_t) + 2.0 * sigma
                if float(np.linalg.norm(dets[j][0] - other.pos)) <= reach:
                    self.relays.append(TeamRelay(fd.frame, tr.pid, mate))
                    taken.add(mate)
                    i = pids.index(mate)
            out.append((i, j))
        return out

    def _seen_all(self, pid: str, t: float) -> bool:
        """¿Se vio `pid` en todos los fotogramas grabados de los últimos `TEAM_SEEN_S` segundos antes de `t`?"""
        for k in range(len(self._times) - 1, -1, -1):
            if math.isnan(self._pos[pid][k][0]):
                return False
            if self._times[k] <= t - TEAM_SEEN_S + 1e-9:
                return True
        return False

    def _team_snapshot(self) -> _TeamSnapshot:
        return _TeamSnapshot(
            k=len(self._times),
            protos={p: (tr.embedding, tr.n_emb) for p, tr in self.tracks.items()},
            team_side=dict(self._team_side),
            pending_side=dict(self._pending_side),
            n_side_changes=len(self.side_changes),
            last_y={p: float(tr.pos[1]) for p, tr in self.tracks.items()},
        )

    def _team_step(self, fd: FrameDetections, result, snapshot: _TeamSnapshot | None) -> None:
        """Al final de `update`: mitad de cada identidad (con histéresis) y, tras `team_fix_s` segundos de reparto 2-2
        mezclado con los cuatro vistos hace poco, revisión. `snapshot` sólo llega si en este fotograma se cerró un
        hueco."""
        if snapshot is not None:
            self._snapshots = [s for s in self._snapshots if fd.t - self._times[s.k] <= TEAM_WINDOW_S]
            self._snapshots.append(snapshot)
            self._review_blocked = False
        for pid in PLAYER_IDS:
            if result[pid] is None:
                continue
            y = result[pid][1]
            if pid not in self._half:
                self._half[pid] = side_of(y)
            elif y > NET_Y + TEAM_NET_HYST_M:
                self._half[pid] = "far"
            elif y < NET_Y - TEAM_NET_HYST_M:
                self._half[pid] = "near"
        if len(self._half) < 4 or not all(self._half[a] != self._half[b] for a, b in TEAMS.values()):
            self._mixed_since, self._review_blocked = None, False
            return
        if self._mixed_since is None:
            self._mixed_since = fd.t
        if (self._review_blocked or fd.t - self._mixed_since < self.team_fix_s - 1e-9
                or any(fd.t - tr.last_t > TEAM_SEEN_S + 1e-9 for tr in self.tracks.values())):
            return
        if not self._review(fd, result):
            self._review_blocked = True

    def _gaps(self, pid: str, now: float) -> list[tuple[int, int]]:
        """Huecos (> `TEAM_GAP_S`) de `pid` cerrados en los últimos `TEAM_WINDOW_S`, como `(última vista antes,
        reaparición)` en índices de la historia. Se leen de `_pos`: un intercambio anterior no los desfasa."""
        pos, times = self._pos[pid], self._times
        out: list[tuple[int, int]] = []
        later = None  # índice de la observación siguiente
        for k in range(len(times) - 1, -1, -1):
            if math.isnan(pos[k][0]):
                continue
            if later is not None and times[later] - times[k] > TEAM_GAP_S + 1e-9:
                out.append((k, later))
            if now - times[k] > TEAM_WINDOW_S:
                break
            later = k
        return [(a, b) for a, b in reversed(out) if now - times[b] <= TEAM_WINDOW_S]

    def _cut(self, ga: list[tuple[int, int]], gb: list[tuple[int, int]]) -> int:
        """Primera de las dos reapariciones del último solape de huecos; sin solape, la última reaparición."""
        overlaps = [(max(a0, b0), min(a1, b1)) for a0, a1 in ga for b0, b1 in gb if max(a0, b0) < min(a1, b1)]
        if overlaps:
            return max(overlaps)[1]
        return max(b for _, b in ga + gb)

    def _witness(self, pid: str, now: float) -> bool:
        """¿Se vio `pid` en la ventana sin huecos ni saltos y a ≥ `TEAM_SURE_SEP_M` de sus rivales?"""
        rivals = [q for q in PLAYER_IDS if team_of(q) != team_of(pid)]
        later = (now, None)  # (instante, posición) de la observación siguiente; al empezar, el presente
        for k in range(len(self._times) - 1, -1, -1):
            t = self._times[k]
            if now - t > TEAM_WINDOW_S:
                break
            p = self._pos[pid][k]
            if math.isnan(p[0]):
                continue
            for q in rivals:
                r = self._pos[q][k]
                if math.dist(p, r) < TEAM_SURE_SEP_M:  # con un rival sin ver (NaN) es falso
                    return False
            dt = later[0] - t
            if dt > TEAM_GAP_S + 1e-9:
                return False
            if later[1] is not None:
                sigma = float(np.sqrt(np.linalg.eigvalsh(self._meas_cov(p))[-1]))
                if math.dist(p, later[1]) > self.max_speed * dt + 4 * sigma:
                    return False
            later = (t, p)
        return later[1] is not None

    def _review(self, fd: FrameDetections, result) -> bool:
        """Elige el intercambio de dos rivales que deshace la mezcla y lo aplica. Sólo es candidato el que tiene un
        hueco reciente en sus DOS identidades; con dos candidatos se supone que hubo cambio de lado respecto a la mitad
        confirmada de T1. Devuelve si corrigió."""
        by_side = {(team, self._half[p]): p for team, pids in TEAMS.items() for p in pids}
        options = {side: (by_side["T1", side], by_side["T2", other]) for side, other in
                   (("near", "far"), ("far", "near"))}
        gaps = {p: self._gaps(p, fd.t) for p in PLAYER_IDS}
        candidates = {side: pair for side, pair in options.items() if gaps[pair[0]] and gaps[pair[1]]}
        if not candidates:
            return False
        if len(candidates) == 1:
            pair = next(iter(candidates.values()))
        else:
            pair = candidates[self._team_side["T1"]]  # T1 sale de la mitad en que estaba confirmada
        a, b = sorted(pair, key=PLAYER_IDS.index)
        cut = self._cut(gaps[a], gaps[b])
        sure = len(candidates) == 1 and any(self._witness(p, fd.t) for p in PLAYER_IDS if p not in pair)
        return self._apply_team_fix(fd, a, b, cut, sure, result)

    def _apply_team_fix(self, fd: FrameDetections, a: str, b: str, cut: int, sure: bool, result) -> bool:
        """Intercambia a y b (rivales) desde el fotograma `cut` de la historia. Los prototipos NO se intercambian: son
        de la identidad y vuelven a la copia de `cut` (lo aprendido después venía del rival). Los episodios abiertos se
        cierran sin decidir y `side_changes` se repasa desde la copia. Sin ninguna copia anterior a `cut` (sólo posible
        si un intercambio de compañeros movió el cierre de un hueco) no se corrige."""
        copy = next((s for s in reversed(self._snapshots) if s.k <= cut), None)
        if copy is None:
            return False
        ta, tb = self.tracks[a], self.tracks[b]
        for attr in ("pos", "vel", "last_t", "occluded", "free_outside"):
            va, vb = getattr(ta, attr), getattr(tb, attr)
            setattr(ta, attr, vb)
            setattr(tb, attr, va)
        for hist in (self._pos, self._bb):
            hist[a][cut:], hist[b][cut:] = hist[b][cut:], hist[a][cut:]
        result[a], result[b] = result[b], result[a]
        self._half[a], self._half[b] = self._half[b], self._half[a]
        self._mixed_since = None
        ta.embedding, ta.n_emb = copy.protos[a]
        tb.embedding, tb.n_emb = copy.protos[b]
        self._episodes.clear()
        self._replay_side_changes(copy)
        self.team_fixes.append(TeamFix(fd.frame, self._frames[cut], (a, b), sure))
        return True

    def _replay_side_changes(self, copy: _TeamSnapshot) -> None:
        """Cambios de lado desde la copia, sobre la historia ya corregida."""
        self._team_side = dict(copy.team_side)
        self._pending_side = dict(copy.pending_side)
        del self.side_changes[copy.n_side_changes:]
        y = dict(copy.last_y)
        for k in range(copy.k, len(self._times)):
            for p in PLAYER_IDS:
                if not math.isnan(self._pos[p][k][1]):
                    y[p] = float(self._pos[p][k][1])
            _side_change_step(self._times[k], self._frames[k], y, self._team_side, self._pending_side,
                              self.side_changes, self.side_change_min_s)

    def team_side(self, team: str) -> str | None:
        return self._team_side.get(team)

    def result(self) -> PlayerTrack:
        return PlayerTrack(
            times=np.asarray(self._times),
            frames=np.asarray(self._frames),
            positions={p: np.asarray(v, float).reshape(-1, 2) for p, v in self._pos.items()},
            side_changes=list(self.side_changes),
            bboxes={p: np.asarray(v, float).reshape(-1, 4) for p, v in self._bb.items()},
        )


def track_players(calib: CourtCalibration, frames: list[FrameDetections], **kw) -> PlayerTrack:
    tracker = PlayerTracker(calib, **kw)
    for fd in frames:
        tracker.update(fd)
    return tracker.result()
