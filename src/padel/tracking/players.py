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

SEMÁNTICA de `update`: con apariencia, lo que devuelve es PROVISIONAL, porque un intercambio
reetiqueta fotogramas pasados. La salida definitiva es `result()` (`track_players` la usa).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from padel.court import (
    ANKLE_HEIGHT,
    COURT_LENGTH,
    COURT_WIDTH,
    NET_Y,
    CourtCalibration,
    PinholeCamera,
    in_court,
    side_of,
)
from padel.types import PLAYER_IDS, TEAMS, FrameDetections, PlayerDetection, partner_of

INF_COST = 1e6  # los costes válidos pueden ser negativos (2·ln σ con σ < 1 m)


PERSON_WIDTH = 0.7  # m: ancho típico del bbox de un jugador (con brazos), para bboxes recortados
PERSON_HEIGHT = 1.8  # m
_SEP_SPAN = 0.3  # anchura de la rampa de la puerta por separación de prototipos (1 − cos)
EDGE_PX = 1.0  # bbox a ≤ 1 px del borde = recortado (detectores que recortan a w−1); más margen confunde bboxes legítimos


def _person_box_uv(cam: PinholeCamera, xy) -> np.ndarray:
    """Esquinas en imagen de la caja de una persona típica de pie en (x, y)."""
    x, y = xy
    w, h = PERSON_WIDTH / 2, PERSON_HEIGHT
    return cam.project([[x - w, y, 0.0], [x + w, y, 0.0], [x - w, y, h], [x + w, y, h]])


def _unclip(x1: float, y1: float, x2: float, y2: float, calib: CourtCalibration, cam: PinholeCamera
            ) -> tuple[float, float, float, float]:
    """Si el bbox toca el borde lateral o el superior de la imagen, su centro está sesgado: se
    reconstruye el lado cortado desde el visible con el tamaño de una persona típica en esa
    posición (dos iteraciones: posición estimada → tamaño → posición). Supone 1,8 × 0,7 m: con
    otros tamaños el error en las esquinas cercanas recortadas llega a ~19 cm (T-007)."""
    w_img, _ = calib.image_size
    left, right = x1 <= EDGE_PX, x2 >= w_img - EDGE_PX
    top = y1 <= EDGE_PX
    if left == right and not top:
        return x1, y1, x2, y2
    a, b, c = x1, y1, x2
    for _ in range(2):
        box = _person_box_uv(cam, _foot_from_bbox(a, b, c, y2, cam, calib))
        width = float(box[:, 0].max() - box[:, 0].min())
        if left != right:
            a, c = (x2 - width, x2) if left else (x1, x1 + width)
        if top:
            b = min(y1, float(box[:, 1].min()))
    return a, b, c, y2


def _axis_u(x1, y1, x2, y2, v: float, cam: PinholeCamera) -> float:
    """u del eje vertical del jugador (recta centro del bbox – punto de fuga) a la altura v."""
    uc, vc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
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


def ground_position(det: PlayerDetection, calib: CourtCalibration, cam: PinholeCamera | None = None,
                    min_kp_conf: float = 0.5) -> np.ndarray | None:
    """Posición en pista (x, y) del punto de apoyo de un jugador detectado, o None si no es
    fiable (bbox recortado por abajo: los pies están fuera de la imagen).

    Con la cámara (calibración con `image_size`, ADR-005):
      1. dos tobillos fiables → su punto medio a la altura del tobillo (`ANKLE_HEIGHT`, 8 cm;
         proyectarlos al suelo los alejaría ~27 cm en el fondo lejano). Sensibilidad: si el
         tobillo real está a 5 u 11 cm el error medio es ~7 cm (máx. 12 cm al fondo);
      2. un solo tobillo fiable → su altura v en la imagen y la u del eje vertical del jugador
         (un tobillo está ~13 cm a un lado del centro);
      3. sin tobillos → el eje vertical del jugador (centro del bbox – punto de fuga de las
         verticales) corta la base del bbox en el pie; bbox recortado a un lado o arriba → se
         reconstruye con el tamaño de una persona típica.
    Sin cámara se usa el método antiguo (homografía del `foot_point()`, sesgado).
    """
    if cam is None:
        return calib.to_court(det.foot_point())[0]
    x1, y1, x2, y2 = det.bbox
    if y2 >= calib.image_size[1] - EDGE_PX:
        return None  # pies fuera de la imagen: cualquier estimación sería de metros
    x1, y1, x2, y2 = _unclip(x1, y1, x2, y2, calib, cam)
    kps = det.keypoints
    if kps is not None and len(kps) >= 17:
        good = [(u, v) for u, v, c in (kps[15], kps[16]) if c >= min_kp_conf]
        if len(good) == 2:
            return _at_height(calib, cam, good, ANKLE_HEIGHT).mean(axis=0)
        if len(good) == 1:
            v = good[0][1]
            return _at_height(calib, cam, [(_axis_u(x1, y1, x2, y2, v, cam), v)], ANKLE_HEIGHT)[0]
    return _foot_from_bbox(x1, y1, x2, y2, cam, calib)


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
class PlayerTrack:
    """Salida: posición por fotograma de cada jugador (NaN cuando no se observó)."""

    times: np.ndarray  # (N,)
    frames: np.ndarray  # (N,)
    positions: dict[str, np.ndarray]  # pid -> (N, 2)
    side_changes: list[SideChange]
    bboxes: dict[str, np.ndarray] = field(default_factory=dict)  # pid -> (N, 4) en píxeles


class PlayerTracker:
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
    ):
        if not swap_lost_learn_s > 0:
            raise ValueError(f"swap_lost_learn_s debe ser > 0 (inf vale), no {swap_lost_learn_s!r}")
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

    # ------------------------------------------------------------------ utilidades
    def _meas_cov(self, xy) -> np.ndarray:
        """Covarianza (m²) en el suelo de un error de `meas_noise_px` píxeles en la imagen
        alrededor de `xy`: jacobiano local imagen→pista de la homografía."""
        uv = self.calib.to_image(xy)[0]
        pts = self.calib.to_court(np.array([uv, uv + (1.0, 0.0), uv + (0.0, 1.0)]))
        J = np.column_stack([pts[1] - pts[0], pts[2] - pts[0]])  # metros por píxel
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
            # T-249: identidades cuyo compañero no se ha asignado en este fotograma y lleva más de `swap_lost_learn_s`
            # sin asignarse: su pareja vuelve a aprender aunque el episodio siga abierto. Se calcula ANTES del bucle (no
            # depende del orden de `pids`): en el fotograma en que el compañero reaparece ya está en `matched`.
            mate_lost: frozenset[str] = frozenset()
            if any_emb:
                matched = {pids[i] for i, j in zip(rows, cols) if cost[i, j] < INF_COST}
                mate_lost = frozenset(
                    p for p in pids
                    if partner_of(p) not in matched
                    and fd.t - self.tracks[partner_of(p)].last_t > self.swap_lost_learn_s
                )
            for i, j in zip(rows, cols):
                if cost[i, j] >= INF_COST:
                    continue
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
        self._check_side_change(fd)
        self._record(fd, result, bbs)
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
        """Decide con la copia de apertura de los prototipos; si intercambia, además de pos/vel/last_t y la historia
        restaura prototipos y `n_emb` a la copia (T-249). Sin intercambio se conserva lo aprendido."""
        del self._episodes[team]
        a, b = TEAMS[team]
        ta, tb = self.tracks[a], self.tracks[b]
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
        for team, (a, b) in TEAMS.items():
            mean_y = (self.tracks[a].pos[1] + self.tracks[b].pos[1]) / 2
            # Ambos jugadores deben estar claramente en la otra mitad.
            sides = {side_of(self.tracks[a].pos[1]), side_of(self.tracks[b].pos[1])}
            if len(sides) != 1 or abs(mean_y - NET_Y) < 1.0:
                self._pending_side.pop(team, None)
                continue
            side = sides.pop()
            if side == self._team_side[team]:
                self._pending_side.pop(team, None)
                continue
            if team not in self._pending_side:
                self._pending_side[team] = (side, fd.t, fd.frame)
            pside, t0, f0 = self._pending_side[team]
            if fd.t - t0 >= self.side_change_min_s:
                self._team_side[team] = pside
                self.side_changes.append(SideChange(t0, f0, team, pside))
                del self._pending_side[team]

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
