"""Lectura de BVH (mocap Xsens de PadelVic) y cinemática directa para T-039. Puro: sin red ni E/S de datos.

Licencia: PadelVic es «research only» (`docs/research/LICENSE_AUDIT.md`). Aquí sólo hay código; los datos viven en
`datasets/padelvic/` (ignorado por git) y al repo sólo van agregados.

Todo se deduce de la cabecera o falla con un mensaje, nada se supone:
- orden de Euler: el de la lista de canales de cada articulación (`R_local = R_c1·R_c2·R_c3`, grados);
- unidades: longitud de la pierna (|OFFSET rodilla| + |OFFSET tobillo|) en [60, 120] -> cm; en [0,6, 1,2] -> m;
- vertical: eje de mayor componente de Hips -> Head en el primer fotograma (>= 0,9 de la norma), girado a +z con un giro
  propio (det = +1);
- articulaciones por nombre (patrones de `PATTERNS`); falta o sobra una -> error;
- espejo: el frente `f = l × up` (l = cadera izquierda - derecha en horizontal) tiene que apuntar de tobillo a punta en
  >= 90 % de los fotogramas;
- el talón no está en el BVH: se modela rígido con el pie (ver `heel_points`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

PATTERNS = {
    "ankle": r"^(Left|Right)(Foot|Ankle)$",
    "toe": r"^(Left|Right)Toe",
    "hip": r"^(Left|Right)(UpLeg|UpperLeg|Hip)$",
    "head": r"^Head$",
}
POS_TOL_M = 0.02  # canales de posición de una articulación: <= 2 cm de su OFFSET en el primer fotograma
VERTICAL_MIN = 0.9
MIRROR_MIN = 0.9
_AXIS = {"X": 0, "Y": 1, "Z": 2}


@dataclass
class Joint:
    name: str
    parent: int  # -1 en la raíz
    offset: np.ndarray
    channels: list[str] = field(default_factory=list)
    is_end: bool = False
    first_channel: int = 0


@dataclass
class Bvh:
    joints: list[Joint]
    frame_time: float
    data: np.ndarray  # (F, n_canales)

    @property
    def n_frames(self) -> int:
        return self.data.shape[0]


def parse_bvh(text: str) -> Bvh:
    """HIERARCHY (ROOT / JOINT / End Site con OFFSET y CHANNELS) y MOTION (Frames, Frame Time, cuerpo)."""
    h_end = text.find("MOTION")
    if not text.lstrip().startswith("HIERARCHY") or h_end < 0:
        raise ValueError("BVH sin HIERARCHY o sin MOTION")
    tok = text[:h_end].replace("{", " { ").replace("}", " } ").split()
    pos = 1  # tras HIERARCHY
    joints: list[Joint] = []
    stack: list[int] = []
    n_ch = 0
    pending: Joint | None = None
    while pos < len(tok):
        t = tok[pos]
        if t in ("ROOT", "JOINT"):
            if t == "ROOT" and joints:
                raise ValueError("más de un ROOT")
            parent = stack[-1] if stack else -1
            pending = Joint(tok[pos + 1], parent, np.zeros(3))
            pos += 2
        elif t == "End":
            if tok[pos + 1] != "Site" or not stack:
                raise ValueError("End Site mal formado")
            ends = sum(1 for j in joints if j.is_end and j.parent == stack[-1])
            suffix = "" if ends == 0 else str(ends + 1)
            pending = Joint(f"{joints[stack[-1]].name}_End{suffix}", stack[-1], np.zeros(3), is_end=True)
            pos += 2
        elif t == "{":
            if pending is None:
                raise ValueError("«{» inesperado")
            joints.append(pending)
            stack.append(len(joints) - 1)
            pending = None
            pos += 1
        elif t == "}":
            if not stack:
                raise ValueError("«}» sin abrir")
            stack.pop()
            pos += 1
        elif t == "OFFSET":
            joints[stack[-1]].offset = np.array([float(x) for x in tok[pos + 1 : pos + 4]])
            pos += 4
        elif t == "CHANNELS":
            n = int(tok[pos + 1])
            names = tok[pos + 2 : pos + 2 + n]
            if len(names) != n or any(re.fullmatch(r"[XYZ](position|rotation)", c) is None for c in names):
                raise ValueError(f"CHANNELS no reconocido: {names}")
            joints[stack[-1]].channels = names
            joints[stack[-1]].first_channel = n_ch
            n_ch += n
            pos += 2 + n
        else:
            raise ValueError(f"token inesperado en HIERARCHY: {t!r}")
    if stack or not joints:
        raise ValueError("HIERARCHY incompleta")
    m = re.search(r"Frames\s*:\s*(\d+)\s+Frame\s+Time\s*:\s*([0-9.eE+-]+)", text[h_end:])
    if m is None:
        raise ValueError("MOTION sin Frames / Frame Time")
    n_frames, frame_time = int(m.group(1)), float(m.group(2))
    if not frame_time > 0:
        raise ValueError("Frame Time no positivo")
    body = np.array(text[h_end + m.end() :].split(), dtype=float)
    if body.size != n_frames * n_ch:
        raise ValueError(f"MOTION: {body.size} valores, esperados {n_frames}×{n_ch}")
    return Bvh(joints, frame_time, body.reshape(n_frames, n_ch))


def _axis_rot(axis: int, deg: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((a.size, 3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]  # rotación positiva: i -> j (mano derecha)
    r[:, axis, axis] = 1.0
    r[:, i, i] = c
    r[:, j, j] = c
    r[:, i, j] = -s
    r[:, j, i] = s
    return r


def unit_scale(bvh: Bvh) -> float:
    """Metros por unidad del fichero, deducido de la pierna. Fuera de rangos: error."""
    legs = []
    for j in bvh.joints:
        if j.is_end or not re.match(PATTERNS["ankle"], j.name):
            continue
        knee = bvh.joints[j.parent]
        legs.append(float(np.linalg.norm(knee.offset) + np.linalg.norm(j.offset)))
    if not legs:
        raise ValueError("no hay tobillo para deducir las unidades")
    leg = float(np.mean(legs))
    if 60.0 <= leg <= 120.0:
        return 0.01
    if 0.6 <= leg <= 1.2:
        return 1.0
    raise ValueError(f"longitud de pierna {leg:.3f} fuera de [60, 120] (cm) y de [0,6, 1,2] (m): unidades no reconocidas")


def forward_kinematics(bvh: Bvh, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Posiciones (F, J, 3) en m (orden de `bvh.joints`), rotación global (F, J, 3, 3) y máx. |canal - OFFSET| (m).

    `R_glob = R_glob(padre)·R_local`, `p = p(padre) + R_glob(padre)·t_local`; `t_local` es el OFFSET o los canales de
    posición si los hay (a <= 2 cm del OFFSET en el primer fotograma si no es la raíz).
    """
    f = bvh.n_frames
    n = len(bvh.joints)
    pos = np.zeros((f, n, 3))
    rot = np.tile(np.eye(3), (f, n, 1, 1))
    max_dev = 0.0
    for k, j in enumerate(bvh.joints):
        t_local = np.tile(j.offset * scale, (f, 1))
        r_local = np.tile(np.eye(3), (f, 1, 1))
        if j.is_end:
            r_par = rot[:, j.parent]
            pos[:, k] = pos[:, j.parent] + np.einsum("fij,fj->fi", r_par, t_local)
            rot[:, k] = r_par
            continue
        has_pos = False
        for c, cname in enumerate(j.channels):
            col = bvh.data[:, j.first_channel + c]
            axis = _AXIS[cname[0]]
            if cname.endswith("position"):
                has_pos = True
                t_local[:, axis] = col * scale
            else:
                r_local = r_local @ _axis_rot(axis, col)
        if has_pos and j.parent >= 0:
            dev = float(np.max(np.abs(t_local[0] - j.offset * scale)))
            max_dev = max(max_dev, dev)
            if dev > POS_TOL_M:
                raise ValueError(
                    f"convención de canales de posición no reconocida en {j.name}: "
                    f"{dev:.3f} m de su OFFSET en el primer fotograma"
                )
        if j.parent < 0:
            pos[:, k] = t_local
            rot[:, k] = r_local
        else:
            r_par = rot[:, j.parent]
            pos[:, k] = pos[:, j.parent] + np.einsum("fij,fj->fi", r_par, t_local)
            rot[:, k] = r_par @ r_local
    return pos, rot, max_dev


def joint_map(bvh: Bvh) -> dict[str, int]:
    """Índices por nombre: ankle_l/r, toe_l/r, toe_end_l/r, hip_l/r, head. Falta o sobra uno -> error."""

    def find(pattern: str, want: str | None) -> list[int]:
        return [
            i
            for i, j in enumerate(bvh.joints)
            if not j.is_end and re.match(pattern, j.name) and (want is None or j.name.startswith(want))
        ]

    out: dict[str, int] = {}
    for kind in ("ankle", "toe", "hip"):
        for side, sfx in (("Left", "l"), ("Right", "r")):
            hits = find(PATTERNS[kind], side)
            if len(hits) != 1:
                label = {"ankle": "Ankle", "toe": "Toe", "hip": "UpLeg"}[kind]
                if not hits:
                    raise ValueError(f"mapa de articulaciones: falta {side}{label}")
                raise ValueError(
                    f"mapa de articulaciones: más de uno para {side}{label}: {[bvh.joints[i].name for i in hits]}"
                )
            out[f"{kind}_{sfx}"] = hits[0]
    hits = find(PATTERNS["head"], None)
    if len(hits) != 1:
        raise ValueError(
            "mapa de articulaciones: falta Head"
            if not hits
            else f"mapa de articulaciones: más de uno para Head: {[bvh.joints[i].name for i in hits]}"
        )
    out["head"] = hits[0]
    for sfx in ("l", "r"):
        ends = [i for i, j in enumerate(bvh.joints) if j.is_end and j.parent == out[f"toe_{sfx}"]]
        if len(ends) != 1:
            raise ValueError(f"mapa de articulaciones: la punta {sfx} no tiene un End Site único")
        out[f"toe_end_{sfx}"] = ends[0]
    return out


def vertical_rotation(pos0: np.ndarray, head: int, root: int = 0) -> tuple[np.ndarray, str, int]:
    """Giro propio (det = +1) que lleva la vertical de Hips -> Head del primer fotograma a +z."""
    v = pos0[head] - pos0[root]
    n = float(np.linalg.norm(v))
    if n == 0:
        raise ValueError("Hips y Head coinciden: no hay vertical")
    axis = int(np.argmax(np.abs(v)))
    if abs(v[axis]) / n < VERTICAL_MIN:
        raise ValueError(f"vertical no reconocida: Hips -> Head tiene componente vertical {abs(v[axis]) / n:.2f} < 0,9")
    # permutaciones cíclicas (det +1): eje -> +z
    r = {
        2: np.eye(3),
        0: np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]),  # (x, y, z) -> (y, z, x)
        1: np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]),  # (x, y, z) -> (z, x, y)
    }[axis]
    if v[axis] < 0:
        r = np.diag([1.0, -1.0, -1.0]) @ r
    return r, "xyz"[axis] + ("+" if v[axis] > 0 else "-"), axis


def heel_points(
    pos: np.ndarray,
    rot: np.ndarray,
    rest_pos: np.ndarray,
    ankle: int,
    toe_end: int,
    up: np.ndarray,
    heel_back: float,
) -> np.ndarray:
    """Talón rígido con el pie, en el marco del fichero (unidades ya en m; `up` unitario en ese marco).

    En reposo (todo a cero): el punto del tobillo bajado a la altura del End Site de la punta, retrasado `heel_back`
    en la dirección horizontal tobillo -> punta. Luego se mueve con `R_glob` del tobillo (sube al despegar).
    """
    d = rest_pos[toe_end] - rest_pos[ankle]
    dv = float(d @ up) * up
    dh = d - dv
    nh = float(np.linalg.norm(dh))
    if nh == 0:
        raise ValueError("la punta está sobre el tobillo en reposo: no hay dirección del pie")
    local = dv - heel_back * dh / nh  # desplazamiento tobillo -> talón en reposo (R_glob en reposo = I)
    return pos[:, ankle] + np.einsum("fij,j->fi", rot[:, ankle], local)


@dataclass
class Take:
    """Una toma en el marco de la pista: m, z hacia arriba (el suelo no está en 0)."""

    name: str
    frame_time: float
    names: list[str]
    pos: np.ndarray  # (F, J, 3)
    idx: dict[str, int]
    heel_l: np.ndarray  # (F, 3)
    heel_r: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return self.pos.shape[0]

    def ankle(self, side: str) -> np.ndarray:
        return self.pos[:, self.idx[f"ankle_{side}"]]

    def foot_points(self, side: str) -> np.ndarray:
        """(F, 4, 3): tobillo, punta, End Site de la punta y talón de un pie (el 'suelo' y el apoyo)."""
        return np.stack(
            [
                self.ankle(side),
                self.pos[:, self.idx[f"toe_{side}"]],
                self.pos[:, self.idx[f"toe_end_{side}"]],
                self.heel_l if side == "l" else self.heel_r,
            ],
            axis=1,
        )

    def all_points(self) -> tuple[np.ndarray, list[str]]:
        """Todos los puntos del cuerpo (articulaciones, End Site, talones) y su clase: heel / toe / other."""
        kinds = ["other"] * len(self.names)
        for k in ("toe_l", "toe_r", "toe_end_l", "toe_end_r"):
            kinds[self.idx[k]] = "toe"
        pts = np.concatenate([self.pos, self.heel_l[:, None], self.heel_r[:, None]], axis=1)
        return pts, kinds + ["heel", "heel"]


def build_take(bvh: Bvh, name: str = "", heel_back: float = 0.0) -> Take:
    scale = unit_scale(bvh)
    idx = joint_map(bvh)
    pos, rot, max_dev = forward_kinematics(bvh, scale)
    r_up, up_axis, axis = vertical_rotation(pos[0], idx["head"])
    up_raw = np.zeros(3)
    up_raw[axis] = 1.0 if up_axis.endswith("+") else -1.0
    rest = Bvh(bvh.joints, bvh.frame_time, np.zeros((1, bvh.data.shape[1])))
    rest_pos, _, _ = forward_kinematics(rest, scale)
    rest_pos = rest_pos[0]
    heels = {
        s: heel_points(pos, rot, rest_pos, idx[f"ankle_{s}"], idx[f"toe_end_{s}"], up_raw, heel_back) for s in ("l", "r")
    }
    # al marco de la pista (z arriba)
    pos_z = pos @ r_up.T
    heel_l, heel_r = heels["l"] @ r_up.T, heels["r"] @ r_up.T
    # espejo: f = l × up, con l = cadera izquierda - derecha en horizontal
    l_vec = pos_z[:, idx["hip_l"]] - pos_z[:, idx["hip_r"]]
    l_vec[:, 2] = 0.0
    front = np.cross(l_vec, np.array([0.0, 0.0, 1.0]))
    frac = []
    for s in ("l", "r"):
        fwd = pos_z[:, idx[f"toe_end_{s}"]] - pos_z[:, idx[f"ankle_{s}"]]
        frac.append(float(np.mean(np.einsum("fi,fi->f", fwd[:, :2], front[:, :2]) > 0)))
    if min(frac) < MIRROR_MIN:
        raise ValueError(f"datos espejados (espejo): la punta está por delante del tobillo en {min(frac):.2f} < 0,9")
    det = float(np.linalg.det(r_up))
    return Take(
        name=name,
        frame_time=bvh.frame_time,
        names=[j.name for j in bvh.joints],
        pos=pos_z,
        idx=idx,
        heel_l=heel_l,
        heel_r=heel_r,
        info={
            "scale_m_per_unit": scale,
            "up_axis": up_axis,
            "det_up_rotation": det,
            "mirror_fraction": [round(x, 4) for x in frac],
            "max_pos_channel_dev_m": max_dev,
            "heel_back_m": heel_back,
            "frames": bvh.n_frames,
            "frame_time_s": bvh.frame_time,
        },
    )


def load_take(text: str, name: str = "", heel_back: float = 0.0) -> Take:
    return build_take(parse_bvh(text), name, heel_back)
