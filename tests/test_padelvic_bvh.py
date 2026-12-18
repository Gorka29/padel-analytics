"""T-039 SC3 a SC7: parser BVH, cinemática directa, unidades, ejes, mapa de articulaciones, espejo y talón."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bvh = _load("padelvic_bvh")


# --- rotaciones del test (independientes del parser) -------------------------------------------------------------
def rx(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# --- SC3: orden de Euler y cinemática directa -------------------------------------------------------------------
SC3 = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT RightUpLeg
  {
    OFFSET -0.1 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {
      OFFSET 0 -0.45 0
      CHANNELS 3 Yrotation Xrotation Zrotation
      End Site
      {
        OFFSET 0 -0.4 0
      }
    }
  }
}
MOTION
Frames: 3
Frame Time: 0.0166667
0.5 1.0 -0.2  0 0 0   0 0 0   0 0 0
0.5 1.0 -0.2  0 0 0   0 0 0   0 0 90
-0.3 0.7 0.1  5 0 0   0 30 40   10 20 0
"""

OFF_THIGH = np.array([-0.1, 0, 0])
OFF_KNEE = np.array([0, -0.45, 0])
OFF_END = np.array([0, -0.4, 0])


def chain(root_t, root_zxy, thigh_zxy, knee_yxz, thigh_order="zxy"):
    r0 = rz(root_zxy[0]) @ rx(root_zxy[1]) @ ry(root_zxy[2])
    z, x, y = thigh_zxy
    r1 = r0 @ (rz(z) @ rx(x) @ ry(y) if thigh_order == "zxy" else ry(y) @ rx(x) @ rz(z))
    p1 = root_t + r0 @ OFF_THIGH
    y2, x2, z2 = knee_yxz
    r2 = r1 @ ry(y2) @ rx(x2) @ rz(z2)
    p2 = p1 + r1 @ OFF_KNEE
    p3 = p2 + r2 @ OFF_END
    return np.array([root_t, p1, p2, p3])


def test_sc3_forward_kinematics_and_euler_order():
    b = bvh.parse_bvh(SC3)
    pos, _, _ = bvh.forward_kinematics(b)
    assert [j.name for j in b.joints] == ["Hips", "RightUpLeg", "RightLeg", "RightLeg_End"]
    exp = [
        chain(np.array([0.5, 1.0, -0.2]), (0, 0, 0), (0, 0, 0), (0, 0, 0)),
        chain(np.array([0.5, 1.0, -0.2]), (0, 0, 0), (0, 0, 0), (0, 0, 90)),
        chain(np.array([-0.3, 0.7, 0.1]), (5, 0, 0), (0, 30, 40), (10, 20, 0)),
    ]
    for f in range(3):
        assert np.abs(pos[f] - exp[f]).max() < 1e-9
    # el orden de Euler listado importa: con el orden invertido el muslo da otra posición
    swapped = chain(np.array([-0.3, 0.7, 0.1]), (5, 0, 0), (0, 30, 40), (10, 20, 0), thigh_order="yxz")
    assert np.abs(pos[2, 2] - swapped[2]).max() > 1e-2
    assert np.abs(pos[2, 3] - swapped[3]).max() > 1e-2


# --- esqueleto completo para SC4 a SC7 --------------------------------------------------------------------------
# Marco canónico: m, z arriba, frente +y, derecha +x (izquierda en -x).
def skeleton_text(
    frames=None,
    scale=1.0,
    target="z",
    leg_mul=1.0,
    mirrored=False,
    drop=(),
    dup_head=False,
    head_side=False,
    root_z=0.95,
):
    sx = -1.0 if mirrored else 1.0

    def conv(v):
        x, y, z = v
        if target == "z":
            out = (x, y, z)
        elif target == "y":  # y arriba: (x, z, -y), det +1
            out = (x, z, -y)
        elif target == "zneg":  # boca abajo: (x, -y, -z), det +1
            out = (x, -y, -z)
        else:
            raise ValueError(target)
        return tuple(scale * c for c in out)

    def fmt(v):
        return " ".join(repr(float(c)) for c in conv(v))

    order: list[str] = []
    lines = ["HIERARCHY"]

    def joint(name, off, depth, root=False):
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if root else 'JOINT'} {name}")
        lines.append(pad + "{")
        lines.append(f"{pad}  OFFSET {fmt(off)}")
        lines.append(
            f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            if root
            else f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation"
        )
        order.append(name)

    def end(off, depth):
        pad = "  " * depth
        lines.extend([f"{pad}End Site", pad + "{", f"{pad}  OFFSET {fmt(off)}", pad + "}"])

    def close(depth):
        lines.append("  " * depth + "}")

    joint("Hips", (0, 0, 0), 0, root=True)
    joint("Spine", (0, 0, 0.25), 1)
    joint("Head", (0.4, 0.4, 0) if head_side else (0, 0, 0.5), 2)
    end((0, 0, 0.2), 3)
    close(2)
    if dup_head:
        joint("Head", (0, 0.1, 0.4), 2)
        end((0, 0, 0.2), 3)
        close(2)
    close(1)
    for side, sgn in (("Right", sx), ("Left", -sx)):
        joint(f"{side}UpLeg", (0.09 * sgn, 0, 0), 1)
        joint(f"{side}Leg", (0, 0, -0.45 * leg_mul), 2)
        joint(f"{side}Foot", (0, 0, -0.40 * leg_mul), 3)
        if f"{side}Toe" not in drop:
            joint(f"{side}Toe", (0, 0.12, -0.07), 4)
            end((0, 0.06, -0.01), 5)
            close(4)
        close(3)
        close(2)
        close(1)
    close(0)
    frames = frames or [{}]
    lines += ["MOTION", f"Frames: {len(frames)}", "Frame Time: 0.0166667"]
    for fr in frames:
        row = [*conv(fr.get("root", (0, 0, root_z))), 0.0, 0.0, 0.0]
        # canales de posición de la raíz (X Y Z) ya convertidos; las rotaciones de la raíz van a cero
        for name in order[1:]:
            row += list(fr.get(name, (0.0, 0.0, 0.0)))
        lines.append(" ".join(repr(float(c)) for c in row))
    return "\n".join(lines) + "\n"


def test_sc4_units_axes_and_rotation_det():
    cm_y = bvh.load_take(skeleton_text(scale=100.0, target="y"))
    m_z = bvh.load_take(skeleton_text(scale=1.0, target="z"))
    flipped = bvh.load_take(skeleton_text(scale=1.0, target="zneg"))
    assert cm_y.info["scale_m_per_unit"] == 0.01 and m_z.info["scale_m_per_unit"] == 1.0
    assert cm_y.info["up_axis"] == "y+" and m_z.info["up_axis"] == "z+" and flipped.info["up_axis"] == "z-"
    for t in (cm_y, m_z, flipped):
        assert abs(t.info["det_up_rotation"] - 1.0) < 1e-12
    names = m_z.names
    assert names == cm_y.names
    # alturas idénticas tras normalizar y las esperadas del esqueleto canónico (tobillo a 0,95 - 0,85 = 0,10)
    assert np.abs(cm_y.pos[..., 2] - m_z.pos[..., 2]).max() < 1e-9
    assert np.abs(flipped.pos[..., 2] - m_z.pos[..., 2]).max() < 1e-9
    assert abs(m_z.ankle("r")[0, 2] - 0.10) < 1e-9
    assert abs(cm_y.ankle("l")[0, 2] - 0.10) < 1e-9


def test_sc4_leg_of_3_m_is_an_error():
    with pytest.raises(ValueError, match="unidades no reconocidas"):
        bvh.load_take(skeleton_text(leg_mul=3.0 / 0.85))


def test_sc4_hips_to_head_not_vertical_is_an_error():
    with pytest.raises(ValueError, match="vertical no reconocida"):
        bvh.load_take(skeleton_text(head_side=True))


# --- SC5: canales de posición en un JOINT -----------------------------------------------------------------------
def pos_channel_bvh(first_row):
    return f"""HIERARCHY
ROOT Hips
{{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Arm
  {{
    OFFSET 0.1 0 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    End Site
    {{
      OFFSET 0 0 0.5
    }}
  }}
}}
MOTION
Frames: 2
Frame Time: 0.0166667
{first_row}
0 0 0  0 0 0  0.1 0 0.3  0 0 0
"""


def test_sc5_position_channels_equal_offset_are_used():
    b = bvh.parse_bvh(pos_channel_bvh("0 0 0  0 0 0  0.1 0 0  0 0 0"))
    pos, _, dev = bvh.forward_kinematics(b)
    assert dev < 1e-12
    assert np.abs(pos[0, 1] - [0.1, 0, 0]).max() < 1e-12
    # en el fotograma 2 el canal (0,1, 0, 0,3) manda sobre el OFFSET
    assert np.abs(pos[1, 1] - [0.1, 0, 0.3]).max() < 1e-12
    assert np.abs(pos[1, 2] - [0.1, 0, 0.8]).max() < 1e-12


def test_sc5_position_channels_5_cm_from_offset_is_an_error():
    b = bvh.parse_bvh(pos_channel_bvh("0 0 0  0 0 0  0.15 0 0  0 0 0"))
    with pytest.raises(ValueError, match="convención de canales de posición no reconocida"):
        bvh.forward_kinematics(b)


# --- SC6: mapa de articulaciones y espejo ------------------------------------------------------------------------
def test_sc6_missing_left_toe_names_the_joint():
    with pytest.raises(ValueError, match="LeftToe"):
        bvh.load_take(skeleton_text(drop=("LeftToe",)))


def test_sc6_two_heads_name_the_joint():
    with pytest.raises(ValueError, match="Head"):
        bvh.load_take(skeleton_text(dup_head=True))


def test_sc6_mirrored_skeleton_is_an_error():
    with pytest.raises(ValueError, match="espejo"):
        bvh.load_take(skeleton_text(mirrored=True))


def test_sc6_correct_map():
    t = bvh.load_take(skeleton_text())
    assert {k: t.names[v] for k, v in t.idx.items()} == {
        "ankle_l": "LeftFoot",
        "ankle_r": "RightFoot",
        "toe_l": "LeftToe",
        "toe_r": "RightToe",
        "toe_end_l": "LeftToe_End",
        "toe_end_r": "RightToe_End",
        "hip_l": "LeftUpLeg",
        "hip_r": "RightUpLeg",
        "head": "Head",
    }
    assert t.info["mirror_fraction"] == [1.0, 1.0]


# --- SC7: talón rígido ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("hb", [0.0, 0.05])
def test_sc7_rigid_heel(hb):
    frames = [{}, {"RightFoot": (0.0, -30.0, 0.0)}]  # canales: Zrotation Xrotation Yrotation
    t = bvh.load_take(skeleton_text(frames=frames), heel_back=hb)
    end_z = t.pos[0, t.idx["toe_end_r"], 2]
    # en reposo: a la altura del End Site de la punta y `heel_back` por detrás del tobillo (frente = +y)
    rest = t.heel_r[0] - t.ankle("r")[0]
    assert abs(t.heel_r[0, 2] - end_z) < 1e-9
    assert np.abs(rest - [0.0, -hb, -0.08]).max() < 1e-9
    # con el pie girado 30° de punta hacia abajo el talón sube según R_glob del pie (fórmula del test)
    exp = t.ankle("r")[1] + rx(-30) @ np.array([0.0, -hb, -0.08])
    assert np.abs(t.heel_r[1] - exp).max() < 1e-9
    assert t.heel_r[1, 2] - end_z > 0.01 + 0.5 * hb - 1e-9  # rotación hacia abajo de la punta: el talón sube
    # el otro pie no se mueve
    assert np.abs(t.heel_l[1] - t.heel_l[0]).max() < 1e-12
    # la punta baja: el End Site derecho está por debajo que en reposo
    assert t.pos[1, t.idx["toe_end_r"], 2] < end_z
