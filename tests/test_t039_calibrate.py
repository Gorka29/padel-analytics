"""T-039 SC10 a SC15: altura del tobillo, radio de apoyo y error del pie con mocap sintético y PT100 sintético.

Sin red ni datos reales: el mocap son arrays (o un BVH escrito en `tmp_path`) y el clip de PT100 se construye con
`padel.sim`. La GT de los dos es exacta.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from padel.bench import pt100
from padel.bench.tracking import block_ids
from padel.court import ANKLE_HEIGHT, CourtCalibration
from padel.sim import Camera, player_bbox, player_keypoints

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pb = _load("padelvic_bvh")
tc = _load("t039_calibrate")

NAMES = [
    "Hips", "Head", "LeftFoot", "RightFoot", "LeftToe", "RightToe", "LeftToe_End", "RightToe_End",
    "LeftUpLeg", "RightUpLeg",
]  # fmt: skip
IDX = {
    "ankle_l": 2, "ankle_r": 3, "toe_l": 4, "toe_r": 5, "toe_end_l": 6, "toe_end_r": 7,
    "hip_l": 8, "hip_r": 9, "head": 1,
}  # fmt: skip


def standing_take(n=600, ankle=0.08, floor=0.5, dt=1 / 30, heel_back=0.0, tip=0.15, shift=None):
    """Jugador quieto, frente +y, derecha +x, suelo en z = `floor` (no 0): tobillos `ankle` sobre el suelo, la
    punta `tip` m por delante del tobillo (a ras de suelo) y el talón rígido bajo el tobillo (`heel_back` detrás)."""
    p = np.zeros((10, 3))
    p[0] = (0, 0, floor + 0.95)
    p[1] = (0, 0, floor + 1.65)
    for k, sx in (("l", -1.0), ("r", 1.0)):
        x = 0.1 * sx
        p[IDX[f"ankle_{k}"]] = (x, 0, floor + ankle)
        p[IDX[f"toe_{k}"]] = (x, 0.10, floor)
        p[IDX[f"toe_end_{k}"]] = (x, tip, floor)
        p[IDX[f"hip_{k}"]] = (0.09 * sx, 0, floor + 0.95)
    pos = np.tile(p, (n, 1, 1))
    if shift is not None:
        pos = pos + shift[:, None, :]
    heel_l = pos[:, IDX["ankle_l"]] + np.array([0.0, -heel_back, -ankle])
    heel_r = pos[:, IDX["ankle_r"]] + np.array([0.0, -heel_back, -ankle])
    return pb.Take("synthetic", dt, list(NAMES), pos, dict(IDX), heel_l, heel_r, {})


def floor_and_points(take, block_frames=100):
    low = tc.lowest_foot_z(take)
    blocks = block_ids(np.arange(take.n_frames), size=block_frames)
    floor_f, floors = tc.floor_per_block(low, blocks)
    pts, kinds = take.all_points()
    pts = pts.copy()
    pts[..., 2] -= floor_f[:, None]
    return floor_f, floors, pts, kinds


def setup(name):
    cam = tc.make_camera(name)
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    return tc.CamSetup(cam, calib, calib.camera())


# --- SC10: suelo, altura y radio ------------------------------------------------------------------------------------
def test_sc10_floor_height_and_radius():
    take = standing_take()
    floor_f, floors, pts, kinds = floor_and_points(take)
    assert np.abs(floors - 0.5).max() < 1e-6
    h = tc.ankle_heights(take, floor_f)
    assert abs(float(np.median(h)) - 0.08) < 1e-6
    m = tc.mid_ankle_xy(take)
    front = tc.front_angles(take)
    cam = Camera.default()
    ank = (take.idx["ankle_l"], take.idx["ankle_r"])
    near = tc.place_trajectory(pts, m, front, "near")
    far = tc.place_trajectory(pts, m, front, "far")
    r_n, p_n = tc.support_radius(near.pts, near.gt, cam)
    r_f, p_f = tc.support_radius(far.pts, far.gt, cam)
    assert np.abs(r_n).max() < 1e-6  # cerca: la base la fija el talón, bajo el tobillo
    assert np.abs(r_f - 0.15).max() < 1e-6  # lejos: la punta, 0,15 m hacia la cámara
    names = take.names + ["heel_l", "heel_r"]
    assert {names[i] for i in p_f} <= {"LeftToe_End", "RightToe_End"}
    assert {names[i] for i in p_n} <= {"heel_l", "heel_r"}
    assert kinds[take.idx["toe_end_l"]] == "toe" and kinds[-1] == "heel"
    assert ank == (2, 3)


# --- SC11: error del pie por brazo -----------------------------------------------------------------------------------
def arm_errors(take, cam_name, ankle=0.08, noise=None):
    _, _, pts, _ = floor_and_points(take)
    m, front =tc.mid_ankle_xy(take), tc.front_angles(take)
    out = {}
    s = setup(cam_name)
    for where in ("near", "far"):
        pl = tc.place_trajectory(pts, m, front, where)
        assert pl.inside.all()
        out[where] = tc.foot_errors(pl.pts, pl.gt, (take.idx["ankle_l"], take.idx["ankle_r"]), s)
    return out


@pytest.mark.parametrize("cam_name", ["default", "corner"])
def test_sc11_arms_with_exact_ankle_height(cam_name):
    take = standing_take(n=20)
    e = arm_errors(take, cam_name)
    for where in ("near", "far"):
        assert np.nanmax(e[where]["off"]) < 1e-3  # tobillo real = ANKLE_HEIGHT: exacto
    assert np.nanmedian(e["far"]["naive"]) > 0.1  # los tobillos llevados al suelo: ~0,1+ m en el fondo lejano
    assert all(np.isfinite(e["near"][a]).all() for a in tc.ARMS)


@pytest.mark.parametrize("cam_name", ["default", "corner"])
def test_sc11_higher_ankle_the_fusion_helps(cam_name):
    take = standing_take(n=20, ankle=0.11)
    e = arm_errors(take, cam_name)
    off = np.concatenate([e["near"]["off"], e["far"]["off"]])
    on = np.concatenate([e["near"]["on"], e["far"]["on"]])
    assert np.median(off) > 0.02
    assert np.median(on) < np.median(off)


def test_sc11_none_is_counted_never_zero():
    # un jugador cuyos pies caen bajo el borde de la imagen: la base del bbox recortada -> None (NaN), nunca 0
    take = standing_take(n=5)
    _, _, pts, _ = floor_and_points(take)
    pl =tc.place_trajectory(pts, tc.mid_ankle_xy(take), tc.front_angles(take), "near")
    pts2 = pl.pts.copy()
    pts2[..., 1] -= 7.0  # y = -2 m: pies bajo el borde inferior de la imagen
    gt2 = pl.gt - np.array([0.0, 7.0])
    e = tc.foot_errors(pts2, gt2, (2, 3), setup("default"))
    assert np.isnan(e["off"]).all() and np.isnan(e["on"]).all() and np.isnan(e["base"]).all()


# --- SC12: colocación ------------------------------------------------------------------------------------------------
def test_sc12_placement_front_and_extent():
    n = 400
    t = np.linspace(0, 8 * math.pi, n)
    phi = math.radians(37.0) + math.radians(20.0) * np.sin(t)
    c = np.stack([2.0 + 0.0 * t, np.linspace(-3.0, 30.0, n)], axis=1)  # sale de la pista por los dos lados en y
    hips = np.zeros((n, 3, 3))
    for i in range(n):
        d = 0.09 * np.array([-math.sin(phi[i]), math.cos(phi[i])])
        hips[i, 0, :2] = c[i] + d  # cadera izquierda
        hips[i, 1, :2] = c[i] - d  # derecha
        hips[i, 2, :2] = c[i]
    take_front = np.array([math.atan2(math.sin(a), math.cos(a)) for a in phi])
    for where, target in (("near", math.pi / 2), ("far", -math.pi / 2)):
        pl = tc.place_trajectory(hips, c, take_front, where)
        lv = pl.pts[:, 0, :2] - pl.pts[:, 1, :2]
        f = np.stack([lv[:, 1], -lv[:, 0]], axis=1)  # f = l × up
        ang = np.arctan2(f[:, 1], f[:, 0])
        mean = math.atan2(np.sin(ang).sum(), np.cos(ang).sum())
        assert abs(math.remainder(mean - target, 2 * math.pi)) < 1e-9
        # la GT fuera de [0,10] x [0,20] se excluye y se cuenta
        expect = (pl.gt[:, 0] >= 0) & (pl.gt[:, 0] <= 10) & (pl.gt[:, 1] >= 0) & (pl.gt[:, 1] <= 20)
        assert (pl.inside == expect).all() and 0 < pl.inside.sum() < n
        assert pl.n_excluded == n - int(pl.inside.sum())
        mid = np.median(pl.gt, axis=0)
        assert np.abs(mid - (5.0, 5.0 if where == "near" else 15.0)).max() < 1e-9


# --- SC13: PT100 sintético --------------------------------------------------------------------------------------------
T_PT = np.array([[1.0, 0, 0], [0, -1.0, 20.0], [0, 0, 1.0]])


def synthetic_clip(name="Synth", from_keypoints=False, outside=True):
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    h_pt = T_PT @ calib.H_img2court  # to_ours = T·H_pt  (T es su propia inversa)
    spots = [(3.0, 4.0), (5.0, 8.0), (7.0, 12.0), (4.0, 16.0), (6.0, 18.0), (2.5, 6.5), (8.0, 14.0)]
    frames = {}
    for f, xy in enumerate(spots):
        kps = np.array(player_keypoints(cam, xy), float)
        kps[:, 2] = (kps[:, 2] > 0).astype(float)
        if from_keypoints:
            vis = kps[:, 2] > 0
            bbox = np.array([kps[vis, 0].min(), kps[vis, 1].min(), kps[vis, 0].max(), kps[vis, 1].max()])
        else:
            bbox = np.array(player_bbox(cam, xy), float)
        ank = calib.to_court(kps[15:17, :2]).mean(axis=0)  # la GT de PT100: media de los tobillos al suelo
        loc = pt100.to_pt(ank, 20.0)
        frames[f] = [pt100.Player(100 + f, loc, bbox, kps)]
    if outside:  # una anotación con la GT fuera de `extent` (x < 0 en la convención de PT100)
        pl = frames[0][0]
        frames[0].append(pt100.Player(900, np.array([-3.0, 5.0]), pl.bbox.copy(), pl.kps.copy()))
    clip = pt100.Pt100Clip(name, frames, 0, len(spots) - 1, h_pt, (0.0, 10.0, 0.0, 20.0), (cam.width, cam.height), {})
    return clip


def test_sc13_pt100_naive_is_the_gt_and_the_box_control():
    clip = synthetic_clip()
    calib = pt100.calibration(clip, 20.0)
    obs = tc.pt100_observations(clip, calib, 20.0)
    assert obs["n_annotations"] == 8 and obs["n_outside_extent"] == 1 and len(obs["dets"]) == 7
    s = tc.CamSetup(None, calib, calib.camera())
    pos = tc.arm_positions(obs["dets"], s)
    err = np.linalg.norm(pos["naive"] - obs["gt"], axis=1)
    assert np.nanmax(err) < 1e-6  # el brazo ingenuo ES la GT: circularidad de «GT a nivel de tobillo»
    assert np.isfinite(pos["off"]).all() and np.isfinite(pos["on"]).all()
    assert obs["box_from_keypoints_fraction"] == 0.0
    assert obs["n_two_ankles"] == 7


def test_sc13_box_from_keypoints_is_not_informative():
    clip = synthetic_clip(from_keypoints=True, outside=False)
    calib = pt100.calibration(clip, 20.0)
    obs = tc.pt100_observations(clip, calib, 20.0)
    assert obs["box_from_keypoints_fraction"] == 1.0
    cell = tc.pt100_cell(clip, 20.0, tc.CamSetup(None, calib, calib.camera()))
    assert cell["status"] == "no_informativa"


# --- SC14: veredicto -------------------------------------------------------------------------------------------------
def good(i=0):
    return {"status": "ok", "median_off": 0.05, "median_on": 0.04, "p95_off": 0.10, "p95_on": 0.09, "d_ci": [-0.012, -0.004]}


def table(**over):
    cells = {c: good() for c in tc.PRIMARY_CELLS}
    for k, v in over.items():
        cid = tc.PRIMARY_CELLS[int(k[1:])]
        if v is None:
            del cells[cid]
        else:
            cells[cid] = {**cells[cid], **v}
    return cells


def test_sc14_verdict():
    assert len(tc.PRIMARY_CELLS) == 6
    v = tc.fuse_foot_verdict(table())
    assert v["verdict"] == "encender_candidata" and v["failing"] == []
    ci_cross = tc.fuse_foot_verdict(table(c2={"d_ci": [-0.01, 0.002]}))
    assert ci_cross["verdict"] == "apagada" and ci_cross["failing"] == [tc.PRIMARY_CELLS[2]]
    p95_up = tc.fuse_foot_verdict(table(c4={"p95_on": 0.11}))
    assert p95_up["verdict"] == "apagada" and p95_up["failing"] == [tc.PRIMARY_CELLS[4]]
    tie = tc.fuse_foot_verdict(table(c5={"median_on": 0.05}))
    assert tie["verdict"] == "apagada" and tie["failing"] == [tc.PRIMARY_CELLS[5]]
    for bad in (
        {"c1": None},
        {"c1": {"d_ci": None}},
        {"c1": {"median_on": float("nan")}},
        {"c1": {"status": "no_informativa"}},
    ):
        v = tc.fuse_foot_verdict(table(**bad))
        assert v["verdict"] == "no_decidible", bad
        assert [u["cell"] for u in v["undecidable"]] == [tc.PRIMARY_CELLS[1]]
        assert v["undecidable"][0]["reason"]
    # un fallo comprobado manda sobre una celda no decidible: la fusión sigue apagada
    mixed = tc.fuse_foot_verdict(table(c0={"p95_on": 0.2}, c1={"d_ci": None}))
    assert mixed["verdict"] == "apagada" and mixed["failing"] == [tc.PRIMARY_CELLS[0]]
    assert len(mixed["undecidable"]) == 1


# --- SC15: determinismo de los dos subcomandos ------------------------------------------------------------------
def bvh_text(frames=360, still=False):
    def off(v):
        return " ".join(repr(float(c)) for c in v)

    lines = ["HIERARCHY", "ROOT Hips", "{", "  OFFSET 0 0 0",
             "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"]  # fmt: skip
    n_joints = 0

    def joint(name, o, d):
        nonlocal n_joints
        lines.extend([" " * d + f"JOINT {name}", " " * d + "{", " " * d + f"  OFFSET {off(o)}",
                      " " * d + "  CHANNELS 3 Zrotation Xrotation Yrotation"])  # fmt: skip
        n_joints += 1

    def end(o, d):
        lines.extend([" " * d + "End Site", " " * d + "{", " " * d + f"  OFFSET {off(o)}", " " * d + "}"])

    joint("Spine", (0, 0, 0.25), 2)
    joint("Head", (0, 0, 0.5), 4)
    end((0, 0, 0.2), 6)
    lines.extend(["    }", "  }"])
    for side, sx in (("Right", 1.0), ("Left", -1.0)):
        joint(f"{side}UpLeg", (0.09 * sx, 0, 0), 2)
        joint(f"{side}Leg", (0, 0, -0.45), 4)
        joint(f"{side}Foot", (0, 0, -0.40), 6)
        joint(f"{side}Toe", (0, 0.12, -0.07), 8)
        end((0, 0.06, -0.01), 10)
        lines.extend(["        }", "      }", "    }", "  }"])
    lines.append("}")
    lines.extend(["MOTION", f"Frames: {frames}", "Frame Time: 0.0333333"])
    rng = np.random.default_rng(3)
    for i in range(frames):
        if still:  # jugador quieto: tobillos 0,08 m sobre el suelo, punta 0,18 m por delante (verdad conocida)
            lines.append(" ".join(repr(float(x)) for x in [0.0, 0.0, 0.95] + [0.0] * (3 + 3 * n_joints)))
            continue
        root = [0.002 * i, 0.001 * i, 0.95 + 0.01 * math.sin(i / 7.0), 0.0, 0.0, 0.0]
        rest = list(rng.normal(0, 1.0, 3 * n_joints)) if i % 2 else [0.0] * (3 * n_joints)
        lines.append(" ".join(repr(float(x)) for x in root + rest))
    return "\n".join(lines) + "\n"


def test_sc15_mocap_subcommand_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "BLOCK_S", 1.0)
    monkeypatch.setattr(tc, "MIN_BLOCK_S", 0.5)
    monkeypatch.setattr(tc, "N_BOOT", 40)
    bvh = tmp_path / "in" / "padel_x.bvh"
    bvh.parent.mkdir()
    bvh.write_text(bvh_text())
    outs = []
    for i in range(2):
        out = tmp_path / f"m{i}.json"
        rc = tc.main(["mocap", "--mocap", str(bvh), "--out", str(out), "--cams", "default", "--noise-px", "0",
                      "--workers", "1"])  # fmt: skip
        assert rc == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    data = json.loads(outs[0])
    assert data["ankle_height"]["median"] is not None
    cell = data["cells"]["default:0px"]
    assert cell["status"] == "ok" and cell["d_ci"] is not None and cell["n_blocks"] >= tc.MIN_BLOCKS
    assert data["ankle_height"]["ci95"] is not None
    assert str(tmp_path) not in outs[0].decode()  # sin rutas


def write_labels(clip, data: Path):
    lab = data / "labels"
    lab.mkdir(parents=True)
    hom, images, anns = [], [], []
    for f, players in clip.frames.items():
        hom.append({"image_id": f, "H": clip.H_pt.tolist(), "extent": list(clip.extent),
                    "location_m": {str(p.ann_id): p.loc.tolist() for p in players}})  # fmt: skip
        images.append({"id": f, "width": clip.image_size[0], "height": clip.image_size[1],
                       "file_name": f"frame_{f:06d}.jpg"})  # fmt: skip
        for p in players:
            x1, y1, x2, y2 = p.bbox
            anns.append({"id": p.ann_id, "image_id": f, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "keypoints": p.kps.reshape(-1).tolist()})  # fmt: skip
    (lab / f"{clip.name}_homography.json").write_text(json.dumps({"homography": hom}))
    (lab / f"{clip.name}_pose.json").write_text(json.dumps({"images": images, "annotations": anns}))


def test_sc15_pt100_subcommand_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "BLOCK_S", 0.1)
    monkeypatch.setattr(tc, "MIN_BLOCK_S", 0.1)
    monkeypatch.setattr(tc, "MIN_BLOCKS", 2)
    monkeypatch.setattr(tc, "N_BOOT", 40)
    clip = synthetic_clip("SynthA")
    write_labels(clip, tmp_path / "pt100")
    dj = tmp_path / "datasets.json"
    dj.write_text(json.dumps({"datasets": [{"id": "padeltracker100",
                                            "audit_t234": {"clips": {"SynthA": {"b": [0.0, 19.5]}}}}]}))  # fmt: skip
    outs = []
    for i in range(2):
        out = tmp_path / f"p{i}.json"
        rc = tc.main(["pt100", "--data", str(tmp_path / "pt100"), "--datasets-json", str(dj), "--clips", "SynthA",
                      "--out", str(out), "--workers", "1"])  # fmt: skip
        assert rc == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    data = json.loads(outs[0])
    assert set(data["cells"]) == {"pt100:SynthA:b20", "pt100:SynthA:best"}
    cell = data["cells"]["pt100:SynthA:b20"]
    assert cell["warning"].startswith("GT a nivel de tobillo")
    assert cell["counts"]["n_outside_extent"] == 1
    assert data["b_y"]["SynthA"]["best"] == 19.5
    assert str(tmp_path) not in outs[0].decode()


def test_default_ankle_height_constant_is_unchanged():
    # T-039 no cambia ANKLE_HEIGHT (la medida va al diario y a un comentario): ver docs/designs/T-039.md, punto 2
    assert ANKLE_HEIGHT == 0.08


# --- Ronda de revisión: punta a punta con verdad conocida, ramas de `plan_blocks`, suelo alternativo y control de la fusión
def test_e2e_bvh_on_disk_known_truth(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "BLOCK_S", 1.0)
    monkeypatch.setattr(tc, "MIN_BLOCK_S", 0.5)
    monkeypatch.setattr(tc, "N_BOOT", 40)
    bvh = tmp_path / "in" / "still.bvh"
    bvh.parent.mkdir()
    bvh.write_text(bvh_text(360, still=True))
    out = tmp_path / "m.json"
    rc = tc.main(["mocap", "--mocap", str(bvh), "--out", str(out), "--cams", "default", "--noise-px", "0", "--workers", "1"])
    assert rc == 0
    d = json.loads(out.read_text())
    assert abs(d["ankle_height"]["median"] - 0.08) < 1e-3
    assert d["ankle_height"]["ci95"] is not None
    r = d["support_radius"]["default"]["median_by_placement"]
    assert abs(r["near"]) < 1e-3 and abs(r["far"] - 0.18) < 1e-3  # cerca: talón; lejos: punta a 0,18 m
    # suelo alternativo: con el pie plano coincide con el principal
    assert abs(d["alt_floor"]["ankle_height_all_frames"]["median"] - 0.08) < 1e-3
    cell = d["cells"]["default:0px"]
    assert cell["fusion_cap"]["fraction_at_cap"] is not None and cell["control_const_0095"]["n"] > 0


def _obs(n, dt):
    return tc.Obs(np.zeros(n, dtype=np.int64), np.arange(n), [n], [dt])


def test_plan_blocks_guard_lengthens_block():
    n, dt = 20_000, 0.1
    series = [(np.sin(2 * np.pi * np.arange(n) * dt / 100.0), dt)]  # periodo 100 s: τ₀ ≈ 23 s
    plan = tc.plan_blocks(_obs(n, dt), series, np.ones(n, bool))
    assert 20 < plan["tau0_s"] < 27 and plan["L_s"] == tc._ceil_to(2 * plan["tau0_s"], 5.0) > 30
    assert plan["n_blocks"] >= tc.MIN_BLOCKS


def test_plan_blocks_lowers_l_until_ten_blocks():
    n, dt = 2000, 0.1  # 200 s: con 30 s sólo 6 bloques
    x = np.random.default_rng(0).normal(size=n)
    plan = tc.plan_blocks(_obs(n, dt), [(x, dt)], np.ones(n, bool))
    assert plan["L_s"] == 20.0 and plan["n_blocks"] == 10


def test_plan_blocks_without_enough_blocks_gives_none_and_no_ci():
    n, dt = 400, 0.1  # 40 s: ni con 5 s hay 10 bloques
    x = np.random.default_rng(1).normal(size=n)
    obs = _obs(n, dt)
    plan = tc.plan_blocks(obs, [(x, dt)], np.ones(n, bool))
    assert plan["L_s"] is None and plan["n_blocks"] == 8
    v = tc.value_summary(x, obs, [(x, dt)])
    assert v["ci95"] is None and v["median"] is not None


def test_alt_floor_uses_quiet_frames_and_falls_back():
    low = np.concatenate([np.full(100, 0.02), np.full(100, 0.0)])  # bloque 0: pie plano a 2 cm; bloque 1: sin quietos
    blocks = np.repeat([0, 1], 100)
    quiet = np.concatenate([np.ones(100, bool), np.zeros(100, bool)])
    fb = np.full(200, -0.01)
    alt, n_fb = tc.floor_alt_per_block(low, quiet, blocks, fb)
    assert np.allclose(alt[:100], 0.02) and np.allclose(alt[100:], -0.01) and n_fb == 1


def test_fusion_cap_height_and_constant_arm():
    assert abs(tc.FUSION_CAP_HEIGHT - 0.095) < 1e-12
    take = standing_take(n=10, ankle=0.095)
    _, _, pts, _ = floor_and_points(take)
    pl = tc.place_trajectory(pts, tc.mid_ankle_xy(take), tc.front_angles(take), "near")
    e = tc.foot_errors(pl.pts, pl.gt, (2, 3), setup("default"), want_zb=True)
    assert np.nanmax(e["const"]) < 1e-3  # los tobillos reales a 0,095 m: el brazo constante es exacto
    assert np.isfinite(e["zb"]).all() and "zb_err" in e
