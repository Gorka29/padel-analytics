"""T-234: auditoría de PT100 (convención de `location_m`, conteos, recorte, versiones). Sin red ni datos reales."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # los dataclasses con anotaciones perezosas lo necesitan
    spec.loader.exec_module(mod)
    return mod


fetch = _load("pt100_fetch")


# --- SC11: SHA-256 de labels.zip distinto -> código 3 y el fichero no queda -----------------------------------------


def _datasets_json(tmp_path, sha):
    p = tmp_path / "datasets.json"
    p.write_text(
        json.dumps(
            {"datasets": [{"id": "padeltracker100", "files": [{"name": "labels.zip", "sha256": sha}]}]}
        )
    )
    return p


def _fake_api(monkeypatch, payload: bytes):
    rec = {
        "id": 17020011,
        "files": [
            {
                "key": "labels.zip",
                "size": len(payload),
                "checksum": "md5:" + hashlib.md5(payload).hexdigest(),
                "links": {"self": "https://zenodo.org/api/records/17020011/files/labels.zip/content"},
            }
        ],
    }
    monkeypatch.setattr(fetch, "get_json", lambda url: json.dumps(rec).encode())
    monkeypatch.setattr(fetch, "download", lambda url, dest: dest.write_bytes(payload))


def test_sc11_sha_distinto_codigo_3_y_borra(tmp_path, monkeypatch):
    _fake_api(monkeypatch, b"contenido-cambiado")
    out = tmp_path / "pt100"
    code = fetch.run(out, _datasets_json(tmp_path, "0" * 64))
    assert code == 3
    assert not (out / "labels.zip").exists()
    assert not (out / "fetch.json").exists()


def test_sc11_sha_correcto_codigo_0_y_registra(tmp_path, monkeypatch):
    payload = b"labels-ok"
    _fake_api(monkeypatch, payload)
    out = tmp_path / "pt100"
    code = fetch.run(out, _datasets_json(tmp_path, hashlib.sha256(payload).hexdigest()))
    assert code == 0
    rep = json.loads((out / "fetch.json").read_text())
    assert rep["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert rep["files"][0]["md5_ok"] is True
    assert (out / "zenodo" / "17020011.json").exists() and (out / "zenodo" / "14653706.json").exists()


def test_sin_red_codigo_4(tmp_path, monkeypatch):
    def boom(url):
        raise fetch.NoNetwork("x")

    monkeypatch.setattr(fetch, "get_json", boom)
    assert fetch.run(tmp_path / "o", _datasets_json(tmp_path, "0" * 64)) == 4


def test_solo_zenodo_https():
    import pytest

    with pytest.raises(fetch.NoNetwork):
        fetch._check_url("https://evil.example/x")
    with pytest.raises(fetch.NoNetwork):
        fetch._check_url("http://zenodo.org/x")
    fetch._check_url("https://zenodo.org/api/records/1")


# ====================================================================================================================
# Auditoría: datos sintéticos con la «cámara TV» de padel.sim
# ====================================================================================================================

import functools
import zipfile

import numpy as np
import pytest

from padel.court import REFERENCE_POINTS, fit_homography
from padel.sim import Camera

audit = _load("pt100_audit")

N_FRAMES = 500
FOCAL = 2200.0


def _camera(yaw_deg, zoom, far_side=False):
    C = np.array([5.0, 35.5 if far_side else -15.5, 7.6])
    f = np.array([5.0, 10.0, 0.0]) - C
    f /= np.linalg.norm(f)
    a = np.radians(yaw_deg)
    f = np.array([np.cos(a) * f[0] - np.sin(a) * f[1], np.sin(a) * f[0] + np.cos(a) * f[1], f[2]])
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    K = np.array([[FOCAL * zoom, 0, 960.0], [0, FOCAL * zoom, 540.0], [0, 0, 1]])
    return Camera(K=K, R=np.vstack([right, down, f]), C=C, width=1920, height=1080)


@functools.cache
def _scene(n=N_FRAMES, seed=7, flipped_from=None, flipped_n=0):
    """Por fotograma: H_ours imagen→pista, píxeles de los jugadores y posiciones verdaderas (nuestra convención).
    `flipped_from/flipped_n`: tramo de fotogramas grabado desde el otro lado de la pista (corte de cámara)."""
    rng = np.random.default_rng(seed)
    ref_xy = np.array(list(REFERENCE_POINTS.values()), float)
    Hs, pxs, pos = [], [], []
    for i in range(n):
        far = flipped_from is not None and flipped_from <= i < flipped_from + flipped_n
        cam = _camera(rng.uniform(-3, 3), rng.uniform(0.95, 1.05), far_side=far)
        img = cam.project(np.c_[ref_xy, np.zeros(len(ref_xy))])
        assert np.all((img[:, 0] > 0) & (img[:, 0] < 1920) & (img[:, 1] > 0) & (img[:, 1] < 1080))
        Hs.append(fit_homography(img, ref_xy))
        p = np.vstack(
            [
                np.c_[rng.uniform(0.5, 9.5, 2), rng.uniform(0.5, 9.0, 2)],
                np.c_[rng.uniform(0.5, 9.5, 2), rng.uniform(11.0, 19.5, 2)],
            ]
        )
        pos.append(p)
        pxs.append(cam.project(np.c_[p, np.zeros(4)]))
    return np.array(Hs), np.array(pxs), np.array(pos)


def _signed_perms():
    out = []
    for swap in (False, True):
        for sx in (1, -1):
            for sy in (1, -1):
                out.append(np.array([[0, sx], [sy, 0]] if swap else [[sx, 0], [0, sy]], float))
    return out


def _T(M, origin, scale=1.0):
    """p_pt = scale·M·p_ours + t. `corner`: la pista ocupa el primer cuadrante; `center`: centrada en 0."""
    if origin == "center":
        t = -scale * M @ np.array([5.0, 10.0])
    else:
        corners = scale * np.array([[0, 0], [10, 0], [0, 20], [10, 20]]) @ M.T
        t = -corners.min(axis=0)
    return scale * M, t


def _entries(scene, M, t, direction="image_to_court", extent=None, with_px=True):
    """Lista JSON como la de `*_homography.json`: cada image_id aparece dos veces (como en los datos reales)."""
    Hs, pxs, pos = scene
    T3 = np.eye(3)
    T3[:2, :2], T3[:2, 2] = M, t
    out = []
    for i in range(len(Hs)):
        Hpt = T3 @ Hs[i]
        Hf = Hpt if direction == "image_to_court" else np.linalg.inv(Hpt)
        loc = pos[i] @ M.T + t
        ext = extent(i) if callable(extent) else extent
        e = {
            "H": Hf.tolist(),
            "extent": [float(v) for v in ext] if ext is not None else [0.0, 10.0, 0.0, 20.0],
            "file_name": f"frame_{i + 1:06d}.PNG",
            "image_id": i + 2,
            "location_m": {str(k + 1): loc[k].tolist() for k in range(4)},
        }
        if with_px:
            e["location_px_raw"] = {str(k + 1): pxs[i][k].tolist() for k in range(4)}
        out += [e, e]
    return out


def _run(entries):
    frames, stats = audit.parse_homography(entries)
    return frames, audit.audit_positions(frames, stats)


@pytest.mark.parametrize("origin", ["corner", "center"])
@pytest.mark.parametrize("k", range(8))
def test_sc1_ejes_y_origen_exactos(k, origin):
    M, t = _T(_signed_perms()[k], origin)
    _, res = _run(_entries(_scene(), M, t))
    assert res["direction"]["direction"] == "image_to_court"
    assert np.array_equal(np.array(res["A"]), M.T)  # A = M^-1
    b_true = -M.T @ t
    assert res["b"] == [float(b_true[0]), float(b_true[1])]
    assert res["canonical_origin"] is True
    assert res["axes"]["agreement"] == 1.0
    assert res["inside_court"]["fraction_inside"] == 1.0


@pytest.mark.parametrize("k,origin", [(0, "corner"), (3, "center"), (5, "corner"), (6, "center")])
def test_sc2_h_guardada_pista_a_imagen(k, origin):
    M, t = _T(_signed_perms()[k], origin)
    _, res = _run(_entries(_scene(), M, t, direction="court_to_image"))
    assert res["direction"]["direction"] == "court_to_image"
    assert np.array_equal(np.array(res["A"]), M.T)
    assert res["b"] == [float(v) for v in -M.T @ t]


def test_sc2_sin_dispersion_no_se_confunden_los_sentidos():
    """Aplicar H (píxel→metros) a metros da valores diminutos que pueden «caer» en la imagen sin significar nada
    (así ocurre con los datos reales): el sentido exige además dispersión por la imagen."""
    M, t = _T(_signed_perms()[0], "corner")
    frames, _ = audit.parse_homography(_entries(_scene(), M, t))
    d = audit.h_direction(frames)
    assert min(d["tried"][0]["spread_H"]) < audit.MIN_SPREAD
    assert min(d["tried"][0]["spread_Hinv"]) >= audit.MIN_SPREAD
    assert d["direction"] == "image_to_court"


def test_confirmaciones_px_raw_y_tobillos():
    M, t = _T(_signed_perms()[2], "center")
    entries = _entries(_scene(), M, t)
    frames, _ = audit.parse_homography(entries)
    assert audit.px_raw_residual(frames, "image_to_court")["median_m"] < 1e-6
    pxs = _scene()[1]
    anns = []
    for i in range(len(pxs)):
        for k in range(4):
            kp = [0.0] * 51
            for a in (15, 16):
                kp[3 * a : 3 * a + 3] = [pxs[i][k][0] + (4 if a == 15 else -4), pxs[i][k][1], 2]
            anns.append({"image_id": i + 2, "keypoints": kp})
    r = audit.ankle_residual(frames, {"annotations": anns}, "image_to_court")
    assert r["n"] == 4 * N_FRAMES and r["median_m"] < 1e-6


def _noisy(scene, M, t, seed=3):
    """Ruido σ = 0,15 m y 3 % de posiciones fuera de pista (mitad por cada lateral)."""
    Hs, pxs, pos = scene
    rng = np.random.default_rng(seed)
    pos = pos.copy()
    flat = pos.reshape(-1, 2)
    out_idx = rng.choice(len(flat), size=int(0.03 * len(flat)), replace=False)
    for n, j in enumerate(out_idx):
        flat[j, 0] = rng.uniform(-1.5, -0.3) if n % 2 == 0 else rng.uniform(10.3, 11.5)
    noisy_pt = flat @ M.T + t + rng.normal(0, 0.15, flat.shape)
    return (Hs, pxs, pos), noisy_pt.reshape(pos.shape)


@pytest.mark.parametrize("k,origin", [(0, "corner"), (1, "center"), (4, "corner"), (7, "center")])
def test_sc3_ruido_y_posiciones_fuera_de_pista(k, origin):
    M, t = _T(_signed_perms()[k], origin)
    scene, noisy_pt = _noisy(_scene(), M, t)
    entries = _entries(scene, M, t)
    for n, e in enumerate(entries):  # location_m ruidosa (el duplicado comparte el mismo dict)
        e["location_m"] = {str(j + 1): noisy_pt[n // 2][j].tolist() for j in range(4)}
    _, res = _run(entries)
    assert np.array_equal(np.array(res["A"]), M.T)
    assert res["b"] == [float(v) for v in -M.T @ t]
    truth = (noisy_pt.reshape(-1, 2) - t) @ M  # T^-1 verdadera: p_ours = M^T (p_pt - t)
    assert res["inside_court"]["inside"] == int(audit.inside_mask(truth).sum())
    assert res["inside_court"]["n"] == 4 * N_FRAMES
    assert 0.9 < res["inside_court"]["fraction_inside"] < 0.99  # el 3 % fuera, más el ruido en los bordes


def test_sc4_origen_no_canonico():
    shift = np.array([2.3, -1.7])
    _, res = _run(_entries(_scene(), np.eye(2), shift))
    assert res["origin"]["label"] == "origen no canónico"
    assert res["canonical_origin"] is False
    assert np.allclose(res["b"], -shift, atol=0.3)


def test_sc5_corte_de_camara_con_eje_invertido():
    scene = _scene(N_FRAMES, 7, 100, 25)  # 25 de 500 fotogramas = 5 %
    M, t = _T(_signed_perms()[0], "corner")
    _, res = _run(_entries(scene, M, t))
    ax = res["axes"]
    assert abs(ax["agreement"] - 0.95) <= 0.01
    assert np.array_equal(np.array(ax["majority_matrix"]), M.T)
    assert ax["segments_total"] == 1
    assert ax["segments"] == [[102, 126, 25]]  # image_id = índice + 2


def test_sc6_escala_dudosa():
    M, t = _T(_signed_perms()[0], "corner", scale=0.5)
    _, res = _run(_entries(_scene(), M, t))
    assert res["scale"]["label"] == "escala dudosa"
    M1, t1 = _T(_signed_perms()[0], "corner")
    _, ok = _run(_entries(_scene(), M1, t1))
    assert ok["scale"]["ok"] is True and 7 <= ok["scale"]["width_m"] <= 11


@pytest.mark.parametrize("k,origin", [(0, "corner"), (3, "center"), (6, "corner")])
def test_sc7_extent_en_metros(k, origin):
    M, t = _T(_signed_perms()[k], origin)
    corners = np.array([[0.0, 10.0], [10.0, 17.0]]) @ M.T + t  # esquinas opuestas de la caja [0,10]x[10,17]
    ext = (corners[:, 0].min(), corners[:, 0].max(), corners[:, 1].min(), corners[:, 1].max())
    scene = _scene()
    _, res = _run(_entries(scene, M, t, extent=ext))
    pos = scene[2].reshape(-1, 2)
    expected = int(np.sum(~((pos[:, 1] >= 10) & (pos[:, 1] <= 17))))
    assert res["outside_extent"]["semantics"] == "metros"
    assert res["outside_extent"]["outside"] == expected
    assert 0 < expected < len(pos)


def test_sc7_extent_en_pixeles():
    M, t = _T(_signed_perms()[0], "corner")
    scene = _scene()
    Hs, _, pos = scene
    box = np.array([[0, 10], [10, 10], [0, 17], [10, 17]], float)
    exts, expected = [], 0
    for i in range(N_FRAMES):
        px = audit._apply(np.linalg.inv(Hs[i]), box)
        e = (px[:, 0].min(), px[:, 0].max(), px[:, 1].min(), px[:, 1].max())
        exts.append(e)
        ppx = audit._apply(np.linalg.inv(Hs[i]), pos[i])
        inside = (ppx[:, 0] >= e[0]) & (ppx[:, 0] <= e[1]) & (ppx[:, 1] >= e[2]) & (ppx[:, 1] <= e[3])
        expected += int((~inside).sum())
    _, res = _run(_entries(scene, M, t, extent=lambda i: exts[i]))
    assert res["outside_extent"]["semantics"] == "píxeles"
    assert res["outside_extent"]["outside"] == expected
    assert 0 < expected < 4 * N_FRAMES


def test_sc8_conteos_coco_y_causas():
    # 100 imágenes con índices 0-104 (5 huecos); 80 con 1 caja, 3 con 2 cajas, 17 sin caja
    gaps = {10, 20, 30, 40, 50}
    idxs = [i for i in range(105) if i not in gaps]
    images = [{"id": n + 1, "file_name": f"frame_{i:06d}.PNG"} for n, i in enumerate(idxs)]
    anns = []
    for n in range(83):
        for j in range(2 if n >= 80 else 1):
            anns.append({"id": len(anns), "image_id": n + 1, "category_id": 1, "bbox": [n, j, 5, 5], "area": 25})
    coco = {"images": images, "annotations": anns}
    rep = audit.count_report(coco, hom_indices=set(idxs), pose_indices=set(idxs), main_category=1)
    assert (rep["images"], rep["boxes"], rep["images_with_box"]) == (100, 86, 83)
    assert rep["boxes_per_image_hist"] == {"1": 80, "2": 3, "3+": 0}
    assert (rep["gaps"], rep["gaps_with_players_in_homography"], rep["gaps_with_players_in_pose"]) == (5, 0, 0)
    assert rep["duplicate_boxes"] == 0 and rep["zero_area_boxes"] == 0 and rep["boxes_other_category"] == 0
    ball = audit.explain_ball(rep, 83)
    assert ball["explained"] and "fotogramas con pelota" in ball["cause"]
    assert "3 imágenes con más de una caja" in ball["cause"]
    frames = audit.explain_frames(rep, 105)
    assert frames["explained"] and "sin jugador" in frames["cause"] and frames["gaps"] == 5
    assert audit.explain_ball(rep, 84)["cause"] == "sin explicar"
    # un hueco con jugadores en la pose no se explica por «sin jugador»
    rep2 = audit.count_report(coco, set(idxs), set(idxs) | {10}, 1)
    assert rep2["gaps_with_players_in_pose"] == 1
    assert not audit.explain_frames(rep2, 105)["explained"]


def test_sc8_duplicadas_area_cero_y_otra_categoria():
    images = [{"id": 1, "file_name": "frame_000000.PNG"}, {"id": 2, "file_name": "frame_000001.PNG"}]
    anns = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2], "area": 4},
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2], "area": 4},
        {"id": 3, "image_id": 2, "category_id": 2, "bbox": [1, 1, 0, 0], "area": 0},
    ]
    rep = audit.count_report({"images": images, "annotations": anns}, main_category=1)
    assert rep["duplicate_boxes"] == 1 and rep["zero_area_boxes"] == 1 and rep["boxes_other_category"] == 1
    assert rep["boxes_per_image_hist"] == {"1": 1, "2": 1, "3+": 0}


def _zip(path, files: dict):
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)


def test_sc9_marcas_de_recorte_sin_extraer_ni_citar(tmp_path):
    cut_line = "subprocess.run('ffmpeg -ss 00:12:34 -i in.mp4 out.mp4')"
    nb_line = '    "cap.set(cv2.CAP_PROP_POS_FRAMES, 12)\\n",'
    _zip(
        tmp_path / "scripts.zip",
        {
            "cut.py": "import subprocess\n# nada\n" + cut_line + "\n",
            "plain.py": "x = 1\nprint(x)\n",
            "nb.ipynb": '{\n "source": [\n' + nb_line + "\n ]\n}\n",
            "weights.bin": "ffmpeg -ss 00:00:01",  # no es texto de la lista: se ignora
        },
    )
    before = sorted(p.name for p in tmp_path.iterdir())
    members, texts = audit.read_text_members(tmp_path / "scripts.zip")
    res = audit.scan_cut_markers(texts)
    assert sorted(p.name for p in tmp_path.iterdir()) == before  # no se extrajo nada
    assert [(m["file"], m["line"]) for m in res["matches"]] == [("cut.py", 3), ("nb.ipynb", 3)]
    assert {"-ss", "ffmpeg", "timestamp"} <= set(res["matches"][0]["patterns"])
    assert res["matches"][1]["patterns"] == ["CAP_PROP_POS_FRAMES"]
    dumped = json.dumps(res)
    assert cut_line not in dumped and "00:12:34" not in dumped and "cap.set" not in dumped
    assert ("weights.bin", 19) in members


def test_sc9_licencia_dentro_del_zip():
    res = audit.scan_cut_markers([("LICENSE", "MIT License\nCopyright (c) X\n"), ("a.py", "x = 1\n")])
    assert [h["file"] for h in res["license_hints"]] == ["LICENSE", "LICENSE"]


def test_duraciones_del_notebook_a_30_fps():
    nb = "tmp['length']='0:25:31.133333'\n tmp['length']='0:29:58.433333'\n"
    r = audit.notebook_clip_lengths([nb])
    assert [round(x["frames_at_30fps"]) for x in r] == [45934, 53953]


def test_sc10_versiones_de_zenodo():
    old = {
        "id": 1,
        "metadata": {"license": {"id": "cc-by-nc-4.0"}},
        "files": [
            {"key": "same.txt", "size": 5, "checksum": "md5:aa"},
            {"key": "chg.zip", "size": 9, "checksum": "md5:bb"},
            {"key": "only_old.zip", "size": 99, "checksum": "md5:cc"},
        ],
    }
    new = {
        "id": 2,
        "metadata": {"license": {"id": "cc-by-4.0"}},
        "files": [
            {"key": "same.txt", "size": 5, "checksum": "md5:aa"},
            {"key": "chg.zip", "size": 10, "checksum": "md5:dd"},
        ],
    }
    r = audit.compare_versions(old, new)
    assert r["same"] == ["same.txt"]
    assert r["different_checksum"] == ["chg.zip"]
    assert r["only_old"] == ["only_old.zip"] and r["only_new"] == []
    assert r["differ_in_content"] is True
    assert (r["old"]["license"], r["new"]["license"]) == ("cc-by-nc-4.0", "cc-by-4.0")
    assert not audit.compare_versions(old, old)["differ_in_content"]


def _labels_zip(path, scene, M, t):
    entries = _entries(scene, M, t)
    n = len(scene[0])
    images = [{"id": i + 1, "file_name": f"frame_{i:06d}.PNG"} for i in range(n + 1)]
    ball = {"images": images, "annotations": [{"id": 1, "image_id": 2, "category_id": 1, "bbox": [1, 1, 3, 3], "area": 9}]}
    kp = [0.0] * 51
    pose = {
        "images": images,
        "annotations": [
            {"id": i, "image_id": i + 2, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "keypoints": kp}
            for i in range(n)
        ],
    }
    files = {}
    for clip in ("FinalF_1", "FinalM_1"):
        files[f"2022_BCN_{clip}_homography.json"] = json.dumps({"homography": entries})
        files[f"2022_BCN_{clip}_ball.json"] = json.dumps(ball)
        files[f"2022_BCN_{clip}_pose.json"] = json.dumps(pose)
    _zip(path, files)


def test_sc12_dos_ejecuciones_misma_salida(tmp_path):
    data = tmp_path / "pt100"
    (data / "zenodo").mkdir(parents=True)
    scene = tuple(a[:40] for a in _scene())
    M, t = _T(_signed_perms()[1], "corner")
    _labels_zip(data / "labels.zip", scene, M, t)
    _zip(data / "scripts.zip", {"a.py": "x = 1\n"})
    (data / "fetch.json").write_text(json.dumps({"files": [{"name": "labels.zip", "bytes": 1, "sha256": "ab"}]}))
    rec = {"id": 1, "metadata": {"license": {"id": "cc-by-4.0"}}, "files": [{"key": "a", "size": 1, "checksum": "md5:1"}]}
    (data / "zenodo" / "14653706.json").write_text(json.dumps(rec))
    (data / "zenodo" / "17020011.json").write_text(json.dumps({**rec, "id": 2}))
    outs = []
    for name in ("a.json", "b.json"):
        assert audit.main(["--data", str(data), "--out", str(tmp_path / name)]) == 0
        outs.append((tmp_path / name).read_bytes())
    assert hashlib.sha256(outs[0]).hexdigest() == hashlib.sha256(outs[1]).hexdigest()
    res = json.loads(outs[0])
    assert res["clips"]["FinalF_1"]["A"] == M.T.astype(int).tolist()
    assert str(tmp_path) not in outs[0].decode()  # sin rutas absolutas
    assert b"python" not in outs[0].lower()  # sin versión de Python


def test_sc13_nan_y_h_singular_se_cuentan_aparte():
    M, t = _T(_signed_perms()[0], "corner")
    entries = _entries(_scene(), M, t)
    entries[10]["location_m"]["1"] = [None, None]  # entries[10] y [11] son el mismo dict: un fotograma
    entries[40]["location_m"]["2"] = [float("nan"), 3.0]
    for k in (100, 200):
        entries[k]["H"] = [[0.0] * 3] * 3
    _, res = _run(entries)
    ic = res["inside_court"]
    assert res["homography"]["singular_h_frames"] == 2
    assert ic["non_finite"] == 2
    assert ic["singular_h"] == 8
    assert ic["inside"] + ic["outside"] + ic["non_finite"] + ic["singular_h"] == ic["n"] == 4 * N_FRAMES
    assert ic["inside"] == ic["n"] - 2 - 8  # las no finitas y las de H singular no son «dentro»
    assert audit.fraction_inside(np.array([[np.nan, 1.0], [5.0, 5.0]]))["inside"] == 1
