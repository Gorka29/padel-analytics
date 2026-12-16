"""Tests de `padel.clips` y `padel clips` (T-264): cortes de vídeo por rally con ffmpeg real.

La verdad exacta es el número de fotograma codificado en los píxeles (`video_fixtures`), leído con `VideoReader`.
Los tests con ffmpeg llaman a `require_ffmpeg()`; SC4, SC6, SC7 y los errores de entrada corren siempre.
"""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
from fractions import Fraction

import pytest
from report_scenarios import match_sm
from video_fixtures import gen_coded_video, read_numbers, require_ffmpeg

from padel import clips as clipsm
from padel.analytics.report import match_report, report_json
from padel.cli import main
from padel.video import VideoError, count_frames

RALLIES = [
    {"start": 0.5, "end": 3.0, "n_hits": 3},
    {"start": 6.517, "end": 9.333, "n_hits": 5},
    {"start": 12.0, "end": 15.02, "n_hits": 7},
    {"start": 17.5, "end": 19.6, "n_hits": 2},
]
FPS = {"A": Fraction(25), "B": Fraction(30000, 1001)}
BEFORE, AFTER = 0.8, 1.2


def _f(x: Fraction, fps: Fraction) -> int:
    return math.floor(x * fps + Fraction(1, 2))


def expected(rally: dict, fps: Fraction, n: int) -> tuple[int, int]:
    first = max(0, _f(Fraction(str(rally["start"])) - Fraction(str(BEFORE)), fps))
    last = min(n - 1, _f(Fraction(str(rally["end"])) + Fraction(str(AFTER)), fps))
    return first, last


def write_rallies(path, rallies):
    path.write_text(json.dumps({"rules": {}, "rallies": rallies}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    require_ffmpeg()
    d = tmp_path_factory.mktemp("clips_src")
    a, b = d / "a.mp4", d / "b.mp4"
    gen_coded_video(a, "25", 20, audio=False)
    gen_coded_video(b, "30000/1001", 20, audio=True)
    return {"A": a, "B": b, "nA": len(read_numbers(a)), "nB": len(read_numbers(b))}


@pytest.fixture(scope="module")
def runs(sources, tmp_path_factory):
    """CLI sobre A y B con R1-R4 desordenados (8 clips)."""
    d = tmp_path_factory.mktemp("clips_run")
    order = [2, 0, 3, 1]
    rp = write_rallies(d / "r.json", [RALLIES[i] for i in order])
    out = {}
    for key in ("A", "B"):
        o = d / f"out_{key}"
        code = main(["clips", str(sources[key]), "--rallies", str(rp), "--out", str(o),
                     "--before", str(BEFORE), "--after", str(AFTER)])
        out[key] = (code, o)
    return out


# ---- tarea 1: lectura de números y recuento ------------------------------------------------------------------


@pytest.mark.parametrize("key", ["A", "B"])
def test_numeros_codificados_y_count_frames(sources, key):
    nums = read_numbers(sources[key])
    assert nums == list(range(len(nums)))
    assert len(nums) in (500, 599, 600)
    assert count_frames(sources[key]) == len(nums)


def test_count_frames_errores(tmp_path):
    with pytest.raises(VideoError, match="No such file"):
        count_frames(tmp_path / "nada.mp4")
    with pytest.raises(VideoError, match="stream"):
        count_frames("rtsp://host/x")
    with pytest.raises(VideoError, match="no se pudo ejecutar"):
        f = tmp_path / "x.mp4"
        f.write_bytes(b"x")
        count_frames(f, ffprobe=str(tmp_path / "no_existe_ffprobe"))


# ---- SC1 (a) -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["A", "B"])
def test_sc1_extremos_de_cada_clip(sources, runs, key):
    code, out = runs[key]
    assert code == 0
    n = sources[f"n{key}"]
    assert count_frames(sources[key]) == n
    idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    assert idx["cut"] is True and len(idx["clips"]) == 4
    for k, c in enumerate(idx["clips"]):
        first, last = expected(RALLIES[k], FPS[key], n)
        nums = read_numbers(out / c["file"])
        assert abs(nums[0] - first) <= 1 and abs(nums[-1] - last) <= 1
        assert nums == list(range(nums[0], nums[0] + len(nums)))
        assert len(nums) == c["n_frames"]
        # además de la tolerancia del criterio, el plan es exacto
        assert (nums[0], nums[-1]) == (first, last)


# ---- SC2 (b) -------------------------------------------------------------------------------------------------


def test_sc2_recortes_en_los_extremos(sources, runs):
    for key in ("A", "B"):
        out = runs[key][1]
        idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
        c1, c4 = idx["clips"][0], idx["clips"][3]
        assert c1["clipped_start"] is True and read_numbers(out / c1["file"])[0] == 0
        n = sources[f"n{key}"]
        assert c4["clipped_end"] is True and read_numbers(out / c4["file"])[-1] == n - 1
        assert idx["clips"][1]["clipped_start"] is False and idx["clips"][1]["clipped_end"] is False


def test_sc2_margen_enorme(sources, tmp_path):
    rp = write_rallies(tmp_path / "r.json", [{"start": 5.0, "end": 6.0}])
    out = tmp_path / "out"
    code = main(["clips", str(sources["A"]), "--rallies", str(rp), "--out", str(out),
                 "--before", "100", "--after", "100"])
    assert code == 0
    idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    c = idx["clips"][0]
    assert c["clipped_start"] is True and c["clipped_end"] is True
    assert read_numbers(out / c["file"]) == list(range(sources["nA"]))


# ---- SC3 (c) -------------------------------------------------------------------------------------------------


def test_sc3_nombres_e_indice_deterministas(sources, runs, tmp_path):
    out = runs["A"][1]
    assert sorted(p.name for p in out.iterdir()) == ["clips.json"] + [f"rally_{k:03d}.mp4" for k in range(1, 5)]
    # mismo orden de entrada y otro --out: bytes idénticos
    rp = write_rallies(tmp_path / "r2.json", [RALLIES[i] for i in (2, 0, 3, 1)])
    out2 = tmp_path / "otro" / "destino"
    code = main(["clips", str(sources["A"]), "--rallies", str(rp), "--out", str(out2),
                 "--before", str(BEFORE), "--after", str(AFTER)])
    assert code == 0
    raw = (out / "clips.json").read_bytes()
    assert raw == (out2 / "clips.json").read_bytes()
    assert str(out).encode() not in raw and str(out2).encode() not in raw
    # otro orden de entrada: mismo índice salvo `source_index` (que registra el orden de entrada)
    rp3 = write_rallies(tmp_path / "r3.json", [RALLIES[i] for i in (3, 1, 0, 2)])
    out3 = tmp_path / "tercero"
    assert main(["clips", str(sources["A"]), "--rallies", str(rp3), "--out", str(out3),
                 "--before", str(BEFORE), "--after", str(AFTER)]) == 0

    def strip(text):
        doc = json.loads(text)
        for c in doc["clips"]:
            c.pop("source_index")
        return doc

    assert strip(raw.decode()) == strip((out3 / "clips.json").read_text(encoding="utf-8"))
    idx = json.loads(raw)
    n = sources["nA"]
    for k, c in enumerate(idx["clips"]):
        assert c["file"] == f"rally_{k + 1:03d}.mp4" and c["rally"] == RALLIES[k]
        fps = FPS["A"]
        assert c["start_frame"] == _f(Fraction(str(RALLIES[k]["start"])), fps)
        assert c["end_frame"] == _f(Fraction(str(RALLIES[k]["end"])), fps)
        assert (c["first_frame"], c["last_frame"]) == expected(RALLIES[k], fps, n)
    assert idx["video"]["fps"] == "25" and idx["video"]["name"] == "a.mp4" and idx["video"]["n_frames"] == n
    assert json.loads((runs["B"][1] / "clips.json").read_text(encoding="utf-8"))["video"]["fps"] == "30000/1001"


def test_sc3b_la_orden_del_indice_es_la_exacta(runs, tmp_path):
    out = runs["B"][1]
    idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    c = idx["clips"][1]
    work = tmp_path / "w"
    work.mkdir()
    subprocess.run(c["command"], cwd=work, check=True, capture_output=True)
    assert read_numbers(work / c["file"]) == read_numbers(out / c["file"])


# ---- SC4 (d) -------------------------------------------------------------------------------------------------


@pytest.fixture
def no_path(monkeypatch, tmp_path):
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))


def fake_video(tmp_path):
    v = tmp_path / "partido.mp4"
    v.write_bytes(b"no es un video")
    return v


def test_sc4_sin_ffmpeg_solo_plan(no_path, tmp_path, capsys):
    v, rp, out = fake_video(tmp_path), write_rallies(tmp_path / "r.json", RALLIES), tmp_path / "out"
    code = main(["clips", str(v), "--rallies", str(rp), "--out", str(out), "--fps", "25",
                 "--before", str(BEFORE), "--after", str(AFTER)])
    err = capsys.readouterr().err
    assert code == 3 and "ffmpeg" in err and "PATH" in err
    idx_text = (out / "clips.json").read_text(encoding="utf-8")
    idx = json.loads(idx_text)
    assert idx["cut"] is False and len(idx["clips"]) == 4 and idx["video"]["n_frames"] is None
    assert all(c["clipped_end"] is None for c in idx["clips"])
    plan = clipsm.plan_clips(RALLIES, Fraction(25), None, BEFORE, AFTER, v)
    assert idx_text == clipsm.clips_json(plan)
    assert not list(out.glob("*.mp4"))


def test_sc4_sin_ffprobe_exige_fps(no_path, tmp_path, capsys):
    v, rp, out = fake_video(tmp_path), write_rallies(tmp_path / "r.json", RALLIES), tmp_path / "out"
    code = main(["clips", str(v), "--rallies", str(rp), "--out", str(out)])
    assert code == 2 and "--fps" in capsys.readouterr().err and not out.exists()


def test_sc4_plan_only(no_path, tmp_path, capsys):
    v, rp, out = fake_video(tmp_path), write_rallies(tmp_path / "r.json", RALLIES), tmp_path / "out"
    code = main(["clips", str(v), "--rallies", str(rp), "--out", str(out), "--fps", "25", "--plan-only"])
    lines = capsys.readouterr().out.splitlines()
    idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    assert code == 0 and idx["cut"] is False
    assert lines[0].startswith("# desde ") and lines[1:] == [shlex.join(c["command"]) for c in idx["clips"]]
    assert len(lines) == 5


# ---- plan puro -----------------------------------------------------------------------------------------------


def test_plan_orden_numeracion_y_recorte():
    rs = [{"start": 5.0, "end": 6.0}, {"start": 1.0, "end": 3.0}, {"start": 1.0, "end": 2.0}]
    plan = clipsm.plan_clips(rs, Fraction(25), 200, 2.0, 2.0, "v.mp4")
    assert [c["source_index"] for c in plan["clips"]] == [2, 1, 0]
    assert [c["file"] for c in plan["clips"]] == ["rally_001.mp4", "rally_002.mp4", "rally_003.mp4"]
    c = plan["clips"][0]
    assert (c["start_frame"], c["end_frame"], c["first_frame"], c["last_frame"]) == (25, 50, 0, 100)
    assert c["n_frames"] == 101 and c["clipped_start"] is True and c["clipped_end"] is False
    plan = clipsm.plan_clips([{"start": 1.0, "end": 9.0}], Fraction(25), 100, 0.0, 5.0, "v.mp4")
    assert plan["clips"][0]["last_frame"] == 99 and plan["clips"][0]["clipped_end"] is True


def test_plan_nombres_con_mas_de_999_clips():
    rs = [{"start": float(i), "end": float(i) + 0.5} for i in range(1000)]
    plan = clipsm.plan_clips(rs, Fraction(25), None, 0.0, 0.0, "v.mp4")
    assert plan["clips"][0]["file"] == "rally_0001.mp4" and plan["clips"][-1]["file"] == "rally_1000.mp4"


def test_plan_rally_fuera_del_video():
    with pytest.raises(ValueError, match="rally 0"):
        clipsm.plan_clips([{"start": 30.0, "end": 31.0}], Fraction(25), 500, 1.0, 1.0, "v.mp4")


def test_plan_comando_exacto_y_sin_audio(tmp_path):
    v = tmp_path / "v.mp4"
    fps = Fraction(30000, 1001)
    plan = clipsm.plan_clips([{"start": 3.0, "end": 4.0}], fps, 600, 1.0, 1.0, v)
    c = plan["clips"][0]
    first = c["first_frame"]
    cmd = c["command"]
    assert cmd[0] == "ffmpeg" and cmd[-1] == "rally_001.mp4" and str(v.resolve()) in cmd
    assert cmd[cmd.index("-ss") + 1] == f"{float(Fraction(2 * first - 1, 2) / fps):.6f}"
    assert cmd[cmd.index("-frames:v") + 1] == str(c["n_frames"]) and "-an" not in cmd
    assert cmd[cmd.index("-af") + 1] == f"atrim=duration={float(Fraction(c['n_frames']) / fps):.6f}"
    mute = clipsm.plan_clips([{"start": 3.0, "end": 4.0}], fps, 600, 1.0, 1.0, v, {"audio": False})
    assert "-an" in mute["clips"][0]["command"] and "-af" not in mute["clips"][0]["command"]
    zero = clipsm.plan_clips([{"start": 0.0, "end": 1.0}], fps, 600, 1.0, 1.0, v)
    assert zero["clips"][0]["command"][zero["clips"][0]["command"].index("-ss") + 1] == "0"


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_plan_margen_invalido(bad):
    with pytest.raises(ValueError, match="before"):
        clipsm.plan_clips(RALLIES, Fraction(25), None, bad, 1.0, "v.mp4")


# ---- SC5: errores de entrada ---------------------------------------------------------------------------------


def _cli_error(tmp_path, capsys, rallies_text, extra=(), video=True):
    rp = tmp_path / "r.json"
    rp.write_text(rallies_text, encoding="utf-8")
    v = fake_video(tmp_path) if video else tmp_path / "nada.mp4"
    out = tmp_path / "out"
    code = main(["clips", str(v), "--rallies", str(rp), "--out", str(out), "--fps", "25", *extra])
    return code, capsys.readouterr().err, out


def _r(*items):
    return json.dumps({"rallies": list(items)})


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("{no es json", "JSON"),
        ('{"rules": {}}', "rallies"),
        (_r({"start": 1, "end": 2}, {"start": 5, "end": 4}), "rally 1"),
        ('{"rallies": [{"start": NaN, "end": 2}]}', "rally 0"),
        (_r({"start": True, "end": 2}), "rally 0"),
        (_r({"start": -1, "end": 2}), "rally 0"),
        (_r({"start": "1", "end": 2}), "rally 0"),
        (_r(3), "rally 0"),
    ],
)
def test_sc5_rallies_invalidos(no_path, tmp_path, capsys, text, needle):
    code, err, out = _cli_error(tmp_path, capsys, text)
    assert code == 2 and err.startswith("error:") and needle in err and not out.exists()


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (["--before", "-1"], "--before"),
        (["--after", "nan"], "--after"),
        (["--fps", "0"], "--fps"),
        (["--fps", "abc"], "--fps"),
        (["--fps", "-25"], "--fps"),
        (["--fps", "241"], "--fps"),
        (["--crf", "99"], "--crf"),
        (["--vcodec=-y"], "--vcodec"),
    ],
)
def test_sc5_opciones_invalidas(no_path, tmp_path, capsys, extra, needle):
    code, err, out = _cli_error(tmp_path, capsys, _r({"start": 1, "end": 2}), extra)
    assert code == 2 and needle in err and not out.exists()


def test_sc5_out_no_vacio_y_video_inexistente(no_path, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "algo.txt").write_text("x")
    code, err, _ = _cli_error(tmp_path, capsys, _r({"start": 1, "end": 2}))
    assert code == 2 and "--out" in err and [p.name for p in out.iterdir()] == ["algo.txt"]
    out.joinpath("algo.txt").unlink()
    out.rmdir()
    code, err, out = _cli_error(tmp_path, capsys, _r({"start": 1, "end": 2}), video=False)
    assert code == 2 and "No such file" in err and not out.exists()


def test_sc5_informe_sin_rallies(no_path, tmp_path, capsys):
    mt, sm = match_sm(0)
    rep = match_report(sm, events=mt.events)  # sin presencia de pelota: ball.rallies es null
    assert rep["ball"]["rallies"] is None
    code, err, out = _cli_error(tmp_path, capsys, report_json(rep))
    assert code == 2 and "no_ball_presence" in err and not out.exists()


def test_sc5_fps_distinto_y_rally_fuera(sources, tmp_path, capsys):
    rp = write_rallies(tmp_path / "r.json", [{"start": 1.0, "end": 2.0}])
    out = tmp_path / "out"
    code = main(["clips", str(sources["A"]), "--rallies", str(rp), "--out", str(out), "--fps", "30"])
    assert code == 2 and "--fps" in capsys.readouterr().err and not out.exists()
    rp = write_rallies(tmp_path / "r2.json", [{"start": 30.0, "end": 31.0}])
    code = main(["clips", str(sources["A"]), "--rallies", str(rp), "--out", str(out)])
    assert code == 2 and "rally 0" in capsys.readouterr().err and not out.exists()


def test_sc5b_codificador_inexistente(sources, tmp_path, capsys):
    rp = write_rallies(tmp_path / "r.json", [{"start": 1.0, "end": 2.0}])
    out = tmp_path / "out"
    code = main(["clips", str(sources["A"]), "--rallies", str(rp), "--out", str(out), "--vcodec", "no_existe"])
    err = capsys.readouterr().err
    assert code == 1 and "clip 1" in err and "no_existe" in err
    assert not out.exists() or not any(out.iterdir())


# ---- SC6: informe de partido como entrada --------------------------------------------------------------------


def test_sc6_informe_de_partido(no_path, tmp_path):
    mt, sm = match_sm(0)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen)
    rp = tmp_path / "report.json"
    rp.write_text(report_json(rep), encoding="utf-8")
    out = tmp_path / "out"
    code = main(["clips", str(fake_video(tmp_path)), "--rallies", str(rp), "--out", str(out), "--fps", "25",
                 "--plan-only"])
    assert code == 0
    idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    rallies = rep["ball"]["rallies"]["rallies"]
    assert len(idx["clips"]) == 10 == len(rallies)
    for k, c in enumerate(idx["clips"]):
        assert c["rally"] == rallies[k]
        assert c["start_frame"] == _f(Fraction(repr(rallies[k]["start"])), Fraction(25))


# ---- SC7: aislamiento e índice -------------------------------------------------------------------------------


def _import_loads(code: str) -> set[str]:
    res = subprocess.run(
        [sys.executable, "-I", "-c", code + "\nimport json\nprint(json.dumps(sorted(sys.modules)))"],
        capture_output=True, text=True, check=True,
    )
    return set(json.loads(res.stdout))


def test_sc7_aislamiento_de_importaciones():
    mods = _import_loads("import sys, padel.analytics.report, padel.analytics.rallies")
    assert "padel.video" not in mods and "padel.clips" not in mods
    mods = _import_loads("import sys, padel.clips")
    assert "padel.clips" in mods
    assert "cv2" not in mods and "torch" not in mods


def test_sc7_indice_sin_nan(no_path, tmp_path):
    out = tmp_path / "out"
    rp = write_rallies(tmp_path / "r.json", RALLIES)
    assert main(["clips", str(fake_video(tmp_path)), "--rallies", str(rp), "--out", str(out), "--fps", "25",
                 "--plan-only"]) == 0

    def boom(x):
        raise AssertionError(f"constante no estándar: {x}")

    json.loads((out / "clips.json").read_text(encoding="utf-8"), parse_constant=boom)
    assert (out / "clips.json").read_text(encoding="utf-8").endswith("}\n")


def test_sc7_aviso_fps_variable(monkeypatch, tmp_path, capsys):
    from padel import cli
    from padel.video import VideoInfo

    monkeypatch.setattr(clipsm, "probe", lambda *a, **k: VideoInfo(
        192, 16, Fraction(25), "x", False, Fraction(2497, 100)))
    monkeypatch.setattr(clipsm, "count_frames", lambda *a, **k: 500)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/ffprobe" if name == "ffprobe" else None)
    out = tmp_path / "out"
    rp = write_rallies(tmp_path / "r.json", RALLIES)
    code = main(["clips", str(fake_video(tmp_path)), "--rallies", str(rp), "--out", str(out), "--plan-only"])
    assert code == 0 and "AVISO:" in capsys.readouterr().err
    idx = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    assert idx["video"]["avg_fps"] == "2497/100" and idx["video"]["n_frames"] == 500


# ---- ronda de revisión: entrada con NaN/enteros enormes y limpieza ante fallo a mitad -----------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"rallies": [{"start": 1, "end": 3, "x": NaN}]}',
        '{"rallies": [{"start": 1, "end": 3, "x": Infinity}]}',
        '{"rallies": [{"start": 1, "end": 3, "x": {"y": [-Infinity]}}]}',
        '{"rallies": [{"start": 1, "end": 1' + "0" * 400 + "}]}",
        '{"rallies": [{"start": 1' + "0" * 400 + ', "end": 3}]}',
    ],
)
def test_revision_nan_y_enteros_enormes_codigo_2(no_path, tmp_path, capsys, text):
    code, err, out = _cli_error(tmp_path, capsys, text)
    assert code == 2 and err.startswith("error:") and "Traceback" not in err
    assert not out.exists()


def _fake_plan(tmp_path):
    rs = [{"start": 1.0, "end": 2.0}, {"start": 5.0, "end": 6.0}, {"start": 9.0, "end": 10.0}]
    return clipsm.plan_clips(rs, Fraction(25), 500, 0.5, 0.5, tmp_path / "v.mp4")


def _patch_cut(monkeypatch, plan, *, fail_at, mode):
    """`subprocess.run` y `count_frames` falsos: escriben el clip y fallan en el clip `fail_at`."""
    n_of = {c["file"]: c["n_frames"] for c in plan["clips"]}
    calls = []

    def fake_run(argv, cwd, **kw):
        calls.append(argv[-1])
        if len(calls) == fail_at and mode == "timeout":
            raise subprocess.TimeoutExpired(argv, 1.0)
        if len(calls) == fail_at and mode == "ffmpeg":
            return subprocess.CompletedProcess(argv, 1, b"", b"l1\nUnknown encoder 'x'\n")
        (cwd / argv[-1]).write_bytes(b"x")
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def fake_count(p, **kw):
        return 7 if mode == "frames" and p.name == f"rally_{fail_at:03d}.mp4" else n_of[p.name]

    monkeypatch.setattr(clipsm.subprocess, "run", fake_run)
    monkeypatch.setattr(clipsm, "count_frames", fake_count)
    return calls


@pytest.mark.parametrize(
    ("mode", "fail_at", "needle"),
    [("timeout", 2, "excedió"), ("frames", 3, "7 fotogramas"), ("ffmpeg", 2, "Unknown encoder")],
)
@pytest.mark.parametrize("preexisting", [False, True])
def test_revision_limpieza_ante_fallo_a_mitad(monkeypatch, tmp_path, mode, fail_at, needle, preexisting):
    plan = _fake_plan(tmp_path)
    calls = _patch_cut(monkeypatch, plan, fail_at=fail_at, mode=mode)
    out = tmp_path / "out"
    if preexisting:
        out.mkdir()
    with pytest.raises(clipsm.ClipError, match=f"clip {fail_at}") as ei:
        clipsm.cut_clips(plan, out)
    assert needle in str(ei.value)
    assert len(calls) == fail_at  # los clips anteriores sí se cortaron...
    assert not out.exists() or list(out.iterdir()) == []  # ...y se han borrado, junto con el índice
    assert out.exists() == preexisting
