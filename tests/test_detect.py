"""T-030: contrato de detectores y paso de vídeo a `detections.jsonl` (`padel.detection.detect`)."""

from __future__ import annotations

import functools
import io
import itertools
import json
import subprocess
import sys
import warnings
import weakref
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from detect_scenarios import (
    CAM,
    FPS,
    N_FRAMES,
    SECONDS,
    NoPlayers,
    SceneBall,
    ScenePlayers,
    gen_color_video,
    one_player,
    scene,
    write_calib,
)
from video_fixtures import decode_number, gen_coded_video, require_ffmpeg

from padel import cli
from padel.detection import detect as dt
from padel.detection.detect import DetectError, detect_frames, detect_video
from padel.detections_io import (
    DetectionsHeader,
    read_detection_columns,
    read_detections,
    write_detections,
)
from padel.types import BallDetection, PlayerDetection
from padel.video import Frame, VideoError, VideoReader

FAKES = Path(__file__).parent / "fakes"

# ------------------------------------------------------------------------------------------ ayudantes


def frames_of(n: int):
    for k in range(n):
        yield Frame(k, k / 25, np.zeros((4, 4, 3), np.uint8))


class WindowLog:
    """Pelota que apunta los `index` de cada ventana recibida."""

    pixel_format = "rgb24"

    def __init__(self, window: int) -> None:
        self.window = window
        self.seen: list[tuple[int, ...]] = []

    def detect(self, windows):
        self.seen += [tuple(f.index for f in w) for w in windows]
        return [BallDetection(float(w[len(w) // 2].index), 0.0, 1.0) for w in windows]


# ------------------------------------------------------------------------------------------ SC1b


@pytest.mark.parametrize(("n", "window", "batch", "expected"), [
    (1, 3, 8, [(0, 0, 0)]),
    (2, 5, 8, [(0, 0, 0, 1, 1), (0, 0, 1, 1, 1)]),
    (8, 3, 8, [(0, 0, 1), (0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 6), (5, 6, 7), (6, 7, 7)]),
    (4, 1, 3, [(0,), (1,), (2,), (3,)]),
])
def test_sc1b_ventanas_en_los_bordes(n, window, batch, expected):
    ball = WindowLog(window)
    out = list(detect_frames(frames_of(n), NoPlayers(), ball, batch=batch))
    assert ball.seen == expected
    assert [r.frame for r in out] == list(range(n))
    assert [r.ball.u for r in out] == [float(k) for k in range(n)]
    assert [r.t for r in out] == [k / 25 for k in range(n)]


def test_sin_fotogramas_no_llama_a_nadie():
    ball = WindowLog(3)
    assert list(detect_frames(frames_of(0), NoPlayers(), ball)) == []
    assert ball.seen == []


@pytest.mark.parametrize("kwargs", [
    {"batch": 0}, {"batch": 2.5}, {"source_format": "gray"},
])
def test_configuracion_no_valida(kwargs):
    with pytest.raises(ValueError):
        detect_frames(frames_of(1), NoPlayers(), **kwargs)


# ------------------------------------------------------------------------------------------ SC6 (detectores)

NAN = float("nan")


class Faulty:
    """Falla a propósito: `mode` en el tercer lote (B = 8), o un valor malo en el fotograma 19."""

    window = 3
    pixel_format = "rgb24"

    def __init__(self, role: str, mode: str) -> None:
        self.role, self.mode, self.calls = role, mode, 0

    def _good(self, k: int):
        return [one_player()] if self.role == "jugadores" else BallDetection(1.0, 2.0, 0.5)

    def _bad(self):
        value = NAN if self.mode == "nan" else "alta"
        if self.role == "jugadores":
            return [PlayerDetection(bbox=(0.0, 0.0, 1.0, 1.0), conf=0.5, keypoints=[(value, 1.0, 1.0)])]
        return BallDetection(value, 2.0, 0.5)

    def detect(self, items):
        self.calls += 1
        index = [(it if self.role == "jugadores" else it[1]).index for it in items]
        out = [self._bad() if k == 19 and self.mode in ("nan", "tipo") else self._good(k) for k in index]
        if self.calls == 3:
            if self.mode == "lanza":
                raise RuntimeError("sin memoria en la GPU")
            if self.mode == "menos":
                return out[:-1]
            if self.mode == "mas":
                return [*out, self._good(0)]
            if self.mode == "none":
                return None
        return out


FAULTS = {
    "lanza": ("fotogramas 16-23", "RuntimeError: sin memoria en la GPU"),
    "menos": ("fotogramas 16-23", "devolvió 7 resultados para 8"),
    "mas": ("fotogramas 16-23", "devolvió 9 resultados para 8"),
    "none": ("fotogramas 16-23", "TypeError"),
    "nan": ("fotograma 19", "no finito"),
    "tipo": ("fotograma 19", "no finito"),
}
ROLES = ("jugadores", "pelota")


def faulty_pair(role: str, mode: str):
    """(jugadores, pelota) con el detector `role` averiado y el otro sano."""
    if role == "jugadores":
        return Faulty(role, mode), Faulty("pelota", "ok")
    return Faulty("jugadores", "ok"), Faulty(role, mode)


def assert_detect_error(error: DetectError, role: str, mode: str) -> None:
    where, cause = FAULTS[mode]
    text = str(error)
    assert f"detector de {role} (Faulty), {where}: " in text
    assert cause in text


@pytest.mark.parametrize("mode", FAULTS)
@pytest.mark.parametrize("role", ROLES)
def test_sc6_error_del_detector(role, mode):
    players, ball = faulty_pair(role, mode)
    done = []
    with pytest.raises(DetectError) as e:
        done.extend(detect_frames(frames_of(40), players, ball, batch=8))
    assert_detect_error(e.value, role, mode)
    assert [r.frame for r in done] == list(range(16))  # los dos lotes buenos, nada del tercero
    if mode == "lanza":
        assert isinstance(e.value.__cause__, RuntimeError)


@pytest.mark.parametrize("bad", [
    None,
    ["persona"],
    [PlayerDetection(bbox=None, conf=0.5)],
    [PlayerDetection(bbox=(0.0, 0.0, 1.0, 1.0), conf=0.5, keypoints=(k for k in ()))],
    [PlayerDetection(bbox=(0.0, 0.0, 1.0, 1.0), conf=0.5, embedding=[float("inf")])],
    [PlayerDetection(bbox=(0.0, 0.0, 1.0, 1.0), conf=0.5, track_id=1.5)],
])
def test_tipo_equivocado_dice_el_fotograma(bad):
    class Players(NoPlayers):
        def detect(self, frames):
            return [bad if f.index == 2 else [] for f in frames]

    with pytest.raises(DetectError, match=r"detector de jugadores \(Players\), fotograma 2: "):
        list(detect_frames(frames_of(5), Players(), batch=4))


def test_resultados_como_generador():
    class Lazy:
        pixel_format = "rgb24"

        def detect(self, frames):
            return (iter([one_player()]) for _ in frames)

    out = list(detect_frames(frames_of(3), Lazy(), batch=2))
    assert [r.players for r in out] == [[one_player()]] * 3


# ------------------------------------------------------------------------------------------ SC9


class Counting:
    """Cuenta los fotogramas leídos, los últimos entregados y las imágenes de origen vivas."""

    def __init__(self) -> None:
        self.read = 0
        self.delivered = -1
        self.refs: list[weakref.ref] = []
        self.lags: list[int] = []
        self.alive: list[int] = []

    def source(self, n: int):
        for k in range(n):
            image = np.zeros((4, 4, 3), np.uint8)
            self.refs.append(weakref.ref(image))
            box = [Frame(k, k / 25, image)]
            del image
            self.read += 1
            self.lags.append(self.read - self.delivered)
            self.sample()
            yield box.pop()

    def sample(self) -> None:
        self.alive.append(sum(r() is not None for r in self.refs))


@pytest.mark.parametrize("ball_format", ["rgb24", "bgr24"])
@pytest.mark.parametrize(("batch", "window"), [(1, 1), (1, 3), (8, 3), (4, 7)])
def test_sc9_memoria_acotada(batch, window, ball_format):
    count = Counting()

    class Players(NoPlayers):
        def detect(self, frames):
            count.delivered = frames[-1].index
            count.sample()
            return super().detect(frames)

    class Ball(WindowLog):
        pixel_format = ball_format

        def detect(self, windows):
            count.sample()
            return super().detect(windows)

    n = sum(1 for _ in detect_frames(count.source(200), Players(), Ball(window), batch=batch))
    assert n == 200
    assert 0 < max(count.lags) <= batch + window
    assert max(count.alive) <= batch + window


def test_imagenes_de_solo_lectura_y_mismo_objeto():
    seen = {}

    class Players(NoPlayers):
        def detect(self, frames):
            seen.update({f.index: f for f in frames})
            return super().detect(frames)

    class Ball(WindowLog):
        def detect(self, windows):
            for w in windows:
                for f in w:
                    assert f is seen.get(f.index, f)
                    assert not f.image.flags.writeable
            return super().detect(windows)

    list(detect_frames(frames_of(5), Players(), Ball(3), batch=8))
    assert all(not f.image.flags.writeable for f in seen.values())


# ------------------------------------------------------------------------------------------ detect_video

SENTINEL = b"contenido anterior\n"


@pytest.fixture(scope="module")
def whole_match(tmp_path_factory):
    """La pasada de (b): 750 fotogramas, B = 8, W = 3, contando lo leído por delante (SC2, SC3, SC10)."""
    require_ffmpeg()
    d = tmp_path_factory.mktemp("partido")
    video = gen_color_video(d / "partido.mp4", "black", "1280x720", SECONDS)
    frames = scene()
    players, ball = ScenePlayers(frames), SceneBall(frames, window=3)
    lags: list[int] = []

    class CountingReader(VideoReader):
        def __iter__(self):
            for read, frame in enumerate(super().__iter__(), start=1):
                lags.append(read - players.delivered)
                yield frame

    detected = d / "detectado.jsonl"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dt, "VideoReader", CountingReader)
        written = detect_video(video, detected, players, ball, batch=8)
    reference = d / "referencia.jsonl"
    write_detections(reference, DetectionsHeader(fps=FPS, image_size=(CAM.width, CAM.height)), frames)
    calib = write_calib(d / "calib.json")
    return SimpleNamespace(dir=d, video=video, detected=detected, reference=reference, calib=calib,
                           written=written, lags=lags)


def analyze(detections: Path, calib: Path, out: Path) -> bytes:
    with redirect_stdout(io.StringIO()):
        code = cli.main(["analyze", str(detections), "--calib", str(calib), "--out", str(out)])
    assert code == 0
    return (out / "report.json").read_bytes()


@pytest.fixture(scope="module")
def reports(whole_match):
    m = whole_match
    return {name: analyze(path, m.calib, m.dir / f"out_{name}")
            for name, path in (("detectado", m.detected), ("referencia", m.reference))}


# SC2, SC3, SC10

def test_sc2_de_punta_a_punta(whole_match):
    assert whole_match.written == N_FRAMES == 750
    header, records = read_detections(whole_match.detected)
    ref_header, ref_records = read_detections(whole_match.reference)
    assert header == ref_header
    assert (header.fps, header.image_size) == (25.0, (1280, 720))
    assert [r.frame for r in records] == list(range(750))
    assert records == ref_records
    assert sum(r.ball is None for r in records) == 75
    assert all(len(r.players) == 4 for r in records)


def test_sc3_mismo_informe(reports):
    assert reports["detectado"] == reports["referencia"]


def test_sc10_lector_acotado(whole_match):
    assert len(whole_match.lags) == 750
    assert 0 < max(whole_match.lags) <= 8 + 3


# SC11

SC11_SCRIPT = """
import json, sys
BAD = ("cv2", "torch", "ultralytics")
seen = []
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BAD:
            seen.append(name)
            raise ImportError(name)
sys.meta_path.insert(0, Block())
tests, video, calib, out = sys.argv[1:5]
sys.path.insert(0, tests)
from padel.detection.detect import detect_video
from detect_scenarios import SceneBall, ScenePlayers, scene
import padel.cli as cli
frames = scene()
written = detect_video(video, out + "/d.jsonl", ScenePlayers(frames), SceneBall(frames), batch=8)
code = cli.main(["analyze", out + "/d.jsonl", "--calib", calib, "--out", out + "/informe"])
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BAD)
print(json.dumps({"written": written, "code": code, "seen": seen, "loaded": loaded}))
"""


def test_sc11_sin_torch_ni_cv2(whole_match, reports, tmp_path):
    proc = subprocess.run(
        [sys.executable, "-c", SC11_SCRIPT, str(Path(__file__).parent), str(whole_match.video),
         str(whole_match.calib), str(tmp_path)],
        check=False, capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got == {"written": 750, "code": 0, "seen": [], "loaded": []}
    assert (tmp_path / "informe" / "report.json").read_bytes() == reports["detectado"]


@pytest.fixture(scope="module")
def coded(tmp_path_factory):
    """50 fotogramas a 25 fps; cada uno lleva su número en los píxeles."""
    require_ffmpeg()
    path = tmp_path_factory.mktemp("coded") / "coded.mp4"
    gen_coded_video(path, "25", 2, audio=False)
    return path


def assert_nothing_written(out: Path, previous: bytes | None = None) -> None:
    if previous is None:
        assert not out.exists()
    else:
        assert out.read_bytes() == previous
    assert list(out.parent.glob(".tmp-*")) == []


def check_fails(out: Path, run, error: type[BaseException]) -> BaseException:
    """`run()` falla con `error` sin escribir `out`; con un fichero previo, lo deja intacto."""
    out.parent.mkdir(exist_ok=True)
    with pytest.raises(error):
        run()
    assert_nothing_written(out)
    out.write_bytes(SENTINEL)
    with pytest.raises(error) as e:
        run()
    assert_nothing_written(out, SENTINEL)
    return e.value


# SC1

class CodedBall:
    """Lee el número de los píxeles de las tres imágenes: u = anterior, v = actual, conf = siguiente/100."""

    window = 3
    pixel_format = "rgb24"

    def __init__(self) -> None:
        self.read: list[tuple[int, ...]] = []
        self.index: list[tuple[int, ...]] = []

    def detect(self, windows):
        out = []
        for w in windows:
            a, b, c = (decode_number(f.image) for f in w)
            self.read.append((a, b, c))
            self.index.append(tuple(f.index for f in w))
            out.append(BallDetection(float(a), float(b), c / 100))
        return out


def test_sc1_ventana_centrada_y_bordes(coded, tmp_path):
    expected = [(max(k - 1, 0), k, min(k + 1, 49)) for k in range(50)]
    results = []
    for batch in (1, 7, 64):
        ball = CodedBall()
        out = tmp_path / f"b{batch}.jsonl"
        assert detect_video(coded, out, NoPlayers(), ball, batch=batch) == 50
        assert ball.read == expected
        assert ball.index == expected
        _, records = read_detections(out)
        assert [(round(r.ball.u), round(r.ball.v), round(r.ball.conf * 100)) for r in records] == expected
        results.append(records)
    assert results[0] == results[1] == results[2]


def test_cabecera_meta_y_aviso_de_fps(coded, tmp_path, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detect_video(coded, tmp_path / "a.jsonl", NoPlayers())
    header, _ = read_detections(tmp_path / "a.jsonl")
    assert (header.fps, header.image_size, header.meta) == (25.0, (192, 16), {})

    class Variable(VideoReader):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            object.__setattr__(self.info, "avg_fps", Fraction(24))

    monkeypatch.setattr(dt, "VideoReader", Variable)
    with pytest.warns(UserWarning, match="fps"):
        detect_video(coded, tmp_path / "b.jsonl", NoPlayers(), meta={"detector": "falso"})
    header, _ = read_detections(tmp_path / "b.jsonl")
    assert header.meta == {"detector": "falso"}


# SC4

class ColorLog:
    """Jugadores o pelota que apuntan la media por canal y los flags de cada imagen recibida."""

    window = 3

    def __init__(self, role: str, pixel_format: str) -> None:
        self.role, self.pixel_format = role, pixel_format
        self.seen: list[tuple[np.ndarray, bool, bool]] = []

    def detect(self, items):
        images = [f.image for it in items for f in (it if self.role == "pelota" else (it,))]
        self.seen += [(im.mean(axis=(0, 1)), im.flags["C_CONTIGUOUS"], im.flags.writeable)
                      for im in images]
        return [None if self.role == "pelota" else [] for _ in items]


@pytest.fixture(scope="module")
def red(tmp_path_factory):
    require_ffmpeg()
    return gen_color_video(tmp_path_factory.mktemp("red") / "red.mp4", "red", "320x180", 1)


@pytest.mark.parametrize("ball_format", ["rgb24", "bgr24"])
@pytest.mark.parametrize("player_format", ["rgb24", "bgr24"])
def test_sc4_orden_de_canales(red, tmp_path, player_format, ball_format):
    players, ball = ColorLog("jugadores", player_format), ColorLog("pelota", ball_format)
    assert detect_video(red, tmp_path / "d.jsonl", players, ball) == 25
    for detector, n in ((players, 25), (ball, 75)):
        assert len(detector.seen) == n
        channel = 0 if detector.pixel_format == "rgb24" else 2
        for mean, contiguous, writeable in detector.seen:
            assert mean[channel] >= 200
            assert max(mean[c] for c in range(3) if c != channel) <= 50
            assert contiguous
            assert not writeable


# SC5

@pytest.mark.parametrize("name", ["d.jsonl", "d.jsonl.gz"])
def test_sc5_sin_pelota_y_sin_keypoints(coded, tmp_path, name):
    boxes = [[] if k == 7 else [PlayerDetection(bbox=(1.0 + k, 2.0, 30.0 + k, 40.0), conf=0.75)]
             for k in range(50)]

    class Boxes(NoPlayers):
        def detect(self, frames):
            return [boxes[f.index] for f in frames]

    out = tmp_path / name
    assert detect_video(coded, out, Boxes()) == 50
    assert (out.read_bytes()[:2] == b"\x1f\x8b") == name.endswith(".gz")
    _, records = read_detections(out)
    assert [r.players for r in records] == boxes
    assert all(r.ball is None for r in records)
    assert all(p.keypoints is None for r in records for p in r.players)
    assert records[7].players == []
    assert list(tmp_path.iterdir()) == [out]


# SC6 (salida)

@pytest.mark.parametrize("mode", FAULTS)
@pytest.mark.parametrize("role", ROLES)
def test_sc6_no_escribe_la_salida(coded, tmp_path, role, mode):
    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(
        out, lambda: detect_video(coded, out, *faulty_pair(role, mode), batch=8), DetectError)
    assert_detect_error(error, role, mode)


# SC7

def fake_reader(monkeypatch, tmp_path, **env) -> Path:
    """`detect_video` sobre los dobles de ffmpeg y ffprobe (320x180, 25 fps)."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(dt, "VideoReader", functools.partial(
        VideoReader, ffmpeg=str(FAKES / "fake_ffmpeg.py"), ffprobe=str(FAKES / "fake_ffprobe.py")))
    source = tmp_path / "falso.mp4"
    source.write_bytes(b"\x00\x00\x00\x08ftyp")  # MP4 entero de una sola caja vacía
    return source


def test_sc7_tuberia_cortada(monkeypatch, tmp_path):
    source = fake_reader(monkeypatch, tmp_path, FAKE_FFMPEG_FRAMES="3", FAKE_FFMPEG_PARTIAL="1")
    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(out, lambda: detect_video(source, out, NoPlayers(), batch=2), VideoError)
    assert "a mitad del fotograma 3" in str(error)


@pytest.mark.parametrize(("suffix", "options"), [(".mp4", ["-movflags", "+faststart"]), (".mkv", [])])
def test_sc7_fichero_cortado(tmp_path, suffix, options):
    require_ffmpeg()
    whole = tmp_path / f"entero{suffix}"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=640x360:rate=25", "-t", "3", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", *options, str(whole)],
        check=True,
    )
    assert detect_video(whole, tmp_path / "entero.jsonl", NoPlayers()) == 75
    cut = tmp_path / f"cortado{suffix}"
    data = whole.read_bytes()
    cut.write_bytes(data[: len(data) // 2])
    with VideoReader(cut) as r:
        n = len(list(r))
        assert r.truncated
    assert 0 < n < 75
    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(out, lambda: detect_video(cut, out, NoPlayers()), VideoError)
    assert f"cortado tras el fotograma {n - 1}" in str(error)
    assert cut.name in str(error)
    assert "partial file" in str(error) or "File ended prematurely" in str(error)


# SC7b, SC7c, SC7d

CONTAINERS = {
    "faststart": ("mp4", ["-movflags", "+faststart"]),
    "fragmentado": ("mp4", ["-movflags", "+frag_keyframe+empty_moov"]),
    "avi": ("avi", []),
}
CUTS = (0.40, 0.55, 0.70, 0.85, "paquete")


def gen_av_video(path: Path | str, options: list[str], stdout=None) -> None:
    """`testsrc` 320x180 a 25 fps, 6 s, GOP de 25 y audio AAC."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=320x180:rate=25", "-f", "lavfi", "-i", "sine=sample_rate=44100", "-t", "6",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac",
         *options, str(path)],
        check=True, stdout=stdout,
    )


def packet_end(path: Path, fraction: float) -> int:
    """Final (`pos + size`) del paquete de vídeo que acaba más cerca de `fraction` del fichero."""
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pos,size",
         "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    target = fraction * path.stat().st_size
    ends = [int(p["pos"]) + int(p["size"]) for p in json.loads(raw)["packets"]]
    return min(ends, key=lambda end: abs(end - target))


@pytest.fixture(scope="module")
def av_videos(tmp_path_factory):
    require_ffmpeg()
    d = tmp_path_factory.mktemp("av")
    videos = {}
    for name, (suffix, options) in CONTAINERS.items():
        videos[name] = d / f"{name}.{suffix}"
        gen_av_video(videos[name], options)
    return videos


@pytest.mark.filterwarnings("ignore:fps medio")  # el MP4 fragmentado declara otro fps medio
@pytest.mark.parametrize("name", CONTAINERS)
def test_sc7b_fichero_entero(av_videos, tmp_path, name):
    with VideoReader(av_videos[name]) as r:
        assert r.end_checkable
        assert len(list(r)) == 150
        assert r.truncated is False
    assert detect_video(av_videos[name], tmp_path / "d.jsonl", NoPlayers()) == 150


@pytest.mark.filterwarnings("ignore:fps medio")
@pytest.mark.parametrize("cut_at", CUTS)
@pytest.mark.parametrize("name", CONTAINERS)
def test_sc7b_fichero_cortado(av_videos, tmp_path, name, cut_at):
    whole = av_videos[name]
    data = whole.read_bytes()
    size = packet_end(whole, 0.60) if cut_at == "paquete" else int(len(data) * cut_at)
    cut = tmp_path / f"cortado{whole.suffix}"
    cut.write_bytes(data[:size])
    assert_cut_detected(cut, tmp_path)


def audio_video_boundary(path: Path, fraction: float) -> int:
    """Final del paquete de audio seguido de uno de vídeo más cercano a `fraction` del fichero."""
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "packet=codec_type,pos,size", "-of", "json",
         str(path)], check=True, capture_output=True, text=True).stdout
    packets = sorted(json.loads(raw)["packets"], key=lambda p: int(p["pos"]))
    target = fraction * path.stat().st_size
    ends = [int(a["pos"]) + int(a["size"]) for a, b in itertools.pairwise(packets)
            if (a["codec_type"], b["codec_type"]) == ("audio", "video")]
    return min(ends, key=lambda end: abs(end - target))


def test_sc7b_faststart_cortado_sin_mensaje(av_videos, tmp_path):
    """Entre un paquete de audio y uno de vídeo ffmpeg 9.0.2 no avisa: lo ve sólo la estructura."""
    whole = av_videos["faststart"]
    cut = tmp_path / "cortado.mp4"
    cut.write_bytes(whole.read_bytes()[:audio_video_boundary(whole, 0.60)])
    assert_cut_detected(cut, tmp_path)


def assert_cut_detected(cut: Path, tmp_path: Path) -> None:
    with VideoReader(cut) as r:
        n = len(list(r))
    assert 0 < n < 150
    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(out, lambda: detect_video(cut, out, NoPlayers()), VideoError)
    assert f"cortado tras el fotograma {n - 1} " in str(error)
    assert cut.name in str(error)


UNCHECKABLE = {
    "flv": ("v.flv", ["-f", "flv"]),
    "mpegts": ("v.ts", ["-f", "mpegts"]),
    "avi-por-tuberia": ("v.avi", ["-f", "avi"]),
    "mpegts-llamado-mp4": ("v.mp4", ["-f", "mpegts"]),
}


@pytest.mark.parametrize("name", UNCHECKABLE)
def test_sc7c_final_no_comprobable(tmp_path, name):
    require_ffmpeg()
    filename, options = UNCHECKABLE[name]
    video = tmp_path / filename
    if name == "avi-por-tuberia":
        with video.open("wb") as f:
            gen_av_video("-", options, stdout=f)
    else:
        gen_av_video(video, options)
    with VideoReader(video) as r:
        assert r.end_checkable is False
        assert len(list(r)) > 0

    calls = []

    class Counted(NoPlayers):
        def detect(self, frames):
            calls.append(len(frames))
            return super().detect(frames)

    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(out, lambda: detect_video(video, out, Counted()), VideoError)
    assert "no se puede comprobar" in str(error)
    assert filename in str(error)
    assert calls == []


def test_sc7d_lista_de_edicion_se_admite(av_videos, tmp_path):
    trimmed = tmp_path / "recortado.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", "1.5", "-i",
         str(av_videos["faststart"]), "-c", "copy", str(trimmed)], check=True)
    with VideoReader(trimmed) as r:
        assert r.end_checkable
        n = len(list(r))
        assert r.truncated is False
    assert detect_video(trimmed, tmp_path / "d.jsonl", NoPlayers()) == n > 0


# SC8

class Interrupted(NoPlayers):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def detect(self, frames):
        self.calls += 1
        if self.calls % 3 == 0:
            raise KeyboardInterrupt
        return super().detect(frames)


def test_sc8_interrupcion(coded, tmp_path):
    out = tmp_path / "out" / "d.jsonl"
    check_fails(out, lambda: detect_video(coded, out, Interrupted()), KeyboardInterrupt)


def test_sc8_video_sin_fotogramas(monkeypatch, tmp_path):
    source = fake_reader(monkeypatch, tmp_path, FAKE_FFMPEG_FRAMES="0")
    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(out, lambda: detect_video(source, out, NoPlayers()), VideoError)
    assert "no tiene fotogramas" in str(error)


def test_sc8_directorio_de_salida_inexistente(coded, tmp_path):
    with pytest.raises(OSError):
        detect_video(coded, tmp_path / "no" / "d.jsonl", NoPlayers())
    assert list(tmp_path.iterdir()) == []


def test_sc8_salida_igual_al_origen(coded, tmp_path):
    source = tmp_path / "v.mp4"
    source.write_bytes(coded.read_bytes())
    link = tmp_path / "enlace.jsonl"
    link.symlink_to(source)
    for out in (source, link):
        with pytest.raises(ValueError, match="origen"):
            detect_video(source, out, NoPlayers())
    assert source.read_bytes() == coded.read_bytes()
    assert sorted(tmp_path.iterdir()) == sorted([source, link])


def test_sc8_salida_que_es_un_directorio(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("se abrió el vídeo")

    monkeypatch.setattr(dt, "VideoReader", forbidden)
    out = tmp_path / "d.jsonl"
    out.mkdir()
    with pytest.raises(ValueError, match="fichero normal"):
        detect_video(tmp_path / "v.mp4", out, NoPlayers())
    assert list(tmp_path.iterdir()) == [out]
    assert list(out.iterdir()) == []


# SC12

def person(k: int | None = 17, d: int | None = 4, track_id: int | None = 1) -> PlayerDetection:
    """Jugador con `k` keypoints y descriptor de `d` valores (`None`: sin ellos)."""
    return PlayerDetection(
        bbox=(10.0, 20.0, 30.0, 80.0), conf=0.9,
        keypoints=None if k is None else [(1.0, 2.0, 0.5)] * k,
        embedding=None if d is None else [0.5] * d, track_id=track_id)


class Script:
    """Jugadores dictados por fotograma: `rows(index)`."""

    pixel_format = "rgb24"

    def __init__(self, rows) -> None:
        self.rows = rows

    def detect(self, frames):
        return [self.rows(f.index) for f in frames]


def at_19(before: list, bad: list):
    return Script(lambda k: bad if k == 19 else before)


SHAPE_FAULTS = {
    "16-tras-17": (at_19([person()], [person(k=16)]), ["16 keypoints", "17"]),
    "vacio-tras-17": (at_19([person()], [person(k=0)]), ["0 keypoints", "17"]),
    "17-tras-vacio": (at_19([person(k=0)], [person()]), ["17 keypoints", "eran 0"]),
    "descriptor-3-tras-4": (at_19([person()], [person(d=3)]), ["descriptor de 3", "eran 4"]),
    "k-distinto-en-el-fotograma": (at_19([person()], [person(), person(k=16)]), ["16 keypoints", "17"]),
    "track-id-grande": (at_19([person()], [person(track_id=2**63)]), ["int64", str(2**63)]),
    "track-id-pequeno": (at_19([person()], [person(track_id=-2**63 - 1)]), ["int64", str(-2**63 - 1)]),
}


@pytest.mark.parametrize("name", SHAPE_FAULTS)
def test_sc12_forma_constante(monkeypatch, tmp_path, name):
    players, texts = SHAPE_FAULTS[name]
    source = fake_reader(monkeypatch, tmp_path, FAKE_FFMPEG_FRAMES="24")
    out = tmp_path / "out" / "d.jsonl"
    error = check_fails(out, lambda: detect_video(source, out, players, batch=8), DetectError)
    assert "fotograma 19: " in str(error)
    for text in texts:
        assert text in str(error)


def test_sc12_controles_que_si_se_escriben(monkeypatch, tmp_path):
    source = fake_reader(monkeypatch, tmp_path, FAKE_FFMPEG_FRAMES="24")
    extremes = [person(k=None, d=None, track_id=2**63 - 1), person(track_id=-2**63)]
    passes = {
        "mezcla": Script(lambda k: extremes if k % 2 else [person(), person(k=None, d=None)]),
        "otro-k": Script(lambda k: [person(k=16, d=3)]),  # K y D son de la pasada
    }
    for name, players in passes.items():
        out = tmp_path / f"{name}.jsonl"
        assert detect_video(source, out, players, batch=8) == 24
        columns = read_detection_columns(out)
        assert columns.keypoints.shape[1:] == ((17, 3) if name == "mezcla" else (16, 3))
        assert columns.embedding.shape[1] == (4 if name == "mezcla" else 3)


# SC13

def bad_value(target: str, value: float):
    """(jugadores, pelota) con `value` en `target` sólo en el fotograma 19."""
    def players(k):
        bbox, conf = [10.0, 20.0, 30.0, 80.0], 0.9
        if k == 19 and target.startswith("bbox"):
            bbox[int(target[-1])] = value
        elif k == 19 and target == "conf":
            conf = value
        return [PlayerDetection(bbox=tuple(bbox), conf=conf)]

    class Ball(WindowLog):
        def detect(self, windows):
            out = []
            for w in windows:
                ball = {"u": 1.0, "v": 2.0, "conf": 0.5}
                if w[1].index == 19 and target.startswith("ball."):
                    ball[target[5:]] = value
                out.append(BallDetection(**ball))
            return out

    return Script(players), Ball(3)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("target", ["bbox0", "bbox1", "bbox2", "bbox3", "conf",
                                    "ball.u", "ball.v", "ball.conf"])
def test_sc13_valor_no_finito(target, value):
    with pytest.raises(DetectError, match="fotograma 19: "):
        list(detect_frames(frames_of(24), *bad_value(target, value), batch=8))


def test_sc13_formato_de_la_pelota_antes_de_leer():
    def untouchable():
        raise AssertionError("se leyó un fotograma")
        yield

    class GrayBall(WindowLog):
        pixel_format = "gray"

    with pytest.raises(ValueError, match="pelota"):
        detect_frames(untouchable(), NoPlayers(), GrayBall(3))


# SC14

class CountingBall:
    """Pelota con estado: `u` = centros seguidos vistos; se reinicia como manda el contrato."""

    window = 3
    pixel_format = "rgb24"

    def __init__(self) -> None:
        self.last, self.count = None, 0

    def detect(self, windows):
        out = []
        for w in windows:
            index = w[1].index
            if self.last is None or index != self.last + 1:
                self.count = 0
            self.last, self.count = index, self.count + 1
            out.append(BallDetection(float(self.count), 0.0, 1.0))
        return out


def test_sc14_detector_con_estado_entre_videos():
    ball = CountingBall()
    first, other, again = (list(detect_frames(frames_of(n), NoPlayers(), ball, batch=8))
                           for n in (20, 11, 20))
    assert first == again
    assert [r.ball.u for r in (first[0], other[0], again[0])] == [1.0, 1.0, 1.0]
    assert [r.ball.u for r in first] == [float(k + 1) for k in range(20)]
    # una pasada que falla a mitad (la pelota ya ha visto 0..15) no contamina la siguiente
    with pytest.raises(DetectError, match="fotogramas 16-23"):
        list(detect_frames(frames_of(40), Faulty("jugadores", "lanza"), ball, batch=8))
    assert (ball.last, ball.count) == (15, 16)  # se quedó con estado a medias
    for batch in (1, 7):
        assert list(detect_frames(frames_of(20), NoPlayers(), ball, batch=batch)) == first


class Gray(NoPlayers):
    def __init__(self) -> None:
        super().__init__("gray")


@pytest.mark.parametrize(("players", "ball", "batch"), [
    (NoPlayers(), None, 0),
    (NoPlayers(), WindowLog(2), 8),
    (NoPlayers(), WindowLog(0), 8),
    (Gray(), None, 8),
])
def test_sc8_configuracion_no_valida_sin_abrir_el_video(monkeypatch, tmp_path, players, ball, batch):
    def forbidden(*args, **kwargs):
        raise AssertionError("se abrió el vídeo")

    monkeypatch.setattr(dt, "VideoReader", forbidden)
    with pytest.raises(ValueError):
        detect_video(tmp_path / "v.mp4", tmp_path / "d.jsonl", players, ball, batch=batch)
    assert list(tmp_path.iterdir()) == []
