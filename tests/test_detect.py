"""T-030: contrato de detectores y paso de vídeo a `detections.jsonl` (`padel.detection.detect`)."""

from __future__ import annotations

import weakref

import numpy as np
import pytest
from detect_scenarios import NoPlayers, one_player

from padel.detection.detect import DetectError, detect_frames
from padel.types import BallDetection, PlayerDetection
from padel.video import Frame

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
