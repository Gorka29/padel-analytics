"""Cortes de vídeo por rally (T-264, ADR-030): plan puro de fotogramas y exportación con ffmpeg.

Etapa de exportación fuera de `analytics`/`tracking` (el análisis no abre vídeo). Lee los rallies de T-026
(directos o dentro del informe de partido de T-015), planifica un rango de fotogramas por rally con un margen
configurable y corta un clip por rally llamando a `ffmpeg` por `subprocess` (argv en lista, sin shell).
Biblioteca estándar + `padel.video` + `padel.analytics.report` (`validate_report`); de forma indirecta carga numpy.

Supuesto: el `t` de los rallies es el tiempo del vídeo desde su primer fotograma (`index / fps`, T-032), es
decir, el vídeo es el mismo que pasó por detect. Vídeo de fps constante y un paquete por fotograma; si no, los
fotogramas son nominales (la comprobación posterior del recuento de cada clip lo vigila).

Fotograma de un instante `x`: `floor(x * fps + 1/2)`, con `x` exacto como `Fraction(repr(float))` y el fps
exacto del vídeo. Se re-codifica (`-c copy` empezaría en el fotograma clave anterior).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

from padel.analytics.report import REPORT_KIND, validate_report
from padel.video import VideoError, count_frames, probe

SCHEMA_VERSION = "1.0"
KIND = "padel.rally_clips"
INDEX_NAME = "clips.json"
DEFAULT_BEFORE_S = 2.0
DEFAULT_AFTER_S = 2.0
DEFAULT_VCODEC = "libx264"
DEFAULT_CRF = 18
DEFAULT_PRESET = "veryfast"
DEFAULT_TIMEOUT_S = 600.0
_MAX_FPS = 240


class ClipError(RuntimeError):
    """Fallo al cortar un clip o al comprobarlo (el mensaje lleva el número de clip y la causa)."""


def _is_num(v: object) -> bool:
    if not isinstance(v, int | float) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # entero demasiado grande para float
        return False


def _all_finite(v: object) -> bool:
    """False si hay algún NaN/Infinity (o entero inconvertible a float) en `v`, a cualquier profundidad."""
    if isinstance(v, dict):
        return all(_all_finite(x) for x in v.values())
    if isinstance(v, list):
        return all(_all_finite(x) for x in v)
    if isinstance(v, float | int) and not isinstance(v, bool):
        return _is_num(v)
    return True


def load_rallies(path: str | Path) -> list[dict]:
    """Rallies de un JSON: informe de partido (T-015) o salida de `rallies_to_dict`. `ValueError` si no sirve."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"no se puede leer {path}: {e}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON ilegible en {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: se esperaba un objeto JSON, no {type(data).__name__}")  # noqa: TRY004
    if data.get("kind") == REPORT_KIND:
        validate_report(data)
        section = data["ball"]["rallies"]
        if section is None:
            reason = next((e["reason"] for e in data["missing"] if e["path"] == "/ball/rallies"), "desconocido")
            raise ValueError(f"el informe no tiene rallies (ball.rallies es null: {reason})")
        rallies = section["rallies"]
    else:
        rallies = data.get("rallies")
        if not isinstance(rallies, list):
            raise ValueError(f"{path}: sin lista 'rallies' (ni informe de partido ni salida de rallies)")
    for i, r in enumerate(rallies):
        if not isinstance(r, dict):
            raise ValueError(f"rally {i}: se esperaba un objeto")  # noqa: TRY004
        s, e = r.get("start"), r.get("end")
        if not (_is_num(s) and _is_num(e)):
            raise ValueError(f"rally {i}: 'start' y 'end' deben ser números finitos")
        if not _all_finite(r):
            raise ValueError(f"rally {i}: contiene NaN, Infinity o un número fuera de rango (el índice no los admite)")
        if not 0 <= s <= e:
            raise ValueError(f"rally {i}: se exige 0 <= start <= end (start={s}, end={e})")
    return rallies


def parse_fps(text: str) -> Fraction:
    """fps como texto `Fraction` (`25`, `30000/1001`), con 0 < fps <= 240. `ValueError` si no."""
    try:
        f = Fraction(str(text))
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"--fps no válido: {text!r}") from e
    if not 0 < f <= _MAX_FPS:
        raise ValueError(f"--fps fuera de rango (0 < fps <= {_MAX_FPS}): {text!r}")
    return f


def _exact(x: float) -> Fraction:
    return Fraction(repr(float(x)))


def _frame(x: Fraction, fps: Fraction) -> int:
    return math.floor(x * fps + Fraction(1, 2))


def _check_margin(name: str, v: float) -> None:
    if not _is_num(v) or v < 0:
        raise ValueError(f"{name} debe ser un número finito >= 0 (s): {v!r}")


def plan_clips(
    rallies: list[dict],
    fps: Fraction,
    n_frames: int | None,
    before_s: float,
    after_s: float,
    video: str | Path,
    encoder: dict | None = None,
    *,
    avg_fps: Fraction | None = None,
) -> dict:
    """Plan puro (sin ffmpeg ni disco): rango de fotogramas y orden de ffmpeg por rally.

    `n_frames=None` (sin ffprobe): el final no se recorta (`clipped_end` y `video.n_frames` son `null`)."""
    _check_margin("--before", before_s)
    _check_margin("--after", after_s)
    enc = {"vcodec": DEFAULT_VCODEC, "crf": DEFAULT_CRF, "preset": DEFAULT_PRESET, "audio": True}
    enc.update(encoder or {})
    if n_frames is not None and n_frames < 1:
        raise ValueError("el vídeo no tiene fotogramas")
    src = Path(video).resolve()
    before, after = _exact(before_s), _exact(after_s)
    order = sorted(range(len(rallies)), key=lambda i: (rallies[i]["start"], rallies[i]["end"], i))
    width = max(3, len(str(len(order))))
    clips = []
    for k, idx in enumerate(order, start=1):
        r = rallies[idx]
        start, end = _exact(r["start"]), _exact(r["end"])
        start_frame, end_frame = _frame(start, fps), _frame(end, fps)
        if n_frames is not None and start_frame > n_frames - 1:
            raise ValueError(
                f"rally {idx}: empieza en el fotograma {start_frame}, fuera del vídeo ({n_frames} fotogramas)"
            )
        first, last = _frame(start - before, fps), _frame(end + after, fps)
        clipped_start = first < 0
        first = max(first, 0)
        clipped_end: bool | None = None
        if n_frames is not None:
            clipped_end = last > n_frames - 1
            last = min(last, n_frames - 1)
        n = last - first + 1
        name = f"rally_{k:0{width}d}.mp4"
        clips.append({
            "clip": k, "file": name, "source_index": idx, "rally": r,
            "start_frame": start_frame, "end_frame": end_frame, "first_frame": first, "last_frame": last,
            "n_frames": n, "t_first_s": float(first / fps), "t_last_s": float(last / fps),
            "clipped_start": clipped_start, "clipped_end": clipped_end,
            "command": _command(src, name, first, n, fps, enc),
        })
    return {
        "schema_version": SCHEMA_VERSION, "kind": KIND, "cut": False,
        "video": {"name": src.name, "fps": str(fps), "avg_fps": None if avg_fps is None else str(avg_fps),
                  "n_frames": n_frames},
        "margins": {"before_s": float(before_s), "after_s": float(after_s)},
        "encoder": enc, "clips": clips,
    }


def _command(src: Path, name: str, first: int, n: int, fps: Fraction, enc: dict) -> list[str]:
    seek = Fraction(2 * first - 1, 2) / fps if first > 0 else Fraction(0)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", "0" if first == 0 else f"{float(seek):.6f}", "-i", str(src), "-map", "0:v:0"]
    if enc["audio"]:
        cmd += ["-map", "0:a:0?", "-af", f"atrim=duration={float(Fraction(n) / fps):.6f}", "-c:a", "aac"]
    else:
        cmd += ["-an"]
    cmd += ["-frames:v", str(n), "-fps_mode", "passthrough", "-c:v", enc["vcodec"], "-preset", enc["preset"],
            "-crf", str(enc["crf"]), "-pix_fmt", "yuv420p", "-movflags", "+faststart", name]
    return cmd


def clips_json(plan: dict, *, cut: bool = False) -> str:
    """JSON canónico del índice (determinista: sin hora ni host, claves ordenadas, sin NaN)."""
    doc = dict(plan)
    doc["cut"] = cut
    return json.dumps(doc, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def write_index(plan: dict, out_dir: str | Path, *, cut: bool = False) -> Path:
    """Escribe `clips.json` (temporal + `os.replace`); crea `out_dir` si no existe."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    final = out / INDEX_NAME
    tmp = out / (INDEX_NAME + ".tmp")
    try:
        tmp.write_text(clips_json(plan, cut=cut), encoding="utf-8")
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


def _tail(text: str | bytes | None, lines: int = 5) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return "\n".join((text or "").strip().splitlines()[-lines:])


def cut_clips(
    plan: dict,
    out_dir: str | Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Path:
    """Corta todos los clips del plan en `out_dir` y escribe el índice con `cut: true`.

    Tras cada clip comprueba que su recuento de fotogramas es el del plan. Ante cualquier fallo borra lo que
    esta ejecución escribió (y el directorio si lo creó) y lanza `ClipError`."""
    out = Path(out_dir)
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        for c in plan["clips"]:
            label = f"clip {c['clip']} ({c['file']})"
            target = out / c["file"]
            argv = [ffmpeg, *c["command"][1:]]
            written.append(target)
            try:
                res = subprocess.run(
                    argv, cwd=out, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout_s, check=False
                )
            except FileNotFoundError as e:
                raise ClipError(f"{label}: no se pudo ejecutar {ffmpeg}: {e}") from e
            except subprocess.TimeoutExpired as e:
                raise ClipError(f"{label}: ffmpeg excedió {timeout_s}s") from e
            if res.returncode != 0:
                raise ClipError(f"{label}: ffmpeg terminó con código {res.returncode}: {_tail(res.stderr)}")
            try:
                got = count_frames(target, ffprobe=ffprobe)
            except VideoError as e:
                raise ClipError(f"{label}: no se pudo comprobar el clip: {e}") from e
            if got != c["n_frames"]:
                raise ClipError(f"{label}: tiene {got} fotogramas y el plan pedía {c['n_frames']}")
        return write_index(plan, out, cut=True)
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        (out / (INDEX_NAME + ".tmp")).unlink(missing_ok=True)
        if created:
            try:
                out.rmdir()
            except OSError:
                pass
        raise


def video_facts(
    video: str | Path, fps_arg: Fraction | None, *, ffprobe: str | None
) -> tuple[Fraction, int | None, Fraction | None, list[str]]:
    """`(fps, n_frames, avg_fps, avisos)` del vídeo.

    Con `ffprobe` (ruta o nombre) se lee el fps exacto y se cuentan los fotogramas; un `--fps` distinto es
    `ValueError`. Sin `ffprobe` hace falta `fps_arg` y `n_frames` es `None`."""
    if ffprobe is None:
        if fps_arg is None:
            raise ValueError(
                "sin ffprobe no se puede leer el fps del vídeo: pásalo con --fps (p. ej. 30000/1001)"
            )
        return fps_arg, None, None, []
    try:
        info = probe(video, ffprobe=ffprobe)
        n = count_frames(video, ffprobe=ffprobe)
    except VideoError as e:
        raise ValueError(str(e)) from e
    if fps_arg is not None and fps_arg != info.fps:
        raise ValueError(f"--fps {fps_arg} no casa con el fps del vídeo ({info.fps})")
    warnings = []
    if info.avg_fps is not None and info.avg_fps != info.fps:
        warnings.append(
            f"fps variable (r_frame_rate {info.fps}, avg_frame_rate {info.avg_fps}): los fotogramas son nominales"
        )
    return info.fps, n, info.avg_fps, warnings
