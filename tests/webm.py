"""Escritor WebM mínimo (EBML en Python puro, sólo stdlib) para el vídeo de prueba del reproductor web (T-053).

Empaqueta trozos VP8 ya codificados (los da `VideoEncoder` de WebCodecs en el propio Chromium) en un fichero con
`Duration`, `Cues` y un `Cluster` por fotograma clave, para que `<video>` pueda buscar con fiabilidad.

Los tamaños de elemento son vint de 8 bytes y `SeekPosition`/`CueClusterPosition` uint de 8 bytes: así el tamaño de
`SeekHead` y `Cues` no depende de los valores y las posiciones (relativas al inicio de los datos de `Segment`) se
calculan en una sola pasada. Los bytes salen sólo de los argumentos: dos llamadas iguales dan el mismo fichero.
"""

from __future__ import annotations

import struct
from pathlib import Path

ID_EBML = bytes.fromhex("1A45DFA3")
ID_SEGMENT = bytes.fromhex("18538067")
ID_SEEKHEAD = bytes.fromhex("114D9B74")
ID_SEEK = bytes.fromhex("4DBB")
ID_SEEKID = bytes.fromhex("53AB")
ID_SEEKPOSITION = bytes.fromhex("53AC")
ID_INFO = bytes.fromhex("1549A966")
ID_TIMESTAMPSCALE = bytes.fromhex("2AD7B1")
ID_DURATION = bytes.fromhex("4489")
ID_MUXINGAPP = bytes.fromhex("4D80")
ID_WRITINGAPP = bytes.fromhex("5741")
ID_TRACKS = bytes.fromhex("1654AE6B")
ID_TRACKENTRY = bytes.fromhex("AE")
ID_TRACKNUMBER = bytes.fromhex("D7")
ID_TRACKUID = bytes.fromhex("73C5")
ID_TRACKTYPE = bytes.fromhex("83")
ID_CODECID = bytes.fromhex("86")
ID_DEFAULTDURATION = bytes.fromhex("23E383")
ID_FLAGLACING = bytes.fromhex("9C")
ID_VIDEO = bytes.fromhex("E0")
ID_PIXELWIDTH = bytes.fromhex("B0")
ID_PIXELHEIGHT = bytes.fromhex("BA")
ID_CUES = bytes.fromhex("1C53BB6B")
ID_CUEPOINT = bytes.fromhex("BB")
ID_CUETIME = bytes.fromhex("B3")
ID_CUETRACKPOSITIONS = bytes.fromhex("B7")
ID_CUETRACK = bytes.fromhex("F7")
ID_CUECLUSTERPOSITION = bytes.fromhex("F1")
ID_CLUSTER = bytes.fromhex("1F43B675")
ID_TIMESTAMP = bytes.fromhex("E7")
ID_SIMPLEBLOCK = bytes.fromhex("A3")
ID_EBMLVERSION = bytes.fromhex("4286")
ID_EBMLREADVERSION = bytes.fromhex("42F7")
ID_EBMLMAXIDLENGTH = bytes.fromhex("42F2")
ID_EBMLMAXSIZELENGTH = bytes.fromhex("42F3")
ID_DOCTYPE = bytes.fromhex("4282")
ID_DOCTYPEVERSION = bytes.fromhex("4287")
ID_DOCTYPEREADVERSION = bytes.fromhex("4285")


def _vint8(n: int) -> bytes:
    """Tamaño de elemento en 8 bytes (marcador 0x01 + 7 bytes)."""
    return b"\x01" + n.to_bytes(7, "big")


def _elem(eid: bytes, payload: bytes) -> bytes:
    return eid + _vint8(len(payload)) + payload


def _uint(eid: bytes, v: int) -> bytes:
    return _elem(eid, v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big"))


def _uint8(eid: bytes, v: int) -> bytes:
    return _elem(eid, v.to_bytes(8, "big"))


def _string(eid: bytes, s: str) -> bytes:
    return _elem(eid, s.encode("ascii"))


def _float64(eid: bytes, v: float) -> bytes:
    return _elem(eid, struct.pack(">d", v))


def write_webm(path, chunks, width: int, height: int, fps: float, n_frames: int) -> None:
    """Escribe `path` con `chunks` = lista de `(bytes, es_clave)`, uno por fotograma, a `fps` constantes.

    Un `Cluster` por fotograma clave; el primer trozo debe ser clave. El tiempo del fotograma `i` es
    `round(i * 1000 / fps)` ms.
    """
    if len(chunks) != n_frames or n_frames < 1:
        raise ValueError(f"se esperaban {n_frames} trozos, hay {len(chunks)}")
    if not chunks[0][1]:
        raise ValueError("el primer trozo debe ser un fotograma clave")
    ms = [round(i * 1000.0 / fps) for i in range(n_frames)]

    # Agrupa por fotograma clave: cada grupo es un clúster.
    groups: list[list[int]] = []
    for i, (_, key) in enumerate(chunks):
        if key:
            groups.append([])
        groups[-1].append(i)

    clusters = []
    for idx in groups:
        t0 = ms[idx[0]]
        body = _uint(ID_TIMESTAMP, t0)
        for i in idx:
            data, key = chunks[i]
            rel = ms[i] - t0
            if not 0 <= rel <= 32767:
                raise ValueError("tiempo relativo fuera de int16")
            block = b"\x81" + struct.pack(">h", rel) + (b"\x80" if key else b"\x00") + bytes(data)
            body += _elem(ID_SIMPLEBLOCK, block)
        clusters.append(_elem(ID_CLUSTER, body))

    info = _elem(ID_INFO, (
        _uint(ID_TIMESTAMPSCALE, 1_000_000)
        + _float64(ID_DURATION, n_frames * 1000.0 / fps)
        + _string(ID_MUXINGAPP, "padel-analytics tests/webm.py")
        + _string(ID_WRITINGAPP, "padel-analytics tests/webm.py")
    ))
    video = _elem(ID_VIDEO, _uint(ID_PIXELWIDTH, width) + _uint(ID_PIXELHEIGHT, height))
    tracks = _elem(ID_TRACKS, _elem(ID_TRACKENTRY, (
        _uint(ID_TRACKNUMBER, 1)
        + _uint(ID_TRACKUID, 1)
        + _uint(ID_TRACKTYPE, 1)
        + _string(ID_CODECID, "V_VP8")
        + _uint(ID_DEFAULTDURATION, round(1e9 / fps))
        + _uint(ID_FLAGLACING, 0)
        + video
    )))

    def seek(target_id: bytes, pos: int) -> bytes:
        return _elem(ID_SEEK, _elem(ID_SEEKID, target_id) + _uint8(ID_SEEKPOSITION, pos))

    def cues_for(positions: list[int]) -> bytes:
        points = b""
        for idx, pos in zip(groups, positions, strict=True):
            points += _elem(ID_CUEPOINT, _uint(ID_CUETIME, ms[idx[0]]) + _elem(ID_CUETRACKPOSITIONS, (
                _uint(ID_CUETRACK, 1) + _uint8(ID_CUECLUSTERPOSITION, pos)
            )))
        return _elem(ID_CUES, points)

    # Tamaños independientes de los valores (vint de 8 bytes, uint de 8 bytes) -> una sola pasada.
    seekhead_len = len(_elem(ID_SEEKHEAD, seek(ID_INFO, 0) + seek(ID_TRACKS, 0) + seek(ID_CUES, 0)))
    cues_len = len(cues_for([0] * len(groups)))
    pos_info = seekhead_len
    pos_tracks = pos_info + len(info)
    pos_cues = pos_tracks + len(tracks)
    pos = pos_cues + cues_len
    cluster_pos = []
    for c in clusters:
        cluster_pos.append(pos)
        pos += len(c)
    seekhead = _elem(ID_SEEKHEAD, seek(ID_INFO, pos_info) + seek(ID_TRACKS, pos_tracks) + seek(ID_CUES, pos_cues))
    cues = cues_for(cluster_pos)
    assert len(seekhead) == seekhead_len and len(cues) == cues_len

    ebml = _elem(ID_EBML, (
        _uint(ID_EBMLVERSION, 1)
        + _uint(ID_EBMLREADVERSION, 1)
        + _uint(ID_EBMLMAXIDLENGTH, 4)
        + _uint(ID_EBMLMAXSIZELENGTH, 8)
        + _string(ID_DOCTYPE, "webm")
        + _uint(ID_DOCTYPEVERSION, 2)
        + _uint(ID_DOCTYPEREADVERSION, 2)
    ))
    segment = _elem(ID_SEGMENT, seekhead + info + tracks + cues + b"".join(clusters))
    Path(path).write_bytes(ebml + segment)
