"""B-02: benchmark de tracking sobre las posiciones GT de PT100 (T-132). Sólo CPU y etiquetas, sin vídeo.

Entrada: un clip de PT100 (`pt100.Pt100Clip`), su identidad GT derivada (`gt_identity`) y las detecciones simuladas
(`simdet`). Salida: IDF1, HOTA, IDsw y MOTA con IC95 por bootstrap de bloques de 900 f, en metros con el umbral de
0,5 m de `padel.bench.tracking`, dentro de `extent` y con la identidad derivada (NO es identidad GT).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from padel.bench import gt_identity as gi
from padel.bench import manifest as manm
from padel.bench import pt100, simdet, stats, tracking
from padel.bench import result as resm
from padel.court import CourtCalibration
from padel.tracking.lens_input import prepare
from padel.tracking.players import PlayerTracker, ground_position
from padel.types import PLAYER_IDS, FrameDetections, team_of

MATCH_M = tracking.MATCH_THRESHOLD  # metros: el umbral del protocolo (0,5 m)
VIDEO_FRAMES = {"FinalF_1": 45934, "FinalM_1": 53953}  # a 30 fps (paper y duración del notebook, T-234)
IDSW_CAUSES = ("cambio_de_lado_gt_2s", "hueco_o_no4_1s", "par_lt_1.5m", "discontinuidad_gt_1s", "otro")
IDSW_SIDE_S = 2.0
IDSW_GAP_S = 1.0
IDSW_PAIR_M = 1.5
HOTA_NOTE = ("los IC de IDF1 y HOTA son condicionales: IDF1 con la biyección óptima de la secuencia completa y HOTA "
             "con su alineamiento global, ambos fijos en los remuestreos (recalcularlos sesga el IC al alza); IC "
             "percentil con corrección de sesgo (BC) SIN recorte: el punto puede quedar fuera del IC (en HOTA el IC es "
             "estrecho y el remuestreo sesgado al alza; ver `ci_diag` por métrica) y no autoriza a concluir diferencias. "
             "Exacta es la descomposición aditiva del IDF1, no el IC")
CONTROL_F_THRESHOLD = 0.95
CONTROL_F_KEY = "track_IDF1[excl15]"
CONTROL_C_THRESHOLD = 0.95
CONTROL_C_KEY = "track_IDF1[tramos,excl15]"
SUITE_PREFIX = "B-02-PT100"
MODEL_OURS = {"name": "padel-tracker", "kind": "model", "trained_on": [], "license": "LicenseRef-padel-own",
              "weights_sha256": None}


def is_ours(name: str) -> bool:
    """¿Es una fila de nuestro tracker (`padel-tracker` o `padel-tracker[...]`, T-259)?"""
    return name == MODEL_OURS["name"] or name.startswith(MODEL_OURS["name"] + "[")


def model_ours(swap_geo: bool | None = None, team_fix: bool = False) -> dict[str, Any]:
    """`MODEL_OURS`; con `swap_geo` (T-259) el nombre lleva el brazo: `padel-tracker[swap_geo=on|off]`; con `team_fix`
    (T-306) es `padel-tracker[team_fix=on]` (no se combinan)."""
    if team_fix:
        return {**MODEL_OURS, "name": f"{MODEL_OURS['name']}[team_fix=on]"}
    if swap_geo is None:
        return MODEL_OURS
    return {**MODEL_OURS, "name": f"{MODEL_OURS['name']}[swap_geo={'on' if swap_geo else 'off'}]"}


@dataclass
class Pred:
    ids: dict[int, np.ndarray]  # fotograma → ids (n,)
    xy: dict[int, np.ndarray]  # fotograma → posiciones (n, 2) en nuestra convención con el `b_y` del cálculo
    diag: dict[str, Any]


# ------------------------------------------------------------------------------------------------ predicciones


def _calibration(clip: pt100.Pt100Clip, b_y: float) -> tuple[CourtCalibration, Any]:
    calib = pt100.calibration(clip, b_y)
    try:
        cam = calib.camera()
    except ValueError:
        cam = None
    return calib, cam


def _inputs(clip: pt100.Pt100Clip, frames: list[FrameDetections], b_y: float):
    """`(calib, cam, frames, prep)` del análisis (T-270, ADR-033): con `clip.k1 ≠ 0` las detecciones pasan por
    `lens_input.prepare` y la calibración y la cámara son las de la vista sin distorsión; con `k1 = 0` son las de
    siempre (los mismos objetos)."""
    calib, cam = _calibration(clip, b_y)
    prep = prepare(frames, calib, clip.image_size if clip is not None else None)
    if prep.calib is not calib:
        calib = prep.calib
        try:
            cam = calib.camera()
        except ValueError:
            cam = None
    return calib, cam, prep.frames, prep


def _lens_diag(clip: pt100.Pt100Clip, prep) -> dict[str, Any]:
    """Diagnóstico de la lente: sólo con `k1 ≠ 0` (con `k1 = 0` el diagnóstico queda bit a bit como antes)."""
    if prep.calib.lens is None:
        return {}
    return {"lens_input": {"k1": float(clip.k1), "losses": asdict(prep.losses)}}


def track_ours(clip: pt100.Pt100Clip, frames: list[FrameDetections], b_y: float,
               tracker_kw: dict[str, Any] | None = None) -> Pred:
    """`PlayerTracker(calib, **tracker_kw)`; sin `tracker_kw`, el de parámetros por defecto (no se toca: criterio (f)
    de T-132). Mide la salida definitiva `result()`; lo que devuelve `update()` es provisional (T-258, ADR-025).
    `provisional_frames_changed` (diagnóstico, no métrica) cuenta los fotogramas en que `update()` difiere de
    `result()`; `tracker_config` es la configuración EFECTIVA leída de la instancia y `swaps` los intercambios
    retroactivos aplicados (T-259)."""
    calib, _, frames, prep = _inputs(clip, frames, b_y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tracker = PlayerTracker(calib, **(tracker_kw or {}))
    provisional = []
    n_none = n_det = 0
    for fd in frames:
        provisional.append(tracker.update(fd))
        for det in fd.players:
            n_det += 1
            n_none += ground_position(det, calib, tracker.cam) is None
    final = tracker.result()  # una sola vez, fuera del bucle (O(N²) si no)
    ids: dict[int, np.ndarray] = {}
    xy: dict[int, np.ndarray] = {}
    n_changed = 0
    for k, frame in enumerate(final.frames):
        got = [(i, final.positions[pid][k]) for i, pid in enumerate(PLAYER_IDS)
               if not np.isnan(final.positions[pid][k]).any()]
        ids[int(frame)] = np.array([i for i, _ in got], int)
        xy[int(frame)] = np.array([p for _, p in got], float).reshape(-1, 2)
        prov = [(i, p) for i, pid in enumerate(PLAYER_IDS) if (p := provisional[k][pid]) is not None]
        n_changed += not (len(prov) == len(got) and all(
            i == j and np.array_equal(np.asarray(p, float), q) for (i, p), (j, q) in zip(prov, got, strict=True)))
    diag = {"camera_recovered": tracker.cam is not None, "warnings": sorted({str(w.message) for w in caught}),
            "detections": n_det, "ground_position_none": n_none, "provisional_frames_changed": n_changed,
            "tracker_config": {"swap_geo": tracker.swap_geo, "appearance": tracker.appearance},
            "swaps": len(tracker.swaps),
            "side_changes": [{"frame": c.frame, "team": c.team, "new_side": c.new_side}
                             for c in final.side_changes]}
    if tracker.team_fix:  # claves nuevas sólo encendida (T-306): apagada, el diagnóstico es el de siempre
        diag["tracker_config"]["team_fix"] = True
        diag.update(team_fixes=len(tracker.team_fixes), team_relays=len(tracker.relays))
    diag.update(_lens_diag(clip, prep))
    return Pred(ids, xy, diag)


def track_external(clip: pt100.Pt100Clip, frames: list[FrameDetections], b_y: float) -> Pred:
    """Predicción de un tracker externo (`track_id` por detección): posición = `ground_position` de la detección de
    entrada con la misma calibración y punto de apoyo que nuestro tracker; sólo cambia la asociación."""
    calib, cam, frames, prep = _inputs(clip, frames, b_y)
    ids: dict[int, np.ndarray] = {}
    xy: dict[int, np.ndarray] = {}
    n_none = n_det = 0
    for fd in frames:
        keep_i, keep_p = [], []
        for det in fd.players:
            if det.track_id is None:
                continue
            n_det += 1
            p = ground_position(det, calib, cam)
            if p is None:
                n_none += 1
                continue
            keep_i.append(det.track_id)
            keep_p.append(p)
        ids[fd.frame] = np.array(keep_i, int)
        xy[fd.frame] = np.array(keep_p, float).reshape(-1, 2)
    return Pred(ids, xy, {"camera_recovered": cam is not None, "detections_with_track_id": n_det,
                          "ground_position_none": n_none, **_lens_diag(clip, prep)})


# ------------------------------------------------------------------------------------------------ zona ignorada


@dataclass
class Sequence:
    frames: list[tuple]  # (gt_ids, gt_xy, pred_ids, pred_xy) por fotograma de `frame_idx`
    frame_idx: np.ndarray
    errors: np.ndarray  # distancias (m) de los pares GT↔predicción emparejados a ≤ 0,5 m (GT etiquetado y dentro)
    ignored_gt: int  # GT sin etiqueta o fuera de `extent` (zona ignorada)
    ignored_pred: int  # predicciones quitadas por emparejarse con una GT ignorada o caer fuera de `extent`


def ignore_zone(gt_xy: np.ndarray, gt_keep: np.ndarray, pred_xy: np.ndarray, pred_outside: np.ndarray,
                ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, float]]]:
    """Un fotograma. `gt_keep`: GT etiquetada y dentro de `extent`; `pred_outside`: la predicción cae fuera de
    `extent` (en PT100, con el mismo `b_y`). Húngaro GT (todas) ↔ predicciones a ≤ 0,5 m; se quitan las GT no
    mantenidas y las predicciones emparejadas con ellas, y las predicciones sin pareja fuera de `extent`.
    Devuelve (máscara de GT que se quedan, máscara de predicciones que se quedan, pares (i, j, d))."""
    g, p = len(gt_xy), len(pred_xy)
    pairs: list[tuple[int, int, float]] = []
    if g and p:
        d = np.linalg.norm(gt_xy[:, None, :] - pred_xy[None, :, :], axis=-1)
        r, c = linear_sum_assignment(np.where(d <= MATCH_M, d, 1e6))
        pairs = [(int(i), int(j), float(d[i, j])) for i, j in zip(r, c, strict=True) if d[i, j] <= MATCH_M]
    keep_p = np.ones(p, bool)
    matched = set()
    for i, j, _ in pairs:
        matched.add(j)
        if not gt_keep[i]:
            keep_p[j] = False
    for j in range(p):
        if j not in matched and pred_outside[j]:
            keep_p[j] = False
    return gt_keep.copy(), keep_p, pairs


def build_sequence(clip: pt100.Pt100Clip, ident: gi.GTIdentity, pred: Pred, b_y: float) -> Sequence:
    frames, idx, errs = [], [], []
    ig = ip = 0
    empty = np.zeros((0, 2))
    for f in range(clip.lo, clip.hi + 1):
        gt = clip.frames.get(f, [])
        pxy = pred.xy.get(f, empty)
        pid = pred.ids.get(f, np.zeros(0, int))
        if gt:
            loc = np.array([p.loc for p in gt], float)
            lab = np.array([ident.labels.get(f, {}).get(p.ann_id, -1) for p in gt])
            gxy = pt100.to_ours(loc, b_y)
            keep_g = (lab >= 0) & pt100.inside_extent(clip, loc)
        else:
            lab, gxy, keep_g = np.zeros(0, int), empty, np.zeros(0, bool)
        out = ~pt100.inside_extent(clip, pt100.to_pt(pxy, b_y)) if len(pxy) else np.zeros(0, bool)
        kg, kp, pairs = ignore_zone(gxy, keep_g, pxy, out)
        ig += int((~kg).sum())
        ip += int((~kp).sum())
        errs += [d for i, j, d in pairs if kg[i] and kp[j]]
        frames.append((lab[kg], gxy[kg], pid[kp], pxy[kp]))
        idx.append(f)
    return Sequence(frames, np.array(idx), np.array(errs), ig, ip)


# ------------------------------------------------------------------------------------------------ métricas


def by_segment(seq: Sequence, breaks) -> list[tuple]:
    """Los mismos fotogramas de `seq.frames` con cada id convertido en el par `(tramo, id)` (ids densos, en orden
    lexicográfico: determinista), en la GT y en la predicción. Con eso las métricas de siempre miden la identidad SÓLO
    dentro de cada tramo continuo de la GT: la matriz de coocurrencias queda diagonal por bloques de tramo, así que la
    biyección óptima es una por tramo; HOTA asocia sólo dentro del tramo; y en cada corte la GT estrena ids (el cambio de
    id del tracker en el salto no es un IDsw). T-240 / ADR-022."""
    seg = gi.segment_of(seq.frame_idx, breaks)
    out_ids: list[list[np.ndarray]] = []
    for col in (0, 2):
        lens = [len(f[col]) for f in seq.frames]
        flat = np.concatenate([np.asarray(f[col], dtype=np.int64).reshape(-1) for f in seq.frames]
                              or [np.zeros(0, np.int64)])
        pairs = np.stack([np.repeat(seg, lens), flat], axis=1)
        if len(pairs):
            _, dense = np.unique(pairs, axis=0, return_inverse=True)
            dense = dense.reshape(-1)
        else:
            dense = np.zeros(0, np.int64)
        out_ids.append(np.split(dense, np.cumsum(lens)[:-1]) if lens else [])
    return [(g, f[1], p, f[3]) for f, g, p in zip(seq.frames, out_ids[0], out_ids[1], strict=True)]


VARIANTS = ("", "[excl15]", "[tramos]", "[tramos,excl15]")
EVAL_METRICS = (*tracking.BLOCK_METRICS, "FP")


def evaluate(seq: Sequence, lo: int, hi: int, excluded: np.ndarray, n_boot: int = stats.N_BOOTSTRAP,
             breaks: list[int] | None = None) -> dict[str, Any]:
    """Métricas puntuales (`tracking_metrics`) con IC95 por bloques en 4 variantes: `""` (todos los fotogramas) y
    `[excl15]` (como T-132: biyección global, no miden calidad con una GT discontinua) y `[tramos]` y
    `[tramos,excl15]` (T-240: ids `(tramo, id)`, ver `by_segment`; `breaks` = cortes de la GT). `[excl15]` quita los
    fotogramas de `excluded` DESPUÉS de reetiquetar (no se excluyen los saltos). Cada una con IDF1, HOTA, IDSW, MOTA, FP."""
    block = tracking.block_ids(np.arange(lo, hi + 1))
    seg_frames = by_segment(seq, breaks or [])
    out: dict[str, Any] = {}
    for suffix in VARIANTS:
        frames = seg_frames if "tramos" in suffix else seq.frames
        keep = ~excluded if "excl15" in suffix else np.ones(len(seq.frames), bool)
        sel = np.flatnonzero(keep)
        tf = tracking.from_points([frames[k] for k in sel], MATCH_M)
        point = tracking.tracking_metrics(tf)
        point["FP"] = point["CLR_FP"]
        _, b = np.unique(block[sel], return_inverse=True)
        parts = tracking.block_parts(tf, b)
        dg: dict[str, dict] = {}
        ci = tracking.block_bootstrap(parts, n_boot=n_boot, diagnostics=dg, metrics=EVAL_METRICS)
        for m in EVAL_METRICS:
            out[f"track_{m}{suffix}"] = resm.metric(point[m], ci[m])
            if m in dg:
                out[f"track_{m}{suffix}"]["ci_diag"] = dg[m]
        out[f"frames{suffix or '[all]'}"] = len(sel)
        out[f"blocks{suffix or '[all]'}"] = int(parts.n_blocks)
    return out


def classify_idsw(clip: pt100.Pt100Clip, ident: gi.GTIdentity, seq: Sequence, b_y: float,
                  breaks: list[int] | None = None, tramos: bool = False) -> dict[str, int]:
    """Cada IDSW de la pasada CLEAR sobre todos los fotogramas, en este orden: cambio de lado GT a ≤ 2 s, hueco o
    ≠ 4 a ≤ 1 s, par de jugadores a < 1,5 m, discontinuidad de la GT a ≤ 1 s (corte: los jugadores se teletransportan)
    y otro. Con `tramos` la pasada es sobre la secuencia reetiquetada `(tramo, id)` (T-240): la clase de la
    discontinuidad debería quedar en 0 o casi."""
    brk = gi.discontinuities(clip) if breaks is None else breaks
    frames = by_segment(seq, brk) if tramos else seq.frames
    tf = tracking.from_points(frames, MATCH_M)
    sw = [int(seq.frame_idx[k]) for k in tracking.idsw_frames(tf)]
    side = [c["frame"] for c in gi.side_changes(clip, ident, b_y)]
    near_gap = gi.exclusion_mask(clip.lo, clip.hi, gi.count_not4(clip), radius=round(IDSW_GAP_S * pt100.FPS))
    near_brk = gi.exclusion_mask(clip.lo, clip.hi, brk, radius=round(IDSW_GAP_S * pt100.FPS))
    hist = dict.fromkeys(IDSW_CAUSES, 0)
    for f in sw:
        if any(abs(f - s) <= IDSW_SIDE_S * pt100.FPS for s in side):
            hist["cambio_de_lado_gt_2s"] += 1
        elif near_gap[f - clip.lo]:
            hist["hueco_o_no4_1s"] += 1
        elif _pair_close(clip, f):
            hist["par_lt_1.5m"] += 1
        elif near_brk[f - clip.lo]:
            hist["discontinuidad_gt_1s"] += 1
        else:
            hist["otro"] += 1
    return hist


def idsw_pairs(seq: Sequence, breaks: list[int], tramos: bool = False) -> dict[str, int]:
    """IDsw de la pasada CLEAR (la de `classify_idsw`) clasificados por quién se intercambia: `companeros` si la
    predicción anterior y la nueva son de la misma pareja del tracker (`team_of(PLAYER_IDS[p])`) y `rivales` si no.
    Los ids de predicción de nuestro tracker son índices 0–3 de `PLAYER_IDS`, así que la suma es el IDsw exacto. Con
    `tramos` la pasada es la de `[tramos]`: los ids densos de `by_segment` se traducen al id crudo del tracker
    (T-259)."""
    if tramos:
        seg = by_segment(seq, breaks)
        raw: dict[int, int] = {}
        for f, s in zip(seq.frames, seg, strict=True):
            raw.update(zip(s[2].tolist(), f[2].tolist(), strict=True))
        frames = seg
    else:
        raw, frames = {}, seq.frames
    out = {"companeros": 0, "rivales": 0}
    for _, _, old, new in tracking.idsw_events(tracking.from_points(frames, MATCH_M)):
        a, b = (raw[old], raw[new]) if tramos else (old, new)
        out["companeros" if team_of(PLAYER_IDS[a]) == team_of(PLAYER_IDS[b]) else "rivales"] += 1
    return out


def segmented_idf1(seq: Sequence, breaks: list[int], excluded: np.ndarray | None = None) -> dict[str, Any]:
    """IDF1 con una biyección de identidades POR TRAMO continuo (se parte en cada discontinuidad de la GT): mide si el
    tracker mantiene la identidad dentro de cada tramo aunque la identidad GT derivada sea arbitraria tras un corte.
    Diagnóstico de la causa cuando el control (f) no llega: no sustituye a las métricas del informe."""
    lo = int(seq.frame_idx[0]) if len(seq.frame_idx) else 0
    cut = sorted(set(breaks))
    seg_of = gi.segment_of(seq.frame_idx, cut)
    out: dict[str, Any] = {"breaks": len(cut), "segments": len(set(seg_of.tolist()))}
    for tag, keep in (("idf1", np.ones(len(seq.frames), bool)),
                      ("idf1_excl15", np.ones(len(seq.frames), bool) if excluded is None else ~excluded)):
        idtp = n_gt = n_pr = 0.0
        for s in sorted(set(seg_of[keep].tolist())):
            sel = np.flatnonzero(keep & (seg_of == s))
            m = tracking.identity(tracking.from_points([seq.frames[k] for k in sel], MATCH_M))
            if m["IDTP"] + m["IDFN"] + m["IDFP"] == 0:
                continue
            idtp, n_gt, n_pr = idtp + m["IDTP"], n_gt + m["IDTP"] + m["IDFN"], n_pr + m["IDTP"] + m["IDFP"]
        out[tag] = 2 * idtp / (n_gt + n_pr) if (n_gt + n_pr) else None
    out["first_frame"] = lo
    return out


def _pair_close(clip: pt100.Pt100Clip, f: int) -> bool:
    pl = clip.frames.get(f, [])
    if len(pl) < 2:
        return False
    loc = np.array([p.loc for p in pl], float)
    d = np.linalg.norm(loc[:, None, :] - loc[None, :, :], axis=-1)
    return float(d[np.triu_indices(len(pl), 1)].min()) < IDSW_PAIR_M


def score_prediction(clip: pt100.Pt100Clip, ident: gi.GTIdentity, pred: Pred, b_y: float, excluded: np.ndarray,
                     n_boot: int = stats.N_BOOTSTRAP, classify: bool = False, pairs: bool = False) -> dict[str, Any]:
    """Todo lo que se puntúa de una predicción: métricas, diagnóstico del tracker y fracción fuera de `extent`.
    Con `pairs` (sólo nuestro tracker: ids 0–3), IDsw entre compañeros y rivales, global y `[tramos]` (T-259)."""
    seq = build_sequence(clip, ident, pred, b_y)
    breaks = list(ident.breaks)
    metrics = evaluate(seq, clip.lo, clip.hi, excluded, n_boot, breaks)
    diag = tracker_diag(pred, seq)
    diag["segmented_idf1"] = segmented_idf1(seq, breaks, excluded)
    if classify:
        diag["idsw_causes"] = classify_idsw(clip, ident, seq, b_y, breaks)
        diag["idsw_causes_tramos"] = classify_idsw(clip, ident, seq, b_y, breaks, tramos=True)
    if pairs:
        diag["idsw_pairs"] = idsw_pairs(seq, breaks)
        diag["idsw_pairs_tramos"] = idsw_pairs(seq, breaks, tramos=True)
    diag["gt_side_changes"] = gi.side_changes(clip, ident, b_y)
    return {"metrics": {k: v for k, v in metrics.items() if k.startswith("track_")},
            "frames": {k: v for k, v in metrics.items() if not k.startswith("track_")},
            "diag": diag, "outside": outside_extent_counts(clip)}


def origin_control(main: dict[str, Any], est: dict[str, Any], b_y_main: float, b_y_est: float) -> dict[str, Any]:
    """(e): la fila principal (`b_y = 20`) frente a la del `b_y` estimado (T-234): ΔIDF1 y cambios de lado detectados
    por el tracker y por la GT derivada en cada caso."""
    out: dict[str, Any] = {"b_y_main": b_y_main, "b_y_estimated": b_y_est}
    for key in ("track_IDF1", "track_IDF1[excl15]", "track_IDF1[tramos]", "track_IDF1[tramos,excl15]"):
        a, b = main["metrics"][key]["value"], est["metrics"][key]["value"]
        out[key] = {"main": a, "estimated": b, "delta": b - a}
    for tag, row in (("main", main), ("estimated", est)):
        out[f"side_changes_tracker_{tag}"] = row["diag"].get("side_changes")
        out[f"side_changes_gt_{tag}"] = row["diag"].get("gt_side_changes")
    return out


def outside_extent_counts(clip: pt100.Pt100Clip) -> dict[str, Any]:
    n = out = 0
    for f in range(clip.lo, clip.hi + 1):
        pl = clip.frames.get(f, [])
        if pl:
            m = pt100.inside_extent(clip, np.array([p.loc for p in pl], float))
            n += len(pl)
            out += int((~m).sum())
    return {"gt_positions": n, "outside_extent": out, "fraction_outside": out / n if n else None}


SWAP_CLIPS = ("FinalF_1", "FinalM_1")
SWAP_LEVELS = ("cero", "medio", "fuerte")
SWAP_IDF1_KEY = "track_IDF1[tramos,excl15]"
SWAP_IDF1_TOL = 0.005  # R3 del criterio (b) de T-259
SWAP_FLOAT_TOL = 1e-12


def _swap_cell(r: dict[str, Any]) -> tuple[str, str]:
    return r["suite"].split("-")[3], r["level"]


def _swap_arm(rows: list[dict[str, Any]], want: bool, who: str, reasons: list[str]) -> dict[tuple[str, str], dict]:
    """Filas principales (`b_y` = 20) del brazo `swap_geo == want`, por celda `(clip, nivel)`. Una fila cuya
    configuración efectiva no es la del brazo, o repetida, deja el brazo sin esa celda (y se dice)."""
    name = f"{MODEL_OURS['name']}[swap_geo={'on' if want else 'off'}]"
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        if r.get("model", {}).get("name") != name or not math.isclose(r.get("b_y", float("nan")), 20.0, abs_tol=1e-6):
            continue
        cfg = (r.get("tracker_diag") or {}).get("tracker_config") or {}
        cell = _swap_cell(r)
        if cfg.get("swap_geo") is not want:
            reasons.append(f"{who} {cell}: tracker_config.swap_geo = {cfg.get('swap_geo')!r}, no {want}")
        elif cell in out:
            reasons.append(f"{who} {cell}: fila repetida")
        else:
            out[cell] = r
    return out


def _swap_status_reasons(r: dict[str, Any], tag: str) -> list[str]:
    st = r.get("status")
    sc = r.get("status_checks")
    if st == "valid":
        return []
    if st != "incomplete":
        return [f"{tag}: status {st!r} (sólo valid o incomplete por pHash)"]
    if not isinstance(sc, dict):
        return [f"{tag}: incomplete sin status_checks"]
    full = {k: v for k, v in sc.items() if v}
    if set(full) != {"incomplete"} or list(full["incomplete"]) != [manm.REASON_NO_PHASH]:
        return [f"{tag}: incomplete por algo distinto de {manm.REASON_NO_PHASH!r}: {full}"]
    return []


def swap_geo_verdict(off: list[dict[str, Any]], on: list[dict[str, Any]]) -> dict[str, Any]:
    """La regla (b) de T-259, sobre los JSON de resultado de B-02 (escrita ANTES de medir; ADR-027).

    Celdas: `(clip, nivel)` con clip F/M, tres niveles y `b_y` = 20 (las filas de `b_y` estimado no deciden). Brazo
    `off`: filas `padel-tracker[swap_geo=off]` con `tracker_diag.tracker_config.swap_geo is False`; `on`, igual con
    True. Precondiciones del pareado (si falla una, `no_decidible` con los motivos): las 6 celdas en los dos brazos,
    mismo manifiesto, mismas detecciones (SHA-256), semilla y bootstrap por celda, mismo `git.sha` en las 12 filas con
    `git.dirty` falso, y `valid` o `incomplete` sólo por falta de pHash. Regla, con los valores puntuales y
    P = IDsw entre compañeros `[tramos]`, I = IDF1 `[tramos,excl15]`: R1 en las 6 celdas P(on) ≤ P(off); R2 en al menos
    una P(on) < P(off); R3 en las 6 celdas I(off) − I(on) ≤ 0,005. `encender` si R1, R2 y R3; si no, `apagada` con las
    celdas que fallan. El IC95 no entra (es condicionado, no es un IC de la diferencia pareada)."""
    reasons: list[str] = []
    arms = {"off": _swap_arm(off, False, "off", reasons), "on": _swap_arm(on, True, "on", reasons)}
    cells = [(c, lv) for c in SWAP_CLIPS for lv in SWAP_LEVELS]
    for arm, rows in arms.items():
        for cell in cells:
            if cell not in rows:
                reasons.append(f"falta la celda {cell} del brazo {arm}")
    if reasons:
        return {"verdict": "no_decidible", "reasons": reasons}
    allrows = [arms[a][c] for a in ("off", "on") for c in cells]
    shas = {r["git"].get("sha") for r in allrows}
    if len(shas) != 1 or None in shas or "" in shas:
        reasons.append(f"git.sha distinto o ausente entre las 12 filas: {sorted(map(str, shas))}")
    if any(r["git"].get("dirty") is not False for r in allrows):
        reasons.append("git.dirty no es falso en alguna fila")
    for cell in cells:
        a, b = arms["off"][cell], arms["on"][cell]
        for label, get in (("manifest.sha256", lambda r: (r.get("manifest") or {}).get("sha256")),
                           ("detections_sha256", lambda r: r.get("detections_sha256")),
                           ("seed", lambda r: r.get("seed")), ("bootstrap", lambda r: r.get("bootstrap"))):
            if get(a) is None or get(a) != get(b):
                reasons.append(f"{cell}: {label} distinto o ausente entre brazos")
        for arm, r in (("off", a), ("on", b)):
            reasons += _swap_status_reasons(r, f"{cell} {arm}")
    for cell in cells:  # los valores que usa la regla deben existir y ser finitos (un NaN haría pasar R3 en silencio)
        for arm in arms:
            r = arms[arm][cell]
            try:
                p = r["tracker_diag"]["idsw_pairs_tramos"]["companeros"]
                if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
                    raise ValueError(p)
            except (KeyError, TypeError, ValueError):
                reasons.append(f"{cell} {arm}: idsw_pairs_tramos.companeros ausente o no finito")
            try:
                v = r["metrics"][SWAP_IDF1_KEY]["value"]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(v)
            except (KeyError, TypeError, ValueError):
                reasons.append(f"{cell} {arm}: {SWAP_IDF1_KEY} ausente o no finito")
    if reasons:
        return {"verdict": "no_decidible", "reasons": reasons}
    table, fails = [], []
    any_lower = False
    for cell in cells:
        p = {arm: int(arms[arm][cell]["tracker_diag"]["idsw_pairs_tramos"]["companeros"]) for arm in arms}
        i = {arm: float(arms[arm][cell]["metrics"][SWAP_IDF1_KEY]["value"]) for arm in arms}
        table.append({"cell": cell, "P_off": p["off"], "P_on": p["on"], "I_off": i["off"], "I_on": i["on"]})
        if p["on"] > p["off"]:
            fails.append({"rule": "R1", "cell": cell, "P_off": p["off"], "P_on": p["on"]})
        any_lower |= p["on"] < p["off"]
        if i["off"] - i["on"] > SWAP_IDF1_TOL + SWAP_FLOAT_TOL:
            fails.append({"rule": "R3", "cell": cell, "I_off": i["off"], "I_on": i["on"], "drop": i["off"] - i["on"]})
    if not any_lower:
        fails.append({"rule": "R2", "cell": None, "detail": "ninguna celda baja las IDsw entre compañeros"})
    return {"verdict": "encender" if not fails else "apagada", "fails": fails, "cells": table}


def tracker_diag(pred: Pred, seq: Sequence) -> dict[str, Any]:
    e = seq.errors
    d = dict(pred.diag)
    d.update(position_error_m={"n": int(e.size), "median": float(np.median(e)) if e.size else None,
                               "p95": float(np.percentile(e, 95)) if e.size else None},
             ignored_gt=seq.ignored_gt, ignored_pred=seq.ignored_pred)
    return d


# ------------------------------------------------------------------------------------------------ resultado


def clip_facts(clip: pt100.Pt100Clip) -> dict[str, Any]:
    return {"video_frames_at_30fps": VIDEO_FRAMES.get(clip.name),
            "index_range": [clip.lo, clip.hi],
            "images_pose_json": clip.counts.get("images_pose"),
            "images_homography_json": clip.counts.get("hom_images"),
            "counts": dict(clip.counts), "image_size": list(clip.image_size), "extent": list(clip.extent),
            "fps": pt100.FPS}


def convention(b_y: float) -> dict[str, Any]:
    return {"source": "T-234 (audit_t234 de research/inventory/datasets.json)", "A": [[1, 0], [0, -1]],
            "b": [pt100.B_X, b_y], "p_ours": "A·p_pt + b", "gt_position_error": "sin error publicado (T-132)"}


def control_f(metrics: dict[str, Any], level: str, b_y: float, tracker: str) -> dict[str, Any]:
    """Control (f) del diseño: IDF1 `[excl15]` con perturbación cero y `b_y` = 20 debe ser >= 0,95. Sólo aplica a esa
    fila de nuestro tracker; en las demás se registra el valor sin veredicto. Un valor por debajo = las tablas NO miden calidad de
    tracking ni son un ranking (la identidad GT derivada es arbitraria tras cada discontinuidad)."""
    m = metrics.get(CONTROL_F_KEY)
    value = m.get("value") if isinstance(m, dict) else None
    applies = level == "cero" and math.isclose(b_y, 20.0, abs_tol=1e-6) and is_ours(tracker)
    return {"metric": CONTROL_F_KEY, "threshold": CONTROL_F_THRESHOLD, "value": value, "applies": applies,
            "met": (value >= CONTROL_F_THRESHOLD) if (applies and value is not None) else None,
            "warning": None if (applies and value is not None and value >= CONTROL_F_THRESHOLD) else
            "control (f) no cumplido o no aplicable: estas cifras no miden calidad de tracking ni son un ranking"}


def control_c(metrics: dict[str, Any], level: str, b_y: float, tracker: str) -> dict[str, Any]:
    """Control (c) de T-240: IDF1 `[tramos,excl15]` con perturbación cero y `b_y` = 20 debe ser >= 0,95 (sólo nuestro
    tracker; en las demás filas se registra el valor sin veredicto). Mide si el tracker mantiene la identidad DENTRO de
    cada tramo continuo de la GT; no ve la identidad entre tramos ni un intercambio que coincida con un salto."""
    m = metrics.get(CONTROL_C_KEY)
    value = m.get("value") if isinstance(m, dict) else None
    applies = level == "cero" and math.isclose(b_y, 20.0, abs_tol=1e-6) and is_ours(tracker)
    met = (value >= CONTROL_C_THRESHOLD) if (applies and value is not None) else None
    return {"metric": CONTROL_C_KEY, "threshold": CONTROL_C_THRESHOLD, "value": value, "applies": applies, "met": met,
            "warning": None if met else "control (c) no cumplido o no aplicable: la identidad por tramos no está "
            "validada con esta fila"}


def build_row(*, clip: pt100.Pt100Clip, clip_name: str, level: str, tracker_name: str, model: dict[str, Any],
              metrics: dict[str, Any], gt_report: dict[str, Any], outside: dict[str, Any], diag: dict[str, Any],
              b_y: float, dataset: str, manifest: dict[str, Any], checks: dict[str, list[str]],
              env: dict[str, Any], host: dict[str, Any], git: dict[str, Any], b_y_label: str = "",
              extra_more: dict[str, Any] | None = None) -> dict[str, Any]:
    suite = f"{SUITE_PREFIX}-{clip_name}-{level}{b_y_label}"
    extra = {
        "checks": {"baseline_eligible": False, "deterministic": True},
        "control_f": control_f(metrics, level, b_y, tracker_name),
        "control_c": control_c(metrics, level, b_y, tracker_name),
        "manifest": manifest, "env": env,
        "gt_identity": gt_report, "outside_extent": outside, "tracker_diag": diag,
        "levels": simdet.levels_declared(), "seed": simdet.SEED,
        "level": level, "tracker": tracker_name, "b_y": b_y, "convention": convention(b_y),
        "bootstrap": {"block_frames": tracking.BLOCK_FRAMES, "n_boot": stats.N_BOOTSTRAP,
                      "seed": tracking.BOOTSTRAP_SEED, "level": 0.95, "hota_note": HOTA_NOTE},
        "clip": clip_facts(clip),
        "identity_note": "identidad GT DERIVADA (enlace imagen IoU+OKS), no identidad GT de PT100",
        **(extra_more or {}),
    }
    return resm.build_result(
        suite=suite, dataset=dataset, split="test", model=model, host=host, metrics=metrics, git=git,
        checks=checks, extra=extra,
        notes=f"B-02 PT100 {clip_name} nivel {level} {tracker_name}: detecciones simuladas con niveles declarados "
              "(no calibrados)")


def result_checks(man: dict[str, Any], spec_path, root, dataset: str, git: dict[str, Any], missing: list[str],
                  ) -> dict[str, list[str]]:
    """Estado del resultado de B-02: motivos del manifiesto (incluye «sin control pHash») + git + entorno."""
    checks = manm.status_checks(man, spec_path, root, dataset)
    for k, v in resm.git_checks(git).items():
        checks.setdefault(k, []).extend(v)
    checks.setdefault("incomplete", []).extend(f"falta {m} (campo de entorno obligatorio)" for m in missing)
    return checks
