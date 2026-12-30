"""T-279: cortes y JSON de los destacados (SC9–SC11)."""

from __future__ import annotations

import json
from fractions import Fraction

from gesture_scenarios import calibration, clean_people, noisy, points_of, scene, to_frames
from video_fixtures import gen_coded_video, read_numbers, require_ffmpeg

from padel.analytics.gestures import (
    Gesture,
    GestureParams,
    GestureResult,
    attribute_gestures,
    detect_gestures,
    people_from_frames,
)
from padel.analytics.points import Point
from padel.clips import cut_clips
from padel.highlights import highlights_json, plan_highlights


def _point(start: float, end: float) -> Point:
    return Point(start=start, end=end, closed_at=end + 3.0, cause="net", loser_half="near", winner="T2",
                 rule="net_bounce", evidence="observed", last_hit_t=None, last_hit_half="near")


def _result(*starts: float) -> GestureResult:
    return GestureResult("ok", None, GestureParams(), tuple(Gesture(s, s + 3.0, (3.0, 6.0), "P1") for s in starts),
                         0, 0, 20.0)


def test_sc9_ffmpeg_solo_corta_la_jugada_marcada(tmp_path):
    require_ffmpeg()
    video = tmp_path / "partido.mp4"
    gen_coded_video(video, "25", 20, audio=False)
    n = len(read_numbers(video))
    points = [_point(0.5, 3.0), _point(6.0, 8.0), _point(12.0, 15.0)]
    doc = plan_highlights(attribute_gestures(_result(9.0), points), points, Fraction(25), n, video)
    assert [h["clip"] for h in doc["highlights"]] == ["rally_002.mp4"]
    out = tmp_path / "out"
    cut_clips(doc["clips"], out)
    assert sorted(p.name for p in out.iterdir()) == ["clips.json", "rally_002.mp4"]
    index = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    assert [(c["clip"], c["source_index"]) for c in index["clips"]] == [(2, 1)]
    numbers = read_numbers(out / "rally_002.mp4")
    assert abs(numbers[0] - (6 - 2) * 25) <= 1 and abs(numbers[-1] - (8 + 2) * 25) <= 1


def test_sc10_sin_puntos_no_hay_listas_ni_cortes(tmp_path):
    doc = plan_highlights(attribute_gestures(_result(9.0), None), None, Fraction(25), 500, tmp_path / "v.mp4")
    assert (doc["status"], doc["reason"]) == ("no_data", "no_points")
    assert doc["highlights"] is None and doc["rejected"] is None and doc["clips"] is None
    assert doc["kind"] == "padel.highlights" and json.loads(highlights_json(doc))["clips"] is None
    empty = plan_highlights(attribute_gestures(_result(), []), [], Fraction(25), 500, tmp_path / "v.mp4")
    assert empty["status"] == "ok" and empty["highlights"] == [] and empty["clips"]["clips"] == []


def test_sc11_el_json_es_determinista_y_no_depende_del_orden(tmp_path):
    sc = scene(0)
    people = noisy(sc, clean_people(sc)[0])
    points, calib = points_of(sc.match), calibration(sc.match.cam)

    def document(source) -> str:
        marks = attribute_gestures(detect_gestures(source, calib), points)
        return highlights_json(plan_highlights(marks, points, Fraction(25), len(sc.match.t), tmp_path / "p.mp4"))

    first = document(people_from_frames(to_frames(people, seed=1)))
    assert first == document(people_from_frames(to_frames(people, seed=2))) == document(people)

    def boom(x):
        raise AssertionError(f"constante no estándar: {x}")

    doc = json.loads(first, parse_constant=boom)
    assert doc["status"] == "ok" and doc["highlights"] and len(doc["clips"]["clips"]) == len(doc["highlights"])
