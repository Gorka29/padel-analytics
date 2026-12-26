"""T-300: diagnóstico de la alineación entre marcas y detector (sólo tramo de ajuste), con datos sintéticos."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from test_serves_real import _CUT, _P0, _SERVE_T, FPS, _clock, _git, _real_setup, _write_marks, mark

from padel.analytics.serves import ServeParams
from padel.bench import serves_real as sr
from padel.bench.points_real import InputError
from padel.tracking.ball import BallEvent

ROOT = Path(__file__).resolve().parents[1]


def _irregular(cut: float = 600.0) -> np.ndarray:
    """Inicios sintéticos separados de forma irregular (sin periodo que el desplazamiento circular pueda repetir)."""
    starts = np.cumsum(np.random.default_rng(7).uniform(8.0, 20.0, 80))
    return starts[starts < cut - 1.0]


def test_alineacion_distingue_un_pico_de_verdad_del_azar():
    starts = _irregular()
    n = len(starts)
    real = sr.alignment(starts, starts + 0.3, cut_s=600.0)
    assert real["counts"] == [0, 0, 0, 0, 0, n, 0, 0, 0, 0] and real["none"] == 0
    assert real["median_s"] == pytest.approx(0.3) and real["iqr_s"] == pytest.approx(0.0, abs=1e-9)
    assert real["within_tol"] == n and real["chance"]["p_within_tol"] == 0.0 and real["chance"]["p_max_bin"] == 0.0
    assert real["chance"]["mean_within_tol"] < n / 2
    noise = np.sort(np.random.default_rng(8).uniform(0.0, 600.0, n))
    random = sr.alignment(starts, noise, cut_s=600.0)
    assert random["chance"]["p_within_tol"] > 0.05 and random["chance"]["p_max_bin"] > 0.05
    lone = sr.alignment(np.array([100.0, 200.0]), np.array([92.0, 207.0]), cut_s=600.0)  # a más de ±5 s
    assert lone["none"] == 2 and lone["median_s"] is None and lone["iqr_s"] is None


def test_golpes_junto_a_un_posible_sacador():
    t = np.arange(100) / FPS
    feet = np.repeat(_P0[None], len(t), axis=0)
    events = [BallEvent(frame_idx=0, t=s, kind=k, uv=(np.nan, np.nan), court_xy=xy) for s, k, xy in (
        (0.4, "hit", (7.1, 1.6)),  # junto al que está detrás de la línea
        (1.0, "hit", (2.5, 7.0)),  # junto al compañero, cerca de la red
        (1.6, "hit", (5.0, 1.5)),  # junto a nadie
        (2.2, "bounce", (7.0, 1.5)),
        (2.8, "hit", None),
        (3.4, "hit", (2.5, 17.8)))]  # junto a un restador al fondo: también puede sacar
    data = sr.Inputs(t, np.arange(len(t)), feet, events, None)
    np.testing.assert_allclose(sr.server_hits(data, ServeParams()), [0.4, 3.4])


def _stage_scene():
    """Siete tramos de 20 s, cada uno con su saque en el segundo 10, estropeado en una etapa distinta."""
    t = np.arange(round(140 * FPS)) / FPS
    feet = np.repeat(_P0[None], len(t), axis=0)
    toward_net = np.where(_P0[:, 1] < 10, 1.0, -1.0)
    for k in range(7):
        seg = (t >= 20 * k) & (t < 20 * (k + 1))
        u = t[seg] - 20 * k
        f = feet[seg]
        if k != 5:  # tramo 5: nadie se mueve (sin ruptura)
            f[:, :, 1] += (np.clip(u - 10.2, 0.0, 1.5) * 3.0 * (u < 13.0))[:, None] * toward_net
        if k == 1:
            f[:, 3] = np.nan  # pies: falta un jugador en todo el tramo
        if k == 2:
            f[:, 1, 1] -= 5.5  # formación: el compañero también al fondo
        if k == 3:
            f[:, :, 0] += (0.6 * np.clip(u - 5.0, 0.0, 10.0) - 3.0)[:, None]  # quietud: paseo de 0,6 m/s
        if k == 4:  # calma: los restadores van y vuelven corriendo a 10 m/s poco antes del saque
            f[:, 2:, 1] -= (5.0 * np.clip(1.0 - np.abs(u - 8.5) / 0.5, 0.0, 1.0))[:, None]
        feet[seg] = f
    starts = [20 * k + 10.2 for k in range(7)]
    starts.insert(7, starts[6] + 0.7)  # emparejado: dos marcas para un solo saque
    marks = [mark(i + 1, s, s + 0.5) for i, s in enumerate(starts)]
    return sr.Inputs(t, np.arange(len(t)), feet, None, None), marks


def test_primera_etapa_en_la_que_se_pierde_cada_saque():
    data, marks = _stage_scene()
    out = sr.loss_stages(data, ServeParams(), marks, cut_s=140.0, tol_s=1.0)
    assert out["counts"] == {"encontrado": 2, "pies": 1, "formacion": 1, "quietud": 1, "calma": 1, "ruptura": 1,
                             "emparejado": 1}
    assert out["ruptura_con_candidato_a_5s"] == 0 and sum(out["counts"].values()) == len(marks)


def _fitted(root, monkeypatch):
    monkeypatch.setattr(sr, "report_points", lambda raw: [{"start": s + 0.3} for s in _SERVE_T])
    cfg = _real_setup(root)
    sr.fit(cfg, root, workers=1)
    _git(root, "add", "t300.json")
    _git(root, "commit", "-q", "-m", "perfil")
    return cfg


def test_el_diagnostico_no_depende_de_las_marcas_posteriores_al_corte(tmp_path, monkeypatch):
    cfg_path = _fitted(tmp_path, monkeypatch)
    out = sr.diagnose(cfg_path, tmp_path)
    assert out["marks_fit"] == 2 and out["cut_s"] == _CUT and out["frames_over_6_people"] == 0
    assert out["stages"]["counts"]["encontrado"] == 2
    assert out["alignment"]["t294"]["within_tol"] == 2 and out["alignment"]["hits"]["within_tol"] == 2
    # el arranque de la ruptura, sin restar el retardo ajustado (0,2 s): los jugadores arrancan 0,2 s tras el saque
    assert out["alignment"]["ruptura"]["median_s"] == pytest.approx(0.24, abs=0.1)
    cfg = sr.load_config(cfg_path)
    data = sr.load_inputs(tmp_path / cfg["cache"])
    params = sr.profile_params(cfg)
    early = [mark(i + 1, s, s + 2.0) for i, s in enumerate(_SERVE_T[:2])]
    results = [sr.diagnose_marks(cfg, early + later, data, params, [s + 0.3 for s in _SERVE_T])
               for later in ([], [mark(3, 24.0, 26.0)], [mark(3, 19.0, 20.0), mark(4, 36.0, 38.0)])]
    assert results[0] == results[1] == results[2] and results[0]["marks_fit"] == 2
    text = json.dumps(out)
    for s in _SERVE_T:
        assert _clock(s) not in text and f": {s}," not in text and f"[{s}" not in text


def test_el_diagnostico_se_niega_sin_perfil_o_con_otras_entradas(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "report_points", lambda raw: [])
    cfg = _real_setup(tmp_path)
    with pytest.raises(sr.RealError, match="perfil"):
        sr.diagnose(cfg, tmp_path)
    sr.fit(cfg, tmp_path, workers=1)
    _write_marks(tmp_path / "runs/marks.csv", [*_SERVE_T[:2], 27.0, 37.0])
    with pytest.raises(sr.RealError, match="marks"):
        sr.diagnose(cfg, tmp_path)


def test_la_orden_no_muestra_valores_de_un_informe_no_valido(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("serves_real_cli", ROOT / "scripts/experiments/serves_real.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def broken(config, root):
        raise InputError("report.json no válido en points.points.0.start = 12.345")

    for command in ("measure", "diagnose"):
        monkeypatch.setattr(sr, command, broken)
        assert cli.main([command]) == 1
        captured = capsys.readouterr()
        assert "informe de T-294" in captured.err and "12.345" not in captured.err + captured.out


# claves admitidas en el agregado versionado: ninguna lleva un instante por punto ni por saque
_ROW_KEYS = {"label", "marks", "emissions", "tp", "fp", "fn", "recall", "precision", "f1", "offset_median_s",
             "abs_offset_median_s", "abs_offset_p90_s", "within_tol", "tp_within_info", "emissions_two_serves",
             "matched_by_first", "matched_by_second", "verdict"}


def test_el_agregado_versionado_de_la_medida_no_lleva_tiempos_por_punto():
    text = (ROOT / "benchmarks/serves/t300_measure.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    assert set(doc) == {"schema", "note", "commit", "cut_s", "tol_s", "tol_info_s", "marks_total", "rows", "sha256"}
    assert doc["schema"] == "padel.serves_measure/1" and "padel-bench-result/v1" in doc["note"]
    assert set(doc["rows"]) == {"i", "ii", "iii", "iv"} and not re.search(r"\d:\d\d", text)
    for row in doc["rows"].values():
        assert set(row) <= _ROW_KEYS
        for value in row.values():
            if isinstance(value, dict):
                assert set(value) == {"num", "den", "value", "ci95"}
                assert value["ci95"] is None or len(value["ci95"]) == 2
            else:
                assert not isinstance(value, list)
    cfg = sr.load_config(ROOT / "benchmarks/serves/t300.json")
    assert doc["sha256"] == {"marks": cfg["profile"]["marks_sha256"], "cache": cfg["profile"]["cache_sha256"],
                             **{n: cfg["inputs"][n]["sha256"] for n in ("detections", "calib", "report")}}
