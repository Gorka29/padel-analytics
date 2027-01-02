"""T-321: la táctica en el informe de jugadores (diseño `docs/designs/T-321.md`, SC1–SC19)."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from clear_report_scenarios import (
    MATCHES,
    NAMES,
    VIEW_CASES,
    match_views,
    never_together_report,
    scene,
    view_report,
)
from play_scenarios import PIDS, sm_of
from report_scenarios import report_text, to_v10, to_v11, to_v12, to_v13
from tactics_report_scenarios import PAIRS, diffs, figures, scene_b, truth_tactics
from test_tactics import DT, const, hand, hand_truth, line, scene_j

from padel.analytics import report_view as rv
from padel.analytics import tactics
from padel.analytics.play_map import PlayPoints, mask_runs
from padel.analytics.report import match_report, report_json, validate_report
from padel.analytics.report_md import DECIMALS, escape_name, report_markdown
from padel.analytics.tactics import lateral_velocity, tactical_stats
from padel.court import NET_ZONE_MAX, TRANSITION_MAX

DATA = Path(__file__).parent / "data"


@cache
def stats(m: int, scope: str) -> dict:
    """`to_dict()` del partido `m`, entero (`whole`) o sólo juego (`play`)."""
    _, sm, _, mask = scene(m)
    return tactical_stats(sm, mask=mask if scope == "play" else None).to_dict()


def truth_of(m: int, scope: str) -> dict:
    mt, _, _, mask = scene(m)
    return truth_tactics(mt.players_xy, mask if scope == "play" else np.ones(len(mt.t), bool))


def close(a, b, tol: float = 1e-9) -> None:
    """`a` y `b` con la misma forma y cada número a menos de `tol`."""
    assert type(a) is type(b), (a, b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            close(a[k], b[k], tol)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            close(x, y, tol)
    elif isinstance(a, float):
        assert abs(a - b) <= tol, (a, b)
    else:
        assert a == b


# --------------------------------------------------------------------------------------------- SC1, SC2 (a)
@pytest.mark.parametrize("scope", ["whole", "play"])
@pytest.mark.parametrize("m", MATCHES)
def test_sc1_regiones_cuerda_y_separacion_son_los_de_la_verdad(m, scope):
    got, want = figures(stats(m, scope)), truth_of(m, scope)
    assert got.keys() == want.keys()
    for key in want:
        assert abs(got[key] - want[key]) <= 1e-6, (key, got[key], want[key])


@pytest.mark.parametrize("m", MATCHES)
def test_sc2_control_sin_quitar_las_pausas_falla(m):
    seconds, metres = diffs(figures(stats(m, "whole")), truth_of(m, "play"))
    assert seconds > 1e-6 and metres > 1e-6, (seconds, metres)


# --------------------------------------------------------------------------------------------- SC3 (a)
@cache
def moved_in_the_pauses(m: int):
    """Partido `m` con posiciones al azar en la pista en todos los fotogramas de pausa."""
    mt, _, _, mask = scene(m)
    rng = np.random.default_rng(321 + m)
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    for xy in players.values():
        xy[~mask] = rng.uniform((0.0, 0.0), (10.0, 20.0), size=(int((~mask).sum()), 2))
    return sm_of(mt.t, players)


@pytest.mark.parametrize("m", MATCHES)
def test_sc3_lo_que_pasa_en_la_pausa_no_cambia_nada_del_juego(m):
    mask = scene(m)[3]
    other = tactical_stats(moved_in_the_pauses(m), mask=mask).to_dict()
    assert other == stats(m, "play")
    assert tactical_stats(moved_in_the_pauses(m)).to_dict() != stats(m, "whole")  # la pausa sí cambió


# --------------------------------------------------------------------------------------------- SC4 (b)
def _joint_frames(sm, pid_a: str, pid_b: str, mask) -> np.ndarray:
    va, vb = lateral_velocity(sm, pid_a, mask=mask), lateral_velocity(sm, pid_b, mask=mask)
    return ((va >= 0.5) & (vb >= 0.5)) | ((va <= -0.5) & (vb <= -0.5))


def _sc4(mask) -> dict[str, dict]:
    """Por pareja: error de cada tramo de los puntos, conjuntos fuera de ellos y `joint_s` en fotogramas."""
    sm, play, truth, segments = scene_b()
    rep = tactical_stats(sm, mask=mask)
    out = {}
    for tid, (a, b) in PAIRS.items():
        got = _joint_frames(sm, a, b, mask)
        errors = [abs(int(got[k0:k1].sum()) - int(truth[tid][k0:k1].sum())) for i, k0, k1 in segments if i in (1, 3)]
        total = rep.teams[tid].joint.joint_s / DT
        assert abs(total - got.sum()) <= 1e-6
        out[tid] = {"errors": errors, "outside": int(got[~play].sum()), "total": total,
                    "want": int(truth[tid][play].sum())}
    return out


def test_sc4_la_verdad_de_la_escena_es_la_esperada():
    _, play, truth, segments = scene_b()
    for tid in PAIRS:
        per = [int(truth[tid][k0:k1].sum()) for i, k0, k1 in segments if i in (1, 3)]
        assert sorted(per) == [0] * 6 + [42, 42, 67, 67]
        assert int(truth[tid][play].sum()) == 218 and int(truth[tid].sum()) == 545


def test_sc4_solo_cuentan_los_desplazamientos_de_los_puntos_a_un_fotograma_por_tramo():
    for tid, r in _sc4(scene_b()[1]).items():
        assert max(r["errors"]) <= 1, (tid, r)
        assert r["outside"] == 0
        assert abs(r["total"] - r["want"]) <= 4, (tid, r)  # ±1 por tramo conjunto


# --------------------------------------------------------------------------------------------- SC5 (b, controles)
def test_sc5_control_sin_mascara_la_escena_de_b_falla():
    for tid, r in _sc4(None).items():
        assert r["outside"] > 0, (tid, r)
        assert round(r["total"]) == 545 and abs(r["total"] - r["want"]) > 4


@pytest.mark.parametrize("m", MATCHES)
def test_sc5_control_con_la_velocidad_sin_cortar_la_pausa_cambia_el_juego(m, monkeypatch):
    uncut = tactics.lateral_velocity
    monkeypatch.setattr(tactics, "lateral_velocity", lambda sm, pid, window, mask=None: uncut(sm, pid, window))
    _, sm, _, mask = scene(m)
    assert (tactical_stats(sm, mask=mask).to_dict()
            != tactical_stats(moved_in_the_pauses(m), mask=mask).to_dict())


# --------------------------------------------------------------------------------------------- SC6 (a, b)
def _reference_tracks() -> dict:
    return {"match0": scene(0)[1], "scene_j": hand_truth(scene_j())}


@pytest.mark.parametrize("name", ["match0", "scene_j"])
def test_sc6_sin_mascara_la_salida_es_la_de_origin_main(name):
    reference = json.loads((DATA / "tactics_t321_main.json").read_text(encoding="utf-8"))[name]
    sm = _reference_tracks()[name]
    close(json.loads(json.dumps(tactical_stats(sm).to_dict())), reference)
    close(json.loads(json.dumps(tactical_stats(sm, mask=np.ones(len(sm.times), bool)).to_dict())), reference)


# --------------------------------------------------------------------------------------------- SC7 (a, b)
def _pair(va: float = 0.6, n: int = 50):
    return hand({"P1": line(n, 2.0, va, 7.0), "P2": line(n, 6.0, va, 7.0)})


def _mask(n: int, *runs: tuple[int, int]) -> np.ndarray:
    out = np.zeros(n, bool)
    for a, b in runs:
        out[a : b + 1] = True
    return out


def test_sc7_mask_runs():
    assert mask_runs(_mask(10, (0, 2), (5, 5), (8, 9))) == [(0, 2), (5, 5), (8, 9)]
    assert mask_runs(_mask(10)) == [] and mask_runs(_mask(10, (0, 9))) == [(0, 9)]


def test_sc7_mascara_vacia_es_sin_dato_y_no_cero():
    rep = tactical_stats(_pair(), mask=_mask(50))
    t1 = rep.teams["T1"]
    assert t1.total_s == 0.0 and t1.data_s == 0.0 and t1.no_data_frames == 0
    assert t1.rope.mean_sep_m is None and all(v is None for v in t1.rope.pct.values())
    assert t1.joint.pct is None and t1.joint.no_velocity_frames == 0
    assert all(v is None for v in rep.players["P1"].pct.values())
    json.dumps(rep.to_dict(), allow_nan=False)


def test_sc7_racha_de_un_fotograma_no_tiene_velocidad():
    sm = _pair()
    t1 = tactical_stats(sm, mask=_mask(50, (5, 5))).teams["T1"]
    assert t1.joint.no_velocity_frames == 1 and t1.joint.data_s == 0.0 and t1.joint.pct is None
    assert abs(t1.total_s - DT) <= 1e-9 and abs(t1.rope.mean_sep_m - 4.0) <= 1e-9
    assert np.isnan(lateral_velocity(sm, "P1", mask=_mask(50, (5, 5)))).all()


def test_sc7_racha_mas_corta_que_la_ventana_usa_la_recta_de_la_racha():
    sm = _pair()
    mask = _mask(50, (10, 13))
    v = lateral_velocity(sm, "P1", mask=mask)
    assert np.isnan(v[~mask]).all() and np.allclose(v[mask], 0.6, atol=1e-9)
    t1 = tactical_stats(sm, mask=mask).teams["T1"]
    assert t1.joint.no_velocity_frames == 0 and abs(t1.joint.joint_s - 4 * DT) <= 1e-9


def test_sc7_hueco_del_jugador_dentro_del_punto():
    pos = {"P1": line(50, 2.0, 0.6, 7.0), "P2": line(50, 6.0, 0.6, 7.0)}
    rep = tactical_stats(hand(pos, segs={"P2": [(0, 9), (20, 49)]}), mask=_mask(50, (0, 39)))
    t1 = rep.teams["T1"]
    assert t1.no_data_frames == 10 and rep.players["P2"].no_data_frames == 10
    assert rep.players["P1"].no_data_frames == 0
    assert abs(t1.total_s - 40 * DT) <= 1e-9 and abs(t1.joint.joint_s - 30 * DT) <= 1e-9


def test_sc7_dos_puntos_pegados_son_una_sola_racha():
    sm = _pair()
    both = _mask(50, (10, 24), (25, 39))
    assert mask_runs(both) == [(10, 39)]
    a = lateral_velocity(sm, "P1", mask=both)
    assert np.allclose(a[10:40], 0.6, atol=1e-9) and np.isnan(a[:10]).all() and np.isnan(a[40:]).all()


@pytest.mark.parametrize("bad", [np.ones(49, bool), np.ones((50, 1), bool), np.ones(50, int), [True] * 51])
def test_sc7_mascara_de_otra_forma_o_tipo_es_valueerror(bad):
    sm = hand({"P1": const(50, 3.0, 7.0)})
    with pytest.raises(ValueError):
        tactical_stats(sm, mask=bad)
    with pytest.raises(ValueError):
        lateral_velocity(sm, "P1", mask=bad)
    with pytest.raises(ValueError):
        lateral_velocity(sm, "P2", mask=bad)  # también sin posición


# --------------------------------------------------------------------------------------------- SC8 (c)
LIMITS = {"near_m": 2.25, "far_m": 5.5, "rope_min_m": 2.75, "rope_max_m": 5.5, "joint_speed": 0.5,
          "vel_window_s": 0.4}


def missing_of(rep: dict) -> dict[str, str]:
    return {e["path"]: e["reason"] for e in rep["missing"]}


@pytest.mark.parametrize("m", MATCHES)
def test_sc8_el_informe_copia_tactical_stats_tal_cual(m):
    rep = json.loads(match_views(m)["marks"])
    validate_report(rep)
    assert rep["schema_version"] == "1.4"
    assert rep["meta"]["params"]["tactics"] == LIMITS
    for scope in ("whole", "play"):
        want = stats(m, scope)
        own = (lambda node: node["play"]) if scope == "play" else (lambda node: node)
        assert {k: v for k, v in want["params"].items() if k != "min_dwell_s"} == rep["meta"]["params"]["tactics"]
        assert want["params"]["min_dwell_s"] == rep["meta"]["params"]["positioning"]["min_dwell_s"]
        for pid in PIDS:
            assert own(rep["players"][pid])["tactics"] == want["players"][pid]
        for tid in PAIRS:
            team = dict(want["teams"][tid])
            mode = team.pop("mode")
            assert own(rep["teams"][tid])["tactics"] == team
            assert own(rep["teams"][tid])["positioning"] == json.loads(json.dumps(mode))  # `mode` ya está


def test_sc8_sin_puntos_no_hay_tactica_de_juego():
    rep = json.loads(match_views(0)["sin puntos"])
    assert all(rep["teams"][t]["play"] is None for t in PAIRS)
    for pid in PIDS:
        assert rep["players"][pid]["play"]["tactics"] is None
        assert missing_of(rep)[f"/players/{pid}/play/tactics"] == "no_points"
        assert rep["players"][pid]["tactics"] is not None
    no_ball = match_report(scene(0)[1])
    assert all(no_ball["players"][p]["play"] is None for p in PIDS)
    assert all(no_ball["teams"][t]["tactics"] is not None for t in PAIRS)


# --------------------------------------------------------------------------------------------- SC13 (d), en el JSON
@cache
def absent_report() -> str:
    mt, _, marks, _ = scene(0)
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    players["P2"][:] = np.nan
    return report_json(match_report(sm_of(mt.t, players), play=PlayPoints("marks", marks)))


@cache
def isolated_frames_report() -> str:
    """P2 sólo se ve en fotogramas sueltos (uno sí y uno no): la pareja coincide, pero sin velocidad de los dos."""
    mt = scene(0)[0]
    players = {p: mt.players_xy[p][:750].copy() for p in PIDS}
    players["P2"][1::2] = np.nan
    return report_json(match_report(sm_of(mt.t[:750], players), play=PlayPoints("marks", ((0.0, 10.0),))))


def test_sc13_jugador_ausente():
    rep = json.loads(absent_report())
    why = missing_of(rep)
    assert rep["players"]["P2"]["tactics"] is None and why["/players/P2/tactics"] == "player_absent"
    assert rep["teams"]["T1"]["tactics"] is None and why["/teams/T1/tactics"] == "player_absent"
    assert rep["players"]["P2"]["play"] is None and why["/players/P2/play"] == "player_absent"
    assert rep["teams"]["T1"]["play"] is None and why["/teams/T1/play"] == "player_absent"
    assert rep["teams"]["T2"]["tactics"] is not None


def test_sc13_sin_posicion_de_juego():
    rep = json.loads(report_text("J0P2"))
    assert rep["players"]["P2"]["play"]["tactics"] is None
    assert missing_of(rep)["/players/P2/play/tactics"] == "no_play_position"
    assert rep["players"]["P2"]["tactics"]["data_s"] > 0


def test_sc13_pareja_que_nunca_coincide():
    rep = json.loads(never_together_report())
    validate_report(rep)
    team = rep["teams"]["T1"]["play"]["tactics"]
    base = "/teams/T1/play/tactics"
    why = missing_of(rep)
    assert team["rope"]["mean_sep_m"] is None and why[f"{base}/rope/mean_sep_m"] == "no_common_frames"
    for state in ("narrow", "on_rope", "wide"):
        assert team["rope"]["pct"][state] is None and why[f"{base}/rope/pct/{state}"] == "no_pair_data"
    assert team["joint"]["pct"] is None and why[f"{base}/joint/pct"] == "no_pair_velocity"


def test_sc13_pareja_que_solo_coincide_en_fotogramas_sueltos():
    rep = json.loads(isolated_frames_report())
    for node, base in ((rep["teams"]["T1"]["tactics"], "/teams/T1/tactics"),
                       (rep["teams"]["T1"]["play"]["tactics"], "/teams/T1/play/tactics")):
        assert node["rope"]["mean_sep_m"] > 0 and node["joint"]["pct"] is None
        assert node["joint"]["no_velocity_frames"] > 0 and node["joint"]["data_s"] == 0.0
        assert missing_of(rep)[f"{base}/joint/pct"] == "no_pair_velocity"


# --------------------------------------------------------------------------------------------- SC17/SC18: versiones
def test_sc18_un_1_3_valida_y_no_admite_la_tactica():
    rep = json.loads(match_views(0)["marks"])
    old = to_v13(json.loads(match_views(0)["marks"]))
    validate_report(old)
    for mutate in (lambda d: d["players"]["P1"].__setitem__("tactics", rep["players"]["P1"]["tactics"]),
                   lambda d: d["meta"]["params"].__setitem__("tactics", LIMITS),
                   lambda d: d.__setitem__("missing", [{"path": "/x", "reason": "no_pair_velocity"}])):
        bad = json.loads(json.dumps(old))
        mutate(bad)
        with pytest.raises(ValueError):
            validate_report(bad)


# --------------------------------------------------------------------------------------------- Markdown
# Textos del diseño, escritos aquí a mano: son el oráculo del Markdown y de la página
PLAYER_HEADER = ["Jugador", "Demasiado cerca de la red (%)", "Zona ideal (%)", "Lejos de la red (%)"]
TEAM_HEADER = ["Pareja", "Separación a lo ancho, media (m)", "Demasiado juntos (%)", "En cuerda (%)",
               "Demasiado separados (%)", "Se mueven a la vez al mismo lado (%)"]
MAIN = "## Táctica"
FOLDED = "### Táctica, partido entero"


def players_note(near: str = "2,25", far: str = "5,50") -> str:
    return (f"% del tiempo localizado según la distancia a la red: demasiado cerca, a menos de {near} m; zona ideal, de "
            f"{near} a {far} m; lejos, a más de {far} m. Son reglas orientativas de entrenador, no una nota. No son las "
            "zonas red, transición y fondo de «Jugadores», que cambian a 4 y 7 m de la red.")


def teams_note(lo: str = "2,75", hi: str = "5,50", speed: str = "0,50") -> str:
    return ("La cuerda: los dos compañeros se mueven como si fueran atados. Separación a lo ancho de la pista, con los "
            f"dos localizados: demasiado juntos, a menos de {lo} m; en cuerda, de {lo} a {hi} m; demasiado separados, a "
            f"más de {hi} m. La «Separación media» de «Parejas» es en cualquier dirección. Se mueven a la vez al mismo "
            f"lado: % estimado del tiempo en que los dos van de lado hacia el mismo sitio a {speed} m/s o más. Son "
            "reglas orientativas de entrenador.")


def block(md: str, title: str) -> list[str]:
    """Líneas no vacías bajo `title` hasta el siguiente encabezado o la frase de que no hay pelota."""
    lines = md.split("\n")
    assert lines.count(title) == 1, title
    out = []
    for ln in lines[lines.index(title) + 1:]:
        if ln.startswith("#") or ln == rv.BALL_NONE:
            break
        if ln:
            out.append(ln)
    return out


def tables(lines: list[str]) -> list[dict[str, list[str]]]:
    """Las tablas de un bloque: `{primera celda sin marca: resto}`, con la cabecera en la clave `header`."""
    out, current = [], None
    for ln, after in zip(lines, [*lines[1:], ""], strict=True):
        if not ln.startswith("|"):
            current = None
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if current is None or after.startswith("|---"):
            current = {"header": cells}
            out.append(current)
        elif not ln.startswith("|---"):
            current[cells[0].removesuffix(" (Poco fiable)")] = cells[1:]
    return out


def marked_rows(lines: list[str]) -> set[str]:
    return {ln.split("|")[1].strip().removesuffix(" (Poco fiable)") for ln in lines
            if ln.startswith("|") and "(Poco fiable) |" in ln}


def cell(v, decimals: int, empty: str) -> str:
    return empty if v is None else f"{v:.{decimals}f}".replace(".", ",")


def player_cells(node, empty: str = "Sin dato") -> list[str]:
    return [cell(None if node is None else node["pct"][r], 1, empty) for r in ("too_close", "ideal", "back")]


def team_cells(node, empty: str = "Sin dato") -> list[str]:
    if node is None:
        return [empty] * 5
    rope = node["rope"]
    return [cell(rope["mean_sep_m"], 2, empty),
            *[cell(rope["pct"][s], 1, empty) for s in ("narrow", "on_rope", "wide")],
            cell(node["joint"]["pct"], 1, empty)]


def scoped(node: dict, scope: str):
    if scope != "play":
        return node["tactics"]
    return None if node["play"] is None else node["play"]["tactics"]


# --------------------------------------------------------------------------------------------- SC9 (c)
def test_sc9_decimales():
    assert (DECIMALS["tactics_pct"], DECIMALS["tactics_sep_m"], DECIMALS["tactics_limit"]) == (1, 2, 2)


@pytest.mark.parametrize("named", ["short", "long", "none"])
@pytest.mark.parametrize("case", VIEW_CASES)
def test_sc9_las_tablas_del_markdown_son_las_del_json(case, named):
    rep = json.loads(view_report(case, named))
    view = rv.view(rep, escape_name)
    md = report_markdown(rep)
    players, teams = tables(block(md, MAIN))
    assert players.pop("header") == PLAYER_HEADER and teams.pop("header") == TEAM_HEADER
    assert players == {view.labels[p]: player_cells(scoped(rep["players"][p], view.scope)) for p in PIDS}
    assert teams == {view.labels[t]: ["No fiable"] * 5 if view.mixed else team_cells(scoped(rep["teams"][t], view.scope))
                     for t in PAIRS}
    lines = block(md, MAIN)
    assert players_note() in lines and teams_note() in lines
    assert lines.index(players_note()) < lines.index("| " + " | ".join(TEAM_HEADER) + " |")
    whole_players, whole_teams = tables(block(md, FOLDED))
    assert whole_players.pop("header") == PLAYER_HEADER and whole_teams.pop("header") == TEAM_HEADER
    assert whole_players == {view.labels[p]: player_cells(rep["players"][p]["tactics"], "—") for p in PIDS}
    assert whole_teams == {view.labels[t]: ["No fiable"] * 5 if view.mixed else team_cells(rep["teams"][t]["tactics"],
                                                                                          "—") for t in PAIRS}
    assert block(md, FOLDED)[-1] == "Velocidad a lo ancho: recta en una ventana de 0,40 s."
    heads = [ln for ln in md.split("\n") if ln.startswith("## ")]
    assert heads.index(MAIN) == heads.index("## Parejas") + 1
    inside = md.split("\n")
    assert inside.index("### Parejas, partido entero") < inside.index(FOLDED) < inside.index(
        "### Tiempo por mitad y zona")
    if rep["ball"]["shots"] is None:
        assert md.index(MAIN) < md.index(rv.BALL_NONE)


def test_sc9_la_escena_tiene_cifras():
    rep = json.loads(view_report("marks"))
    assert "Sin dato" not in "\n".join(block(report_markdown(rep), MAIN))


# --------------------------------------------------------------------------------------------- SC10 (c)
def test_sc10_los_limites_de_las_notas_salen_del_informe():
    rep = json.loads(view_report("marks"))
    rep["meta"]["params"]["tactics"] = {"near_m": 1.5, "far_m": 6.25, "rope_min_m": 3.0, "rope_max_m": 4.125,
                                        "joint_speed": 0.75, "vel_window_s": 0.6}
    validate_report(rep)
    md = report_markdown(rep)
    assert players_note("1,50", "6,25") in block(md, MAIN)
    assert teams_note("3,00", "4,12", "0,75") in block(md, MAIN)
    assert block(md, FOLDED)[-1] == "Velocidad a lo ancho: recta en una ventana de 0,60 s."


# --------------------------------------------------------------------------------------------- SC11 (d)
@pytest.mark.parametrize("case", ["perdido", "perdido sin puntos"])
def test_sc11_se_marcan_el_jugador_perdido_y_su_pareja(case):
    md = report_markdown(json.loads(view_report(case)))
    for title in (MAIN, FOLDED):
        assert marked_rows(block(md, title)) == {"Ana", "Ana y Bea"}, title


# --------------------------------------------------------------------------------------------- SC12 (d)
@pytest.mark.parametrize("case", ["mezcla", "mezcla sin puntos"])
def test_sc12_con_las_parejas_mezcladas_no_sale_ninguna_cifra_de_pareja(case):
    rep = json.loads(view_report(case))
    md = report_markdown(rep)
    for title in (MAIN, FOLDED):
        players, teams = tables(block(md, title))
        teams.pop("header")
        assert teams == {"Ana y Bea": ["No fiable"] * 5, "Carla y Dani": ["No fiable"] * 5}, title
        assert marked_rows(block(md, title)) == {*NAMES.values(), "Ana y Bea", "Carla y Dani"}
        assert all(v != "No fiable" for row in players.values() for v in row)
    scope = "play" if rep["play"]["n_points"] else "whole"
    for tid in PAIRS:  # en el JSON siguen
        assert scoped(rep["teams"][tid], scope)["rope"]["pct"]["on_rope"] is not None


# --------------------------------------------------------------------------------------------- SC13 (d)
def _main_of(raw: str):
    rep = json.loads(raw)
    lines = block(report_markdown(rep), MAIN)
    players, teams = tables(lines)
    return rep, lines, players, teams, report_markdown(rep)


def test_sc13_markdown_jugador_ausente():
    _, lines, players, teams, md = _main_of(absent_report())
    assert players["P2"] == ["Sin dato"] * 3 and teams["T1"] == ["Sin dato"] * 5
    assert "Sin dato" not in players["P1"] + teams["T2"]
    assert "Sin dato de P2: no se le ha localizado en ningún momento." in lines
    assert "Sin dato de T1: a uno de los dos no se le ha localizado en ningún momento." in lines
    folded, folded_teams = tables(block(md, FOLDED))
    assert folded["P2"] == ["—"] * 3 and folded_teams["T1"] == ["—"] * 5


def test_sc13_markdown_sin_posicion_de_juego():
    _, lines, players, teams, md = _main_of(report_text("J0P2"))
    assert players["P2"] == ["Sin dato"] * 3 and teams["T1"] == ["Sin dato"] * 5
    assert "Sin dato de P2: no se le ha localizado dentro de los puntos." in lines
    assert "Sin dato de T1: a uno de los dos no se le ha localizado dentro de los puntos." in lines
    folded = tables(block(md, FOLDED))[0]
    assert "—" not in folded["P2"]  # el partido entero sí lo tiene


def test_sc13_markdown_pareja_que_nunca_coincide():
    _, lines, _, teams, _ = _main_of(never_together_report())
    assert teams["Ana y Bea"] == ["Sin dato"] * 5
    assert "Sin dato de Ana y Bea: los dos nunca están localizados a la vez." in lines
    assert "Sin dato de Ana y Bea: los dos nunca están localizados a la vez el tiempo suficiente." in lines


def test_sc13_markdown_pareja_que_solo_coincide_en_fotogramas_sueltos():
    _, lines, _, teams, _ = _main_of(isolated_frames_report())
    assert teams["T1"][-1] == "Sin dato" and "Sin dato" not in teams["T1"][:-1]
    assert "Sin dato de T1: los dos nunca están localizados a la vez el tiempo suficiente." in lines


# --------------------------------------------------------------------------------------------- SC14
def test_sc14_fondo_no_es_rotulo_de_la_tactica_y_la_nota_lo_distingue():
    assert (NET_ZONE_MAX, TRANSITION_MAX) == (4.0, 7.0)
    md = report_markdown(json.loads(view_report("marks")))
    for title in (MAIN, FOLDED):
        labels = [ln for ln in block(md, title) if ln.startswith("|")]
        assert labels and not any("fondo" in ln.lower() for ln in labels)
    note = players_note()
    assert f"cambian a {NET_ZONE_MAX:.0f} y {TRANSITION_MAX:.0f} m" in note and "orientativas" in note
    assert "orientativas" in teams_note()
    assert note in block(md, MAIN)


# --------------------------------------------------------------------------------------------- SC18 (f)
OLD_TEXTS = {
    "1.0": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego, los winners y errores ni la táctica",
    "1.1": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego ni la táctica",
    "1.2": "los nombres, las cifras de sólo juego, la fiabilidad ni la táctica",
    "1.3": "la táctica (distancia a la red y separación de la pareja a lo ancho)",
}


def warning_of(version: str) -> str:
    return f"Este informe es de una versión anterior: no trae {OLD_TEXTS[version]}. Vuelve a generarlo."


@pytest.mark.parametrize(("down", "version"), [(to_v10, "1.0"), (to_v11, "1.1"), (to_v12, "1.2"), (to_v13, "1.3")])
def test_sc18_un_informe_anterior_avisa_y_no_trae_la_seccion(down, version):
    old = down(json.loads(view_report("marks")))
    assert old["schema_version"] == version
    validate_report(old)
    assert rv.view(old).warnings[0] == warning_of(version) and not rv.has_tactics(old)
    md = report_markdown(old)
    assert warning_of(version) in md.split("\n")
    assert "Táctica" not in md.replace(warning_of(version), "")
    assert rv.view(old).old == (version != "1.3")


def _without_tactics(md: str, version: str) -> list[str]:
    """El Markdown 1.4 sin las dos secciones de táctica y con la versión `version`."""
    out, skipping = [], False
    for ln in md.split("\n"):
        if ln.startswith("#"):
            skipping = ln in (MAIN, FOLDED)
        elif ln == rv.BALL_NONE:
            skipping = False
        if not skipping:
            out.append(ln.replace("Esquema 1.4 ", f"Esquema {version} "))
    return out


def _figure(value: object, key: str) -> str:
    return f"{key}={value}"


@pytest.mark.parametrize("case", ["marks", "sin puntos", "marks sin pelota", "perdido", "mezcla", "serves"])
def test_sc18_un_1_3_conserva_todo_lo_que_ensenaba(case):
    new = json.loads(view_report(case))
    old = to_v13(json.loads(view_report(case)))
    validate_report(old)
    got = report_markdown(old).split("\n")
    want = _without_tactics(report_markdown(new), "1.3")
    assert got.count(warning_of("1.3")) == 1
    got.remove(warning_of("1.3"))
    got.remove("")  # la línea en blanco que sigue al aviso
    assert sorted(got) == sorted(want) and got == want
    view, before = rv.view(old), rv.view(new)
    assert (view.scope, view.labels, view.marked, view.mixed) == (before.scope, before.labels, before.marked,
                                                                   before.mixed)
    assert view.labels["P1"] == "Ana" and rv.summary(old, view, _figure) == rv.summary(new, before, _figure)
