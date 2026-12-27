"""Configuración común de la suite.

T-257: el gate corre en paralelo (`pytest-xdist`, `--dist worksteal`), que reparte la cola en trozos contiguos y
sólo mueve tests que aún no han empezado. Un test largo e indivisible que cae a mitad del trozo de un trabajador
arranca tarde y fija el final de toda la suite (en CI, ~5 min de cola con los otros 3 trabajadores parados). Se
colocan primero: arrancan en el instante 0 y el resto se reparte a su alrededor.

T-304: en CI la suite se reparte entre varios runners con `PADEL_SHARD=k/n`. Sin la variable (local, `ship_pr.py`,
hook `Stop`) corre todo. Cada test cae en exactamente un trozo; un valor mal escrito es un error, nunca «corre lo
que puedas».

El orden y el reparto son deterministas (dependen sólo de los identificadores y de `PADEL_SHARD`), como exige
xdist: todos los trabajadores deben recoger la misma lista.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

# (identificador sin `tests/`, segundos) de los tests más largos: mediana de CI en 3.13 sobre 16 runs del 26 y 27 de
# diciembre (docs/progress/T-304.md). Sirven para que arranquen primero y para equilibrar los trozos.
# `test_conftest_order.py` comprueba que siguen existiendo: un renombrado no deja la entrada muerta en silencio.
_BALL = "test_ball_events.py::test_"
_APP = "test_tracking_appearance_failures.py::test_"
_B02 = "test_b02.py::test_"
_SERVE = "test_serve_judge.py::test_"
_HEAT = "test_heatmap.py::test_sc3_parado_en_una_celda"
HEAVY = (
    (_BALL + "t233_sc_t4_off_reproduces_main", 238),
    (_APP + "f7_detection_without_descriptor_is_not_a_free_pass", 134),
    (_B02 + "sc14_t240_dos_score_mismos_bytes_y_tabla_por_tramos", 78),
    (_BALL + "t237_sc2_power_cells_equal_the_macos_figures_on_every_platform", 76),
    (_APP + "f3b_geometric_partner_crossings_with_appearance", 75),
    (_APP + "f2_no_scenario_exercises_gap_before_change_point", 75),
    (_APP + "t254_t2_cross_origin_not_worse_with_cap[R]", 70),
    (_B02 + "sc_c1_c2_score_swap_geo_dos_brazos_conviven", 69),
    (_APP + "f3b_rivals_crossing_during_side_change", 68),
    (_APP + "t254_t2_cross_origin_not_worse_with_cap[NV]", 67),
    (_BALL + "t205_outliers_seed7", 65),
    (_APP + "t254_weight_eff_not_off_when_inf_is_on[R]", 61),
    (_APP + "f11_known_limitation_boxes_overlap_without_being_close_on_court", 60),
    (_APP + "f3a_rivals_crossing_at_the_net_are_not_swapped", 57),
    (_BALL + "t229_sc9_off_reproduces_main_and_a_real_burst_keeps_its_box", 56),
    (_APP + "t254_weight_eff_not_off_when_inf_is_on[NV]", 53),
    (_HEAT + "[rows7-cols7]", 42),
    (_B02 + "sc22_dos_score_mismos_bytes", 35),
    (_HEAT + "[rows3-cols3]", 35),
    (_BALL + "t228_sc10_off_never_enters_the_new_branches", 34),
    (_SERVE + "sc5_las_bandas_son_el_p99_medido_en_1000_1199[2.0-const1]", 33),
    (_SERVE + "sc3_criterio_con_noise_1", 33),
    (_SERVE + "sc4_criterio_con_noise_2", 32),
    (_APP + "t249_pair_learns_again_after_the_cap_when_the_mate_never_returns[0.0]", 31),
    (_APP + "t249_pair_learns_again_after_the_cap_when_the_mate_never_returns[2.0]", 31),
    (_SERVE + "sc5_las_bandas_son_el_p99_medido_en_1000_1199[1.0-const0]", 29),
    (_HEAT + "[rows4-cols4]", 28),
    (_APP + "f1_duplicate_detection_of_p1_does_not_reopen_the_lost_partner_failure", 26),
    (_HEAT + "[rows0-cols0]", 26),
    (_HEAT + "[rows5-cols5]", 26),
)
_COST = dict(HEAVY)


def _cost(nodeid: str) -> int:
    """Segundos de un test pesado; 0 para el resto."""
    return _COST.get(nodeid.split("tests/", 1)[-1], 0)


def parse_shard(value: str | None) -> tuple[int, int]:
    """`(k, n)` de `PADEL_SHARD`; `(1, 1)` sin la variable. Falla cerrado con cualquier otra cosa."""
    if value is None:
        return 1, 1
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", value)
    if match:
        k, n = int(match[1]), int(match[2])
        if 1 <= k <= n:
            return k, n
    raise pytest.UsageError(f"PADEL_SHARD={value!r}: se espera `k/n` con 1 <= k <= n")


def split(nodeids: list[str], k: int, n: int) -> list[bool]:
    """Qué tests tocan al trozo `k` de `n`: los pesados, de mayor a menor, al trozo menos cargado; el resto, por
    posición módulo `n`."""
    shard = [0] * len(nodeids)
    loads = [0] * n
    rest = 0
    for i in sorted(range(len(nodeids)), key=lambda i: (-_cost(nodeids[i]), i)):
        cost = _cost(nodeids[i])
        if cost:
            shard[i] = loads.index(min(loads))
            loads[shard[i]] += cost
        else:
            shard[i] = rest % n
            rest += 1
    return [s == k - 1 for s in shard]


def _cpu_model() -> str | None:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:  # macOS no lo tiene
        return None
    match = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
    return match[1].strip() if match else None


def pytest_configure(config):
    parse_shard(os.environ.get("PADEL_SHARD"))  # falla antes de arrancar trabajadores


@pytest.hookimpl(trylast=True)  # después del filtro `-m`: se reparte lo que de verdad va a correr
def pytest_collection_modifyitems(config, items):
    k, n = parse_shard(os.environ.get("PADEL_SHARD"))
    mask = split([item.nodeid for item in items], k, n)
    total = len(items)
    dropped = [item for item, keep in zip(items, mask, strict=True) if not keep]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = [item for item, keep in zip(items, mask, strict=True) if keep]
    items.sort(key=lambda item: -_cost(item.nodeid))  # sort estable: el resto conserva su orden
    config.padel_shard_counts = (len(items), total)
    workeroutput = getattr(config, "workeroutput", None)
    if workeroutput is not None:  # trabajador de xdist: el recuento viaja al controlador al cerrarse
        workeroutput["padel_shard"] = [len(items), total]


@pytest.hookimpl(optionalhook=True)  # sólo existe con xdist
def pytest_testnodedown(node, error):
    counts = getattr(node, "workeroutput", {}).get("padel_shard")
    if counts:
        node.config.padel_shard_counts = tuple(counts)


def pytest_terminal_summary(terminalreporter, config):
    """Diagnóstico de T-257 y T-304 (sólo informa, no afecta al resultado): cuántos trabajadores abre `-n auto`,
    qué CPU ve el proceso y qué trozo ha corrido. Con `-q` la cabecera de pytest no sale y en CI no había forma de
    saberlo."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS no tiene sched_getaffinity
        affinity = None
    k, n = parse_shard(os.environ.get("PADEL_SHARD"))
    selected, total = getattr(config, "padel_shard_counts", ("?", "?"))
    terminalreporter.write_line(
        f"[T-257] xdist numprocesses={getattr(config.option, 'numprocesses', None)} "
        f"cpu_count={os.cpu_count()} affinity={affinity} "
        f"psutil={'sí' if importlib.util.find_spec('psutil') else 'no'} "
        f"cpu_model={_cpu_model()!r} trozo={k}/{n} tests={selected}/{total}"
    )
