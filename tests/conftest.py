"""Configuración común de la suite.

T-257: el gate corre en paralelo (`pytest-xdist`, `--dist worksteal`), que reparte la cola en trozos contiguos y
sólo mueve tests que aún no han empezado. Un test largo e indivisible que cae a mitad del trozo de un trabajador
arranca tarde y fija el final de toda la suite (en CI, ~5 min de cola con los otros 3 trabajadores parados). Se
colocan primero: arrancan en el instante 0 y el resto se reparte a su alrededor.

El orden sólo cambia de sitio estos tests; no se quita, se marca ni se modifica ninguno. Es determinista (depende
sólo de los identificadores), como exige xdist: todos los trabajadores deben recoger la misma lista.
"""

from __future__ import annotations

# Identificadores (sin `tests/` ni parámetros) de los tests individuales más largos (> 25 s en local con carga),
# de mayor a menor duración (`--durations=30`, 2026-12-14).
# `test_conftest_order.py` comprueba que siguen existiendo: un renombrado no deja la entrada muerta en silencio.
RUN_FIRST = (
    "test_ball_events.py::test_t233_sc_t4_off_reproduces_main",
    "test_tracking_appearance_failures.py::test_f7_detection_without_descriptor_is_not_a_free_pass",
    "test_ball_events.py::test_t205_outliers_seed7",
    "test_ball_events.py::test_t237_sc2_power_cells_equal_the_macos_figures_on_every_platform",
    "test_tracking_appearance_failures.py::test_f2_no_scenario_exercises_gap_before_change_point",
    "test_tracking_appearance_failures.py::test_t254_t2_cross_origin_not_worse_with_cap",
    "test_ball_events.py::test_t229_sc9_off_reproduces_main_and_a_real_burst_keeps_its_box",
)


def pytest_terminal_summary(terminalreporter, config):
    """Diagnóstico de T-257 (sólo informa, no afecta al resultado): cuántos trabajadores abre `-n auto` y qué CPUs
    ve el proceso. Con `-q` la cabecera de pytest no sale y en CI no había forma de saberlo."""
    import importlib.util
    import os

    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS no tiene sched_getaffinity
        affinity = None
    terminalreporter.write_line(
        f"[T-257] xdist numprocesses={getattr(config.option, 'numprocesses', None)} "
        f"cpu_count={os.cpu_count()} affinity={affinity} "
        f"psutil={'sí' if importlib.util.find_spec('psutil') else 'no'}"
    )


def pytest_collection_modifyitems(items):
    rank = {name: i for i, name in enumerate(RUN_FIRST)}

    def key(item):
        nodeid = item.nodeid.split("tests/", 1)[-1].split("[", 1)[0]
        return rank.get(nodeid, len(rank))

    items.sort(key=key)  # sort estable: el resto conserva su orden
