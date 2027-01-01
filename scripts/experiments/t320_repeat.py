"""Temporal (T-320), se borra antes de la cabeza final. Tres usos:

- plugin de pytest (`-p t320_repeat --t320-repeat N`): repite N veces el test medido sin tocar su cuerpo;
- `churn`: lanza y recoge procesos cortos sin parar (carga);
- `report`: resume un `--junitxml` y distingue «0 fallos» de «no se ejecutó nada».
"""

from __future__ import annotations

import argparse
import collections
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

TARGET = "test_sc23_reference_and_count_against_the_real_proc"


def pytest_addoption(parser):
    parser.addoption("--t320-repeat", type=int, default=0)


def pytest_runtest_call(item):
    """Sin la marca separada por trabajador, las repeticiones se cuentan entre sí: la medida no vale y se dice."""
    if getattr(item, "originalname", None) == TARGET and item.config.getoption("--t320-repeat"):
        assert item.module.agent.RUN_VAR == f"PADEL_CPU_RUN_{os.getpid()}", "T320: marca sin separar por trabajador"


def pytest_generate_tests(metafunc):
    times = metafunc.config.getoption("--t320-repeat")
    if metafunc.function.__name__ != TARGET or not times:
        return
    metafunc.parametrize("t320_round", range(times), indirect=True)


try:
    import pytest
except ImportError:  # `report` y `churn` no lo necesitan
    pytest = None

if pytest is not None:

    @pytest.fixture(autouse=True)  # `autouse`: el test no la pide, y pytest poda las que nadie pide
    def t320_round(request, monkeypatch):
        # El test usa siempre el mismo identificador de ejecución: con `-n 4`, cada trabajador contaría los procesos
        # marcados de los otros. La variable de la marca se separa por trabajador; ni el test ni el recuento cambian.
        if getattr(request.node, "originalname", None) == TARGET and request.config.getoption("--t320-repeat"):
            monkeypatch.setattr(request.module.agent, "RUN_VAR", f"PADEL_CPU_RUN_{os.getpid()}")


def churn() -> None:
    while True:
        subprocess.run(["true"], check=False)


def report(args) -> int:
    try:
        cases = list(ET.parse(args.xml).getroot().iter("testcase"))
    except (OSError, ET.ParseError) as e:
        print(f"NO SE EJECUTÓ NADA: sin informe de pytest ({type(e).__name__})")
        return 1
    ran, failures = 0, []
    for case in cases:
        if not case.get("name", "").startswith(args.only) or case.find("skipped") is not None:
            continue
        ran += 1
        bad = case.find("failure")
        if bad is None:
            bad = case.find("error")
        if bad is not None:
            failures.append(bad.get("message", "").strip())
    print(f"tests «{args.only}»: {ran} ejecuciones (esperadas {args.expected}), {len(failures)} fallos")
    for message, times in collections.Counter(failures).most_common():
        print(f"  {times} x {message[:600]}")
    if ran != args.expected:
        print("NO VÁLIDO: " + ("no se ejecutó nada" if not ran else "faltan o sobran ejecuciones"))
        return 1
    if args.fail_on_failure and failures:
        return 1
    if args.all_fail_with and (len(failures) != ran or not all(args.all_fail_with in m for m in failures)):
        print(f"NO VÁLIDO: todos tenían que fallar con {args.all_fail_with}")
        return 1
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("churn")
    rep = sub.add_parser("report")
    rep.add_argument("xml")
    rep.add_argument("--expected", type=int, required=True)
    rep.add_argument("--only", default=TARGET)
    rep.add_argument("--fail-on-failure", action="store_true")
    rep.add_argument("--all-fail-with")
    args = parser.parse_args(argv)
    if args.action == "churn":
        churn()
    return report(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
