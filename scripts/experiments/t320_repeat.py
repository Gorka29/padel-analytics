"""Temporal (T-320), se borra antes de la cabeza final. Cuatro usos:

- plugin de pytest (`-p t320_repeat --t320-repeat N`): repite N veces el test medido sin tocar su cuerpo y apunta
  cuántas pasadas usó cada recuento;
- `churn [--pause S]`: lanza y recoge procesos cortos sin parar (parte de la carga);
- `load --pause S --log F -- ORDEN…`: ejecuta la orden con 4 `churn` y la suite en bucle, y comprueba la carga;
- `report`: resume un `--junitxml`, clasifica todos los fallos y distingue «0 fallos» de «no se ejecutó nada».
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

TARGET = "test_sc23_reference_and_count_against_the_real_proc"
PASSES = "t320_pasadas"
CHURNS = 4
# la suite del agente en bucle, sin el test medido ni los que dejan zombis o vacíos a propósito (t320)
SUITE = ('pytest tests/test_pc3080_cpu.py -k "not reference_and_count_against_the_real_proc and not t320" '
         '-p no:cacheprovider --basetemp="${RUNNER_TEMP:-/tmp}/carga"')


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


def count_passes(agent, monkeypatch, properties: list) -> None:
    """Envuelve `_scan` y `count_processes` sin cambiar lo que devuelven: apunta las pasadas y si alguna vio un vacío.

    El agente de `antes` no tiene `_scan`: ahí no se apunta nada.
    """
    if not hasattr(agent, "_scan"):
        return
    scan, count, seen = agent._scan, agent.count_processes, [0, False]

    def scanning(*args):
        found, denied = scan(*args)
        seen[0] += 1
        seen[1] = seen[1] or any(why == "vacío" for _entry, why, _started in denied)
        return found, denied

    def counting(run):
        seen[:] = 0, False
        try:
            return count(run)
        finally:
            properties.append((PASSES, f"{seen[0]}{' vacío' if seen[1] else ''}"))

    monkeypatch.setattr(agent, "_scan", scanning)
    monkeypatch.setattr(agent, "count_processes", counting)


try:
    import pytest
except ImportError:  # `report`, `churn` y `load` no lo necesitan
    pytest = None

if pytest is not None:

    @pytest.fixture(autouse=True)  # `autouse`: el test no la pide, y pytest poda las que nadie pide
    def t320_round(request, monkeypatch):
        # El test usa siempre el mismo identificador de ejecución: con `-n 4`, cada trabajador contaría los procesos
        # marcados de los otros. La variable de la marca se separa por trabajador; ni el test ni el recuento cambian.
        if getattr(request.node, "originalname", None) == TARGET and request.config.getoption("--t320-repeat"):
            monkeypatch.setattr(request.module.agent, "RUN_VAR", f"PADEL_CPU_RUN_{os.getpid()}")
            count_passes(request.module.agent, monkeypatch, request.node.user_properties)


# --- carga -------------------------------------------------------------------------------------------------


def churn(pause: float) -> int:
    """Hasta SIGTERM. Al acabar dice su pausa y cuántos lanzó: `load` comprueba que la pausa ha actuado."""
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    launched, begin = 0, time.monotonic()
    while not stop:
        subprocess.run(["true"], check=False)
        launched += 1
        if pause:
            time.sleep(pause)
    print(f"churn: pausa {pause:g} s, {launched} procesos en {time.monotonic() - begin:.3f} s", flush=True)
    return 0


def churn_problem(said: str, pause: float) -> str | None:
    """Por qué la línea final de un `churn` no vale, o None."""
    m = re.fullmatch(r"churn: pausa (\S+) s, (\d+) procesos en (\S+) s", said.strip())
    if not m:
        return "no ha dicho qué hizo"
    told, launched, seconds = float(m[1]), int(m[2]), float(m[3])
    if told != pause:
        return f"pausa {told:g} en lugar de {pause:g}"
    if not launched:
        return "no ha lanzado nada"
    if pause and launched > seconds / pause + 1:
        return f"la pausa no ha actuado: {launched} procesos en {seconds:g} s"
    return None


def load(args) -> int:
    """La orden con la carga. Sin carga completa hasta el final, «0 fallos» no diría nada: sale con 1."""
    churns = [subprocess.Popen([sys.executable, __file__, "churn", "--pause", str(args.pause)],
                               stdout=subprocess.PIPE, text=True) for _ in range(CHURNS)]
    loop = None
    try:
        with open(args.log, "w") as log:
            loop = subprocess.Popen(["bash", "-c", f"while true; do {args.suite}; echo 'vuelta de carga acabada'; done"],
                                    stdout=log, stderr=log, start_new_session=True)
        time.sleep(args.warmup)
        print(f"carga: pausa {args.pause:g} s", flush=True)
        code = subprocess.run(args.command, check=False).returncode
        living = sum(p.poll() is None for p in churns)
        looping = loop.poll() is None
    finally:
        if loop is not None:
            try:
                os.killpg(loop.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for p in churns:
            p.terminate()
        said = []
        for p in churns:
            try:
                said.append(p.communicate(timeout=10)[0])
            except subprocess.TimeoutExpired:
                p.kill()
                said.append(p.communicate()[0])
    with open(args.log, errors="replace") as log:
        lines = [line.rstrip() for line in log if re.search(r"passed|failed|rror", line)]
    rounds = sum(bool(re.search(r"\d+ passed", line)) for line in lines)
    print(f"carga al acabar: {living} de {CHURNS} churn vivos, bucle {'vivo' if looping else 'muerto'}, "
          f"{rounds} vueltas con tests pasados")
    print("\n".join(lines[-5:]))
    problems = [why for why in (churn_problem(s, args.pause) for s in said) if why]
    for s in said:
        print(f"  {s.strip()}")
    print(f"la orden salió con {code}")
    if living != CHURNS or not looping or not rounds or problems:
        print(f"::error::NO VÁLIDO: la orden no ha tenido la carga completa {'; '.join(problems)}")
        return 1
    # con `--allow-failures`, el 1 de pytest (tests en rojo) lo juzga `report`
    return 0 if code == 0 or (args.allow_failures and code == 1) else 1


# --- resumen -----------------------------------------------------------------------------------------------


def process_classes(message: str) -> list[str]:
    """Clase de cada proceso de un `Uncountable` de `count` (tabla «Qué mensaje cuenta» del diseño)."""
    m = re.search(r"ilegibles de procesos no anteriores al ayudante: \d+ \(nombres: [^;]*; (.*)\)", message, re.DOTALL)
    if not m:
        return []
    classes = []
    for detail in m[1].split("; "):
        more = re.fullmatch(r"y (\d+) más", detail)
        if more:
            classes += ["sin clase (y N más)"] * int(more[1])
            continue
        error, _, rest = detail.partition(", ")
        end = rest.partition(", ")[2]
        if end == "no se pudo releer":
            classes.append("otra")
        elif error == "vacío":
            classes.append("vacío")
        elif error != "EACCES":
            classes.append("otra")
        elif end == "ya no existe":
            classes.append("sin clase")
        elif end == "sigue: estado Z" or re.fullmatch(r"sigue: estado \S saliendo", end):
            classes.append("H1")
        else:
            classes.append("otra")
    return classes


def failure_class(message: str) -> str:
    """Clase de un fallo entero. Un proceso «de otra» basta; si no, manda H1, luego «vacío» y luego sin clase."""
    if "Uncountable" in message:
        classes = process_classes(message)
        for name in ("otra", "H1", "vacío"):
            if name in classes:
                return f"Uncountable {name}"
        return "Uncountable sin clase" if classes else "Uncountable otra"
    m = re.search(r"assert \(?(\d+) == (\d+)\b", message)
    return f"aserción {m[1]} == {m[2]}" if m and m[1] != m[2] else "otra"


ACCEPTED = ("Uncountable H1", "Uncountable vacío", "Uncountable sin clase")  # en la carga extrema (SC17)


def _counted(counter: collections.Counter) -> str:
    return "; ".join(f"{name}: {times}" for name, times in sorted(counter.items())) or "ninguno"


def report(args) -> int:
    try:
        cases = list(ET.parse(args.xml).getroot().iter("testcase"))
    except (OSError, ET.ParseError) as e:
        print(f"NO SE EJECUTÓ NADA: sin informe de pytest ({type(e).__name__})")
        return 1
    ran, failures, others, passes, uncounted = 0, [], [], [], 0
    for case in cases:
        if case.find("skipped") is not None:
            continue
        bad = case.find("failure")
        if bad is None:
            bad = case.find("error")
        message = None if bad is None else bad.get("message", "").strip()
        if not case.get("name", "").startswith(args.only):
            if message is not None:
                others.append((case.get("name", ""), message))
            continue
        ran += 1
        if message is not None:
            failures.append((case.get("name", ""), message))
        mine = [p.get("value", "") for p in case.iter("property") if p.get("name") == PASSES]
        passes += mine
        uncounted += not mine or any(v.split()[:1] in ([], ["0"]) for v in mine)
    messages = [m for _name, m in failures]
    classes = collections.Counter(map(failure_class, messages))
    print(f"tests «{args.only}»: {ran} ejecuciones (esperadas {args.expected}), {len(failures)} fallos")
    print(f"  fallos por clase: {_counted(classes)}")
    print(f"  procesos de los Uncountable: {_counted(collections.Counter(c for m in messages for c in process_classes(m)))}")
    if passes:
        used = collections.Counter(int(v.split()[0]) for v in passes)
        print(f"  pasadas por recuento: {_counted_passes(used)}; máximo {max(used)}; "
              f"{sum('vacío' in v for v in passes)} recuentos vieron un vacío, de {len(passes)}")
    if args.need_h1:
        print(f"  H1 con estado: {classes['Uncountable H1']} (la carga vale con al menos {args.need_h1})")
    odd = collections.Counter(m for m in messages if failure_class(m) in ("otra", "Uncountable otra"))
    for message, times in odd.most_common(20):
        print(f"  de otra clase, {times} x {message[:600]}")
    for message, times in collections.Counter(messages).most_common(5):
        print(f"  {times} x {message[:600]}")
    if args.all_fail or args.all_fail_with:
        for name, message in failures:
            print(f"  falla {name}: {message[:200]}")
    if others:
        print(f"  otros tests en rojo: {len(others)}")
        for name, message in others[:60]:
            print(f"    {name}: {message[:200]}")

    why = []
    if ran != args.expected:
        why.append("NO VÁLIDO: " + ("no se ejecutó nada" if not ran else "faltan o sobran ejecuciones"))
    if args.passes and uncounted:
        why.append(f"NO VÁLIDO: {uncounted} ejecuciones sin pasadas contadas")
    if args.fail_on_failure and failures:
        why.append("ROJO: no se admite ningún fallo")
    if args.max_uncountable is not None:
        unaccepted = sum(times for name, times in classes.items() if name not in ACCEPTED)
        if unaccepted or len(failures) - unaccepted > args.max_uncountable:
            why.append(f"ROJO: {unaccepted} fallos no admitidos y {len(failures) - unaccepted} Uncountable "
                       f"(tope {args.max_uncountable})")
    if (args.all_fail or args.all_fail_with) and len(failures) != ran:
        why.append("NO VÁLIDO: todos tenían que fallar")
    if args.all_fail_with and not all(args.all_fail_with in m for m in messages):
        why.append(f"NO VÁLIDO: todos tenían que fallar con {args.all_fail_with}")
    if args.no_other_failures and others:
        why.append("ROJO: hay otros tests en rojo")
    for line in why:
        print(line)
    return 1 if why else 0


def _counted_passes(used: collections.Counter) -> str:
    return ", ".join(f"{passes}: {times}" for passes, times in sorted(used.items()))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("churn").add_argument("--pause", type=float, default=0.0)
    loaded = sub.add_parser("load")
    loaded.add_argument("--pause", type=float, required=True)
    loaded.add_argument("--log", required=True)
    loaded.add_argument("--warmup", type=float, default=5.0)
    loaded.add_argument("--suite", default=SUITE)
    loaded.add_argument("--allow-failures", action="store_true")
    loaded.add_argument("command", nargs="+")
    rep = sub.add_parser("report")
    rep.add_argument("xml")
    rep.add_argument("--expected", type=int, required=True)
    rep.add_argument("--only", default=TARGET)
    rep.add_argument("--fail-on-failure", action="store_true")
    rep.add_argument("--max-uncountable", type=int)
    rep.add_argument("--passes", action="store_true")
    rep.add_argument("--need-h1", type=int, default=0)
    rep.add_argument("--all-fail", action="store_true")
    rep.add_argument("--all-fail-with")
    rep.add_argument("--no-other-failures", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "churn":
        return churn(args.pause)
    return load(args) if args.action == "load" else report(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
