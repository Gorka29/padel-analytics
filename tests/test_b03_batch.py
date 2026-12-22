"""T-140 · SC-K1…SC-K6: tandas de B-03 (`padel bench b03 batch`) con `run_step` y reloj falsos."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import pytest

from padel import cli
from padel.bench import b03_batch as bb

JOBS = ["fm-a-s0", "fm-b-s0", "fm-c-s0"]
STEPS = [["probe", "--x", "1"], ["train", "--data", "{data}", "--out", "{out}"],
         ["predict", "--split", "val", "--out", "{out}"], ["predict", "--split", "test", "--out", "{out}"],
         ["score", "--out", "{out}"]]


def write_plan(tmp: Path, name="plans/fm.json", *, shared=None, jobs=None) -> str:
    shared = [["cache", "--clip", "F", "--data", "{data}"], ["cache", "--clip", "M", "--data", "{data}"]] if shared is None else shared
    jobs = [{"id": j, "steps": STEPS} for j in JOBS] if jobs is None else jobs
    p = tmp / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"plan": "fm", "shared": shared, "jobs": jobs}))
    return name


class Fake:
    """`run_step` falso con reloj falso: registra inicio y fin de cada llamada y escribe un fichero por paso."""

    def __init__(self, minutes=1.0, rc=None, log_lines=None, timeouts=()):
        self.t = 0.0
        self.calls = []
        self.minutes = minutes
        self.rc = rc or {}  # (paso, nº de llamada) → código
        self.log_lines = log_lines
        self.timeouts = set(timeouts)  # (paso, nº de llamada) que se pasan del vigilante

    def clock(self):
        return self.t

    def __call__(self, args, log, timeout_s):
        idx = len(self.calls)
        out = Path(args[args.index("--out") + 1]) if "--out" in args else None
        start = self.t
        self.t += self.minutes * 60
        self.calls.append({"args": args, "start": start, "end": self.t, "timeout_s": timeout_s, "idx": idx})
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join(self.log_lines or [f"paso {args[0]}"]) + "\n")
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{args[0]}-{idx}.txt").write_text(f"salida {idx}")
        if (args[0], idx) in self.timeouts:
            return -9, True
        return self.rc.get((args[0], idx), 0), False


def run(tmp, fake, plan, *, max_minutes=90.0, monkeypatch=None):
    out, data = tmp / "out", tmp / "data"
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = bb.run_batch(plan, data, out, max_minutes, run_step=fake, clock=fake.clock,
                            now=lambda: datetime(2026, 12, 18, 12, 0, 0), home=tmp / "home", commit="c0ffee")
    summary = json.loads((out / "batch_summary.json").read_text()) if (out / "batch_summary.json").exists() else None
    return code, summary, buf.getvalue().splitlines()


@pytest.fixture()
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- SC-K1 ---------------------------------------------------------------------------------------------------------
def test_sc_k1_orden_serie_y_argumentos(cwd):
    plan = write_plan(cwd)
    f = Fake(minutes=1.0)
    code, summ, lines = run(cwd, f, plan)
    assert code == 0 and all(s["status"] == "done" for s in summ["steps"])
    names = [c["args"][0] for c in f.calls]
    assert names == ["cache", "cache"] + ["probe", "train", "predict", "predict", "score"] * 3
    for a, b in zip(f.calls, f.calls[1:], strict=False):
        assert a["end"] <= b["start"]  # nunca dos pasos a la vez
    out = cwd / "out"
    c0 = f.calls[0]["args"]
    assert c0[:2] == ["cache", "--clip"] and "--resume" in c0 and "--max-minutes" in c0
    assert str(cwd / "data") in c0  # `{data}` se pasa tal cual
    train = f.calls[3]["args"]
    assert train[train.index("--out") + 1] == str(out / "fm-a-s0") and "--resume" in train
    probe = f.calls[2]["args"]
    assert "--resume" not in probe and "--max-minutes" in probe and "--out" not in probe
    score = f.calls[6]["args"]
    assert score[score.index("--out") + 1] == str(out / "fm-a-s0") and "--resume" not in score
    mm = int(score[score.index("--max-minutes") + 1])
    assert mm == int(90 - f.calls[6]["start"] / 60 - 2)
    assert (out / "shared").parent.exists() and summ["plan"] == "fm" and summ["commit"] == "c0ffee"
    assert len(lines) <= len(summ["steps"]) + 1  # una línea por paso y una final


# --- SC-K2 ---------------------------------------------------------------------------------------------------------
def test_sc_k2_fallo_de_un_paso_corta_su_trabajo_pero_no_los_demas(cwd):
    plan = write_plan(cwd)
    f = Fake(rc={("train", 3): 1}, log_lines=["Traceback...", "CUDA out of memory"])  # train del trabajo 1 (llamada 3)
    code, summ, _ = run(cwd, f, plan)
    assert code == 1
    by = {(s["id"], s["step"], s["k"]): s["status"] for s in summ["steps"]}
    assert by[("fm-a-s0", "train", 1)] == "failed"
    assert by[("fm-a-s0", "predict", 2)] == by[("fm-a-s0", "predict", 3)] == by[("fm-a-s0", "score", 4)] == "skipped_dep"
    assert all(by[(j, s, k)] == "done" for j in JOBS[1:] for k, s in enumerate(["probe", "train", "predict", "predict", "score"]))
    failed = next(s for s in summ["steps"] if s["status"] == "failed")
    assert failed["tail"][-1] == "CUDA out of memory"
    assert len(f.calls) == 2 + 2 + 5 + 5  # shared + probe/train del 1 + trabajos 2 y 3 completos


def test_sc_k2_fallo_de_shared_deja_todos_los_trabajos_en_skipped_dep(cwd):
    plan = write_plan(cwd)
    f = Fake(rc={("cache", 0): 1})
    code, summ, _ = run(cwd, f, plan)
    assert code == 1 and len(f.calls) == 1 + 0  # el segundo `cache` de shared también es dependiente
    sts = {(s["id"], s["status"]) for s in summ["steps"]}
    assert ("shared", "failed") in sts and ("shared", "skipped_dep") in sts
    assert all(s["status"] == "skipped_dep" for s in summ["steps"] if s["id"] in JOBS)


def test_sc_k2_un_paso_que_pasa_de_restante_mas_5_se_mata_y_es_timeout(cwd):
    plan = write_plan(cwd)
    f = Fake(timeouts={("predict", 4)})  # el primer predict del trabajo 1
    code, summ, _ = run(cwd, f, plan)
    assert code == 1
    s = next(x for x in summ["steps"] if x["status"] == "timeout")
    assert (s["id"], s["step"]) == ("fm-a-s0", "predict") and "tail" in s
    assert f.calls[4]["timeout_s"] == pytest.approx((90 - f.calls[4]["start"] / 60 - 2 + 5) * 60)
    after = [x["status"] for x in summ["steps"] if x["id"] == "fm-a-s0"][3:]
    assert after == ["skipped_dep", "skipped_dep"]
    assert all(x["status"] == "done" for x in summ["steps"] if x["id"] in JOBS[1:])


# --- SC-K3 ---------------------------------------------------------------------------------------------------------
def test_sc_k3_tiempo_parcial_y_reanudacion_con_el_mismo_plan(cwd):
    plan = write_plan(cwd)
    f1 = Fake(minutes=1.0, rc={("train", 3): 10})  # el train del trabajo 1 agota su tramo
    code, summ, _ = run(cwd, f1, plan)
    assert code == 10
    st = [(s["id"], s["step"], s["status"]) for s in summ["steps"]]
    assert ("fm-a-s0", "train", "partial") in st
    after = st[st.index(("fm-a-s0", "train", "partial")) + 1:]
    assert after and all(x[2] == "pending" for x in after)
    assert len(f1.calls) == 4  # 2 caches + probe + train
    # reanudación: el mismo plan y el mismo {data}
    f2 = Fake(minutes=1.0)
    code2, summ2, _ = run(cwd, f2, plan)
    assert code2 == 0
    s2 = {(s["id"], s["step"], s["k"]): s["status"] for s in summ2["steps"]}
    assert s2[("shared", "cache", 0)] == s2[("shared", "cache", 1)] == s2[("fm-a-s0", "probe", 0)] == "already_done"
    assert s2[("fm-a-s0", "train", 1)] == "done"
    first = next(c for c in f2.calls if c["args"][0] == "train")
    assert "--resume" in first["args"]
    assert [c["args"][0] for c in f2.calls].count("cache") == 0
    done_union = {k for k, v in s2.items() if v in ("done", "already_done")}
    f3 = Fake(minutes=1.0)
    out3 = cwd / "alt"
    out3.mkdir()
    # tanda sin corte (otro {data}) = mismos pasos hechos
    plan2 = write_plan(cwd, "plans/fm2.json")
    buf = io.StringIO()
    with redirect_stdout(buf):
        bb.run_batch(plan2, cwd / "data2", out3, 90.0, run_step=f3, clock=f3.clock, home=cwd / "home", commit="x")
    full = json.loads((out3 / "batch_summary.json").read_text())
    assert {(s["id"], s["step"], s["k"]) for s in full["steps"] if s["status"] == "done"} == done_union


def test_sc_k3_ningun_paso_se_lanza_con_menos_minutos_que_su_minimo(cwd):
    plan = write_plan(cwd)
    f = Fake(minutes=20.0)  # cada paso gasta 20 min: tras 3 pasos quedan < 10 para un `train`
    code, summ, _ = run(cwd, f, plan, max_minutes=70.0)
    assert code == 10
    for c in f.calls:
        a = c["args"]
        left = int(a[a.index("--max-minutes") + 1])
        assert left >= bb.MIN_MINUTES[a[0]]
    pend = [s for s in summ["steps"] if s["status"] == "pending"]
    assert pend and summ["steps"][-1]["status"] == "pending"
    first_pending = next(i for i, s in enumerate(summ["steps"]) if s["status"] == "pending")
    assert all(s["status"] == "pending" for s in summ["steps"][first_pending:])  # no reordena pasos cortos


def test_sc_k3_un_plan_con_argv_cambiado_en_un_paso_hecho_lo_rehace(cwd):
    plan = write_plan(cwd)
    run(cwd, Fake(), plan)
    changed = [dict(j, steps=[["probe", "--x", "2"], *STEPS[1:]]) if j["id"] == "fm-a-s0" else j
               for j in [{"id": x, "steps": STEPS} for x in JOBS]]
    plan = write_plan(cwd, jobs=changed)
    f = Fake()
    code, summ, _ = run(cwd, f, plan)
    assert code == 0
    assert [c["args"][0] for c in f.calls] == ["probe"]
    s = next(x for x in summ["steps"] if x["status"] == "done")
    assert (s["id"], s["step"]) == ("fm-a-s0", "probe")


# --- SC-K4 ---------------------------------------------------------------------------------------------------------
def test_sc_k4_salida_acotada_y_rutas_sustituidas(cwd):
    plan = write_plan(cwd, jobs=[{"id": "m1", "steps": [["train", "--out", "{out}"]]}], shared=[])
    data, out, home = cwd / "data", cwd / "out", cwd / "home"
    noisy = [f"linea {i}" for i in range(10000)] + [
        f"error leyendo {data}/b03/cache/x", f"escribiendo {out}/m1/train_status.json", f"usuario {home}/AppData/x"]
    f = Fake(rc={("train", 0): 1}, log_lines=noisy)
    code, summ, lines = run(cwd, f, plan)
    assert code == 1 and len(lines) <= len(summ["steps"]) + 1
    row = summ["steps"][0]
    assert len(row["tail"]) == 20 and all(len(t) <= 200 for t in row["tail"])
    joined = " ".join(row["tail"])
    assert "{data}/b03/cache/x" in joined and "{out}/m1/train_status.json" in joined and "<home>/AppData/x" in joined
    text = (out / "batch_summary.json").read_text()
    for real in (str(data), str(out), str(home)):
        assert real not in text
    logs = list((data / "b03" / "logs" / "fm").rglob("*.log"))
    assert len(logs) == 1 and logs[0].read_text().count("\n") == len(noisy)  # el log completo se queda en {data}
    assert not any("linea 5000" in p.read_text() for p in out.rglob("*") if p.is_file())


# --- SC-K5 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    {"shared": [["batch", "--plan", "x"]]},
    {"shared": [["desconocido"]]},
    {"jobs": [{"id": "a", "steps": [["train", "--max-minutes", "5"]]}]},
    {"jobs": [{"id": "a", "steps": [["train", "--resume"]]}]},
    {"jobs": [{"id": "a", "steps": [["train", "--out", "{home}/x"]]}]},
    {"jobs": [{"id": "a", "steps": [["score"]]}, {"id": "a", "steps": [["score"]]}]},
    {"jobs": [{"id": "Mayus", "steps": [["score"]]}]},
    {"jobs": [{"id": "x" * 33, "steps": [["score"]]}]},
    {"jobs": [{"id": "shared", "steps": [["score"]]}]},
])
def test_sc_k5_plan_invalido_sale_con_2_sin_llamar_a_nada(cwd, bad):
    jobs = bad.get("jobs", [{"id": "ok", "steps": [["score"]]}])
    plan = write_plan(cwd, shared=bad.get("shared", []), jobs=jobs)
    f = Fake()
    code, summ, lines = run(cwd, f, plan)
    assert code == 2 and f.calls == [] and summ is None and "plan inválido" in lines[0]


@pytest.mark.parametrize("path", ["../plan.json", "/abs/plan.json", "C:\\plan.json", "a/../b.json"])
def test_sc_k5_ruta_de_plan_con_punto_punto_o_absoluta(cwd, path):
    f = Fake()
    code, _, lines = run(cwd, f, path)
    assert code == 2 and f.calls == [] and "ruta de plan" in lines[0]


def test_sc_k5_plan_ilegible(cwd):
    (cwd / "p.json").write_text("{no json")
    assert run(cwd, Fake(), "p.json")[0] == 2
    assert run(cwd, Fake(), "no-existe.json")[0] == 2


# --- SC-K6 ---------------------------------------------------------------------------------------------------------
def test_las_ordenes_de_cpu_aceptan_el_max_minutes_que_pone_la_tanda(cwd):
    for argv in (["bench", "b03", "score", "--help"], ["bench", "b03", "check-gt", "--help"],
                 ["bench", "b03", "check-data", "--help"], ["bench", "b03", "batch", "--help"]):
        buf = io.StringIO()
        with pytest.raises(SystemExit) as e, redirect_stdout(buf):
            cli.main(argv)
        assert e.value.code == 0 and "--max-minutes" in buf.getvalue()
