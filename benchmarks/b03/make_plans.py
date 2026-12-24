"""Genera los planes de tanda de B-03 (T-140) con los argv reales: `python benchmarks/b03/make_plans.py`.

Escribe `benchmarks/b03/plans/{fm,mf,fm-runpod,fm-w576-eval}.json` y los de semilla 1: `fm-seed1-{tnbg,wasb}.json`
(T-289, `seed1_plans()`) y `fm-seed1-w576{,-eval}.json` (T-292, `seed1_w576_plans()`). `fm-seed1-wasb.json` es de
`wasb@288x512`, que con FM@v2 quedó tercero: **no se lanza**. Cada paso es el argv de un subcomando de `padel bench b03` sin el prefijo; los comodines son sólo `{data}` y
`{out}` (la tanda pone `--max-minutes` y `--resume`).

Un modelo, un host (`b03.TRAIN_HOST`): `fm.json` y `mf.json` llevan los modelos que se entrenan en la 3080; `fm-runpod.json`
(`fm-rp1`) entrena `wasb@576x1024` de FM en RunPod, y `fm-w576-eval.json` (`fm-w576-r1`) lo evalúa en la 3080.

`mf.json`: pliegue MF descartado por el usuario el 2026-12-22; no se lanza.

T-290: `fm-v2.json` (`fm-v2-r1`, los modelos de la 3080) y `fm-w576-eval-v2.json` (`fm-w576-v2-r1`) evalúan FM con
`FM@v2` (rango etiquetado): sólo `predict` y `score`, el entrenamiento sigue en `fm.json` y `fm-runpod.json`. **No
lanzar `fm-v2.json` para repuntuar lo ya predicho**: repetiría horas de `predict`; se puntúa con `b03 score` suelto.

12d (T-289): `train` y `predict` dejan en la carpeta del modelo copia de `train_status.json`, los candidatos, la latencia
y la VRAM, y `score` los toma de ahí (la carpeta de `--weights`) si faltan en `--run-dir`, así que los planes de
evaluación terminan solos. Un modelo entrenado antes de la 12d no tiene la copia: se puntúa con `b03 score` suelto y
`--run-dir` repetido.
"""

from __future__ import annotations

import json
from pathlib import Path

from padel.bench.b03 import DEFAULT_HOST, train_host

REV = "r2"
MODELS = ["wasb@288x512", "tracknetv2@288x512", "yolo11s@1280", "tracknetv2bg@288x512", "wasb@576x1024"]
WASB_DONE = "wasb@288x512"
EXPECT_MODEL = "tracknetv2@288x512"
VIDEO = "{data}/pt100/2022_BCN_%s.mp4"
GT = "{data}/pt100/z17020011/labels/2022_BCN_%s_ball.json"
GTC = "benchmarks/b03/gt_check_%s_17020011.json"
FOLDS = {
    "FM": {"train": "FinalF_1", "test": "FinalM_1", "conjunto": "PT100-M",
           "manifest": "PT100-z17020011-FM@v1"},
    "MF": {"train": "FinalM_1", "test": "FinalF_1", "conjunto": "PT100-F",
           "manifest": "PT100-z17020011-MF@v1"},
}


def job_id(fold: str, model: str, seed: int) -> str:
    short = model.replace("@", "").replace("x", "x").replace("tracknetv2bg", "tnbg").replace("tracknetv2", "tn")
    return f"{fold.lower()}-{short}-s{seed}"[:32].lower()


def steps(fold: str, model: str, seed: int) -> list[list[str]]:
    f = FOLDS[fold]
    tr, te, man = f["train"], f["test"], f["manifest"]
    both = ["--model", model, "--fold", fold, "--data", "{data}", "--out", "{out}", "--seed", str(seed)]
    host = train_host(fold, model)
    # sin `--host` = pc3080: los argv ya hechos en la 3080 no cambian; sólo el entrenamiento de RunPod lo lleva
    host_args = [] if host == DEFAULT_HOST else ["--host", host]
    probe = ["probe", *both]
    # 12h: la sonda `probe/v2` va en todas menos en la de WASB 288×512 de FM (hecha, no se repite ni se reentrena); su
    # marcador conserva el argv viejo y sale `already_done`. Los demás cambian de argv y por eso se repiten.
    if not (fold == "FM" and model == WASB_DONE and seed == 0):
        probe += ["--rule", "v2"]
    if fold == "FM" and model == EXPECT_MODEL:
        probe += ["--expect", "8"]  # control barato de 8 frente a 16: si sale otro lote, su `train` se salta
    probe += host_args
    s = [
        probe,
        ["train", *both, "--clip", tr, "--gt", GT % tr, "--gt-check", GTC % tr,
         "--manifest", f"benchmarks/manifests/{man}.json", *host_args],
        ["predict", "--split", "val", *both, "--clip", tr, "--gt", GT % tr, "--gt-check", GTC % tr],
        ["predict", "--split", "test", *both, "--clip", te, "--gt", GT % te, "--gt-check", GTC % te],
        ["score", "--run-dir", "{out}", "--fold", fold, "--conjunto", f["conjunto"], "--model", model,
         "--val-gt", GT % tr, "--test-gt", GT % te, "--gt-check-val", GTC % tr, "--gt-check-test", GTC % te,
         "--manifest", f"benchmarks/manifests/{man}.json", "--spec", f"benchmarks/specs/{man}.json",
         "--data-root", "{data}/pt100/z17020011", "--dataset", man, "--gt-version", "17020011",
         "--gt-rel", f"labels/{te}_ball.json", "--host", "pc3080",
         "--weights", "{data}/b03/" + f"{fold}/{model.replace('@', '-')}/s{seed}/weights.safetensors",
         "--out", "{out}"],
    ]
    return s


def cache_steps(clips: list[str]) -> list[list[str]]:
    return [["cache", "--video", VIDEO % c, "--clip", c, "--gt", GT % c, "--gt-check", GTC % c, "--data", "{data}"]
            for c in clips]


def pc_models(fold: str) -> list[str]:
    """Modelos que se entrenan en la 3080 en este pliegue (el resto va a su propio plan)."""
    return [m for m in MODELS if train_host(fold, m) == DEFAULT_HOST]


def plan(name: str, fold: str, models: list[str], seed: int) -> dict:
    f = FOLDS[fold]
    return {"plan": name, "shared": cache_steps([f["train"], f["test"]]),
            "jobs": [{"id": job_id(fold, m, seed), "steps": steps(fold, m, seed)} for m in models]}


def runpod_plan(name: str, fold: str, seed: int) -> dict:
    """`cache` del partido de entrenamiento y un trabajo `probe → train` por cada modelo que entrena RunPod en `fold`."""
    models = [m for m in MODELS if train_host(fold, m) == "runpod"]
    return {"plan": name, "shared": cache_steps([FOLDS[fold]["train"]]),
            "jobs": [{"id": job_id(fold, m, seed), "steps": steps(fold, m, seed)[:2]} for m in models]}


def eval_plan(name: str, fold: str, model: str, seed: int) -> dict:
    """`predict val → predict test → score` en la 3080 de un modelo entrenado en otro host (los pesos llegan con `send-data`)."""
    return {"plan": name, "jobs": [{"id": job_id(fold, model, seed), "steps": steps(fold, model, seed)[2:]}]}


def diag_plan(name: str, fold: str, model: str, seed: int) -> dict:
    """T-286: un trabajo con el paso `diagnose` (sólo lee la carpeta del modelo ya entrenado y la caché del partido de
    entrenamiento; del clip de test sólo `n_frames` de su índice)."""
    f = FOLDS[fold]
    tr, te = f["train"], f["test"]
    jid = job_id(fold, model, seed)
    return {"plan": name, "jobs": [{"id": jid, "steps": [
        ["diagnose", "--model", model, "--fold", fold, "--data", "{data}", "--out", "{out}", "--seed", str(seed),
         "--clip", tr, "--gt", GT % tr, "--gt-check", GTC % tr, "--test-clip", te, "--job", jid]]}]}


def all_plans() -> dict[str, dict]:
    # `REV` forma parte del nombre del plan (y de los marcadores de reanudación del PC): se sube al corregir un paso que
    # ya salió `done` con un defecto (r2: la sonda dejaba pasar lotes que desbordaban a la memoria compartida)
    return {
        "fm": plan(f"fm-{REV}", "FM", pc_models("FM"), 0),
        "mf": plan(f"mf-{REV}", "MF", pc_models("MF"), 0),
        "fm-runpod": runpod_plan("fm-rp1", "FM", 0),
        "fm-w576-eval": eval_plan("fm-w576-r1", "FM", "wasb@576x1024", 0),
        "t286-diag": diag_plan("t286-diag", "FM", "yolo11s@1280", 0),
    }


def v2_steps(fold: str, model: str, seed: int) -> list[list[str]]:
    """`predict val → predict test → score` de v1 cambiando sólo manifiesto, spec, `--dataset`, `gt_check` y
    `--gt-rel` (nombre de Zenodo)."""
    f = FOLDS[fold]
    man, man2 = f["manifest"], f["manifest"].replace("@v1", "@v2")
    swap = {man: man2, f"benchmarks/manifests/{man}.json": f"benchmarks/manifests/{man2}.json",
            f"benchmarks/specs/{man}.json": f"benchmarks/specs/{man2}.json",
            f"labels/{f['test']}_ball.json": f"labels/2022_BCN_{f['test']}_ball.json"}
    for clip in (f["train"], f["test"]):
        swap[GTC % clip] = (GTC % clip).replace(".json", "_v2.json")
    return [[swap.get(t, t) for t in s] for s in steps(fold, model, seed)[2:]]


def v2_plans() -> dict[str, dict]:
    """Planes de evaluación con `FM@v2` (T-290). Aparte de `all_plans()`: no entrenan nada."""
    def jobs(name: str, models: list[str]) -> dict:
        return {"plan": name, "jobs": [{"id": job_id("FM", m, 0), "steps": v2_steps("FM", m, 0)} for m in models]}

    return {"fm-v2": jobs("fm-v2-r1", pc_models("FM")),
            "fm-w576-eval-v2": jobs("fm-w576-v2-r1", ["wasb@576x1024"])}


def seed1_plans() -> dict[str, dict]:
    """T-289: segunda semilla de FM, un plan por modelo (WASB puede tener que esperar). `probe` y `train` como la semilla 0
    (FM@v1) con `--seed 1`; `predict` y `score` con FM@v2. `--expect` es el micro-lote de la semilla 0: con otro, BatchNorm
    vería otros lotes y ya no se compararía sólo la semilla."""
    f = FOLDS["FM"]

    def one(name: str, model: str, expect: int) -> dict:
        probe, train = steps("FM", model, 1)[:2]
        if "--expect" not in probe:
            probe = [*probe, "--expect", str(expect)]
        return {"plan": f"{name}-r1", "shared": cache_steps([f["train"], f["test"]]),
                "jobs": [{"id": job_id("FM", model, 1), "steps": [probe, train, *v2_steps("FM", model, 1)]}]}

    return {name: one(name, model, expect) for name, model, expect in (
        ("fm-seed1-tnbg", "tracknetv2bg@288x512", 8), ("fm-seed1-wasb", "wasb@288x512", 16))}


def seed1_w576_plans() -> dict[str, dict]:
    """T-292: semilla 1 de `wasb@576x1024`, en dos planes: `probe → train` en RunPod (caché de F; micro-lote 8, el de su
    semilla 0) y la evaluación con FM@v2 en la 3080. Aparte de `seed1_plans()`. Crear un plan no gasta nada: los trabajos
    del pod (`jobs/`) sólo se crean con la confirmación del usuario."""
    model = "wasb@576x1024"
    probe, train = steps("FM", model, 1)[:2]
    jid = job_id("FM", model, 1)
    return {
        "fm-seed1-w576": {"plan": "fm-seed1-w576-r1", "shared": cache_steps([FOLDS["FM"]["train"]]),
                          "jobs": [{"id": jid, "steps": [[*probe, "--expect", "8"], train]}]},
        "fm-seed1-w576-eval": {"plan": "fm-seed1-w576-eval-r1",
                               "jobs": [{"id": jid, "steps": v2_steps("FM", model, 1)}]},
    }


def main() -> None:
    out = Path(__file__).parent / "plans"
    out.mkdir(exist_ok=True)
    for name, p in {**all_plans(), **v2_plans(), **seed1_plans(), **seed1_w576_plans()}.items():
        (out / f"{name}.json").write_text(json.dumps(p, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
