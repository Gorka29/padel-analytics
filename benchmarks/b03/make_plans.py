"""Genera los planes de tanda de B-03 (T-140) con los argv reales: `python benchmarks/b03/make_plans.py`.

Escribe `benchmarks/b03/plans/{fm,mf}.json` (la tanda de semilla 1 se genera con `plan(...)` si aplica la regla). Cada paso es el argv de un subcomando de `padel bench b03` sin el
prefijo; los comodines son sólo `{data}` y `{out}` (la tanda pone `--max-minutes` y `--resume`).
"""

from __future__ import annotations

import json
from pathlib import Path

REV = "r2"
MODELS = ["wasb@288x512", "tracknetv2@288x512", "yolo11s@1280", "tracknetv2bg@288x512", "wasb@576x1024"]
WASB_DONE = "wasb@288x512"
EXPECT_MODEL = "tracknetv2@288x512"
VIDEO ="{data}/pt100/2022_BCN_%s.mp4"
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
    probe = ["probe", *both]
    # 12h: la sonda `probe/v2` va en todas menos en la de WASB 288×512 de FM (hecha, no se repite ni se reentrena); su
    # marcador conserva el argv viejo y sale `already_done`. Los demás cambian de argv y por eso se repiten.
    if not (fold == "FM" and model == WASB_DONE):
        probe += ["--rule", "v2"]
    if fold == "FM" and model == EXPECT_MODEL:
        probe += ["--expect", "8"]  # control barato de 8 frente a 16: si sale otro lote, su `train` se salta
    s = [
        probe,
        ["train", *both, "--clip", tr, "--gt", GT % tr, "--gt-check", GTC % tr,
         "--manifest", f"benchmarks/manifests/{man}.json"],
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


def plan(name: str, fold: str, models: list[str], seed: int) -> dict:
    f = FOLDS[fold]
    return {"plan": name, "shared": cache_steps([f["train"], f["test"]]),
            "jobs": [{"id": job_id(fold, m, seed), "steps": steps(fold, m, seed)} for m in models]}


def main() -> None:
    out = Path(__file__).parent / "plans"
    out.mkdir(exist_ok=True)
    # `REV` forma parte del nombre del plan (y de los marcadores de reanudación del PC): se sube al corregir un paso que
    # ya salió `done` con un defecto (r2: la sonda dejaba pasar lotes que desbordaban a la memoria compartida)
    plans = {"fm": plan(f"fm-{REV}", "FM", MODELS, 0), "mf": plan(f"mf-{REV}", "MF", MODELS, 0)}
    for name, p in plans.items():
        (out / f"{name}.json").write_text(json.dumps(p, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
