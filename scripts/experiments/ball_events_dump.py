"""Volcado de los eventos de `track_ball` de los escenarios de T-205 (a)-(d) para compararlos entre commits (T-212).

Uso:
    .venv/bin/python scripts/experiments/ball_events_dump.py SALIDA.json [--param clave=valor ...]
    .venv/bin/python scripts/experiments/ball_events_dump.py --compare a.json b.json

Escenarios (`N semilla(s) claves`): `20 3 noise_px=2.0 drop=0.2`, `20 7 outliers=3`,
`20 2 noise_px=3.0 drop=0.25`, `20 0-7`. Por golpe: `(kind, frame_idx, wall, t, court_xy)` con `repr` de los
flotantes. `--compare` exige tipo, fotograma y pared idénticos y |Δ| <= 1e-9 en `t` y posición; sale con
código 1 si algo falla. Imprime `padel.__file__` y el SHA de git del árbol importado.
"""

import ast
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

TOL = 1e-9
SCENARIOS = [
    (20, range(3, 4), {"noise_px": 2.0, "drop": 0.2}),
    (20, range(7, 8), {"outliers": 3}),
    (20, range(2, 3), {"noise_px": 3.0, "drop": 0.25}),
    (20, range(8), {}),
]


def _sha(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def dump(out_path, params):
    from ball_scenarios import shots

    import padel
    from padel.court import CourtCalibration
    from padel.sim import Camera
    from padel.tracking.ball import track_ball
    from padel.tracking.ball_events import EventParams

    print(f"padel: {padel.__file__} (git {_sha(Path(padel.__file__).resolve().parents[2])})")
    prm = dataclasses.replace(EventParams(), **params) if params else None
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    res = {}
    for n, seeds, kw in SCENARIOS:
        for seed in seeds:
            key = f"{n} {seed} {kw}"
            res[key] = [
                [[e.kind, e.frame_idx, e.wall, repr(e.t),
                  None if e.court_xy is None else [repr(float(v)) for v in e.court_xy]]
                 for e in track_ball(s.t, s.uv, calib, params=prm).events]
                for s in shots(n, seed=seed, **kw)]
    Path(out_path).write_text(json.dumps(res))
    print(f"{sum(len(v) for v in res.values())} golpes volcados en {out_path}")


def compare(pa, pb):
    a, b = json.loads(Path(pa).read_text()), json.loads(Path(pb).read_text())
    bad, max_t, max_xy, n_ev = 0, 0.0, 0.0, 0
    if a.keys() != b.keys():
        print("escenarios distintos")
        return 1
    for key in a:
        if len(a[key]) != len(b[key]):
            print(f"{key}: {len(a[key])} vs {len(b[key])} golpes")
            bad += 1
            continue
        for i, (sa, sb) in enumerate(zip(a[key], b[key], strict=True)):
            if len(sa) != len(sb):
                print(f"{key} golpe {i}: {len(sa)} vs {len(sb)} eventos")
                bad += 1
                continue
            for ea, eb in zip(sa, sb, strict=True):
                n_ev += 1
                if ea[:3] != eb[:3] or (ea[4] is None) != (eb[4] is None):
                    print(f"{key} golpe {i}: {ea} vs {eb}")
                    bad += 1
                    continue
                dt = abs(ast.literal_eval(ea[3]) - ast.literal_eval(eb[3]))
                dxy = 0.0 if ea[4] is None else max(abs(ast.literal_eval(x) - ast.literal_eval(y))
                                                    for x, y in zip(ea[4], eb[4]))
                max_t, max_xy = max(max_t, dt), max(max_xy, dxy)
                if dt > TOL or dxy > TOL:
                    print(f"{key} golpe {i}: |dt|={dt:.3g} |dxy|={dxy:.3g}")
                    bad += 1
    print(f"{n_ev} eventos comparados; diferencias: {bad}; máx |dt|={max_t:.3g}; máx |dxy|={max_xy:.3g}")
    return 1 if bad else 0


def main():
    args = sys.argv[1:]
    if args and args[0] == "--compare":
        sys.exit(compare(args[1], args[2]))
    params = {}
    if "--param" in args:
        i = args.index("--param")
        k, v = args[i + 1].split("=", 1)
        params[k] = ast.literal_eval(v)
        del args[i : i + 2]
    dump(args[0], params)


if __name__ == "__main__":
    main()
