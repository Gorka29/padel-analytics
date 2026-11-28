#!/usr/bin/env bash
# Últimas N ejecuciones de MLflow (métricas y parámetros) en JSON.
source "$(dirname "$0")/_common.sh"
N="${1:-10}"
"$ROOT/.venv/bin/python" - "$N" <<'PY'
import json, sys
try:
    import mlflow
except ImportError:
    print("mlflow no instalado: pip install -e '.[mlops]'", file=sys.stderr); sys.exit(3)
runs = mlflow.search_runs(search_all_experiments=True, max_results=int(sys.argv[1]),
                          order_by=["start_time DESC"])
print(runs.to_json(orient="records", indent=2, date_format="iso"))
PY
