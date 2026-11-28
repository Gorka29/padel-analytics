---
description: Revisa los experimentos de MLflow y propone el siguiente entrenamiento
---
Usa el subagente `pipeline-operator` para listar las ejecuciones recientes de MLflow
(`MLFLOW_TRACKING_URI` de `configs/remote.env`, vía `scripts/pipeline/mlflow_runs.sh`).
Compara métricas (pelota: precisión/recall a ≤5 px y error en botes; jugadores: IDF1,
cambios de identidad) con la mejor ejecución registrada, detecta regresiones y propone
UN siguiente experimento concreto (datos, hiperparámetros, motivo). No lances entrenamientos
sin confirmación humana: añade la propuesta como tarea `#gpu` en `docs/ROADMAP.md`.
