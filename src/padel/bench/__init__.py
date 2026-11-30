"""`padel bench`: harness de evaluación común (T-130, `docs/benchmarks/BENCHMARK_PROTOCOL.md`).

- `ball`: P/R/F1 y AP a 4/8/15 px normalizados a 1080p; error de posición.
- `events`: P/R/F1 con ±2 fotogramas (emparejamiento húngaro); error de bote en metros.
- `tracking`: HOTA, IDF1, MOTA, ID switches, fragmentaciones.
- `stats`: IC95 por bootstrap por rally; latencia p50/p95/p99 tras calentamiento.
- `result`: fichero `padel-bench-result/v1`.
- `manifest`: spec, manifiesto congelado (`freeze`/`verify`), fugas por unidad (T-131).
- `phash`: pHash de 64 bits (DCT) y distancia de Hamming para casi-duplicados (T-131).
- `score`: puntuación de ficheros `detections.jsonl` (GT y predicción).
- `suite`: suites versionadas en JSON (T-137). `adapters`: registro de adaptadores y referencias de `padel.sim`.
- `env`: captura del entorno (git, deps, GPU; `null` si no se mide). `run`: `padel bench run`, latencia y MLflow.
"""
