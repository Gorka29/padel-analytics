"""`padel bench`: harness de evaluación común (T-130, `docs/benchmarks/BENCHMARK_PROTOCOL.md`).

- `ball`: P/R/F1 y AP a 4/8/15 px normalizados a 1080p; error de posición.
- `events`: P/R/F1 con ±2 fotogramas (emparejamiento húngaro); error de bote en metros.
- `tracking`: HOTA, IDF1, MOTA, ID switches, fragmentaciones.
- `stats`: IC95 por bootstrap por rally; latencia p50/p95/p99 tras calentamiento.
- `result`: fichero `padel-bench-result/v1`.
- `score`: puntuación de ficheros `detections.jsonl` (GT y predicción).
"""
