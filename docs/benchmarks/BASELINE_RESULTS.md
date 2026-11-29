# Resultados de baseline

Fecha: 2026-11-29.

## Estado: **sin resultados de percepción medidos todavía**

No se ha ejecutado ningún benchmark de detección, tracking ni rendimiento. Motivos:

- El entorno de auditoría no tiene GPU. La RTX 3080 aún no está conectada al harness (T-160, T-161).
- El protocolo exige manifiestos congelados (T-131) y el harness `padel bench` (T-130), que todavía no existen.
- No se ejecuta código ni se cargan pesos de terceros sin revisión ni sandbox (ADR-007).

Esta página se rellenará **sólo** con resultados que tengan su fichero en `benchmarks/results/`.

## Lo que sí está medido

| Medida | Resultado | Fuente |
|---|---|---|
| Homografía DLT, error de reproyección máx. (`Camera.default()`, 12 puntos) | 1,7e-13 m | T-001, `docs/PROGRESS.md` |
| Ida y vuelta imagen↔pista, error máx. (1 000 puntos) | 1,1e-14 m | T-001 |
| Sesgo del punto de apoyo con sólo bbox (sintético, rejilla 10×20) | mediana 0,087 m, máx. 0,39 m | T-001 → T-006 |
| Estructura de PadelTracker100 (conteos de etiquetas) | ver `DATASET_INVENTORY.md` | `labels.zip`, sha256 `5d278d17…` |

## Cifras publicadas por terceros (NO reproducidas, NO comparables)

| Fuente | Tarea | Cifra publicada | Advertencia |
|---|---|---|---|
| PadelTracker (README) | Pelota, YOLOv8n | mAP@0,5 = 0,910, P = 0,881, R = 0,863 | **Fuga train/test** (split aleatorio de fotogramas de 2 vídeos) |
| Calvanese (tesis UPC) | Pelota, TrackNetV2 | Detección 93,0 %, error 1,42 px | Validación del mismo partido que train; broadcast 720p25 |
| padel_analyzer (`model_registry.py`) | Pelota, TrackNet | P = R = 0,635 @15 px | Split por rally (correcto); **n = 52**; una cámara |
| Decorte et al. (CVPRW 2024) | Golpes por audio | F1 = 0,92; asignación a jugador 83,7 %; a pareja 86,8 % | Cámara fija; dataset por verificar |
| Padex (docs) | Pipeline completo | ~5 FPS en Apple Silicon | Sin metodología |
| padel-cv-pipeline (README) | Pipeline completo | 25–30 fps en RTX 3090; 5–10 fps en CPU i7 | Sin metodología |

## Primeros benchmarks a ejecutar (orden)

1. **B-02 tracking** sobre las posiciones GT de PT100. Barato: CPU, sin entrenar. Valida nuestro tracker frente a
   ByteTrack y `trackers` usando detecciones simuladas a partir de la GT con ruido realista.
2. **B-01 detección de jugadores** en `PV-main`. Inferencia con pesos COCO oficiales en la 3080, sin entrenar.
3. **B-04 runtime** con un clip fijo de 60 s: PyTorch FP32/FP16 frente a ONNX frente a TensorRT FP16.
4. **B-03 pelota.** Requiere entrenamiento: va después de tener la cola GPU y los manifiestos.
