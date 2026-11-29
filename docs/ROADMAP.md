# Backlog

Formato (lo leen el harness y los humanos):
`- [estado] T-XXX — título (deps: T-YYY, …)` y debajo el criterio de aceptación.
Estados: `[ ]` pendiente · `[~]` bloqueado (motivo en la tarea) · `[x]` hecho.
Etiquetas: `#gpu` necesita GPU (RunPod) · `#data` necesita vídeo/etiquetas reales ·
`#human` necesita decisión o acción humana. El bucle autónomo salta las tareas con
`#gpu`, `#data` o `#human` salvo que se le indique lo contrario.

## F0 — Base y calidad

- [x] T-001 — Tests de `court.py` y `sim.py` (deps: —)
  Homografía: error de reproyección < 1e-6 m con los puntos de `Camera.default()`; ida y
  vuelta imagen↔pista; `zone_of`, `side_of`, `wall_distance` en casos límite; ValueError
  con <4 puntos o nombres desconocidos.
- [ ] T-002 — Tests del tracker de jugadores con `padel.sim` (deps: T-001)
  Escenarios: 4 jugadores moviéndose; cruces entre compañeros; 1 s sin detección de un
  jugador; público fuera de pista (`extra_people`); cambio de lado de ambas parejas.
  Criterio: 0 cambios de identidad, error medio < 5 cm sin ruido, cambio de lado
  detectado con ±1 s.
- [ ] T-003 — Arreglar la clasificación de eventos de pelota y testearla (deps: T-001)
  Observado con `simulate_ball([5,3,1],[1,14,3],2.0)`: 2º bote real (t=1.665) sale como
  `other` y la pared del fondo se detecta 50 ms tarde. Criterio en ≥20 trayectorias
  aleatorias con ruido de 1 px y 10 % de detecciones perdidas: recall de botes ≥ 95 %,
  error de posición del bote < 0,25 m, error temporal ≤ 2 fotogramas, paredes del
  fondo/laterales detectadas ≥ 85 %.
- [ ] T-004 — CI en GitHub Actions: ruff + pytest (sin gpu/e2e) en cada push/PR (deps: T-001)
- [ ] T-005 — Formato `detections.jsonl` versionado + lector/escritor + test de ida y vuelta (deps: —)
- [ ] T-006 — Punto de apoyo sin sesgo de perspectiva (deps: T-001)
  Hallado en T-001: con sólo bbox, la base-centro proyectada se desvía del pie real una
  mediana de 0,087 m y hasta 0,39 m (esquinas cercanas) con `Camera.default()`, porque el
  cuerpo se ve inclinado fuera del eje. (a) `sim.make_frames` debe generar keypoints COCO-17
  (al menos tobillos) para ejercitar el camino real de YOLO-Pose; (b) corregir el fallback
  sin keypoints (p. ej. esquina inferior del lado hacia el que se inclina el cuerpo, o
  dirección vertical estimada en la calibración). Criterio: error del pie < 0,05 m (mediana)
  y < 0,10 m (máx.) en una rejilla de 10×20 posiciones, con y sin keypoints.

## F1 — Analítica de jugadores (CPU, sintético)

- [ ] T-010 — Suavizado de trayectorias e interpolación de huecos cortos de jugadores (deps: T-002)
- [ ] T-011 — Distancia recorrida y velocidad (media, máx., percentil 95) por jugador (deps: T-010)
  Ignorar jitter (< 0,1 m/fotograma tras suavizado). Test con trayectoria conocida ±2 %.
- [ ] T-012 — Mapas de calor individuales (rejilla 0,5 m) y tiempo por zona red/transición/fondo (deps: T-010)
- [ ] T-013 — Separación entre compañeros y cobertura de pista (área del casco convexo por pareja) (deps: T-010)
- [ ] T-014 — Posicionamiento ofensivo/defensivo por pareja (ambos en red / mixto / ambos al fondo) y transiciones (deps: T-012)
- [ ] T-015 — Informe JSON por partido + resumen Markdown legible (deps: T-011, T-012, T-013, T-014)

## F2 — Pelota, golpes y puntos (CPU, sintético)

- [ ] T-020 — Simulador de rallies completos: 4 jugadores + pelota con golpes alternos, botes, paredes y fin de punto (deps: T-003)
- [ ] T-021 — Golpes por jugador, velocidad estimada y zonas de impacto (rejilla por mitad) (deps: T-020)
- [ ] T-022 — Detección de puntos por reglas: inicio (saque), fin por doble bote, pelota fuera, red o pérdida prolongada (deps: T-020)
  Criterio en rallies simulados: ≥ 95 % de puntos segmentados con ±0,5 s; ganador correcto en ≥ 90 %.
- [ ] T-023 — Marcador: juegos, sets, punto de oro opcional; cambios de lado coherentes con el marcador (deps: T-022, T-002)

## F3 — Detección real (GPU)

- [ ] T-030 — `detection/players.py`: wrapper YOLO-Pose (ultralytics) → `PlayerDetection` con keypoints (deps: T-005) #gpu
- [ ] T-031 — `detection/ball.py`: interfaz común + YOLO fine-tuned + TrackNet (3 fotogramas apilados) (deps: T-005) #gpu
- [ ] T-032 — `video.py`: lector FFmpeg por subprocess (fichero y RTSP), con fps/tamaño vía ffprobe; test con vídeo generado por ffmpeg (deps: —)
- [ ] T-033 — CLI `padel detect` (vídeo → detections.jsonl) y `padel analyze` (jsonl + calibración → informe) (deps: T-015, T-030, T-031, T-032)
- [ ] T-034 — Herramienta de calibración: elegir puntos de referencia sobre un fotograma y guardar `calib.json` (deps: T-032)
- [ ] T-035 — Docker GPU (`docker/Dockerfile.gpu`) con CUDA/cuDNN y exportación TensorRT FP16; benchmark fps (deps: T-030, T-031) #gpu

## F4 — Datos y entrenamiento

- [ ] T-040 — Guía + script de extracción de fotogramas para etiquetar en CVAT (pelota como punto, jugadores como bbox) (deps: T-032)
- [ ] T-041 — Conversión de exportaciones CVAT → formato YOLO y TrackNet; split por partido, no por fotograma (deps: T-040)
- [ ] T-042 — Entrenamiento de pelota con MLflow (params, métricas, pesos, commit de git) (deps: T-041) #gpu #data
- [ ] T-043 — Clasificador temporal de golpes (TCN/LSTM sobre pose + trayectoria): drive, revés, volea, bandeja, víbora, remate, globo, saque (deps: T-021, T-030) #gpu #data
- [ ] T-044 — Benchmark de evaluación sobre partidos reales etiquetados (deps: T-042) #data

## F5 — Orquestación y tiempo real

- [ ] T-050 — `orchestrator/jobs.py`: estado de trabajos en disco (pending→uploading→detecting→fetching→analyzing→done/failed), reanudable (deps: T-033)
- [ ] T-051 — Ejecución remota en RunPod por Tailscale+SSH con `scripts/pipeline/*.sh`; comandos testeados en modo dry-run (deps: T-050)
- [ ] T-052 — Modo en directo: RTSP → ventanas de N segundos → estadísticas incrementales (deps: T-033)
- [ ] T-053 — Dashboard web mínimo del informe + tests Playwright (deps: T-015)

## F6 — Camino a SaaS (no empezar sin decisión humana)

- [ ] T-060 — ADR: multi-tenant (club → pistas → cámaras → partidos), cola de trabajos y almacenamiento (deps: T-050) #human
- [ ] T-061 — API HTTP de subida/consulta y autenticación por club (deps: T-060) #human
