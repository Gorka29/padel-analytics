# Arquitectura

Estado: **objetivo de diseño tras la Fase 0**. Las piezas marcadas *(B-xx)* dependen de un benchmark. Las
decisiones y su evidencia están en `DECISIONS.md`.

## Principios

Local-first · zero-token inference · modular · reproducible · data-driven · real-time ready · GPU portable ·
privacy by design · license compliance. Ningún benchmark ni capacidad inventados.

## Topología física

```
┌──────────── Pista ────────────┐        ┌──────── Mac mini M4 (24 GB) ─────────┐
│ Cámara IP fija ── RTSP/H.264 ─┼──LAN──▶│ Orquestación: Claude Code (harness)  │
│ (¿audio?)                     │        │ Grabación de segmentos (FFmpeg)      │
└───────────────────────────────┘        │ Analyze (CPU/MPS), MLflow, CVAT      │
                                         │ Almacenamiento: SSD 1 TB             │
                                         └───────────────┬──────────────────────┘
                                                         │ Tailscale + SSH (rsync, git)
                                         ┌───────────────▼──────────────────────┐
                                         │ PC Ryzen 7 5800X + RTX 3080 (WSL2)   │
                                         │ Cola GPU (1 trabajo a la vez)        │
                                         │ Detect: PyTorch → ONNX → TensorRT    │
                                         │ Entrenamiento (MLflow → Mac)         │
                                         └──────────────────────────────────────┘
                     RunPod (4090/5090): sólo con autorización explícita y presupuesto
```

## Pipeline lógico

```
Ingesta        Detect (GPU)                      Analyze (CPU)                          Salidas
───────        ────────────                      ─────────────                          ───────
RTSP / MP4 ─▶  jugadores (B-01) ─┐               tracking P1–P4 (B-02) ─▶ métricas      informe JSON / Parquet
  FFmpeg   ─▶  pelota (B-03)   ─┼─ detections ─▶ trayectorias, botes, paredes          dashboard / reproductor
  audio    ─▶  golpes por audio ┘   .jsonl       golpes (audio + pose) ─▶ puntos       highlights
               pose (tobillos, brazos)           reglas → propuesta de punto → revisión humana → marcador
```

## Contratos entre etapas

| Contrato | Formato | Versionado |
|---|---|---|
| Calibración | `calib.json` (homografía + puntos de referencia + error + `k1` opcional: distorsión radial de la lente, la homografía vive en el espacio sin distorsión; ADR-031, T-269; el análisis lo consume con `padel.tracking.lens_input.prepare`, ADR-033, T-270; `camera` opcional: focal, punto principal y pose ajustados con puntos de altura conocida, ADR-040, T-047); lo escribe `padel calib fit` (T-034) | por cámara y fecha |
| Detecciones | `detections.jsonl[.gz]` (`padel.detections_io`) → Parquet cuando sea grande | Cabecera `padel-detections` v1 (`version`, `fps`, `image_size`, `meta`); lector/escritor validan, `.gz`, truncado tolerante (T-005) |
| Tracks y eventos | Parquet + JSON de eventos | ídem |
| Modelos | ONNX / safetensors + ficha `<pesos>.card.json` (datasets con licencia, pesos base `base_weights` con licencia (misma lista permitida), SHA-256, commit, uso `production`/`research_only`); se cargan sólo con `padel.model_card.load_weights` (ADR-013) | MLflow Model Registry |

## Modos de ejecución

| Modo | Latencia objetivo | Diseño |
|---|---|---|
| Offline (vídeo grabado) | Ninguna | Por lotes. Puede usar post-procesos que miran al futuro (suavizado bidireccional, consolidación de tracks). |
| Near-real-time | Estadísticas con < 10 s de retraso | RTSP → segmentos de N s → detect → analyze incremental. Sólo algoritmos causales o con ventana fija. |
| Tiempo real | Por definir tras B-04 | Requiere detect a ≥ fps de la cámara en la 3080 (p95). **No se promete hasta medirlo.** |

## Módulos del repositorio (actual → objetivo)

| Módulo | Estado |
|---|---|
| `padel.court`, `padel.sim` | Hecho y testeado (T-001); cámara completa desde la homografía y validación de la calibración (ADR-005, T-008); arrastre opcional del aire en `simulate_ball` y `Camera.corner()` (T-027); con clics opcionales de altura conocida (`HEIGHT_POINTS`), `from_points` ajusta focal, punto principal y pose y `camera()` los usa; si la regla de aceptación falla, avisa y queda la de siempre; la homografía no cambia (T-047, ADR-040; sólo medido en simulación, cámara real en T-296) |
| `padel.analytics.serve_judge` | T-263 (`[~]`: criterio (b) pendiente del PO), CPU: juez de línea del bote del saque respecto al cuadro (`ServiceBox` en `padel.court`): `track_ball` en la ventana tras el golpe, primer contacto sólo si es bote, homografía, dentro / fuera / dudoso / red / sin datos con bandas p99 medidas en simulación (`SERVE_BANDS_NOISE1/2`). No importa `padel.sim`. Su verdad sale de `simulate_serve` (T-263), generador de saques con flujos de RNG propios; `simulate_rally` no cambia |
| `padel.analytics.serves` | T-300, CPU: saques a partir de los pies de los jugadores sin identidad (formación, calma, quietud y ruptura) con la pelota como apoyo. Cumple en simulación; en vídeo real **no es usable** (`FinalM_1`, 57 marcas, jugadores de las etiquetas, no del detector: recall y precisión de 40 a 56 %). No importa `padel.sim`; entra en `padel analyze` sólo con `--points-from serves` (T-301). Medida real en `padel.bench.serves_real` con `benchmarks/serves/t300.json`; lector de marcas en `padel.bench.serve_marks` |
| `padel.analytics.serve_points` | T-301, CPU: un punto entre dos saques consecutivos, con el fin por los eventos de pelota o la parada de los jugadores y el ganador de T-022. Entra en `padel analyze` sólo con `--points-from serves` (por defecto `rallies`). Cumple en simulación; en vídeo real **no cumple** la regla para ser el defecto (`FinalM_1`, 57 marcas, jugadores de las etiquetas, no del detector, con detector provisional: encuentra 75 %, acierta 63 %, inicio a ±1 s 39 %). Medida real y cortes en `padel.bench.serve_points_real` con `benchmarks/serves/t301.json` |
| `padel.court_lines` | Hecho y testeado (T-111), numpy/scipy: refinado de la homografía por las líneas pintadas (Huber, guardas que fallan cerradas) y `CameraMotionMonitor` (aviso de cámara movida). Soporta `k1 ≠ 0` (T-271, ADR-034): muestras curvas en píxeles reales, ajuste en el espacio sin distorsión y `k1` reajustado junto con la homografía si la entrada lo trae ≠ 0. Una calibración con cámara ajustada con puntos de altura se rechaza con `ok=False` (T-047). Lado detect/calibración: consume imágenes; `analytics`/`tracking` no lo importan. El render sintético de líneas (`padel.sim_image`, con `Camera.rotated`) es del simulador y sólo lo usan tests |
| `padel.audio`, `padel.sim_audio` | T-141 (ADR-035), CPU, `numpy`/`scipy` y el `ffmpeg` del sistema: golpes por audio. `decode` (audio mono con el tiempo del vídeo), `onsets` (flujo espectral y línea base), `hits` (candidatos, 15 rasgos y regresión logística en numpy) y `protocol` (validación cruzada dejando fuera un torneo, sin E/S, veredicto). Lado detect: `analytics` y `tracking` no lo importan, y `padel.audio` no importa `padel.sim*`. `padel.sim_audio` (audio sintético con la verdad de `padel.sim`, con un señuelo opcional de pista vecina, T-037) sólo lo usan tests. No escribe `detections.jsonl` |
| `padel.tracking.players` | Tracker P1–P4 testeado en sintético (T-002) con punto de apoyo sin sesgo (T-007). Validar contra PadelTracker100 (B-02). Con lente (T-270, ADR-033) sólo acepta la vista sin distorsión (`CourtCalibration.undistorted()`, campo `lens`): los bordes del fotograma se deciden por igualdad con el marco y `_meas_cov` mide metros por píxel real; con `k1 ≠ 0` rechaza la calibración original |
| `padel.tracking.lens_input` | T-270 (ADR-033), numpy: `prepare(frames, calib, image_size)` quita la distorsión una sola vez a cajas, keypoints y pelota y devuelve la vista sin distorsión con la que analizar (tracker, pelota, juez de saque, `smooth_tracks`); comprueba la resolución de la calibración frente a la de las detecciones; lo que cae fuera del dominio del modelo es pérdida contada (`LensLosses`). Con `k1 = 0` devuelve los mismos objetos. Los píxeles de salida están en el espacio de análisis |
| `padel.tracking.hit_fusion` | T-037 (ADR-038), numpy: `fuse_hits(events, t, uv, calib, player_pos, onsets)` es un paso puro y opcional entre `track_ball` y `shot_stats` (mismo tipo de salida). Con un `OnsetTrack` numérico en tiempo de vídeo afina golpes de `track_ball` al onset compatible y rescata los perdidos donde coinciden un onset alineado por candidato, un cambio de velocidad con detecciones reales y la pelota en la columna de un jugador, con turnos de pareja por programación dinámica. Nunca borra eventos; sin audio devuelve los mismos objetos; `tracking` no importa `padel.audio`. Sólo medido en simulación (audio real espera a T-036) |
| `padel.tracking.ball`, `padel.tracking.ball_events` | Eventos de pelota con modelo balístico por tramos (T-003, ADR-005), sólo sintético; velocidad en T-028; arrastre conocido opcional, apagado por defecto (T-027, ADR-028) |
| `padel.detection` | **Paso detect (T-030)**, `detect.py`, sin torch ni OpenCV: protocolos `PlayerDetector` y `BallDetector` (canales `rgb24`/`bgr24`, ventana centrada de la pelota), `detect_frames` (lotes con memoria acotada) y `detect_video` (una decodificación, salida atómica a `detections.jsonl[.gz]`, falla ante un detector que no cumple, un vídeo cortado o uno cuyo final no se puede comprobar); contrato en `docs/INVARIANTS.md`. Sin adaptadores reales ni orden `padel detect` todavía (T-293, T-031, T-287): los adaptadores RF-DETR o YOLO llegan tras B-01 y cargan pesos por `padel.model_card.load_weights` (ADR-013). **B-03 (T-140, ADR-039)**, con `torch`/OpenCV/Ultralytics perezosos: `ball_heatmap` (letterbox, diana, `decode`; numpy), `ball_select` (selección cruda y con tracker; numpy), `st_io` (safetensors propio sin pickle; stdlib+numpy), `ball_data` (medidas de `check-gt`, cortes de plano, lectura de vídeo), `ball_models` (HRNet de WASB y UNet-VGG13 desde cero, WBCE, YOLO11s sin preentrenar), `ball_train` (caché JPEG con cortes y fondo mediano, `probe`, entrenamiento por tramos con checkpoint `st_io`), `ball_predict` (candidatos por fotograma, latencia y VRAM) y `ball_selftest` (escenarios con GPU sin pytest). `padel bench b03 …` los orquesta en `pc3080` por tandas (`bench/b03_batch.py`) |
| `padel.detections_io` | Formato de detecciones hecho (T-005, ver su docstring) |
| `padel.analyze` | Hecho (T-033), núcleo ligero (numpy; sin OpenCV ni torch): la etapa analyze de `padel analyze DETECTIONS --calib C --out DIR`. Encadena lector columnar (T-029), `CourtCalibration.load`, `prepare` una sola vez (T-270), tracker de jugadores, suavizado, `track_ball` sólo si hay alguna pelota, `side_changes` del tracker como `sides` y `match_report`, todo con los defaults de cada módulo leídos por introspección. Escribe `report.json` (esquema sin cambios), `report.md` y `analyze_params.json` (parámetros que el esquema no admite, SHA-256 de las entradas, sin hora, host, rutas ni `header.meta`) de forma atómica; misma entrada, mismos bytes. No importa `padel.video`, `padel.sim`, `padel.detection`, `padel.calibration`, `padel.clips` ni `padel.audio`; ver `docs/designs/T-033.md` |
| `padel.video` | Lector FFmpeg por subprocess, fichero y RTSP, fps exacto vía ffprobe (T-032, ADR-014); sólo stdlib + numpy; lo usan `detect`, calibración y `clips`, nunca `analytics`/`tracking`. `VideoReader.truncated` delata un MP4/MOV, Matroska o AVI cortado, que ffmpeg decodifica sin error, por su mensaje y por la estructura del contenedor; `end_checkable` es False donde no se puede saber (MPEG-TS, FLV, AVI sin cerrar, streams). Límite: un corte exacto entre fragmentos (T-030) |
| `padel.clips` | Un clip ffmpeg por rally con margen y `clips.json` (T-264, ADR-030): plan puro de fotogramas con el fps exacto del vídeo, `padel clips`; lee rallies de T-026/T-015, usa `padel.video` y `padel.analytics.report` (`validate_report`): stdlib + esos dos, que cargan numpy de forma indirecta; fuera de `analytics`/`tracking`; ver `rally_clips.md` |
| `padel.calibration` | Herramienta `padel calib frame` y `fit` sin pantalla (T-034): fotograma PNG vía `padel.video`, plantilla de puntos, ajuste con `CourtCalibration.from_points`, `calib.json` e imagen de control con las líneas reproyectadas (curvas con `--distortion`, T-269: ajusta `k1` y lo conserva sólo si la validación dejando uno fuera mejora); puntos opcionales de altura (`height_points`, T-047) que no se combinan con `--distortion`; sólo stdlib + numpy (scipy en `padel.court`) |
| `padel bench points` | **Puntos en vídeo real (T-294)**, CPU: `bench/points_real` (jugadores de las etiquetas de pose y pelota de predicciones guardadas → `detections.jsonl` por la ruta de T-030; `calib.json` comprobado contra las líneas de saque y la central; un clip por punto de T-022 con `plan_clips`) y `bench/points_review` (hoja de revisión en CSV y su puntuación, sólo stdlib). Valores fijados en `benchmarks/points/t294.json`; `analytics`/`tracking` no los importan |
| `padel.bench` | Métricas del protocolo + `padel bench score` (T-130); manifiestos congelados y control pHash (`manifest`, `phash`, T-131; `freeze` decodifica con `padel.video`); `bench run`: suites JSON, adaptadores registrados, entorno y MLflow (`suite`, `adapters`, `env`, `run`, T-137; ADR-017); validez frente a adaptadores reales: fuga por `trained_on`, pesos vs ficha, host con GPU, split, NaN (T-207; ADR-018) |
| `padel.bench.viewer` | Hecho (T-273, ADR-037): `python -m padel.bench.viewer` lee la GT de pelota (`detections.jsonl` o `*_ball.json` de PT100) y la predicción de `bench run`, clasifica cada fotograma con la regla de `padel.bench.ball` (no vista / falso positivo / error grande, a τ elegibles) y escribe un JSON `padel-bench-viewer/v1` sin píxeles ni rutas, fuera del árbol versionado o en una ruta ignorada |
| `web/bench_viewer/` | Hecho (T-273, ADR-037): página estática (como `report_player`) que abre desde `file://` ese JSON y un vídeo local, dibuja con `<div>` la GT en verde y la predicción en rojo (y las cajas de jugadores si las hay) y enseña la lista de fallos; elegir una fila salta al fotograma. Sólo presenta: no clasifica ni calcula distancias. Tests de navegador en `pytest -m e2e` |
| `web/report_player/` | Hecho (T-053, ADR-029): página estática (HTML, JS y CSS propios, sin framework ni CDN) que se abre desde `file://`, carga el informe JSON de T-015 y, si se le da, el vídeo, y enseña las tablas como `report_markdown` y la lista de rallies sincronizada con el vídeo. No es código Python ni se empaqueta; no recalcula cifras ni usa la red. Tests de navegador con Playwright en el extra `e2e` (`pytest -m e2e`) |
| `padel.analytics.winners` | Hecho (T-267), CPU, sólo `points`/`shots`/`types`: winners y errores por jugador y pareja a partir del último golpe de cada punto de T-022 (`Point.last_hit_t`/`last_hit_half`) y del jugador de T-021; `double_bounce` → winner, `net`/`out`/`direct_wall` → error; lo que no se sabe queda «sin atribuir» con motivo (`UNATTRIBUTED_REASONS`), nunca se elige un compañero. Va en el informe 1.1 (`points`, `winners_errors`); no importa `padel.sim` |
| `padel.analytics.placement` | Hecho (T-277), CPU, sólo `court`/`shots`/`ball` (tipo)/`types`: colocación de cada golpe asignado de T-021 = primer bote con posición tras él en la mitad contraria y sin golpe, pared ni otro contacto antes; si no, «sin colocación» con motivo de `NO_PLACEMENT_REASONS`. Celda `zone_of` × lateral (x < 5 / x ≥ 5, visto desde la cámara) y cruzado/paralelo. Copia la asignación del `ShotReport` (no reasigna; `shots` de otros eventos falla cerrado); sin alturas ni velocidades. Sin integrar en el informe; no importa `padel.sim` |
| `padel.analytics.match_summary` | Hecho (T-268), sólo stdlib + `padel.analytics.report` (`validate_report`) y `padel.types`: resumen del partido en texto con plantillas deterministas (sin LLM ni red, ADR-004) a partir del informe JSON 1.0/1.1; cada número es una hoja del informe con los decimales declarados o uno de los tres recuentos de `DERIVED`; lo ausente se omite; sólo velocidad de la pelota «horizontal media estimada». Sin integrar en `report_md` ni en la CLI; ver `match_report.md` |
| `padel.analytics.profile`, `profile_md` | Hecho (T-265), sólo stdlib: perfil acumulado por jugador a partir de varios informes JSON de T-015 y una correspondencia P1–P4 → nombre por partido; totales (métricas aditivas), medias por partido y evolución, con `null` fuera de medias y totales; `padel profile MANIFEST --json OUT --md OUT`. Sólo lee el JSON del informe (`validate_report`); ver `player_profile.md` |
| `padel.gpuq` | Hecho (T-161, T-214), sólo stdlib: cola de GPU con un trabajo a la vez, presupuesto en € y monitorización (ADR-016); `gpuq remote` (SSH/rsync sin shell local), worktree por SHA, parada del pod por inactividad (`autostop`, `runpod`) y retención de 7 días de las grabaciones propias (`retention`) (ADR-020; ver `GPU_EXECUTION.md`). El despliegue real es de T-162 |
