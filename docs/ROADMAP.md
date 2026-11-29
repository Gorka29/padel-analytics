# Backlog

Formato (lo leen el harness y los humanos):
`- [estado] T-XXX — título (deps: T-YYY, …) #etiquetas` y debajo el criterio de aceptación.

- **Estados:** `[ ]` pendiente · `[~]` bloqueado (motivo en la tarea) · `[x]` hecho.
- **Etiquetas:**
  - `#gpu`: necesita la RTX 3080 o la cloud.
  - `#data`: necesita vídeo o etiquetas reales.
  - `#human`: necesita una decisión o acción humana.
  - `#hold`: congelada hasta tener la baseline técnica (Fase 0).

El bucle autónomo salta las tareas con cualquiera de estas etiquetas salvo `--allow`. El orden importa:
`backlog.py next` devuelve la primera tarea elegible de arriba abajo.

## Fase 0 — Investigación, auditoría y baseline técnica

- [x] T-104 — Auditoría de repositorios P0/P1, matriz de capacidades, inventarios y protocolo (deps: —)
  Hecho el 2026-11-29: `docs/research/*`, `docs/architecture/*`, `docs/benchmarks/*`, `docs/harness/*`,
  `research/inventory/*.json` y `scripts/research/*`.
- [ ] T-100 — Ficha de la cámara IP del club (deps: —) #human
  Modelo, resolución, fps, códec, bitrate, **¿audio?**, URL RTSP, altura y posición respecto a la pista, foto
  de un fotograma. Desbloquea las decisiones de resolución del detector de pelota y de audio.
- [ ] T-101 — Acceso a CVZone: ficheros del proyecto de pádel y condiciones de uso de la membresía (deps: —) #human
  Cuando estén: auditarlos con el mismo método (sin ejecutar) y reevaluar ADR-005 opción A.
- [ ] T-102 — (Opcional) Pedir licencia al autor de jpliem/padel_analyzer (deps: —) #human
- [ ] T-103 — Verificar el dataset de Decorte et al. 2024: contenido, licencia y tamaño (deps: —)
  Enlace: `cloud.ilabt.imec.be/index.php/s/TFimLDWno6W9ED3`. Si el host está bloqueado, proponer añadirlo
  al entorno. Criterio: entrada completa en `datasets.json` con licencia verificada.
- [ ] T-105 — Lectura a fondo de RF-DETR, roboflow/trackers y WASB-SBDT (deps: T-104)
  Agente `researcher`. Rutas de exportación ONNX/TensorRT, resolución de entrada, coste de fine-tuning en
  10 GB de VRAM, licencia de los pesos del model zoo de WASB. Resultado en `MODEL_COMPARISON.md` con [C].
- [ ] T-106 — Texto de los posts de Reddit (PadelOptic, Padel Video Analyzer) y del paper PMC12926558 (deps: —) #human
  Bloqueados para herramientas automáticas: el usuario pega el texto o el PDF.
- [ ] T-110 — Revisar la idea de calibración automática por líneas (yashsakhuja) (deps: T-104)
  Sólo lectura. Criterio: nota en `REPOSITORY_AUDIT.md` sobre su viabilidad con cámara fija; no copiar código.
- [ ] T-121 — Especificación de etiquetado en CVAT (pelota, jugadores P1–P4, eventos) (deps: —)
  Esquema de etiquetas, guía con ejemplos difíciles (oclusión por la red, desenfoque, pelota en el cristal),
  formato de exportación y conversión a `detections.jsonl`. Sin datos todavía.
- [ ] T-120 — Grabar ≥ 3 partidos propios con consentimiento de los jugadores (deps: T-100) #human #data
- [x] T-005 — Formato `detections.jsonl` versionado + lector/escritor + test de ida y vuelta (deps: —)
  Hecho el 2026-11-29: `padel.io.detections` (cabecera `padel-detections` v1, registro de cierre,
  `.jsonl.gz`, escritura atómica, validación estricta, migraciones). Ida y vuelta exacta con `padel.sim`.
- [ ] T-032 — `video.py`: lector FFmpeg por subprocess (fichero y RTSP), con fps/tamaño vía ffprobe; test con vídeo generado por ffmpeg (deps: —)
- [x] T-130 — `padel bench`: harness de evaluación común (deps: T-005)
  Métricas del protocolo: pelota P/R/F1 a 4/8/15 px, eventos ±2 fotogramas, tracking (HOTA/IDF1 con TrackEval),
  latencia p50/p95/p99, IC95 por bootstrap por rally, resultado JSON con el esquema de
  `BENCHMARK_PROTOCOL.md`. Validado con `padel.sim`: las métricas devuelven valores conocidos en casos construidos.
  Hecho el 2026-11-29: `padel.bench` + `padel bench score`. HOTA/IDF1/CLEAR reimplementados (ADR-010),
  comparación con TrackEval en T-136; `bench run` con suites en T-137.
- [ ] T-136 — Comparación cruzada de `padel.bench.tracking` con TrackEval (deps: T-130) #human
  Instalar TrackEval (MIT) como extra opcional `[bench]` exige decisión humana y `license-auditor`: el
  paquete de PyPI `trackeval` lo publica un fork (`kovalp/TrackEval`) y arrastra OpenCV y pycocotools.
  Criterio: en ≥ 3 secuencias sintéticas (perfecta, intercambio de ids, huecos + ruido) HOTA, DetA, AssA,
  LocA, IDF1, MOTA, IDSW y Frag coinciden con TrackEval a 1e-6, o se documenta cada diferencia deliberada.
- [ ] T-137 — `padel bench run`: suites versionadas + captura del entorno (deps: T-130, T-131)
  `benchmarks/suites/*.yaml` (conjunto@versión, componentes, tolerancias), ejecución de un adaptador de
  modelo sobre los clips del manifiesto, registro de entorno (commit, lockfile, CUDA/cuDNN/TensorRT, GPU,
  hash de pesos, semillas), latencia con 3 repeticiones y run de MLflow. Hoy existe `padel bench score`.
- [ ] T-131 — Manifiestos congelados de los splits + control de casi-duplicados por pHash (deps: T-130)
  PT100 por partido (F↔M); PadelVic por cámara y rally. Un benchmark falla si el manifiesto no coincide.
- [x] T-002 — Tests del tracker de jugadores con `padel.sim` (deps: T-001)
  Escenarios: 4 jugadores moviéndose; cruces entre compañeros; 1 s sin detección de un jugador; público fuera
  de pista (`extra_people`); cambio de lado de ambas parejas. Criterio: 0 cambios de identidad, error medio
  < 5 cm sin ruido, cambio de lado detectado con ±1 s.
  Hecho 2026-11-29: criterio cumplido (0 cambios, error ≤ 0,9 cm sin kp / exacto con kp, cambio de lado
  ±1 s del cruce físico). Fallo real corregido: velocidad sin límite + extrapolación ilimitada → intercambios
  permanentes; ahora velocidad ≤ 8 m/s y extrapolación amortiguada (τ = 0,2 s).
- [ ] T-009 — Descriptor de apariencia (re-ID) real para el tracker (deps: T-002, T-132)
  Hallado en T-002: compañeros que coinciden en el mismo punto y se paran son ambiguos sólo con geometría
  (control: ≥ 3/20 intercambios); con apariencia, 0/20. Candidatos: histograma de color por zonas del torso
  (sin GPU) frente a OSNet (Apache-2.0, a verificar). Criterio: mejora de IDF1 en B-02 con IC95.
- [x] T-006 — Punto de apoyo sin sesgo de perspectiva (deps: T-001)
  Hallado en T-001: con sólo bbox, la base-centro proyectada se desvía del pie real una mediana de 0,087 m y
  hasta 0,39 m (esquinas cercanas) con `Camera.default()`. (a) `sim.make_frames` genera keypoints COCO-17
  (al menos tobillos); (b) corregir el fallback sin keypoints. Criterio: error del pie < 0,05 m (mediana) y
  < 0,10 m (máx.) en una rejilla de 10×20 posiciones, con y sin keypoints.
  Hecho 2026-11-29 (`padel.camera`): cumplido en 4 cámaras sintéticas (sin kp: mediana ≤ 0,8 cm, máx.
  ≤ 4,6 cm; con kp: exacto) **bajo los supuestos** tobillo 0,08 m, radio 0,20 m y punto principal centrado.
  Sensibilidad fijada en tests; calibrarlos es T-007/T-008.
- [ ] T-007 — Calibrar altura de tobillo y radio de apoyo con datos reales (deps: T-006)
  Con PadelTracker100 (pose COCO-17 + posiciones en metros por fotograma, split por partido) y el mocap de
  PadelVic. Criterio: valores ajustados con IC95 y error del pie medido frente a la GT del partido de test,
  comparado con el método ingenuo. Tobillo real ±0,04 m ya da medianas de 0,07–0,13 m (tests).
- [ ] T-008 — Intrínsecos de la cámara del club: punto principal y focal (deps: T-006, T-100)
  Hoy se asume el punto principal en el centro; un desplazamiento de (+20, −15) px sube la mediana a ~0,14 m.
  Opciones: calibración intrínseca con tablero (una vez por cámara) o referencias verticales en la
  calibración (parte alta de los cristales del fondo, postes de la red). Criterio: error del pie con la
  cámara real < 0,05 m de mediana en puntos medidos sobre la pista.
- [ ] T-132 — B-02: benchmark de tracking sobre las posiciones GT de PadelTracker100 (deps: T-130, T-131, T-002)
  CPU. Detecciones simuladas a partir de la GT (ruido, fallos y falsos positivos calibrados). Comparar nuestro
  tracker, ByteTrack y `trackers`. Criterio: tabla IDF1/HOTA/IDsw con IC95 en `BASELINE_RESULTS.md`.
- [ ] T-133 — Gate de regresión de benchmarks en CI y en el hook Stop (deps: T-130) #human
  El agente prepara el script; un humano lo conecta al hook (los hooks están protegidos).
- [ ] T-151 — Gate de licencias: `pip-licenses` + reglas de `LICENSE_AUDIT.md` (deps: —)
  Falla si entra AGPL/NC/PML/sin licencia en dependencias de producción. Test con un paquete de ejemplo.
- [ ] T-152 — Hook: bloquear la ejecución de código de clones de investigación y la carga de pickles de terceros (deps: —) #human
- [ ] T-150 — Ficha de modelo + bloqueo de modelos `research_only` en el pipeline de producción (deps: T-130)
- [ ] T-170 — Registro de consumo del harness (`.harness/ledger.csv`) y presupuesto semanal de turnos (deps: —)
  `dev_loop.sh` lee `usage`, `num_turns` y `duration_ms` del evento `result` y no arranca iteraciones al
  superar `WEEKLY_TURN_BUDGET`. Test con el `claude` simulado.
- [ ] T-160 — Inventario de sólo lectura del PC RTX 3080 y autorización de la opción de red (deps: —) #human
  `nvidia-smi`, versión de WSL, `nvcc`, `tailscale status`, `.wslconfig`, VRAM (¿10 o 12 GB?). Elegir la
  opción A/B/C de `GPU_EXECUTION.md`.
- [ ] T-161 — `gpuq`: cola GPU con un trabajo a la vez, cancelación, reanudación, presupuesto y monitorización (deps: —)
  Implementación y tests locales con un "trabajo GPU" simulado (sleep + checkpoints). Sin desplegar.
- [ ] T-162 — Desplegar `gpuq` en el PC (venv de usuario, sin servicios del sistema) (deps: T-160, T-161) #human #gpu
- [ ] T-134 — B-01: detección de jugadores en PadelVic main (RF-DETR S/M frente a YOLO11/26) (deps: T-130, T-131, T-162) #gpu
- [ ] T-135 — B-04: runtime PyTorch FP32/FP16 vs ONNX vs TensorRT FP16 (clip fijo de 60 s) (deps: T-130, T-162) #gpu
- [ ] T-140 — B-03: detector de pelota (WASB vs TrackNetV2/V3 vs YOLO/RF-DETR), entrenado en PT100-F y evaluado en PT100-M y PadelVic (deps: T-105, T-131, T-162) #gpu #data
- [ ] T-141 — B-05: golpes por audio frente a visión (deps: T-103, T-130) #data
- [ ] T-180 — ADR-005 definitiva: elegir la base tecnológica con B-01..B-04 (deps: T-132, T-134, T-135, T-140) #human

## F0 — Base y calidad (semilla)

- [x] T-001 — Tests de `court.py` y `sim.py` (deps: —)
  Homografía: error de reproyección < 1e-6 m con los puntos de `Camera.default()`; ida y vuelta imagen↔pista;
  `zone_of`, `side_of`, `wall_distance` en casos límite; ValueError con <4 puntos o nombres desconocidos.
- [ ] T-003 — Arreglar la clasificación de eventos de pelota y testearla (deps: T-001)
  Observado con `simulate_ball([5,3,1],[1,14,3],2.0)`: el 2º bote real (t=1.665) sale como `other` y la pared
  del fondo se detecta 50 ms tarde. Criterio en ≥20 trayectorias aleatorias con ruido de 1 px y 10 % de
  detecciones perdidas: recall de botes ≥ 95 %, error de posición del bote < 0,25 m, error temporal
  ≤ 2 fotogramas, paredes del fondo y laterales detectadas ≥ 85 %.
- [ ] T-004 — CI en GitHub Actions: ruff + pytest (sin gpu/e2e) en cada push/PR (deps: T-001)
  El workflow existe (`.github/workflows/ci.yml`). Falta verificar que pasa en GitHub.

## F1 — Analítica de jugadores (en espera de la baseline)

- [ ] T-010 — Suavizado de trayectorias e interpolación de huecos cortos de jugadores (deps: T-002) #hold
- [ ] T-011 — Distancia recorrida y velocidad (media, máx., percentil 95) por jugador (deps: T-010) #hold
  Ignorar jitter (< 0,1 m/fotograma tras suavizado). Test con trayectoria conocida ±2 %.
- [ ] T-012 — Mapas de calor individuales (rejilla 0,5 m) y tiempo por zona red/transición/fondo (deps: T-010) #hold
- [ ] T-013 — Separación entre compañeros y cobertura de pista (área del casco convexo por pareja) (deps: T-010) #hold
- [ ] T-014 — Posicionamiento ofensivo/defensivo por pareja (ambos en red / mixto / ambos al fondo) y transiciones (deps: T-012) #hold
- [ ] T-015 — Informe JSON por partido + resumen Markdown legible (deps: T-011, T-012, T-013, T-014) #hold

## F2 — Pelota, golpes y puntos (en espera de la baseline)

- [ ] T-020 — Simulador de rallies completos: 4 jugadores + pelota con golpes alternos, botes, paredes y fin de punto (deps: T-003) #hold
- [ ] T-021 — Golpes por jugador, velocidad estimada y zonas de impacto (rejilla por mitad) (deps: T-020) #hold
- [ ] T-022 — Detección de puntos por reglas: inicio (saque), fin por doble bote, pelota fuera, red o pérdida prolongada (deps: T-020) #hold
  Criterio en rallies simulados: ≥ 95 % de puntos segmentados con ±0,5 s; ganador correcto en ≥ 90 %.
- [ ] T-023 — Marcador propuesto + revisión humana (ADR-009): juegos, sets, punto de oro; cambios de lado coherentes (deps: T-022, T-002) #hold

## F3 — Detección real e ingesta (sustituida en parte por la Fase 0)

- [ ] T-030 — `detection/players.py`: interfaz `Detector` + adaptadores según el ganador de B-01 (deps: T-134) #gpu #hold
- [ ] T-031 — `detection/ball.py`: adaptador del ganador de B-03 (deps: T-140) #gpu #hold
- [ ] T-033 — CLI `padel detect` (vídeo → detections.jsonl) y `padel analyze` (jsonl + calibración → informe) (deps: T-015, T-030, T-031, T-032) #hold
- [ ] T-034 — Herramienta de calibración: elegir puntos de referencia sobre un fotograma y guardar `calib.json` (deps: T-032) #hold
- [ ] T-035 — Exportación TensorRT FP16 del pipeline elegido según B-04 (deps: T-135, T-030, T-031) #gpu #hold
- [ ] T-043 — Clasificador temporal de tipos de golpe (TCN/LSTM sobre pose + trayectoria) con PT100 y datos propios (deps: T-140, T-030) #gpu #data #hold
  Clases iniciales de PT100: derecha, revés, remate, saque, dejada, otro. Split por partido.

## F5 — Orquestación y tiempo real (en espera)

- [ ] T-052 — Modo near-real-time: RTSP → segmentos de N s → estadísticas incrementales (deps: T-033, T-162) #hold
- [ ] T-053 — Reproductor web mínimo del informe + tests Playwright (deps: T-015) #hold

## F6 — Camino a SaaS (no empezar sin decisión humana)

- [ ] T-060 — ADR: multi-tenant (club → pistas → cámaras → partidos), cola de trabajos y almacenamiento (deps: T-180) #human
- [ ] T-061 — API HTTP de subida/consulta y autenticación por club (deps: T-060) #human

## Sustituidas

- T-040, T-041 (extracción para CVAT y conversión) → absorbidas por T-121 y T-131.
- T-042, T-044 (entrenamientos y benchmark) → T-140, T-141, T-132/T-134. T-043 se mantiene (F3).
- T-050, T-051 (jobs y RunPod) → `gpuq` (T-161, T-162); RunPod queda como host alternativo de la misma cola.
