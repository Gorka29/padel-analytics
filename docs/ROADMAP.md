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
- [x] T-002 — Tests del tracker de jugadores con `padel.sim` (deps: T-001)
  Escenarios: 4 jugadores moviéndose; cruces entre compañeros; 1 s sin detección de un
  jugador; público fuera de pista (`extra_people`); cambio de lado de ambas parejas.
  Criterio: 0 cambios de identidad, error medio < 5 cm sin ruido, cambio de lado
  detectado con ±1 s.
- [x] T-003 — Arreglar la clasificación de eventos de pelota y testearla (deps: T-001)
  Observado con `simulate_ball([5,3,1],[1,14,3],2.0)`: 2º bote real (t=1.665) sale como
  `other` y la pared del fondo se detecta 50 ms tarde. Criterio en ≥20 trayectorias
  aleatorias con ruido de 1 px y 10 % de detecciones perdidas: recall de botes ≥ 95 %,
  error de posición del bote < 0,25 m, error temporal ≤ 2 fotogramas, paredes del
  fondo/laterales detectadas ≥ 85 %.
- [x] T-004 — CI en GitHub Actions: ruff + pytest (sin gpu/e2e) en cada push/PR (deps: T-001)
- [x] T-005 — Formato `detections.jsonl` versionado + lector/escritor + test de ida y vuelta (deps: —)
- [ ] T-006 — ADR de licencias: Ultralytics AGPL-3.0 (uso personal vs SaaS: licencia Enterprise, publicar código o detector alternativo) y licencias de datasets externos (deps: —) #human
  Origen: `docs/ANALISIS_CVZONE.md` §2. Entregable: ADR en `docs/ARCHITECTURE.md` con la opción elegida.
- [x] T-007 — Punto de apoyo de los jugadores sin sesgo de perspectiva: `sim.player_bbox` genera keypoints COCO (al menos tobillos) y recorta el bbox a la imagen; `foot_point` usa tobillos y, sin ellos, corrige el sesgo del centro del bbox (deps: T-001)
  Medido en T-001 con `Camera.default()`: la base del bbox está a la profundidad exacta, pero su
  centro horizontal se desvía hasta 0,59 m en las esquinas cercanas (media 0,15 m, p90 0,32 m).
  Además, cerca de las paredes laterales del fondo cercano el bbox se sale de la imagen.
  Criterio: error del punto de apoyo < 5 cm con tobillos y < 15 cm máx. sin ellos, en toda la pista.
  Hecho con `tracking.players.ground_position` (no en `PlayerDetection.foot_point`, que se mantiene
  para calibraciones sin `image_size`). Cumplido con el cuerpo nominal (1,8 × 0,7 m): tobillos 0,0 cm,
  bbox máx. 3,7 cm. Con otros tamaños, ≤ 12 cm salvo en los bboxes recortados de las esquinas
  cercanas (≤ 19 cm) → T-038.
- [x] T-008 — Validar la calibración: rechazar puntos degenerados (≥3 de 4 colineales, número de condición alto) con un error claro (deps: T-001)
  Hoy 4 puntos colineales (`near_left`, `service_near_left`, `net_left`, `far_left`) dan una H
  degenerada con error de reproyección ≈1e-15 sin avisar. Criterio: ValueError en ese caso y
  aviso si el error en el suelo con 1 px de ruido supera 10 cm.

- [ ] T-009 — Apariencia de los jugadores en el simulador y en el tracker: descriptor por jugador (p. ej. histogramas de color por partes del cuerpo, idea de CVZone) para desempatar cruces ajustados (deps: T-002)
  Medido en T-002 (`scripts/experiments/sweep_player_tracker.py`): en cruces de compañeros con
  0,1–0,6 m de separación, el de detrás ocluido 4–15 fotogramas y 2 px de ruido, hay error de
  identidad en 5/20 casos (con 1 px, 0/20). Criterio: 0/20 en ese barrido con descriptores
  ruidosos, sin empeorar el resto de escenarios.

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
- [ ] T-027 — Robustez de los eventos de pelota a efectos reales que el simulador no tiene: resistencia del aire y efecto, distorsión de lente, cámara en otra posición (esquina, más alta), oclusión de la red en ráfaga y pelotas de pistas vecinas (deps: T-003)
  Añadir arrastre cuadrático (y opcionalmente Magnus) a `simulate_ball` y medir el detector de T-003 tal cual;
  si el recall de botes baja del 95 %, añadir una aceleración horizontal libre por tramo al modelo.
  Criterio: criterio de T-003 con arrastre realista (Cd≈0,55, pelota de 57 g y 6,5 cm) y con 2 cámaras distintas.
  Medido en T-003 (`scripts/experiments/ball_events_eval.py`), todo sin arreglar todavía:
  - Rozamiento en el bote (`friction`): κ=0,85 → botes ~45 %; κ=0,7 → ~35 %. Ni las tangenciales
    libres ni una rejilla de κ {1; 0,8; 0,6} lo resolvieron (y multiplican el tiempo).
  - Punto principal desplazado (+20, −15 px) respecto al supuesto en el centro: botes 80 % (0,18 m),
    paredes 50 %. Hace falta calibrar o guardar los intrínsecos (puntos con altura conocida: red, cristal).
  - 1 detección falsa de 25 px por golpe: botes 75 %, paredes 62 % (sin pérdida robusta en `fit_chain`).
  - Más ruido o pérdidas: 2–3 px y 10–25 %: botes 90–95 %, paredes 73–80 %, casi sin falsos positivos.
- [~] T-028 — Velocidad del detector de eventos de pelota: hoy ~4 s por golpe en CPU (un partido de 90 min tendría >1 h de CPU) (deps: T-003)
  Ideas medidas en T-003: casi todo el tiempo es `fit_chain` (~1 ms, ~3.000–9.000 llamadas por golpe).
  Criterio: ≤ 0,5 s por golpe con el mismo resultado en `tests/test_ball_events.py`, y el gate rápido < 60 s
  (al cerrar T-003: 4–7 s por golpe y gate de 2 min 46 s, casi todo el test de aceptación).
  **Bloqueado (decisión humana):**
  - Hecho: 4–7 → 1,3–1,5 s de CPU por golpe, con la misma precisión: 160/160 botes, 106/106
    paredes y 1 falso positivo en 267, en 4 semillas × 20 golpes.
  - En paralelo por tramos: 0,48 s por golpe con 4 procesos. Gate: 3 min → 56 s con 4 núcleos
    (~57 s con 2).
  - Lo que queda: el coste es casi todo la sobrecarga de Python por ajuste (~0,3 ms, ~50
    operaciones numpy pequeñas). Bajar a ≤ 0,5 s de CPU en un núcleo exige compilar el ajuste
    (numba) o reescribirlo en lote; ¿se acepta numba como dependencia del núcleo (CLAUDE.md
    dice numpy/scipy)? O bien dar por bueno el criterio en tiempo de reloj con varios procesos.
- [x] T-024 — Detector de cambios de dirección por ajuste a ambos lados del contacto (excluyendo el fotograma del contacto, con control de suavidad y ángulo mínimo), comparado con el actual sobre `padel.sim` (deps: T-003)
  Origen: idea de CVZone (`docs/ANALISIS_CVZONE.md` §6.3). Criterio: mismas métricas que T-003 sobre
  las mismas ≥20 trayectorias; se queda el mejor (o la combinación) y se documenta la comparación con cifras.
  Medición previa (`scripts/experiments/compare_kinks.py`, `docs/ANALISIS_CVZONE.md` §8): la idea
  de CVZone detecta +9 a +11 puntos más de botes, pero con peor timing y más falsos positivos;
  ninguno de los dos llega al 95 %. Probar la combinación.
  Cerrada por T-003: el modelo balístico por tramos (ADR-005) sustituye a ambos detectores 2D;
  en los mismos golpes realistas pasa de 45 % (2D actual) a 99 % de botes y de 48 % a 99 % de paredes.
- [ ] T-025 — Métricas tácticas: regiones respecto a la red (demasiado cerca / ideal / fondo), «la cuerda» (separación lateral entre compañeros y % de desplazamientos conjuntos) y modo de pareja ataque/defensa/mixto (deps: T-013, T-014)
  Umbrales configurables (por defecto 2,25 / 5,5 m y cuerda 2,75–5,5 m). Tests con trayectorias
  sintéticas de tiempos conocidos: error < 1 fotograma por segmento.
- [ ] T-026 — Inicio y fin de rally por reglas de tiempo (fin tras 2,5 s sin golpe y 1 s sin pelota, o 5 s sin golpe) como base de T-022 (deps: T-020)
  Criterio en rallies simulados con huecos de detección: ≥ 95 % de rallies segmentados con ±0,5 s.

## F3 — Detección real (GPU)

- [ ] T-030 — `detection/players.py`: wrapper YOLO-Pose (ultralytics) → `PlayerDetection` con keypoints (deps: T-005) #gpu
- [ ] T-031 — `detection/ball.py`: interfaz común + YOLO fine-tuned + TrackNet (3 fotogramas apilados) (deps: T-005) #gpu
- [ ] T-032 — `video.py`: lector FFmpeg por subprocess (fichero y RTSP), con fps/tamaño vía ffprobe; test con vídeo generado por ffmpeg (deps: —)
- [ ] T-029 — Lectura columnar de `detections.jsonl` a arrays numpy (pelota (N,2), jugadores con índice por fotograma) para analizar un partido entero (deps: T-005)
  Medido en la revisión de T-005: 90 min con 4 jugadores y 17 keypoints → lectura ~58 s y ~1,9 GB
  de objetos Python con `read_detections`. Criterio: < 10 s y < 500 MB para 162.000 fotogramas, mismo
  resultado que el lector actual en un test de ida y vuelta.
- [ ] T-033 — CLI `padel detect` (vídeo → detections.jsonl) y `padel analyze` (jsonl + calibración → informe) (deps: T-015, T-030, T-031, T-032)
- [ ] T-034 — Herramienta de calibración: elegir puntos de referencia sobre un fotograma y guardar `calib.json` (deps: T-032)
- [ ] T-035 — Docker GPU (`docker/Dockerfile.gpu`) con CUDA/cuDNN y exportación TensorRT FP16; benchmark fps (deps: T-030, T-031) #gpu
- [ ] T-036 — Audio: extraer chasquidos de pala (subida brusca por encima de 6 kHz) del vídeo o del stream a `detections.jsonl` (deps: T-005, T-032) #human
  Bloqueado por decisión de hardware (micrófono). Riesgo: pistas contiguas. Antes de implementar,
  grabar 1 partido con el móvil en la posición de la cámara y medir cuántos chasquidos de otras
  pistas se cuelan. Tests con audio sintético que incluya golpes de una pista vecina (más débiles y
  sin pelota cerca de un jugador): el audio nunca decide solo un golpe.
- [ ] T-037 — Golpes por fusión de audio + trayectoria + turnos de pareja, comparado con solo trayectoria (deps: T-021, T-036)
  El audio solo confirma el instante; hace falta la pelota cerca de un jugador. Debe funcionar igual
  que T-021 si no hay audio. Criterio: mejora medida en precisión/recall de golpes en simulación.
- [ ] T-038 — Punto de apoyo con cuerpos y cámaras realistas: cuerpo volumétrico (profundidad ~0,3 m, brazo/pala extendidos) en `sim`, cámaras con roll y en esquina, altura real del tobillo variable (deps: T-007)
  Medido en la revisión de T-007, sin arreglar: cuerpo con 0,3 m de fondo → 15 cm de media (sesgo en y,
  la base del bbox es el pie más cercano a la cámara); pala extendida 0,6 m → 30 cm; roll de 5° → 7 cm
  (máx. 11); cámara en esquina → 19 cm (máx. 27); tobillo a 5 u 11 cm en vez de 8 → ~7 cm (máx. 12);
  bbox recortado en las esquinas cercanas con un cuerpo distinto de 1,8 × 0,7 m → 19 cm.
  Criterio: criterio de T-007 (< 5 cm con tobillos, < 15 cm sin ellos) con esos cuerpos y cámaras.

## F4 — Datos y entrenamiento

- [ ] T-040 — Guía + script de extracción de fotogramas para etiquetar en CVAT (pelota como punto, jugadores como bbox) (deps: T-032)
- [ ] T-041 — Conversión de exportaciones CVAT → formato YOLO y TrackNet; split por partido, no por fotograma (deps: T-040)
- [ ] T-042 — Entrenamiento de pelota con MLflow (params, métricas, pesos, commit de git) (deps: T-041) #gpu #data
- [ ] T-043 — Clasificador temporal de golpes (TCN/LSTM sobre pose + trayectoria): drive, revés, volea, bandeja, víbora, remate, globo, saque (deps: T-021, T-030) #gpu #data
- [ ] T-044 — Benchmark de evaluación sobre partidos reales etiquetados (deps: T-042) #data
- [ ] T-045 — Preentrenar el detector de pelota con los datasets públicos de Roboflow (`padel-ball`, `detection-balls`; comprobar licencias) y medirlo contra la línea base de CVZone (mAP50 0,685; pelota en ~62 % de fotogramas de rally) (deps: T-041, T-006) #gpu

## F5 — Orquestación y tiempo real

- [ ] T-050 — `orchestrator/jobs.py`: estado de trabajos en disco (pending→uploading→detecting→fetching→analyzing→done/failed), reanudable (deps: T-033)
- [ ] T-051 — Ejecución remota en RunPod por Tailscale+SSH con `scripts/pipeline/*.sh`; comandos testeados en modo dry-run (deps: T-050)
- [ ] T-052 — Modo en directo: RTSP → ventanas de N segundos → estadísticas incrementales (deps: T-033)
- [ ] T-053 — Dashboard web mínimo del informe + tests Playwright (deps: T-015)

## F6 — Camino a SaaS (no empezar sin decisión humana)

- [ ] T-060 — ADR: multi-tenant (club → pistas → cámaras → partidos), cola de trabajos y almacenamiento (deps: T-050) #human
- [ ] T-061 — API HTTP de subida/consulta y autenticación por club (deps: T-060) #human
