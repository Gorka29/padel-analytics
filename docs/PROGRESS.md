# Diario de progreso

Cada iteración del harness añade una entrada al final (no reescribir las anteriores).

## 2026-11-28 — Semilla inicial (humano + Claude)

- Código semilla: `types.py`, `court.py` (homografía DLT normalizada), `sim.py`,
  `tracking/players.py`, `tracking/ball.py`. Todavía sin tests: ver T-001 a T-003.
- Prueba manual de la pelota: el 1er bote se detecta bien (error < 1 cm); el 2º bote sale
  como `other` y la pared del fondo llega 50 ms tarde → T-003.
- Harness montado: `CLAUDE.md`, backlog, comandos, subagentes, hooks y scripts.

## 2026-11-29 — T-001 Tests de `court.py` y `sim.py`

- Ejecutado desde la sesión de Claude Code en la nube (no por `dev_loop.sh`: el `claude`
  anidado del contenedor no tiene la carpeta marcada como de confianza y por tanto
  ignoraría permisos y hooks del proyecto).
- `tests/test_court.py` (homografía, calibración, guardar/cargar, zonas, lados, paredes,
  errores) y `tests/test_sim.py` (proyección, parábola, botes con restitución, rebotes en
  pared, bbox de jugador, `make_frames`). Gate: 43 tests en verde, ruff limpio.
- Métricas con `Camera.default()`: error de reproyección máx. 1,7e-13 m (12 puntos);
  ida y vuelta imagen↔pista máx. 1,1e-14 m (1000 puntos); frente a la proyección de la
  cámara máx. 1,6e-13 m. Criterio (< 1e-6 m) cumplido.
- Fallos corregidos a raíz de la revisión: `fit_homography` aceptaba 4 puntos con 3
  colineales y devolvía una H degenerada con "error 0" → ahora `ValueError`;
  `reprojection_error_m` pasa de media a máximo; `side_of`/`zone_of`/`wall_distance`
  rechazan NaN en vez de clasificar en silencio como "far"/"defense".
- Hallazgo: con sólo bbox, el punto de apoyo se sesga por perspectiva (mediana 0,087 m,
  máx. 0,39 m en esquinas cercanas) → nueva tarea T-006. El test de bbox se limita a
  jugadores en el eje de la cámara hasta que se resuelva.
- Siguiente: T-002 (tracker de jugadores). Conviene hacer antes T-006 o el tracker heredará
  el sesgo del punto de apoyo.

## 2026-11-29 — T-104 Fase 0: auditoría de repositorios, matriz, inventarios y protocolo

- Auditoría reproducible (`scripts/research/run_audit.sh`) de 15 repos públicos P0/P1 sin ejecutar
  código ni cargar pesos; CVZone sin acceso (de pago). Inventario JSON en `research/inventory/`.
- Hallazgos clave: 12/15 repos sin licencia; Padex GPL-3.0 (broadcast, offline); PadelTracker con fuga
  train/test (split aleatorio de fotogramas de 2 vídeos); familia Joao (CC BY-NC-SA) copiada por hash en 2
  repos sin licencia; ningún peso de pelota de pádel con licencia utilizable; nadie resuelve RTSP/tiempo real.
- PadelTracker100 verificado en Zenodo (etiquetas CC-BY-4.0; vídeos no incluidos; 2 partidos broadcast;
  sin etiquetas de botes/paredes/puntos; sí posiciones en metros de los 4 jugadores).
- Papers leídos: Decorte CVPRW 2024 (audio, F1 0,92 publicado, cámara fija), tesis UPC (Calvanese), WASB.
- Entorno cloud: creado entorno `padel-analytics` con acceso a zenodo, pmc, cvf, upcommons y arxiv.
- Recomendación provisional ADR-005: opción D (pipeline modular) + E; definitiva tras B-01..B-04 (T-180).
- Backlog reorganizado: Fase 0 primero; implementación compleja marcada `#hold`.
- Nada medido en GPU todavía: `BASELINE_RESULTS.md` sólo lista cifras publicadas, marcadas como no
  reproducidas.
- Siguiente: correcciones de la revisión independiente; después T-103/T-105/T-121/T-005.
- Revisión independiente (reviewer) de T-104: corregido que padel_analyzer SÍ acepta RTSP en modo live
  (`backend/main.py`, `cv2.VideoCapture`); 565 funciones de test (no 180); 10 de 15 repos sin licencia
  (11 con PadelVic), no 12; matices en ficheros idénticos y PadelTracker; recuperada T-043 (clasificador
  de golpes) en el backlog; lint de `scripts/`. Verificados por el revisor: SHAs, licencias, split de
  PadelTracker, cifras de PT100 y de los papers.

## 2026-11-29 — Volcado del backlog a Jira

- Proyecto Jira `SCRUM` («Padel analytics», https://gorkaruizaraujo.atlassian.net), vía conector Atlassian MCP.
- 7 épicas (SCRUM-5..11, una por fase) y 53 tareas (SCRUM-12..64) con criterio, etiquetas (`padel-human`,
  `padel-gpu`, `padel-data`, `padel-hold`) y 61 enlaces «Blocks» = las 61 dependencias del ROADMAP.
- Sprint 0 (id 2): T-104 (hecha) + las 12 tareas de la Fase 0 elegibles ya. T-104 y T-001 en «Finalizado».
- Correspondencia T-XXX ↔ SCRUM-NN en `docs/harness/jira_map.json` (para sincronizar sin duplicar).
  Generador determinista del plan: `scripts/harness/backlog_export.py`.
- Pendiente (humano): borrar SCRUM-1..4 (ejemplos); el conector no ofrece borrado de issues.
- Fuente de verdad: sigue siendo `docs/ROADMAP.md`; Jira es la vista del tablero.

## 2026-11-29 — T-006 Punto de apoyo sin sesgo de perspectiva

- Nuevo `padel.camera.CameraModel`: recupera K, R y C de la homografía (focal por mínimos cuadrados con
  r1⟂r2 y |r1|=|r2|; sólo r1⟂r2 es degenerado con la cámara centrada) y elige el signo con la cámara por
  encima del suelo (corregido tras la revisión: fallaba con la cámara sobre la pista).
- `foot_to_court`: con tobillos, retroproyección al plano z = 0,08 m; sin ellos, eje vertical (punto de
  fuga ↔ centro del bbox) y centro del apoyo = corte de la recta cámara→punto cercano con la tangente
  desplazada el radio. El tracker lo usa si la calibración tiene `image_size` (si no, método antiguo; si la
  cámara no se puede recuperar, aviso y método antiguo).
- Simulador: jugador como cilindro (r = 0,2 m) con keypoints COCO-17.
- Métricas (rejilla 10×20, 4 cámaras sintéticas): sin keypoints mediana ≤ 0,008 m y máx. ≤ 0,046 m; con
  keypoints exacto. Método ingenuo en las mismas condiciones: mediana 0,206 m. Con 1 px de ruido: mediana
  0,036 m (ingenuo 0,222 m).
- **Limitación honesta:** el criterio sólo se cumple bajo los supuestos (tobillo 0,08 m, radio 0,20 m,
  punto principal centrado), que comparten el simulador y el algoritmo. Sensibilidad medida y fijada en
  tests: tobillo ±0,04 m → mediana 0,07–0,13 m; radio 0,15/0,25 → ~0,05 m; punto principal (+20, −15) px →
  ~0,14 m. Nuevas tareas T-007 (calibrar cuerpo con PT100/PadelVic) y T-008 (intrínsecos de la cámara).
- Revisión independiente: 6 fallos reales corregidos (signo de la cámara, test circular → tests de
  sensibilidad, try/except en el tracker + tests del tracker, desplazamiento acotado, keypoints sin
  confianza). 80 tests en verde.

## 2026-11-29 — T-002 Tests del tracker de jugadores

- `tests/helpers/scenarios.py`: escenarios con GT exacto (rally, cruce de compañeros, cambio de lado de
  ambas parejas por postes distintos, sprint y parada junto al compañero) y métricas (cambios de identidad,
  error, cobertura, identidad final, instante físico de cruce de la red).
- Simulador: ruido de detector (bbox/keypoints en px, detecciones perdidas) con generador propio que no
  altera la secuencia de la pelota, y descriptores de apariencia con ruido.
- **Fallo real encontrado y corregido** en `tracking/players.py`: una asignación ruidosa daba velocidades de
  19,6 m/s y la predicción extrapolaba sin límite durante oclusiones → intercambio permanente de identidades.
  Ahora: velocidad ≤ max_speed (8 m/s) y extrapolación amortiguada τ·(1−e^(−dt/τ)) con τ = 0,2 s.
  Barrido de τ (20 semillas, sprint y parada junto al compañero): τ=∞ hasta 10/20 fallos, 0,5 → hasta 8/20,
  0,2 → 0/20; sin regresión con ruido fuerte (0/30) ni con sprint continuo durante la oclusión (0/20).
- Criterio (sin ruido): 0 cambios de identidad, error medio ≤ 0,009 m sin keypoints (exacto con ellos),
  cambio de lado de ambas parejas dentro de ±1 s del cruce físico.
- Robustez medida: 2 px + 5 % perdidas → 0 cambios en todos los escenarios; 4 px + 15 % sin keypoints →
  ≤ 1 intercambio permanente cada 50 semillas; 6 px + 25 % → falla (límite sin Kalman ni re-ID).
- Revisión independiente: 8 observaciones aplicadas (test de velocidad que no probaba nada → ahora
  inspecciona la velocidad interna; cobertura en la métrica; referencia de cambio de lado física, no
  circular; apariencias independientes + control sin apariencia; oclusión durante el cruce).
- Nueva tarea T-009 (re-ID de apariencia real). 99 tests en verde.

## 2026-11-29 — T-005 Formato `detections.jsonl` versionado

- Nuevo `padel.io.detections`: cabecera `{"schema": "padel-detections", "schema_version": 1, fps,
  image_size, source, producer, created_at, extra}`, una línea por fotograma y **registro de cierre
  obligatorio** `{"end": true, "n_frames": N}` (detecta copias desde la GPU cortadas en un salto de línea).
  `.jsonl.gz` transparente (lectura por bytes mágicos). API: `write_detections`, `DetectionsWriter`
  (streaming), `read_detections`, `iter_detections` (perezoso).
- Escritura atómica (temporal único con `mkstemp` + `fsync` + `os.replace`): un job interrumpido no deja
  fichero ni temporal, y un resultado anterior queda intacto.
- Validación estricta y simétrica en lector y escritor: números finitos (también NaN anidado en `extra`),
  `conf` ∈ [0,1], bbox no invertida, 17 keypoints, `frame` creciente, `t` ≥ 0 no decreciente, claves
  desconocidas = error, sin coerción silenciosa (`frame=1.7`, `track_id=3.9` → error; escalares numpy sí).
  Errores con `fichero:línea`; E/S y gzip corrupto → `DetectionsFormatError`.
- Versionado: versión más nueva → rechazo; más antigua → migración por registro (`_UPGRADERS`, vacío en v1;
  mecanismo probado con una v2 ficticia).
- `PlayerDetection.track_id` opcional: para los adaptadores de trackers de terceros en T-130.
- Criterio: ida y vuelta **exacta** (igualdad de floats) de 120 fotogramas simulados con ruido, keypoints,
  apariencias, `track_id`, pelota perdida (20 %) y persona fuera de pista, en `.jsonl` y `.jsonl.gz`; y
  `track_players` sobre el fichero leído da posiciones idénticas (`assert_array_equal`) a las de memoria.
- Revisión independiente: 7 fallos reales corregidos (cabecera no serializable dejaba `.tmp`, coerción
  silenciosa en el escritor, truncado en límite de línea no detectable, errores de E/S sin envolver,
  migración sin validar, temporal compartido entre escritores, NaN anidado aceptado) + menores (fsync,
  iterador descartado sin cerrar, reutilización del escritor, `t` negativo). Además, encontrado por los
  tests: el temporal `.gz.tmp` se escribía sin comprimir. Segunda pasada del revisor: 2 más (el fichero
  final quedaba en 0600 por `mkstemp`; `AttributeError` de un upgrader escapaba sin línea).
- 155 tests en verde (56 nuevos). Siguiente: T-130 (`padel bench`).

## 2026-11-29 — T-130 `padel bench`: harness de evaluación común

- Nuevo `padel.bench`: `ball` (P/R/F1 y AP a 4/8/15 px normalizados a 1080p, error de posición),
  `events` (±2 fotogramas, húngaro por tipo, error de bote en m), `tracking` (HOTA/DetA/AssA/LocA, IDF1,
  MOTA/MOTP, IDSW, Frag; IoU de cajas o distancia en pista con 0,5 m), `stats` (IC95 por bootstrap
  remuestreando **rallies**; latencia p50/p95/p99 tras 30 s de calentamiento, mediana de repeticiones),
  `result` (`padel-bench-result/v1`, nunca sobrescribe) y `score` + CLI `padel bench score` sobre ficheros
  T-005 (GT con `track_id` y `extra.rallies`).
- Anti-fabricación: sin manifiesto (T-131) o con árbol de git sucio el estado es `incomplete`, nunca
  `valid`; lo no medible (sin GT, sin predicciones) es `null`, no 0; bloques sin GT se omiten y se anotan.
- **Desviación del criterio:** «HOTA/IDF1 con TrackEval». Instalar `trackeval` (PyPI, publicado por un
  fork) fue denegado por el control de permisos: no se sorteó. Se reimplementaron las definiciones de
  TrackEval (ADR-010) y la comparación cruzada queda en T-136 (#human: decisión de dependencia + licencia).
- Valores conocidos verificados en tests (calculados a mano sobre `padel.sim`): pelota F1 = 0,2/0,4/0,6 a
  4/8/15 px y error medio 4,5 px; AP = 0,6 y 0,36 (orden inverso, envolvente monótona); intercambio de ids
  a mitad de clip → IDF1 = 0,75, IDSW = 2, MOTA = 1 − 2/(4N), AssA = 2/3, HOTA = √(2/3) = 0,8165; error
  constante 0,37 m → HOTA = 12/19 y 0,63 m → 7/19 con MOTA = −1; hueco de 15 fotogramas → Frag = 1;
  eventos P = 0,5, R = 2/3; IC de eventos por rally [2/3, 1]; bootstrap por rally > 3× más ancho que por
  fotograma en un caso heterogéneo.
- Revisión independiente: 5 fallos reales corregidos (métricas inventadas sin GT, MOTA sin GT, cabecera de la
  predicción ignorada, 2 referencias a tareas equivocadas) y alineado con TrackEval Frag, continuidad de
  CLEAR en fotogramas vacíos y LocA sin TP; más bootstrap sin el grupo «fuera», IC fuera → aviso, `dirty`.
  Segunda pasada: `git status` desde un subdirectorio veía sólo ese trozo (árbol sucio → `dirty: False`);
  corregido con pathspecs relativos a la raíz y test.
- Nuevas tareas: T-136 (comparación con TrackEval) y T-137 (`padel bench run` con suites y entorno).
- 181 tests en verde (26 nuevos). Siguiente: T-131 (manifiestos) desbloquea `status: valid`.
