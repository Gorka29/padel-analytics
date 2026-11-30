# Diario de progreso (histórico)

> **Congelado el 2026-11-30.** Las entradas nuevas van en `docs/progress/`: un fichero por tarea
> (`T-XXX.md`) y uno por sprint (`sprint-N.md`). Cuando todas las tareas escribían al final de este fichero,
> cada PR chocaba con el anterior en entrar en `main` (en la primera noche, 7 de 30 pasos se fueron en esos
> merges y en los QA que los seguían). Lo de abajo se conserva tal cual.

Cada iteración del harness añadía una entrada al final (no reescribir las anteriores).

## 2026-11-28 — Semilla inicial (humano + Claude)

- Código semilla: `types.py`, `court.py` (homografía DLT normalizada), `sim.py`,
  `tracking/players.py`, `tracking/ball.py`. Todavía sin tests: ver T-001 a T-003.
- Prueba manual de la pelota: el 1er bote se detecta bien (error < 1 cm); el 2º bote sale
  como `other` y la pared del fondo llega 50 ms tarde → T-003.
- Harness montado: `CLAUDE.md`, backlog, comandos, subagentes, hooks y scripts.

## 2026-11-29 — Análisis del proyecto de CVZone (sesión con humano)

- Revisado el curso «Padel Analysis with YOLO» de CVZone → `docs/ANALISIS_CVZONE.md`.
  Conclusión: no sirve de base (TV con cortes, sin tests ni licencia), pero tiene ideas útiles.
- Backlog: añadidas T-006, T-024, T-025, T-026, T-036, T-037 y T-045.
- Experimento sobre el simulador (`scripts/experiments/compare_kinks.py`), 200 trayectorias
  con 10 % de pérdidas: recall de botes 53 % (nuestro) frente a 66 % (idea de CVZone), con
  peor error temporal (0,38 frente a 0,75 fotogramas) y más falsos positivos (42 frente a 67).
  Ninguno llega al 95 % que pide T-003.
- Audio (T-036): en duda por el ruido de las pistas contiguas; la tarea queda como `#human`.

## 2026-11-29 — T-001 Tests de `court.py` y `sim.py`

- Nuevos `tests/test_court.py` y `tests/test_sim.py`: 62 tests (64 con los del harness), todos en verde. Ruff limpio.
- Criterio cumplido con cifras reales:
  - Error de reproyección con `Camera.default()`: 3,7e-15 m.
  - Ida y vuelta imagen↔pista en toda la pista: < 1e-6 px / 1e-9 m.
  - Límites de `zone_of` (4 m y 7 m), `side_of` en la red y `wall_distance` con empates y valores negativos.
  - ValueError con 3 puntos y con nombres desconocidos.
- Con 1 px de ruido en los 12 puntos de calibración: error de reproyección 0,035 m y error medio en el suelo 0,028 m.
- Simulador: parábola frente a la analítica (< 1e-3 m), tiempo y posición del primer bote, restitución
  (altura e²), restitución en pared, tiempos de bote y pared analíticos, la pelota nunca atraviesa
  suelo ni paredes, y ruido y pérdidas de `make_frames` según lo pedido.
- **Fallo encontrado y corregido en `Camera.default()`:** las esquinas cercanas caían fuera de la imagen
  (u=-12/1292, v=885 con 720 px de alto). Nueva pose: mismo centro (5, −3, 6), mirando a y=5 (antes y=9),
  con f=640 (antes 700). Ahora las esquinas cercanas quedan en v≈680 y las lejanas en v≈98.
  - Esto cambia ligeramente las cifras del experimento de CVZone: la tabla §8 de `docs/ANALISIS_CVZONE.md`
    se ha regenerado (±1–2 puntos, mismas conclusiones). Las cifras de la entrada anterior se midieron con la pose antigua.
  - La observación de T-003 («2º bote como `other`») también se hizo con la pose antigua: hay que volver a comprobarla.
- Descubierto y añadido al backlog:
  - T-007: sesgo de perspectiva del centro del bbox frente a los pies reales (hasta 0,59 m en las esquinas cercanas).
  - T-008: 4 puntos colineales dan una calibración degenerada sin error.
- Siguiente: T-002 (tests del tracker de jugadores) o T-003 (eventos de pelota).

## 2026-11-29 — T-002 Tests del tracker de jugadores con `padel.sim`

- Nuevos `tests/player_scenarios.py` (generador de escenarios y medidor de identidad, con
  controles negativos) y `tests/test_tracking_players.py` (47 tests). Gate: 111 tests en verde, ruff limpio.
- Los tests usan keypoints de tobillos exactos para medir el tracker sin el sesgo del bbox (T-007).
  Hay además tests solo con bbox y con ruido.
- Criterio cumplido (cifras reales):
  - 0 cambios de identidad en todos los escenarios sin ruido: 4 jugadores moviéndose (hasta 6,3 m/s),
    cruces entre compañeros (incluido por el mismo punto), 1 s sin detección de cada jugador,
    público fuera de pista y en el pasillo, y cambio de lado de ambas parejas, por lados opuestos
    o por el mismo pasillo rodeando el poste.
  - Error medio sin ruido: < 1e-6 m con tobillos exactos y 0,10 m con solo bbox (máx. 0,21 m, sesgo de T-007).
  - Cambio de lado: 0,13 s (T1) y 0,17 s (T2) respecto al instante real (criterio ±1 s). El tracker
    lo confirma tras `side_change_min_s` = 5 s.
- **Fallos del tracker encontrados por los tests y la revisión, y corregidos** en `tracking/players.py`:
  1. La extrapolación sin límite durante un hueco intercambiaba identidades cuando un jugador corría
     hacia su compañero y desaparecía (4/20 casos en el barrido).
  2. El público en el pasillo (dentro del margen de 1 m) heredaba la identidad de un jugador ausente (15/20).
  3. Un primer arreglo con coste normalizado por la puerta, y luego con 2·ln σ, rompía otros casos.
     El revisor lo detectó: un track recién visto robaba la detección de un jugador que reaparecía a su lado.
  - Solución final:
    - El coste es la -log verosimilitud con una covarianza física: ruido de proyección en ese punto,
      calculado con el jacobiano de la homografía (1 px ≈ 1,5 cm cerca y ≈ 12 cm en el fondo lejano),
      más `motion_sigma` = 2,5 m/s × tiempo sin ver al jugador.
    - Extrapolación limitada a 1 s.
    - Las detecciones fuera de las líneas, más allá de 2σ de ruido, solo continúan un track visto hace ≤ 0,2 s.
  - `meas_noise_px` = 4: suponer más ruido del real (2 px) resultó mucho más robusto que suponer el exacto.
    Sensibilidad medida en el barrido: con 1 px fallan hasta 18/20 casos.
- Barrido de robustez (`scripts/experiments/sweep_player_tracker.py`, 20 semillas × 0/1/2 px):
  0 errores salvo en el cruce ajustado (0,1–0,6 m) con oclusión y 2 px de ruido, con 5/20 casos.
  El tracker original fallaba ahí en 5/20 casos con 1 px y en 7/20 con 2 px. Para llegar a 0 hace falta apariencia → T-009.
- Con 2 px de ruido, el error medio de posición es 0,10 m sin suavizar (→ T-010).
- Nuevo en el backlog: T-009 (apariencia para desempatar cruces ajustados).
- Siguiente: T-003 (eventos de pelota) o T-007 (punto de apoyo sin sesgo).

## 2026-11-29 — T-003 Arreglar la clasificación de eventos de pelota y testearla

- **Enfoque nuevo (ADR-005).**
  - La cámara completa se recupera de la homografía del suelo (`CourtCalibration.camera()`, que
    necesita `image_size`): exacta con los puntos del simulador; con 2 px de ruido en los clics,
    focal < 2 % y centro < 0,16 m.
  - La trayectoria se explica como una cadena de arcos balísticos unidos por contactos con planos
    conocidos (suelo y 4 paredes) o contactos «libres» (golpes junto a un jugador).
  - Para instantes y planos fijos, el ajuste es lineal con restricciones lineales
    (`tracking/ball_events.py`).
  - La segmentación es una búsqueda con aceptación por coste global (RSS/σ² + BIC):
    selección hacia delante, inserción de contactos con horizonte limitado, barridos, fusión,
    poda, arranques múltiples con parada al encajar al nivel del ruido, y refinado continuo
    del instante.
  - No se publican alturas ni velocidades 3D.
- **Simulador.**
  - `simulate_ball` pasa a ser analítico por eventos: el Euler con subpasos daba 1–2 px de error
    sistemático cerca de la cámara.
  - Choques simultáneos en esquinas corregidos: antes la pelota salía de la pista.
  - Rozamiento opcional en los choques.
- **Evaluación** (`tests/ball_scenarios.py`): golpes realistas (de un jugador, pasan la red, botan
  en campo contrario, paredes, fin 0,3 s tras el 2º bote). Medición estricta: emparejamiento a ±4
  fotogramas, error temporal medido aparte y cualquier evento no emparejado cuenta como falso positivo.
- **Resultados reales** (1 px, 10 % de pérdidas), 4 semillas × 20 golpes:
  - botes 100 / 100 / 97,5 / 100 % (159/160);
  - posición del bote 1,5–2,2 cm de media (p90 ≤ 5 cm);
  - error temporal ≤ 0,3 fotogramas;
  - paredes 100 / 100 / 96 / 100 % (105/106);
  - 1 falso positivo de 265 eventos.
  - Antes: 45 % de botes, 48 % de paredes (5 de 45 en el fondo cercano) y 95 falsos positivos de 285.
- **La revisión encontró** varios problemas, ya corregidos:
  - varios golpes con huecos entre ellos daban 0 de 13 eventos (ahora la serie se parte en tramos);
  - el resultado estaba sobreajustado a la semilla del test;
  - la evaluación era optimista;
  - el fallo de las esquinas del simulador.
- **Limitaciones pendientes, medidas y llevadas a T-027:**
  - rozamiento real en el bote (κ=0,85 → 45 % de botes);
  - punto principal desplazado;
  - detecciones falsas moderadas.
- **Velocidad:** 4–7 s por golpe; el gate tarda 2 min 46 s → T-028.
- **Backlog:** T-024 queda cerrada por T-003; nuevas T-027 y T-028.
- **CLAUDE.md** dice que «la pelota en el aire no tiene 3D observable con una cámara». Con
  gravedad y planos conocidos sí es estimable *dentro del modelo*; se respeta no publicarlo
  (ADR-002/005). Conviene que un humano matice esa frase (el harness no edita CLAUDE.md).
- **Siguiente:** T-004 (CI), T-005 (formato `detections.jsonl`) y T-007.

## 2026-11-29 — T-004 CI en GitHub Actions

- Ya existía un `ci.yml` básico de la semilla (ruff + pytest con Python 3.12), en verde en todos los pushes.
- Mejoras:
  - matriz con Python 3.11 (la mínima de `pyproject.toml`) y 3.13 (la de desarrollo);
  - caché de pip, permisos de solo lectura y límite de 20 min;
  - un push nuevo cancela la ejecución anterior de la misma rama, salvo en `main`, donde cada
    commit del harness conserva su resultado;
  - fuera el paso de ffmpeg (sin uso hasta T-032);
  - ruff acotado a `>=0.17,<0.18`.
- Resultado real en GitHub: los jobs 3.11 y 3.13 pasan en ~1,5 min cada uno (ejecución 46272408766).
- Pendiente, sin bloquear: con PR abierto, cada push se ejecuta dos veces (push + pull_request);
  es aceptable para uso personal.
- Siguiente: T-005 (formato `detections.jsonl`).

## 2026-11-29 — T-005 Formato `detections.jsonl` versionado + lector/escritor

- `src/padel/detections_io.py`:
  - cabecera versionada en la 1.ª línea (`format`, `version`, `fps`, `image_size`, `meta` libre) y
    un fotograma por línea; `.gz` transparente;
  - escritor en streaming con vaciado periódico (en gzip, *sync flush*), para que un trabajo GPU
    interrumpido conserve lo procesado;
  - lector perezoso (`iter_detections`, *context manager*) y lector completo (`read_detections`).
- Validación:
  - versión mayor que la soportada → error; campos desconocidos se ignoran;
  - orden estricto de fotogramas al escribir y al leer;
  - errores de formato con número de línea, sin dejar ficheros abiertos;
  - `fps` NaN/inf o `image_size` no enteros → error.
- Truncado: con `allow_truncated` se descarta un final cortado (texto o gzip sin cerrar), avisando y
  marcando `stream.truncated`; una línea corrupta en medio es siempre error.
- Precisión:
  - coordenadas a 0,001 px;
  - confianzas sin redondear: había un caso real en el que 0,4996 → 0,5 cambiaba el punto de apoyo
    de un jugador; los float32 se escriben con su forma corta exacta;
  - embedding a 5 decimales.
- Tamaño medido (4 jugadores × 17 keypoints, float32 aleatorios): ~2,3 KB/fotograma en texto y
  ~1 KB en gzip, unos 160–380 MB por partido de 90 min. Recomendado `.jsonl.gz`.
- 30 tests. Incluyen ida y vuelta (texto y gzip), keypoints numpy float32 de YOLO, gzip cortado
  a mitad (recupera los 40 fotogramas vaciados de 50 escritos), cabeceras inválidas, `meta` no
  JSON (no deja fichero) y un gzip renombrado como texto.
- La revisión encontró 6 fallos reales (gzip truncado, keypoints numpy, truncado silencioso,
  fichero abierto con `meta` no JSON, excepciones crudas y fps NaN, tamaño con float32); todos
  corregidos con su test.
- Nuevo en el backlog: T-029 (lectura columnar a numpy: hoy 58 s y 1,9 GB por partido).
- Siguiente: T-007 (punto de apoyo sin sesgo) o T-008 (validar calibración).

## 2026-11-29 — T-007 Punto de apoyo de los jugadores sin sesgo de perspectiva

- **Simulador:**
  - `player_skeleton`/`player_keypoints` dan los 17 keypoints COCO de un esqueleto 3D simple,
    con los tobillos a 8 cm del suelo y confianza 0 fuera de la imagen;
  - `player_bbox` recorta el bbox a la imagen;
  - `make_frames(keypoints=True)`.
- **`tracking.players.ground_position`** (lo usa el tracker si la calibración tiene `image_size`):
  1. dos tobillos → su punto medio a la altura del tobillo, con homografía + centro óptico (no el
     rayo de la cámara recuperada: con el punto principal desplazado 20 px daba hasta 28 cm);
  2. un tobillo → su altura en la imagen + el eje vertical del jugador;
  3. sin tobillos → eje vertical (centro del bbox – punto de fuga) cortado con la base del bbox;
     bbox recortado a un lado o arriba → se reconstruye con una persona típica;
     recortado abajo (pies fuera) → `None`, se descarta.
- **Resultados reales en la pista entera** (rejilla de 3.321 puntos):

  | Caso | Tobillos | Solo bbox |
  |---|---|---|
  | Nominal | 0,0 cm | media 1,6 cm, máx. 3,7 cm (antes: 14,5 y 53 cm) |
  | Un solo tobillo | máx. 3,7 cm | — |
  | Punto principal desplazado (20, 15) px | máx. 0,4 cm | máx. 6 cm |
  | Cámara menos inclinada | — | 369 descartados con los pies fuera (antes: errores de 1,4 m de media, hasta 3,1 m); resto máx. 1,7 cm |
  | Cámara más inclinada | — | máx. 3,9 cm (antes 19,8) |

- **Tracker:** con posiciones exactas, un espectador a 10 cm de la línea ya no se distinguía de un
  jugador y heredaba la identidad de uno ausente a 7,5 m (3 de 20 casos del barrido). Arreglo:
  - prueba de verosimilitud frente a detecciones espurias, con densidad baja dentro de las líneas
    y alta en los pasillos;
  - barrido otra vez a 0 errores en todos los escenarios, salvo el conocido (cruce ajustado con
    2 px, 5/20 → T-009);
  - si la cámara no se puede recuperar (p. ej. cenital), el tracker avisa y usa el método antiguo.
- Los tests del tracker (T-002) usan ahora keypoints realistas y calibración con `image_size`; el
  test solo con bbox pasa de exigir 15 cm a 3 cm.
- **Limitaciones medidas, sin arreglar → T-038:**
  - cuerpo con profundidad (15 cm de media);
  - pala extendida (30 cm);
  - roll de 5° (7 cm);
  - cámara en esquina (19 cm);
  - altura real del tobillo (±3 cm → ~7 cm);
  - cuerpos de otro tamaño en las esquinas recortadas (19 cm).
- La revisión encontró 4 fallos reales (dependencia del punto principal, pies fuera de la imagen,
  constructor que fallaba, un solo tobillo sesgado); todos corregidos con tests.
- **Siguiente:** T-008 (validar calibración).

## 2026-11-29 — T-008 Validar la calibración

- **`CourtCalibration.from_points` lanza ValueError con un mensaje claro si:**
  - los puntos de pista elegidos no incluyen 4 sin 3 alineados (comprobado sobre las coordenadas
    exactas de pista, así que el ruido de los clics no lo engaña);
  - el sistema DLT tiene rango < 8 (exactamente degenerado);
  - la H resultante es casi singular (clics casi alineados en la imagen);
  - la sensibilidad sale NaN o infinita.
- **Avisa si:**
  - 1 px de ruido en los clics da > 10 cm de error medio en el suelo (Monte Carlo determinista,
    50 reajustes, ~9 ms; se guarda en `calib.json` como `ground_error_1px_m`);
  - el error de reproyección de los propios clics es > 15 cm (clic repetido o con el nombre
    cambiado: la revisión encontró uno de 2,26 m sin ningún aviso).
- **Sensibilidad medida con 1 px:**

  | Puntos | Error medio en el suelo |
  |---|---|
  | Los 12 | 2,5 cm |
  | Las 4 esquinas | 4,8 cm |
  | Solo la mitad cercana | 12–18 cm (avisa) |
  | Configuraciones degeneradas | metros o NaN (lanza error) |

- **Fuzz:** 1.905 calibraciones válidas aleatorias con 1 px de ruido, 0 rechazadas; 130 con aviso
  (puntos amontonados).
- La revisión encontró que la primera versión sólo detectaba la degeneración exacta (sin ruido)
  y que una sensibilidad NaN se saltaba el aviso; corregido, y los tests de degeneración se
  ejecutan ahora también con 0,3 y 1 px de ruido.
- **Siguiente:** T-009 (apariencia) o T-010 (suavizado de trayectorias).

## 2026-11-29 — T-028 Velocidad del detector de eventos de pelota (bloqueada: decisión humana)

- **Perfil inicial:** ~23.000 ajustes locales por golpe, casi todos en los barridos de refinado;
  cada ajuste cuesta ~0,3–0,5 ms (sobrecarga de Python, no álgebra: ni las ecuaciones normales
  ni otro resolvedor lo aceleran, medido).
- **Cambios:**
  - filtro de plausibilidad de planos: el rayo del píxel de la pelota debe cortar el plano
    dentro de sus límites, sin filtrar junto a huecos;
  - barridos que sólo revisitan contactos con vecindario cambiado, con rejilla ±1,5 fotogramas
    en pasos de 0,5;
  - salida temprana si la selección ya encaja al nivel del ruido sin contactos libres (con
    fusión y poda antes de salir);
  - una sola reponderación (mismo RSS);
  - `segment`/`track_ball(workers=)` reparte los tramos independientes (≈ puntos) entre
    procesos, con resultado idéntico al serie;
  - el test de aceptación evalúa sus 20 golpes en paralelo.
- **Resultados:**
  - 1,3–1,5 s de CPU por golpe (antes 4–7);
  - 0,48 s por golpe en tiempo de reloj con 4 procesos;
  - gate de 3 min a 56 s (con los tests nuevos de oclusión);
  - precisión igual que en T-003: 160/160 botes, 106/106 paredes, 1 falso positivo en 267.
- **La revisión encontró 2 fallos de las optimizaciones**, corregidos con tests:
  - la salida temprana dejaba pasar botes duplicados (3 falsos positivos);
  - el filtro descartaba contactos reales con una oclusión justo en el contacto (hasta 17 de
    403 con huecos de 7 fotogramas).
- **No se cumple el criterio tal como está escrito** (≤ 0,5 s de CPU por golpe): faltaría
  compilar el ajuste (numba) o rehacerlo en lote. Se deja en `[~]` a la espera de decidir si se
  acepta numba en el núcleo o si vale el criterio en tiempo de reloj con varios procesos.
- **Siguiente:** T-009 (apariencia de los jugadores) o T-010 (suavizado de trayectorias).

## 2026-11-29 — Arreglo de CI (PR #2): focal con cámara cenital dependiente de la plataforma

- La CI falló en Python 3.11 (`test_tracker_falls_back_when_camera_cannot_be_recovered`) y pasó en 3.13.
- Causa: en `camera_from_homography` (T-003, ADR-005), con una cámara cenital A y b quedan a nivel
  del redondeo (~1e-13 y ~1e-35). El signo de 1/f² salía al azar: en 3.11 «recuperaba» una focal de
  1,3·10¹¹ px en vez de lanzar `ValueError`.
- Arreglo: se rechaza como degenerada cuando ‖A‖ ≤ 1e-9 · (‖h1[:2]‖² + ‖h2[:2]‖²). Test nuevo
  determinista con ruido de ambos signos en la homografía cenital; fallaba sin el arreglo.
- Gate: 204 passed en 3.11 y 3.13; ruff limpio.

## 2026-11-29 — Entradas de la rama paralela `auto/dev` (copiadas al integrarla en `main`)

Las entradas siguientes se escribieron en `auto/dev`, en paralelo a las de arriba. Se copian tal cual.
Al leerlas, ten en cuenta la integración (siguiente entrada): su ADR-005 es hoy ADR-011, su T-006 se cerró
por la T-007 de `main`, y sus T-007/T-008 son hoy T-039/T-047. De sus T-001, T-002 y T-005 se quedó la
implementación de `main`.

### 2026-11-29 — T-001 Tests de `court.py` y `sim.py`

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

### 2026-11-29 — T-104 Fase 0: auditoría de repositorios, matriz, inventarios y protocolo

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

### 2026-11-29 — Volcado del backlog a Jira

- Proyecto Jira `SCRUM` («Padel analytics», https://gorkaruizaraujo.atlassian.net), vía conector Atlassian MCP.
- 7 épicas (SCRUM-5..11, una por fase) y 53 tareas (SCRUM-12..64) con criterio, etiquetas (`padel-human`,
  `padel-gpu`, `padel-data`, `padel-hold`) y 61 enlaces «Blocks» = las 61 dependencias del ROADMAP.
- Sprint 0 (id 2): T-104 (hecha) + las 12 tareas de la Fase 0 elegibles ya. T-104 y T-001 en «Finalizado».
- Correspondencia T-XXX ↔ SCRUM-NN en `docs/harness/jira_map.json` (para sincronizar sin duplicar).
  Generador determinista del plan: `scripts/harness/backlog_export.py`.
- Pendiente (humano): borrar SCRUM-1..4 (ejemplos); el conector no ofrece borrado de issues.
- Fuente de verdad: sigue siendo `docs/ROADMAP.md`; Jira es la vista del tablero.

### 2026-11-29 — T-006 Punto de apoyo sin sesgo de perspectiva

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

### 2026-11-29 — T-002 Tests del tracker de jugadores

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

### 2026-11-29 — T-005 Formato `detections.jsonl` versionado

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

### 2026-11-29 — T-130 `padel bench`: harness de evaluación común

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

## 2026-11-29 — Integración de la rama paralela `auto/dev` en `main` (sesión con humano)

- **Contexto:** `auto/dev` y la línea de `main` avanzaron a la vez desde la semilla, con planes distintos.
  Decisión humana: rescatar `auto/dev`. La base es `main`; de `auto/dev` se trae lo que no estaba duplicado.
- **Traído tal cual:** investigación de T-104 (`docs/research/`, `research/inventory/`, `scripts/research/`),
  `docs/architecture/`, `docs/benchmarks/`, `docs/harness/`, agentes `researcher`, `license-auditor` y
  `benchmark-analyst`, sincronización con Jira (`jira_sync.py`, `backlog_export.py`, `/sync-jira`,
  `jira_map.json`), etiqueta `#hold` en `backlog.py` y `next-task.md` con Jira.
- **`padel bench` (T-130) portado** al formato de `main` (`padel.detections_io`): `track_id` opcional por
  jugador (sólo se escribe si existe; ficheros sin él no cambian), rallies en `meta.rallies`, cabecera
  siempre con fps e `image_size`. Tests nuevos de `track_id` (ida y vuelta y validación).
- **Descartado (duplicado):** las T-001, T-002 y T-005 de `auto/dev` y su T-006 (`padel.camera`); se quedan
  las de `main`. Sus entradas del diario se conservan arriba.
- **Choques de numeración resueltos:**
  - ADR-005 sigue siendo el modelo balístico (lo cita el código); la base tecnológica de `auto/dev` pasa a ADR-011.
  - T-006 de `auto/dev` se cierra por la T-007 de `main`; sus T-007 y T-008 pasan a T-039 y T-047.
  - La T-006 de `main` (licencias) pasa a T-153.
- **Backlog:** estructura de `auto/dev` (Fase 0 primero, `#hold` para funcionalidades) con los estados y las
  tareas de `main` (T-024 a T-029, T-036 a T-038). T-028 deja de estar bloqueada: el humano acepta `numba`.
  `docs/ARCHITECTURE.md` pasa a `docs/architecture/` (ADR-005 de `main` incluido en `DECISIONS.md`).
- **Jira (SCRUM):** `/sync-jira` con 33 acciones (12 tareas nuevas, 16 enlaces «Blocks», 5 transiciones a
  Finalizado), 0 huérfanas. Pendiente fuera del plan: los títulos de SCRUM-65 y SCRUM-66 dicen T-007/T-008
  (hoy T-039/T-047) y el de SCRUM-41 dice ADR-005 (hoy ADR-011).
- **CLAUDE.md** no se toca (lo edita el humano): sigue citando `docs/ARCHITECTURE.md` y le faltan las
  reglas de investigación de `auto/dev`, la decisión de `numba` y el matiz sobre la pelota en 3D.
- **Siguiente:** T-103 por orden del backlog (`backlog.py next`).

## 2026-11-29 — T-028 Velocidad del detector de eventos de pelota

- **Decisión humana:** se acepta `numba` en el núcleo (ADR-012).
- **Cambios:**
  - `tracking/_chain_kernel.py`: el ajuste de la cadena de arcos compilado con numba. Base del núcleo
    de las restricciones por SVD y mínimos cuadrados por QR (con vuelta a `lstsq` si R pierde rango).
    `_fit_chain_numpy` se conserva como referencia.
  - En la búsqueda: `cam.P` calculada una vez, plausibilidad cacheada por instante exacto, cortes en
    lugar de máscaras (`tv` está ordenado) y norma sin `np.linalg.norm`.
  - Un fallo encontrado al comparar con numpy: sin anclajes, numpy acota TODAS las profundidades a ≥ 1
    si alguna es ≤ 0,1; la primera versión compilada sólo acotaba esas. Corregido y cubierto por el test.
- **Resultados** (`scripts/experiments/ball_events_cpu.py`, CPU en un núcleo, 4 semillas × 20 golpes):
  - un ajuste: ~0,35 ms → ~0,04 ms;
  - por golpe: 1,5–2,8 s → 0,33 s de media (semillas 0/2/5/7: 0,28 / 0,32 / 0,28 / 0,44 s; una
    ejecución con carga en paralelo dio 0,58 s en la 7);
  - gate: 242 tests en 42 s (3.13) y 54 s (3.11).
- **Mismo resultado:** test nuevo de equivalencia con numpy (≈ 500 ajustes aleatorios, con y sin
  anclajes y con contactos casi simultáneos): rss a 1e-8 relativo, puntos y velocidades a 1e-7.
  `ball_events_eval.py`: mismos recuentos en las 4 semillas; en la 7 una decisión ajustada cae del otro
  lado por redondeo (error medio del bote 4,2 → 3,7 cm, error temporal máximo 1,51 → 0,78 fotogramas).
- **Hallado:** con las semillas 5 y 7 (no eran las del barrido de T-003) la 7 no cumple el criterio de
  T-003 (botes 92,5 %, paredes 83 %), igual antes y después de este cambio → nueva T-181.
- **Siguiente:** T-103 por orden del backlog (necesita acceso a `cloud.ilabt.imec.be`, hoy denegado en
  la sesión) o T-105.

## 2026-11-29 — T-103 Verificar el dataset de Decorte et al. 2024

- **Acceso:** el humano permitió `cloud.ilabt.imec.be` en la sesión. La carpeta compartida (Nextcloud) se
  listó por WebDAV público; sólo se descargaron los metadatos y un vídeo de 3 MB, no los 2,24 GB.
- **Contenido medido** [E]:
  - 99 rallies MP4 de resúmenes de highlights de 11 torneos de 2023 (Vigo 17 … Valencia 4); 55,5 min de
    rally (mediana 31,4 s), 2,24 GB.
  - H.264 1920×1080 a 25 fps con audio AAC mono 48 kHz; marcador tapado.
  - Plano general de la retransmisión, fijo dentro de cada torneo y distinto entre torneos.
  - `metadata/`: 2377 ventanas de golpe (las 99 rallies tienen golpes), ~320 golpes con jugador
    (t1p1…t2p2) e inicio/fin de cada rally en el vídeo original. **No hay pelota ni botes.**
- **Licencia** [C]: ninguna declarada en el README del enlace, en `robbedec/datasets` (sin `LICENSE`,
  commit d580b18) ni en el paper («Thanks to the cooperation of Play Sports, we are able to publicly release…»).
  Propuesta de uso (investigación sin redistribuir; modelos `research_only`; nada en el producto sin permiso),
  a decidir en T-153.
- **Discrepancia:** el paper anuncia 5 h 28 min con 2 partidos completos; el enlace sólo tiene los rallies →
  nueva T-107 (#human: pedirlos a los autores con un permiso por escrito).
- **Documentos:** `research/inventory/datasets.json` (entrada completa con hashes de los metadatos),
  `DATASET_INVENTORY.md`, `CAPABILITY_MATRIX.md`, `RESEARCH_FINDINGS.md` (Q4 respondida) y `REPOSITORY_AUDIT.md`.
- **Siguiente:** T-105 (lectura a fondo de RF-DETR, roboflow/trackers y WASB-SBDT).

## 2026-11-29 — T-105 Lectura a fondo de RF-DETR, roboflow/trackers y WASB-SBDT

- **Cómo:** tres agentes `researcher` en paralelo, sólo lectura (clones fuera del repo, sin ejecutar código ni
  cargar pesos). Afirmaciones clave revisadas a mano en los clones. Resultado en `MODEL_COMPARISON.md`
  («Lectura a fondo») con [C]/[A] y commits: RF-DETR `2d89f9c` / 1.12.1 `f29e2a8`, trackers `642d6bf`, reid
  `47dec86`, WASB `923462c`.
- **RF-DETR:** exportación ONNX (opset 17) y TensorRT sin operadores propios; entrada fija múltiplo de 32 (S 512,
  M 576), no cuadrada admitida; sin cifras de VRAM (hay que medir); pesos Apache-2.0 sólo según el README; el
  paquete `rfdetr_plus` (PML) se usa solo si está instalado; activa TF32 en todo el proceso al importarse.
- **roboflow/trackers:** 6 algoritmos (sin DeepSORT), Beta; sin forma de fijar 4 identidades; su ByteTrack no es
  el original; Re-ID por defecto con pesos MOT17 (NC) y vuelta a pickle si falla la carga segura; evaluación
  propia útil como segunda referencia para T-136; los benchmarks «Tuned» publicados eligen con el test.
- **WASB-SBDT:** código MIT salvo `unet2d*.py` (GPL-3.0); pesos sin licencia en Google Drive y entrenados con
  vídeo de terceros; 3 fotogramas a 288×512 (la pelota de 1080p queda en 1,6–3,2 px); el tracker del código no
  usa la predicción del paper; entrenamiento no publicado; checkpoint elegido con los clips de evaluación.
- **Backlog:** recomendaciones añadidas a T-132 (B-02), T-134 (B-01), T-135 (B-04) y T-140 (B-03);
  `LICENSE_AUDIT.md` actualizado (WASB, rfdetr, trackers y reid).
- **No verificado:** propiedades de los pesos de WASB en Drive (dominio inaccesible desde la sesión), VRAM real de
  RF-DETR S/M y paridad de `trackers.eval` con TrackEval.
- **Siguiente:** T-110 (calibración automática por líneas, sólo lectura).

## 2026-11-29 — T-110 Revisar la calibración automática por líneas (yashsakhuja)

- **Qué:** lectura de `src/court_detector.py` @ `d6b41fa` sin ejecutarlo; el repositorio no tiene licencia, así
  que no se copia nada. Nota completa en `REPOSITORY_AUDIT.md`.
- **Hallazgos** [C]: tres estrategias de un solo fotograma (segmentación por color HSV fijo, Hough global con
  las rectas más extremas y mayor cuadrilátero de bordes) que sólo usan las 4 esquinas exteriores; último
  recurso con un rectángulo rotado (sin perspectiva); validación limitada a una relación de aspecto.
- **Valoración:** poco viable con nuestra cámara fija: las esquinas cercanas suelen quedar fuera de la imagen,
  Hough se va a los cristales, la malla o la red, y una homografía errónea pero plausible pasa la validación.
  Con cámara fija basta calibrar una vez a mano (T-008, T-034).
- **Nuevo:** T-111 (`#hold`): refinado de la calibración por el modelo de líneas de la pista y aviso si la cámara
  se mueve, con criterio medible en `padel.sim`.
- **Siguiente:** T-121 (especificación de etiquetado en CVAT).

## 2026-11-29 — T-190…T-196 Metodología de equipo (portada de team-harness)

- **Qué:** a petición del usuario, el harness pasa de "una sesión hace la tarea entera" a un **equipo con
  roles** al estilo de team-harness (Nuria Romero, v0.18.0): se ha portado la forma de trabajar, no el código
  (su repo es `UNLICENSED`); todo reimplementado en Python y adaptado al dominio. Decisiones del usuario:
  portar la metodología, `ROADMAP.md` como fuente de verdad (no Jira) y **merge automático con gates**.
- **Roles:** `product-owner`, `tech-lead`, `developer`, `adversarial-reviewer`, `qa-engineer`, `pr-reviewer`,
  `infra-engineer`, con `/sprint` como orquestador y tabla de decisión. Especialistas por rutas en
  `.claude/harness.json`. `reviewer` y `/next-task` sustituidos.
- **Scripts (lo mecánico):** `snapshot.py` (foto + fila sugerida), `ship_pr.py` (gate antes de cada push: cierra el
  hueco de que un commit con el gate en rojo llegara a GitHub), `merge_pr.py` (12 gates, merge del SHA exacto),
  `post_pr_comment.py` y `pr_labels.py` (marcadores y etiquetas), `verify_task.py` (rama, commits `T-XXX:`,
  diseño, ROADMAP, PROGRESS sólo crece, ningún test borrado ni skip nuevo, guardas intactas), `sprint_lock.py`,
  `doctor.py`. `dev_loop.sh` hace un `/sprint next` por sesión y guarda restos en un stash en vez de borrarlos.
- **Métricas reales:** gate en verde (`pytest -m "not gpu and not e2e"` y `ruff check src tests scripts/harness`);
  `tests/test_harness_team.py` con 104 casos (gates, marcadores, tabla, `verify_task` sobre un repo git real,
  bloqueo, guard). `doctor.py --offline`: sin FAIL; ha encontrado la ruta rota `docs/ARCHITECTURE.md` de
  `CLAUDE.md` (corregida).
- **No probado contra GitHub:** `ship_pr.py`, `merge_pr.py`, `post_pr_comment.py`, `pr_labels.py` y el modo en
  línea de `snapshot.py`/`doctor.py` necesitan `gh` autenticado, que esta sesión en la nube no tiene. Su lógica
  de decisión sí está testeada con hechos sintéticos.
- **Guardas (#human):** el guard actual deja pasar `git -C . push` y `git -c … push --force` (comprobado). El
  guard reforzado y las reglas de permisos están en `scripts/harness/proposed/`; los aplica una persona (T-197).
- **Siguiente:** T-197 (aplicar guardas) y T-198 (primer sprint atendido, paso a paso).

## 2026-11-29 — T-197 Guardas aplicadas

- **Qué:** el usuario ejecutó `scripts/harness/apply_guard_update.sh` fuera de Claude Code y subió `c3e5fde`
  (`.claude/settings.json` y `scripts/harness/hooks/guard_bash.py`, idéntico a la versión propuesta).
- **Comprobado contra el hook instalado:** bloquea `git -C . push origin main`, `git -c a.b=1 push --force` y
  `gh pr merge` con y sin `HARNESS_ALLOW_PUSH`; `git push -u origin claude/x` sólo pasa con
  `HARNESS_ALLOW_PUSH=1`; `ship_pr.py` y `git status` pasan. `doctor.py --offline`: sin FAIL.
- **Observado:** el guard analiza el texto de la orden y falla cerrado, así que también bloquea órdenes
  inofensivas que sólo mencionan lo prohibido (un heredoc que cita `gh pr merge`, o leer `.claude/settings.json`
  con `python3 -c`). Es el comportamiento buscado; para escribir texto así se usan las herramientas de edición.
- **Siguiente:** T-198 (primer sprint atendido con `gh` autenticado).

## 2026-11-29 — T-196 `dev_loop.sh` en macOS (corrección)

- **Fallo real** en el primer arranque en el Mac del usuario: (1) `rc=127` porque macOS no trae `timeout` de GNU,
  así que `claude` no llegó a ejecutarse; (2) al fallar, `save_leftovers` intentó guardar en el stash también
  los ficheros sin seguimiento del usuario (un clon de `team-harness/` dentro del repo); (3) bash 3.2 leyó
  `$name«` como otra variable (`unbound variable`).
- **Arreglo:** `run_with_timeout` usa `timeout`, `gtimeout` o un respaldo en perl (INT al vencer, KILL 10 s
  después, sale con 124); `save_leftovers` sólo guarda cambios rastreados y nunca toca ficheros sin
  seguimiento; `${name}` con llaves.
- **Tests:** `tests/test_harness_dev_loop.py` (código de salida y plazo del respaldo en perl, stash sólo de lo
  rastreado con un repo anidado presente, ninguna `$var` pegada a un carácter no ASCII en `scripts/**/*.sh`).
  Gate en verde.

## 2026-11-29 — T-151 Gate de licencias (`pip-licenses` + reglas de LICENSE_AUDIT)

- **Hecho:** `scripts/harness/license_gate.py` (CLI sin red: `--input`, `--graph`, `--policy`, `--json`),
  `research/inventory/license_exceptions.json` (sin excepciones; `ultralytics` pendiente de ADR-006/T-153),
  `pip-licenses>=5,<6` sólo en el extra `dev`, sección «Gate automático» en `LICENSE_AUDIT.md`. El punto
  «Licencias» de INVARIANTS ya citaba el gate (commit de diseño).
- **Tests:** `tests/test_license_gate.py`, 29 tests (SC1–SC7, SC9 y casos límite: texto largo con clasificador,
  `License-Expression`, normalización PEP 503, dependencia no instalada → 2, `padel-analytics` excluido, salida
  JSON). Gate: 377 passed, `ruff check` limpio.
- **SC8 real** (`.venv` local, Python con `pip install -e ".[dev]"`), código 0. Producción listada: llvmlite 0.50.0
  (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception), numba 0.68.1 (BSD License), numpy 2.5.5 (BSD-3-Clause AND
  0BSD AND MIT AND Zlib AND CC0-1.0), scipy 1.18.1 (BSD License); todas con fuente `pip-licenses`, ninguna
  `UNKNOWN`. Extras gpu/mlops no instalados (`no instalado`); `AVISO ultralytics … pendiente de ADR-006 (T-153)`.
- **Desviaciones/avisos:** (1) la consulta a `license-auditor` no se pudo lanzar como subagente; revisé yo con los
  metadatos instalados: pip-licenses 5.5.5 MIT, prettytable 3.19.0 BSD-3-Clause, wcwidth 0.9.5 «MIT License»;
  conviene que el auditor lo confirme en el PR. (2) SC8 sólo se probó con un Python (el del `.venv` local); 3.11 y
  3.13 quedan para el CI. (3) El test `test_real_environment_passes_and_lists_production` exige `pip-licenses`
  instalado (se salta si falta) y que el cierre incluya numpy/scipy/numba/llvmlite. (4) Los metadatos del
  `padel-analytics` editable instalado son anteriores al cambio de `pyproject`, así que `pip-licenses` aún no sale
  como extra:dev en esa salida; se refresca con `pip install -e ".[dev]"`.
- **Siguiente:** conectar el gate al workflow de CI (tarea de infra, fuera de T-151); T-153 (ADR-006) para
  Ultralytics.

- **T-151, ronda de revisión adversarial (2026-11-29):** corregidos H1 (expresiones mal formadas dan `unrecognized`, ya
  no `permissive`) y H2 (tipos inválidos en entrada/grafo/política y requisitos inválidos salen con código 2 sin
  traza), más M2 (duplicados PEP 503: gana la licencia peor), M3 (`/` y `;` como AND; la coma no separa), M4
  (decisiones en el diseño, con tests) y L4 (comentario de ruff en su línea de `pyproject.toml`).
- **T-151, ronda de revisión de PR (2026-11-29):** corregidos dos falsos negativos del clasificador: «Non Commercial»
  con espacio ahora da `nc` (`non[-\s]?commercial`) y un GPL junto a LGPL en el mismo término (`LGPL-3.0, GPL-3.0`)
  da `gpl` (LGPL sola sigue `permissive`), con casos nuevos en `test_sc6_classification`. `LICENSE_AUDIT.md` anota
  que el cierre usa los marcadores del entorno actual. **Cifras finales reales:** `tests/test_license_gate.py` 54
  tests (corrige las cifras de arriba, «29 tests» y «377 passed», que eran provisionales); gate completo 402 passed,
  `ruff check` limpio. La desviación (1) queda resuelta: el `license-auditor` sí se ejecutó sobre T-151.

- **T-151, segunda ronda de revisión de PR (2026-11-29):** el clasificador marca `nc` los términos con `Commons Clause`,
  `SSPL`, `Server Side Public`, `BUSL`, `Business Source` o `Elastic License` (antes «Apache-2.0 with Commons Clause» y
  «MIT + Commons Clause» pasaban como `permissive`), y `_TOKEN` ya no corta `-OR-`/`-AND-` dentro de un identificador
  SPDX (`GPL-3.0-OR-LATER` da `gpl`). Nueve casos nuevos en `test_sc6_classification`. **Cifras finales reales:**
  `tests/test_license_gate.py` 63 tests; gate completo 411 passed, `ruff check` limpio.
- **T-151, tercera ronda (2026-11-29):** los marcadores de restricción comercial aceptan guion o espacio
  (`Commons-Clause-1.0`, `Elastic-License-2.0` dan `nc`); 2 casos nuevos en `test_sc6_classification`.
  **Cifras finales reales:** `tests/test_license_gate.py` 65 tests; gate completo 413 passed, `ruff check` limpio.

## 2026-11-29 — T-199 Tests de `stop_gate.sh` y `dev_loop.sh` con un `claude` simulado

- **Hecho:** `tests/fakes/fake_claude.py` (`claude` guionizado, stdlib, reutilizable por T-170), `tests/harness_fakes.py`
  (`fake_bin`, `harness_env`, `init_repo`, `run_dev_loop`; entorno construido desde cero, `gh` simulado que falla),
  `tests/test_harness_stop_gate.py` (SG1-SG5, hook ejecutado en su sitio) y DL1-DL7 en
  `tests/test_harness_dev_loop.py` (DL8: argv de `claude` y `gh.log` vacío se comprueban en cada DL).
- **Métricas reales:** 12 tests nuevos; 360 passed en el gate rápido, 23,2 s (umbral 90 s); cada ejecución de
  `dev_loop.sh` ≈ 0,3-0,6 s. `ruff check` limpio.
- **Problemas:** ninguno en los hooks (no se tocan). El argv real lleva `/sprint next ` con espacio final; los tests
  comprueban por prefijo.
- **Siguiente:** T-170 (reutiliza el `claude` simulado).


## 2026-11-29 — T-199 ronda de revisión
- DL6 ahora usa reinicio a +3000 s y acepta 3030..3061 s (tolera 30 s de retraso del runner, detecta un sleep sin el +60);
  docstring del módulo actualizado; `harness_env` fija `GIT_CONFIG_NOSYSTEM=1`.

## 2026-11-29 — T-170 Registro de consumo del harness y presupuesto semanal de turnos

- **Hecho:** `scripts/harness/ledger.py` (`append`, `turns`, `parse_result`, `append_row`, `turns_since`);
  `dev_loop.sh` añade una fila por paso (también `limit`), comprueba `WEEKLY_TURN_BUDGET` antes de invocar a
  `claude` (falla cerrado si no puede leer el ledger; entero positivo o `die`) y sale con código 3 al agotarlo;
  `fake_claude.py` admite `omit` y `usage` parcial; `run_dev_loop` copia `ledger.py` y siembra el ledger.
  Docs: `HARNESS_DESIGN.md`, `METHODOLOGY.md`.
- **Tests:** LG1-LG4 (`tests/test_harness_ledger.py`) y LD1-LD8 (`tests/test_harness_dev_loop.py`).
- **Métricas reales (macOS, bash 3.2.57, rama perl del timeout):** gate rápido completo 28,4 s (umbral 90 s),
  sin fallos; `tests/test_harness_dev_loop.py` completo (18 tests) en verde, 10,1 s. `ruff check` limpio.
  RG en Linux (CI): no medido aquí, lo ejecutará el CI del PR.
- **Problemas:** ninguno. Un paso sin `result` (timeout) no aporta turnos al presupuesto (documentado).
- **Siguiente:** T-151 / T-150.

## 2026-11-30 — T-196 / T-170 Varios eventos `result` en un paso (corrección)

- **Fallo real** en la primera noche desatendida: en el paso 29 (`/dev T-150`) el orquestador dejó la revisión
  adversarial y la de licencias en segundo plano. `claude -p` se reanudó al volver cada subagente y emitió
  cuatro eventos `result` (17, 1, 0 y 3 turnos); el `RESULT: 21 dev T-150 — ok` iba en el tercero.
  `dev_loop.sh` sólo miraba el primero y contó el paso como fallo (1/2): dos seguidos habrían parado el bucle
  sin motivo. Además, `ledger.py` sólo contaba los turnos del último evento (3 de 21).
- **Arreglo:** `summary_line` busca la última línea `RESULT:` en todos los eventos y suma turnos y duración;
  `ledger.parse_result` suma las cifras de todos los eventos (LG1 actualizado: el diseño de T-170 decía "el
  último", y se corrige en `docs/designs/T-170.md`). `/sprint`, `/dev` y `/pr-review` piden lanzar los
  subagentes en primer plano para que un paso no termine esperando.
- **Tests:** `fake_claude.py` admite eventos `result` extra (`before`/`after`); DL8 reproduce el caso real
  (sin falso fallo, 21 turnos y 378 000 ms en el ledger) y DL9 comprueba que sin `RESULT` en ningún evento sigue
  siendo fallo. Gate en verde.

## 2026-11-29 — T-150 Ficha de modelo + bloqueo de modelos `research_only`

- **Qué:** `src/padel/model_card.py` (sólo stdlib): ficha `<pesos>.card.json`, `load_weights` (producción por defecto,
  falla cerrado; modo `research` con `ModelCardWarning`), causas `research_only`, `missing_card`, `sha_mismatch`,
  `dataset_license` (lista de permitidas), `invalid_card`. Los bytes se leen una vez y se hashean (sin TOCTOU).
  Docs: `ARCHITECTURE.md` (Modelos y `padel.detection`), enlace a ADR-013 en `LICENSE_AUDIT.md`.
- **Tests:** `tests/test_model_card.py` cubre SC1–SC10 (37 tests, pesos ficticios) y el núcleo ligero en subproceso.
- **Métricas reales:** gate completo `pytest -m "not gpu and not e2e"` en verde (437 previos + 37 nuevos); `ruff check` limpio.
- **Revisión:** `version` se compara exacta (`1.0` y `true` rechazados) y las licencias no ASCII (`mıt`, `ſ`) nunca se normalizan a una permitida.
- **Problemas / riesgos abiertos:** sin adaptadores todavía (la regla sólo protege cuando B-01/ADR-006 los hagan cargar por `load_weights`); un modelo afinado desde pesos AGPL o sin licencia pasa como `production`; la ficha no tiene ancla de confianza; `.pt`/pickle no se rechazan por extensión; `ALLOWED_LICENSES` no está documentada.
- **Siguiente:** T-200 (`base_weights`), T-201 (ancla de confianza), T-202 (extensiones inseguras), T-203 (fuente única de licencias); adaptadores de `Detector` usando `load_weights`; revisar `LicenseRef-padel-own` antes del SaaS.

## 2026-11-30 — Sprint 1 cerrado

- **Objetivo:** harness fiable y medido (tests del hook Stop y de `dev_loop.sh` con `claude` simulado, registro de
  consumo y presupuesto semanal) y cumplimiento automático antes de los modelos (gate de licencias de
  dependencias y fichas de modelo que bloquean pesos `research_only` en producción).
- **Hecho (4/4, todas mergeadas en `main`):**
  - T-199 (PR #10): 12 tests nuevos (SG1-SG5, DL1-DL7); gate rápido 23,2 s (umbral 90 s).
  - T-151 (PR #11): `license_gate.py`, 65 tests propios tras tres rondas de revisión de PR; gate 413 passed;
    SC8 real con código 0 (numpy, scipy, numba, llvmlite sin `UNKNOWN`).
  - T-170 (PR #12): `ledger.py` y `WEEKLY_TURN_BUDGET` (código 3); gate 28,4 s (umbral 90 s); RG en Linux sólo
    medido por el CI. Corrección posterior en PR #14 (T-196): un paso con varios eventos `result` ya no cuenta
    como fallo y el ledger suma todos los turnos (caso real de la primera noche: 21 turnos, antes 3).
  - T-150 (PR #13): `padel.model_card.load_weights`, 37 tests (SC1-SC10); gate 437 + 37 en verde.
- **No hecho:** nada del alcance. Fuera de él quedan abiertos los riesgos de T-150 (pesos base sin licencia,
  formatos pickle, lista de licencias sin documentar, ficha sin ancla de confianza) y el gate de licencias, que
  no corre en el CI (T-151 «Siguiente»).
- **Lecciones:** la revisión de PR encontró falsos negativos reales del clasificador de licencias (tres rondas en
  T-151); el fallo de varios `result` sólo apareció en ejecución desatendida real.
- **Backlog:** criterios medibles para T-200, T-202, T-203 y T-032. Falta dar de alta una tarea nueva «gate de
  licencias en el CI» (deps: T-151): no se añade en este PR porque exige su clave de Jira (`jira_map.json`) y el
  conector no estaba disponible; queda para la próxima sincronización.
- **Sprint 2 (2026-11-30 → 2026-12-07):** «Listos para el primer modelo»: T-203, T-202, T-200 (en este orden:
  las tres tocan `model_card.py` y deben ir en serie) y T-032 (lector de vídeo).
  Fuera por ser del usuario: T-201 (ancla de confianza, `#human`), T-153 (ADR-006), T-160/T-162 (GPU propia).

## 2026-11-30 — T-203 Documentar `ALLOWED_LICENSES` con una única fuente comprobada por test

- **Hecho:** sección «Licencias permitidas para datasets y pesos (T-203)» en `docs/research/LICENSE_AUDIT.md`
  (lista entre marcadores `allowed-licenses`, significado de `LicenseRef-padel-own`, qué se rechaza) y comentario
  en la constante. La fuente de verdad sigue siendo `padel.model_card.ALLOWED_LICENSES`; sin cambio de valores
  ni de lógica. Test nuevo `tests/test_license_audit_sync.py` (15 tests): sincronía, quitar cada una de las 7
  viñetas (diferencia exacta de 1), viñeta extra `CC-BY-NC-4.0`, extractor que falla sin marcadores/duplicados/
  viñeta sin comillas, duplicado en otra grafía.
- **Métricas:** gate 497 passed (26,4 s); ruff limpio. Mutación manual SC7 (quitar `CC0-1.0` de la constante):
  el test nuevo falla; restaurado, verde.
- **Problemas:** ninguno. La cita «(T-200)» para pesos base se mantiene (T-200 aún no fusionada).
- **Siguiente:** T-202 y T-200 (mismo `model_card.py`, en serie); T-202 puede copiar el patrón de marcadores.

## 2026-11-30 — T-202 Formatos seguros en `load_weights`

- **Hecho:** `padel.model_card.SAFE_WEIGHT_SUFFIXES = {.onnx, .safetensors}`, causa nueva `unsafe_format` (al final de
  `REASONS`) y `_suffix_is_safe` (último sufijo, sin mayúsculas, falla cerrado ante no-ASCII). En producción se
  rechaza antes de tocar el fichero (ni `read_bytes` ni `exists`); en investigación se acumula la primera y hay un
  solo `ModelCardWarning`. `LICENSE_AUDIT.md` («Formatos seguros») cita la lista entre marcadores y un test la
  compara con la constante (con casos de sensibilidad al quitar/añadir).
- **Métricas:** `tests/test_safe_formats.py` 30 tests (SC1-SC6, SC8); `tests/test_model_card.py` verde (SC7 con la
  nueva causa); gate completo 513 passed (26,4 s); ruff limpio.
- **Problemas:** ninguno. No aplica `padel.sim` (comprobación de cumplimiento sobre ficheros).
- **Siguiente:** T-200 (añade `base_weights_license` al final de `REASONS`; conflicto trivial de una línea).

## 2026-11-30 — T-200 Ficha de modelo: pesos base (`base_weights`) y su licencia

- **Hecho:** `BaseWeights(name, sha256, license)` y campo opcional `ModelCard.base_weights` (último, por defecto
  `()`); `read_card` valida la lista (ausente o `[]` = desde cero; `null`/no lista/elemento mal formado/SHA mal
  formado = `invalid_card`); causa nueva `base_weights_license` (al final de `REASONS`) en `check` con la misma
  `ALLOWED_LICENSES` y normalización que datasets. `load_weights` sin cambios. Fila «Modelos» de ARCHITECTURE.md
  y ADR-013 (ampliación ya escrita en el diseño).
- **Métricas:** `tests/test_base_weights.py` (SC1–SC9, parametrizados) + rama en `_case` para SC10; gate 528
  passed (26,5 s); ruff limpio. Tests rojos antes del cambio, verdes después.
- **Problemas:** ninguno. Riesgo aceptado: ausencia del campo = «desde cero» (hacerlo obligatorio exigiría
  esquema v2, decisión del PO).
- **Siguiente:** T-202 (`unsafe_format` al final de `REASONS`; conflicto trivial de una línea con esta tarea).

## 2026-11-30 — T-032 `video.py`: lector FFmpeg por subprocess (fichero y RTSP)

- **Hecho:** `src/padel/video.py` (`probe`, `VideoReader`, `Frame`, `VideoInfo`, `VideoError`; stdlib + numpy).
  fps exacto como `Fraction` vía ffprobe (fallback a `avg_frame_rate` si `r_frame_rate` es 0/0 o >240), decodificación
  rawvideo `rgb24`/`bgr24` con stderr a temporal, cierre sin huérfanos, RTSP con `-rtsp_transport tcp -timeout`
  (probado con dobles `tests/fakes/fake_ffmpeg.py`/`fake_ffprobe.py`), esquemas distintos de rtsp(s) rechazados.
  CI instala ffmpeg si falta; fila `padel.video` en ARCHITECTURE.
- **Métricas:** `tests/test_video.py` 16 tests (SC1-SC9 + pixel_format inválido + esquema + truncado parametrizado con/sin +faststart + test_doble_iter_error) en ~2 s. A: 75 fotogramas,
  B (30000/1001): 90. En SC3, d(k) = 0,0 en los 8 casos (k = 0, 1, 37, N-1) y los vecinos k±1 dan 0,39-0,49, así que el
  mínimo único discrimina el desfase. Gate: 575 passed (28,3 s), ruff limpio.
- **Problemas:** ninguno. Sin test de vídeo rotado ni VFR (fuera de criterio).
- **Siguiente:** T-033 (CLI detect) y T-034 (calibración) consumen `VideoReader`.
