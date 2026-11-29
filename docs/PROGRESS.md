# Diario de progreso

Cada iteración del harness añade una entrada al final (no reescribir las anteriores).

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
