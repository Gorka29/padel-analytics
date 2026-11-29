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
