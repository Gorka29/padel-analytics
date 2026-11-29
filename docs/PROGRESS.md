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
