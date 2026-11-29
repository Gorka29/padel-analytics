# Diario de progreso

Cada iteración del harness añade una entrada al final (no reescribir las anteriores).

## 2026-11-28 — Semilla inicial (humano + Claude)

- Código semilla: `types.py`, `court.py` (homografía DLT normalizada), `sim.py`,
  `tracking/players.py`, `tracking/ball.py`. Todavía sin tests: ver T-001 a T-003.
- Prueba manual de la pelota: el 1er bote se detecta bien (error < 1 cm); el 2º bote sale
  como `other` y la pared del fondo llega 50 ms tarde → T-003.
- Harness montado: `CLAUDE.md`, backlog, comandos, subagentes, hooks y scripts.

## 2026-11-29 — T-001 Tests de `court.py` y `sim.py`

- Nuevos `tests/test_court.py` y `tests/test_sim.py` (71 tests nuevos; gate: 73 passed, ruff ok).
- Criterio cumplido con números reales: error de reproyección con los 12 puntos de
  `Camera.default()` < 1e-6 m (es ~1e-13); ida y vuelta pista→imagen→pista y
  imagen→pista→imagen con 200/100 puntos aleatorios < 1e-6; la homografía coincide con la
  proyección pinhole en el suelo < 1e-6 px. Casos límite de `zone_of` (4 m y 7 m incluidos
  en la zona interior), `side_of` (y=10 es `far`), `wall_distance` (empates, esquina,
  fuera de pista) e `in_court`. ValueError con <4 puntos, formas distintas y nombres
  desconocidos. Carga de `calib.json` en ambos formatos (H y `image_points`).
- Simulador: parábola sin contactos (error < 2 cm), primer bote en tiempo/lugar analíticos
  (±10 ms / ±5 cm), razón entre intervalos de botes = restitución, rebote en las 4 paredes,
  determinismo, ruido (σ medida ≈ 2 px) y tasa de pérdidas de `make_frames`.
- Hallazgos (no arreglados aquí, añadidos al backlog):
  - T-006: `Camera.default()` deja fuera del fotograma las esquinas del fondo cercano
    (v≈885 px en una imagen de 720).
  - T-007: el punto de apoyo desde el centro de la base del bbox tiene sesgo lateral
    (0,11 m de media, 0,47 m máx.; exacto sólo en x=5). Afecta al criterio de T-002
    (error < 5 cm), así que T-002 depende ahora de T-006 y T-007.
- Siguiente: T-003 (eventos de pelota), luego T-004/T-005/T-006/T-007.
- Revisión (reviewer) aplicada en un segundo commit: cota del error con ruido de 2 px
  ajustada a < 0,2 m (medido 0,05–0,11 m en 20 semillas); botes con 5 s y comprobación de
  alturas máximas (razón ≈ restitución²); rebotes en paredes con instante y posición
  analíticos; empates de `wall_distance` sin fijar el desempate; público comprobado fuera
  de la pista. Nueva T-008: `from_points` acepta 4 puntos colineales con error ≈ 0 pero
  H degenerada.
