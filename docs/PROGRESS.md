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
