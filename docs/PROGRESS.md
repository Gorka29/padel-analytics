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
