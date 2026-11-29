# Pasada de regresión de QA

QA la ejecuta en cada pasada completa y en cada `recheck`, sobre el SHA probado, además de los casos de la tarea.
Cada punto: orden y esperado. Un fallo aquí es FAIL aunque la tarea no lo toque.

1. **Gate completo** — `.venv/bin/pytest -m "not gpu and not e2e" -q` y
   `.venv/bin/ruff check src tests scripts/harness` en verde; el número de tests no baja respecto a `origin/main`
   (compáralo ejecutando el gate en un `git worktree` de `origin/main` bajo `.harness/tmp/`).
2. **Geometría** — `.venv/bin/pytest tests/test_court.py tests/test_ground_position.py -q` en verde.
3. **Tracking de jugadores** — `.venv/bin/pytest tests/test_tracking_players.py -q` en verde; ningún escenario de
   `tests/player_scenarios.py` pierde identidades.
4. **Eventos de pelota** — `.venv/bin/pytest tests/test_ball_events.py -q` en verde.
5. **Formato de detecciones** — `.venv/bin/pytest tests/test_detections_io.py -q`: un `detections.jsonl` antiguo
   se sigue leyendo.
6. **Benchmarks** (si la tarea toca `src/padel/bench/` o `benchmarks/`) — `.venv/bin/pytest tests/test_bench.py -q`
   y ninguna cifra de `benchmarks/baselines/` empeora fuera de su IC95.
7. **Harness** (si la tarea toca `scripts/harness/` o `.claude/`) — `tests/test_harness_*.py` en verde y
   `.venv/bin/python scripts/harness/doctor.py --offline` sin FAIL.
