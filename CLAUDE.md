# Padel Analytics — instrucciones para Claude Code

Plataforma de análisis automático de partidos de pádel con visión artificial: una cámara
fija por pista → detección de jugadores y pelota → tracking → estadísticas.
Fase actual: **uso personal** (nuestros propios partidos). La arquitectura debe permitir
pasar a **SaaS multi-club** sin reescribir (multi-pista, multi-tenant, colas de trabajos).

Este repositorio se desarrolla de forma **autónoma** con un harness (`scripts/harness/`):
cada iteración es una sesión de Claude Code que coge UNA tarea del backlog, la
implementa con tests, actualiza el backlog y hace commit. Lee esto entero antes de empezar.

## Mapa del repositorio

| Ruta | Qué hay |
|---|---|
| `src/padel/types.py` | Dataclasses compartidas (`FrameDetections`, P1–P4, parejas T1/T2) |
| `src/padel/court.py` | Geometría de pista (20×10 m), homografía imagen→pista, zonas |
| `src/padel/sim.py` | Simulador sintético (cámara pinhole + física de pelota) → ground truth para tests |
| `src/padel/tracking/players.py` | Tracking persistente P1–P4, parejas, cambios de lado |
| `src/padel/tracking/ball.py` | Limpieza, interpolación, eventos (golpe/bote/pared), velocidad |
| `src/padel/analytics/` | Estadísticas de jugadores y detección de puntos (en construcción) |
| `src/padel/detection/` | Wrappers de modelos GPU (YOLO-Pose, TrackNet) (en construcción) |
| `src/padel/orchestrator/` | Jobs: subir vídeo → GPU remota → análisis (en construcción) |
| `docs/ROADMAP.md` | **Backlog: la fuente de verdad de qué hacer** |
| `docs/architecture/` | `ARCHITECTURE.md`, `DECISIONS.md` (ADR con evidencia), `GPU_EXECUTION.md` (Mac → RTX 3080) |
| `docs/research/` | Auditoría de repos, matriz de capacidades, modelos, datasets, licencias, hallazgos |
| `docs/benchmarks/` | `BENCHMARK_PROTOCOL.md` (cómo se mide todo) y `BASELINE_RESULTS.md` (sólo cifras medidas) |
| `docs/harness/` | Diseño del harness y roster de agentes |
| `research/inventory/*.json` | Inventario machine-readable (repos, modelos, datasets, papers, frameworks) |
| `scripts/research/` | Auditoría determinista y reproducible (`run_audit.sh`) |
| `docs/PROGRESS.md` | Diario de iteraciones del harness (se añade al final, nunca se reescribe) |
| `scripts/harness/` | Bucle de desarrollo autónomo, hooks y orquestación |
| `scripts/pipeline/` | Scripts que usa el agente operador (RunPod vía Tailscale + SSH) |

## Comandos

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"   # setup (CPU)
.venv/bin/pytest -m "not gpu and not e2e"                     # tests rápidos (el gate)
.venv/bin/ruff check src tests                                # lint
.venv/bin/pip install -e ".[gpu,mlops]"                       # sólo en máquina con GPU
```

## Reglas de trabajo (obligatorias)

1. **Una tarea por iteración.** Coge la primera tarea `[ ]` de `docs/ROADMAP.md` cuyas
   dependencias estén todas en `[x]`. No empieces otra.
2. **Tests primero o a la vez.** Todo algoritmo nuevo lleva tests con `padel.sim`
   (ground truth exacto). Nada de tests que sólo comprueban que "no peta".
3. **El gate debe estar verde**: `pytest -m "not gpu and not e2e"` y `ruff check`. Un hook
   `Stop` lo ejecuta y no te deja terminar si falla. No desactives, saltes ni marques
   como `xfail` tests para pasar el gate.
4. **Si no puedes terminar** (falta GPU, faltan datos etiquetados, decisión de producto):
   marca la tarea `[~]`, explica el bloqueo en `docs/PROGRESS.md` y en la propia tarea,
   y pasa a la siguiente. No inventes resultados ni métricas.
5. **Al terminar**: marca `[x]`, añade una entrada a `docs/PROGRESS.md` (fecha, tarea,
   qué se hizo, métricas reales si las hay, siguientes pasos) y haz **un commit** con
   mensaje `T-XXX: <resumen>`. No hagas push salvo que el prompt lo pida.
6. Si descubres trabajo nuevo, **añádelo al backlog** como tarea nueva con ID siguiente,
   criterio de aceptación y dependencias. No lo hagas "de paso".
7. Sin GPU en el entorno de desarrollo: el código de modelos debe importar
   `ultralytics`/`torch` de forma perezosa y sus tests llevar `@pytest.mark.gpu`.
8. Nada de secretos en el repo. La configuración remota vive en `configs/remote.env`
   (ignorado por git); sólo se versiona `configs/remote.env.example`.

## Reglas de investigación y datos

9. **Fase actual: Fase 0 (investigación y baseline).** No implementes funcionalidades complejas (`#hold`)
   hasta tener la baseline técnica y la decisión ADR-005.
10. **Código y pesos de terceros:** clona fuera del repo y **nunca** ejecutes su código, instales sus
    dependencias ni cargues sus pesos (`.pt/.pth` = pickle = ejecución de código) fuera de un sandbox
    aprobado. Sin licencia = no se copia nada.
11. **Niveles de evidencia** en todo documento de investigación: [A] anunciado, [C] verificado en código
    (con SHA), [E] verificado ejecutando. Ninguna cifra sin fuente; ninguna cifra medida sin fichero de
    resultado (`docs/benchmarks/BENCHMARK_PROTOCOL.md`).
12. **Splits por partido/sesión**, nunca por fotograma. Manifiestos congelados.
13. **Deterministas primero:** si un script puede calcularlo, no lo hace un agente (`docs/harness/HARNESS_DESIGN.md`).
14. No instalar software ni cambiar configuración en el Mac o el PC, ni lanzar GPU cloud, sin una tarea `#human`
    aprobada.

## Convenciones técnicas

- Python ≥3.11, `numpy`/`scipy` en el núcleo. OpenCV/torch sólo en `detection/`.
- Coordenadas de pista en metros: `x∈[0,10]` ancho, `y∈[0,20]` largo, red en `y=10`,
  `y<10` = mitad cercana a la cámara. Imagen en píxeles `(u, v)`, `v` hacia abajo.
- P1, P2 = pareja T1 (empieza en la mitad cercana); P3, P4 = pareja T2.
- La pelota en el aire **no tiene 3D observable** con una cámara: sólo botes (suelo) y
  golpes (≈ posición del jugador) dan coordenadas reales. No presentes velocidades 3D
  como medidas: la velocidad es "horizontal media estimada".
- Separación de etapas: **detect** (GPU, produce `detections.jsonl`) y **analyze**
  (CPU, consume `detections.jsonl`). Así el análisis se itera sin volver a pasar el vídeo.
- Docstrings y documentación en español; identificadores en inglés.
- Experimentos de entrenamiento: siempre registrados en MLflow (parámetros, métricas,
  artefactos, commit de git).
