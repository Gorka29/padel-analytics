# Decisiones de arquitectura (ADR)

Formato: contexto → decisión → estado → evidencia → cómo revertirla.
Estados: `propuesta` · `aceptada` · `pendiente de benchmark` · `sustituida`.

## ADR-001 — Separar detect (GPU) y analyze (CPU) por un fichero de detecciones

- **Estado:** aceptada (semilla).
- **Decisión:** la etapa GPU produce `detections.jsonl` (o Parquet); el análisis lo consume.
- **Motivo:** iterar el análisis sin repetir la inferencia, reproducibilidad, y Mac para analizar con PC para
  inferir.

## ADR-002 — Velocidad de pelota sólo "horizontal estimada"

- **Estado:** aceptada.
- **Decisión:** no se publica ninguna velocidad 3D como medida.
- **Motivo:** con una cámara sólo los botes y los golpes tienen posición real. Lo confirman la tesis de la UPC y
  padel_analyzer, que necesita supuestos balísticos.

## ADR-003 — Simulador sintético para tests de algoritmos

- **Estado:** aceptada (T-001).
- **Límite:** el sintético valida la lógica, no la percepción. Los benchmarks reales (B-0x) son obligatorios
  antes de cualquier decisión de modelo.

## ADR-004 — Claude (suscripción Max) sólo para desarrollo y orquestación; inferencia sin tokens

- **Estado:** aceptada (principio *zero-token inference*).
- **Decisión:** ningún LLM ni VLM en el camino de inferencia. Si algún día se usa un VLM local para auditoría
  (como padel_analyzer), será offline, opcional y nunca puntuará.

## ADR-005 — Cámara completa derivada de la calibración y modelo balístico interno para los eventos de pelota (T-003)

- **Estado:** aceptada (T-003, ampliada en T-007).
- **Decisión:** De la homografía del suelo se recupera la cámara completa (K con píxeles cuadrados y punto principal en el centro de la imagen, R, t), por lo que `calib.json` guarda también `image_size`. La trayectoria se explica como una cadena de arcos con sólo gravedad unidos por contactos con planos conocidos (suelo, cuatro paredes) o contactos "libres" (golpes junto a un jugador). Para instantes y planos fijos el ajuste es lineal con restricciones lineales; la segmentación es una búsqueda con aceptación por coste global (RSS/σ² + BIC). Motivo: en 2D no se distingue un bote de la pared del fondo cercano (ambos invierten el movimiento vertical en la imagen) y la posición del bote necesita precisión sub-fotograma (a 20 m/s la pelota recorre 0,67 m por fotograma). Alcance: la altura y la velocidad 3D del ajuste son **hipótesis internas** y no se publican (ADR-002 sigue vigente); se publican instante, tipo, pared y posición del contacto. Riesgos no cubiertos por el simulador: resistencia del aire y efecto, distorsión de lente, reflejos en el cristal, pelotas de otras pistas (ver T-027).
- **Ampliación (T-007):** el punto de apoyo usa los tobillos a su altura (homografía + centro óptico, robusto a un punto principal desplazado) o, sin tobillos, el eje vertical del jugador por el punto de fuga de las verticales. Las calibraciones sin `image_size` siguen funcionando con el método antiguo (sesgado), con un aviso si la cámara no se puede recuperar.

## ADR-006 — Detector detrás de una interfaz; Ultralytics sólo como opción intercambiable

- **Estado:** propuesta.
- **Motivo:** AGPL-3.0 (`LICENSE_AUDIT.md`). RF-DETR (Apache-2.0) es la alternativa a comparar en B-01.

## ADR-007 — Pesos de terceros: nunca pickle fuera de sandbox

- **Estado:** propuesta.
- **Decisión:**
  - Los `.pt/.pth` de terceros sólo se cargan en un contenedor sin red ni montajes sensibles, tras revisar su
    procedencia.
  - Se convierten a ONNX o safetensors.
  - Se registra su hash SHA-256 en `research/inventory/models.json`.
- **Aplicación (T-202):** fuera del sandbox, `padel.model_card.load_weights` en modo producción sólo acepta
  pesos con extensión de `SAFE_WEIGHT_SUFFIXES` (`.onnx`, `.safetensors`, sin distinguir mayúsculas) y rechaza el
  resto con `unsafe_format` antes de leer el fichero; el modo investigación los carga con aviso. Ampliar la lista
  es decisión del usuario.

## ADR-008 — Splits por partido y sesión, con manifiestos congelados

- **Estado:** propuesta.
- **Motivo:** dos de los tres resultados publicados de pelota tienen fuga por split aleatorio de fotogramas
  (`REPOSITORY_AUDIT.md`).

## ADR-009 — El marcador automático propone y un humano confirma

- **Estado:** propuesta.
- **Motivo:** viabilidad baja del ganador o marcador totalmente automático con una cámara
  (`CAPABILITY_MATRIX.md`). Es el patrón de padel_analyzer (diseño, no código).

## ADR-010 — Métricas de tracking reimplementadas, no TrackEval como dependencia

- **Estado:** aceptada provisionalmente (T-130); se revisa con la comparación cruzada (T-136).
- **Contexto:** el protocolo pide HOTA/IDF1 «con TrackEval» (MIT). El paquete de PyPI `trackeval` lo publica
  un fork (`kovalp/TrackEval`), arrastra OpenCV y pycocotools, y su instalación en el entorno de desarrollo
  quedó pendiente de decisión humana.
- **Decisión:** `padel.bench.tracking` reimplementa en numpy/scipy las definiciones de TrackEval (HOTA con
  alineamiento global y 19 α, IDF1 por biyección global, CLEAR con continuidad, Frag, LocA = 1 sin TP,
  fotogramas vacíos saltados en CLEAR). Sin GT las métricas son NaN (→ `null`), no 0 ni 1.
- **Evidencia:** tests con valores calculados a mano (intercambio de ids, huecos, umbrales de localización,
  casos de Frag) y revisión independiente contra la lógica de `hota.py`, `identity.py` y `clear.py`.
- **Cómo revertirla:** T-136 instala TrackEval como extra `[bench]` y, si hay diferencias no documentadas,
  se usa TrackEval directamente detrás de la misma interfaz.

## ADR-011 — Base tecnológica: **opción D (pipeline modular propio combinando componentes) + E donde haga falta**

- **Estado:** **propuesta, pendiente de benchmark**. No es definitiva hasta tener B-01 a B-03.
- **Opciones evaluadas:**

| Opción | Veredicto provisional | Motivo principal |
|---|---|---|
| A. Partir de CVZone | **No evaluable** | Sin acceso. Condiciones de uso desconocidas. Se reevalúa con T-101. |
| B. Partir de Padex | No como base | GPL-3.0; diseñado para broadcast y offline (~5 fps [A]); pesos sin procedencia. **Sí** como referencia de interfaces y esquemas. |
| C. Partir de otro repo | No | padel_analyzer es el más completo, pero no tiene licencia; los demás, sin licencia o NC-SA. |
| **D. Pipeline modular** | **Recomendada** | Los componentes clave con licencia limpia existen (RF-DETR, trackers, WASB, código MIT de trayectorias) y nuestra semilla ya separa las etapas. |
| E. Componentes propios | Complementaria | Necesario en tracking con restricciones de pádel, eventos, reglas, tiempo real y RTSP, donde nadie ofrece nada reutilizable. |

- **Criterios que podrían cambiarla:**
  - Si CVZone resulta tener licencia de uso aceptable y su pipeline, ejecutado en nuestra cámara, supera a la
    opción D en B-01 a B-03 con margen → reevaluar A como acelerador de la fase personal.
  - Si el autor de padel_analyzer concede licencia → adoptar su motor de reglas y su UI de revisión.
- **Evidencia que falta:** B-01, B-02, B-03 y B-04 (ver `docs/benchmarks/BENCHMARK_PROTOCOL.md`).
- **Numeración:** se escribió como ADR-005 en la rama paralela `auto/dev`; al integrarla en `main`
  (2026-11-29) pasó a ADR-011 porque ADR-005 ya era el modelo balístico, citado en el código.

## ADR-012 — `numba` como dependencia del núcleo para los bucles críticos

- **Estado:** aceptada (decisión humana del 2026-11-29; aplicada en T-028).
- **Contexto:** el detector de eventos de pelota (ADR-005) hace miles de ajustes pequeños por golpe y
  el coste era la sobrecarga de Python por ajuste, no el álgebra: 1,3–2,8 s de CPU por golpe.
  `CLAUDE.md` limitaba el núcleo a numpy/scipy.
- **Decisión:** se permite `numba` (BSD-2-Clause; `llvmlite`: BSD-2-Clause y Apache-2.0 con excepción
  LLVM) en el núcleo, sólo para funciones numéricas pequeñas y calientes. Cada núcleo compilado
  conserva su versión numpy de referencia y un test de equivalencia.
- **Evidencia:** `fit_chain` pasa de ~0,35 ms a ~0,04 ms por ajuste; el detector, de 1,5–2,8 a ~0,33 s
  de CPU por golpe de media (4 semillas × 20 golpes, `scripts/experiments/ball_events_cpu.py`), con los
  mismos aciertos.
- **Coste:** primera compilación de unos segundos por versión de Python (caché en `__pycache__`), y
  una dependencia binaria más (ruedas para Linux, macOS y Windows).
- **Cómo revertirla:** `ball_events.fit_chain` vuelve a llamar a `_fit_chain_numpy`.


## ADR-013 — Ficha de modelo y carga única de pesos con bloqueo de `research_only` (T-150)

- **Estado:** aceptada (diseño T-150, 2026-11-29).
- **Contexto:** `LICENSE_AUDIT.md` («Implicaciones» 2): un modelo entrenado con datos «sólo investigación»
  (PadelVic), NC o fotogramas de TV no puede llegar a producción, y nada lo impedía en el código.
- **Decisión:** cada fichero de pesos lleva al lado una ficha `<pesos>.card.json` (esquema `padel-model-card`
  v1: nombre, SHA-256, datasets con licencia, commit de entrenamiento, run de MLflow opcional, uso
  `production` | `research_only`). Todo peso se carga con `padel.model_card.load_weights`, que por defecto está
  en modo producción y rechaza ficha ausente o incompleta, uso `research_only`, SHA-256 distinto o un dataset con
  licencia fuera de la lista permitida (falla cerrado). El modo investigación se pide explícitamente y carga con
  aviso. Sólo biblioteca estándar.
- **Evidencia:** tests de `tests/test_model_card.py` (escenarios SC1–SC10 de `docs/designs/T-150.md`).
- **Cómo revertirla:** los adaptadores vuelven a leer los pesos directamente; no hay datos que migrar.
- **Ampliación (T-200, 2026-11-30):** la ficha admite `base_weights`, lista opcional de pesos preentrenados de
  partida `{name, sha256, license}` (vacía = entrenado desde cero; ausente = fichas de T-150, se trata como
  vacía; el esquema sigue en v1). Un elemento incompleto o con SHA-256 mal formado es `invalid_card`. En
  producción `load_weights` rechaza con `base_weights_license` un peso base cuya licencia, normalizada como la de
  los datasets, no está en `ALLOWED_LICENSES` (AGPL-3.0, vacía, desconocida, no ASCII); investigación avisa.
  Motivo: un modelo afinado desde pesos AGPL o sin licencia hereda sus obligaciones aunque sus datasets sean
  limpios. Ampliar la lista de permitidas sigue siendo decisión del usuario.

## ADR-014 — `ffmpeg`/`ffprobe` como binarios del sistema para leer vídeo (T-032)

- **Estado:** aceptada (ingesta por FFmpeg prevista en `ARCHITECTURE.md` desde la semilla; diseño T-032).
- **Contexto:** el pipeline necesita leer MP4 y RTSP con fps exacto, y el núcleo no puede usar OpenCV.
- **Decisión:** `padel.video` invoca `ffmpeg` y `ffprobe` por `subprocess` (argv en lista, sin shell) y lee
  rawvideo por stdout. No son dependencias Python: no van a `pyproject.toml` ni al gate de licencias; se instalan
  en el sistema (CI: `apt-get install ffmpeg` si el runner no lo trae). No se usa PyAV ni ningún enlace a libav*.
- **Licencia:** al ser un proceso aparte no se enlaza; la licencia del binario concreto (LGPL o GPL según
  compilación) se revisa al empaquetar la imagen de producción.
- **Evidencia:** escenarios SC1–SC9 de `docs/designs/T-032.md`.
- **Cómo revertirla:** sustituir `padel.video` por otro lector con la misma interfaz (`VideoReader`, `Frame`).

## ADR-015 — `gpuq`: cola GPU en el sistema de ficheros con `flock`, sólo stdlib y POSIX (T-161)

- **Estado:** aceptada (diseño T-161, 2026-11-30).
- **Contexto:** `GPU_EXECUTION.md` exige un solo trabajo de GPU a la vez, cancelar y reanudar, presupuesto y
  monitorización, sin demonios ni servicios nuevos en el anfitrión y operable por `ssh`.
- **Decisión:** `padel.gpuq` guarda el estado en directorios (`pending/ → running/ → done|failed|cancelled/`)
  con transiciones por `rename` atómico; sólo el worker que tiene `flock` sobre `gpu.lock` ejecuta y cierra
  trabajos. Cada trabajo corre en su propio grupo de procesos (`start_new_session`) y se para con `SIGTERM` al
  grupo y `SIGKILL` tras la gracia. El gasto es tiempo de pared en `ledger.csv`. La telemetría usa el binario
  `nvidia-smi` (como ADR-014 con `ffmpeg`). `job.json` en vez de YAML. Sólo biblioteca estándar; POSIX (macOS
  en desarrollo, Linux/WSL2 en el PC); el estado debe vivir en un sistema de ficheros local (no NFS ni `/mnt/c`).
- **Evidencia:** escenarios SC1–SC12 de `docs/designs/T-161.md`.
- **Cómo revertirla:** otra implementación con la misma CLI y el mismo `job.json`; el estado es legible a mano.
