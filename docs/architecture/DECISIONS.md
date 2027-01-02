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
- **Ampliación (T-038):** sólo con bbox, el punto de apoyo se obtiene con una plantilla autosimulada (caja de
  `w × BODY_DEPTH × h` alineada con la pista, tamaño reescalado con los lados no recortados, punto fijo sobre el corte
  de la base), proyectada con una proyección híbrida: suelo con la homografía y sólo la dirección vertical de la cámara
  recuperada. Sustituye a `_unclip` (cuerpo fijo de 1,8 × 0,7 m) y corrige roll, cámara oblicua y recortes. Un tobillo
  usa el eje vertical que pasa por ese punto, en la fila v del tobillo. Con la cámara en esquina, eso deja ~6,5 cm de
  media, un límite medido. Se descartó cortar con la y del tobillo en pista porque amplifica la zancada hasta 3×. Con
  dos tobillos, el camino por defecto no cambia; la fusión de la altura
  del tobillo con la base del bbox existe como opción (`fuse_bbox_base`, apagada por defecto, como `swap_geo` en
  ADR-025 y `drag_k` en ADR-028) y se enciende sólo con medida en datos reales (T-039). Límites anotados: pala extendida
  sólo con bbox (≈ 26 cm, el bbox no dice el lado) y guiñada del cuerpo.

## ADR-006 — Detector detrás de una interfaz; Ultralytics sólo como opción intercambiable

- **Estado:** **aceptada** (decisión humana del 2026-11-30, T-153).
- **Contexto:** Ultralytics (YOLO) es AGPL-3.0 (`LICENSE_AUDIT.md`). En la fase personal no distribuimos nada ni
  damos servicio a terceros (ejecutarlo en un pod alquilado para uso propio, ADR-015, tampoco), así que la AGPL no
  obliga a nada. En un SaaS obligaría a publicar todo el código del servicio o a comprar la licencia Enterprise.
  RF-DETR (Apache-2.0, sin `rfdetr_plus`) es la alternativa limpia a comparar en B-01.
- **Opciones evaluadas:** (1) AGPL sólo en la fase personal, detrás de la interfaz; (2) comprar Enterprise ya;
  (3) publicar todo el servicio bajo AGPL; (4) excluir Ultralytics desde ya.
- **Decisión: opción 1.**
  - Ultralytics se permite **sólo en la fase personal**: en el extra `gpu`, nunca en `[project.dependencies]`, y
    siempre detrás de la interfaz `Detector` de `detection/`, intercambiable sin tocar el resto.
  - Entra como candidato en los benchmarks (B-01 jugadores, T-134; B-03 pelota, T-140) junto a RF-DETR.
  - El SaaS usa un detector con licencia permisiva (RF-DETR por defecto). Si T-180 muestra que YOLO gana con
    claridad, se reevalúa comprar Enterprise **con esos datos**; hasta entonces no se compra.
  - Los pesos afinados desde pesos de Ultralytics declaran `base_weights` con licencia `AGPL-3.0` en su ficha, y
    `load_weights` en producción los rechaza (`base_weights_license`, ADR-013): en la fase personal se cargan en
    modo investigación. `AGPL-3.0` **no** se añade a `ALLOWED_LICENSES`.
  - Lo mismo vale para cualquier otra dependencia AGPL (p. ej. BoxMOT): alternativas limpias en `trackers` y
    ByteTrack.
  - **Datasets externos sin licencia** (Decorte / Play Sports, T-103): sólo investigación personal, sin
    redistribuir; los modelos entrenados con él son `research_only`; producto o SaaS sólo con permiso escrito
    (T-107). Detalle en `DATASET_INVENTORY.md`.
- **Consecuencias:** antes del SaaS, todo modelo hecho con Ultralytics se reentrena con el detector elegido o se
  compra Enterprise; la revisión legal previa al SaaS (`LICENSE_AUDIT.md`, «Implicaciones» 4) sigue en pie.
- **Cómo revertirla:** comprar Enterprise (decisión del usuario, con su licencia registrada en
  `LICENSE_AUDIT.md`) o, en el otro sentido, retirar Ultralytics del extra `gpu`.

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

- **Estado:** aceptada (T-131; antes propuesta).
- **Decisión:** cada conjunto se describe en una spec JSON (`padel-bench-spec/v1`: clips, rangos de fotogramas
  incluidos, unidad partido/sesión, split) y `padel bench manifest freeze` la congela en
  `benchmarks/manifests/<set>@<version>.json` (`padel-bench-manifest/v1`, JSON canónico, SHA-256 de vídeo y
  etiquetas, recuentos del pHash). Se rechaza al congelar la misma unidad o el mismo vídeo en dos splits y todo
  par de fotogramas de splits distintos a Hamming ≤ 6 (pHash DCT de 64 bits, numpy/scipy). `verify` compara spec y
  ficheros actuales con el manifiesto; `bench score` sólo da `valid` con manifiesto verificado, pHash hecho y GT
  incluido. Un manifiesto congelado no se sobrescribe. Diseño: `docs/designs/T-131.md`.
- **Cómo revertirla:** relajar una regla (p. ej. el mismo vídeo en dos splits) exige un ADR nuevo con medidas
  sobre el conjunto real (T-132/T-134).
- **Motivo:** dos de los tres resultados publicados de pelota tienen fuga por split aleatorio de fotogramas
  (`REPOSITORY_AUDIT.md`).

## ADR-009 — El marcador automático propone y un humano confirma

- **Estado:** aceptada (diseño T-023, 2026-12-16; opción A del PO en el groom del 2026-12-16).
- **Motivo:** viabilidad baja del ganador o marcador totalmente automático con una cámara
  (`CAPABILITY_MATRIX.md`). Es el patrón de padel_analyzer (diseño, no código).
- **Concreción (T-023):** `padel.analytics.score` propone el marcador desde el JSON de puntos de T-022; marca «a
  revisar» los puntos con ganador `unknown` (no suman hasta que una persona decide) y los de reglas de baja confianza
  (`LOW_CONFIDENCE_RULES`: ganador por supuesto físico o golpe inferido); una persona corrige con un JSON (pareja o
  anular por punto, validado contra su inicio) y el marcador se recalcula entero. Los cambios de lado del tracker sólo
  generan incoherencias; la propuesta nunca se corrige sola. La interfaz de revisión es T-053.
- **Límite medido:** los ganadores equivocados con regla normal (3,4 % en T-022 (b)) no se marcan y desalinean juegos
  (83,8 % de juegos correctos con punto de oro y 77,1 % con ventaja tras revisar los marcados,
  `docs/designs/T-023.md`). El PO fijó el umbral de T-023 en ≥ 75 % / ≥ 70 % (groom 2026-12-16, opción A); el 90 %
  queda para una tarea que baje esos errores en T-022.

## ADR-010 — Métricas de tracking reimplementadas, no TrackEval como dependencia

- **Estado:** aceptada (T-136, 2026-12-21: comparación cruzada hecha; ver «Actualización T-136 (2026-12-21, hecha)»).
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
- **Actualización T-136 (diseño, 2026-12-15):** decisión del usuario del 2026-12-12 (opción A): TrackEval oficial
  (`JonathonLuiten/TrackEval`, MIT) entra sólo como extra `[bench]`, por URL git fijada a un SHA de 40 hex, y sólo
  como **oráculo de tests**: `src/` no lo importa y la implementación sigue siendo `padel.bench.tracking`. La
  equivalencia se vigila con una referencia congelada (entradas de `padel.sim` + valores de TrackEval) que el gate
  rápido compara siempre a 1e-6 y que el CI recalcula con TrackEval instalado. Diferencias deliberadas: sin GT,
  NaN donde TrackEval da 0 (LocA 1, MOTA −FP); MOTP sin TP, NaN donde TrackEval da 0. Lo anterior es el diseño
  previsto, no un mecanismo construido.
- **Actualización T-136 (sonda, 2026-12-17):** la sonda falló: TrackEval@12c8791b no corre con numpy 2.x (ver
  `docs/progress/T-136.md`). ADR-010 sigue **«aceptada provisionalmente»**: no hay extra `[bench]`, referencia
  congelada ni comprobación en el CI. El mecanismo descrito queda pendiente de lo que decida el PO (SC1–SC6 de
  `docs/designs/T-136.md` no se han cumplido).
- **Actualización T-136 (2026-12-21, hecha):** el PO decidió la opción (a): `tests/trackeval_oracle.py` restaura
  `np.float`/`np.int` sólo si faltan y los quita al terminar; no se toca el código de TrackEval. El extra `[bench]`
  (TrackEval@12c8791b, MIT, sin paquetes nuevos), la referencia congelada `tests/data/trackeval_t136.json` y el
  recálculo en el CI (`PADEL_REQUIRE_TRACKEVAL=1`) existen. HOTA, DetA, AssA, LocA, IDF1, MOTA, IDSW y Frag coinciden
  con TrackEval con diferencia 0 en las secuencias S1–S3b (perfecta, intercambio de ids, huecos + ruido, y su
  versión en cajas). Diferencias: **D4 (accidente nuestro, corregido):** `identity` y `block_parts` aceptaban
  `sim ≥ 0,5 − eps` y `Identity` de TrackEval usa `sim ≥ 0,5`; con `sim = nextafter(0,5, 0)` el IDF1 era 1 frente a 0.
  Ahora se alinean (CLEAR y HOTA sí llevan eps en los dos). **Deliberadas:** sin GT (S4b, S4c) nuestras HOTA, DetA,
  AssA, LocA, IDF1, IDP, IDR, MOTA y MOTP son NaN y TrackEval da 0 (LocA 1; MOTA 0, no −FP: `CLEAR.eval_sequence`
  sale antes de calcular los campos finales); MOTP sin ningún TP (S4a) es NaN frente al 0 de TrackEval. Estado:
  **aceptada**. Comprobado en el CI del PR #230 (ejecución 50815313768): `test (3.11)` y `test (3.13)` en Linux
  ejecutan los tests vivos de TrackEval con `PADEL_REQUIRE_TRACKEVAL=1`, 4317 passed, 1 skipped (el salto ya existía
  en `main`: 4280 passed, 1 skipped).

## ADR-011 — Base tecnológica: **opción D (pipeline modular propio combinando componentes) + E donde haga falta**

- **Estado:** **propuesta, pendiente de benchmark**. No es definitiva hasta tener B-01 a B-03.
- **Opciones evaluadas:**

| Opción | Veredicto provisional | Motivo principal |
|---|---|---|
| A. Partir de CVZone | **Descartada** (T-101, 2026-12-12) | Las condiciones de CV Academy sólo permiten ver los materiales para uso personal y no comercial; prohíben modificarlos, copiarlos y redistribuirlos. Además resuelve broadcast con cortes de cámara, no cámara fija (`docs/ANALISIS_CVZONE.md`). |
| B. Partir de Padex | No como base | GPL-3.0; diseñado para broadcast y offline (~5 fps [A]); pesos sin procedencia. **Sí** como referencia de interfaces y esquemas. |
| C. Partir de otro repo | No | padel_analyzer es el más completo, pero no tiene licencia; los demás, sin licencia o NC-SA. |
| **D. Pipeline modular** | **Recomendada** | Los componentes clave con licencia limpia existen (RF-DETR, trackers, WASB, código MIT de trayectorias) y nuestra semilla ya separa las etapas. |
| E. Componentes propios | Complementaria | Necesario en tracking con restricciones de pádel, eventos, reglas, tiempo real y RTSP, donde nadie ofrece nada reutilizable. |

- **Criterios que podrían cambiarla:**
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

## ADR-015 — GPU de la fase 0: RunPod (RTX 4090) en lugar del PC con la RTX 3080 (T-160)

- **Estado:** **aceptada** (decisión humana del 2026-11-30); **sustituida en parte por ADR-032** (2026-12-17): B-01 y
  B-03 pueden medirse en el PC con la RTX 3080.
- **Contexto:** `GPU_EXECUTION.md` diseñaba la cola `gpuq` sobre el PC con la RTX 3080 en WSL2 (opciones de red
  A/B/C, inventario T-160) y dejaba RunPod como destino alternativo de la misma cola. El usuario prefiere
  RunPod para probar más rápido, sin preparar el PC.
- **Decisión:**
  - En la fase 0 el host GPU de `gpuq` es **un pod de RunPod con una RTX 4090** (24 GB), con volumen persistente
    y unido a la tailnet, como ya prevén `scripts/pipeline/` y `docker/runpod_start.sh`. Mismo `job.json`.
  - **Presupuesto inicial: 4 €/día** de GPU. `gpuq` lo aplica con su `ledger.csv` y la tarifa del día declarada
    en la configuración remota (ignorada por git); los trabajos que lo superan quedan en `pending` con el motivo.
    Ninguna instancia se lanza sin el presupuesto configurado. Cambiar el presupuesto es decisión del usuario.
  - **Datos propios en RunPod:** el usuario autoriza subir las grabaciones propias (T-120, T-204) al volumen del
    pod, porque hace falta para procesarlas. Sustituye, para RunPod, la regla «sólo en el Mac y el PC propios» de
    `DATASET_INVENTORY.md`. El consentimiento de los jugadores debe mencionarlo.
  - El PC con la RTX 3080 y las opciones A/B/C de red quedan **aplazados**; T-160 se cierra sin inventario.
  - Los benchmarks de rendimiento (B-04, T-135) se miden en la 4090 de RunPod con `host: runpod` y la tarifa del
    día en el resultado (`BENCHMARK_PROTOCOL.md`).
  - El presupuesto de 4 €/día es **sólo de GPU**: el almacenamiento del volumen no cuenta en él (decisión del
    usuario, 2026-11-30); se anota aparte en el informe de coste.
  - Las grabaciones propias se **borran del volumen del pod una semana después de subirlas** (decisión del
    usuario, 2026-11-30). Los resultados derivados (`detections.jsonl`, métricas) no son vídeo y pueden quedarse.
- **Consecuencias:** las cifras de VRAM y velocidad no son las de la 3080; para un futuro SaaS en la nube son más
  representativas. Los motores TensorRT se generan en el pod y se cachean por GPU y versión de TRT.
- **Cómo revertirla:** retomar el PC con una tarea nueva de inventario (el de T-160) y desplegar `gpuq` allí; la
  cola no cambia.
- **Enmienda (2026-12-03, decisión del usuario): Network Volume y GPU de reserva.**
  - **Problema:** en T-162 RunPod migró el pod tres veces en dos días. Al dar Start no había RTX 4090 libre en el
    servidor del «Volume disk». Cada migración cambió el pod de máquina y obligó a pasos a mano: nodo de Tailscale,
    caché DNS y huella SSH del Mac y, una vez, la clave de despliegue y el clon (el volumen llegó vacío). El
    disco del pod parado costaba 0,014 $/h (~10 $/mes por 50 GB).
  - **Decisión:**
    - Los datos del pod pasan a un **Network Volume** de RunPod: `padel-data`, **US-IL-1**,
      50 GB, 0,07 $/GB/mes (~3,5 $/mes). Como el resto del almacenamiento, no cuenta en los 4 €/día de GPU.
    - El pod se crea desde la plantilla `padel-gpu` con ese volumen en `/workspace` y sin «Volume disk». Sólo puede
      usar GPU de US-IL-1.
    - **GPU de reserva: RTX A5000** (24 GB, como la 4090; ~0,27 $/h), en US-IL-1 cuando no hay 4090. El usuario
      delegó la elección. Motivos: la misma VRAM (mismos modelos y lotes), la más barata de las que admiten el
      volumen y Ampere con el mismo CUDA. Si no hay ninguna de las dos, se espera.
    - Con la A5000, `GPUQ_EUR_PER_GPU_HOUR` puede quedarse en la tarifa de la 4090: sobreestima el gasto, así que
      falla cerrado. Los benchmarks de rendimiento (B-04, T-135) se miden sólo en la 4090; un resultado en otra GPU
      lo declara y no se compara con ella.
  - **Comprobado por el usuario (2026-12-03), con un pod de CPU de prueba sobre `padel-data`:**
    - ese pod de CPU con Network Volume **se puede parar** (botón Stop);
    - tras Stop y Start, ese pod de CPU **arrancó sin migrar** y `/workspace` conservó los ficheros;
    - el contenedor es nuevo en cada Start, y el disco del contenedor se vacía;
    - `/workspace` es `mfs#us-il-1.runpod.net:9421` (`fuse`), **el mismo MooseFS de US-IL-1** que el «Volume disk»
      medido en T-162.
  - **Sin medir, hasta T-227:** con un pod de **GPU** sobre Network Volume, que Stop y Start no migren y que
    `autostop` (que no se prevé cambiar) lo pare por la API (`POST /pods/{id}/action` y `GET` con `EXITED`; prueba
    de humo (f)). De (f) depende que deje de cobrarse: si falla, el pod se para a mano, no se le envían trabajos, se
    sigue en el «Volume disk» y el arreglo va en una tarea nueva. Si migra, se anota y lo decide el usuario.
  - **Condición:** la enmienda de ADR-016 (T-220) excluye un *network volume* mientras no se midan `flock` y
    `rename`. Hasta que T-227 lo mida y el TL enmiende ADR-016, el pod de trabajo sigue en el «Volume disk» actual.
  - **Condición de un solo pod:** un Network Volume se puede montar en varios pods, y ADR-016 sólo acepta un pod y un
    worker. Antes de arrancar otro pod sobre `padel-data` (p. ej. con la A5000) se **termina** el que lo usaba;
    pararlo no basta. Un `fscheck` OK no autoriza dos pods. El pod actual está en su «Volume disk», no en
    `padel-data`: se termina al final de T-227, con sus datos ya salvados.
  - **Resultado de T-227 (2026-12-12, `docs/progress/T-227.md`):** ADR-016 enmendada (acepta `padel-data` con un pod
    y un worker) y el pod de trabajo ya está sobre `padel-data`; los pods del «Volume disk» están terminados.
    - (f) `autostop` paró el pod de GPU solo (pausa en la consola y `stop_requested_at` en `autostop.json`). Parado,
      la consola lo marca a 0,00 $/h: el volumen se factura aparte, como almacenamiento.
    - **Stop/Start sí migró:** al dar Start, la GPU de esa máquina ya no estaba libre y RunPod ofreció migrar. El
      procedimiento es **no aceptar la migración automática** (dejaría el pod parado enganchado a `padel-data`):
      terminar ese pod y desplegar otro desde la plantilla sobre `padel-data`. Así se conservaron `/workspace`
      (repo, cola, `ledger.csv`, clave de despliegue, `known_hosts`, `ssh_host_keys/`), el nodo de Tailscale
      `padel-gpu` con la misma IP y la huella SSH: el Mac entró sin aviso.
  - **Consecuencias:**
    - Un Start puede fallar si US-IL-1 no tiene GPU libre (el 2026-12-03 todas estaban «Out of capacity»), pero los
      datos ya no se mudan.
    - Las claves de host SSH del contenedor cambian en cada Start → T-226.
  - **Cómo revertirla:** desplegar con «Volume disk» como antes y borrar `padel-data` en Storage.
- **Enmienda (2026-12-20, T-140): un partido de PadelTracker100 en RunPod y otro tope de gasto. Propuesta: sin efecto
  hasta el `HUMAN-DECISION` del usuario en el PR.**
  - **Datos:** el volumen privado `padel-data` puede tener el partido F de PadelTracker100 (vídeo, GT de pelota y caché de
    fotogramas), sólo para entrenar y evaluar, sin redistribuir. Lo descarga el pod de Zenodo; desde el 2026-12-22 (Zenodo
    da 403 a la IP del pod), `labels.zip` de 17020011 también puede bajarse de Zenodo en el Mac y subirse al volumen
    (`b03 pod-send-labels`), y `pod-setup` sólo lo acepta con el SHA-256 de `datasets.json` y lo borra al usarlo. Se borra al terminar y
    como tarde a los 30 días. No pasa por `data/own` ni por su retención de 7 días. Amplía la ubicación de ADR-032 (Mac y PC).
  - **Uso:** entrenar `wasb@576x1024` en el pliegue FM. Los demás modelos de B-03 y toda su evaluación siguen en `pc3080`.
  - **Gasto:** 15 €/día y 40 € en total, en lugar de 4 €/día, para este entrenamiento. `gpuq` se configura con 14 y 35,
    porque el tiempo ocioso no entra en `ledger.csv`. El tope total no existe todavía en `gpuq`: sin él no se lanza. Al
    acabar se vuelve a 4 €/día.
  - **Ejecución:** nada se descarga ni se gasta sin un visto bueno expreso del usuario al plan, distinto de esta enmienda.
  - **Cómo revertirla:** borrar los datos del volumen, volver a 4 €/día y entrenar el modelo en `pc3080` con el lote que
    quepa.

## ADR-016 — `gpuq`: cola GPU en el sistema de ficheros con `flock` y presupuesto en € que falla cerrado (T-161)

- **Estado:** aceptada (diseño T-161, 2026-11-30). Aplica ADR-015 (host RunPod, 4 €/día de GPU).
- **Contexto:** `GPU_EXECUTION.md` exige un solo trabajo de GPU a la vez, cancelar y reanudar, presupuesto y
  monitorización, sin demonios ni servicios nuevos en el host y operable por `ssh`. ADR-015 fija el host (pod de
  RunPod con RTX 4090 y volumen persistente) y un presupuesto de GPU de 4 €/día que aplica `gpuq` con su ledger.
- **Decisión:**
  - `padel.gpuq` guarda el estado en directorios (`pending/ → running/ → done|failed|cancelled/`) con
    transiciones por `rename` atómico; sólo el worker que tiene `flock` sobre `gpu.lock` ejecuta y cierra
    trabajos. Cada trabajo corre en su propio grupo de procesos (`start_new_session`) y se para con `SIGTERM` al
    grupo y `SIGKILL` tras la gracia.
  - Gasto = tiempo de pared del trabajo × tarifa en €/h vigente al empezar, anotado por fila en `ledger.csv`
    (minutos, tarifa y €). Presupuesto diario en € (día UTC) y, opcional, semanal; un trabajo sólo se reclama si
    su coste máximo (`max_gpu_minutes` × tarifa) cabe en lo que queda; si no, sigue en `pending` con el motivo.
  - **Falla cerrado:** sin tarifa o sin presupuesto diario configurados (o con valores no válidos) el worker no
    ejecuta nada y deja los pendientes con motivo `budget_not_configured`. No hay valor por defecto en el código:
    los 4 €/día y la tarifa se declaran en la configuración de la cola en el host (fuera de git), que T-162
    rellena desde la configuración remota.
  - Telemetría por el binario `nvidia-smi` (como ADR-014 con `ffmpeg`). `job.json` en vez de YAML. Sólo
    biblioteca estándar; POSIX (macOS en desarrollo, Linux en el pod). El estado vive en un disco del pod con
    `flock` y `rename` locales (no un volumen de red montado por NFS/FUSE); el worker avisa si detecta uno.
- **Enmienda (T-206, 2026-11-30):** (1) el coste máximo de admisión es
  `(max_gpu_minutes + (poll_s + grace_s)/minute_s) × tarifa`, porque la parada por presupuesto también se cobra;
  (2) el comando del trabajo pasa por un lanzador con compuerta (`_launch.py`, stdlib) que no hace `exec` hasta
  que el worker ha escrito `proc.json`; (3) `proc.json` guarda la identidad del líder y del monitor (hora de
  arranque y `boot_id` en Linux vía `/proc`; `lstart` de `ps` en macOS) y la recuperación de huérfanos no señala
  nada cuya identidad no coincida o no se pueda verificar: lo cierra como huérfano muerto y cobra hasta la
  última señal de vida.
- **Enmienda (T-220, 2026-12-03): `/workspace` en MooseFS.** RunPod llama «Volume disk» (local) a `/workspace`, pero en
  T-162 resultó ser MooseFS (`fuse`), que la decisión excluía.
  - **Medido (T-162):** `flock` entre dos procesos del mismo pod y un trabajo completo (`pending → running → done`)
    con un worker. **No medido:** atomicidad de `rename`, concurrencia ni un corte a mitad de escritura.
  - **Se acepta** en la fase 0 **sólo con un pod y un worker** sobre ese volumen. El riesgo que queda (una transición
    o una fila de `ledger.csv` perdida en un corte) se asume.
  - **No se acepta:** dos pods o dos workers sobre la misma cola, un *network volume*, otro NFS/FUSE ni el modo SaaS.
    Cada uno exige medir `flock` y `rename` o cambiar de almacenamiento.
  - El aviso de `gpuq` sobre sistemas de ficheros de red se mantiene.
  - Descartado: la cola en el disco del contenedor, que RunPod vacía al parar el pod (se perderían trabajos,
    resultados y el gasto del día).
- **Enmienda (T-227, 2026-12-12): Network Volume `padel-data`.** Retira, sólo para este volumen, la exclusión del
  *network volume* de la enmienda de T-220.
  - **Medido (T-227, `docs/progress/T-227.md`):** pod de GPU nuevo (RTX 4090) con la imagen
    `ghcr.io/gorka29/padel-gpu:68b43dbaedf7151b2b3b7bade60daf05c21c0d6d`, único sobre `padel-data`, con el worker y
    `autostop` en marcha y la cola sin trabajos. `/proc/self/mounts` da `/workspace` sobre
    `mfs#us-il-1.runpod.net:9421` (`fuse`), el mismo MooseFS de US-IL-1 que el «Volume disk» de T-220.
    `gpuq fscheck --root /workspace/padel/queue`, tres ejecuciones seguidas: `flock`, `rename` y `replace` en OK y
    código 0 en las tres. Es lo que pedía `GPU_EXECUTION.md` («Qué basta para enmendar ADR-016»). Además, prueba de
    humo de T-162 (b)–(f) en ese pod: un trabajo `nvidia-smi` en `done`, `fetch`, fila nueva en `ledger.csv` con el
    histórico conservado y parada por inactividad (pod en pausa en la consola y `stop_requested_at` en
    `autostop.json`; el `GET` con `EXITED` no se observó, como prevé T-225).
  - **Se acepta** en la fase 0 el Network Volume `padel-data` (US-IL-1) **con un pod y un worker**, en las mismas
    condiciones que el «Volume disk» de T-220. El riesgo que queda (una transición o una fila de `ledger.csv` perdida
    en un corte) se asume igual.
  - **Lo que `fscheck` no prueba:** `flock` entre procesos de **pods distintos**, un corte a mitad de escritura ni la
    concurrencia (dos workers reclamando a la vez). Las tres pruebas corren entre procesos del mismo pod.
  - **Sigue sin aceptarse:** dos pods o dos workers sobre la misma cola, otro *network volume* u otro centro de datos
    sin repetir la medida, otro NFS/FUSE y el modo SaaS. Un Network Volume se puede montar en varios pods: antes de
    arrancar otro sobre `padel-data` se **termina** el que lo usaba (pararlo no basta).
  - El aviso de `gpuq` sobre sistemas de ficheros de red se mantiene (`fscheck` lo imprime y es esperado).
  - **Cómo revertirla:** volver a la plantilla con «Volume disk» (enmienda de T-220) y copiar `queue/ledger.csv`
    al pod nuevo antes del primer trabajo.
- **Enmienda (T-285, 2026-12-20): tope total obligatorio y ledger perdido.** El diario y el semanal se reinician, y
  ninguno acota el gasto acumulado de un proyecto (T-140 pide hasta 40 € en total).
  - **Tope total obligatorio:** `GPUQ_TOTAL_BUDGET_EUR` (`total_budget_eur` en `config.json`) se exige como la tarifa y el
    diario, sin valor por defecto; ausente o inválido → `budget_not_configured` y código 2. La admisión suma el `eur`
    de todas las filas de `ledger.csv`, sin reinicio, más la misma reserva (`max_gpu_minutes` + sondeo + gracia). Se
    comprueba antes que el diario y el semanal, que no cambian (`exceeds_total_budget`, `total_budget`, periodo
    `total`). El total incluye el histórico del ledger del volumen: el valor de la plantilla es «gastado hasta hoy +
    autorizado».
  - **Ledger perdido:** si `ledger.csv` falta, está vacío o sólo tiene la cabecera y algún trabajo terminado pudo gastar
    (`gpu_minutes` > 0, no numérico o sin `result.json` legible), el worker no reclama nada y el motivo nombra el ledger.
    Remedio: restaurar `queue/ledger.csv` (ver «Cómo revertirla» de la enmienda de T-227). Una pérdida parcial (faltan
    filas) sigue sin detectarse: es el riesgo asumido en las enmiendas de T-220 y T-227.
  - **Lo que el ledger no mide:** el pod ocioso hasta la parada por inactividad, el arranque y la preparación. Por eso
    los topes van por debajo del máximo aprobado: para T-140, 14 €/día y 35 € en total frente a 15 y 40.
  - **Imagen:** `docker/Dockerfile.gpu` importa `cv2`, `torch` y `mlflow` al construir, tras el último `pip install` y
    sin tragarse el fallo (sin CUDA, que no existe al construir).
  - **Evidencia:** escenarios SC1–SC16 de `docs/designs/T-285.md`.
- **Evidencia:** escenarios SC1–SC14 de `docs/designs/T-161.md` y SC1–SC13 de `docs/designs/T-206.md`.
- **Cómo revertirla:** otra implementación con la misma CLI, el mismo `job.json` y el mismo `ledger.csv`; el
  estado es legible a mano.

## ADR-017 — `bench run`: suites en JSON, adaptadores registrados y taxonomía de estados (T-137)

- **Estado:** aceptada (diseño T-137, 2026-11-30).
- **Contexto:** el protocolo (§4) nombraba `benchmarks/suites/*.yaml`, pero el núcleo no tiene `pyyaml` y una
  dependencia de ejecución nueva es un cambio radical. `result.py` ya declaraba cinco estados sin regla para
  elegir entre ellos.
- **Decisión:**
  - Suite = `benchmarks/suites/<name>@<version>.json` (`padel-bench-suite/v1`), con manifiesto y spec por ruta
    relativa a la suite; la raíz de datos es un argumento (`--data-root`). Las tolerancias se **validan** contra
    las constantes implementadas (no se configuran); repeticiones de latencia fijas en 3. Mismo precedente que
    T-131 (spec/manifiesto) y ADR-016 (`job.json`).
  - `--model` es una ref de un registro (`padel.bench.adapters`); los adaptadores reales cargan pesos sólo con
    `model_card.load_weights` (ADR-013).
  - Estados, por prioridad: `invalid_leak` > `invalid_manifest` > `invalid_environment` (comprobado no
    reproducible: árbol sucio) > `incomplete` (falta algo para certificar: obligatorio de entorno, pHash) >
    `valid`. Entorno no medible = `null` explícito.
  - MLflow perezoso y sólo con URI explícita (`--mlflow-uri` o `MLFLOW_TRACKING_URI`); el JSON de resultado es la
    fuente de verdad.
- **Cómo revertirla:** pasar a YAML exige decidir `pyyaml` (usuario + `license-auditor`) y un lector que acepte
  ambos formatos.
- **Evidencia:** escenarios SC1–SC12 de `docs/designs/T-137.md`.

## ADR-018 — `bench run`: qué motivos alimentan cada estado frente a adaptadores reales (T-207)

- **Estado:** aceptada (diseño T-207, 2026-11-30). Amplía ADR-017 sin cambiar la lista de estados ni su prioridad.
- **Contexto:** la revisión de T-137 mostró resultados `valid` que no lo son: fuga declarada en `trained_on`,
  adaptadores de referencia elegibles como baseline, host con GPU declarada sin GPU, splits `train`/`val`, pesos
  que no casan con su ficha y coordenadas NaN puntuadas como fallos.
- **Decisión:**
  - `invalid_leak` (comprobado contaminado): además de `check_leaks`, una entrada de `model.trained_on` igual al
    `id`, `unit` o `video.sha256` de un clip del split evaluado, a `"<set>@<version>"` o a
    `"<set>@<version>:<split evaluado>"`. Igualdad exacta; un falso positivo por colisión falla cerrado.
  - `invalid_environment` (comprobado no atribuible): SHA-256 del fichero de pesos distinto del que declara el
    adaptador o del de su `model_card`. `model.weights_sha256` guarda el SHA medido.
  - `incomplete` (no certificable): `--host pc3080|runpod` sin GPU detectada; `--host` fuera de `KNOWN_HOSTS`;
    `kind = model` con `trained_on` vacío (entradas vacías o en blanco cuentan como ausentes); `split` distinto de
    `test`; pesos sin fichero o sin ficha válida.
  - Error (código 2, no se escribe resultado): coordenadas o confianzas no finitas o no numéricas de un adaptador,
    `trained_on` que no sea tupla/lista de `str`, o `kind` de adaptador ausente/incoherente.
  - El resultado añade `model.kind` (`reference` | `model`) y `checks: {baseline_eligible, deterministic}`;
    `baseline_eligible` = `status == "valid"` y `kind == "model"`, y `validate_result` rechaza lo contrario.
    El no determinismo sólo avisa.
  - El manifiesto se lee una vez: el `sha256` del resultado es el de los bytes parseados y verificados.
- **Cómo revertirla:** quitar un motivo exige otro ADR con la evidencia de que no deja pasar resultados falsos.
- **Evidencia:** escenarios SC1–SC13 de `docs/designs/T-207.md`.

## ADR-019 — `bench score` comparte la taxonomía de estados de `bench run` (T-210)

- **Estado:** aceptada (diseño T-210, 2026-11-30). Amplía ADR-017 y ADR-018 sin cambiar la lista de estados ni
  su prioridad.
- **Contexto:** `bench score` seguía la regla anterior a ADR-017 (cualquier motivo → `incomplete`): con el árbol
  sucio daba `incomplete` y `bench run` `invalid_environment`; un manifiesto que no verifica, `incomplete` frente a
  `invalid_manifest`. Dos estados para el mismo hecho.
- **Decisión:**
  - Un único sitio decide estado y texto de cada motivo: `result.git_checks` (árbol sucio → `invalid_environment`,
    sin commit → `incomplete`), `manifest.status_checks` (fuga → `invalid_leak`, problemas de `verify` y dataset →
    `invalid_manifest`, sin pHash → `incomplete`) y `result.split_reason` (split ≠ `test` → `incomplete`). Los
    usan `bench run` y `bench score`; la rama sin `checks` de `build_result` pasa también por `decide_status`.
  - Motivos propios de `bench score`: sin `--manifest` → `incomplete`; GT que no es etiqueta del split del
    manifiesto → `invalid_manifest`. Manifiesto ilegible → código 2 sin resultado, como `bench run`.
  - `bench score` no captura entorno: los motivos de entorno de ADR-018 (deps, host, GPU) no le aplican todavía.
- **Cómo revertirla:** volver a estados propios de `bench score` exige otro ADR que explique por qué el mismo
  motivo debe dar estados distintos.
- **Evidencia:** escenarios SC1–SC9 de `docs/designs/T-210.md`.

## ADR-020 — `gpuq` remoto: transporte SSH sin shell local, parada por inactividad desde el pod y retención por registro de subida (T-214)

- **Estado:** aceptada (diseño T-214, 2026-12-02). Aplica ADR-015 y ADR-016; no cambia la cola ni el ledger.
- **Contexto:** T-214 lleva `gpuq` al pod de RunPod: operarlo desde el Mac, pararlo cuando no hay trabajo y borrar
  las grabaciones propias a los 7 días (ADR-015). El criterio deja al diseño dónde vive la parada.
- **Decisión:**
  - **Transporte:** `gpuq remote …` en el Mac llama a `ssh`/`rsync` con argv en lista y `shell=False`; la orden
    remota se construye siempre con `shlex.join` (ssh la pasa al shell remoto). Una llamada por orden, sin
    reintentos; conexión imposible → código 3. Sólo stdlib (sin `paramiko`).
  - **Worktree por SHA:** con `repo` configurado, un trabajo con `commit` (40 hex) se ejecuta en
    `worktrees/<sha>`, preparado por un ayudante stdlib **dentro del grupo de procesos del trabajo** tras la
    compuerta de T-206: se cobra, se cancela y cuenta para `max_gpu_minutes`.
  - **Parada por inactividad desde el pod** (`gpuq autostop`), no desde el Mac: no depende de que el Mac esté
    encendido. Usa `RUNPOD_POD_ID` y la `RUNPOD_API_KEY` limitada al pod que inyecta RunPod; la clave personal
    se queda en la configuración remota del Mac. Inactiva = `running/` vacío y ningún pendiente reclamable; para
    con `gpu.lock` tomado y tras volver a comprobar, así que nunca interrumpe un trabajo. Sin configuración
    válida de minutos → 30 con aviso (falla hacia el lado barato).
  - **Retención:** por directorio de subida `data/own/<upload-id>/upload.json` con la hora de subida del pod
    (nunca el `mtime`, que `rsync -a` conserva del Mac); lo no registrado se registra al verlo por primera vez.
    Plazo constante de 7 días; nunca se borra fuera de `own_dir` ni se siguen enlaces.
  - Imagen publicable en GHCR por un workflow sólo manual (`workflow_dispatch`) con `GITHUB_TOKEN`.
- **Consecuencias:** con el pod parado no corre el barrido: un vídeo puede superar los 7 días en el volumen hasta
  el siguiente arranque. El tiempo inactivo (≤ N min por sesión) no entra en `ledger.csv`.
- **Cómo revertirla:** parar desde el Mac con el mismo `RunPodClient` y un sondeo por `gpuq remote status`; la
  cola y los formatos no cambian.
- **Enmienda (T-220, 2026-12-03): API v2 y parada confirmada.** `autostop` usa
  `POST https://api.runpod.io/v2/pods/{id}/action` con `{"action": "stop"}` (RunPod anunció la retirada de v1 para el
  2026-11-15) y sólo se da por parado tras un `GET` 2xx del pod con `status` en la lista cerrada `{EXITED}` (citas en
  `docs/designs/T-220.md`); lo demás cuenta como en marcha y se reintenta sin abandonar (60 s → 15 min) con `gpu.lock`
  suelto entre intentos. El cuerpo de ese `GET` no se registra. Sin verificar hasta T-162: los permisos de la clave
  limitada al pod. Residual: un trabajo reclamado entre un `stop` aceptado y la parada efectiva puede interrumpirse;
  se recupera como huérfano (ADR-016).
- **Enmienda (T-217, 2026-12-03): marcadores de actividad.** Una subida de `gpuq remote` crea
  `queue/activity/<id>.json` antes del `rsync` y lo retira al acabar; mientras está vigente, `autostop` no para. La
  caducidad la fija el pod (`GPUQ_ACTIVITY_TTL_MINUTES`, 120 por defecto, 360 como máximo) y lo ilegible o futuro
  cuenta como ausente (falla hacia el lado barato). La detección remota no usa marcador: va como trabajo de la
  cola (lock, presupuesto y ledger). Residual: un cliente muerto mantiene el pod hasta caducidad + inactividad, fuera
  del ledger. Cómo revertirla: quitar la consulta en `AutoStop._active`.
- **Enmienda (T-225, 2026-12-03): constancia antes del `POST`.** Un `stop` aceptado puede matar el contenedor antes del
  `GET`, así que `stopped_at` puede no escribirse nunca tras una parada correcta. `autostop.json` recibe
  `stop_requested_at`, `reason` e `idle_minutes` antes de cada `POST` y se conservan al rearrancar; «solicitada» no
  es «confirmada»: la prueba es eso más el pod en pausa en la consola. No poder escribirlo no impide parar.
- **Evidencia:** escenarios SC1–SC22 de `docs/designs/T-214.md`.

## ADR-021 — Conjuntos sólo de etiquetas y bootstrap por bloques para tracking sin rallies (T-132)

- **Estado:** aceptada (diseño T-132, 2026-12-09). Amplía ADR-008 y ADR-010 sin cambiar los estados ni su prioridad.
- **Contexto:** B-02 usa sólo las etiquetas de PadelTracker100 (`labels.zip`): no hay vídeo que hashear ni
  fotogramas para el pHash, y el spec de T-131 exige un `video` por clip. PT100 tampoco marca rallies, y el bootstrap
  de `padel.bench.stats` remuestrea rallies; recalcular IDF1/HOTA en cada remuestreo de ~50 000 fotogramas no cabe en
  CPU.
- **Decisión:**
  - Un clip de la spec puede tener `"video": null`; el manifiesto lo guarda así. Un clip sin vídeo sólo se congela sin
    pHash (`--no-phash`), así que todo resultado sobre ese manifiesto es, como mínimo, `incomplete` («manifiesto sin
    control pHash»): nunca `valid` ni `baseline_eligible`. La fuga por unidad se sigue comprobando; la de vídeo ignora
    los nulos. `video` nunca apunta a un fichero de etiquetas.
  - Sin rallies, el IC95 de tracking se calcula por bloques fijos de fotogramas (900 f en PT100; resto < medio bloque
    unido al anterior) con contribuciones aditivas por bloque: IDF1 exacto (coocurrencias sumadas y una biyección por
    remuestreo, igual que concatenar los bloques con los IDs), IDSW/MOTA por fotograma de la pasada completa, y HOTA
    con el emparejamiento de la secuencia completa (IC condicionado al alineamiento global, declarado como tal).
- **Consecuencias:** las cifras de B-02 sobre PT100 se publican pero, por la regla «un resultado no `valid` no se usa
  para decidir», no pueden decidir ADR-011 (T-180) mientras el conjunto sea sólo de etiquetas. T-140 necesitará un
  manifiesto nuevo con vídeo (versión nueva) para su pHash.
- **Cómo revertirla:** permitir `valid` sin pHash para conjuntos sin vídeo exige otro ADR con un control de fuga
  sustituto medido; volver al bootstrap por rallies, que el conjunto marque rallies.
- **Evidencia:** escenarios SC1–SC3 y SC15–SC17 de `docs/designs/T-132.md`.

## ADR-022 — Métricas de identidad por tramos continuos cuando la GT no tiene identidad continua (T-240)

- **Estado:** aceptada (diseño T-240, 2026-12-10). Amplía ADR-010 y ADR-021.
- **Contexto:** la GT de PT100 no trae identidad de jugador y tiene saltos de > 1,5 m entre fotogramas (cortes de
  cámara, repeticiones o errores de etiquetado). Tras cada salto cualquier identidad derivada es arbitraria, así que
  IDF1/HOTA/IDsw con biyección global miden la GT, no el tracker (control (f) de T-132: 0,34 frente a 0,99 por tramos).
- **Decisión:**
  - Un **tramo** es el intervalo maximal de fotogramas sin salto de la GT (> 1,5 m entre un fotograma con jugadores y
    el anterior con jugadores, crucen o no fotogramas vacíos). Los saltos se marcan en la identidad derivada.
  - Las métricas de identidad «por tramos» se calculan reetiquetando cada id de GT **y** de predicción como el par
    `(tramo, id)` y aplicando las fórmulas de siempre (`padel.bench.tracking`): equivale a una biyección independiente
    por tramo, pondera por detección y no cuenta como IDsw el cambio de id en un salto.
  - El IC95 sigue siendo el bootstrap por bloques de ADR-021 (bloques independientes de los tramos; condicionado a la
    biyección y al alineamiento de la secuencia completa). Las cifras globales se conservan sólo como referencia.
- **Consecuencias:** la métrica no ve un intercambio de identidad que coincida con un salto ni la identidad entre
  tramos; se declara en cada informe. Vale para cualquier GT con identidad sólo local (PT100 hoy; otra fuente sólo si
  mide sus saltos igual).
- **Cómo revertirla:** con una GT que traiga identidad continua (o un vídeo con el que auditar los cortes), se vuelve a
  la biyección global.
- **Evidencia:** escenarios SC1–SC6 de `docs/designs/T-240.md` (incluido el control negativo del PO).

## ADR-023 — Plazo de un paso del repartidor: renovable por progreso, con tope absoluto (T-246)

- **Estado:** aceptada (diseño T-246, 2026-12-11).
- **Contexto:** el repartidor cortaba cada paso a `ITER_TIMEOUT` (3600 s) desde el arranque. Las mediciones continuas
  de más de una hora (T-233, T-244) morían antes de terminar, el paso siguiente las repetía desde cero y la tarea
  quedaba apartada por «2 fallos con la misma huella»; hubo que entregarlas a mano.
- **Decisión:** `ITER_TIMEOUT` es el plazo **sin progreso** (el log del paso crece o cambia el estado git del carril);
  `STEP_MAX` (4 × `ITER_TIMEOUT` por defecto) es el tope absoluto. Un corte con commits nuevos en la rama de la tarea
  no cuenta como fallo; `MAX_CUTS` (6) cortes así seguidos apartan la tarea. Lo comprometido se retoma desde la rama
  de la tarea (común a todos los worktrees); no hay push fuera de `ship_pr.py`.
- **Alternativas descartadas:** tope mayor por fila (un paso colgado bloquearía el carril horas); entrega en dos
  fases con un ejecutor de trabajos de CPU desacoplado (estado y ciclo de vida nuevos); push de la rama en cada corte
  (segundo camino de push).
- **Consecuencias:** un paso colgado sin salida se corta como antes; uno que habla sin avanzar ocupa el carril hasta
  `STEP_MAX`. `dev_loop.sh` conserva su `ITER_TIMEOUT` absoluto. Las mediciones largas deben dar señales de vida
  (esperas de ≤ 10 min, salida sin búfer) y comprometer su resultado al terminar.
- **Cómo revertirla:** `STEP_MAX = ITER_TIMEOUT` devuelve el corte absoluto de antes.
- **Evidencia:** escenarios SC1–SC10 de `docs/designs/T-246.md` (control negativo contra d1a073d en SC1–SC3).

## ADR-024 — El gate de tests corre en paralelo con `pytest-xdist` (T-257)

- **Estado:** aceptada (diseño T-257, 2026-12-13).
- **Contexto:** `pytest -m "not gpu and not e2e"` corría en un proceso: 15–20 min por job de CI (tope de 30, con
  cancelaciones en `main` y en PR) y más de 10 min en local, por encima del plazo de una llamada Bash de `claude -p`
  dentro de `ship_pr.py`. Las dos esperas paraban el bucle.
- **Decisión:** `pytest-xdist` en el extra `[dev]` (MIT, sólo desarrollo) y `-n auto --dist worksteal` en `addopts`
  de `pyproject.toml`, para que CI, `ship_pr.py` y el hook `Stop` (que no se toca) corran igual. Los tests quedan
  obligados a ser independientes del proceso y del orden (invariante «Tests aislados entre procesos»).
- **Alternativas descartadas:** partir el job en una matriz de trozos (cambia los nombres de los checks requeridos y
  la protección de rama); subir el tope (no acorta nada); runners de pago (coste); abaratar tests cambiando semillas o
  fotogramas (cambia los oráculos medidos).
- **Consecuencias:** iterar sobre un fichero en local añade el arranque de los trabajadores (`-n 0` lo evita); un venv
  sin `xdist` falla cerrado (`doctor.py`, `lanes.py` lo detectan); los tests con reloj real corren con la máquina
  cargada y deben cumplir el invariante de topes. Con runners de 2 vCPU (repo privado) la ganancia baja a ~2×.
- **Cómo revertirla:** quitar `-n auto --dist worksteal` de `addopts` (la dependencia puede quedarse).
- **Evidencia:** escenarios SC1–SC10 de `docs/designs/T-257.md`.

## ADR-025 — Corrección geométrica retroactiva de intercambios entre compañeros, apagada por defecto (T-253)

- **Estado:** aceptada (diseño T-253, 2026-12-12; opción B del PO en el groom del 2026-12-13, diseño rehecho el
  2026-12-14). Amplía el invariante «Apariencia opcional en el tracker» **sólo si `swap_geo`**. (Se redactó como
  ADR-024; T-257 ocupó ese número en `main` antes y ésta pasa a 025.)
- **Contexto:** sólo la apariencia corrige un intercambio entre compañeros. Sin descriptores, dos compañeros que se
  cruzan a 0,15–0,3 m (un adelantamiento en el mismo carril, un cruce, la reaparición tras un hueco de los dos)
  heredan el error para el resto del partido. En F3b son 813 fotogramas de `origen` en las semillas 0–2. Causa: coste
  contra una predicción de velocidad constante con velocidad en EMA. Subir el suavizado rompe 12 tests.
- **Decisión:**
  - Mecanismo (`_geo_close`, sólo con `swap_geo=True`): al cerrar el episodio entre compañeros (también sin
    descriptores), y antes de la apariencia, se busca el punto de cambio `k`. Para cada identidad se ajusta a cada
    lado un polinomio de grado 2 por eje, con mínimos cuadrados ponderados por la covarianza de medida, en una ventana
    de 0,5 s. Se compara el coste de empalme del estado (posición, velocidad) en `k` con las etiquetas actuales y
    cruzadas. Se intercambia si la mejora es ≥ `swap_geo_margin` (4) y los dos estaban separados ≥ 0,3 m (cota de
    1σ) en los extremos de la ventana. La evidencia de apariencia se reetiqueta y la apariencia decide después como
    siempre.
  - **Apagada por defecto** (`swap_geo: bool = False`). Con la configuración por defecto la apariencia sigue siendo el
    único corrector de intercambios y la salida es la de antes de T-253 byte a byte.
- **Por qué apagada:** con una cámara y 2 px, a ≤ 0,15 m «se cruzan» y «se acercan y se dan la vuelta» sólo se
  distinguen por la aceleración, que la ventana no resuelve (límite de observabilidad, no de umbrales; medido en
  `docs/designs/T-253.md`). Encendida mejora mucho el agregado (F3b Σ 0–2 813 → 0, Σ 3–9 3255 → 720) pero empeora
  semillas sueltas fuera de F3b (adelantamiento a 0,15 m lejano 536 → 762; vueltas con frenada de 5 m/s²: semillas
  peor en 5 de 18 celdas). «Ninguna semilla peor» sigue siendo la vara de la configuración por defecto y el árbitro
  para cambiarla es movimiento real (B-02, T-258 y T-259), no el banco sintético.
- **Alternativas descartadas (medidas):**
  - Encendida por defecto con criterio agregado (opción A del PO): acepta regresiones sin dato real.
  - Cerrar la tarea y dejar los cruces a la apariencia (C): tira una mejora medida.
  - RSS de un ajuste conjunto: rompe «coinciden» y 24 tests.
  - Viterbi con dos Kalman: margen solapado con el ruido de las paradas.
  - Geometría con precedencia sobre la apariencia: 24 tests rojos.
  - Puertas por velocidad, por separación media, por margen mayor o por velocidad relativa: no separan (diseño).
  - `vel_smoothing` 0,8: rompe 12 tests.
- **Consecuencias:**
  - Por defecto nada cambia. Con `swap_geo=True` la salida sin descriptores es la de asignación más corrección
    geométrica, y `update()` es aún más provisional: la definitiva es `result()` (B-02 la medirá con T-258).
  - Con `swap_geo=True` hay límites conocidos fijados como techos por celda en un test (batería «límites
    conocidos»): una regresión ahí se ve, no se exige 0.
  - Coste de CPU sólo con `swap_geo=True` y al cerrar episodios: F3b 0,24 → 0,58 s.
  - Los umbrales salen del simulador; son provisionales hasta T-259.
- **Cómo revertirla:** quitar el parámetro y `_geo_close` (por defecto ya no actúa). Encenderla por defecto la decide
  T-259 con B-02 y cambia este ADR a «encendida por defecto».
- **Evidencia:** M1–M5, «Decisiones durante la implementación» y SC-a…SC-d de `docs/designs/T-253.md`.

## ADR-026 — Ampliación automática del sprint y reinicio de topes por decisión humana (T-260)

- **Estado:** aceptada (diseño T-260, 2026-12-14; pedida por el usuario en SCRUM-152). (Se redactó como ADR-025;
  T-253 ocupó ese número en `main` y ésta pasa a 026.)
- **Contexto:** el 2026-12-14 el repartidor estuvo aparcado de 02:22 a 09:25 con tareas elegibles en el backlog,
  porque todo lo abierto del sprint 24 esperaba a una persona y ampliar el sprint se trataba como decisión del
  usuario. Además, la fila 4 volvía a poner `needs-human` tras una decisión del usuario, porque los topes de QA y de
  revisión contaban toda la historia del PR.
- **Decisión:** (1) con todo lo abierto bloqueado por personas y elegibles sin `#human`/`#hold`, la foto sugiere la
  fila 22c y el PO amplía el sprint con hasta 3 de ellas sin pedir permiso (decisión delegada por el usuario);
  `snapshot.py --parked` le dice a la foto qué tareas tiene apartadas el repartidor. (2) Un comentario
  `HUMAN-DECISION <sha>` de una cuenta de `repo.humanAccounts` y sin la línea `harness-role:` (que
  `post_pr_comment.py` añade a todo comentario de rol y prohíbe escribir a mano) reinicia las cuentas de la fila 4.
  (3) Los avisos usan medios existentes: notificación, `BLOCKED.md` y un comentario del rol `sprint` en el PR.
- **Alternativas descartadas:** una etiqueta como decisión (cualquier rol la pone con `pr_labels.py`); distinguir por
  cuenta (equipo y dueño son la misma); que el repartidor edite el sprint (es del PO); un fichero de apartadas en
  `.harness/` (cada carril tiene el suyo).
- **Consecuencias:** el sprint puede crecer solo mientras haya backlog elegible; el PO deja constancia en `goal`. Una
  sesión interactiva con `gh api` aprobado por la persona podría fabricar una decisión: lo cerraría el guard (tarea
  aparte).
- **Cómo revertirla:** quitar la fila 22c de `decide` y vaciar `repo.humanAccounts`.
- **Evidencia:** escenarios SC1–SC10 de `docs/designs/T-260.md` (control negativo contra 399a768 en SC1 y SC5; por razonamiento sobre el código, no medido).

## ADR-027 — Comparación pareada de configuraciones sobre resultados `incomplete` sólo por falta de pHash (T-259)

- **Estado:** aceptada (diseño T-259, 2026-12-15; uso aceptado por el PO en el plan del sprint 25). Acota el invariante
  «Estados de `bench run` y `bench score`» («un resultado no `valid` no se usa para decidir») y ADR-021. (Si al
  integrar `main` el número está ocupado, se renumera, como pasó con ADR-025.)
- **Contexto:** B-02 sólo tiene etiquetas de PT100: sin vídeo no hay pHash y todo resultado es `incomplete` (ADR-021).
  T-259 debe decidir con B-02 si `swap_geo` se enciende por defecto. El pHash protege de la fuga entre splits (el
  mismo vídeo en dos); no dice nada de la diferencia entre dos configuraciones de un tracker que no se entrena con
  esos datos, medidas sobre las mismas entradas.
- **Decisión:** un resultado `incomplete` puede decidir **sólo** una comparación pareada entre configuraciones, y
  sólo si se cumplen todas: (1) el único motivo de `incomplete` es «manifiesto sin control pHash»; (2) los dos brazos
  salen del mismo commit (`git.sha` igual, `git.dirty` falso), del mismo manifiesto (`manifest.sha256`) y de las mismas
  entradas por celda (SHA-256 de las detecciones), con las mismas semillas; (3) sólo cambia la configuración
  declarada en el resultado; (4) la regla de decisión está escrita y probada antes de medir; (5) las cifras no se
  publican como línea base ni como calidad absoluta, y el diario lo declara. La comprobación es código
  (`padel.bench.b02.swap_geo_verdict`), no una lectura.
- **Alternativas descartadas:** esperar a un conjunto con vídeo (T-120/T-140: bloquea la decisión sin que el pHash
  aporte nada a una diferencia pareada); marcar los resultados `valid` (rompe ADR-021 y la taxonomía).
- **Consecuencias:** elegir un valor por defecto con F y M de PT100 es una selección sobre esos clips: una B-02
  posterior en F y M ya no mide de forma independiente esa decisión; la confirmación es con partidos propios (T-120).
  Nada cambia para `valid`, `baseline_eligible` ni para comparar trackers distintos.
- **Cómo revertirla:** quitar la excepción del invariante; las decisiones tomadas con ella se revisan con datos
  `valid`.
- **Evidencia:** escenarios SC-v5 y SC-m2 de `docs/designs/T-259.md`.

## ADR-028 — Arrastre del aire conocido y linealizado por tramo en la cadena de arcos, apagado por defecto (T-027)

- **Estado:** aceptada (diseño T-027, 2026-12-15; el PO eligió la opción A en el groom del 2026-12-15 y el criterio
  (c) de T-027 en el ROADMAP prescribe ya este arreglo). Amplía ADR-005 («arcos con sólo gravedad») y se apoya en
  ADR-012. (Si al integrar `main` el número está ocupado, se renumera.)
- **Contexto:** con arrastre cuadrático realista en el simulador (Cd 0,55, 57 g, 6,5 cm, ρ 1,2 → k = 0,0192 m⁻¹) el
  detector de T-003 cae a ~55 % de botes y ~95 falsos positivos en 80 golpes. Una aceleración horizontal libre por
  tramo recupera los botes pero no es identificable frente a la pared del fondo lejano: paredes 79–82 % y 16–17 FP
  (medido con prototipo, tabla en el diseño).
- **Decisión:** el ajuste admite un arrastre conocido `EventParams.drag_k` (0 por defecto). En cada tramo la rapidez
  se aproxima por su media ŝ (Simpson, con el ajuste anterior) y v̇ = −k·ŝ·v − g·ẑ, que es lineal y tiene solución
  cerrada: sin incógnitas nuevas (BIC y grados de libertad iguales). Se itera ŝ dos veces dentro de un núcleo numba
  nuevo con su referencia numpy; el núcleo de main no se toca y con `drag_k = 0` el detector es el de main bit a bit.
  k vive en `padel.court` (`BALL_DRAG_K`), no en `padel.sim`. Se publica lo mismo que en ADR-005: ŝ y c son internas.
- **Alternativas descartadas:** aceleración libre horizontal o 3D por tramo (absorbe `back_far`), arrastre conocido
  más aceleración libre (ídem), arrastre exacto no lineal (ajuste iterativo no lineal, más CPU y sin solución cerrada).
- **Consecuencias:** supone k conocido. Medido con k del modelo a ±25 % del real: botes ≥ 95 % y paredes ≥ 85 %, pero
  12–15 FP. Encenderlo por defecto exige medida con vídeo real (tarea nueva al cerrar T-027). CPU medida 0,33–0,37 s
  por golpe con arrastre (≤ 0,5 de T-028).
- **Cómo revertirla:** `drag_k = 0` (ya es el defecto); quitar `fit_chain_drag_kernel` y su despacho.
- **Evidencia:** tabla «Base medida: prototipo del TL» y escenarios SC5–SC10 de `docs/designs/T-027.md`; cifras
  definitivas en `docs/progress/T-027.md`.

## ADR-029 — Reproductor web estático abierto desde `file://`; Playwright sólo en el extra `e2e` (T-053)

- **Estado:** aceptada (diseño T-053, 2026-12-16). (Si al integrar `main` el número está ocupado, se renumera.)
- **Contexto:** el informe JSON de T-015 necesita verse junto al vídeo del partido sin servidor (fase personal), sin
  dependencias de ejecución nuevas y sin red. La CLI que sirva la página es de T-033; la revisión del marcador
  (ADR-009) irá encima de esta página.
- **Decisión:** página estática propia en `web/report_player/` (HTML, JS clásico y CSS, sin framework, sin build,
  sin CDN) que se abre desde `file://`: el informe y el vídeo entran por `<input type="file">` (nunca `fetch`), el
  vídeo por URL `blob:`. Sólo lee el JSON y formatea como `report_md` (mismos decimales, coma, «—» ⇔ `null`, mismo
  redondeo que `format` de Python). Los tests de navegador usan `playwright` (Apache-2.0) sin el plugin
  `pytest-playwright`, en un extra `[e2e]` propio (ni `dependencies` ni `dev`: CI no lo instala), con
  `@pytest.mark.e2e` y fuera del gate; un test sin navegador sí del gate fija lo comprobable sin Chromium (sin URL
  http(s), sin API de red, constantes de formato iguales a `report_md`).
- **Alternativas descartadas:** framework con build (React/Vite: dependencias de Node y paso de compilación);
  módulos ES (Chromium los bloquea desde `file://` por CORS); `fetch` del JSON (mismo bloqueo); servir con
  `http.server` (es T-033); `pytest-playwright` (arrastra `pytest-base-url` y `python-slugify` → `text-unidecode`, con
  licencia a auditar, por fixtures que caben en 30 líneas); Selenium (driver aparte).
- **Consecuencias:** CI no corre los e2e: QA los corre con `.venv/bin/pytest -m e2e` y la deriva de formato frente a
  `report_md` la vigila en el gate el test de constantes; Chromium se descarga fuera del repo con
  `.venv/bin/playwright install chromium` (sin él, los e2e fallan, nunca se saltan). Si `report_md` cambia una
  cabecera, un decimal o una frase fija, el gate obliga a cambiar la página en el mismo PR.
- **Cómo revertirla:** borrar `web/report_player/`, sus tests y el extra `e2e`; nada del análisis depende de ella.
- **Evidencia:** escenarios SC-G1–SC-G5 y SC-A1–SC-C4 de `docs/designs/T-053.md`.
- **Enmienda (T-284):** las vistas gráficas que no están en el Markdown son una excepción declarada a «formatea como
  `report_md`»; sus reglas están en ADR-036.

## ADR-030 — Cortes de vídeo por rally: etapa de exportación con ffmpeg re-codificando (T-264)

- **Estado:** aceptada (diseño T-264, 2026-12-16). (Si al integrar `main` el número está ocupado, se renumera.)
- **Contexto:** se quiere un clip por rally con margen, a ±1 fotograma, sin romper la separación detect / analyze
  (el análisis no abre vídeo) y sin dependencias nuevas.
- **Decisión:** módulo `padel.clips` fuera de `analytics`/`tracking` (etapa de exportación: lee los rallies ya
  segmentados y el vídeo; `analytics` nunca lo importa). Fotograma de un instante = `floor(t·fps + ½)` con el fps
  exacto de `probe`; longitud del vídeo con `ffprobe -count_packets` (sólo demuxa). Cada clip con el binario `ffmpeg`
  del sistema (ADR-014): búsqueda de entrada a medio fotograma antes del primero, `-frames:v` exacto, re-codificado
  (`libx264` por defecto, configurable) y audio opcional recortado con `atrim`; argv en lista, sin shell, con `cwd`
  en el directorio de salida; tras cada clip se comprueba su número de fotogramas. Índice `clips.json` determinista
  (sin hora, host ni la ruta de salida) con la orden exacta de cada clip; sin ffmpeg se escribe sólo el plan.
- **Alternativas descartadas:** `-c copy` (empieza en el fotograma clave anterior: no cumple ±1); filtro
  `select=between(n,…)` (decodifica desde el principio en cada clip: inviable en un partido de 90 min); PyAV u OpenCV
  (dependencia nueva, ADR-014); `-t` para recortar el audio (perdía el último fotograma de vídeo, medido).
- **Consecuencias:** cortar re-codifica (CPU, segundos por clip a 1080p) y exige un ffmpeg ≥ 5.1 con el codificador
  pedido; `libx264` es GPL dentro del binario, que no se enlaza: su licencia se revisa al empaquetar (ADR-014).
- **Cómo revertirla:** borrar `padel.clips`, `count_frames`, el subcomando `padel clips` y sus tests; nada del
  análisis depende de ellos.
- **Evidencia:** sonda del diseño (32/32 cortes exactos a 25 y 30000/1001 fps) y escenarios SC1–SC7 de
  `docs/designs/T-264.md`.

## ADR-031 — Distorsión radial de la lente: modelo de división de un parámetro y homografías en el espacio sin distorsión (T-269)

- **Estado:** aceptada (diseño T-269, 2026-12-17). (Si al integrar `main` el número está ocupado, se renumera.)
  **Enmendada por ADR-034** (T-271): el refinado por líneas también reajusta `k1` cuando la entrada lo trae ≠ 0.
- **Contexto:** la cámara gran angular de un club curva las líneas de la pista; la homografía plana deja 36 cm de
  error de reproyección con 10 clics. Un prototipo del usuario con un modelo de división de un parámetro lo bajó a
  10 cm. Hace falta un modelo de lente sin OpenCV en el núcleo y sin romper ninguna calibración existente.
- **Decisión:** `CourtCalibration` gana `k1: float = 0.0`. Modelo de división con centro `c = (W/2, H/2)` (el mismo
  punto principal que supone `camera()`) y radio normalizado por la media diagonal `s = hypot(W, H)/2`:
  `p_u = c + (p_d − c)/(1 + k1·r_d²)`, `r_d = |p_d − c|/s`; la inversa es cerrada (raíz estable de una cuadrática), sin
  iteraciones. Una sola implementación (`undistort_points`/`distort_points` en `court.py`) compartida por la
  calibración y por `padel.sim` (ground truth). Las homografías y la cámara derivada viven en el espacio **sin
  distorsión**; `to_court` quita la distorsión antes de `H_img2court` y `to_image` la pone después de `H_court2img`.
  `|k1| < 1` (toda la imagen, `r_d ≤ 1`, queda en la rama monótona) y `k1 ≠ 0` exige `image_size`. Con `k1 == 0` el
  código toma el camino de antes sin una sola operación más (bit a bit igual). `k1` se ajusta en `from_points
  (distortion=True)` minimizando el error medio de reproyección en píxeles (escalar acotado; `H` por DLT para cada
  `k1`) y sólo se queda si mejora la validación dejando uno fuera frente a `k1 = 0`; si no, `k1 = 0` (calibración
  idéntica a la de la homografía sola).
- **Alternativas descartadas:** OpenCV `calibrateCamera` / modelo de Brown-Conrady (dependencia de ejecución en el
  núcleo, varios coeficientes no identificables con 6–12 clics de un plano); polinomio `1 + k·r²` en el sentido
  directo (su inversa necesita iterar); objetivo en metros como el prototipo (pesa de más las esquinas lejanas, donde
  1 px son muchos cm: más varianza en `k1` medida en la sonda); quedarse siempre con el `k1` ajustado (con `k1 = 0`
  en la cámara empeoraba el suelo > 0,5 cm en 5 de 50 semillas, frente a 2 de 50 con la selección).
- **Consecuencias:** quien aplique `H_img2court`, `H_court2img` o `camera()` directamente a píxeles reales está mal
  con `k1 ≠ 0`: hoy lo hacen el tracker de jugadores (`_ground_P`, `_template_bbox`), la pelota (`calib.camera()` en
  `ball.py`, `ball_events.py`), `bench/b02` y el refinado/monitor de T-111. T-269 no los adapta: el refinado y el
  monitor fallan cerrados con `k1 ≠ 0`, y el resto queda para tareas propuestas en `docs/designs/T-269.md`. La CLI
  lo avisa al escribir un `k1 ≠ 0`. Un `calib.json` con `k1` sólo vale para su resolución (`c` y `s` dependen de ella).
- **Cómo revertirla:** no pasar `--distortion` (o poner `k1 = 0` en el `calib.json`) devuelve el comportamiento
  anterior; quitar el campo y las dos funciones no toca nada más.
- **Evidencia:** sondas del diseño en `docs/designs/T-269.md` (cámara de T-034 con `k1 = −0,45`: suelo 2,2–3,7 cm
  con corrección frente a 33,9–35,4 cm sin ella; ida y vuelta 5·10⁻¹³ px) y escenarios SC1–SC10.

## ADR-032 — B-01 y B-03 en el PC propio con la RTX 3080 (Windows nativo, SSH por Tailscale); B-04 sigue en RunPod

- **Estado:** **aceptada** (decisión humana del 2026-12-17). Sustituye en parte a ADR-015.
- **Contexto:** ADR-015 llevó toda la GPU de la fase 0 a RunPod y aplazó el PC. T-162 (el despliegue de `gpuq` en el
  pod) sigue `[~]`, y con ella T-134 (B-01) y T-140 (B-03). El 2026-12-16/17 el usuario detectó jugadores en dos
  vídeos propios con su RTX 3080 (RF-DETR M a ~70 fps sobre 1080p) y dejó el PC accesible desde el Mac: OpenSSH de
  Windows, puerto 22 abierto sólo a la red de Tailscale (`100.64.0.0/10`), acceso sólo con la clave del Mac y sin
  contraseña, y el PC sin suspensión mientras está enchufado.
- **Decisión:**
  - Host `pc3080`: el PC del usuario con la **RTX 3080 de 10 GB**, **Windows nativo** (no WSL2), alcanzado desde el
    Mac por **SSH sobre Tailscale**. El nombre del equipo, el usuario y las rutas viven en la configuración remota
    ignorada por git, nunca en el repo.
  - **B-01 (T-134) y B-03 (T-140)** pueden medirse en `pc3080`, con `host: pc3080` en el resultado
    (`BENCHMARK_PROTOCOL.md`). Son benchmarks de **precisión**: la GPU no cambia AP ni F1 (salvo la variación numérica
    que el protocolo ya admite), sólo el tiempo. Los de entrenamiento (B-03) ajustan el lote a 10 GB de VRAM y lo
    anotan.
  - **B-04 (T-135) sigue en la RTX 4090 de RunPod** (ADR-015): mide velocidad, que depende de la tarjeta.
  - **Sin `gpuq` en el PC** en esta fase: un trabajo a la vez, lanzado por SSH por un script versionado (T-272) que
    el bucle ejecuta con `.venv/bin/python` (sin `ssh` directo). Si el PC está apagado o no responde, el paso termina
    `blocked` con el motivo; nada se reintenta solo ni se reencola.
  - **Sin presupuesto:** el PC no tiene coste por hora (`eur_per_gpu_hour = 0` en el resultado).
  - **Datos en el PC:** PadelVic, PadelTracker100 y las grabaciones propias pueden estar en el PC (ya lo permitía
    «sólo en el Mac y el PC propios» de `DATASET_INVENTORY.md`). El régimen de licencia no cambia: todo modelo o cifra
    derivada de PadelVic o de fotogramas de PT100 sigue siendo `research_only`.
- **Alternativas descartadas:** esperar a T-162 (bloqueada desde el 2026-12-02 y con coste por hora); WSL2 con
  Tailscale dentro (opción A de `GPU_EXECUTION.md`: más piezas que mantener para un trabajo a la vez); mover también
  B-04 al PC (sus cifras no valdrían para el producto en la nube).
- **Consecuencias:** T-134 y T-140 dejan de depender de T-162 y pasan a depender de T-272 (runner del PC y PadelVic
  descargado). T-135 sigue dependiendo de T-162. Las cifras de VRAM de B-01/B-03 son las de 10 GB: un modelo que no
  cabe en el PC se declara `incomplete` con el motivo, no se descarta. El PC sólo trabaja si está encendido.
- **Cómo revertirla:** volver a poner T-162 como dependencia de T-134 y T-140; los resultados medidos en `pc3080`
  siguen siendo válidos porque declaran su host.
- **Enmienda (2026-12-21, T-140): `wasb@576x1024` del pliegue FM se entrena en RunPod. Propuesta: sin efecto hasta el
  `HUMAN-DECISION` del usuario en el PR** (es la misma decisión que la enmienda de ADR-015, que fija datos, gasto y
  ejecución).
  - **Qué cambia:** de B-03 (T-140), sólo el entrenamiento de `wasb@576x1024` en FM sale de `pc3080` y va a un pod de
    RunPod (`--host runpod`, `TRAIN_HOST`). Sigue valiendo para B-03 todo lo demás de este ADR: el resto de modelos, y la
    evaluación de todos (también la de `wasb@576x1024`, que se hace en `pc3080` con los pesos traídos del pod), siguen en
    `pc3080`; B-01 también.
  - **Por qué:** una sonda anterior midió 14 949 MB de VRAM con lote 8 a 576×1024 (diseño de T-140), más que los 10 GB de la 3080.
  - **Resultado:** declara `host: runpod` para ese entrenamiento y el gasto de `ledger.csv`; el resto conserva
    `eur_per_gpu_hour = 0`.
  - **Cómo revertirla:** entrenarlo en `pc3080` con el lote que quepa (`TRAIN_HOST` a `pc3080`).
- **Enmienda (T-319, 2026-12-31): WSL2 también, sólo para medidas de CPU** (ADR-050). La GPU sigue en Windows nativo y por
  `pc3080.py`; no se instala Tailscale ni `sshd` dentro de Linux.

## ADR-034 — El refinado por líneas reajusta `k1` junto con la homografía si la calibración ya trae distorsión (T-271)

- **Estado:** aceptada (decisión del PO en el groom de T-271 y diseño T-271, 2026-12-17). Enmienda ADR-031. (El 033
  es el de T-270, ya en `main`.)
- **Contexto:** ADR-031 ajusta `k1` sólo en `from_points` con 6–12 clics. Con clics de σ = 3 px ese `k1` sale entre
  −0,39 y −0,58 para una lente de −0,45 (semillas 0–9), y una homografía no endereza la curvatura que sobra: el
  refinado por líneas con `k1` fijo dejaba 20,00 / 3,15 / 10,77 cm en 3 de 5 semillas (criterio < 2 cm). Las líneas
  pintadas dan miles de muestras a lo largo de toda la imagen y miden la curvatura mucho mejor que los clics.
- **Decisión:** `refine_calibration` con una calibración de entrada `k1 ≠ 0` ajusta 9 parámetros en el mismo
  `least_squares` Huber (los 8 de la homografía y `k1`): muestras y medida en píxeles reales sobre las líneas curvas,
  residuo = distancia a la recta en el espacio sin distorsión dividida por la ganancia local de la lente (píxeles
  reales). `k1` va acotado a `±K1_BOUND` (0,9, de `court.py`) y un `k1` de entrada o final con
  `|k1| > K1_BOUND − 0,001` falla cerrado (`ok=False`, devuelve la calibración de entrada). Con `k1 = 0` en la entrada
  no se libera `k1`: el camino de T-111, bit a bit. La calibración devuelta lleva `H` y `k1` del mismo ajuste; la de
  entrada no se toca. `from_points` sigue siendo quien decide si hay distorsión (validación dejando uno fuera) y su
  diagnóstico (`radial_fit`) sigue describiendo los clics. El monitor de cámara movida no ajusta `k1`.
- **Alternativas descartadas:** `k1` fijo (lo que pedía la tarea: no cumple (a), tabla en `docs/designs/T-271.md`);
  liberar `k1` también con `k1 = 0` en la entrada (rompería «`k1 = 0` bit a bit» y deja al refinado decidir que hay
  lente sin la validación de los clics); ajustar `k1` en otra etapa después de la `H` (mismo coste de código, dos
  óptimos alternos en lugar de uno); quitar la distorsión a la imagen y ajustar sobre ella (remuestrea, rompe el
  ancho y el contraste de las líneas y cuesta por fotograma en el monitor).
- **Consecuencias:** una calibración refinada puede tener un `k1` distinto del de `from_points`; quien guarde la
  refinada guarda ese `k1`. Con una lente real que no sea de división de un parámetro, `k1` libre absorbe parte del
  error del modelo (mejor ajuste en el suelo, no una medida de la lente). Una calibración con `k1 = 0` sobre una
  lente con distorsión no mejora por refinar: hay que calibrar con `--distortion`.
- **Cómo revertirla:** fijar `p[8] = 0` (8 parámetros) en el camino con lente devuelve el refinado con `k1` fijo; con
  `k1 = 0` nada cambia.
- **Evidencia:** sondas en `docs/designs/T-271.md` (con `H` y `k1` libres: 0,25–0,65 cm en las semillas 0–4, también
  con señuelos y con clics σ = 6 px; `k1` final a ±0,0002 del verdadero) y escenarios SC1, SC2, SC6 y SC9.

## ADR-033 — El análisis quita la distorsión una sola vez, a la entrada, y trabaja con una calibración «vista» sin lente (T-270)

- **Estado:** aceptada (diseño T-270, 2026-12-17).
- **Contexto:** con `k1 ≠ 0` (ADR-031) sólo `to_court`/`to_image` aplican la lente; el tracker de jugadores (plantilla,
  punto de fuga, cámara recuperada), el modelo balístico de la pelota (`cam.P`, rayos `K⁻¹·uv`), el juez de saque y
  B-02 trabajan con la cámara pinhole y estaban mal sobre píxeles reales.
- **Decisión:** `tracking.lens_input.prepare(frames, calib, image_size)` es la única entrada del análisis: comprueba la
  resolución (también con `k1 = 0`), quita la distorsión a pelota, keypoints y cajas (caja = envolvente exacta con 8
  candidatos; lados recortados en píxeles reales fijados al «marco», la envolvente del fotograma sin distorsión; fuera
  del dominio = pérdida contada) y devuelve la vista `CourtCalibration.undistorted()` (misma `H`, `k1 = 0`, campo
  `lens` no persistido). Con `k1 = 0` devuelve los mismos objetos. Los consumidores de detecciones rechazan `k1 ≠ 0`.
  El tracker sólo consulta la lente para el borde (igualdad con el marco), para la plantilla (se distorsiona, se recorta
  en píxeles reales y pasa por la misma transformación que la caja observada) y para `meas_noise_px` (píxeles reales).
- **Alternativas descartadas:** que cada consumidor use `to_court`/`to_image` (habría que reescribir el modelo
  balístico y la plantilla, que usan la cámara pinhole entera); decidir los bordes con `EDGE_PX` en el espacio sin
  distorsión (con `k1 > 0` confunde cajas a 1–1,6 px del borde); recortar la plantilla en el espacio sin distorsión
  (sonda: 60 cm de error sólo con bbox frente a 2,8 cm); marcar los lados recortados con un campo nuevo de
  `PlayerDetection` (toca el tipo compartido y `detections.jsonl`).
- **Consecuencias:** los píxeles de salida del análisis (cajas de `PlayerTrack`, `uv` de pelota, `bounce_uv`) están en
  el espacio sin distorsión cuando `k1 ≠ 0`; los umbrales en píxeles de la pelota (`max_jump_px`) también (límite
  anotado: en las esquinas valen más metros). Una vista no se guarda (`save` falla). El refinado por líneas y el monitor
  siguen fallando cerrados con `k1 ≠ 0` (T-271) (hasta T-271, ADR-034).
- **Cómo revertirla:** quitar `prepare` y las guardas devuelve el comportamiento de T-269; con `k1 = 0` nada cambia.
- **Evidencia:** sondas del diseño en `docs/designs/T-270.md` (jugadores +0,21 cm frente a `k1 = 0`, control sin
  corregir 30 cm; botes 2,08 frente a 1,69 cm con el mismo recall; B-02 nivel medio con el mismo IDF1 en 5 semillas).

## ADR-035 — Golpes por audio: módulo `padel.audio` del lado detect, flujo espectral + regresión logística en numpy (T-141)

- **Estado:** aceptada (diseño T-141, 2026-12-18). (Si al integrar `main` el número está ocupado, se renumera.)
- **Contexto:** B-05 pide medir si el audio da los instantes de golpe (Decorte, 11 torneos con audio) sin GPU y sin
  dependencias nuevas, como fuente para T-021/T-026.
- **Decisión:** `padel.audio` (numpy/scipy) es una pieza de la etapa detect que corre en CPU: decodifica el audio con
  el binario `ffmpeg` (ADR-014) alineado al tiempo del vídeo; `analytics`/`tracking` no lo importan. Método: candidatos
  por flujo espectral logarítmico normalizado por clip y un clasificador logístico (IRLS con L2) sobre rasgos relativos
  del candidato (bandas, centroide, ataque, caída, cola, cresta, vecinos); línea base sin entrenamiento = el mismo flujo
  con umbral y refractario elegidos en entrenamiento. Métrica de ventanas uno a uno con cardinalidad máxima por rally
  (`padel.bench.windows`). Audio sintético con señuelos (`padel.sim_audio`) sólo para tests.
- **Alternativas descartadas:** librosa/madmom o una red (dependencias nuevas, y madmom con licencia no comercial en sus
  modelos); GBM (fuera de numpy/scipy); desfase global aprendido (no aporta con TP = ventana ±50 ms).
- **Consecuencias:** los modelos entrenados con Decorte son `research_only` y no entran en el repo; si el veredicto
  es «viable», escribir golpes por audio en `detections.jsonl` es otra tarea (campo opcional, con migración y test).
- **Cómo revertirla:** borrar `padel.audio`, `padel.sim_audio`, `padel.bench.windows` y sus tests; nada más depende de
  ellos.
- **Evidencia:** escenarios SC1–SC16 de `docs/designs/T-141.md` y el diario `docs/progress/T-141.md`.

## ADR-036 — Vistas gráficas en el reproductor web: excepción declarada a «lo presenta como `report_markdown`» (T-284)

- **Estado:** aceptada (diseño T-284, 2026-12-21). (Si al integrar `main` el número está ocupado, se renumera.)
- **Contexto:** ADR-029 hace del reproductor un espejo del Markdown (mismas cifras, mismos decimales, nada calculado
  en JS). El mapa de calor de T-012 (`occupancy.grid_s`, 800 celdas por jugador) no cabe en el Markdown y necesita
  colores y posiciones que el Markdown no tiene; se quiere ver sin abrir la puerta a cifras calculadas en JS.
- **Decisión:** se admiten vistas gráficas sólo en la página, con estas reglas (invariante «Reproductor web del
  informe»): leen sólo el JSON; cada valor dibujado se expone en el DOM tal cual (`data-s = String(v)`); todo texto
  con una cifra es una hoja del JSON formateada con `formatNumber` y decimales declarados en un bloque de constantes
  de la página que el gate lee (`<map-constants>`); los extremos de la escala se eligen entre los valores (mapa de
  calor: el menor > 0 y el mayor de los cuatro jugadores, escala común) y nunca se calculan; JS sólo calcula
  posiciones y colores, que no se enseñan como cifras (rampa lineal entre dos colores con cada canal no creciente: a
  más valor, nunca más claro); 0 = sin pintar; `null` = «No disponibles» con su motivo, nunca un dibujo vacío; la
  pista en el sistema de coordenadas del informe (mitad cercana abajo, `x = 0` a la izquierda, red en el centro, sin
  reflejar). Las cifras que se pueden tabular (aquí `zones_s`) sí van también al Markdown con paridad exacta. Se
  dibuja con `<div>` en una rejilla CSS.
- **Alternativas descartadas:** SVG (crear sus elementos pide la URI `http://www.w3.org/2000/svg`, contra la regla de
  ningún `http://` en la página); canvas (no expone cada celda en el DOM para comprobarla); mapa también en el Markdown
  (fuera del alcance pedido); escala por jugador (impide comparar a los cuatro); extremos calculados (percentiles).
- **Consecuencias:** la página valida más que `validate_report` en lo que dibuja (forma `ny × nx` y valores ≥ 0 de
  `grid_s`); una vista gráfica nueva (golpes de T-277, perfil de T-265) sigue estas mismas reglas o pide otro ADR.
- **Cómo revertirla:** quitar el mapa de `player.js`/`player.css` y sus tests e2e; la tabla de tiempos del Markdown
  y de la página no depende de él.
- **Evidencia:** escenarios SC1–SC9 de `docs/designs/T-284.md`.
- **Enmienda (T-305, 2026-12-27, decisión del usuario):** el mapa de calor deja de enseñar el partido entero sin plegar.
  Dibuja el mapa de juego del informe 1.2 (`players.P.play.map.grid_s`): sólo el tiempo dentro de los puntos y con la
  mitad lejana girada 180° sobre la cercana, para que la derecha del jugador siga siendo su derecha. El dibujo sigue
  siendo la pista entera (red en el centro, `x = 0` a la izquierda), ahora con las 8 líneas de `COURT_LINES`: el calor
  va en la mitad de abajo y la de arriba lleva sólo líneas, sin celdas, con una nota que lo explica. Las líneas son
  geometría fija copiada en las constantes de la página (un test del gate la compara con `COURT_LINES`), de dos tonos
  para contrastar ≥ 3:1 con toda la escala, y dejan pasar el puntero. Sustituye a «sin reflejar». El giro y el filtro
  se calculan en `padel.analytics.play_map`, nunca en JS; las demás reglas de esta ADR siguen igual, con la escala
  común sobre los mapas de juego. Se descartan la opción de ver el calor sin plegar y dibujar sólo una mitad de la
  pista (el usuario pidió la pista entera con sus líneas); los tiempos por mitad siguen en la tabla por mitad y zona y
  en `occupancy`. Un informe 1.0 o 1.1 no trae el dato y enseña un aviso, no el mapa antiguo. Para revertirla: volver
  a dibujar `occupancy.grid_s`, que no cambia. Evidencia: `docs/designs/T-305.md`.
- **Enmienda (T-310, 2026-12-29):** la rampa entre los dos colores deja de ser lineal en los segundos y pasa a ser
  logarítmica entre los mismos extremos elegidos (el menor > 0 y el mayor de los cuatro). Con la lineal, más del 92 % de las
  celdas caía en una franja de 10 puntos de claridad en los 10 partidos simulados; con la logarítmica, el 42 % como mucho.
  Como «el doble de oscuro» ya no es «el doble de tiempo», la leyenda enseña además colores intermedios, cada uno el de una
  celda que existe y con sus segundos: sigue sin calcularse ninguna cifra. Se descartan las potencias (1/2, 1/3 y 1/4 no
  separan bastante) y los cuantiles (hay que calcularlos). Para revertirla: `t = v / vmax`. Evidencia:
  `docs/designs/T-310.md`.

## ADR-037 — Visor de benchmark de detección: clasificación en Python, página estática que sólo presenta y salida fuera del árbol versionado (T-273)

- **Estado:** aceptada (diseño T-273, 2026-12-21). (Si al integrar `main` el número está ocupado, se renumera; la
  rama de T-140 trae su propio ADR-036, que también tendrá que renumerarse.)
- **Contexto:** se quiere mirar fotograma a fotograma en qué falla un detector de pelota (B-03) y, con cajas, uno de
  jugadores (B-01), sobre vídeos de PT100 que son `research_only` (fotogramas de TV): nada por fotograma puede entrar
  en el repo. La regla de fallo ya existe (`padel.bench.ball`, `d ≤ τ` normalizada a 1080p) y la lista tiene que casar
  exactamente con `ball_counts`. El lector de `*_ball.json` de T-140 (`bench/pt100_ball.py`) vive sin mergear.
- **Decisión:**
  - Dos piezas: un generador Python `padel.bench.viewer` (`python -m padel.bench.viewer`, stdlib + numpy) que lee GT
    (`detections.jsonl` o `*_ball.json`) y predicción (`detections.jsonl`, el contrato de `bench run`), alinea como
    `bench score`, clasifica cada fotograma a cada τ y escribe un JSON columnar de esquema cerrado
    (`padel-bench-viewer/v1`); y una página estática `web/bench_viewer/` como la de ADR-029 (sin red, sin build,
    ficheros por selector, vídeo por `blob:`) que dibuja con `<div>` y sólo presenta.
  - Las τ se fijan al generar (por defecto 4, 8 y 15; inicial 8); la página elige entre ellas. Ninguna regla en JS.
  - Fotograma → tiempo con el `fps` de la cabecera; salto al centro del fotograma, `(k + ½)/fps`; centro de píxel en
    `(u, v) = (j, i)`; escala a la caja de contenido del `<video>`; proporción distinta (> 1 %) → error.
  - La salida se escribe sólo fuera de todo repo git o en una ruta que git ignora (`check-ignore` sin `--no-index`);
    sin git, rechazo. Sin rutas absolutas, hora ni host: misma entrada, mismos bytes.
  - Lector de `*_ball.json`: copia privada y provisional en el visor con las reglas de T-140 al pie de la letra; al
    mergear T-140 el único lector es `pt100_ball.load_ball` y ese PR quita la copia (un test de la API pública del
    visor, con resultados escritos a mano, prueba que no cambia nada).
- **Alternativas descartadas:** clasificar en JS (segunda copia de la regla, fuera del gate); ampliar
  `web/report_player/` (su contrato es ser espejo del Markdown del informe, ADR-029); servir con `http.server` (T-033);
  vídeo anotado en Python con OpenCV o ffmpeg (escribe píxeles de PT100 y mete OpenCV fuera de `detection/`); HTML
  autocontenido con los datos dentro (copia la página en cada salida); canvas o SVG para dibujar (canvas no se
  inspecciona en el DOM y permite sacar píxeles; SVG pide la URI `http://www.w3.org/2000/svg`, ADR-036); importar o
  copiar `pt100_ball.py` con su nombre (choca con la rama de T-140); subcomando en `cli.py` (también lo toca T-140).
- **Consecuencias:** cambiar de τ fuera de las generadas obliga a regenerar el JSON; el supuesto «vídeo de fps
  constante que empieza en el fotograma 0» no se puede comprobar desde la página; los e2e (Playwright, extra `e2e`)
  no corren en CI, como los de ADR-029; las predicciones de T-140 sólo se abren si se escriben en `padel-detections`
  v1.
- **Cómo revertirla:** borrar `padel/bench/viewer.py`, `web/bench_viewer/` y sus tests; nada del análisis ni del
  benchmark depende de ellos.
- **Evidencia:** escenarios SC1–SC13 de `docs/designs/T-273.md`.

## ADR-038 — Fusión de golpes por audio y trayectoria: paso opcional en `tracking` que confirma, afina y rescata, nunca borra (T-037)

- **Estado:** propuesta (diseño T-037, 2026-12-21, `listo` tras el groom del PO de la fila 5: el umbral cero de (d)
  cuenta sólo los golpes que la fusión crea o mueve). Si al integrar `main` el número está ocupado, se renumera.
- **Contexto:** `track_ball` encuentra uno de cada cuatro golpes en rallies simulados con pérdidas (R 0,25, P 0,66 en
  0–19). T-141 da onsets de audio con un error de ~1,5 ms, pero un onset solo no distingue un golpe de un bote, de un
  cristal o de la pista de al lado.
- **Decisión:**
  - `padel.tracking.hit_fusion.fuse_hits` es un paso puro y opcional entre `track_ball` y `shot_stats`: mismo tipo de
    salida (`list[BallEvent]`) y entrada de audio sólo numérica (`OnsetTrack`), así que `tracking` sigue sin importar
    `padel.audio`. Decodificar el audio sigue siendo del lado detect (ADR-035).
  - Con audio, afina golpes de `track_ball` al onset compatible y rescata golpes perdidos donde coinciden un onset
    alineado por candidato (micrófono en el centro óptico, propagación hasta el jugador), un cambio de velocidad con
    detecciones reales en ese instante y la pelota en la columna de un jugador. Los rescates se eligen por
    programación dinámica para que las parejas alternen.
  - Nunca borra ni toca botes, paredes u `other`. Sin audio, devuelve los mismos objetos.
  - «Golpe creado o movido» = golpe de la salida que no es el mismo objeto que un evento de entrada. Es lo que cuenta
    el umbral cero de los golpes junto a un señuelo de pista vecina (decisión del PO, opción A): los golpes heredados
    de `track_ball` no los decide el audio y su precisión la mide la comparación con «sólo trayectoria».
- **Alternativas descartadas:** meter los onsets como contacto previo en la segmentación de `ball_events.py` (cambia
  `track_ball` y sus huellas); vetar con el audio los golpes sin onset (borra aciertos con SNR baja); alternancia golpe
  a golpe con los vecinos (bloquea rachas de golpes perdidos, el 89 % en 0–19); clasificador de audio entrenado con el
  simulador (aprendería su timbre); umbral por nivel relativo (el simulador no atenúa con la distancia).
- **Consecuencias:** el uso real espera a T-036 (audio del vídeo o del stream) y a medir con jugadores del tracker. El
  micrófono fuera de la cámara desalinea ~3 ms/m. `padel.sim_audio` gana un señuelo de pista vecina apagado por
  defecto.
- **Cómo revertirla:** borrar `hit_fusion.py`, el señuelo `neighbor` de `sim_audio.py` y sus tests; nada más depende
  de ellos.
- **Evidencia:** escenarios SC1–SC15 de `docs/designs/T-037.md` (con los tests r1–r3) y el diario `docs/progress/T-037.md`.

## ADR-040 — Punto principal, focal y pose ajustados con puntos de altura conocida, opcionales y con rechazo (T-047)

- **Estado:** aceptada (diseño T-047, 2026-12-25). Amplía ADR-005. (Si al integrar `main` el número está ocupado, se
  renumera.)
- **Contexto:** ADR-005 supone el punto principal en el centro de la imagen. Con (+20, −15) px de desplazamiento los botes
  bajan a ~80 % y aparecen 61–94 falsos positivos en 80 golpes simulados. El suelo solo, un único plano, no permite
  estimar a la vez focal y punto principal.
- **Decisión:** `CourtCalibration.from_points` admite clics opcionales de altura conocida (parte alta de las paredes,
  escalones y postes) y ajusta a la vez focal, punto principal y pose con todos los clics (9 parámetros, mínimos
  cuadrados en píxeles). `camera()` usa los tres. La homografía del suelo no cambia. Una regla fija (rango, pose, rms ≤
  2,5 px, incertidumbre del punto principal ≤ 5 px y, al quitar cualquier clic, incertidumbre ≤ 5 px y desplazamiento del
  punto principal ≤ 6 px) decide si se usa; si no, aviso y cámara de ADR-005. La última condición se añadió en la revisión:
  sin redundancia, el ajuste absorbía un clic a 40 px con rms bajo y dejaba el punto principal a más de 250 px.
- **Alternativas descartadas:** ajustar sólo el punto principal, o tomar del ajuste sólo el punto principal (fallan en 1–8
  y 2–17 de 60 semillas según la cámara y la sonda); contar puntos en vez de medir la incertidumbre; tablero de
  calibración (exige acceso a la cámara); descartar la cámara al refinar por líneas (devuelve el fallo en silencio).
- **Consecuencias:** `camera()` y la homografía se separan en el suelo hasta 0,14 m (`default`) y 0,21 m (`corner`) en el
  peor punto. Una calibración con cámara ajustada no se refina por líneas todavía ni se combina con `k1 ≠ 0`. Las alturas
  son las del simulador: el reglamento FIP está sin verificar. La regla protege de un clic malo, no de un error común a
  todos: con las alturas 10 cm mal en el mismo sentido, o con una lente sin declarar, puede aceptar una cámara con 14–21 px de error.
- **Cómo revertirla:** calibrar sin puntos de altura o quitar `camera` del `calib.json`: salidas idénticas a las de antes.
- **Evidencia:** medidas y escenarios SC1–SC18 de `docs/designs/T-047.md`; sólo simulación. La cámara real, en T-296.

## ADR-041 — El CI reparte la suite en 5 trozos por versión y conserva los nombres de los checks (T-304)

- **Estado:** aceptada (diseño T-304, 2026-12-27). Amplía ADR-024 y revisa su alternativa descartada «partir el job».
- **Contexto:** la misma suite, con los mismos 4 trabajadores, tarda unos 15, 24 o 38 min según el runner que toque, y
  `test (3.13)` llegaba al tope de 40 min sin ningún test fallido. ADR-024 descartó partir el job porque cambiaba los
  nombres de los checks requeridos.
- **Decisión:** el job `suite` corre la suite en 5 trozos por versión (`PADEL_SHARD=k/5`, reparto en
  `tests/conftest.py`) y el job `test (3.x)` sólo comprueba que todos acaben en `success`. Los checks requeridos no
  cambian. `push` lanza el CI sólo en `main`, así que cada cabeza de PR tiene un único run. Un tope de 600 s por test
  (`pytest-timeout`, extra `dev`) nombra un test colgado antes de que se corte el job.
- **Alternativas descartadas:** subir el tope del job (no acorta nada); runners más grandes (coste); 3 o 4 trozos (no
  aseguran la mediana de 12 min); trozos como checks requeridos (deja en `pending` a los PR abiertos); `pytest-split`
  (otra dependencia para poco código).
- **Consecuencias:** 10 jobs de tests por run, con la preparación repetida (~0,8 min cada uno) y posible cola con varios
  PR a la vez; un trozo rojo de una versión pone en rojo los dos checks; se pierde el run de la cabeza sin fusionar.
  En local no cambia nada: sin `PADEL_SHARD` corre la suite entera.
- **Cómo revertirla:** devolver los pasos de `suite` al job `test`, quitar `PADEL_SHARD` y restaurar `push` sin filtro.
- **Evidencia:** medidas y escenarios SC1–SC13 de `docs/designs/T-304.md`.

## ADR-042 — Revisión hacia atrás de la mezcla de parejas, apagada por defecto (T-306)

- **Estado:** aceptada (diseño T-306, 2026-12-28; el usuario decidió entregarla apagada). Amplía «Identidades estables»,
  «Apariencia opcional en el tracker» y «Corrección geométrica de intercambios entre compañeros» **sólo si `team_fix`**.
- **Contexto:** tras un cambio de lado o una pérdida de varios segundos, dos rivales pueden heredar la identidad del otro y
  nada lo revisa después. En un partido real de prueba, 2274 de 4709 s clasificables (48 %) tienen las dos parejas partidas
  por la red. La apariencia y `swap_geo` sólo corrigen entre compañeros.
- **Decisión:**
  - Con `team_fix=True`, una mezcla 2-2 sostenida 5 s se deshace intercambiando a dos rivales desde el último hueco de los
    dos. Sin hueco reciente en ambos no se toca nada: es lo que protege las visitas legítimas a la otra mitad.
  - Las correcciones se anotan. `sure` dice si la geometría apunta a una sola pareja posible; es un indicio.
  - **Apagada por defecto** (`team_fix: bool = False`): la salida es la de antes de T-306.
- **Criterio (a1):** ≥ 16/20 a 0 px y ≥ 16/20 a 2 px, decisión del usuario del 2026-12-28 (antes ≥ 19/20 y ≥ 18/20),
  fijado antes de ejecutar la reserva 20–39. En 0–19 se miden 19/20 y 17/20.
- **Por qué apagada:** por decisión del usuario (`HUMAN-DECISION` en el PR, 2026-12-28: «Apruebo bajar el criterio (a1)
  a 16 de 20 y entregar la corrección apagada por defecto»).
- **B-02 encendida, sólo informativa:** sus resultados son `incomplete` (falta el pHash del manifiesto) y aquí no constan
  las condiciones para que un `incomplete` decida (ADR-027, `docs/INVARIANTS.md`). IDF1 `[tramos,excl15]` / IDsw,
  apagada → encendida: F `fuerte` 0,601 / 284 → 0,572 / 324; M `fuerte` 0,602 / 341 → 0,568 / 370; M `medio`
  0,936 / 8 → 0,934 / 13; F `medio` 0,950 / 3 → 0,950 / 5. En valores puntuales empeora en IDF1 e IDsw en esas tres
  primeras celdas y en IDsw en F `medio`; F `cero` es igual, y el IDF1 de F `medio` y M `cero` sube unas cienmilésimas.
  No hay diferencia demostrada: los IC95 de cada brazo se solapan y no hay IC de la diferencia pareada.
- **Alternativas descartadas (medidas):** revisar sólo si los cuatro se vieron en ≥ 95 % de los últimos 5 s (con un intento
  falla el cambio de lado, 13/20; con reintento empeora B-02); exigir solape de huecos (igual que sin exigirlo); corregir
  sólo con `sure` (11/20 cuando los cuatro dejan de verse); tratar la cercanía entre rivales como cruce dudoso (383/400
  frente a 385/400); un relevo al compañero visible (cruza a los dos de forma duradera y no mejora SC1-SC3).
  Las cifras de las cuatro primeras son de prototipos del diseño, no de la implementación. El relevo sí llegó a
  implementarse, y con él B-02 encendida salía algo mejor que sin él (IDF1 / IDsw, con → sin): F `fuerte` 0,574 / 316 →
  0,572 / 324; M `cero` 0,987 / 4 → 0,987 / 6; M `medio` 0,935 / 12 → 0,934 / 13; M `fuerte` 0,570 / 365 → 0,568 / 370.
  Se retiró por el cruce duradero.
- **Consecuencias:**
  - Por defecto sólo cambia `analyze_params.json`, que declara los parámetros nuevos.
  - Encendida, `update()` es provisional, como con `swap_geo`; la salida definitiva es `result()`.
  - No corrige las dos parejas enteras cambiadas, a dos compañeros cambiados ni el reparto 3-1. Sin ropa puede no saberse
    qué pareja es cuál (T-307).
  - Dos rivales más de 5 s al otro lado, los dos con un hueco, se corrigen mal. No hace falta que sea una visita: pasa
    también en un **cambio de lado escalonado**, si una persona de cada pareja cruza con un hueco y las otras dos tardan.
    Si tardan tanto que esos huecos ya han salido de la ventana de 20 s, el error puede durar hasta el final del vídeo,
    con `sure=True`, y `side_changes` pierde los dos cambios correctos (test de límite). Con esperas menores, en las
    geometrías medidas una segunda corrección puede deshacerlo, o no: depende de la escena (diario de T-306).
  - Con hueco reciente en las cuatro identidades hay dos candidatos y se **supone** cambio de lado (`sure=False`). Si no
    lo hubo, las cuatro acaban en la otra pareja (de 2 equivocadas a 4) y `side_changes` gana dos cambios falsos.
- **Regla para encenderla:** la decide el usuario con T-306 (g), una pasada del partido real con los parámetros congelados.
  Esas cifras no prueban que cada identidad sea la correcta. El cambio exige además actualizar este ADR.
- **Cómo revertirla:** quitar `team_fix` y la revisión; por defecto ya no actúan.
- **Evidencia:** M1–M4 y SC1–SC12 de `docs/designs/T-306.md`.

## ADR-043 — Ropa como paso posterior al tracker, con color relativo al suelo y «no se sabe», apagada por defecto (T-307)

- **Estado:** aceptada (diseño T-307, 2026-12-29). Amplía ADR-042 sólo con la opción encendida.
- **Contexto:** `team_fix` junta a los compañeros pero no sabe qué pareja es cuál ni cuál es cada compañero. En simulación,
  cuando los cuatro dejan de verse, acierta la pareja en 8–9 de 20 semillas y a los cuatro en 1 de 20.
- **Decisión:**
  - Descriptor de 6 números: color de torso y pantalón en logaritmo, menos el del suelo de al lado. Se calcula en el lado
    detect y viaja en `embedding`; una orden de CPU lo añade a unas detecciones ya hechas.
  - La decisión es una función pura sobre la salida del tracker, no una parte de él. Compara cada tramo limpio con una
    referencia que sólo crece con tramos asegurados.
  - Pareja y compañeros se aseguran por separado (5 errores típicos y un mínimo de 0,25); si no, «no se sabe».
  - Apagada por defecto en `detect` y en `padel analyze`. Encendida, enciende `team_fix`.
- **Alternativas descartadas:** color crudo (con luz desigual entre laterales asegura a dos personas vestidas igual en 3 de
  80 ejecuciones); croma (no separa lo bastante a las parejas); revisar dentro de `result()` (habría que guardar e
  intercambiar descriptores en cada corrección); un parámetro de `PlayerTracker` (cambiaría `analyze_params.json` con la
  opción apagada); exigir una referencia anterior a todo hueco (una pérdida en el calentamiento apagaría el partido); un
  modelo de apariencia (pesos y licencia, T-241).
- **Consecuencias:**
  - Dos compañeros vestidos igual quedan en general sin resolver, pero una sombra lateral o un sesgo de segundos puede
    asegurarlos cambiados.
  - Basta con que el desplazamiento del color entre las dos mitades de la pista, sumado sobre los seis canales, supere con
    margen suficiente lo que se diferencia la ropa de las dos parejas para que pueda asegurarse la pareja equivocada,
    aunque no vistan parecido. La regla y las cifras de ambos casos están en «Límites declarados» de
    `docs/designs/T-307.md`.
  - Si el nombre ya estaba mal antes de la referencia, la ropa lo conserva; se anota (`ref_after_gap`).
  - Con muchas pérdidas de detección casi no decide.
- **Cómo revertirla:** no usar la opción; o borrar los dos módulos y sus opciones: el tracker no cambia.
- **Evidencia:** M1–M5 y SC1–SC18 de `docs/designs/T-307.md`, sólo simulación y con prototipos. La prueba real es la pasada
  única de (h), obligatoria antes de decidir si se enciende.

## ADR-049 — Un cambio de lado cuyo cruce se vio no se atribuye a una duda lejana (T-318)

- **Estado:** aceptada (diseño T-318, rehecho el 2027-01-01); en vigor cuando T-318 llegue a `main`. Enmienda ADR-044 (a qué duda se
  atribuye un cambio) sólo en vídeos de 20 minutos o menos.
- **Contexto:** ADR-044 atribuye un cambio de estado a la duda más barata a ≤ 14 s de evidencia, se viera o no el cruce. Con un 5 % de
  detecciones perdidas hay dudas cerca de casi todo: un cambio de lado real y visto se toma por un error y la pareja queda mal hasta
  el final (3 de 35 parejas en la reserva de T-315, 4 de 133 en desarrollo).
- **Decisión:**
  - Hasta 20 minutos, la duda elegida se descarta si cuesta ≥ 5 s, el tramo anterior tiene ≥ `SWITCH_S` netos y el cruce se vio entero, sin
    saltos y sin un cambio indicado a mano en medio. El cambio queda como visto y conserva los nombres. `DOUBT_TOL_S` no cambia.
  - *Salto* (enmienda del 2027-01-02, tras un ensayo fallido): un paso que una persona no puede andar y que además acaba donde podía
    estar el compañero (a menos de lo que mide el paso, más lo que pudo andar el compañero a `CROSS_MPS` desde la última vez que se le vio), o que pasa de lo andable en más de `SEEN_HARD_M` (1,5 m). Cualquier otro paso largo es ruido de posición. Antes lo era todo paso
    largo, y a 2 px y 30 fps no se reconocían 18 de 195 cruces reales.
  - Si a un cambio conservado así, anotado `real`, le seguiría una corrección, la pareja entera se calla (`unknown`): puede ser su vuelta de
    verdad, y corregirla dejaría mal el resto del vídeo (de 90 a 647 s en una trayectoria a mano).
  - En vídeos de más de 20 minutos ese paso no se ejecuta: decisiones y salida son las de antes. La duración es la del informe
    (último instante menos el primero, más un periodo).
- **Alternativas descartadas (medidas en el diseño):** bajar `DOUBT_TOL_S`; mirar sólo si el cruce se vio, sin coste mínimo; tras un cambio
  conservado, descartar el siguiente sólo si también se vio (depende de reconocer la segunda vuelta); más holgura en el paso o suavizarlo con la mediana
  (dejan pasar intercambios de nombres: 95 y 28 de 308 a 0,9–1,1 m y 30 fps, frente a 0); comparar con la última posición del compañero sin contar cuánto lleva sin verse (deja pasar 98 de 3570
  intercambios a mano, frente a 0).
- **Consecuencias:**
  - El fallo sigue en los vídeos de más de 20 minutos, y el mismo juego puede decidirse distinto en uno de 19 y en uno de 21.
  - Un error de nombres a ≥ 5 s de su duda y con un cruce visible cerca deja de corregirse, y a veces se anota en falso como `real`.
    Con jugadas a la vista y un 10 % de detecciones perdidas (semillas 0–19), los partidos con los cuatro jugadores en ≤ 5 % de calor del compañero bajan
    de 18 a 17 de 20 a 0 px y de 13 a 12 a 2 px. Con un 5 %, de 18 a 17 a 2 px (prototipo).
  - Un error de nombres posterior a un cambio conservado no se corrige: queda como lo dio el tracker (2 parejas en las semillas de desarrollo).
  - Una duda a < 5 s de un cambio visto, o que lo tapa, se sigue corrigiendo en falso.
  - Con posiciones muy ruidosas el cruce aún puede no reconocerse. Entonces decide ADR-044, con su fallo. El ruido de un vídeo real no está medido.
  - El control de saltos no frena los errores de nombres que ocurren con los compañeros juntos o sin verse: la mayoría parece un cruce visto. Lo que evita dejarlos sin corregir
    es el coste mínimo de 5 s.
  - Un intercambio de nombres a la vista pasa por cruce si los compañeros están a menos de 1,1 m a 10 fps o 0,7 m a 30; si a los dos les faltan fotogramas, el límite sube
    6 m por cada segundo entre dos observaciones. Por encima, el control lo detecta siempre que el compañero vaya a 6 m/s o menos y el ruido no llegue a 0,5 m.
  - Esta regla sólo quita correcciones, nunca añade una: no puede romper una pareja que ADR-044 no rompa.
- **Cómo revertirla:** quitar ese paso; no cambia ningún contrato.
- **Evidencia:** M1–M8 (commit 46cc6bf) y M9–M13 de `docs/designs/T-318.md`, sólo simulación, con prototipos y las semillas con las que se eligió la regla.

## ADR-044 — El lado de cada compañero como suposición posterior al tracker, con dudas en los dos extremos (T-312)

- **Estado:** aceptada (diseño T-312, 2026-12-29). Completa ADR-042 y ADR-043; no cambia ninguna de las dos. ADR-047 añade
  cuándo callar por un comienzo dudoso.
- **Contexto:** `team_fix` junta a los compañeros y la ropa no distingue a dos vestidos igual. Tras una pausa o un cambio de
  mitad, dos compañeros pueden quedar con los nombres cambiados el resto del partido. Una pareja suele conservar su lado, pero
  que el programa cambie dos nombres y que la pareja cambie de lado sin que se la vea dan las mismas posiciones.
- **Decisión:**
  - Una función pura tras el tracker y la ropa compara el orden lateral de los dos compañeros con el que aprendió al
    principio, en tramos con una evidencia mínima en segundos.
  - Sólo corrige un tramo que empieza en una duda y acaba en otra o con el vídeo. Si un extremo se vio, es una jugada o un
    cambio real.
  - Un hueco sólo es duda si puede explicar un cruce de nombres: el otro nombre apareció en el sitio del que falta, o faltaron
    los dos, cada uno más de 0,3 s, y les dio tiempo a cruzarse. Un fotograma suelto sin detección no es una ausencia.
  - Se calla en toda la pareja si no tiene lados claros o si se la ve cambiar de lado dos veces o más.
  - Todo queda anotado. Una corrección es una suposición, y el usuario puede contradecirla indicando el cambio.
  - Se entrega en dos partes; la opción no llega a `padel analyze` hasta que el informe avise.
- **Alternativas descartadas (medidas en el diseño):** mirar sólo si el tramo empieza en una duda (5 correcciones falsas de 20 en
  jugadas largas con una duda); tomar por duda una cercanía de 1 m (corrige cruces a la vista); medir la claridad penalizando los
  cambios de estado (no separa a las parejas sin lados); tomar por duda cualquier hueco > 0,3 s (con un 2 % de pérdidas rompía
  11 de 15 parejas con un cambio de lado real y visto) o cualquiera en el que quepa el cruce a 8 m/s (8 de 15). **Descartada sin medir:** un parámetro de `PlayerTracker` (cambiaría
  `analyze_params.json` con la opción apagada).
- **Consecuencias:**
  - Un cambio de lado real en el que faltan los dos se corrige mal: 40 de 40 parejas en simulación, siempre anotado. Si sólo
    falta uno, 2 de 40, con un calor del compañero del 61 %. La salida es indicarlo a mano.
  - Un error de nombres largo que empieza sin duda se aprende como cambio real: las posiciones solas no los distinguen.
  - No arregla las dos parejas cambiadas enteras ni un punto suelto entre dos dudas.
  - Puede corregir en falso, siempre anotado (trayectorias a mano, «Casos límite» del diseño): una jugada corta al principio del
    vídeo (casi todo el partido queda mal) o al final, una jugada larga a la vista entre dos dudas, y un cambio de lado visto
    con una duda a no más de unos 14 s de evidencia.
  - **Un error anterior a la referencia puede empeorar lo que daba `main`.** Si los nombres se cambian antes de que haya evidencia
    suficiente del lado bueno, se aprende el equivocado; cuando vuelven a su sitio en una duda, esa vuelta correcta se deshace
    como `assumed` hasta otra duda o hasta el final. En la reserva, semilla 614, 2 px y 5 % de pérdidas, el calor del compañero de
    P1/P2 pasa del 21,1/22,1 % de `main` al 97,2/97,9 %. Queda anotado, pero la anotación no dice que sea falso.
  - Por eso **SC15 (a) está incumplido en la reserva** a 2 px: máximo del 97,49 % (2 % de pérdidas) y del 97,91 % (5 %) frente a
    ≤ 15 %. El PO (2026-12-30) no bloquea la parte 1, que nadie puede usar aún, y mantiene el umbral: T-314 no puede ofrecer la
    opción en `padel analyze` sin resolverlo.
  - Con un 10 % de pérdidas por persona en rachas, un cambio real y visto aún se toma por error en 7 de 35 parejas (0 px) y 4 de
    25 (2 px); con un 5 %, en 1 de 38 y 0 de 34. Con un 3 % más de fotogramas sueltos, en 1 de 38 y 1 de 37 (prototipo). No
    se ha comprobado que las pérdidas de un partido real tengan esa forma.
- **Cómo revertirla:** borrar el módulo; el tracker y la ropa no cambian.
- **Evidencia:** M1–M12 de `docs/designs/T-312.md`, sólo simulación, con un prototipo y las semillas 0–19 con las que se eligieron
  las constantes. QA midió la reserva 600–619 una vez, con `198d9f4`: está gastada y no prueba ningún cambio posterior de la regla.

## ADR-047 — Con un comienzo dudoso, el lado se calla en vez de corregir (T-315)

- **Estado:** aceptada (diseño T-315, 2026-12-30). Completa ADR-044. (ADR-045 y ADR-046 están reservados en las ramas de T-313 y
  T-314.)
- **Contexto:** la referencia de ADR-044 es el primer tramo largo. Si al principio los nombres estaban cambiados o la pareja jugaba
  cruzada, la función deshace la vuelta correcta y estropea casi todo el partido. Un error de nombres y una jugada cruzada con la
  vuelta tapada por una duda dan las mismas posiciones: no hay solución completa.
- **Decisión:** la referencia no cambia. Una pareja con algo que corregir se calla entera, con su propia anotación
  (`unclear_start`), si hubo antes un comienzo de ≥ 5 s netos al revés, si la referencia es corta (< 22 s) y su final se vio cerca de
  una duda pero no en ella, o si se aprendió un lado nuevo cuando el anterior llevaba < 75 s, sin contar los tramos ya corregidos: una
  corrección es una suposición y no prueba nada, ni a favor ni en contra. Sólo se quitan correcciones; nunca se añade ninguna.
- **Alternativas descartadas (medidas en el diseño):** «corte», que hace mandar a un comienzo de 5–12 s: estropea 11 de las 56
  escenas de T-306 que el tracker lleva bien. Mayoría, coste mínimo global, callar con todo comienzo corto y voto del resto del
  partido: incumplen SC15 (a) en 0–19 (estudio de T-314).
- **Consecuencias:**
  - Un comienzo cruzado corto, o un cambio de lado real en el primer minuto largo, deja a la pareja como la dio el tracker todo el
    partido, también con errores posteriores. Indicar a mano el minuto de la vuelta lo quita.
  - Siguen las correcciones falsas, anotadas `assumed`, de una jugada inicial de ≥ 12 s con la vuelta tapada, una de más de unos 20 s
    seguida de una duda, unos nombres cambiados desde el principio y un error a la vista antes de 5 s o después de unos 75 s netos.
  - Callar deja lo que dé el tracker, que puede pasar del 15 % de SC15 (a).
- **Cómo revertirla:** quitar las tres condiciones; queda ADR-044.
- **Evidencia:** M1–M9 y D1–D4 de `docs/designs/T-315.md`, sólo simulación y con un prototipo. La reserva 8200–8219 está gastada: QA la midió
  una vez (2026-12-31) y el criterio (a) quedó INCUMPLIDO en (d1) con un 5 % de detecciones perdidas y 2 px (3 de 35 parejas,
  máximo 2), aceptado por el usuario en el PR #305; la salida es la misma que con la regla de ADR-044 y el arreglo va en T-318.

## ADR-050 — Medidas largas de CPU en el WSL2 de `pc3080`, con un supervisor en Windows que conserva el cerrojo (T-319)

- **Estado:** aceptada (diseño T-319, 2026-12-31). Enmienda ADR-032 y ADR-039. (ADR-045, 046, 048 y 049 están en las ramas de
  T-313, T-314, T-317 y T-318.)
- **Contexto:** hay medidas de simulación de horas. El Linux del PC da la misma salida que el Mac en la comprobación previa. Una
  medida tiene que sobrevivir a que se corte la conexión, no coincidir con un trabajo de GPU y acabar a tiempo sin el Mac.
- **Decisión:**
  - Orden aparte, `pc3080_cpu.py`, con lista cerrada propia. `pc3080.py` y su agente no cambian.
  - Un supervisor en Windows, desacoplado de `ssh`, toma `agent.lock`, lanza la medida con `wsl.exe` y conserva el cerrojo hasta
    escribir el resultado. La medida vive mientras el supervisor tenga abierta su entrada.
  - La duración máxima es obligatoria y la cuenta y la corta el PC. No hay horario: el usuario respondió «Que no tenga horario»
    (2026-12-31). Vale sólo para las medidas de CPU de esta orden; para la GPU no cambia nada.
- **Alternativas descartadas:** ampliar `pc3080.py run` (síncrono); `nohup` o `tmux` en Linux (no conserva el cerrojo ni mantiene
  encendido WSL); tarea programada o servicio de Windows (cambia la configuración del PC); cortar desde el Mac.
- **Consecuencias:** mientras dura una medida no se puede usar la GPU por el runner, ni al revés. Una medida cortada se pierde entera.
  Hace falta una clave nueva en `configs/remote.env`.
- **Medido (2026-12-31):** con el primer arranque el supervisor no sobrevivía (82 sin resultado). Con el Python base y
  `CREATE_BREAKAWAY_FROM_JOB` no está en ningún *job* y sobrevive al cierre normal y al corte brusco de `ssh`. Que la causa
  fuera un *job* de la sesión es una suposición: se cambiaron las dos cosas a la vez. El arranque por WMI no hizo falta.
  Sin probar en el PC: la muerte del supervisor. En un corte por límite (`20261231T202924-8e3c0c25`) la traza da `cut` y
  `helper_end` en el mismo instante (59,6 s), muy por debajo de los 5 s tras los que se mata al ayudante: el fin de fichero
  le llegó a través de `wsl.exe` cuando el supervisor cerró la tubería. El código 1 de `helper_end` no sirve como prueba
  (en Windows, matar el proceso da el mismo código).
- **Cómo revertirla:** borrar `pc3080_cpu.py` y su agente; todas las medidas vuelven al Mac.
- **Evidencia:** «Comprobado en el PC» y SC15–SC18 de `docs/designs/T-319.md`.

## ADR-039 — B-03: la GPU guarda candidatos y la CPU elige y puntúa; pesos y reanudación en safetensors propio; entrenamiento por tramos en `pc3080` (T-140)

- **Estado:** aceptada (diseño T-140, 2026-12-17). Aplica ADR-001, ADR-007, ADR-013 y ADR-032. (Renumerada de ADR-035 y
  luego de ADR-036 y de ADR-038 al integrar `main`, que usa ADR-035 (T-141), ADR-036 (T-284), ADR-037 (T-273) y
  ADR-038 (T-037).)
- **Contexto:** B-03 entrena 5–6 detectores de pelota en el PC de la 3080, sólo alcanzable por el runner síncrono de
  T-272 (un trabajo a la vez, cerrojo en el PC). Un paso del repartidor no pasa de `STEP_MAX` (4 h, ADR-023) y un
  entrenamiento puede durar más. Sin dependencias nuevas y sin pickle (ADR-007, «Carga de pesos»). Los umbrales y el
  tracker de la pelota se quieren iterar sin volver a la GPU.
- **Decisión:**
  - `padel bench b03 predict` (GPU) escribe hasta 5 candidatos `[u, v, score]` por fotograma; umbrales (fijados en la
    validación), selección (cruda o con tracker en línea) y métricas los hace `b03 score` en CPU, sin abrir vídeo ni
    importar torch.
  - Pesos y checkpoints de reanudación (modelo, estado del optimizador, RNG) en un subconjunto de safetensors escrito y
    leído por `padel.detection.st_io` (stdlib + numpy). Nunca `torch.load`/pickle, tampoco de checkpoints propios. YOLO
    se entrena con un bucle propio sobre `DetectionModel` de Ultralytics, sin su `Trainer` (que reanuda y elige con
    pickles y descarga pesos).
  - Entrenamiento por tramos: cada orden dura como mucho `--max-minutes` (90 por defecto), guarda un checkpoint atómico
    por época en el disco de datos del PC y se reanuda con `--resume`. Nunca un proceso desacoplado que suelte el
    cerrojo del runner.
  - Vídeo de PT100 decodificado con OpenCV dentro de `padel.detection` (el decodificador con el que los autores
    extrajeron sus fotogramas), con SHA-256 y recuento por decodificación comprobados antes de usarlo.
- **Alternativas descartadas:** elegir la pelota dentro de `predict` (cada cambio de umbral vuelve a la GPU); `bench run`
  con adaptadores que leen vídeo (mezcla inferencia y puntuación); paquete `safetensors` (dependencia nueva);
  `Trainer` de Ultralytics; un entrenamiento desacoplado en el PC; `padel.video` en el PC (exige ffmpeg en Windows y
  otro decodificador que el de los autores).
- **Consecuencias:** YOLO se entrena sin su receta por defecto (sin *mosaic*, sin preentrenar): se declara en cada
  resultado. Con cuDNN no determinista, reanudar no es bit a bit igual a entrenar seguido (declarado). Las filas se
  pueden repuntuar contra otro manifiesto (p. ej. un FM@v2 con la GT de pelota) sin reentrenar. Las filas de T-140
  sobre `PT100-z17020011-FM@v1`/`MF@v1` salen `invalid_manifest` (la GT de pelota no está entre sus etiquetas,
  ADR-019): es lo que pide su criterio («no congela otro»), y por ADR-021 y el protocolo no deciden nada.
- **Enmienda (T-290, 2026-12-23): rango etiquetado y `FM@v2`.** Las etiquetas de `FinalM_1` se acaban en el fotograma
  21 472 y los 32 480 siguientes contaban como vacíos. La regla `labeled-range/v1` (extremo con ≥ 900 fotogramas sin
  caja → «sin etiqueta»; sólo lee etiquetas) da la nota principal, con la del clip entero al lado. Una spec puede
  declarar `label_rule`; `freeze` calcula el rango de cada clip y `verify` lo recalcula. Son campos opcionales: los
  manifiestos sin regla no cambian ni un byte. `PT100-z17020011-FM@v2` lleva la regla y la GT de pelota, y los
  candidatos guardados se repuntúan sin GPU. Sigue sin pHash: sus filas salen `incomplete` (ADR-021). La regla se fijó
  después de ver una nota de test y cada fila lo declara. Cómo revertirla: puntuar con FM@v1, que da la nota anterior.
- **Enmienda (T-319, 2026-12-31): qué proceso desacoplado se admite.** Se sigue prohibiendo el que suelta el cerrojo del runner.
  Las medidas de CPU usan uno que lo toma él mismo y lo conserva hasta acabar (ADR-050). Los entrenamientos no cambian.
- **Cómo revertirla:** sustituir `st_io` por el paquete `safetensors` (mismo formato en disco) o mover la selección a
  `predict`; los resultados ya escritos siguen siendo válidos porque guardan el SHA-256 de candidatos y pesos.
- **Evidencia:** escenarios SC-W1, SC-R1, SC-GPU3 y SC-GPU4 de `docs/designs/T-140.md`.

> **Enmienda (T-286): YOLO se valida, se elige y se exporta sin EMA.** Con EMA, `yolo11s@1280` en FM se vació en las épocas 10 a 12 mientras los pesos del modelo seguían en 0,875 (`benchmarks/b03/diagnose_fm-yolo11s1280-s0.json`). Esto cambia la receta de YOLO de este ADR («su pérdida … y su EMA»); lo aprobó el usuario en el chat el 2026-12-22. `ball_loop.uses_ema(kind)` devuelve `False` para todos los tipos y `run_train` y el autotest sólo crean `ModelEMA` si devuelve `True`; el estado del entrenamiento, MLflow y la fila de `score` llevan `ema`. Cómo revertirla: que `uses_ema` devuelva `True` para YOLO.
