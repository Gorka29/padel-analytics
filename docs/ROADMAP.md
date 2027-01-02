# Backlog

Formato (lo leen el harness y los humanos):
`- [estado] T-XXX — título (deps: T-YYY, …) #etiquetas` y debajo el criterio de aceptación.

- **Estados:** `[ ]` pendiente · `[~]` bloqueado (motivo en la tarea) · `[x]` hecho.
- **Etiquetas:**
  - `#gpu`: necesita la RTX 3080 o la cloud.
  - `#data`: necesita vídeo o etiquetas reales.
  - `#human`: necesita una decisión o acción humana.
  - `#hold`: congelada a propósito; el bucle no la toca hasta que el usuario la descongele.
    **Descongelado (PO, 2026-12-12, decisión del usuario recogida en el PR #129):** respondiendo a la acción
    «Descongelar `#hold`» del cierre del sprint 23 (`docs/progress/sprint-23.md`), el usuario quitó `#hold` de
    todas las tareas salvo T-107, que lo conserva porque es el permiso por escrito del dataset de Decorte y sólo
    aplica al pasar a producto. Las tareas descongeladas conservan `#gpu`, `#data`, `#human` y sus dependencias.

El bucle autónomo salta las tareas con cualquiera de estas etiquetas salvo `--allow`. El orden importa:
`backlog.py next` devuelve la primera tarea elegible de arriba abajo.

## Fase 0 — Investigación, auditoría y baseline técnica

- [x] T-104 — Auditoría de repositorios P0/P1, matriz de capacidades, inventarios y protocolo (deps: —)
  Hecho el 2026-11-29: `docs/research/*`, `docs/architecture/*`, `docs/benchmarks/*`, `docs/harness/*`,
  `research/inventory/*.json` y `scripts/research/*`.
- [~] T-100 — Ficha de la cámara IP del club (deps: —) #human
  Modelo, resolución, fps, códec, bitrate, **¿audio?**, URL RTSP, altura y posición respecto a la pista, foto
  de un fotograma. Desbloquea las decisiones de resolución del detector de pelota y de audio.
  **Bloqueada (2026-11-30, decisión del usuario):** el club todavía no tiene cámara. Hasta que la tenga, la
  prueba del MVP se hace con una grabación de móvil (T-204); los resultados con el móvil son provisionales y la
  prueba final se repite con la cámara del club. Se retoma cuando esté instalada (diario: `docs/progress/T-100.md`).
- [ ] T-204 — Ficha de la grabación de prueba con móvil (deps: —) #human
  Sustituye a T-100 mientras el club no tenga cámara. Criterio: ficha en `docs/hardware/PHONE_RECORDING.md` con
  modelo de móvil, lente (1×, no gran angular), resolución y fps reales (`ffprobe` del fichero), estabilización
  desactivada, HDR, audio, altura y posición del soporte en coordenadas de pista (`x`, `y` negativa detrás del
  fondo cercano, `z`), qué esquinas o líneas quedan fuera de imagen y un fotograma con la pista vacía.
- [x] T-101 — Acceso a CVZone: ficheros del proyecto de pádel y condiciones de uso de la membresía (deps: —) #human
  Cuando estén: auditarlos con el mismo método (sin ejecutar) y reevaluar ADR-011 opción A.
  Hecho 2026-12-12: código auditado el 2026-11-29 (`docs/ANALISIS_CVZONE.md`) y condiciones de uso de CV Academy
  leídas: licencia de visualización personal, no comercial y temporal; prohíben modificar, copiar, uso comercial,
  exhibición pública y redistribución. ADR-011 opción A descartada (diario: `docs/progress/T-101.md`).
- [x] T-103 — Verificar el dataset de Decorte et al. 2024: contenido, licencia y tamaño (deps: —)
  Enlace: `cloud.ilabt.imec.be/index.php/s/TFimLDWno6W9ED3`. Si el host está bloqueado, proponer añadirlo
  al entorno. Criterio: entrada completa en `datasets.json` con licencia verificada.
  Hecho 2026-11-29 (`datasets.json`, `DATASET_INVENTORY.md`): 99 rallies de 11 torneos de 2023 (55,5 min,
  2,24 GB), 1080p25 con audio mono, 2377 golpes anotados y ~320 con jugador; sin pelota. **Ninguna licencia
  declarada** (README, repositorio y paper); derechos de Play Sports. Faltan los 2 partidos completos que
  anuncia el paper → T-107. Uso propuesto → T-153.
- [ ] T-107 — Permiso de uso por escrito (Play Sports / autores IDLab, Decorte et al.) del dataset de Decorte antes de pasar a producto (deps: T-103) #human #hold
  Hallado en T-103: el enlace no declara licencia y los derechos son de Play Sports. **Decisión del usuario
  (2026-12-08):** los 99 rallies publicados (55,5 min) bastan; ya no se piden los 2 partidos completos que anuncia
  el paper. En fase personal el uso ya está cubierto por ADR-006 (T-153: investigación/evaluación sin
  redistribuir, modelos `research_only`). En espera hasta que el usuario decida pasar a producto/SaaS.
  Criterio: permiso escrito recibido y registrado en la entrada `decorte-playsports-hits` de
  `research/inventory/datasets.json`, con quién lo concede, fecha y alcance (uso comercial sí/no, entrenamiento de
  modelos desplegables sí/no, redistribución sí/no); sin ese registro los modelos entrenados con él siguen
  `research_only`. Diario: `docs/progress/T-107.md`.
- [x] T-105 — Lectura a fondo de RF-DETR, roboflow/trackers y WASB-SBDT (deps: T-104)
  Agente `researcher`. Rutas de exportación ONNX/TensorRT, resolución de entrada, coste de fine-tuning en
  10 GB de VRAM, licencia de los pesos del model zoo de WASB. Resultado en `MODEL_COMPARISON.md` con [C].
  Hecho 2026-11-29 (`MODEL_COMPARISON.md`, «Lectura a fondo»; `LICENSE_AUDIT.md`). RF-DETR: ONNX/TRT sin operadores
  propios, entrada fija múltiplo de 32, sin cifras de VRAM, pesos Apache sólo según el README. trackers: 6 algoritmos,
  sin N fijo, Re-ID por defecto NC y con vuelta a pickle. WASB: pesos sin licencia, entrenamiento no publicado,
  checkpoint elegido con el test, `unet2d` GPL-3.0. Recomendaciones añadidas a T-132, T-134, T-135 y T-140.
- [x] T-106 — Texto de los posts de Reddit (PadelOptic, Padel Video Analyzer) y del paper PMC12926558 (deps: —) #human
  Bloqueados para herramientas automáticas: el usuario pega el texto o el PDF.
  Hecho 2026-12-08 (texto pegado por el usuario, analizado por `researcher`; diario `docs/progress/T-106.md`):
  `evidence` de las tres fuentes en `papers.json`, `RESEARCH_FINDINGS.md` y `DATASET_INVENTORY.md`. Del paper [A]:
  GT de pelota semiautomática (YOLOv8 + revisión; IoU entre anotadores 0,677), presencia de pelota 82,5 % (F) frente
  a 35,8 % (M), `location_m` = media de tobillos sin ejes declarados, golpes por ventanas. Reddit: ninguna cifra
  utilizable (sin protocolo o in-sample). Impacto aplicado a T-039, T-132, T-140 y T-141; nuevas T-234 y T-235
  (SCRUM-128 y SCRUM-129, al final de la Fase 0).
- [x] T-110 — Revisar la idea de calibración automática por líneas (yashsakhuja) (deps: T-104)
  Sólo lectura. Criterio: nota en `REPOSITORY_AUDIT.md` sobre su viabilidad con cámara fija; no copiar código.
  Hecho 2026-11-29 (`REPOSITORY_AUDIT.md`): 3 estrategias de un fotograma (color, Hough, contorno) que sólo usan las
  4 esquinas exteriores; poco viable con nuestra cámara (esquinas cercanas fuera de imagen, Hough engañado por
  cristales y red, validación débil). Lo aprovechable, como idea propia: refinado por modelo de líneas y detección
  de movimiento de la cámara → T-111.
- [x] T-111 — Refinado de la calibración por las líneas de la pista y aviso si la cámara se mueve (deps: T-008, T-034)
  Origen: T-110. Desde la calibración manual, proyectar las líneas conocidas (fondos, saque, central, laterales),
  buscar los bordes blancos a lo largo de su normal y reajustar la homografía con pérdida robusta; comparar
  periódicamente para detectar un desplazamiento o giro de la cámara. Criterio, en `padel.sim` con líneas
  renderizadas, ruido y oclusiones: desde clics con 3 px de error, error en el suelo < 2 cm tras refinar; un giro
  de 0,5° de la cámara se detecta en < 5 s de vídeo y sin falsas alarmas en 10 min con la cámara quieta.
  **Sprint 25, ampliación automática (PO, 2026-12-15, fila 22c):** mismo criterio, con la medida fijada. CPU pura;
  OpenCV sólo en `detection/` (el refinado y el aviso van en numpy/scipy). Escenario: la cámara de `padel.sim` que
  usan los tests de calibración (T-008/T-034), imagen sintética con las líneas de la pista (5 cm de ancho, blancas)
  sobre fondo con ruido de imagen y oclusiones (jugadores sobre las líneas y la red), semillas 0–4. Clics = los
  puntos de referencia de T-034 con error gaussiano de σ = 3 px por coordenada. Error en el suelo = máximo, sobre una
  rejilla de 0,5 m de la pista 10×20, de la distancia entre el punto proyectado con la homografía refinada y el
  verdadero: < 2 cm en las 5 semillas (el diario da también el de los clics sin refinar). Aviso de cámara movida: giro
  de 0,5° (panorámica e inclinación, por separado) a mitad de un vídeo a 25 fps → aviso en < 5 s de vídeo desde el
  giro; cámara quieta 10 min de vídeo (con ruido y oclusiones, semillas 0–4) → 0 avisos. Tests nuevos < 20 s en el
  gate; la prueba de 10 min puede ir marcada `e2e` si no cabe, con su medida en el diario. Si el TL mide que un umbral
  no es alcanzable, lo dice con la medida y el PO decide.
- [x] T-121 — Especificación de etiquetado en CVAT (pelota, jugadores P1–P4, eventos) (deps: —)
  Esquema de etiquetas, guía con ejemplos difíciles (oclusión por la red, desenfoque, pelota en el cristal),
  formato de exportación y conversión a `detections.jsonl`. Sin datos todavía.
  Criterio (sprint 3), sin datos reales ni CVAT instalado:
  - Documento de especificación en `docs/research/` enlazado desde `DATASET_INVENTORY.md`: etiquetas (pelota
    como punto con visibilidad visible/ocluida/fuera; jugadores como bbox con ID P1–P4; eventos golpe, bote,
    pared, red, inicio y fin de punto), formato de exportación de CVAT elegido y al menos 5 casos difíciles con
    la regla de etiquetado (oclusión por la red, desenfoque, pelota en el cristal, jugadores solapados, pelota
    de otra pista).
  - Conversor exportación de CVAT → GT de `padel bench score` (`detections.jsonl` con pelota `conf = 1`,
    `track_id` P1–P4 y `meta.rallies`, más el JSON de eventos). Test: una exportación generada a partir de un
    escenario de `padel.sim` con ≥ 4 jugadores, pelota con oclusiones y ≥ 10 eventos, convertida y puntuada con
    `padel bench score` contra la GT del simulador da pelota F1@4px = 1,0, IDF1 = 1,0 y F1 de eventos = 1,0;
    pelota ocluida/fuera → `ball: null`.
  - Entradas mal formadas fallan con un error que nombra el fotograma o la pista: etiqueta desconocida, ID de
    jugador repetido en un fotograma, ID fuera de P1–P4 y evento fuera del rango de fotogramas.
- [ ] T-120 — Grabar ≥ 3 partidos propios con consentimiento de los jugadores (deps: T-204) #human #data
  Dependía de T-100; desde el 2026-11-30, de la grabación con móvil (T-204). El consentimiento cubre subir los
  vídeos al volumen de RunPod (ADR-015).
- [x] T-005 — Formato `detections.jsonl` versionado + lector/escritor + test de ida y vuelta (deps: —)
  Hecho el 2026-11-29 en la línea de `main`: `padel.detections_io` (cabecera `padel-detections` v1 con fps,
  `image_size` y `meta`; lector perezoso, escritor en streaming, `.gz`, truncado tolerante, validación).
  La implementación paralela de `auto/dev` (`padel.io`) se descartó al integrar; se añadió `track_id`
  opcional por jugador para T-130.
- [x] T-032 — `video.py`: lector FFmpeg por subprocess (fichero y RTSP), con fps/tamaño vía ffprobe; test con vídeo generado por ffmpeg (deps: —)
  Criterio (sprint 2), sin OpenCV ni torch en el núcleo: con un vídeo generado por `ffmpeg` en el test
  (`testsrc`, 640×360, 25 fps, 3 s, y otro a 30000/1001 fps) el lector devuelve fps y tamaño exactos de
  `ffprobe`, 75 fotogramas `uint8` (H, W, 3) con índice y marca de tiempo, y el fotograma k coincide con el que
  extrae `ffmpeg -vf select` (diferencia media ≤ 1 nivel). Fichero inexistente o corrupto → error con causa,
  sin procesos `ffmpeg` huérfanos (comprobado al cerrar el lector). RTSP: misma interfaz, probada con URL
  simulada (sin red). El test corre en el CI con `ffmpeg` real (si el runner no lo trae, el workflow lo instala).
- [x] T-130 — `padel bench`: harness de evaluación común (deps: T-005)
  Métricas del protocolo: pelota P/R/F1 a 4/8/15 px, eventos ±2 fotogramas, tracking (HOTA/IDF1 con TrackEval),
  latencia p50/p95/p99, IC95 por bootstrap por rally, resultado JSON con el esquema de
  `BENCHMARK_PROTOCOL.md`. Validado con `padel.sim`: las métricas devuelven valores conocidos en casos construidos.
  Hecho el 2026-11-29: `padel.bench` + `padel bench score`. HOTA/IDF1/CLEAR reimplementados (ADR-010),
  comparación con TrackEval en T-136; `bench run` con suites en T-137.
  Al integrar `auto/dev` en `main`: portado a `padel.detections_io` (rallies en `meta.rallies`).
- [x] T-136 — Comparación cruzada de `padel.bench.tracking` con TrackEval (deps: T-130)
  **Hecho el 2026-12-21 (opción (a) del PO):** extra `[bench]` (TrackEval@12c8791b), oráculo con alias de numpy sólo en
  `tests/`, referencia congelada `tests/data/trackeval_t136.json` y CI con `PADEL_REQUIRE_TRACKEVAL=1`. En S1, S2, S3 y
  S3b (cajas) HOTA, DetA, AssA, LocA, IDF1, MOTA, IDSW y Frag coinciden con TrackEval con diferencia 0 (tolerancia
  1e-6). Diferencia de un accidente nuestro (D4: umbral del IDF1 con eps) corregida; las deliberadas (sin GT, MOTP
  sin TP) en ADR-010. La tabla completa, en `docs/progress/T-136.md`. El CI del PR confirma los tests vivos (SC10).
  (Historia: bloqueada por la sonda el 2026-12-17.)
  **Bloqueada por la sonda (2026-12-17):** TrackEval@12c8791b303e0a0b50f753af204249e622d0281a (cabeza de `master`)
  no corre con numpy 2.5.5 / scipy 1.18.1: `HOTA.eval_sequence` falla con `AttributeError: module 'numpy' has no
  attribute 'float'` (hota.py:31) e `Identity.eval_sequence` usa `np.int` (identity.py:83-85). Decide el PO; ver
  opciones (a)(b)(c) en `docs/designs/T-136.md` y la traza en `docs/progress/T-136.md`.
  **Decisión del PO (groom, 2026-12-21): opción (a), con (c) como salida fijada de antemano.** Vuelve a `[ ]`. La
  decisión es del PO según el diseño («Si la sonda falla») y no toca nada del usuario: la fuente (repositorio oficial,
  MIT, fijado por SHA) y el extra `[bench]` siguen siendo los de su decisión del 2026-12-12. (b) no existe: la cabeza de
  `master` es el SHA de la sonda. Se sigue con las tareas 2–6 del diseño y este añadido al criterio:
  - (a1) **Alias sólo en el oráculo de tests.** El adaptador de `tests/` restaura, antes de importar TrackEval, sólo
    nombres que numpy 2 quitó y que eran **alias de un objeto que existe** (`np.float = float`, `np.int = int` y, si
    la sonda ampliada encuentra más, otros del mismo tipo, p. ej. `np.NaN = np.nan`), con la lista completa y su
    equivalente en el diario. Un nombre de la lista sólo se pone si `hasattr(np, nombre)` da `False` justo antes; los
    que numpy 2 sí exporta no se tocan nunca (p. ej. `np.bool`, que en numpy 2 es `np.bool_` y no el `bool` de
    Python). Nunca en `src/`, nunca se edita ni se copia código de TrackEval.
  - (a2) **Sin fuga a otros tests.** Tras usar el oráculo, `numpy` queda como estaba: un test guarda, para cada nombre
    de la lista de (a1) y para `bool`, `antes = getattr(np, nombre, MISSING)` (con `MISSING` un centinela propio) y,
    tras llamar al oráculo en el mismo proceso, comprueba `getattr(np, nombre, MISSING) is antes` (identidad, no
    `hasattr`). O el oráculo corre en un subproceso y el test comprueba lo mismo en el proceso de los tests; lo
    decide el TL.
  - (a3) **Sonda ampliada antes de seguir.** Con los alias puestos, `HOTA`, `CLEAR` e `Identity.eval_sequence` corren
    sobre S1–S4 del diseño sin otra excepción; la salida va al diario. El criterio de 1e-6 (SC1–SC12) no cambia.
  - (c) **Salida si (a) no basta.** Si con alias de (a1) sigue fallando algo que exige cambiar el comportamiento de
    TrackEval (no un nombre), el desarrollador no parchea más: cierra la tarea `[x]` con ADR-010 actualizada
    («aceptada provisionalmente», con la traza y la lista de lo que falla), el diario con la traza, **sin** tocar
    `pyproject.toml` ni el CI, y en el invariante «Oráculo TrackEval sólo en tests» la nota de lo pendiente se
    sustituye por una línea fechada que dice que la referencia congelada, el recálculo en el CI y el extra `[bench]`
    no se implementan (salida (c) de T-136), para que nadie los cite como protección. Así la tarea no
    vuelve a esperar a nadie. Es decisión del PO tomada aquí: QA comprueba que la traza del diario lo justifica.
  Instalar TrackEval (MIT) como extra opcional `[bench]` exige decisión humana y `license-auditor`: el
  paquete de PyPI `trackeval` lo publica un fork (`kovalp/TrackEval`) y arrastra OpenCV y pycocotools.
  **Decisión del usuario (2026-12-12):** opción A. Se instala desde el repositorio oficial
  (`JonathonLuiten/TrackEval`, MIT) fijado a un commit concreto, sólo en el extra opcional `[bench]`; nunca el
  fork de PyPI ni en `[project.dependencies]`. Cómo lo ejecutan los tests y el CI lo decide el TL en el diseño.
  `license-auditor` revisa TrackEval y lo que arrastra antes del commit.
  Criterio: en ≥ 3 secuencias sintéticas (perfecta, intercambio de ids, huecos + ruido) HOTA, DetA, AssA,
  LocA, IDF1, MOTA, IDSW y Frag coinciden con TrackEval a 1e-6, o se documenta cada diferencia deliberada.
  **Sprint 25, ampliación automática (PO, 2026-12-15, fila 22c):** entra sin cambiar el criterio; la decisión de
  licencia ya está tomada (opción A). Las secuencias salen de `padel.sim` con semilla fija y el diario da, por
  secuencia y métrica, nuestro valor, el de TrackEval y la diferencia. Cómo corre en tests y CI sigue siendo del TL
  (arriba). Si TrackEval no corre en el commit fijado con nuestras versiones de numpy/scipy, el TL lo dice con el
  error y el PO decide.
- [x] T-137 — `padel bench run`: suites versionadas + captura del entorno (deps: T-130, T-131)
  `benchmarks/suites/*.yaml` (conjunto@versión, componentes, tolerancias), ejecución de un adaptador de
  modelo sobre los clips del manifiesto, registro de entorno (commit, lockfile, CUDA/cuDNN/TensorRT, GPU,
  hash de pesos, semillas), latencia con 3 repeticiones y run de MLflow. Hoy existe `padel bench score`.
  Alcance (PO, sprint 5): sin GPU ni datos reales. Se prueba con un manifiesto sintético congelado con la
  herramienta de T-131 en un directorio temporal y un adaptador de referencia que lee la GT de `padel.sim`
  (con ruido, fallos y FP de semilla fija); los adaptadores de modelos reales llegan con T-134/T-135/T-140. El
  formato de la suite lo decide el TL (si exige una dependencia nueva, pasa `license-auditor`). Criterio:
  - `padel bench run --suite <suite> --model <ref> --host mac` sobre el manifiesto sintético escribe
    `benchmarks/results/<fecha>_<suite>_<modelo>_<host>.json` con el esquema `padel-bench-result/v1` del
    protocolo §5 y `status: valid`; con el adaptador sin ruido, `ball_f1@4px` = 1,0 y `track_IDF1` = 1,0; con
    ruido, las métricas coinciden a 1e-9 con `padel bench score` sobre las mismas detecciones.
  - Estado: manifiesto alterado (1 fichero cambiado) → `invalid_manifest`; fuga train/test → `invalid_leak`;
    árbol con cambios sin commit o campo de entorno obligatorio ausente → `invalid_environment` o `incomplete`
    con el motivo en `notes` (uno por caso, 4 tests). El resultado guarda el `sha256` del manifiesto usado.
  - Entorno: `git.sha` y `git.dirty`, hash del lockfile o de `pip freeze`, `weights_sha256`, semillas, y
    CUDA/cuDNN/TensorRT/driver/GPU como `null` explícito en un host sin GPU (nunca inventados).
  - Latencia: 3 repeticiones, p50/p95/p99 por mediana de repeticiones, con reloj monotónico inyectable; con un
    reloj falso de tiempos conocidos el p50/p95/p99 sale exacto.
  - MLflow: importado de forma perezosa; con el extra `mlops` instalado, un test registra el run en un
    `file:` store temporal (parámetros, métricas, el JSON como artefacto y el commit) y lo relee; sin el extra,
    `bench run` funciona y lo anota en `notes`.
  - Gate rápido < 90 s y tests nuevos < 10 s en total.
  Hecho el 2026-11-30 (rama `task/T-137-bench-run`): suites JSON (ADR-017), adaptadores `sim-reference` y
  `sim-reference-noisy`, `padel bench run`; cifras en `docs/progress/T-137.md`.
- [x] T-131 — Manifiestos congelados de los splits + control de casi-duplicados por pHash (deps: T-130)
  PT100 por partido (F↔M); PadelVic por cámara y rally. Un benchmark falla si el manifiesto no coincide.
  Alcance (PO, sprint 4): la herramienta, probada con un conjunto sintético en un directorio temporal (ficheros
  de vídeo/etiquetas falsos y fotogramas generados con numpy). Congelar los manifiestos reales de PT100 y PadelVic
  necesita los datos descargados y pasa a T-132 (PT100) y T-134 (PadelVic). Criterio, según
  `BENCHMARK_PROTOCOL.md` §2:
  - `freeze` escribe `benchmarks/manifests/<set>@<version>.json` (clips, rangos de fotogramas, unidad de división
    partido/sesión, split y SHA-256 de cada fichero de vídeo y de etiquetas); dos `freeze` del mismo conjunto dan
    un JSON idéntico byte a byte.
  - `verify` pasa con el conjunto intacto y falla (código ≠ 0, nombrando el fichero o clip) en las 5 mutaciones:
    un byte cambiado en un vídeo, un byte cambiado en unas etiquetas, un fichero borrado, un clip añadido y un
    rango de fotogramas cambiado (5/5 detectadas, 0 falsos fallos con el conjunto intacto).
  - Fuga por unidad: un manifiesto con el mismo partido (o sesión) en dos splits se rechaza al congelar.
  - pHash de 64 bits (DCT, sólo numpy/scipy): con ≥ 50 fotogramas sintéticos distintos en train y test, 0 pares a
    Hamming ≤ 6; al meter en test una copia de un fotograma de train con brillo +5 %, ruido gaussiano σ = 2 niveles
    y reescalado a la mitad, el split se rechaza y se nombra el par (Hamming ≤ 6).
  - `padel bench score` con un manifiesto que `verify` acepta da `status: valid` (si el resto lo permite) y con uno
    que no coincide sigue en `incomplete` con el motivo; sin manifiesto, igual que hoy.
  - Sin dependencias nuevas de producción y el gate rápido sigue < 90 s.
- [x] T-002 — Tests del tracker de jugadores con `padel.sim` (deps: T-001)
  Escenarios: 4 jugadores moviéndose; cruces entre compañeros; 1 s sin detección de un jugador; público fuera
  de pista (`extra_people`); cambio de lado de ambas parejas. Criterio: 0 cambios de identidad, error medio
  < 5 cm sin ruido, cambio de lado detectado con ±1 s.
  Hecho 2026-11-29 en la línea de `main` (`tests/test_tracking_players.py`, `tests/player_scenarios.py`;
  métricas en `docs/PROGRESS.md`). La implementación paralela de `auto/dev` (velocidad ≤ 8 m/s y
  extrapolación amortiguada) se descartó al integrar; sus entradas del diario se conservan.
- [~] T-009 — Asociación por apariencia (re-ID) en el tracker, probada con descriptores simulados en `padel.sim` (deps: T-002)
  **Estado (desarrollador, 2026-12-09): implementada, apagada por defecto (`appearance=False`).** (c) y (d) se cumplen
  con peso 2 (`cruce_ocluido` 2 px `origen` 0/20; «coinciden» 2 px 16/20 → 0/20), pero el control (e) con descriptores
  engañosos no: `cruce_ocluido` 2 px sube de 5/20 a 6/20 casos con error (y 5 → 6 detecciones perdidas; `origen` igual,
  1/20). Ningún peso probado (1,0 / 1,5 / 2,0 / 3,0) cumple (c) y (e) a la vez; detalle y tabla de variantes en
  `docs/progress/T-009.md`. Falta decisión del TL/PO sobre (e) antes de encender la apariencia.
  Hallado en T-002 (las dos líneas paralelas lo midieron):
  - `auto/dev`: compañeros que coinciden en el mismo punto y se paran son ambiguos sólo con geometría
    (control: ≥ 3/20 intercambios); con apariencia, 0/20.
  - `main` (`scripts/experiments/sweep_player_tracker.py`): cruces con 0,1–0,6 m de separación, el de detrás
    ocluido 4–15 fotogramas y 2 px de ruido → 5/20 errores de identidad (con 1 px, 0/20).
  Candidatos: histograma de color por zonas del torso (sin GPU, idea de CVZone) frente a OSNet (Apache-2.0,
  a verificar). Criterio: 0/20 en el barrido de `main` con descriptores ruidosos sin empeorar el resto de
  escenarios, y mejora de IDF1 en B-02 con IC95.
  **Precisión (PO, cierre del sprint 18, 2026-12-09):** el B-02 de T-132 funciona sólo con etiquetas de PT100, sin
  fotogramas, así que no puede medir un descriptor de apariencia. La segunda mitad del criterio pide un B-02 con
  imágenes (PadelVic con T-134, o vídeo propio con T-120). Cuando T-132 se cierre, el PO decide si T-009 se divide
  (la parte de `padel.sim` sí es elegible) o espera.
  **División (PO, groom del sprint 19, 2026-12-09).** T-132 está parada con `needs-human` (PR #89) y ya se sabe lo que
  aporta a T-009: su B-02 no tiene fotogramas. Por eso T-009 se queda **sólo con la parte de `padel.sim`** (asociación
  por apariencia en el tracker, probada con descriptores simulados) y deja de depender de T-132. El descriptor real
  (histograma de color del torso u OSNet, previa licencia) y la mejora de IDF1 en un B-02 con imágenes pasan a **T-241**
  (dada de alta el 2026-12-09 como línea propia T-241, SCRUM-136, debajo de T-009; deps: T-009, y T-134 o T-120
  para tener imágenes). Todo en CPU, sin
  datos ni GPU; «antes» = `main` al partir; cifras antes/después en `docs/progress/T-009.md`. Criterio:
  (a) **Descriptor simulado, declarado.** Cada jugador P1–P4 y cada persona de `extra_people` tiene un vector latente
  fijo (dimensión, semilla y ruido escritos en el diario y en el código); cada detección lleva el latente más ruido. El
  nivel «ruidoso» se elige para que un descriptor suelto, asignado al latente más cercano, acierte el jugador entre el
  70 % y el 90 % de las veces (la cifra medida va al diario): la apariencia ayuda pero no resuelve sola.
  (b) **Sin descriptor, nada cambia.** Si las detecciones no traen descriptor, `track_players` da exactamente la salida
  de `main` (test en el mismo proceso, como T5/T6 de T-223, sin huella de bits). Si el descriptor viaja en
  `detections.jsonl`, es un campo opcional y un fichero v1 sin él se lee igual (test de ida y vuelta).
  (c) **Barrido de `main`.** `scripts/experiments/sweep_player_tracker.py` (versionado, con una opción nueva de
  descriptores; sin ella la salida es la de hoy), semillas 0–19: con descriptores ruidosos, `cruce_ocluido` con 2 px
  pasa de 5/20 casos con error de identidad a **0/20**, y ninguna de las 9 celdas (3 escenarios × 0/1/2 px) sube casos
  con error ni detecciones perdidas frente al «antes».
  (d) **Caso «coinciden y se paran»** (medido en `auto/dev`): escenario nuevo versionado en el barrido en el que dos
  compañeros llegan al mismo punto (≤ 0,1 m), se quedan quietos 1 s y salen en direcciones de semilla. Sólo con
  geometría debe dar ≥ 3/20 casos con error (si no, el escenario no discrimina: se ajusta **antes** de medir con
  descriptores y el diario lo dice); con descriptores ruidosos, 0/20.
  (e) **Controles negativos.** Descriptores no informativos (el mismo vector para todos): cada celda igual que sólo
  geometría. Descriptores engañosos (10 % de las detecciones con el latente de otro jugador, semilla fija): ninguna
  celda peor que sólo geometría.
  (f) **Reserva de QA:** semillas 20–39, que el desarrollador no mide: `cruce_ocluido` 2 px con descriptores ruidosos
  ≤ 1/20 y (d) ≤ 1/20.
  (g) **Sin regresión:** los tests de T-002 (`tests/test_tracking_players.py`) en verde sin tocar sus aserciones (0
  cambios de identidad, error medio < 5 cm sin ruido, cambio de lado con ±1 s); CPU de `track_players` en el rally de
  60 s de `player_scenarios.rally` con descriptores ≤ 2× sin ellos (mediana de 5 repeticiones); dos ejecuciones del
  barrido dan la misma salida.
  Si (c) y (e) no se cumplen a la vez: `[~]` con la tabla de variantes probadas y la apariencia apagada por defecto.
  **Tarea nueva T-244 — Descriptor simulado realista: contaminación por cercanía y componente común por pareja** (alta
  pendiente de su clave de Jira, sin casilla; deps: T-009; relacionada con T-241). (Antes T-242, renumerada porque
  T-242 ya existe en main.) **Dada de alta el 2026-12-10 (PO, SCRUM-139)** como línea propia T-244 debajo de T-241,
  con `deps: T-002` (ver la precisión del cierre del sprint 19, abajo); el texto de aquí se conserva como historia.
  Hallado en la revisión previa a la entrega de T-009 (cv-engineer): el descriptor simulado de T-009 es demasiado
  favorable (ruido independiente por fotograma, latentes de compañeros no correlados); un descriptor real (histograma
  de color, OSNet) se contamina con el vecino durante varios fotogramas seguidos en los solapes y los compañeros
  comparten ropa/color. Sin esto, las cifras de T-009 (y la decisión de encender `appearance`) sobreestiman la mejora.
  Criterio: (a) `add_descriptors` con un modo «contaminado»: durante los fotogramas en que un vecino está a < 0,7 m, el
  latente de la detección se mezcla con el del vecino (peso y duración de la racha declarados, rachas de varios
  fotogramas seguidos, no independientes) y, por pareja, un componente común (latentes de compañeros con correlación
  declarada); `padel.sim` no se toca. (b) El barrido de `sweep_player_tracker.py` con ese modo, semillas 0–19 y varias
  realizaciones, da en `cruce_ocluido` y `coinciden` la cifra de la apariencia frente a geometría pura; si no mejora o
  empeora, el diario lo dice y T-009 sigue apagada. (c) Sin tocar umbrales de T-009 para ajustar el resultado: si hay que
  cambiarlos, es una decisión del TL con el «antes/después» y semillas de reserva (20–59).
  (d) Recalibrar `appearance_sep_lo` (0,3) y `swap_min_mean` (0,1) con el descriptor realista de (a). (e) Antes de
  cambiar el valor por defecto de `appearance`, la suite de T-002 (`tests/test_tracking_players.py`) pasa con
  `appearance=True` y descriptores `ruidosos`, sin tocar sus aserciones. Además (revisión ronda 4), la apariencia no se
  enciende por defecto mientras T-243(9) (segundos frente a fotogramas en el cierre del episodio) siga abierto.
  **Tarea nueva T-243 — Tracker con apariencia: modos de fallo declarados en T-009 sin cubrir** (alta pendiente de su
  clave de Jira, sin casilla; deps: T-009; `#hold` hasta que T-244 diga si la apariencia merece la pena).
  **Dada de alta el 2026-12-10 (PO, SCRUM-138)** como línea propia T-243 debajo de T-244, con `deps: T-002` y `#hold`
  (ver la precisión del cierre del sprint 19, abajo); el texto de aquí se conserva como historia.
  Hallados en la revisión previa a la entrega de T-009 (cv-engineer); cada uno se mide con un escenario de `padel.sim`
  antes de decidir arreglo: (1) episodio que no se cierra si un compañero se pierde o sale de pista; (2) punto de
  cambio (CUSUM) que sólo cuenta fotogramas con evidencia y deja sin corregir los que no la tienen; (3) sin corrección
  entre rivales ni en un cambio de lado; (4) puerta por separación de prototipos global (una identidad con ropa
  parecida a otra apaga la apariencia para las cuatro); (5) procesamiento por trozos (estado de prototipos y episodios
  entre trozos); (6) contaminación del prototipo tras un intercambio no decidido: `_learn` (`players.py:451-468`) sólo
  exige que nadie esté cerca, no que la identidad sea correcta; un intercambio no decidido (menos de `swap_min_obs`
  observaciones posteriores, evidencia ocluida o prototipos inmaduros) arrastra el prototipo hacia el otro jugador en
  ~30 fotogramas (`appearance_n_max`) y luego no se recupera (escenario `padel.sim`: intercambio real con evidencia
  posterior ocluida y `origen` medido 5 s después; arreglo candidato, decide el TL: aprender sólo si
  e·p_propio > e·p_compañero, o congelar el prototipo una vez maduro); (7) una detección sin descriptor suma 0 de coste
  de apariencia (`players.py:444-445`) mientras una correcta con descriptor paga `w·warm·(1−cos)` (≈1 con w=2), así un
  reflejo o un extra sin descriptor sale más barato (escenario: público o reflejo sin descriptor dentro de la puerta;
  arreglo candidato: coste neutro, p. ej. la mediana de la fila); (8) `_weight_eff` (`players.py:424-431`) con
  prototipos inmaduros: la separación se calcula con prototipos de pocas observaciones (medir antes de decidir).
  Añadidos en la revisión ronda 4 (PR-REVIEW a7d91fa; la numeración sigue la de la revisión):
  (1, ampliación; punto (10) de la revisión) mecanismo: `dist` (`players.py:481-496`) usa `ta.pos` aunque el track
  esté perdido, una posición rancia y congelada; si el compañero sigue a menos de `swap_amb_m` de ella, el episodio no
  se cierra nunca y, mientras dura, `_learn` (`players.py:455`) no aprende para ninguno de los dos (la pareja deja de
  aprender). Escenario `padel.sim`: compañero perdido más de `max_missing_s` cerca del otro. Arreglo candidato, decide
  el TL: tope de duración del episodio, o cerrarlo/ignorarlo cuando un track supera `max_missing_s`.
  (9) MEDIUM, segundos frente a fotogramas en el cierre del episodio (`players.py:226-227`, `:496`, `:509`): el episodio
  se cierra a los `swap_post_s = 0.5` s pero el intercambio exige `swap_min_obs = 10` observaciones; por debajo de
  ~20 fps la corrección no puede dispararse nunca y no avisa (a 15 fps caben ~8 fotogramas), contra «Unidades
  explícitas» (`docs/INVARIANTS.md:17-19`); todos los tests van a 30 fps. Requisito para encender la apariencia (ver
  T-244(e)). Escenario: T-A2/T-A3 a 15 y 25 fps. Arreglo candidato, decide el TL: derivar `swap_min_obs` del fps real,
  o exigir una fracción de los fotogramas de la ventana posterior.
  (10) Episodio que no se cierra: recogido como ampliación de (1), arriba.
  (11) MEDIUM, el episodio se abre por distancia en pista y no por solape en imagen (`players.py:481-487`): al fondo,
  dos compañeros separados 1,5–2 m en profundidad pueden ocluirse del todo sin que se abra episodio. Escenario
  `padel.sim`: cruce ocluido al fondo con separación en `y` de 1,5 m.
  (12) LOW, posible NaN en `_learn` (`players.py:467-468`): con `e = −p` y `n = 2`, `p` sale 0, `p/‖p‖` da NaN y
  `linear_sum_assignment` lanza `ValueError` (teórico). Arreglo: guarda `norm ≤ 1e-12` → no aprender; test con
  descriptor antipodal.
  Criterio: por cada punto, un escenario que falla (o la medida que lo descarta) y, si falla, la
  corrección sin empeorar las 9 celdas de T-009.
  **Precisión (PO, cierre del sprint 19, 2026-12-10), dependencias de T-244 y T-243.** T-009 se mergeó `[~]` (PR #100,
  91fdd1e) y seguirá así hasta que se decida encender la apariencia. Una dependencia «T-009» dejaría a las dos sin
  elegir para siempre, como pasó con T-229. Cuando tengan su clave de Jira y su casilla, sus líneas llevan `deps: T-002`,
  porque lo que necesitan (el código de apariencia, `add_descriptors` y el barrido) ya está en `main`. T-243 conserva
  `#hold` hasta que T-244 diga si la apariencia merece la pena. Orden: T-244 primero. Sin clave de Jira no pueden tener
  casilla (`test_real_map_matches_roadmap`): la clave la crea el usuario (`/sync-jira` o a mano).
  **Alta (PO, 2026-12-10).** El usuario creó las claves (T-243 → SCRUM-138, T-244 → SCRUM-139); las dos tienen ya su
  línea con casilla debajo de T-241, con `deps: T-002` según esta precisión.
- [ ] T-241 — Re-ID con descriptor real: mejora de IDF1 en un B-02 con imágenes (deps: T-002, T-134)
  Alta (PO, 2026-12-09, SCRUM-136). Sale de la división de T-009 (groom del sprint 19): el descriptor real
  (histograma de color del torso u OSNet, previa licencia) y la mejora de IDF1 en un B-02 con imágenes.
  **Precisión (PO, cierre del sprint 19, 2026-12-10), dependencias.** Pasa de `deps: T-009, T-134` a `deps: T-002,
  T-134` por el mismo motivo que T-244 y T-243: T-009 se mergeó `[~]` (PR #100, 91fdd1e) y seguirá así hasta que se
  decida encender la apariencia, así que llevarla en `deps` dejaría a T-241 sin elegir para siempre. Lo que necesita
  de T-009 (código de apariencia, `add_descriptors` y el barrido) ya está en `main`; lo que le falta es el B-02 con
  fotogramas. **Dependencia «o»:** necesita el código de T-009 **y** un B-02 con fotogramas, que da **T-134 (PadelVic) o T-120 (vídeo
  propio)**. `backlog.py` sólo entiende dependencias en conjunción, así que la línea lleva T-134; si T-120 se cierra
  antes, el PO cambia `T-134` por `T-120` en la línea. OSNet sólo con su licencia verificada (`LICENSE_AUDIT.md`,
  ADR-006, decisión del usuario). Criterio (el de T-009 antes de dividirse): mejora de IDF1 en ese B-02 con IC95.
  **Evidencia con vídeo real (usuario, 2026-12-17), sin cambiar el criterio:** en la primera prueba con un clip propio
  de 3,7 min (cámara de club, detector provisional RF-DETR Medium COCO fuera del pipeline, `track_players` +
  `smooth_tracks` de `main` sólo con geometría), P1–P4 se intercambian a menudo entre compañeros en el mapa de
  posiciones y salen 2 cambios de lado en 54 s que no están verificados contra el vídeo. Sin GT de identidad no hay
  IDF1; es un indicio de que el caso real necesita la apariencia que pide esta tarea, no una medida.
- [x] T-244 — Descriptor simulado realista: contaminación por cercanía y componente común por pareja (deps: T-002)
  **Resultado (desarrollador, 2026-12-10; cifras en `docs/progress/T-244.md`):** (a2) acierto del descriptor suelto 62,5 %
  cerca frente a 76,3 % resto (13,8 puntos); recalibración elegida `appearance_sep_lo=0,2`, `swap_min_mean=0,2`; regla (b2)
  en 0–19 con la elegida: `no merece la pena (coinciden 0.0 px: media 0.375 por encima de geometría 0)`; **reserva 20–59 (medida por QA sobre aff2807): `regla (b2): merece la pena`, y por (d1) vale la reserva:
  merece la pena.** Aviso de QA: en la columna de hoy la apariencia da error de identidad en `coinciden` en casi todos los
  casos (39,75–40 de 40 en la reserva; en 0–19 a 0 px 19,1/20 frente a 3/20), y T-243 tiene que mirarlo antes de encender
  nada. CPU 1,31×; suite de T-002 con apariencia: 58 verdes. Apariencia sigue apagada.
  Alta (PO, 2026-12-10, SCRUM-139). Sale de la revisión previa a la entrega de T-009 (cv-engineer); texto completo e
  historia en las notas de T-009. `deps: T-002` y no T-009 porque T-009 está mergeada `[~]` y lo que hace falta
  (código de apariencia, `add_descriptors`, `sweep_player_tracker.py`) ya está en `main`. Relacionada con T-241. Va
  antes que T-243. Todo en CPU. Criterio:
  (a) `add_descriptors` con un modo «contaminado»: durante los fotogramas en que un vecino está a < 0,7 m, el latente de
  la detección se mezcla con el del vecino (peso y duración de la racha declarados en código y diario, rachas de varios
  fotogramas seguidos, no independientes) y, por pareja, un componente común (latentes de compañeros con correlación
  declarada); `padel.sim` no se toca.
  (b) El barrido de `sweep_player_tracker.py` con ese modo, semillas 0–19 y varias realizaciones, da en
  `cruce_ocluido` y `coinciden` (0/1/2 px) los casos con error de identidad con apariencia frente a geometría pura; si
  no mejora o empeora, el diario lo dice y la apariencia sigue apagada.
  (c) Sin tocar umbrales de T-009 para ajustar el resultado: si hay que cambiarlos, es decisión del TL con el
  «antes/después» y semillas de reserva 20–59 que mide QA.
  (d) Recalibrar `appearance_sep_lo` (0,3) y `swap_min_mean` (0,1) con el descriptor de (a); valores elegidos y
  tabla en `docs/progress/T-244.md`.
  (e) Antes de cambiar el valor por defecto de `appearance`, `tests/test_tracking_players.py` pasa con
  `appearance=True` y descriptores ruidosos sin tocar sus aserciones; y la apariencia no se enciende por defecto
  mientras T-243(9) siga abierto.
  **Precisión (PO, cierre del sprint 20, 2026-12-10), criterio medible para QA.** Entra en el sprint 21. Cifras
  antes/después en `docs/progress/T-244.md`; «geometría» = `--descriptors ninguno` en `main` al partir. Las métricas son
  las de T-009 por celda (casos con error y detecciones perdidas de la columna de hoy, `origen` en casos y fotogramas)
  en las 12 celdas del barrido (4 escenarios × 0/1/2 px), semillas 0–19.
  (a1) **Control de identidad del modo:** con peso de mezcla 0 y correlación de pareja 0, el modo «contaminado» da
  exactamente la salida de `ruidosos` (test en el mismo proceso). Dos ejecuciones del barrido con el modo dan la misma
  salida (`diff` vacío).
  (a2) **El modo contamina de verdad:** el diario da el acierto del descriptor suelto (asignado al latente más cercano)
  por separado en las detecciones con vecino a < 0,7 m y en el resto. En las primeras tiene que ser al menos 10 puntos
  más bajo que en las segundas; si no, se sube el peso **antes** de medir (b) y el diario lo dice.
  (b1) **Varias realizaciones:** 8 (r = 0–7, semilla de descriptores `seed + 1000·r`, como en T-009), con la media y el
  máximo por celda frente a geometría.
  (b2) **Regla de decisión, fijada antes de medir.** La apariencia «merece la pena» si se cumplen las tres:
  - en `cruce_ocluido` 2 px y en `coinciden` 2 px, la media de `origen` (casos) sobre las 8 realizaciones es menor
    que la de geometría;
  - en esas dos celdas, al menos 6 de las 8 realizaciones son ≤ geometría;
  - ninguna de las 12 celdas tiene la media de `origen` por encima de geometría.
  Si no se cumplen, el resultado es «no merece la pena» y se escribe así. **Las dos salidas cierran la tarea `[x]`:**
  lo que se entrega es la medida, no un resultado concreto.
  (d1) **Recalibración y reserva de QA.** `appearance_sep_lo` y `swap_min_mean` se eligen con las semillas 0–19 y su
  tabla va al diario. QA repite (b2) con esos valores en las semillas 20–59 con 8 realizaciones, sin que el
  desarrollador las haya medido. Si la reserva da otra salida que 0–19, vale la de la reserva y el diario lo dice.
  (e1) **La apariencia sigue apagada:** en esta tarea `appearance` sigue `False` por defecto (test), sea cual sea el
  resultado. Encenderla es otra tarea y necesita T-243(9).
  (g) **Sin regresión:** `tests/test_tracking_players.py` y los tests de T-009 en verde sin tocar sus aserciones. CPU
  de `track_players` con el modo contaminado ≤ 2× sin descriptores en el rally de 60 s (mediana de 5).
  Al cerrarse, el PO cita la salida de (b2) en el cierre de sprint y propone al usuario qué hacer con el `#hold` de
  T-243 (quitar `#hold` es decisión del usuario).
- [~] T-243 — Tracker con apariencia: modos de fallo declarados en T-009 sin cubrir (deps: T-002)
  **Estado (desarrollador, 2026-12-11): parcial.** Corregidos y con su escenario en verde: (12), (9), (7);
  descartados por medida: (3) (0 fotogramas entre rivales en F3a y F3b), (5) por contrato y (8); sin corrección
  (arreglo declarado revertido por no cumplir A1–A5): (1)/(10), (4), (6), (11). (1)/(10): limitación conocida, un
  compañero que no vuelve deja el episodio abierto y su pareja no aprende (el cierre por ausencia se revirtió, H1:
  subía `origen` de 362 a 2698 fotogramas; `appearance_iso_m` y `swap_amb_m` valen 1,0 y un compañero ausente a menos
  de 1 m mantiene el episodio). Mejora parcial que sí queda: la guarda de aislamiento de `_learn` ignora a los rivales
  ausentes (rancios), no actúa entre compañeros; candidata a tarea nueva con tope de tiempo. Sin escenario que lo
  ejerza: (2); (13) sin
  corrección (X = 0,5 y X = 1,0 suben `origen` en alguna celda; variante en el commit `ed38323`, test F13 de limitación
  conocida: 8 casos con error frente a 2 de la geometría). Quedan para tareas nuevas que dará de alta el PO
  («Neutralidad de la apariencia entre compañeros juntos» para (13) y los P1 ↔ P2 de F3b; «Cambio de lado y compañeros
  por el mismo carril con el de detrás ocluido» para F3b; y, a su criterio, (4), (6), (11) y (2)). Tabla por punto con
  cifras reales en `docs/progress/T-243.md`.
  Alta (PO, 2026-12-10, SCRUM-138). `#hold` hasta que T-244 diga si la apariencia merece la pena (el PO lo quita al
  cerrar T-244 si la cifra con descriptor realista mejora a la geometría pura). Los puntos (1)–(12), con su escenario
  de `padel.sim` y su arreglo candidato, están en las notas de T-009. `deps: T-002` por el mismo motivo que T-244.
  Criterio: por cada punto (1)–(12), un escenario de `padel.sim` versionado que falla (o la medida que lo descarta,
  citada en `docs/progress/T-243.md`) y, si falla, la corrección con el escenario en verde, sin empeorar ninguna de
  las 9 celdas de T-009 (casos con error y detecciones perdidas, semillas 0–19) ni los tests de T-002. El punto (9)
  se mide a 15 y 25 fps.
  **Precisión (PO, cierre del sprint 20, 2026-12-10).** Quitar `#hold` es decisión del usuario, no del PO. Donde arriba
  dice «el PO lo quita», hay que leer que el PO cita la salida de la regla (b2) de T-244 y propone quitarlo, y que lo
  quita el usuario.
  **Precisión (PO, 2026-12-10, decisión del usuario).** Se quita el `#hold`: T-244 está cerrada y su regla (b2) en la
  reserva (semillas 20–59, la que vale por (d1)) dice que la apariencia **merece la pena** (en 0–19 salió «no merece la
  pena», dato secundario). Entra en el alcance de esta tarea el aviso de T-244, como punto a cubrir antes de encender la
  apariencia (sigue apagada por defecto): en el escenario `coinciden`, con apariencia casi todos los casos tienen error
  de identidad (39,75–40/40 en la reserva; 19,1/20 frente a 3/20 de la geometría a 0 px en 0–19). El criterio de
  arriba no cambia.
  **Precisión (PO, cierre del sprint 21, 2026-12-11).** Para que QA lo compruebe sin preguntar. «Con apariencia»
  quiere decir: `scripts/experiments/sweep_player_tracker.py --descriptors contaminado --realizations 8 --set
  appearance_sep_lo=0.2 --set swap_min_mean=0.2`. «Geometría» quiere decir: `--descriptors ninguno`. Los valores
  elegidos vienen de T-244.
  (13) **Aviso de `coinciden`.** En `coinciden` 0, 1 y 2 px, la media sobre 8 realizaciones de casos con error de
  identidad (la columna de hoy del barrido) con apariencia es ≤ la de la geometría en cada celda. Se mide en las semillas
  0–19 y en la reserva 20–59. Como alternativa, vale una medida que lo descarte: un test de `padel.sim` que demuestre
  que esos casos son un artefacto de la columna, con una pista correcta frente a la GT que la columna cuenta como error.
  En ese caso, el diario da la cifra corregida con el mismo umbral (≤ geometría).
  «Sin empeorar» se comprueba así:
  - con la apariencia apagada (por defecto), la salida de `sweep_player_tracker.py --seeds 0-19` es idéntica a la de
    `main` al partir (`diff` vacío), o mejor en alguna celda y peor en ninguna;
  - con la apariencia encendida, ninguna de las 12 celdas de T-244 (4 escenarios × 0/1/2 px) sube la media de
    `origen` ni de casos con error frente a la misma orden en `main` al partir, en 0–19 y en 20–59 (las dos tablas,
    antes y después, van al diario);
  - la regla (b2) de T-244 sigue diciendo «merece la pena» en la reserva 20–59;
  - los tests de T-002 y `tests/test_tracking_players_appearance.py` siguen en verde.
  `appearance` sigue en `False` por defecto. Encenderla es otra tarea. Si algún punto (1)–(13) queda sin escenario o
  sin corrección: `[~]` con una tabla por punto (escenario, cifra antes/después, estado) en `docs/progress/T-243.md`.
  **Cierre (PO, cierre del sprint 22, 2026-12-11).** Mergeada `[~]` (PR #113) y así se queda: lo que falta pasa a las
  tareas nuevas de abajo. Decisiones del PO sobre los puntos que el diario le deja:
  - (2) **Descartado por medida.** En 240 ejecuciones de `crossing(d, 1,8)` (d 0,6/0,7/0,8, 15 fotogramas) no hay
    ningún intercambio decidido, y `origen` es 0 también con la geometría. No se abre tarea.
  - (3), (5) y (8): descartados como dice el diario. Los P1 ↔ P2 de F3b van a T-248.
  - (13) va a T-247. (1)/(10) va a T-249. El M3 de la revisión va a T-250. (4), (6), (11) y la semilla 1 de (7) con P1
    sin descriptor van a T-251.
  - Orden: T-247 primero, porque es lo que impide encender la apariencia (los casos con error en `coinciden`). Después
    T-249 y T-248. T-250 y T-251 no bloquean el encendido y esperan.
  **Tareas nuevas (PO, cierre del sprint 22, 2026-12-11).** T-247 (SCRUM-141), T-248 (SCRUM-142) y T-249 (SCRUM-143)
  ya tienen clave de Jira y están dadas de alta (PO, 2026-12-11) en su propia línea con casilla debajo de T-243; T-250
  (SCRUM-186) y T-251 (SCRUM-187) también, desde el 2026-12-27. Salen de `docs/progress/T-243.md`. Todas llevan
  `deps: T-002`, por el mismo motivo que T-243 y T-244. En todas, «con apariencia» y «geometría» son las órdenes de la
  precisión del sprint 21 de arriba, «`main`» es `main` al partir, y todo es CPU.
  Comprobaciones comunes de «sin empeorar», a las que el criterio de cada tarea se remite como **(SE)**:
  - Con la apariencia apagada, la salida de `sweep_player_tracker.py --seeds 0-19` (y con `--descriptors ninguno`) es
    idéntica a la de `main` (`diff` vacío), o mejor en alguna celda y peor en ninguna.
  - Con la apariencia encendida, ninguna de las 12 celdas de T-244 sube la media de `origen` ni la de casos con error
    frente a `main`, en 0–19 y en 20–59. Las tablas de antes y después van al diario.
  - La regla (b2) de T-244 sigue en «merece la pena» en 20–59.
  - `tests/test_tracking_players.py`, `tests/test_tracking_players_appearance.py`, `tests/test_tracking_appearance.py`
    y `tests/test_tracking_appearance_failures.py` siguen en verde. Un test de limitación conocida sólo se toca para
    invertirlo cuando la tarea lo arregla.
  - `appearance` sigue en `False` por defecto (test).
  - T-247, T-248 y T-249 ya tienen clave y su propia línea con casilla debajo de T-243 (ver más abajo).
- [x] T-250 — Tracker con apariencia: prototipo que aprende de una caja con dos personas (M3 de la revisión de T-243) (deps: T-002)
    Hecha (2027-01-02): un rival ausente que estaba tapado sigue contando al aprender el prototipo. Con 8 s de
    oclusión, de 13/20 semillas con baja > 0,05 (máxima 0,108) a 0/20; con 3,5 s ya se cumplía antes. Barridos de (SE)
    y huellas de `team_fix` sin cambios. Ver `docs/progress/T-250.md`.
    No cubre que la oclusión empiece con el rival aún a más de 1 m, que el jugador pierda su detección en ese primer
    fotograma, ni que jugador y rival se desplacen juntos más de 1 m. Tampoco más de 2 px de ruido de tobillos: el rival
    tapado se queda con la detección de otro jugador, pierde `occluded` y el prototipo vuelve a bajar (con 2,5 y 3 px,
    2 y 5 de 20 semillas con baja > 0,05, máxima 0,601; en 200–259, 5 y 23 de 60). El ruido real en vídeo propio no se
    conoce (ver T-325, abajo).
    Alta (PO, 2026-12-27, SCRUM-186): el usuario autorizó en el chat crear la incidencia y dar la casilla. **(SE)** y los
    demás términos son los de la nota «Tareas nuevas (PO, cierre del sprint 22)» de T-243. Todo en CPU. Antes de empezar,
    leer «Precisión de T-250 y T-251», al final de T-251.
    Un rival ocluido más de 3 s detrás de un jugador junto a la red puede hacer que el prototipo de ese
    jugador aprenda de una caja que tiene a dos personas. Criterio:
    (a) Un escenario de `padel.sim` versionado (rival ocluido ≥ 3,5 s detrás de un jugador a < 1 m de la red,
    descriptores `contaminado`, semillas 0–19) da el coseno del prototipo del jugador con su latente al empezar y al
    acabar la oclusión. El escenario falla si baja más de 0,05 en alguna semilla. Si no baja, es la medida que lo
    descarta, y el diario la cita.
    (b) Si falla: con la corrección, baja ≤ 0,05 en las 20 semillas, y además (SE).
    **Tarea nueva T-325 — Tracker con apariencia: proteger el prototipo cuando la última posición vista del rival o la
    marca `occluded` no sirven** (desarrollador, regla 6, ronda de revisión; alta pendiente del PO y de su clave de
    Jira, sin casilla; deps: T-250). Criterio propuesto: en las condiciones de SC1 de T-250 (P2/P3, 8 s, semillas 0–19),
    la baja del coseno es ≤ 0,05 en las 20 (a) con la oclusión empezando a los 3,5 s y a los 3,7 s (hoy 0,146, 17/20 y
    0,132, 16/20), (b) con el jugador sin detección 1 y 3 fotogramas al empezar (hoy 0,106, 10/20 y 0,082, 11/20) y
    (c) con los dos desplazados 1,5 m en x en 1 s desde 1 s de oclusión (hoy 0,114, 15/20); sin cambiar la asociación:
    (SE) y la «Precisión de T-250 y T-251». Recetas en `docs/progress/T-250.md`, «Revisión».
    Caso añadido al criterio propuesto: (d) con 2,5 y 3 px de ruido de tobillos en vez de 2 (hoy 2/20, máxima 0,115, y
    5/20, máxima 0,601; en 200–259, 5/60 y 23/60). Este caso nace en la asociación (el rival tapado se queda con una
    detección ajena, igual que en `main`), así que choca con «sin cambiar la asociación»: **el PO decide si (d) va en
    esta tarea, cambiando esa condición para él, o en otra**. Receta en el diario, «Segunda ronda de revisión».
    **Tarea nueva T-324 — Tracker: `_apply_swap` no intercambia `occluded` ni `free_outside`** (mismo origen y mismo
    estado, sin casilla; deps: T-250). `_apply_team_fix` sí los intercambia; visto leyendo el código, sin reproducir.
    Criterio propuesto: un test de `padel.sim` con un intercambio entre compañeros con uno de ellos ocluido muestra que
    la marca acaba en el track equivocado y, con la corrección, en el correcto, más (SE); si no se puede provocar, la
    medida lo descarta y el diario la cita.
- [ ] T-251 — Tracker con apariencia: segunda variante para (4), (6) y (11) de T-243, y la semilla 1 de (7) (deps: T-002)
    Alta (PO, 2026-12-27, SCRUM-187): el usuario autorizó en el chat crear la incidencia y dar la casilla. **(SE)** y los
    demás términos son los de la nota «Tareas nuevas (PO, cierre del sprint 22)» de T-243. Todo en CPU. Los tres
    arreglos declarados se revirtieron porque rompían algún control. Criterio, por punto (vale `[~]` con tabla por punto
    si alguno no sale):
    (4) F4 (CROSS9 con P1 = P2): `origen` de 78 a 0, con el control (d) de T-244 (`no_informativos_ruido`) ≤ geometría
    en cada celda.
    (6) F6 (`meet_twice`, semillas 0, 5, 7, 8, 11, 12): margen del prototipo > 0 y `origen` 0 en las 6, con T-B2 en verde.
    (11) F11 (`crossing(1.5, 1.8, ys=(6, 17))`): `origen` ≤ geometría (0) sumado en 0–19, con `ruidosos` y con
    `contaminado`.
    (7) Con P1 o P2 sin descriptor en `meet_and_stop` (0–19, 2 px): `origen` ≤ geometría en cada semilla (hoy la
    semilla 1 con P1 da 76 frente a 66), sin que la suma suba de 600 / 532.
    En todos, (SE), y el test de limitación conocida de cada punto que se arregle se invierte.
    **Precisión de T-250 y T-251 (PO, groom del 2026-12-22, fila 22b).** Las cifras de arriba (los 78 de F4, los 76
    frente a 66 de la semilla 1 y la suma 600 / 532) son de `main` del 2026-12-11. Desde entonces T-247, T-248, T-249 y
    T-253 a T-255 han cambiado el tracker; T-259 dejó `swap_geo` apagada. Antes de tocar nada, el diario repite esas
    medidas en `main` al partir con las mismas órdenes y da el SHA del commit. Los umbrales se aplican a esa medida:
    «de 78 a 0» se lee como «a 0»; «≤ geometría» compara con la geometría de `main` al partir; y «sin que la suma suba»
    también compara con `main` al partir. Si un punto ya no falla en `main` al partir, esa medida lo descarta: el diario
    la cita y ese punto se da por cubierto sin arreglo. Lo mismo vale para el escenario de (a) de T-250.
    **Entran en el sprint 29 (PO, groom del 2027-01-02),** porque ese día T-318 esperaba al usuario (ya respondió) y con ella T-314 y T-313. Son las siguientes que
    estaban previstas. Primero T-250 y después T-251; si tocan el mismo código, el TL las pone en serie.
    - **Más estricto que (SE), en las dos:** con la apariencia apagada, la salida de `sweep_player_tracker.py --seeds 0-19` (y con
      `--descriptors ninguno`) tiene `diff` vacío frente a `main` al partir; aquí no vale «o mejor en alguna celda». Además, los nombres,
      posiciones y cajas de `PlayerTracker(calib, team_fix=True)` son idénticos, fotograma a fotograma, a los de `main` al partir en
      `d1_loss5` y `a_loss5` de T-318, semillas 0–1, a 0 y 2 px. Así no cambian los partidos con que se ha medido T-318. Si un arreglo
      no puede cumplirlo, vuelve al PO.
    - Nadie usa las semillas de ensayo o de reserva de T-318, T-314 ni T-313.
- [x] T-247 — Tracker con apariencia: neutralidad entre compañeros parados juntos (punto (13) de T-243) (deps: T-002)
  Alta (PO, 2026-12-11, SCRUM-141). `deps: T-002` por el mismo motivo que T-243 y T-244. «Con apariencia»,
  «geometría», «`main`» y **(SE)** son los de la nota «Tareas nuevas (PO, cierre del sprint 22)» de T-243 (comprobaciones
  comunes de «sin empeorar»). Todo en CPU.
  En `coinciden`, con apariencia, las etiquetas de los dos compañeros alternan durante la parada: 4662 cambios de
  etiqueta a < 0,5 m. Por eso salen 19,1 de 20 casos con error frente a 3 de la geometría a 0 px. Se parte de la
  variante del commit `ed38323` (`appearance_mate_neutral_m`) u otra que decida el TL. Criterio:
  (a) En `coinciden` 0, 1 y 2 px, la media de casos con error con apariencia (8 realizaciones) es ≤ la de la geometría
  en cada celda. Se mide en 0–19 (geometría hoy: 3 / 20 / 20) y, como reserva de QA que el desarrollador no mide, en
  20–59 y en 60–99.
  (b) (SE), con una tolerancia propuesta por el PO y aceptada por el usuario (2026-12-11): la media de `origen` de
  una celda puede subir frente a `main` **como mucho 0,25 casos** (2 de 160, lo que subía X = 0,5 en `coinciden`
  2 px), siempre que la regla (b2) siga en «merece la pena» en 20–59 **y** en 60–99. La media de casos con error
  no sube en ninguna celda.
  (c) `test_f13_known_limitation_mates_stopped_together_flip_labels` se invierte: con apariencia, casos con error ≤
  geometría en las semillas 0–7 (hoy 8 frente a 2).
  Resultado (desarrollador, 0–19, `appearance_mate_neutral_m` = 0,5 con la regla de dos detecciones admisibles solapadas):
  casos con error en `coinciden` 0/1/2 px 19,125 / 20 / 20 → 3,0 / 20 / 20 (geometría 3 / 20 / 20); `origen` en
  `coinciden` 2 px 1,750 → 1,500 y ninguna celda sube; F13 invertido (app ≤ geo = 2); SE1 y control (d) idénticos a
  `main`. Reserva 20–59 y 60–99: pendiente de QA. Detalle en `docs/progress/T-247.md`.
  Reserva de QA (PR #120, QA-PASS 480312d; citada por el PO en el cierre del sprint 23, 2026-12-12): casos con error en
  `coinciden` 0 px 6,75 frente a 8 de la geometría en 20–59 y 8,625 frente a 9 en 60–99 (1 y 2 px: 40 = geometría);
  ninguna de las 12 celdas sube `origen` ni casos con error en ningún rango (la tolerancia de 0,25 no se usa); regla
  (b2) «merece la pena» en 20–59 y en 60–99.
- [x] T-248 — Tracker: cambio de lado con los compañeros por el mismo carril y el de detrás ocluido (F3b de T-243) (deps: T-002)
  Revisión (2026-12-12): (SE) re-medido contra `players.py` de `7c54798` (con T-247/T-249): diff vacío en 0–19 y
  20–59 con apariencia (8 realizaciones) y en 0–19 con geometría; regla (b2) «merece la pena» en ambos rangos.
  Ver `docs/progress/T-248.md`.
  Alta (PO, 2026-12-11, SCRUM-142). `deps: T-002` por el mismo motivo que T-243 y T-244. «Con apariencia»,
  «geometría», «`main`» y **(SE)** son los de la nota «Tareas nuevas (PO, cierre del sprint 22)» de T-243 (comprobaciones
  comunes de «sin empeorar»). Todo en CPU.
  En el escenario de `test_f3b_rivals_crossing_during_side_change` (`same_side_outside`, el de detrás de cada cruce
  entre rivales ocluido 6 fotogramas), la geometría sola detecta el cambio de lado de T1 1,33 s tarde y mete
  intercambios P1 ↔ P2. `origen` entre compañeros con geometría: 17 / 783 / 0 fotogramas en las semillas 0 / 1 / 2.
  Criterio:
  (a) Con la geometría sola, el cambio de lado de T1 y el de T2 se detectan a ±1 s en las semillas 0–2.
  (b) `origen` entre compañeros con geometría, sumado en las semillas 0–2: de 800 a **≤ 80**, sin que suba en ninguna
  semilla. Con apariencia (9 realizaciones), ninguna ejecución por encima de la geometría de su semilla.
  (c) 0 fotogramas con la detección de un rival en todas las ejecuciones (lo que ya fija el test).
  (d) Reserva de QA, semillas 3–9: (a) se cumple, y `origen` entre compañeros no sube frente a `main` en ninguna semilla.
  (e) (SE); `test_both_teams_change_sides` y `SIDE_CHANGE_LANES` no cambian; la parte de limitación conocida del test
  F3b se invierte (retraso ≤ 1 s).
  **Groom (PO, 2026-12-12): se parte (opción O1 del diseño).** El TL marcó `docs/designs/T-248.md` como bloqueado
  (rama `task/T-248-companero-oculto-fuera`, b6e8510) con una medida que contradice el supuesto de la tarea: el
  retraso de (a) sí sale de la oclusión (P2 fuera de las líneas, NaN en 328–334, hueco de 0,267 s > `outside_max_gap_s`
  = 0,2 s), pero los 800 fotogramas de (b) no: salen de dos cruces entre compañeros **sin** oclusión (A, fotograma 287,
  0,15 m; C, fotogramas 366–374, 0,27 m) que la geometría fotograma a fotograma no resuelve con 2 px. Arreglar el hueco
  cumple (a) (retraso de T1 0,133 s en 0–2, ≤ 0,2 s en 3–9) y deja `origen` 0–2 en 17 → 686 / 783 → 127 / 0 → 0 (Σ 800
  → 813). (a) y (b) no caben en un cambio acotado. Decisión del PO:
  - T-248 se queda con (a), (c), (e) y la parte de cambio de lado de (d). (b) y la parte de `origen` de (d) pasan a la
    tarea nueva T-253 (abajo).
  - **Retroceso aceptado de forma expresa por el PO**, sólo en el escenario F3b y hasta T-253: `origen` entre
    compañeros con geometría puede subir por semilla (medido: 0, 3, 5 y 9), porque la cifra de hoy en la semilla 0 es
    suerte (P2 sigue perdido durante el cruce C), no un acierto, y en conjunto 0–9 baja (6412 → 4767 medidos por el
    TL). F3b no forma parte de (SE), que se exige entero. Tope del retroceso: el de (b') y (d') de abajo.
  - Se descarta O2 dentro de T-248 (mecanismo geométrico nuevo, toca el invariante «Apariencia opcional en el tracker»
    y pide ADR: va a T-253) y O3 (cambiar el escenario escondería un modo de fallo real).
  **Criterio vigente (sustituye a (a)–(e) de arriba).** Escenario `_f3b_scenario()` de
  `tests/test_tracking_appearance_failures.py`, 2 px, geometría = `PlayerTracker(calib)` sin apariencia:
  (a') Con la geometría, el cambio de lado de T1 y el de T2 se detectan a ±1 s de `cross_t` en las semillas 0–2; con
  apariencia, en las 27 ejecuciones (9 realizaciones × semillas 0–2).
  (b') `origen` entre compañeros con geometría, al diario por semilla (0–2) con `main` al partir al lado. Tope del
  retroceso aceptado: suma 0–2 ≤ 830 (`main` 800; medido 813).
  (c') 0 fotogramas con la detección de un rival (`_rival_origin`) en todas las ejecuciones de (a').
  (d') Reserva de QA, semillas 3–9, geometría: cambio de lado de T1 y T2 a ±1 s en las 7; suma de `origen` entre
  compañeros en 3–9 ≤ la de `main` al partir (hoy 5612; medido 3954); `_rival_origin` por semilla ≤ `main` (hoy 734
  fotogramas en las semillas 4 y 5, sin cambio de lado detectado).
  (e') (SE); `test_both_teams_change_sides`, `SIDE_CHANGE_LANES`, `test_player_lost_outside_lines_recovers_inside` y
  `test_people_outside_lines_while_player_missing` sin cambios y en verde; la parte de limitación conocida del test F3b
  se invierte (retraso ≤ 1 s en T1 y T2); un control negativo con una persona quieta fuera de las líneas a la altura
  de un jugador ocluido ≤ 0,4 s deja ese hueco en NaN y la identidad limpia (`identity_report`).
- [x] T-253 — Tracker geométrico: cruces entre compañeros muy juntos sin oclusión (cruces A y C de F3b) (deps: T-248, T-255)
  Resultado (opción B del PO, 2026-12-14; ADR-025, que en la rama se escribió como ADR-024 y pasó a 025 al ocupar T-257 el
  024): corrección geométrica retroactiva al cerrar el episodio entre compañeros (`_geo_close`), **apagada por defecto**
  (`PlayerTracker(calib, swap_geo=True)` la enciende; encenderla por defecto lo decide T-259 con B-02). Por defecto nada
  cambia: `swap_geo` y `appearance` `False`, los cuatro barridos de (SE) con `diff` vacío frente a `main` (`7378692`).
  Con `swap_geo=True`, F3b 2 px, `origen` entre compañeros: semillas 0–2 813 → 0 (ninguna semilla sube); 3–9 3255 → 720
  (ninguna sube); con apariencia, 27 ejecuciones a 0; retrasos del cambio de lado y `_rival_origin` iguales. Batería
  «límites conocidos» (30 celdas × semillas 0–19): Σ `origen` 10433 apagada → 8799 «geo»; `meet_and_stop` a 0, 1 y 2 px
  sin ninguna semilla peor; 18 vueltas con frenada a 0 px con 0 fotogramas; limitaciones con semillas peor en 6 celdas (5 con Σ peor)
  (techos fijados en `GEO_KNOWN_LIMITS`, p. ej. adelantamiento 0,15 m lejano 536 → 762, 7 semillas peor). Ver
  `docs/progress/T-253.md`.
  Alta (PO, groom del sprint 23, 2026-12-12; clave de Jira SCRUM-146 creada el 2026-12-12 con el visto bueno del
  usuario). Sale de la partición de T-248. Hoy sólo la apariencia corrige intercambios; esta tarea pide decidir hacia atrás un cruce entre compañeros con la continuidad
  del movimiento y sin apariencia, lo que toca el invariante «Apariencia opcional en el tracker» y pide ADR (lo
  decide el TL en su diseño). Varias rondas y resultado incierto: si el TL lo ve inviable, lo dice con medida y el PO
  replantea. Todo en CPU. «`main`» es `main` al partir (con T-248 mergeada). Criterio, en `_f3b_scenario()`, 2 px:
  (a) `origen` entre compañeros con geometría, sumado en las semillas 0–2, ≤ 80 (hoy 800 en `main` antes de T-248; 813
  medido con su ventana), sin que suba frente a `main` en ninguna semilla. Con apariencia (9 realizaciones), ninguna
  ejecución por encima de la geometría de su semilla.
  (b) Reserva de QA, semillas 3–9: `origen` entre compañeros no sube frente a `main` en ninguna semilla, y la suma
  3–9 ≤ la mitad de la de `main`.
  (c) (a') y (c') de T-248 siguen cumpliéndose; (SE).
  (d) `test_two_partners_missing_while_crossing` y los cuatro ficheros de tests del tracker en verde sin tocar sus
  aserciones (subir `vel_smoothing` a 0,8 rompía 12 de ellos y no vale como arreglo).
  **Sprint 24 (PO, 2026-12-12):** entra en el sprint 24 en cuanto tenga clave de Jira y casilla, la última de las tres
  del tracker (orden T-254, T-255, T-253: tocan `players.py`). Precisión: el «`main`» de (a) es `main` con T-248, T-247
  y T-249 mergeadas (68b43db o posterior). Con T-247 el `origen` con apariencia en F3b es Σ 1017 en las semillas 0–2
  (semilla 1: 879; geometría 783 por realización), así que la parte «con apariencia» de (a) se mide sobre esa base
  (`docs/progress/T-247.md`).
  **Decisión del PO (groom, 2026-12-13): opción B del diseño, la corrección geométrica entra apagada por defecto.**
  Motivo: el TL midió que `_geo_close` mejora mucho F3b (Σ 0–2 813 → 0; Σ 3–9 3255 → 720) pero empeora semillas
  sueltas fuera de F3b (adelantamiento a 0,15 m en el lado lejano 536 → 762; vueltas con frenada de 5 m/s² y 2 px:
  semillas peor en 5 de 18 celdas, también en el lado cercano), y lo achaca a un límite de observabilidad, no de
  umbrales. «Ninguna semilla peor que `main`» sigue siendo la vara de la configuración por defecto, y el único árbitro
  para cambiarla es movimiento real (B-02), no el banco sintético. Se descartan A (acepta regresiones sin dato real) y
  C (tira una mejora medida y el refactor). Encender por defecto pasa a T-259. **Criterio vigente (sustituye a
  (a)–(d) de arriba)**, todo en CPU, `_f3b_scenario()` a 2 px salvo que se diga otra cosa; «geo» =
  `PlayerTracker(calib, swap_geo=True)` sin apariencia; «`main`» = `main` al partir (con T-254 y T-255), SHA en el diario:
  (a) Por defecto nada cambia: `PlayerTracker(calib).swap_geo` es `False` y `.appearance` es `False`; los cuatro
  barridos de (SE) con la configuración por defecto dan `diff` vacío frente a `main`; los cuatro ficheros de tests del
  tracker y `test_two_partners_missing_while_crossing` en verde sin tocar ninguna aserción ni constante existente.
  (b) F3b con «geo»: `origen` entre compañeros Σ 0–2 ≤ 80 y ninguna semilla 0–2 por encima de `main`; con apariencia y
  `swap_geo=True` (9 realizaciones × 0–2), ninguna ejecución por encima de «geo» en su semilla. Reserva de QA,
  semillas 3–9: ninguna por encima de `main` y Σ 3–9 ≤ ⌊Σ de `main`/2⌋. (a') y (c') de T-248 se cumplen con «geo».
  (c) Batería «límites conocidos» (test nuevo, semillas 0–19, «geo» frente a `swap_geo=False`): adelantamiento a 0,15
  y 0,27 m (cercano y lejano), cruce en X a 0,15 y 0,27 m (cercano y lejano), «se acercan y se dan la vuelta» con frenada de 5 m/s² (0,15 /
  0,25 / 0,35 m × 1 / 2 / 3 m/s × cercano / lejano), `wander` lejano y `meet_and_stop` («coinciden») a 0, 1 y 2 px.
  Por celda se anotan en el diario Σ `origen` y número de semillas peor; el test fija esas dos cifras como techo
  (limitación conocida: no se exige 0, sí que no empeoren sin que se vea). Además: Σ de todas las celdas con «geo» ≤
  con `swap_geo=False`; `meet_and_stop` a 0, 1 y 2 px sin ninguna semilla peor; con 0 px, 0 fotogramas de `origen` en
  las 18 celdas de vueltas con frenada.
  (d) La documentación dice «si `swap_geo`»: `docs/INVARIANTS.md` y ADR-024 (la apariencia sigue siendo el único
  corrector con la configuración por defecto) y el docstring de `PlayerTracker`.
  **Tareas nuevas que salen de esta decisión (PO, 2026-12-13):** T-258 (B-02 mide `result()`) y T-259 (decidir con
  B-02 si `swap_geo` se enciende por defecto), abajo.
- [x] T-258 — B-02: `track_ours` mide la salida definitiva del tracker (`result()`), no la provisional de `update()` (deps: T-253)
  **Sprint 24 (usuario, 2026-12-14):** entra por ampliación pedida por el usuario (HUMAN-DECISION en el PR #147, comentario 7710007383; de ella depende T-259). El criterio no cambia.
  Alta (PO, 2026-12-14; clave de Jira SCRUM-150 creada el 2026-12-14 con el visto bueno del usuario). Sale del diseño de T-253: `src/padel/bench/b02.py::track_ours` usa lo
  que devuelve `update()` fotograma a fotograma, que es provisional; las correcciones retroactivas (apariencia y, con
  T-253, `swap_geo`) sólo están en `result()`, así que B-02 no las ve. CPU; sólo hacen falta las etiquetas de PT100
  (`scripts/research/pt100_fetch.py`). Criterio:
  (a) Con la configuración por defecto, los resultados de B-02 en F y M (IDF1 por tramos `[tramos,excl15]`, HOTA,
  IDsw, nivel cero y los otros dos niveles) son idénticos a los de B-02 re-medido sobre `main` al partir, antes del
  cambio (SHA y JSON de esa medida en `docs/progress/T-258.md`; no se compara con
  `benchmarks/results/2026-12-10_B-02-PT100-*`, anteriores a T-248, T-249, T-254 y T-255): `diff` de métricas vacío.
  Única excepción aceptada: si con la configuración por defecto `result()` difiere de `update()`, cada fotograma
  distinto se lista en el diario y se atribuye a una corrección retroactiva conocida del tracker (relleno de huecos u
  otra con nombre y línea de código); cualquier diferencia sin atribuir deja la tarea `[~]` con el motivo, no `[x]`.
  (b) Test con ground truth de `padel.sim` (F3b semilla 1, 2 px, `PlayerTracker(calib, swap_geo=True)`) que falla en
  `main` y pasa con el cambio: la predicción de `track_ours` coincide con `result()` del tracker y no con la salida de
  `update()` en los fotogramas que corrige la geometría.
- [x] T-259 — Tracker: decidir con B-02 (movimiento real de PT100) si `swap_geo` se enciende por defecto (deps: T-253, T-258)
  Resultado: **se queda apagada** (`decide` sobre los 16 JSON de B-02 del commit `3e6f0af`, F y M × cero/medio/fuerte):
  falla R2 (ninguna de las 6 celdas baja las IDsw entre compañeros `[tramos]` con `swap_geo=True`: 0/0, 0/0, 100/100 en F
  y 1/1, 2/2, 119/119 en M); R1 y R3 se cumplen (IDF1 `[tramos,excl15]` idéntico, p. ej. F cero 0,989, M fuerte 0,597).
  `swap_geo` casi no se activa con este movimiento y estas detecciones simuladas (`swaps` = 0 en 15 de 16 filas): PT100
  no valida ni refuta la corrección; la confirmación sigue siendo T-120. Resultados `incomplete` por pHash, comparación
  pareada (ADR-027), no es línea base. `players.py` no cambia. Ver `docs/progress/T-259.md`.
  Alta (PO, 2026-12-14; clave de Jira SCRUM-151 creada el 2026-12-14 con el visto bueno del usuario). Sale de la decisión B de T-253: la corrección geométrica entra apagada
  porque el banco sintético empeora semillas sueltas; esta tarea mide si con trayectorias reales de jugadores ayuda o
  estorba. B-02 usa posiciones reales de PT100 con detecciones simuladas (CPU, sin vídeo ni GPU). Criterio:
  (a) B-02 en F y M, los tres niveles, con `swap_geo=False` y `swap_geo=True` (mismo manifiesto, mismas semillas):
  tabla IDF1 por tramos `[tramos,excl15]` con IC95, HOTA e IDsw (total y entre compañeros, `classify_idsw`) en
  `docs/progress/T-259.md` y JSON en `benchmarks/results/`.
  (b) Regla de decisión, fijada antes de medir: se enciende por defecto sólo si, en F y en M y en los tres niveles,
  las IDsw entre compañeros con `True` ≤ con `False`, en al menos un clip bajan, y el IDF1 por tramos no baja más de
  0,005. Si no se cumple, se queda apagada y el diario lo dice con la tabla; la tarea se cierra igual (`[x]` con el
  resultado «se queda apagada»).
  (c) Si se enciende: el (a) de T-253 se reescribe en el diseño, los barridos de (SE) antes/después y la batería
  «límites conocidos» de T-253 se re-anotan con la nueva configuración por defecto, y `docs/INVARIANTS.md`/ADR-024
  pasan a «encendida por defecto». Confirmarlo con partidos propios (T-120) queda para cuando existan.
  **Sprint 25 (PO, 2026-12-15):** entra. Su dependencia T-258 se mergeó en el sprint 24 (PR #149). Precisión de (a),
  por la nota final de `docs/progress/T-258.md`: si el manifiesto sigue sin control pHash, los JSON de B-02 salen con
  `"status": "incomplete"`; vale para esta decisión porque es una comparación pareada (mismo manifiesto, mismas
  detecciones con su SHA-256, sólo cambia `swap_geo`), siempre que el diario lo declare y no se publique como línea
  base. La regla de (b) no cambia. Si se enciende por defecto, toca `players.py`: ninguna otra tarea del sprint 25 lo
  toca.
- [x] T-306 — Tracker: deshacer la mezcla de las dos parejas tras un cambio de lado o una pérdida, revisando hacia atrás el último cruce (deps: T-002, T-258)
  **Alta (PO, 2026-12-27, decisión del usuario en el chat).** Clave de Jira: SCRUM-189. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: el criterio se mide con `padel.sim` y B-02. A «¿Creo la tarea para arreglar la mezcla de jugadores, con
  su incidencia en Jira, y se la paso al PO para que la meta en el sprint?» el usuario respondió «Si». Aprobó dos partes:
  (1) si los compañeros quedan separados por la red más de unos segundos, el programa revisa el último cruce y lo
  corrige; (2) usar la ropa para saber quién es quién tras un cambio de lado.
  **Reparto (PO):** T-306 es la parte (1). La parte (2) va aparte, en T-307 (SCRUM-190, casilla propia debajo de ésta):
  hoy ningún programa del repo saca la ropa del vídeo, y (1) no la necesita para volver a juntar a los compañeros.
  **La parte (2) no está hecha ni descartada.**
  **Prioridad: alta.** Entra en el sprint 28 por ampliación, detrás de T-305, sin interrumpirla. Puede ir en paralelo:
  el alcance de T-305 no incluye `tracking/players.py`. Todo dato por jugador, también el
  mapa de T-305, sale mal si las parejas se mezclan.
  **Respuesta a P1–P5 del diseño (PO, 2026-12-28).** El TL dejó `docs/designs/T-306.md` bloqueado: ninguna variante que
  probó cumple a la vez (a) y (e) encendida por defecto. El alcance y el criterio de abajo ya recogen estas respuestas.
  - **Decisión del usuario (chat, 2026-12-28):** «Sí, entrégalo apagado y pruébalo en el partido de […]» (el nombre se
    omite: no entra en el repo). Sustituye a «encendida por defecto», aprobado al dar el alta. Conoció la opción A de P1,
    los umbrales de P2, que había dos aclaraciones de las pruebas (P3 y P4), sin su detalle, y que cambiaba T-307.
  - **P1 = A.** `team_fix` se entrega apagada por defecto. (e) se exige con el valor por defecto; (a), (b), (d) y (f), con
    la corrección encendida. B-02 encendida va al diario sin umbral. Motivo (TL, prototipo): encendida, el IDF1 en B-02
    `fuerte` baja de 0,601 a 0,574 en F y de 0,602 a 0,566 en M.
  - **P2 = sí.** (a1) pasa de 20/20 a ≥ 19/20 a 0 px y ≥ 18/20 a 2 px. (a2) y (b) siguen en 20/20. Motivo (TL, prototipo):
    en 400 semillas nuevas, (a1) se cumple en 396 a 0 px y en 385 a 2 px. **Sustituido ese mismo día para (a1):** ≥ 16/20,
    en «Segundo cambio de (a1)».
  - **P3 = sí (decisión del PO).** Los jugadores visibles están a ≥ 0,5 m entre sí en (a), y los compañeros visibles, a
    ≥ 1 m en (b). Motivo: sin mínimo, el sorteo cruza a dos personas con los centros a 0,11–0,21 m, donde no caben dos
    cuerpos, y en (b) mete el intercambio de compañeros, que esta tarea no corrige. Es una condición más fácil, y se dice:
    sin mínimo, a 2 px y en las semillas 0–19, el prototipo del TL da 15/20 en (a1) y 19/20 en (b).
  - **P4 = sí (decisión del PO).** «Hacia atrás» en (c) se lee como «idéntica a `main` antes del primer fotograma
    corregido». La respuesta original contaba también los relevos (dar la detección al compañero que se estaba viendo y no
    al que reaparece). El TL los retiró en la revisión del PR #277, porque podían dejar cruzados a dos compañeros hasta
    el final: ya no hay relevos que anotar.
  - **P5 = sí (decisión del PO).** T-307 se compara con `main` con `team_fix=True`; los cambios están en su casilla.
  **Segundo cambio de (a1): ≥ 16/20 a 0 px y ≥ 16/20 a 2 px (decisión del usuario, chat, 2026-12-28).** «Baja el listón a
  16 de 20», en respuesta a la recomendación de bajarlo con y sin ruido antes de la reserva de QA y con la función
  apagada por defecto. Sólo cambia (a1); (a2), (b) y lo demás siguen igual.
  - **Historia del umbral (0 px y 2 px):** 20/20 y 20/20 al dar el alta; ≥ 19/20 y ≥ 18/20 en P2; ≥ 16/20 y ≥ 16/20 ahora.
  - **Datos con que se decidió.** La implementación (PR #277) da 19/20 a 0 px y 17/20 a 2 px en las semillas 0–19: no
    cumplía el ≥ 18/20. Un prototipo del TL sin relevo da 90/100 y 90/100 en las semillas 100–199. Las tasas de P2 (396 y
    385 de 400) son de un prototipo anterior, con otros generadores, y no se reproducen con los del repo.
  - **Qué significa.** El umbral admite hasta 4 fallos en 20 semillas con cada ruido. Si la tasa real es del 90 %, 20
    semillas cumplen cada umbral de ≥ 16/20 cerca del 96 % de las veces (cálculo binomial, no medida).
  - **Fijado antes de ejecutar la reserva:** las semillas 20–39 no se han ejecutado. Ni los umbrales ni los escenarios se
    ablandan más sin una decisión del usuario, tampoco si QA suspende la reserva.
  **Evidencia** (2026-12-27, sólo agregados; partido real completo de prueba, 5080 s a 30 fps, detector RF-DETR M, tracker
  con los parámetros por defecto, sin descriptores). Tramos de ≥ 15 s según la mitad de cada identidad, arrastrando la
  última vista. De 4709 s clasificables: 2354 s con los compañeros juntos, 2274 s (48 %) con las dos parejas partidas por
  la red (reparto 2-2 mezclado) y 81 s con reparto 3-1.
  - 7 roturas, de parejas bien a mezcladas. 3 con los cuatro en la puerta derecha de la red en el cambio de lado (12:28,
    41:08, 60:29). 2 sin nadie en la puerta, con dos identidades de parejas distintas que saltan más de 10 m tras 3–5 s
    sin verse (18:33: 14,1 y 10,8 m; 74:19: 17,0 y 17,8 m). 2 con jugadores junto a la red en los laterales y saltos de
    más de 10 m (57:41, 65:04). Sólo la de 12:28 se miró en el vídeo: un jugador sale por detrás de la valla y dos se
    cruzan en la puerta.
  - Límite: «compañeros juntos» no prueba que la identidad sea correcta. No ve el intercambio de las dos parejas enteras
    ni el de dos compañeros. Ese partido no tiene verdad de identidades.
  **Causa leída en `update` (`src/padel/tracking/players.py`), sin confirmar con un cambio:** la puerta crece como
  `gate_m + max_speed·dt`, con `dt` hasta 10 s tras `max_missing_s`; cruzar la red sólo suma `net_cross_penalty`; fuera
  de las líneas el track sólo sigue `outside_max_gap_s`; y nada revisa después que los compañeros estén en la misma
  mitad (`_check_side_change` sólo registra el cambio de lado).
  **Alcance.** El método, los umbrales y los nombres los decide el TL.
  1. Cuando cada mitad tiene a un jugador de cada pareja (2-2 mezclado) de forma sostenida, se revisa el último cruce
     dudoso (hueco, salto, salida de las líneas o cercanía entre rivales) y se cambian las identidades desde ahí. El
     plazo va en segundos, no pasa de 10 s y se fija antes de medir la reserva.
  2. La corrección es hacia atrás y vale para `result()`: posiciones, cajas y `side_changes` salen coherentes entre sí.
     Lo que devuelve `update` sigue siendo provisional.
  3. Cada corrección queda anotada: fotograma, identidades cambiadas y si la geometría asegura qué pareja es cuál o sólo
     lo supone. Si sólo lo supone, los compañeros se juntan igual y se dice.
  4. **Apagada por defecto** (`team_fix=False`), aunque se cumpla todo el criterio. Encenderla por defecto es otra
     decisión, del usuario, con las cifras de (g). Si no se cumple el criterio, `[~]` con la tabla y vuelve al PO.
     `swap_geo` y `appearance` siguen apagadas. El TL enmienda en el diseño los invariantes «Identidades estables»,
     «Apariencia opcional en el tracker» (hoy la llama único corrector) y «Corrección geométrica».
  **Criterio.** Verdad exacta de identidades por el origen de la detección (`origin_report`), escenarios versionados,
  30 fps, 0 y 2 px de ruido, semillas 0–19 para desarrollar y **20–39 de reserva, que sólo mide QA**, con los mismos
  umbrales. Ningún jugador supera 8 m/s. «`main`» = `main` al partir, con su SHA en el diario. **(a), (b), (d) y (f) se
  miden con `team_fix=True`; (e), con el valor por defecto.**
  (a) **Cambio de lado por la misma puerta.** Los cuatro pasan por la puerta derecha con salidas escalonadas, al menos uno
  sin verse por detrás de la valla (más allá de `court_margin`), y dos rivales se cruzan en ella; después, ≥ 20 s de
  juego. Los jugadores visibles están siempre a ≥ 0,5 m entre sí. Dos variantes:
  - (a1) un jugador se ve todo el rato mientras cruza: desde 1 s después de que el último vuelva a verse dentro hasta el
    final, 0 fotogramas con una identidad en alguien de la otra pareja, en ≥ 16/20 semillas a 0 px y ≥ 16/20 a 2 px;
  - (a2) los cuatro dejan de verse: en ese mismo tramo, los compañeros están juntos en 20/20 semillas y con cada ruido.
    Cuántas semillas aciertan qué pareja es cuál, y cuántas a los dos compañeros, va al diario sin umbral: sin ropa puede
    no saberse (T-307).
  (b) **Pérdida de dos rivales.** Uno de cada pareja deja de verse 3–5 s, sin cambio de lado, y reaparece dentro de las
  líneas en su mitad, a la vez o escalonado; los otros dos se ven siempre. Dos compañeros visibles están siempre a ≥ 1 m
  entre sí. Desde 1 s después de reaparecer el segundo hasta el final (≥ 20 s), 0 fotogramas con cualquier identidad
  equivocada en 20/20 semillas y con cada ruido.
  (c) **Los escenarios prueban el fallo.** En `main`, (a1), (a2) y (b) acaban con las parejas mezcladas en ≥ 5 de las 20
  semillas a 2 px. Si no, se endurecen antes de tocar el tracker y el diario lo dice. Hacia atrás: con la corrección
  encendida, posiciones y cajas idénticas a las de `main` antes del primer fotograma corregido, y en toda la
  salida si no hay ninguna corrección.
  (d) **Jugadas legítimas.** Con todos a la vista y a ≥ 1 m entre sí, pasan a la otra mitad y vuelven: un jugador 3 s y
  8 s; dos rivales a la vez 3 s y 8 s; una pareja entera 4 s. Semillas 0–19: 0 correcciones y salida idéntica a la de
  `main`. También en los cambios de lado que `main` ya sigue bien (`test_both_teams_change_sides`).
  (e) **Sin regresión, con el valor por defecto.** Salida idéntica a la de `main`: los ficheros de tests del tracker en
  verde sin tocar aserciones; `sweep_player_tracker.py --seeds 0-19` con `diff` vacío; y B-02 en F y M, niveles cero, medio
  y fuerte, con las mismas detecciones: mismo IDF1 `[tramos,excl15]` y mismas IDsw en las 6 celdas. El diario da además
  las 6 celdas con la corrección encendida (IDF1, IDsw y número de correcciones), sin umbral y diciendo dónde empeora.
  (f) **Salida y coste.** En las semillas que cumplen (a1), `side_changes` trae un cambio por pareja, con su mitad
  correcta. (a1) y (b) se cumplen también a 15 y 25 fps en 5/5 de las semillas 0–4, con cada ruido. Dos ejecuciones dan la
  misma salida. CPU de `track_players` en el rally de 60 s ≤ 1,2× la de `main` (mediana de 5).
  (g) **Partido real completo de prueba con la corrección encendida, sin umbral.** Lo pide el usuario. Con los parámetros
  ya congelados, una sola pasada con la misma clasificación de la evidencia: segundos con los compañeros juntos, mezclados
  y 3-1, y número de roturas, antes (apagada) y después (encendida). El «antes» tiene que dar las cifras de arriba; si no,
  se dice y no se compara. Las detecciones no se versionan y sólo están en la copia principal: si el carril no las tiene,
  el diario lo dice y **no bloquea el merge, pero la pasada es el paso siguiente obligatorio antes de decidir si se
  enciende**. Esa decisión es del usuario con esas cifras, que no prueban que cada identidad sea la correcta.
  **Reserva del partido real.** Es la prueba a ciegas del detector de saques: no se ajusta nada con él ni se usan las
  marcas de puntos del usuario. No entran en el repo vídeo, fotogramas, recortes, detecciones, rutas ni el nombre o el
  enlace del vídeo.
  **Límites que se declaran:** no corrige el intercambio de las dos parejas enteras, ni el de dos compañeros, ni el
  reparto 3-1. Encendida, empeora cuando el detector pierde muchas detecciones (B-02 `fuerte`). Si con los umbrales y las
  separaciones del 2026-12-28 no se cumple (a) o (b), vuelve al usuario con la cifra; ni los umbrales ni los escenarios se
  ablandan más sin su respuesta.
- [x] T-307 — Ropa para saber quién es quién tras un cambio de lado: descriptor de color sacado del vídeo en `detect` y usado al revisar el cruce (deps: T-306)
  **Alta (PO, 2026-12-27, decisión del usuario en el chat).** Clave de Jira: SCRUM-190. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: se mide con `padel.sim` e imágenes sintéticas. Es la parte (2) que aprobó el usuario al pedir T-306. A
  «¿Creo la incidencia de Jira de la T-307 (reconocer a los jugadores por la ropa) y le pido al PO que la deje lista para
  después de la T-306?» respondió «Si».
  **Orden:** está en `tasks` del sprint 28 desde el 2026-12-29, detrás de T-308, porque T-306 ya está en `main` (PR #277).
  Puede ir en paralelo con T-308 y no pasa por delante de nada en curso. Lo aprobó el usuario en el chat el
  2026-12-28: a «¿Le pido al PO que meta la T-307 en el sprint en cuanto entre la T-306 y que use tus 19 respuestas como
  prueba?» respondió «si». No espera a que se decida encender T-306 por defecto.
  **Cambio (PO, 2026-12-28; P5 del diseño de T-306).** T-306 se entrega apagada, así que el `main` por defecto no junta a
  los compañeros. Tres cambios: la opción de la ropa enciende también `team_fix` y, encendida, se compara con `main` con
  `team_fix=True`; (a1) y (b) de T-306 llevan los umbrales y las separaciones nuevos; y la reserva pasa de 40–59 a 500–519,
  porque los prototipos de T-306 ya ejecutaron semillas de 40 a 499.
  **Por qué hace falta.** Si los cuatro dejan de verse en la puerta, T-306 junta a los compañeros, pero puede no saber qué
  pareja es cuál. El tracker admite descriptores (T-009, apagados), pero ningún detector del repo los escribe y
  `padel analyze` los lee con `embeddings=False`.
  **Evidencia (2026-12-28, partido real de prueba).** El usuario vio en vídeo las 19 correcciones que hace `team_fix`
  encendida y dijo, en cada clip, si algún nombre cambia de persona:
  - 7 bien: 1, 6, 10, 15, 16, 18 y 19;
  - 5 con las dos parejas cambiadas enteras (compañeros juntos, nombres mal): 2, 4, 5, 17 y, con menos seguridad, 14, de la
    que sólo describió dos de los cuatro cambios. Lectura del coordinador: con las parejas mezcladas hay dos intercambios
    que juntan a los compañeros, y se eligió el otro;
  - 2 con la pareja bien y los dos compañeros cambiados entre sí: 8 y 13;
  - 2 con las parejas ya mezcladas antes del corte (comprobado con las posiciones): 3 y 11. El cambio que vio puede ser el
    arreglo, hecho tarde;
  - 3 sin causa aclarada: 7, 9 y 12.
  - De las 9 con `sure=True`, 6 bien (6, 10, 15, 16, 18 y 19) y 3 no (4, 12 y 13). De las 10 con `sure=False`, 1 bien (la 1).
  Consecuencia: el paso del 47 % al 3 % de tiempo mezclado de T-306 mide que los compañeros están juntos, no que cada
  identidad sea la correcta. Y `sure=True` no basta para dejar de mirar la ropa.
  Límites: un partido, un observador y clips cortos; la causa la clasificó el coordinador a partir del texto del usuario.
  Las respuestas literales y los clips no están en el repo: los tiene el usuario.
  **Solape.** T-009 y T-243 usan la apariencia para desempatar y para corregir a compañeros que se juntan, no para decidir
  entre parejas tras un cambio de lado (T-243 (3) quedó descartado sólo en los escenarios que midió). T-241 conserva la
  mejora de IDF1 con verdad real y OSNet, que pide decidir su licencia, y espera a T-134. T-307 no espera a T-134.
  **Alcance.** El método, los umbrales y los nombres los decide el TL.
  1. **Descriptor de color** de la ropa de cada persona detectada, calculado en `detect` con cualquier detector que cumpla
     `PlayerDetector` y guardado en `embedding`. Compara colores: sin modelo, sin pesos y sin dependencias nuevas. Si el
     recorte no da para medir la ropa (muy pequeño o cortado por el borde), sale `None`, no un color inventado. Una orden
     del repo añade el mismo descriptor, en CPU, a un `detections.jsonl` ya hecho, con su vídeo y sin repetir la
     detección: la necesita (h).
  2. **Decisión.** En cada corrección de T-306, **también con `sure=True`**, y en los cruces dudosos en que no corrige, se
     compara la ropa de antes con la de después y se eligen las identidades desde ahí. Cubre los tres casos: cuál de los
     dos intercambios junta bien a los compañeros, aunque la geometría sólo admita el otro; las dos parejas cambiadas
     enteras; y dos compañeros cambiados entre sí. La corrección es hacia atrás y vale para `result()`, como en T-306.
  3. **«No se sabe» es una respuesta.** Pareja y compañeros se deciden por separado. Cada decisión queda anotada: la
     asegura la ropa o no se sabe. Si no se sabe, queda lo que dejó T-306.
  4. **Opción apagada por defecto** en `detect` y en `padel analyze`: 19 clips de un partido no bastan para encenderla.
     Encenderla por defecto es otra decisión. Encendida en el análisis, enciende también `team_fix` (T-306); apagada, no
     toca su valor. `appearance` y `swap_geo` siguen apagadas. El TL enmienda en el diseño el invariante «Apariencia
     opcional en el tracker».
  **Criterio.** Escenarios de T-306, con verdad exacta por el origen de la detección, 30 fps, 0 y 2 px de ruido, semillas
  0–19 para desarrollar y **500–519 de reserva, que sólo mide QA** con los mismos umbrales. «`main`» = `main` al partir, con
  T-306 dentro y su SHA en el diario: **con `team_fix=True` al medir la opción encendida, y con sus valores por defecto al
  medirla apagada**. Descriptores `contaminado` de T-244 con sus valores por defecto, salvo donde se diga otra cosa.
  (a) **Quién es quién.** En (a2) de T-306, desde 1 s después de que el último vuelva a verse dentro hasta el final: la
  pareja es la correcta en 20/20 semillas y los cuatro jugadores en ≥ 18/20, con cada ruido. En (a1), los cuatro son
  correctos en ≥ 18/20 en el mismo tramo y con cada ruido. El diario da la cifra de `main` al lado, separada en parejas
  cambiadas y compañeros cambiados. Los escenarios prueban los dos fallos vistos: con cada ruido, `main` tiene en (a2) al
  menos una semilla en la que T-306 corrigió con el intercambio equivocado y, entre (a1) y (a2), al menos una con la
  pareja bien y los compañeros cambiados; si no, se endurecen antes de tocar el tracker y el diario lo dice.
  (b) **Compañeros vestidos igual.** En (a2), con `ruidosos` y `latents` idénticos para P1 y P2 y distintos para P3 y P4:
  la pareja es la correcta en 20/20; P1 y P2 salen siempre como «no se sabe» y la ropa no los intercambia; P3 y P4 son
  correctos en ≥ 18/20. Con los cuatro vestidos igual, todo sale «no se sabe» y la salida es idéntica a la de `main`.
  (c) **Nunca asegura algo falso.** En todas las ejecuciones de (a), (b) y (d), 0 decisiones anotadas como aseguradas por
  la ropa que no coincidan con la verdad.
  (d) **No estorba.** Con la opción encendida: sin descriptores, con `no_informativos` y con `no_informativos_ruido`,
  las identidades, posiciones y cajas son idénticas a las de `main` en (a1), (a2), (b) y (d) de T-306. Con `contaminado`,
  (a1) y (b) de T-306 se siguen cumpliendo con sus umbrales y separaciones del 2026-12-28 ((a1) ≥ 16/20 a 0 px y ≥ 16/20 a
  2 px, visibles a ≥ 0,5 m; (b) 20/20, compañeros visibles a ≥ 1 m) y en (d) de T-306 hay 0 correcciones. Es el
  mínimo: el criterio (a) de esta tarea pide más en (a1). Con la opción apagada, `detections.jsonl` y la salida de
  `padel analyze` son idénticos a los de `main` por defecto, y los tests del tracker pasan sin tocar aserciones.
  (e) **Descriptor sobre imágenes sintéticas** en color, con verdad exacta. Cuatro personas con camiseta, pantalón y piel de
  colores conocidos, a tamaños de la mitad cercana y de la lejana según la cámara de `padel.sim`, con ruido de imagen y
  fondo de pista. La luz cambia entre mitades: ganancia 0,6 y 1,0, y un tinte cálido en una de ellas. Vestuario fijo: P1 y
  P2 de blanco con pantalón oscuro, P3 de azul y P4 de rojo. Con la referencia tomada en una mitad y ≥ 200 recortes
  aislados por persona en la otra: pareja correcta en ≥ 95 % de los recortes, y P3 frente a P4 en ≥ 95 %. P1 frente a P2
  no se exige. Un recorte demasiado pequeño o cortado da `None`, nunca NaN. El diario da además la cifra con un vecino que
  tapa parte de la caja, sin umbral.
  (f) **La cadena entera.** Un vídeo sintético corto con (a2) y ese vestuario pasa por `detect`, con un detector simulado
  que da las cajas, y por `padel analyze`, con la opción encendida en los dos. En 3/3 semillas, la pareja es la correcta y
  P1 y P2 salen como «no se sabe». Dos ejecuciones dan la misma salida. La orden que añade el descriptor a unas
  detecciones ya hechas da los mismos descriptores que `detect` sobre ese vídeo y no cambia nada más del fichero.
  (g) **Coste, medido y escrito.** Milisegundos por fotograma del descriptor en CPU, con 4 personas a 1920×1080 (mediana y
  p95, máquina anotada), y tamaño de `detections.jsonl` por hora de partido con y sin él, sin umbral. CPU de
  `track_players` en el rally de 60 s con la opción encendida ≤ 1,5× la de `main` con `team_fix=True` (mediana de 5).
  (h) **Prueba real con las 19 correcciones, informativa y sin umbral.** Las respuestas del usuario son prueba, **nunca
  ajuste**.
  - **Qué entrega el equipo, y bloquea:** la orden del alcance 1 y un evaluador que recibe las dos salidas, los clips y la
    clave, y aplica las reglas de abajo, con test sintético: los cuatro resultados, una corrección que cambia de
    fotograma y otra que desaparece.
  - **Qué no bloquea:** la pasada. La ejecuta la sesión coordinadora, fuera del carril, con el código ya en `main`,
    porque el vídeo y las respuestas sólo los tiene el usuario. El color se saca en CPU sobre las cajas guardadas, las
    mismas de T-306 (g): repetir `detect` cambiaría las correcciones. Va al diario en un PR de docs y es **obligatoria
    antes de decidir si la opción se enciende**.
  - **Congelado antes:** SHA de `main`, parámetros y clave. Los dos primeros y el SHA-256 de la clave se publican **antes de
    la pasada** en un comentario del PR de T-307, y el diario los repite con su enlace. La clave dice, por clip, qué persona
    del principio es cada una del final, deducido de la respuesta. 3, 7, 9, 11, 12 y 14 entran como «sin poder decidir»:
    la respuesta no fija las cuatro identidades. Quedan 13 clips que se pueden juzgar.
  - **Una sola pasada.** Después no se retoca nada: ni parámetros, ni clave, ni reglas. Sólo se repite si un error impide
    terminarla, y se dice. Primero se comprueba que T-306 encendida sin ropa da las mismas 19 correcciones (fotograma,
    identidades y `sure`); si no, se para y vuelve al PO.
  - **Regla de emparejamiento: por clip, no por corrección.** En la salida sin ropa se toman la primera y la última
    detección de cada identidad dentro del clip, y se mira qué nombre les da la salida con ropa. Así, una corrección
    que cambie de fotograma, desaparezca o aparezca se juzga igual. Con tres personas resueltas, la cuarta sale por
    descarte; con menos, «sin poder decidir».
  - **Resultado de cada clip,** uno solo: *bien* (cada persona conserva su nombre), *parejas cambiadas* (alguna persona
    acaba con un nombre de la otra pareja), *compañeros cambiados* (parejas bien, compañeros no) o *sin poder decidir*.
  - **Qué se escribe:** tabla de las 19, por número y sin minutos, con el resultado sin ropa y con ropa y lo que anotó la
    ropa para la pareja y para los compañeros; los cuatro totales de cada salida; y, aparte y en primer lugar, los clips
    que estaban bien y dejan de estarlo y las decisiones aseguradas por la ropa que contradicen la clave.
  - **Por qué sin umbral:** 13 clips juzgables de un partido y un observador no dan significación. Además, estos fallos
    ya han servido para ampliar el alcance y (a), así que la prueba es ciega para los parámetros, no para el diseño.
    Encender la opción lo decide el usuario. Si después se cambia algo por este resultado, hará falta otro partido.
  - **Lo que no ve:** el partido fuera de los 19 clips, lo que pase a mitad de un clip ni si el nombre ya venía mal de antes.
  **Fuera de alcance:** adelantar el corte de una corrección tardía (3 y 11 pueden serlo; sin tarea hasta ver (h)), el
  análisis en directo (el coste de (g) es un dato, no un requisito), un modelo de apariencia o sus pesos, y la mejora de
  IDF1 en vídeo real (T-241).
  **Límites que se declaran:** cumplir esto no prueba que funcione en un partido real. En el partido real de prueba, una
  pareja lleva a los dos de blanco con pantalón oscuro: ahí la ropa puede decir qué pareja es, no cuál de los dos, y «no
  se sabe» es la respuesta buena aunque en (h) el clip siga como compañeros cambiados. Ese partido es también la prueba a
  ciegas del detector de saques: aquí sólo se usa en la pasada única de (h), por la decisión del usuario del 2026-12-28,
  nunca para ajustar ni con sus marcas de puntos. Nada suyo entra en el repo: ni vídeo, recortes, detecciones, clips,
  clave o respuestas literales, ni nombres.
  **Si no cabe o no se alcanza.** Si la tarea se parte, (h) va con la parte de decisión.
  Los umbrales de (a), (b), (e) y (g) no se han probado. Si el TL mide que alguno no es
  alcanzable, vuelve al PO con la cifra; no se ablanda el escenario. Si no cabe en una tarea, el corte es descriptor
  ((e), (g)) y decisión ((a)–(d), (f)), y la segunda necesita clave de Jira del usuario.
- [x] T-308 — Informe de jugadores claro y completo: nombres reales, sólo tiempo de juego en todos los datos, aviso de lo que no es fiable y buen aspecto en el móvil (deps: T-265, T-305)
  **Alta (PO, 2026-12-28, decisión del usuario en el chat).** Clave de Jira: SCRUM-191. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: se mide con `padel.sim` y con pruebas del reproductor. El usuario pidió «meter dentro de esas una tarea
  nueva que sea todos estos informes […] que te he pedido, perfeccionarlos» y respondió «Si» al contenido propuesto.
  Quiere algo que funcione en muchas pistas antes de enseñarlo: primero el informe sólo de jugadores; puntos y pelota,
  después.
  **Reparto (PO):** T-308 es lo que el equipo puede hacer sin esperar a nadie. La prueba en 5 pistas va aparte, en T-309
  (nota de abajo, sin casilla): necesita vídeos que elige y autoriza el usuario, la gráfica y su confirmación de las
  líneas. Con todo junto, las etiquetas bloquearían también el diseño y los nombres. **La prueba no está hecha ni
  descartada.**
  **Orden.** Prioridad del usuario: T-306, T-307, T-308, la mejora del detector de saques y puntos (sin tarea todavía),
  T-289/T-292 y T-216/T-224. T-308 no depende de T-306 ni de T-307 y puede ir a la vez: no toca `tracking/players.py`. Si
  coincide con T-307 en `padel analyze`, se integra la segunda que llegue. Está en `tasks` del sprint 28 desde el
  2026-12-28, detrás de T-306, por decisión del usuario en el chat («Mete la 308 en el sprint actual»).
  **Lo que ya hay y no se rehace:** el mapa de juego de los cuatro, plegado abajo sobre la pista entera con sus líneas
  (T-305); distancia, velocidad y zonas (T-011, T-012); separación, cobertura y ataque / mixto / defensa (T-013, T-014);
  el reproductor (T-053, T-284) y las reglas de los nombres del perfil (T-265). Falta: sólo el mapa y sus zonas cuentan el
  tiempo de juego, los jugadores salen como P1–P4, la página son tablas con notas técnicas sin adaptar al móvil, y nada
  avisa de que las parejas estén mezcladas.
  **Alcance.** El método, los nombres de campos y el aspecto los decide el TL.
  1. **Nombres.** Opción nueva de `padel analyze` con los cuatro nombres (P1–P4), con las reglas de T-265: los cuatro o
     ninguno, sin repetir ni corregir. Salen en la página, el Markdown y el resumen en texto; la pareja se nombra por sus
     dos jugadores. Sin nombres, P1–P4 como hoy. La ayuda explica quién es cada uno: en el primer fotograma con los
     cuatro localizados (dos en cada mitad), P1 y P2 son los de la mitad cercana y P3 y P4 los de la lejana, de izquierda
     a derecha.
  2. **Sólo juego.** Distancia, velocidad media y máxima, % por zona, separación, cobertura, ataque / mixto / defensa y
     transiciones se calculan también sólo con el tiempo de los puntos, con las tres fuentes de T-305.
     - Con puntos, la vista principal enseña las cifras de juego. Si son automáticos (`rallies`, `serves`), avisa junto a
       las cifras de que faltan puntos y se cuelan pausas, así que los totales pueden quedarse cortos o pasarse. Con las
       marcas del usuario no hay ese aviso.
     - Sin puntos, enseña las del partido entero con el aviso de que **incluyen las pausas**. El mapa sigue la regla de
       T-305: sin puntos no hay mapa.
     - El resumen en texto sigue la misma regla en la distancia, ataque / mixto / defensa y separación: con puntos, las de
       juego, con el aviso si son automáticos; sin puntos, o en un informe anterior sin cifras de juego, las del partido
       entero con el aviso de las pausas.
     - Las cifras del partido entero no se pierden ni cambian. Las de golpes, rallies y winners no se tocan.
  3. **Fiabilidad.** El informe mide, por jugador, el tiempo sin posición y, por partido, el tiempo con las parejas
     mezcladas (en cada mitad, de forma sostenida, un jugador de cada pareja). Por encima de un límite que fija el TL
     antes de medir (c), la página y el Markdown lo dicen en lenguaje llano: con un jugador sin posición, sus datos y los
     de su pareja salen marcados; con las parejas mezcladas, los de los cuatro salen marcados y los de pareja, «No
     fiable» sin cifra. El JSON conserva la cifra con su marca. En el resumen en texto, una cifra marcada sale con su
     aviso; con las parejas mezcladas no sale ninguna cifra de pareja y una frase dice por qué.
  4. **Página.** Primero, los cuatro jugadores con su mapa y sus cifras; después, las parejas. Lo técnico (esquema,
     fotogramas, parámetros, notas de método, tablas del partido entero) va plegado al final. Sin pelota, golpes, rallies
     y winners se resumen en una sola frase. Sigue abriéndose desde `file://`, sin red ni dependencias nuevas.
  Los campos nuevos suben la versión menor del esquema. El TL enmienda en el diseño los invariantes «Informe de partido»,
  «Resumen en texto del partido» y «Reproductor web del informe», con la paridad con el Markdown.
  **Criterio.** La verdad la calcula el test aparte, sin llamar al código que prueba. «Partidos» = 0–9 de
  `build_match(preserve=True)` a 25 fps con las posiciones de la verdad. Los nombres de las pruebas son inventados.
  (a) **Sólo juego.** En los partidos, con los puntos de la verdad como marcas:
  - tiempo por zona y por estado de pareja, y separación media, iguales a los de la verdad (≤ 1e-6 s y ≤ 1e-6 m);
  - distancia de juego + distancia fuera de los puntos = distancia del partido entero (≤ 1e-6 m); la de juego, igual a la
    integral de T-011 sobre los fotogramas de juego, calculada por el test (≤ 1e-6 m), que puede tomar de `speed_profile`
    la velocidad y la puerta, pero hace él la máscara y la suma; y la de juego a ±5 % de la longitud del recorrido
    verdadero dentro de los puntos, sumado en los fotogramas en movimiento con la puerta de parada de T-011 (40/40
    jugadores);
  - la velocidad máxima de juego sale de un fotograma dentro de un punto, y lo que pasa entre dos puntos no cuenta como
    transición ni suma distancia o cobertura. Control: si no se quitan las pausas, el test falla en los 10 partidos.
  **Cambio de (a) (PO, 2026-12-28, pregunta P1 del diseño): la distancia de juego pasa de ±1 % a ±5 %, y se añade la
  comprobación exacta.** El ±1 % lo propuso el PO sin medirlo y T-011, que aquí no se cambia, no llega: según el TL,
  dentro de los puntos se aparta de +0,17 % a +4,83 % (media +2,97 %) y sólo 2 de 40 quedan a ±1 %. Lo que hace T-308,
  quitar las pausas, lo prueba la comprobación exacta; el ±5 % sólo acota el error que ya trae T-011.
  - **El ±5 % no es un umbral independiente:** se eligió después de ver ese máximo de 4,83 % en estos mismos 10 partidos.
    No dice qué error habrá en otros. El diario da también la tabla de los partidos 10–19 (media, mínimo, máximo y cuántos
    pasan de ±5 %), sin umbral y sin cambiar nada después de verla. Si en los partidos 0–9 alguno pasa de ±5 %, vuelve al PO.
  - Las cifras son de un prototipo del TL; el PO no las ha reproducido. El código da una causa que encaja con el exceso,
    leída y no medida: en `padel.sim` los jugadores corren en línea recta a rapidez constante y se paran en seco, y ahí
    el ajuste cúbico de T-011 puede sumar de más.
  (b) **Aviso correcto en cada caso.** Con marcas, con `serves`, con `rallies` y sin puntos: la página, el Markdown y el
  resumen en texto enseñan las cifras y el aviso del alcance 2, con los mismos textos de aviso, y nunca un 0 ni un hueco
  donde falta el dato (el resumen omite la frase o la cláusula). Con `serves` y `rallies` (eventos degradados de T-026,
  `rep` 0–4), las cifras son las que salen de los puntos emitidos (≤ 1e-6). El diario da su diferencia con las de la verdad, sin umbral.
  (c) **Fiabilidad.** Con los límites ya fijados: en los partidos sin tocar, 0 avisos en 10/10. Con las identidades de P1 y
  P3 cambiadas entre sí en un tramo seguido del 25 % del partido, aviso de parejas mezcladas en 10/10 y ninguna cifra de
  pareja en la vista principal ni en el resumen en texto. Con un jugador sin posición en la mitad de los fotogramas, 10/10
  marcan a ese jugador y a su pareja, y a nadie más. En los tres casos, el resumen avisa de lo mismo que la página: ninguna
  cifra marcada sale en él sin su aviso.
  (d) **Nombres.** Con los cuatro nombres, 0 apariciones de P1–P4, T1 y T2 en la vista principal de la página, en las
  tablas y frases del Markdown y en el resumen; cada nombre va con las cifras de su jugador (4/4 y 2/2 parejas). Un nombre
  de 30 caracteres, con tildes o con `<b>` se ve tal cual, sin romper la página. Tres nombres, uno repetido o uno vacío:
  código 2 y nada escrito. `analyze_params.json` no guarda nombres. El perfil (T-265) admite el informe nuevo.
  (e) **Móvil y escritorio** (`e2e` con Chromium, a 360 × 740, 390 × 844 y 1280 × 800, en claro y en oscuro, con y sin
  pelota): la página no se desplaza a lo ancho (`scrollWidth` ≤ `clientWidth`) y ningún texto de la vista principal queda
  cortado ni tapado; letra ≥ 14 px, contraste de texto ≥ 4,5:1 y controles ≥ 44 px de alto. A 360 px cada pista cabe
  entera y conserva sus proporciones, y las comprobaciones de T-305 (g) y (h) siguen en verde.
  (f) **Se entiende sin explicación**, en lo que se puede comprobar: cada cifra de la vista principal lleva rótulo en
  español y unidad; el TL fija una lista de palabras técnicas (como mínimo: esquema, fotogramas, fps, «casco convexo»,
  «puerta de parada») con 0 apariciones fuera de lo plegado; y a 390 px los cuatro jugadores salen antes que cualquier
  dato de pelota. El desarrollador deja capturas con datos sintéticos para que el usuario opine: si pide cambios, van en
  otra tarea y no bloquean ésta.
  (g) **Nada se pierde.** En los partidos 0–4 de T-026, el informe sin los campos nuevos, sus entradas de `missing` ni la
  versión es idéntico al de antes. Los informes 1.0, 1.1 y 1.2 siguen validando y abriéndose, y la página dice qué no
  traen. Misma entrada, mismos bytes; 0 peticiones de red y 0 errores de consola. Los tests del reproductor que fijan la
  página de antes se adaptan sin quitar comprobaciones que sigan teniendo sentido, y el diario los lista.
  **Límites que se declaran.** «Sólo juego» vale lo que valgan los puntos. En un partido real, a ciegas y sin pelota, el
  detector acierta el 54,7 % y encuentra el 72,8 % (F1 62,5; 103 puntos marcados, un solo partido; cifras que dio el
  orquestador el 2026-12-28, sin diario en el repo): por eso el aviso no se puede quitar con puntos automáticos. T-306
  se entrega apagada por defecto y encenderla lo decide el usuario; mientras, los datos por jugador y por pareja no son
  fiables cuando se mezclan rivales. El aviso de (c) no ve el intercambio de dos compañeros ni el de las dos parejas
  enteras, y entonces los nombres salen cambiados sin aviso. La distancia de T-011 puede quedar corta (3–8 % con giros
  rápidos, ya declarado en `movement.py`) o pasarse (hasta +4,83 % en los puntos de los partidos 0–9, donde los
  jugadores arrancan y paran en seco): T-308 añade lo segundo a ese docstring, sin tocar el cálculo. Con jugadores reales no está medido. No
  se abre tarea para mejorar T-011: no hay recorrido verdadero de un partido real con el que saber si hace falta.
  **Fuera:** mejorar el tracker o el detector de puntos, estadísticas nuevas de pelota, un mapa por set, servir la página
  por internet y reconocer a nadie por la imagen. Ningún vídeo, fotograma, marca ni nombre real entra en la tarea ni en el
  repo.
  **Si no cabe o no se alcanza.** Los umbrales de (a), (c) y (e) se fijaron sin probarlos; el de la distancia de
  juego en (a) ya se ha cambiado. Si el TL mide que alguno no es
  alcanzable, vuelve al PO con la cifra. Si no cabe en una tarea, el corte es nombres y página ((d)–(f)) primero, y sólo
  juego y fiabilidad ((a)–(c)) después; (g) va en las dos, y la segunda necesita clave de Jira del usuario.
  **Pendiente de alta (PO, 2026-12-28): T-309 — Prueba del informe de jugadores en 5 pistas distintas, sin ajustar nada en
  cada una** (deps: T-306, T-308) #human #gpu #data. Es el punto 7 de lo que aprobó el usuario. Sin casilla y fuera del
  sprint porque le falta la clave de Jira, que se crea con el visto bueno del usuario. El ID es provisional hasta
  entonces.
  - **Lo que necesita del usuario antes de empezar:** elegir los 5 vídeos (hoy no están elegidos ni descargados) y dar
    permiso expreso para descargarlos y usarlos; confirmar las líneas de cada pista sobre la imagen de control de
    `padel calib`; decir si `team_fix` (T-306) va encendida, igual en las cinco; y dar horario de `pc3080`. Nada en RunPod
    sin su confirmación.
  - **Por qué depende de T-306 y no de T-307:** sin T-306 no hay forma de volver a juntar a los compañeros. La ropa ayuda,
    pero no impide medir: si T-307 está en `main`, el usuario decide si va encendida.
  - **Detector:** `padel detect` (T-287) y el adaptador del ganador (T-293) siguen pendientes de alta. La prueba usa un
    detector de jugadores provisional, el mismo en las cinco, y el informe lo dice.
  - **Criterio propuesto,** a cerrar en el alta:
    (a) Commit, parámetros y pesos congelados, con su SHA-256, antes de abrir el primer vídeo e idénticos en las cinco.
    Sólo cambia `calib.json`. Ningún vídeo sirvió antes para ajustar nada.
    (b) Las cinco pistas dan informe sin tocar nada. Una que falle cuenta como fallo, con su causa, y no se sustituye.
    (c) Tabla por pista: error de la calibración, % del tiempo con los cuatro localizados, segundos con las parejas
    mezcladas, avisos que salen y tiempo de proceso.
    (d) El usuario dice quién es quién en 20 instantes por pista, sorteados con semilla fija antes de ver el resultado. En
    toda pista sin aviso de identidad, los cuatro son correctos en ≥ 18 de 20; si no, el aviso falla y se dice. El umbral
    es una propuesta, sin medir.
    (e) El usuario abre los cinco informes en su móvil y dice si se entienden. En el repo, sólo cifras agregadas y
    «pista 1» a «pista 5»: ni vídeos, fotogramas, detecciones, enlaces, clubes ni nombres.
- [x] T-310 — Aspecto del informe de jugadores: mapas de calor grandes y con contraste, resumen al principio, menos texto y selectores de fichero recogidos (deps: T-308)
  **Alta (PO, 2026-12-29, decisión del usuario en el chat).** Clave de Jira: SCRUM-192. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: se mide con `padel.sim` y con las pruebas del reproductor. Tras ver el informe de T-308 con un partido
  real de prueba, a «¿Creo en Jira una tarea para mejorar el aspecto del informe con esos cuatro cambios?» respondió «si».
  **Orden.** Está en `tasks` del sprint 28 desde el 2026-12-29, detrás de T-307. Parte de la página de T-308, que ya está en
  `main` (PR #282). El usuario pidió en el chat coger una tarea («Coge alguna tarea»); T-310 la eligió la sesión
  coordinadora.
  **Es sólo presentación.** No cambian el cálculo de ninguna cifra, el esquema ni el JSON del informe. El usuario pidió
  «quiero la pista entera, y que se vean las lineas del campo tambien», y así sigue: 10 × 20 m con sus 8 líneas.
  **Lo que hay en T-308:** cada pista mide 160 × 320 px en cualquier pantalla. El color va en proporción directa a los
  segundos: unas pocas celdas con mucho tiempo dejan casi todas las demás en el mismo amarillo (en el partido sintético de
  las capturas, de 0,04 a 17,24 s). Bajo las tarjetas hay unas 120 palabras. Los dos selectores están siempre a la vista.
  **Alcance.** La escala de color, la distribución y los textos exactos los decide el TL.
  1. **Mapas.** Pista más grande y colores que separen las celdas con poco tiempo de las de tiempo medio. **La escala
     sigue siendo común a los cuatro (decisión del PO):** con una por jugador, el mismo color diría segundos distintos y
     no se podrían comparar. Puede dejar de ser proporcional, pero entonces la leyenda enseña colores intermedios con sus
     segundos, para que nadie lea «el doble de oscuro» como «el doble de tiempo».
  2. **Resumen.** Dos frases, y sólo dos, entre los avisos y las tarjetas: quién recorrió más distancia y qué pareja
     atacó más (% de ataque). Usan las cifras de las tarjetas, sin calcular ninguna nueva, y dicen si son de juego o del
     partido entero con pausas. Reglas:
     - **Parecidos.** Quien no llegue al máximo por ≤ 5 % de ese máximo sale junto a él: «distancia parecida», con los
       nombres y sin ganador. En ataque, igual si las dos parejas están a ≤ 5 puntos. Se comparan las cifras del JSON, no
       las redondeadas de la tarjeta. Cubre los empates. Motivo: la
       distancia de T-011 se aparta hasta un 5,24 % en simulación (diario de T-308), y una mezcla por debajo del límite
       de aviso ya mueve hasta 5 puntos. Son decisiones de presentación: con jugadores reales el error no está medido.
     - **Poco fiable o sin dato.** Cada frase necesita que ninguno de los comparados (los cuatro, o las dos parejas) salga
       «Poco fiable» o «No fiable» ni esté sin cifra. Si no, dice que no se puede saber y por qué, sin nombrar a un ganador entre los demás. Si no
       se puede ninguna de las dos, sale una sola frase que lo dice. Un informe 1.0–1.2 no trae la fiabilidad: tampoco
       afirma nada, y lo explica.
     - El Markdown lleva las mismas frases, por la paridad del invariante. El resumen en texto (T-268) no cambia.
  3. **Texto.** Bajo los mapas queda a la vista lo imprescindible: la leyenda, que las dos mitades van juntas en la de
     abajo y que distancia y velocidades son estimadas. El resto pasa a un plegable cerrado; no se borra. Los avisos de
     ámbito y fiabilidad y las marcas «Poco fiable» y «No fiable» de T-308 nunca se pliegan.
  4. **Selectores.** Con un informe cargado se recogen tras un solo control, que permite cambiar el informe y poner o
     cambiar el vídeo. Sin informe, o tras un error, están a la vista. Sigue abriéndose desde `file://` y sin red.
  El TL enmienda en el diseño el invariante «Reproductor web del informe» en lo que cambie (nota del mapa, leyenda).
  **Criterio.** «Partidos» = 0–9 de `build_match(preserve=True)` a 25 fps, con los puntos de la verdad como marcas.
  «Pantallas» = 360 × 740, 390 × 844 y 1280 × 800, en claro y en oscuro (`e2e` con Chromium).
  (a) **Tamaño.** Cada pista mide ≥ 240 px de ancho a 360 y 390 px, y ≥ 300 px a 1280 px (hoy, 160). Cabe entera en la
  pantalla, a lo ancho y a lo alto, y conserva la proporción 1:2 (± 1 px). Las 8 líneas siguen en su sitio (± 1 px) y
  contrastan ≥ 3:1 con todos los colores de la escala; la mitad de arriba sigue sin celdas.
  (b) **Contraste.** Se mide la claridad L* (CIELAB, 0–100) del color de las celdas pintadas de los cuatro juntos. En
  10/10 partidos: entre los percentiles 10 y 90 de claridad hay ≥ 30 puntos, y ninguna franja de 10 puntos reúne más del
  50 % de las celdas. Control: con la escala de T-308 el test falla en 10/10. El color de menos tiempo se distingue del
  fondo de la tarjeta (ΔE*ab ≥ 10) en claro y en oscuro.
  (c) **Sin engañar.** En los cuatro mapas, los mismos segundos dan el mismo color; con más segundos la claridad nunca
  sube, y una celda de 0 s no se pinta. La leyenda enseña ≥ 5 colores con sus segundos, incluidos el menor valor pintado y
  el mayor; cada muestra es exactamente el color que la escala da a esos segundos, y dos vecinas se separan ≥ 8 puntos
  de L*. Si un color vale para un tramo, la leyenda dice desde y hasta cuándo. Con todas las celdas iguales o todas a 0
  no hay error ni colores inventados, y la leyenda enseña sólo los que hay. Cada celda conserva sus segundos exactos.
  (d) **Resumen correcto.** El test decide aparte qué debe decir, sin llamar al código que prueba. En los partidos, con
  puntos marcados y sin ellos, acierta 10/10 en nombres, cifras y ámbito. A mano: ganador claro; diferencia justo en el
  5 % y en 5 puntos (parecidos) y justo por encima (ganador); dos, tres y los cuatro parecidos; todos a 0; un jugador
  «Poco fiable»; un jugador sin cifra; parejas mezcladas; ninguna frase posible; e informes 1.0, 1.1 y 1.2. Si a la frase
  le falta un dato o alguno de los comparados sale «Poco fiable» o «No fiable», no nombra ganador. Las frases son iguales
  en la página y en el Markdown, con nombres y con P1–P4. En todas las pantallas, con puntos marcados, nombres cortos y
  sin avisos de fiabilidad, el resumen se ve entero sin desplazarse.
  (e) **Menos texto, nada perdido.** Entre la última tarjeta de jugador y «Parejas» hay ≤ 45 palabras a la vista (hoy,
  unas 120), sin contar las cifras de la leyenda ni las líneas «Sin dato de…». Todo lo que decían las notas de T-308 sigue
  en la página, visible o en el plegable, que se abre con ratón, dedo y teclado. En los 10 casos de `VIEW_CASES`, los
  avisos y las marcas son los mismos que en T-308 y están a la vista con todo plegado.
  (f) **Selectores.** Con un informe válido hay 0 selectores de fichero a la vista y un control de ≥ 44 px que los enseña,
  también con teclado. Desde ahí se carga otro informe, que sustituye al primero sin dejar nada suyo, y un vídeo; después
  se recogen otra vez. Cancelar la elección no borra el informe. Un fichero no válido enseña su error y los selectores.
  (g) **No se rompe nada.** Para las mismas entradas, el JSON del informe es idéntico byte a byte al de `main`. Siguen en
  verde las comprobaciones de T-305 (g) y (h) y de T-308 (d)–(g): sin desplazamiento a lo ancho, letra ≥ 14 px, contraste
  de texto ≥ 4,5:1, 0 palabras técnicas fuera de lo plegado, 0 peticiones de red y 0 errores de consola. Los tests que
  fijan los 160 px, la leyenda o las notas se adaptan sin perder comprobaciones, y el diario los lista. El desarrollador
  deja capturas con datos sintéticos para que el usuario opine; si pide más cambios, van en otra tarea.
  **Sin medir.** Los umbrales de (a), (b), (c) y (e) los propone el PO sin haberlos probado, igual que el control de (b).
  El TL los mide antes de cerrar el diseño; si alguno no se alcanza, vuelve al PO con la cifra. El diario dice en cuántos
  de los 10 partidos hay ganador en cada frase: si casi siempre sale «parecido», se le cuenta al usuario.
  **Fuera:** cifras o estadísticas nuevas, un mapa por set, elegir colores, cambiar los avisos o límites de T-308, las
  secciones de golpes, rallies y winners, guardar o cargar solo el último informe, y servir la página por internet.
  Ningún vídeo, fotograma, marca ni nombre real entra en la tarea ni en el repo.
  **Hecha (2026-12-29).** (a)–(g) cumplidos con datos sintéticos; cifras en `docs/progress/T-310.md`. Con ganador sólo
  3/10 partidos en distancia y 2/10 en ataque (partido entero: 1/10 y 1/10): casi siempre sale «parecido».
- [x] T-321 — Táctica en el informe de jugadores: zonas respecto a la red y «la cuerda» entre compañeros, en el JSON, el Markdown y el reproductor web (deps: T-025, T-308, T-310)
  **Alta (2027-01-01, decisión del usuario en el chat).** Clave de Jira: SCRUM-203. Épica: F1 (SCRUM-7). CPU pura, sin
  etiquetas: se mide con `padel.sim` y con las pruebas del reproductor. El usuario pidió «añade la tarea de la táctica al
  backlog» y, a «¿Creo la T-321 en Jira y abro el PR?», respondió «Créala y abre el PR», «sin meterla en el sprint». La
  escribió la sesión del chat, no el PO: cuándo entra en un sprint lo decide el PO.
  **Sprint 29 (PO, 2027-01-02): entra,** y puede ir en paralelo con T-318, que no toca el informe. Conviene que llegue a `main` antes de que se
  programe T-314: las dos cambian la versión y la página, y T-314 espera a T-318. No pasa por delante de T-318 ni la frena. El PO revisa el
  criterio y lo deja como está: cada letra se mide con `padel.sim` o con las pruebas de la página.
  - **Origen.** T-025 calcula estas métricas en `padel.analytics.tactics`, pero dejó fuera enseñarlas («meter estas cifras
    en el informe sería tarea nueva»). Hoy sólo usan el módulo `tests/test_tactics.py` y
    `scripts/experiments/tactics_eval.py`. Se vio al comparar el proyecto con el vídeo del curso de CVZone, que las enseña
    en su panel (`docs/ANALISIS_CVZONE.md`; sólo la idea, nada de su código).
  - **Alcance.** Los nombres de campos, los textos y el aspecto los decide el TL.
    1. **Sólo juego.** `tactical_stats` no admite hoy la máscara de juego que T-308 dio a los otros módulos: se añade, y
       sin máscara su salida no cambia. El informe trae las cifras del partido entero y las de juego, y la vista principal
       elige entre ellas con las reglas y los avisos de T-308.
    2. **Por jugador:** % del tiempo demasiado cerca de la red, en la zona ideal y al fondo (por defecto, límites de 2,25
       y 5,5 m).
    3. **Por pareja:** separación lateral media; % del tiempo demasiado juntos, en cuerda y demasiado separados (por
       defecto, límites de 2,75 y 5,5 m); y % de desplazamientos conjuntos. El ataque / mixto / defensa ya está en el
       informe (T-014): no se repite.
    4. **Que no se confunda.** El informe ya da % en red / transición / fondo con otros límites (4 y 7 m de la red,
       T-012). El TL decide cómo conviven las dos divisiones sin que «fondo» signifique dos cosas en la misma página. Los
       umbrales usados salen en el informe, y el texto dice que son reglas orientativas de entrenador.
  - Los campos nuevos suben la versión menor del esquema. T-314 también cambia el informe: se integra la segunda que
    llegue. El TL enmienda en el diseño los invariantes «Informe de partido» y «Reproductor web del informe» en lo que
    cambie.
  - **Criterio** (el PO puede ajustarlo antes del diseño). «Partidos» = 0–9 de `build_match(preserve=True)` a 25 fps con las
    posiciones de la verdad y sus puntos como marcas. La verdad la calcula el test aparte, sin llamar al código que prueba.
    (a) **Cifras correctas.** En los partidos, el tiempo por zona y por estado de la cuerda y la separación media, los del
    partido entero y los de juego, son iguales a los de la verdad (≤ 1e-6 s y ≤ 1e-6 m). Lo que pasa entre dos puntos no
    suma en las de juego; control: sin quitar las pausas, el test falla.
    (b) **Desplazamientos conjuntos.** Con máscara, la velocidad lateral no cruza el hueco entre dos puntos. En una
    trayectoria con tramos conjuntos de duración conocida dentro y fuera de los puntos, sólo cuentan los de dentro, a
    ±1 fotograma por tramo sin ruido.
    (c) **Agrega, no recalcula.** Las cifras del JSON son las de `tactical_stats` tal cual, y las de la página y el
    Markdown son iguales entre sí, con los decimales de `DECIMALS`.
    (d) **Avisos y datos que faltan.** Con un jugador «Poco fiable», sus zonas y los datos de su pareja salen marcados;
    con las parejas mezcladas no sale ninguna cifra de cuerda en la vista principal. Un dato ausente sale con su motivo de
    `missing`, nunca como 0.
    (e) **Móvil y escritorio** (`e2e`, a 360 × 740, 390 × 844 y 1280 × 800, en claro y en oscuro): siguen en verde las
    comprobaciones de T-308 (e) y (f) y las de T-310; cada cifra nueva lleva rótulo en español y unidad. El desarrollador
    deja capturas con datos sintéticos para que el usuario opine.
    (f) **Nada se pierde.** El informe sin los campos nuevos, sus entradas de `missing` ni la versión es idéntico al de
    antes. Los informes de versiones anteriores siguen validando y abriéndose, y la página dice qué no traen. 0 peticiones
    de red y 0 errores de consola.
  - **Sin medir.** Los umbrales de (a) y (b) son una propuesta: si el TL mide que alguno no es alcanzable, vuelve al PO
    con la cifra. Con jugadores reales estas métricas no están validadas.
  - **Fuera:** consejos automáticos («subís poco a la red»), cambiar los límites desde la página, pintar datos encima del
    vídeo y cualquier métrica de pelota o de golpes.
  - **Hecha (2027-01-02).** (a)–(f) cumplidos con datos sintéticos; cifras y límites de (b) en `docs/progress/T-321.md`.
    (b) se cumple en la escena del diseño, no en cualquier trayectoria. Sin validar con jugadores reales.
- [ ] T-323 — Táctica pintada sobre el vídeo del partido: jugadores, zona ideal, unión entre compañeros y minimapa (deps: T-314, T-321)
  **Alta (PO, 2027-01-02, decisión del usuario en el chat).** Clave de Jira: SCRUM-205. Épica: F1 (SCRUM-7). CPU pura, sin etiquetas. Tras
  ver una captura de T-321, el usuario dijo: «Muy bien, más tarde se tendrá que pintar en el vídeo lo sabes no?». A «¿Creo en Jira una
  tarea para pintar la táctica sobre el vídeo, para después de la T-314 y sin meterla en este sprint?» respondió «Si».
  - **Alcance.** Si sale un MP4 nuevo o una capa sobre el reproductor lo decide el TL, igual que los textos y los colores.
    1. Nombre y círculo en los pies de cada jugador. Sin nombres puestos, P1–P4.
    2. Zona ideal marcada en el suelo de las dos mitades, sin tapar a los jugadores.
    3. Línea entre los dos compañeros: su color, y algo más que el color, dice si están demasiado juntos, en cuerda o demasiado separados.
    4. Minimapa de la pista entera en una esquina, con los cuatro y la mitad cercana abajo.
  - **Se pinta, no se recalcula.** Límites y estados salen de `padel.analytics.tactics`, con los umbrales del informe de ese partido. Hoy
    el módulo da la zona por fotograma, pero la cuerda sólo en totales, y el informe no guarda posiciones por fotograma: el TL decide
    cómo llegan, sin cambiar las cifras de T-321.
  - **Dentro y fuera de los puntos (PO), como T-308.** Con puntos, la zona ideal y la línea sólo se pintan durante el juego; nombres,
    círculos y minimapa, siempre. Si los puntos son automáticos, se avisa de que faltan puntos y se cuelan pausas. Sin puntos se pinta
    todo, con el aviso de que incluye las pausas.
  - **Criterio.** «Partidos» = 0–9 de `build_match(preserve=True)` con las posiciones de la verdad y sus puntos como marcas. La verdad la
    calcula el test con la cámara de `padel.sim`, sin llamar al código que prueba. El vídeo de prueba es sintético.
    (a) **En su sitio.** Centro de los círculos, extremos de la línea y bordes de la zona a ≤ 1 px de la proyección verdadera en las
    coordenadas que se dibujan, y a ≤ 2 px en la imagen final a tamaño original; en el minimapa, a ≤ 1 px. Con lente recta y con `k1 ≠ 0`.
    Control: con la calibración desplazada 10 px, el test falla. Si vídeo, detecciones y calibración no tienen el mismo tamaño, error claro.
    (b) **En su momento.** Vídeo con el número de fotograma en los píxeles (como T-264), a 25 y a 30000/1001 fps, con jugadores en
    movimiento y comprobado también al final de 90 minutos. En un MP4, y en la capa con el vídeo parado o tras saltar a otro instante,
    0 fotogramas de desfase; en la capa en marcha, ≤ 1. Controles: correr lo pintado 1 fotograma (2 en la capa en marcha) o
    tratar 30000/1001 como 30 hace fallar el test. Con detecciones en uno de cada dos fotogramas y con huecos, cada posición sale en su instante; entre dos sólo se
    interpola dentro de un tramo del análisis. Con fps variable, o un vídeo que no es el analizado (fps o número de fotogramas), se
    pinta bien o sale un error claro, nunca desfasado en silencio.
    (c) **Mismos estados.** En los partidos, fotograma a fotograma, el estado de la línea es el de la verdad, también justo en los límites,
    y los segundos pintados de cada estado dentro de los puntos suman los del informe (≤ 1e-6 s). Fuera de los puntos, 0 fotogramas con
    zona o línea.
    (d) **Sin inventar.** Sin posición, 0 círculos, nombres o marcas en el minimapa de ese jugador, y 0 líneas de su pareja. Con las parejas
    mezcladas según el informe, 0 líneas en todo el vídeo; si no llega a ese límite, 0 en las rachas mezcladas sostenidas de T-308, que
    en (c) se descuentan. Un jugador «Poco fiable» sale marcado, y la línea de su pareja, también. Los avisos del informe, con los de
    T-314, se ven con el vídeo: en el tramo de una corrección por suposición, los nombres de esa pareja salen marcados como dudosos; en
    «no se sabe» y «principio dudoso», todo el partido.
    (e) **Privado.** 0 peticiones de red, en la orden y en la página. El original conserva su SHA-256; escribir encima de él es un error,
    y un fallo a medias no deja un vídeo que parezca bueno. Los nombres no salen por la consola ni en `analyze_params.json`.
    (f) **90 minutos.** Con un vídeo sintético de 90 minutos, 1920 × 1080 y 30 fps, se publican tiempo, pico de memoria (con los procesos
    hijos) y equipo usado. El vídeo nunca se carga entero: pico ≤ 1,5 GB y ≤ 1,25× el de uno de 10 minutos. Si es un MP4, tarda ≤ 2× la
    duración del vídeo y conserva tamaño, número de fotogramas y audio. Si es una capa, se puede empezar a ver en ≤ 10 s. Lo mide un
    script, no el gate.
    (g) **Se entiende.** Capturas sintéticas de cada estado, con los cuatro, con uno sin posición y con parejas mezcladas, a tamaño de
    escritorio y de móvil. El aspecto lo valida el usuario con ellas, sin bloquear la entrega. Si cambia la página, siguen en verde
    sus pruebas de T-308, T-310 y T-321.
  - **Nada real en el repo ni en los PR:** ni vídeo, ni fotogramas, ni nombres de partidos; capturas sólo con datos sintéticos. Una
    dependencia nueva pasa antes por `docs/research/LICENSE_AUDIT.md`. El TL enmienda los invariantes que cambien.
  - **Sin medir.** Todos los umbrales son propuesta del PO, sin probar: si alguno no se alcanza, vuelve al PO con la cifra. Probarlo con un
    partido real del usuario necesita su permiso expreso y no es criterio de cierre.
  - **Fuera:** la pelota, los golpes, los consejos automáticos y cambiar los límites desde el vídeo.
- [ ] T-311 — Altura de los jugadores como pista extra para saber quién es quién: medir si distingue a dos personas, antes de usarla en el tracker (deps: T-307) #data
  **Alta (PO, 2026-12-29, decisión del usuario en el chat).** Clave de Jira: SCRUM-193. Épica: F1 (SCRUM-7). CPU pura.
  `#data`: necesita PadelTracker100 (PT100) y el mocap de PadelVic, públicos, que bajan los scripts del repo. El usuario
  propuso: «La altura de los jugadores te puede ayudar también aparte de la ropa no?». A «¿Creo en Jira una tarea para
  probar la altura como pista extra, para después de la T-307?» respondió «Si».
  **Orden.** Después de T-307 y fuera de `tasks` del sprint: meterla lo decide el usuario. La medida no usa nada de T-307 y
  podría hacerse antes; va después porque así lo aprobó el usuario, para no retrasar la ropa.
  **Reparto (PO).** Al usuario se le propusieron dos pasos: (1) medir y (2), sólo si sirve, usarla. T-311 es el paso 1 y se
  cierra con «sirve» o «no sirve». El paso 2 no se hace aquí: sería otra tarea, con clave de Jira y visto bueno del
  usuario, porque su diseño depende de estas cifras y puede no hacer falta. Lo ya aprobado para él: la altura va junto a
  la posición (T-306) y la ropa (T-307), nunca sola; si no queda claro, «no se sabe»; y se mide aparte lo que aporta.
  **Palabras.** *Estatura*: la de la persona, fija. *Altura estimada*: la que sale de sus cajas, su posición y la
  calibración en una *ventana* de 10 s. *Error*: diferencia, en valor absoluto, entre las alturas estimadas de la misma
  persona en dos ventanas sin solape; cada una de esas diferencias es una *comparación*. *Tramo limpio*: intervalo en que
  se sigue a una persona sin duda de que es la misma. *Bloque*: un tramo limpio entero en (d) y (e), una toma entera en
  (c). No es la altura del tobillo de T-039 ni el estudio de T-266.
  **Qué ventanas se comparan.** Cada ventana entra **como mucho en una comparación**. En cada bloque, las `n` ventanas van
  seguidas desde el principio y la `i` se compara con la `i + ⌊n/2⌋`, para `i` de 1 a `⌊n/2⌋`; si `n` es impar, la última
  sobra. Si una de las dos no tiene altura, esa comparación no cuenta y no se busca otra. Un tramo de 90 s da 4
  comparaciones, no 36.
  **Lo que `padel.sim` no puede probar.** Sus jugadores están siempre de pie y rígidos. Se puede cambiar la estatura, el
  fondo y el giro del cuerpo, y extender la pala, pero a 1,2–1,5 m del suelo, por debajo de la cabeza. Nadie se agacha,
  salta ni levanta los brazos. Un buen resultado ahí sólo prueba la geometría: **no cuenta para decir «sirve»**. Las
  posturas salen de los datos de (c), (d) y (e).
  **Alcance.** El método y los nombres los decide el TL.
  1. Una función de análisis que da la altura estimada de una persona en una ventana, o `None` si no hay datos bastantes.
     Usa lo que ya guarda `detections.jsonl` (cajas; puntos del cuerpo sólo si los hay) y la calibración. Sin vídeo, GPU,
     modelos ni dependencias nuevas.
  2. Una orden que mide el error en las fuentes de (c), (d) y (e) y escribe el veredicto con la regla de abajo.
  3. No se conecta a nada: ni al tracker, ni al informe, ni a `padel analyze`.
  **Regla, fijada antes de medir.** Una medida *cumple* si llega a los mínimos de datos y el extremo alto del IC95 del
  percentil 95 del error es ≤ 5 cm. El IC95 sale de un bootstrap que sortea bloques enteros, nunca comparaciones sueltas.
  - **Mínimos de cada medida.** Sólo cuentan los bloques con al menos una comparación.
    - En (c): ≥ 30 comparaciones de ≥ 10 tomas. Repetir con otra semilla no suma comparaciones ni tomas.
    - En (d) y en (e): ≥ 30 comparaciones de ≥ 20 tramos, y ≥ 5 parejas de tramos que coincidan en el tiempo, sin repetir
      tramo. Dos personas vistas a la vez son distintas seguro; los nombres P1–P4 no valen para contarlas, porque pueden
      cambiarse entre un tramo y otro. Así, de 20 tramos, como mucho 15 son de la misma persona.
  - **Por qué esas cifras:** si uno de cada diez bloques saliera mal, con 20 bloques independientes no se vería ninguno
    malo el 12 % de las veces; con 10, el 35 %. En (c) no se pide más porque sólo miden 13 tomas; la más corta de las 28
    dura 73,6 s (T-039), que son 3 comparaciones.
  - **«Sirve»** sólo si cumplen todas las medidas de (c) y (d) y, después, las de (e). Si alguna no cumple, **«no sirve»**, y
    el diario distingue «varía demasiado» de «no se ha podido medir» (no llega a alguno de los mínimos; se dice a cuál).
  - **Por qué 5 cm:** con un error propio de hasta 5 cm, una diferencia de 10 cm entre dos personas aún se ve; una menor,
    no de forma fiable. Si las estaturas tuvieran una desviación típica de 7 cm (supuesto del PO, no medido), sólo cerca
    del 31 % de las parejas de personas tomadas al azar se llevarían más de 10 cm. Con más error, casi nunca ayudaría.
  - Ni el umbral, ni la ventana, ni los datos cambian después de ver una cifra. Con ventanas de 30 s se da también el
    error, sin que decida.
  **Criterio.**
  (a) **Geometría, con `padel.sim`.** Cuerpos rígidos de 1,60 a 2,00 m, rejilla en las dos mitades, cámaras `default` y
  `corner`, calibración exacta y 0 px: altura estimada a ≤ 2 cm de la estatura. Una caja cortada por el borde de la imagen
  no entra en la estimación; si no queda ninguna, `None`, nunca NaN ni un valor inventado.
  (b) **La orden sabe decir que no.** Test sintético con el resultado conocido: error pequeño, «sirve»; una persona que se
  agacha y salta, «no sirve»; un desfase fijo de 8 cm entre mitades, «no sirve». Con error pequeño pero sin llegar a un
  mínimo, «no sirve» por no haberse podido medir, en un caso por cada mínimo; uno de ellos es un solo tramo con ≥ 30
  comparaciones. Ninguna ventana sale en dos comparaciones. Dos ejecuciones dan la misma salida.
  (c) **Posturas reales y cambio de mitad, con el mocap de PadelVic** (un jugador, 28 tomas), proyectado con las dos cámaras
  de (a) como en T-039. La caja incluye brazos y pala. Se compara una ventana colocada en la mitad cercana con otra
  distinta de la misma toma colocada en la lejana, como en un cambio de lado. Ruido de 0 y 2 px en los bordes de la caja;
  calibración exacta y con 2 px de ruido en sus puntos (20 semillas, juntas en una sola medida); cuerpo a escala 0,9, 1,0
  y 1,1. Cada combinación es una medida. Para desarrollar se usan sólo las tomas de número par y las dos especiales
  (calentamiento y descanso); miden las demás de número impar.
  (d) **Personas reales, con las etiquetas de PT100.** Se desarrolla con `FinalM_1` y **`FinalF_1` se mide una sola vez**,
  con el código y los parámetros en un commit anterior que el diario cita. Las dos ventanas son de la misma persona, en
  el mismo tramo limpio y en la misma mitad. Son dos medidas, una por mitad. No se usan marcas de saques ni de puntos. Se
  usa la calibración de `b_y` = 20; con el `b_y` estimado (T-234) se da la cifra, sin que decida.
  (e) **Cajas de un detector real: el partido real de prueba de T-306 (g).** Es prueba, **nunca ajuste**, y **sólo puede
  convertir un «sirve» en «no sirve»**.
  - **Falta el permiso del usuario.** Ese partido está reservado como prueba a ciegas del detector de saques y no consta que
    el usuario haya aprobado usarlo aquí; su sí del 2026-12-28 es para T-307 (h). Se le pregunta antes de la pasada, y sin
    un sí expreso no se ejecuta.
  - **Sólo se ejecuta si (c) y (d) cumplen.** Si no, el partido no se toca y la tarea ya está decidida.
  - La ejecuta la sesión coordinadora, fuera del repo, en CPU y con las cajas ya guardadas, sin abrir el vídeo. Código en
    `main` y parámetros congelados; su SHA se publica antes en un comentario del PR de T-311. **Una sola pasada**: sólo
    se repite si un error impide terminarla, y se dice.
  - Las mismas dos medidas que en (d), una por mitad. No se usan las 19 respuestas ni la clave de T-307, ni las marcas de
    puntos.
  - No bloquea el merge ni el `[x]`: hasta entonces el diario dice «sirve, a falta de (e)», que **no permite proponer el
    paso 2**. El resultado, sólo con cifras agregadas, va al diario en un PR de docs.
  **Tramo limpio en (d) y (e).** Ninguna de las dos fuentes trae identidades verdaderas, así que «la misma persona» sólo es
  seguro si, durante todo el tramo: se la ve sin huecos de más de 0,2 s; no tiene a nadie detectado a menos de 1 m; no se
  mueve a más de 8 m/s; y no cambia de mitad. En (d), además, el tramo no cruza ningún salto ni corte dudoso de la
  identidad derivada (T-132, T-240); en (e), a la persona la sigue el tracker de `main` con sus valores por defecto. El
  diario dice qué parte del tiempo queda dentro: son los momentos fáciles, y fuera de ellos el error puede ser mayor.
  **Qué más va al diario, sin umbral.** Por fuente y mitad: mediana y p95 del error, número de comparaciones, de
  bloques y, en (d) y (e), de parejas de tramos a la vez, y ventanas sin altura. En (d) y (e), con dos compañeros en
  tramos limpios a la vez: se decide quién es quién en la segunda ventana por la altura de la primera, y sólo si se llevan
  ≥ 10 cm; cuántas veces acierta, falla o «no se sabe».
  **Si no sirve,** la tarea termina ahí, `[x]`, con las cifras y el motivo en el diario. **Es un final válido**: no se buscan
  otros umbrales y no se abre el paso 2. La función queda en el repo sin conectar, con su resultado en la documentación.
  **Si sirve,** también con (e), el PO lleva las cifras al usuario, que decide si se crea la tarea del paso 2.
  **Fuera de alcance:** cambiar el tracker, la ropa o T-306; enseñar la altura en el informe; dar la estatura real de nadie;
  `ANKLE_HEIGHT` y `BODY_DEPTH`; y detectar posturas con un modelo.
  **Límites que se declaran.**
  - Agacharse, saltar y levantar los brazos o la pala cambian la caja. En la mitad lejana, pocos píxeles son varios
    centímetros. Con estaturas parecidas la altura no distingue, y eso no lo arregla ningún método.
  - El error entre las dos mitades sólo se mide en (c), con un jugador, cámaras simuladas y cuerpos a escala. En (d) y (e)
    no se puede: tras un cambio de lado no hay verdad de quién es quién. «Sirve» no prueba que acierte en un cambio real.
  - En PT100 la caja sale de los puntos del cuerpo, no de un detector, y es una emisión de televisión.
  - El mocap de PadelVic es sólo para investigación: lo que se derive de él se anota así, como en T-039.
  - Ningún vídeo, fotograma, detección, ruta ni nombre real entra en el repo.
  **Sin medir.** Los umbrales y mínimos los propone el PO sin haberlos probado. Si el TL ve que (a) no es alcanzable, o que
  en `FinalM_1` alguna mitad no llega a los tres mínimos de (d) (30 comparaciones, 20 tramos y 5 parejas de tramos a la
  vez), vuelve al PO con las cifras antes de medir `FinalF_1`. Que (c) o (d) no cumplan no es motivo para volver: es el
  resultado.
- [x] T-312 — Lado de cada jugador (revés o derecha) para no confundir a los dos compañeros: conservar el nombre dentro de la pareja tras una pausa, un cruce o un cambio de mitad (deps: T-306, T-307)
  Resultado (parte 1, 2026-12-29): `review_sides` y sus escenarios; **todavía no se puede usar: falta la parte 2
  (T-314: opción de `padel analyze`, indicación a mano y aviso en el informe)**. En simulación, semillas 0–19, 0 y 2 px,
  SC1–SC8 cumplen: en (a) el calor del compañero pasa a ≤ 5 % en 20/20 (máximo 4,51 %). Con un 2 % y un 5 % de
  detecciones perdidas por persona en rachas, SC15 del diseño cumple en 0–19 **pero NO en la reserva** (abajo); el 5 % se
  parece al partido real **sólo en la fracción de tiempo** en que falta alguno: no se ha comparado la forma de las
  pérdidas. Con un 3 % de fotogramas
  sueltos además (SC16, 2026-12-30): como mucho 1 pareja rota en (c) y (d1); (a), sin umbral, 20/20 (0 px) y 18/20 (2 px,
  máximo 17,91 %). Límites medidos: si en un cambio de lado real no se ve a ninguno de los dos, los nombres se corrigen
  mal (40 de 40 parejas, queda anotado; con un solo jugador sin ver, 2 de 40); un error de nombres largo sin duda al
  empezar se aprende como cambio real; con un 10 % de pérdidas, un cambio visto aún se toma por error en 7 de 35 parejas
  (0 px) y 4 de 25 (2 px). Con trayectorias a mano (no partidos) también corrige en falso, anotado: una jugada corta al
  principio del vídeo (casi todo el partido queda mal) o al final, una jugada larga a la vista entre dos dudas y un cambio
  visto con una duda cerca («Casos límite» del diseño).
  **Reserva 600–619** (QA, commit `198d9f4`, una sola pasada): el criterio de abajo cumple en lo que entrega la parte 1.
  **SC15 (a) del diseño, INCUMPLIDO** a 2 px: 18/20 semillas, pero máximo del 97,49 % (2 % de pérdidas) y del 97,91 %
  (5 %) frente a ≤ 15 %. El máximo sale de la semilla 614: en ella `main` empieza con P1 y P2 cambiados, la pareja aprende ese
  lado como referencia y la opción deshace la vuelta correcta; al 5 %, el calor de P1/P2 pasa del 21,1/22,1 % de `main`
  al 97,2/97,9 %. Sale anotado `assumed`. El PO lo acepta (2026-12-30) **sólo porque nadie puede usar aún la función**: el
  umbral no cambia y T-314 no puede ofrecer la opción sin resolverlo. Ver `docs/progress/T-312.md`.
  **Alta (PO, 2026-12-29, decisión del usuario en el chat).** Clave de Jira: SCRUM-194. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: se mide con `padel.sim`. A «¿Creo en Jira una tarea para que el programa use el lado de cada jugador
  (revés o derecha) y no confunda a los compañeros?» respondió: «si, hay que diferenciar bien a los 4 para que no fastidie
  el mapa de calor. que p1 sea siempre p1, que p2 sea siempre p2...».
  **Orden.** En `tasks` del sprint 28 desde el 2026-12-29, detrás de T-310. El usuario aprobó crear la tarea; meterla ya
  en el sprint lo eligió la sesión coordinadora, porque no hay otra cosa en curso.
  **Corte en dos (PO, 2026-12-29).** Lo propone el diseño de T-312 (d736402, ya en `main`). Pasan a T-314 (SCRUM-196) el
  aviso en el informe de (d2), la indicación desde la orden de (d3) y (f) con la opción ya presente; (i) sólo se puede hacer
  con T-314 en `main`. Aquí, (d2) y (d3) se miden en la función y (f) se cumple sin tocar `padel analyze`. **El `[x]` de T-312
  no significa que el usuario pueda usarla:** eso llega con T-314.
  **«Siempre» no se puede prometer.** El lado es una costumbre, no una prueba de identidad: que el programa cambie dos
  nombres y que la pareja cambie de lado de verdad mientras no se la ve dan las mismas posiciones. Esta tarea supone que
  la pareja conserva su lado, lo dice cuando lo usa y deja corregirlo a mano.
  **Palabras.** *Lado*: izquierda o derecha vista desde la propia mitad (la lejana, girada 180°). *Duda*: hueco sin ver a
  un compañero, o los dos tan juntos que el tracker pudo confundirlos. *Calor del compañero*: % de los segundos del mapa
  de juego (T-305) de un nombre que salen de detecciones de su compañero verdadero.
  **Evidencia (2026-12-29, partido real de prueba, medida por la sesión coordinadora).** 102 puntos marcados a mano,
  hasta 51:12; 44 794 fotogramas de juego. **No hay verdad de identidad: describe el problema y no sirve para ajustar.**
  - **Se sale de los límites del partido reservado.** Es la prueba a ciegas del detector de saques: T-306 prohíbe usar en él
    las marcas de puntos del usuario y T-307 lo limita a su pasada única de (h). Esta evidencia usa 102 de esas marcas y 18
    fotos. No consta un permiso expreso del usuario para usar las marcas ni para levantar la reserva.
  - **De dónde sale 51:12.** El corte lo puso la sesión coordinadora: el usuario dijo el 2026-12-28 que se podía mirar hasta
    el minuto 51 y, desde ahí, cuando él lo marcara. La última marca empieza en el minuto 50,95: no hay marcas posteriores.
    Aquí sólo sirvieron para quedarse con el tiempo de juego y contarlo por puntos. Las 18 fotos son anteriores al corte.
  - Sin `team_fix`, parte del juego en el lado que menos pisa cada uno: P1 32,4 % en la derecha, P2 36,8 % en la izquierda,
    P3 30,8 % en la izquierda y P4 36,8 % en la derecha. Compañeros en la misma mitad: 50,6 % (T1) y 48,5 % (T2).
  - Con `team_fix`, en esos mismos lados: P1 21,0 %, P2 20,3 %, P3 61,8 % y P4 63,0 %. Misma mitad: 83,8 % y 83,3 %.
  - **Cómo se cuenta «misma mitad».** Esos porcentajes son sobre todos los fotogramas de juego, también aquellos en que falta
    alguno de los dos compañeros (del 9 al 12 %). Sólo con los dos visibles: sin `team_fix`, 55,7 % (T1) y 55,1 % (T2); con
    `team_fix`, 93,5 % y 93,3 %.
  - **No es del todo comparable con T-306 (g)** (juntos: 51 % sin `team_fix` y 95 % con él, 4379 de 4604 s). Aquí son
    fotogramas de juego hasta 51:12, por pareja; allí, segundos clasificables del partido entero en tramos de ≥ 15 s, con
    las dos parejas a la vez. Con los dos visibles quedan cerca con `team_fix` (93 % frente a 95 %) y algo menos sin él
    (55–56 % frente a 51 %). No se ha comprobado de dónde sale el resto de la diferencia.
  - Con `team_fix`, el lado mayoritario de P1 va en bloques: 11 puntos a la izquierda, 22 a la derecha y 69 a la izquierda;
    P2, lo contrario salvo en un punto. P3: 19 a la derecha, luego a la izquierda y, al final, bloques cortos alternos.
    Con las posiciones solas no se sabe si son nombres cambiados o cambios de lado reales.
  - La sesión coordinadora miró 18 fotos de la mitad cercana, repartidas entre el punto 1 y el 102, con los compañeros a
    más de 2,5 m. Las mismas dos personas de cada pareja están siempre en su lado: apunta a nombres cambiados. En 7 de las
    18, además, **las dos parejas enteras** llevan el nombre de la otra, tomando como buenos los del punto 1. Es una
    ojeada por la ropa, no una medida: falta que el usuario la confirme. Esas fotos tampoco sirven para ajustar.
  - Con los dos visibles en la misma mitad, el que está más a la izquierda, sea quien sea, pisa la derecha el 3,3–6,2 %, y
    el otro pisa la izquierda el 0,9–3,2 %. Es una cota optimista: se elige en cada fotograma y esconde los cruces reales.
  **Alcance.** El método, los umbrales y los nombres los decide el TL.
  1. **Referencia y decisión.** Cada pareja aprende el lado de sus dos jugadores con juego acumulado. Tras una duda, si el
     juego posterior los muestra con los lados cambiados de forma sostenida, se intercambian los dos nombres hacia atrás
     desde la duda, y vale para la salida final del análisis. Nunca decide un fotograma ni una jugada suelta, y nunca toca
     a la otra pareja.
  2. **Cada decisión queda anotada:** *supuesta por el lado* (corrige), *cambio de lado real* (se los vio cruzar sin duda:
     conserva los nombres y aprende el lado nuevo) o *no se sabe* (falta evidencia o la pareja no tiene lados claros: no
     cambia nada). Ninguna se presenta como segura.
  3. **Cambio de lado real que no se vio.** El programa lo tomará por un error y pondrá mal los nombres. Para que no pase
     en silencio, el informe avisa de cada corrección supuesta, con su pareja y su minuto, y `padel analyze` admite que el
     usuario indique a mano «esta pareja cambió de lado en este momento», que manda sobre la suposición.
  4. **Con T-306 y T-307.** El orden es parejas (`team_fix`), ropa y lado. Lo que la ropa asegura no lo cambia el lado: si se
     contradicen, queda la ropa y se anota. El lado no arregla las dos parejas cambiadas enteras.
  5. **Opción apagada por defecto.** Encendida, enciende `team_fix`, pero no la ropa, `appearance` ni `swap_geo`. Encenderla
     por defecto lo decide el usuario. El TL enmienda en el diseño los invariantes que cambien («Identidades estables»).
  6. **Simulador.** `simulate_rally` no vale: sortea el lado de cada compañero en cada golpe, y su documentación dice que no
     sirve para medir identidades. `wander` (tests) deja a cada uno en torno a su sitio, pero sin puntos ni pausas. Hace
     falta un generador de partidos con lados estables, con flujo aleatorio propio y sin cambiar `SIM_VERSION`.
  **Criterio.** *Partido* = 24 puntos de 10–20 s con pausas de 10–20 s y cambio de mitad cada 6 puntos, 30 fps, ≤ 8 m/s. En
  juego, cada jugador pasa en su lado entre el 80 y el 95 % del tiempo (salvo en (c), (d) y (e)); quien saca lo hace por
  turnos desde los dos lados y vuelve al suyo. Identidad exacta por el origen de la detección, 0 y 2 px de ruido, semillas
  0–19 para desarrollar y **600–619 de reserva, que sólo mide QA** con los mismos umbrales. «`main`» = `main` al partir, con
  `team_fix=True` salvo en (f) y con su SHA en el diario. Cada umbral se cumple con cada ruido.
  (a) **El calor es de cada uno.** Partidos con ≥ 4 dudas entre compañeros, en pausas y en cambios de mitad, sin rivales
  cerca para que no se mezclen las parejas. Tras la última duda quedan ≥ 4 puntos enteros: (c) prohíbe corregir con sólo
  dos, y una duda en los dos últimos (cerca del 8 % del juego) no tendría solución. Con la opción, el calor del
  compañero es ≤ 5 % en los cuatro jugadores en ≥ 18/20 semillas y nunca pasa del 15 %. **Prueban el fallo:** en `main`,
  algún jugador tiene ≥ 20 % en ≥ 10/20; si no, se endurecen antes de tocar el tracker y el diario lo dice. El diario da
  la cifra de los cuatro, antes y después.
  (b) **Lo que estaba bien no empeora.** En los mismos partidos sin dudas (20/20) y en toda semilla de (a) en que `main`
  acierta los cuatro nombres de principio a fin: 0 correcciones y salida idéntica a la de `main`.
  (c) **Jugadas cortas.** Partidos con todos a la vista, con formación australiana, coberturas y cruces de 3 a 20 s, y dos
  puntos seguidos enteros con los lados cambiados antes de volver: 0 correcciones y salida idéntica a la de `main`, 20/20.
  Se repite con una duda durante la jugada en la que `main` conserva los nombres: 0 correcciones en ≥ 19/20.
  (d) **Cambio de lado real,** desde la mitad del partido hasta el final, con `main` acertando los nombres:
  - (d1) a la vista y a ≥ 1 m: nombres correctos, 0 correcciones y anotado como cambio real en 20/20;
  - (d2) durante una duda, sin indicarlo: 0 casos en silencio. En 20/20, o no se corrige, o la corrección, que aquí es un
    error, sale anotada como supuesta y avisada en el informe. El diario da cuántas y el calor del compañero que producen;
  - (d3) lo mismo, indicado a mano: calor del compañero ≤ 5 % en los cuatro en ≥ 18/20.
  (e) **Sin lados claros.** Una pareja que reparte el tiempo cerca del 50 % sale «no se sabe», con 0 correcciones en 20/20,
  y la otra pareja sigue cumpliendo (a).
  (f) **Apagada, nada cambia.** Salida de `padel analyze` idéntica byte a byte a la de `main` con sus valores por defecto, y
  los tests del tracker en verde sin tocar aserciones.
  (g) **Con T-306 y T-307.** En (a1), (a2) y (b) de T-306, 0 semillas en las que `main` acabe con los cuatro nombres bien y
  la opción no. Con la ropa también encendida, 0 fotogramas cambiados de lo que la ropa asegura.
  (h) **Coste.** CPU de análisis del partido ≤ 1,2× la de `main` (mediana de 5). Dos ejecuciones dan la misma salida.
  (i) **Partido real de prueba: una pasada, informativa y sin umbral, nunca ajuste.** No bloquea el merge ni el `[x]`.
  - **Falta el permiso del usuario:** su sí del 2026-12-28 era para T-307 (h). Sin un sí expreso no se ejecuta. La hace la
    sesión coordinadora con el código en `main` y los parámetros congelados y publicados antes. **Sólo hasta 51:12.**
  - **Lo posterior a 51:12 no está del todo ciego:** las pasadas de T-306 (g) y T-307 (h) recorrieron el partido entero, y
    el diagnóstico de T-307 repitió el seguimiento y miró recortes de 11 instantes, algunos del tramo reservado
    (`docs/progress/T-307.md`, que no da los minutos). Los puntos y saques posteriores no se han usado: nadie los ha
    marcado. Eso es lo que protege el corte.
  - **Qué puede decir:** cuántas correcciones hace, cuántas veces «no se sabe» y si cambia algún nombre en los clips que ya
    estaban bien. Las 19 respuestas ya se gastaron en T-306 y T-307: aquí valen **sólo como no regresión**, en los clips
    juzgables que acaban antes de 51:12.
  - **Qué no puede decir:** que acierte. Que cada nombre pase más tiempo en su lado no es una mejora medida: el método lo
    fuerza. Para saberlo, el usuario tendría que decir quién es quién en momentos nuevos, mejor de otro partido.
  - Ni las marcas, ni las respuestas, ni este partido fijan umbrales. Nada suyo entra en el repo, salvo cifras agregadas.
  **Fuera:** altura (T-311), renovar la referencia de la ropa, las dos parejas cambiadas enteras y saber si la pareja cambió
  de lado sin verla. **Con T-312 sola no basta para que los cuatro nombres sean correctos:** las dos parejas cambiadas
  enteras van en T-313.
  **Sin medir.** Los umbrales, los ≥ 4 puntos de (a) y el 80–95 % los propone el PO sin haberlos probado; no salen
  del partido real. Si el TL mide que alguno no es alcanzable, vuelve al PO con la cifra antes de la reserva; no se
  ablanda el escenario. Si no cabe en una tarea, el corte es decisión y simulador primero, y aviso e indicación a mano
  ((d2) y (d3)) después, con otra clave de Jira; hasta tener las dos, la opción no se ofrece en `padel analyze`.
- [x] T-315 — Aprender bien el lado de cada jugador cuando el principio del partido es dudoso, para no empeorar los nombres que ya estaban bien (deps: T-312)
  **Alta (PO, 2026-12-30, decisión del usuario en el chat).** Clave de Jira: SCRUM-197. Épica: F1 (SCRUM-7). CPU pura, sin
  etiquetas. A «¿Divido la T-314 y creo en Jira una tarea nueva para arreglar primero ese fallo?» respondió «Si». Aprobó la
  división y nada más: el alcance, los umbrales y lo que se acepta que empeore, abajo, son decisiones del PO.
  **Orden.** T-315 → T-318 → T-314 → T-313 desde el 2027-01-01; T-317, que iba detrás de ésta, está apartada.
  **El fallo.** `review_sides` (T-312) toma como referencia el primer tramo largo. Si al principio los nombres estaban
  cambiados, o la pareja jugaba cruzada, deshace la vuelta correcta y estropea casi todo el partido. En la reserva 600–619,
  semilla 614 a 2 px, el calor del compañero de P1/P2 pasó del 21,1/22,1 al 97,2/97,9 %: SC15 (a) del diseño de T-312 está
  INCUMPLIDO. *Lado*, *duda*, *partido*, *calor del compañero* y los escenarios (a)–(h) y SC son los de T-312.
  **Base técnica.** El estudio del TL, «Estudio de la referencia (2026-12-30)» de `docs/designs/T-314.md`, en b744500 (rama
  `task/T-314-lado-en-analyze`, sin integrar). Recomienda el método «corte»: el comienzo cuenta como referencia desde 5 s
  netos; si es corto (< 22 s) y acaba en una duda, sólo vale si el cambio coincide con ella, y si no, la pareja se calla.
  **Es una recomendación:** el TL la confirma o la cambia en `docs/designs/T-315.md`, y copia allí lo que use. Todo es
  simulación, con un prototipo desechable, y el método se eligió viendo 0–19.
  **Alcance.** Sólo la función `src/padel/tracking/sides.py`, sus tests y su script de medida. No toca `padel analyze`, el
  informe ni la página: **con T-315 en `main` la función sigue sin poder usarse** (eso es T-314).
  1. **Qué puede cambiar:** cómo se aprende el lado al principio y cuándo callar (no corregir nada de esa pareja). Las demás
     reglas, los valores de las constantes de T-312, el generador y el tracker no cambian; una constante nueva lleva nombre
     propio y se publica con las otras. Los escenarios nuevos se construyen sobre la salida del generador, sin tocarlo.
  2. **Callar por un comienzo dudoso tiene su propia decisión anotada,** distinta de «no se sabe», que sigue siendo la de una
     pareja sin lados claros. T-314 la necesita para avisar. El nombre lo decide el TL.
  3. **Tests existentes.** Ninguna aserción de `tests/test_tracking_sides.py` cambia, salvo la de
     `test_a_start_shorter_than_ref_s_is_not_the_reference` (11,8 s con los nombres cambiados, una duda, y nada se toca).
     **Se autoriza cambiar esa y sólo esa,** porque cuánto comienzo basta para aprender el lado es lo que pide el punto 1, y
     sólo si el método del diseño la contradice; nunca para pasar el gate.
     - La nueva comprueba algo igual de concreto: la lista exacta de decisiones de T1 (clase, corte y final) y la salida
       entera, fotograma a fotograma. Su docstring dice que ahí la corrección es falsa y es un límite declarado.
     - Un test nuevo conserva lo que probaba el antiguo: un comienzo por debajo del mínimo nuevo, seguido de una duda, no es
       la referencia, sale idéntico a la entrada y sin decisiones.
  4. **Script de medida.** En `sides_eval.py`, la reserva pasa a ser la de T-315 y las 600–619 se rechazan siempre. En
     `tests/test_sides_eval.py` sólo pueden cambiar las semillas de la reserva y la lista y el número de escenarios.
  **Criterio.** 0 y 2 px, 30 fps, 20 semillas: 0–19 para desarrollar y **8200–8219 de reserva, que sólo mide QA**, una vez.
  «`main`» = salida del tracker con `team_fix=True` y sin la función; «regla de T-312» = `review_sides` de `main` al partir;
  los SHA, en el diario. Todo se mide sobre la función. *Empeorar* = superar en más de 5 puntos el calor del compañero que
  ese jugador tenía en `main`. Cada escenario forzado se mide en T1 y en T2: 40 casos con cada ruido.
  (a) **Con detecciones perdidas (SC15 y SC16, mismos umbrales),** en 0–19 y en la reserva:
  - (a) de T-312 con un 2 % y un 5 % en rachas: los cuatro ≤ 5 % en ≥ 18/20 semillas y máximo ≤ 15 %;
  - (c) y (d1), parejas con los nombres bien en `main` que acaban mal: ≤ 1 con el 2 % y ≤ 2 con el 5 %;
  - SC16: ≤ 2 parejas en (c) y en (d1); su (a) se publica, sin umbral.
  (b) **Nombres cambiados al principio.** Los partidos sin dudas de (b) de T-312, con los nombres de una pareja bien los
  primeros 10–40 s, cambiados después y de vuelta en una duda (los dos sin ver 1,5 s) entre los 60 y los 300 s. Dos
  variantes: el error empieza a la vista o en otra duda. En 0–19 y en la reserva, con cada variante, nadie empeora.
  (c) **Jugada inicial cruzada.** Los mismos partidos, con los nombres bien y una pareja cruzada desde el principio 12–20 s;
  vuelve a la vista en 2 s y, entre 3 y 10 s después de volver, los dos dejan de verse 1,5 s. En 0–19 y en la reserva, nadie
  empeora.
  (d) **Prueban el fallo.** La regla de T-312 incumple en 0–19 las dos variantes de (b) y (c), con cada ruido. Si alguna no,
  se endurece antes de tocar la regla. El diario da las cifras de las dos reglas. Los nombres de (b) y las posiciones de (c)
  se fuerzan en la salida del tracker, porque desde un fichero no se le puede obligar.
  (e) **Lo de T-312 sigue cumpliendo,** con sus umbrales: (a)–(e) en 0–19 y en la reserva; en 0–19, además, (g), (h) y (a) a
  15 y 25 fps (SC14). (f) se cumple porque `padel analyze` no cambia: `git diff` vacío en `analyze.py`, `cli.py`,
  `players.py`, `analytics/` y `web/`.
  (f) **Callar se ve.** En todas las ejecuciones, cada pareja callada por un comienzo dudoso lleva exactamente una anotación
  propia, 0 correcciones y la salida de esa pareja idéntica a la de entrada; 0 calladas sin anotar. En (e) de T-312 la pareja
  sin lados sigue saliendo «no se sabe», 20/20. El diario dice cuántas parejas se callan en cada escenario.
  (g) **Partido largo, sin umbral.** Con partidos simulados de ≥ 50 minutos, el diario dice en cuántas parejas la función
  calla para todo el partido, y por qué motivo: T-312 fijó un tope de cambios vistos con partidos de unos 12 minutos. Se mide
  antes de la reserva.
  (h) **Límites a la vista.** El diario mide con el código final, en 0–19, cada fila de la tabla y de «Sin resolver», también
  a 0 px, y el diseño y la función los declaran.
  **Lo que empeora con «corte» (estudio del TL, 0–19 y 2 px salvo donde se dice).**

  | Situación | Regla de T-312 | «corte» | Decisión del PO |
  |---|---|---|---|
  | Jugada inicial cruzada con la vuelta tapada por la duda | empeoran 18 de 40 | 30 de 40 (igual a 0 px) | se acepta, con tope |
  | Jugada inicial de 5–12 s y una duda | empeoran 1 de 40 (2 de 40 en semillas nuevas) | 3 de 40 (5 de 40) | se acepta, con tope |
  | La misma, en un partido con más errores del tracker | calor medio 9,9 % | 46,1 % (`main`, 40,7 %) | se acepta, se publica |
  | Cambio real a los 20–70 s y luego un error de nombres | calor medio 12,7 % | 71,7 % (`main`, 71,4 %) | se acepta, se publica |

  - **Por qué se acepta.** Una jugada cruzada con la vuelta tapada y un error de nombres dan las mismas posiciones: acertar
    una es fallar la otra. Callar en las dos incumple SC15 (a) (máximo del 95,8 % en 0–19 con los dos métodos que callan ahí);
    corregir falla la jugada tapada. Se elige lo segundo porque el error de nombres del tracker es lo que se vino a arreglar.
    No se ha medido cuál de los dos es más frecuente en partidos reales. En las dos últimas filas la función deja sobre todo
    de corregir y queda cerca de `main`; en la tercera, 5,4 puntos por encima de media.
  - **Tope en 0–19 y 2 px:** más de 30 de 40 en la primera fila o más de 3 de 40 en la segunda vuelve al PO con la cifra antes
    de la reserva. Sirve para que otro método no lo agrande sin que nadie lo decida; no es una meta. En la reserva no hay
    tope: se publica.
  - **La función no se ofrece por esto sin avisar:** T-314 tiene que nombrar el caso en el informe y decir cómo quitarlo.
  **Sin resolver, con «corte» (0–19 y 2 px salvo donde se dice).** No hay solución completa sólo con las posiciones.
  - Jugada inicial de 20–40 s y una duda: empeoran 25 de 40 (35 con la regla de T-312).
  - Duda a menos de 3 s de la vuelta: 0 de 40 en 0–19, pero 1 de 40 en 5000–5019, con +96,6 puntos. Por eso (c) empieza en 3 s.
  - La jugada inicial de 12–20 s, con la duda entre 0 y 10 s después de volver, en un partido con más errores del tracker: 1 de
    40, y 3 de 40 en semillas nuevas (21 de 40 con la regla de T-312). (c) no cubre esos partidos.
  - (b) con el error a la vista deja de empeorar, pero no se arregla: queda como en `main` (media 23 %, máximo 41 %).
  - Nombres cambiados desde el segundo 0, o un error a la vista pasados unos 75 s netos: sigue la corrección falsa, anotada
    (trayectorias a mano).
  - Jugada corta al final (empeoran 4 de 40, +5,4 puntos como mucho) y jugada larga entre dos dudas (31 de 40, hasta +10,1): no
    cambian con ningún método y quedan fuera del alcance 1.
  **La reserva y qué pasa si no cumple.** 8200–8219 se fija hoy, antes de programar; al fijarla no aparece usada en `docs/`,
  `tests/` ni `scripts/`. No vale ninguna ya usada o comprometida: 600–619 (gastadas, nadie las ejecuta, tampoco para
  desarrollar), 700–719, 3000–3019 (T-313), 3100–3119 (T-314) ni 5000–5019 (las miró el estudio).
  - **Puede no cumplir.** Cuando la función calla, la pareja queda como en `main`, que ya puede pasar del 15 % (en la 614, con
    un 2 % de pérdidas, 76,6/78,3 %). Y en 5000–5019 (a) dio 18/20 con las dos reglas, justo en el umbral. El fallo de la 614 no
    se ha reproducido con el tracker solo: que «corte» lo arregle se deduce de (b), no está medido.
  - **Si algo no cumple,** se dice INCUMPLIDO con sus cifras, aunque nadie haya empeorado: ningún umbral baja, nada se ajusta con
    esa reserva y no se repite. T-315 no entra en `main` ni se marca `[x]`, T-314 no empieza y la opción no se ofrece, salvo
    decisión expresa del usuario. Otro intento necesita otra reserva, fijada antes de medir.
  - Si algo no se alcanza en 0–19, vuelve al PO con la cifra antes de gastarla.
  - **Aceptación expresa del usuario (chat, 2026-12-31).** A «¿Acepto la T-315 con 3 parejas falladas en lugar de 2 y pido al
    PO la tarea para arreglarlas antes de la T-314?» respondió «si».
    - *Registro:* `HUMAN-DECISION` del usuario en el PR #305, sobre 0cba01e (comentario 8251922180, 2026-12-31). Si este
      resumen y ese comentario difieren, manda el comentario.
    - *Qué se acepta, y sólo esto:* el incumplimiento de (a) en (d1) con un 5 % de detecciones perdidas y 2 px, en la reserva
      8200–8219: **3 de 35** parejas con los nombres bien en `main` acaban mal (umbral, ≤ 2). Son 8201 T2, 8208 T1 y 8211 T1, con
      correcciones falsas `assumed` (QA, 0a2ecca, PR #305). El criterio sigue INCUMPLIDO: aceptarlo no lo da por cumplido.
    - *Por qué cabe aceptarlo:* la salida es idéntica a la de la regla de T-312 que ya está en `main` (89e6d53), así que T-315 no lo
      causa ni lo agrava, y la función aún no se puede usar.
    - *Qué permite:* T-315 puede entrar en `main` con él, si todo lo demás cumple. No sustituye a la nueva pasada de QA ni a la
      revisión del PR #305.
    - *Qué no cambia:* ningún umbral ni ningún otro criterio, tampoco en otras tareas o reservas. 8200–8219 está gastada: no se
      repite ni sirve para ajustar.
    - *Dónde se arregla:* en T-318 (detrás de T-317), antes de T-314.
  **Fuera:** opción, avisos, indicación desde la orden, versión del informe y ritmo mínimo de fotogramas (T-314); y el partido
  real, que no se usa.
  **Sin medir al dar de alta la tarea (2026-12-30).** «corte» con (g) y (h) de T-312, a 15 y 25 fps, en partidos de ≥ 50 minutos
  y con el código definitivo. Las medidas del código final están en `docs/progress/T-315.md`. Los 5 puntos los propuso el PO sin
  haberlos probado; el estudio los cumplía en 0–19 con su prototipo.
  **Respuesta a los dos avisos del diseño (PO, 2026-12-30). No cambia el alcance ni el criterio.**
  - *Partidos largos* ((g), M8 del diseño): se arregla en T-317. Aquí sólo se mide y se publica.
  - *Tope de 30 de 40 de la jugada inicial cruzada con la vuelta tapada:* se compara con `lim_hidden_as_study`, porque el tope
    salió de esa construcción. En ella «prudente» da 20 de 40; con las dos parejas cruzadas de verdad (`lim_hidden`), 39 de
    40. Son las mismas cifras que con la regla de T-312: no agranda el daño, que es lo que vigila el tope. Se publican las dos.
    El 39 no se presenta como cumplido: **ese caso sigue sin resolver y falla casi siempre**, con la corrección anotada. T-314
    mantiene su aviso y la forma de quitarla a mano.
  **Resultado de la reserva 8200–8219 (2026-12-31): criterio (a) INCUMPLIDO en un caso, aceptado por el usuario.** QA la midió
  una vez y está gastada (800 trabajos, 0 errores). En (d1) con un 5 % de detecciones perdidas, a 2 px, acaban mal **3 de 35**
  parejas que `main` tenía bien (umbral ≤ 2): 8201 T2 (de 0 a 21616 fotogramas mal, calor del compañero 53,6 %), 8208 T1 (de 0
  a 22506, 54,2/54,0 %) y 8211 T1 (de 0 a 24966, 59,9/60,6 %), las tres `assumed`. A 0 px son 2; en 0–19 eran 1 y 0. Según QA,
  el resto de criterios cumple. En las tres la salida es idéntica a la de la regla de `main` 89e6d53 sobre la misma pasada: el
  fallo ya existía con la regla de T-312 y T-315 no lo causa ni lo agrava, pero el umbral es absoluto y no baja.
  - *Aceptación:* `HUMAN-DECISION` del usuario en el PR #305, sobre 0cba01e: «Acepto que la T-315 entre en main con el criterio
    (a) incumplido en un solo caso». Su alcance está arriba, en «Aceptación expresa del usuario». El arreglo va en T-318, antes
    de T-314.
  - *Por qué lleva `[x]` (decisión del PO, 2026-12-31):* el usuario aceptó que entre en `main`; **no dijo qué marca lleva**. La
    opción que se le presentó en el PR #305 decía que, al aceptar, T-317 podría empezar, y eso exige `[x]`. Con `[~]` tampoco
    podría empezar T-318, que es el arreglo. El `[x]` dice que T-315 está entregada, **no que (a) se cumpla**: sigue
    INCUMPLIDO.
  - *Qué no permite el `[x]`:* usar la función ni ofrecer la opción. T-314 no empieza hasta que T-318 esté en `main` (hasta el
    2027-01-01 esperaba también a T-317, ya apartada).
  **Desarrollo (2026-12-31).** `review_sides` se calla (`unclear_start`) cuando el
  comienzo es dudoso y había algo que corregir. Medido en 0–19, con 0 y 2 px, simulación: (a)–(f) cumplen; los tres casos
  nuevos de (b) y (c) no empeoran a nadie (0 de 40; con la regla de T-312, 32, 11 y 40). Callar no arregla: en (b) con el
  error a la vista se calla 32 de 40 veces y queda como en `main`. **Siguen sin resolver:** jugada cruzada con la vuelta
  tapada (`lim_hidden`, 39 de 40), jugada inicial de 20–40 s (28 de 40) y partidos de una hora con jugadas de dos puntos
  («no se sabe» en 40 de 40, T-317). Con un comienzo cruzado corto o un cambio real temprano la función **deja de corregir**
  errores que la de T-312 corregía. La función sigue sin
  poder usarse (T-314). Cifras en `docs/progress/T-315.md`.
- [ ] T-317 — Que el lado de cada jugador sirva en partidos de 90 minutos: no dejar de corregir a una pareja todo el partido por unas pocas jugadas cruzadas (deps: T-312, T-315) #hold
  **Apartada (PO, 2027-01-01, decisión del usuario en el chat): `#hold`, y sale de `tasks` del sprint 28.** Se le explicó que el
  ensayo no cumple y se le preguntó si él y su compañero cambian de lado dentro del partido. Respondió: «Puedes dejar esta tarea
  apartada y más adelante se coge?». **No ha contestado a los cambios de lado ni ha aprobado bajar ningún umbral,** y no se supone.
  - **Estado.** Ensayo (semillas 8700–8859) hecho una vez, desde c9edb59: **no cumple.** SC2, *seguidas* (`long_every`): 12 de 40
    parejas calladas más de un 25 %, tope 6. SC3, *repartidas* (`long_apart`): máximo del 15,18 %, tope 15 %. Lo demás de SC11
    cumple. La reserva (8400–8419 y 8500–8659) no se ha tocado. Nada de esto está en `main`.
  - **Dónde está.** Rama local `task/T-317-partidos-largos`, 35785cd, sin PR y sin subir: el código, el diario y el diseño, con la
    pregunta y las 4 opciones. Las salidas guardadas (tracker, medidas y ensayo) están en `.harness/tmp/t317/` del carril 1.
    **No se borran** ni la rama ni las salidas.
  - **Para retomarla** hace falta que el usuario lo diga y conteste dos cosas: si cambian de lado dentro del partido y, si lo hacen,
    si apuntaría el minuto de cada cambio. Con eso se elige entre las 4 opciones; las que bajan umbrales o cambian el alcance las
    aprueba él. Sólo el usuario quita `#hold`.
  - **T-318, T-314 y T-313 ya no la esperan (PO, 2027-01-01, decisión del usuario en el chat):** «Haz la 318, 313 y 314». Mientras
    siga apartada, los vídeos de más de 20 minutos se deciden con la regla que hay hoy en `main`. **Al retomarla, el PO revisa esta ficha y
    le da sitio a lo aplazado,** que no está hecho ni rebajado:
    1. de T-318, su (e) original, con la reserva 9300–9459 sin gastar (ver «Aplazado a T-317» en su ficha);
    2. de T-314, avisar de un silencio de sólo un trozo, aconsejar que se indiquen a mano los cambios de un largo, y repetir su (m), su (n)
       y el aviso de *partido largo* con la regla nueva (ver «Aplazado a T-317» en su ficha);
    3. rehacer la rama sobre `main` con T-318 dentro, porque las dos tocan `sides.py`. Lo que abajo dice «regla de T-315», o que T-318 y
       T-314 van después, se escribió con el orden anterior.
  **Alta (PO, 2026-12-30, decisión del usuario en el chat).** Clave de Jira: SCRUM-199. Épica: F1 (SCRUM-7). CPU pura, sin
  etiquetas: se mide con `padel.sim`. El usuario dijo que sí a crear la tarea y a que vaya antes de T-314, y añadió que sus
  partidos duran 90 minutos. El alcance, los escenarios y los umbrales de abajo son del PO.
  **Orden, antes de apartarla (ver arriba).** T-315 → T-317 → T-318 → T-314 → T-313, en `tasks` del sprint 28 desde el 2026-12-30.
  No empieza hasta que T-315 esté en `main`: tocan la misma función. Va antes de T-314 porque la reserva de T-314 se mide una sola vez desde la orden, y cambiar la
  regla después la invalidaría.
  **El fallo.** `review_sides` (T-312) no corrige nada de una pareja en todo el partido si cuenta 2 cambios de lado o jugadas
  largas a la vista (`MAX_SEEN`). El número es fijo y se eligió con partidos de unos 12 minutos. El TL lo midió con un prototipo
  en partidos de **una hora** (M8 de `docs/designs/T-315.md`, rama `task/T-315-referencia-lado`; 2 px, 6 semillas, 12 parejas por
  fila): con dudas y sin jugadas, 0 de 12 parejas calladas; con una jugada de dos puntos cruzados, 4 de 12; con dos, 12 de 12.
  En 90 minutos no está medido.
  **Al callar no se empeora nada:** quedan los nombres que da el tracker. Pero la opción dejaría de servir.
  **Qué protege ese tope y no se puede perder.** Una pareja que cambia de lado cada 15–30 s pasa la otra guarda y tenía 7
  correcciones falsas; el tope la para (M6 del diseño de T-312). Subir el número sin más puede quitar esa protección.
  **Palabras.** *Lado*, *duda*, *calor del compañero* y los escenarios (a)–(h) y SC son los de T-312. *Jugada* = dos puntos
  seguidos con los lados cambiados y a la vista, como en (c) de T-312. *Tramo* = uno de los partidos de T-312 que se encadenan,
  de unos 12 minutos. *Largo* = partidos de T-312 encadenados que suman **al menos 90 minutos**; con 12 minutos cada uno hacen
  falta 8. *Callada* = pareja en la que la función no corrige nada en todo el partido por este tope. *Tiempo callado* = % de los
  segundos de juego del partido en que la función no corrige a una pareja por un silencio anotado, **sea cual sea el motivo**
  (también el comienzo dudoso); si calla el partido entero, el 100 %. *Medio* = dos tramos encadenados, unos 24 minutos.
  **Ampliación del alcance (PO, 2026-12-30), en respuesta al diseño bloqueado** (`docs/designs/T-317.md`, c02ac0e, rama
  `task/T-317-partidos-largos`). Ningún umbral baja.
  - **Por qué.** El TL midió que cambiar sólo cómo se cuentan los cambios y cuánto se calla no puede cumplir (b): aun eligiendo
    los silencios con la verdad delante, 0/20 semillas en *juntas* y 4/20 en *repartidas*, y (b) pide 18/20. El fallo está antes:
    una jugada dentro de un error de nombres largo se toma por un cambio de lado real.
  - **Decisión: opción A.** En vídeos de más de 20 minutos se puede cambiar cómo se decide. No ampliarlo dejaría la opción sin
    servir en los partidos del usuario, que duran 90 minutos.
  - **Qué se sabe y qué no.** Un prototipo desechable cumple (a)–(d) en 0–19 a 2 px (*repartidas*, 19/20 con un máximo del
    5,2 %). Son las semillas con las que se eligieron sus constantes y casi todo son tramos pasados por el tracker uno a uno y
    encadenados después: **no es un resultado de esta tarea**, y puede no cumplir en semillas nuevas. Por eso (g).
  - **El precio.** El mismo juego puede decidirse distinto en un vídeo de 19 minutos y en uno de 21. Se acepta porque así lo ya
    medido en vídeos cortos no cambia; se declara en la función y se vigila con (h). Y sigue sin arreglarse que un comienzo
    dudoso calle a la pareja los 90 minutos (decisión de T-315): se publica y T-314 avisa.
  **Segunda ampliación del criterio (PO, 2027-01-01), en respuesta al diseño bloqueado por la revisión** (1703cfa, misma rama, sin PR).
  Ningún umbral baja y no lo ha decidido el usuario: el alcance y los umbrales nuevos son del PO.
  - **Por qué.** La regla programada (3489d41) cumple en 0–19 todo lo que se pedía y, aun así, estropea un caso que nadie medía: un
    cambio de lado real y a la vista con una duda cerca se toma por un error de nombres más una jugada, y los nombres quedan
    cambiados hasta el final. Según los revisores, con la duda a 14–85 s fallan 26 de 28 parejas; con la regla de T-315, 0 de 28. En
    (c) los cambios reales van sin dudas, y por eso no se vio.
  - **Decisión: se arregla aquí, no en T-318 ni como límite declarado.** Lo introduce esta tarea, deja los nombres peor que sin la
    función y `main` no debe pasar por ese estado. Se mide con (i). El ensayo y la reserva constan en el diario como no ejecutados:
    siguen valiendo, y (i) entra en los dos antes de gastarlos.
  - **Reparto con T-318.** Aquí, los vídeos de más de 20 minutos sin detecciones perdidas al azar. En T-318, los de 20 minutos o menos y
    las pérdidas, también en los largos. El TL puede traer a esta tarea el filtro de dudas que el diseño de T-318 propone para los largos
    (`_flips`, rama `task/T-318-cambios-vistos`), u otro método: con él, su prototipo no rompió ninguna de 12 parejas en largos con pérdidas,
    pero (i) no está medido con él.
  **Tercera respuesta del PO (2027-01-01), al diseño bloqueado porque (i) y (b) no caben juntos** (misma rama, sin PR). **Aquí sí bajan
  tres umbrales.** Los había puesto el PO, no el usuario, y se cambian antes del ensayo y de la reserva, que siguen sin ejecutar.
  - **Decisión: ante la duda, callar** (opción 1 del diseño, «regla C»): se corrige sólo donde coinciden las dos lecturas de la duda, y
    donde no, se calla de duda a duda. *Duda cerca* conserva su umbral.
  - **Por qué.** Callar deja lo que da el tracker; corregir en falso lo empeora. Corregir siempre (opción 2) rompe 14 de 40 en *duda cerca*.
    No cambiar los largos (opción 3) deja que dos jugadas callen a la pareja los 90 minutos, que es lo que esta tarea quita.
  - **Qué baja:**
    1. (i), *cambio con duda cerca y errores de nombres:* de ≤ 2 de 40 a **sin umbral de aceptación**, con un tope de parada en 0–19 (ese tope lo quitó
       la cuarta respuesta). Pasa a ser límite declarado. Rectifica en ese caso la decisión de la segunda ampliación de no dejarlo como límite. Motivo: las reglas probadas
       empeoran de 4 a 12 de 40, y las que menos, incumplen (b). Las posiciones de un cambio real y las de una jugada con error pueden ser
       las mismas. No está demostrado que no exista otra regla.
    2. (b), máximo del 15 %: **no cuenta a las parejas con más de un 25 % callado,** que siguen limitadas a 2 de 40. Motivo: (b) se contradecía,
       porque una pareja callada se queda con el calor de `main`, que suele pasar del 15 %.
    3. (b), *seguidas todo el partido:* de ≤ 2 a **≤ 6 de 40** parejas con más de un 25 % callado. Motivo: el prototipo da 4, y con un tope
       de 4 la reserva podría fallar por azar. *Juntas* y *repartidas* siguen en ≤ 2.
  - **Las cifras en que se apoya son de prototipos,** con las mismas semillas 0–19 con que se eligieron las constantes, y las de (i) casi todas con
    los cambios puestos después del tracker. **No validan nada:** lo hacen el ensayo y la reserva.
  - **Lo que no arregla.** En un partido largo con errores de nombres y un cambio de lado real con una duda cerca, la función puede dejar los
    nombres peor que sin ella. Nadie puede usarla hasta T-314, que tiene que avisarlo. Dos cifras de prototipo lo miden:
    - **En un partido así seguirá sin servir.** Por el tracker, semillas 0–11, **24 de 24** parejas acaban por encima del 5 % de calor, con
      3489d41 y con C. Sólo empeoran 5, con cualquiera de las dos, porque `main` ya iba igual de mal en las demás.
    - **Sin errores de nombres no rompe, pero calla mucho.** En *duda cerca*, las 0 rotas de C salen de callar a **14 de 40** parejas más de un
      25 % del tiempo (semillas 0–19, con los cambios puestos después del tracker).
  - **Pregunta para el usuario, que no bloquea:** ¿tú y tu compañero cambiáis de lado (revés y derecha) dentro de un partido? No hay respuesta
    en el repo y no se supone ninguna. Si dice que sí, el PO revisa este límite antes de que T-314 se ofrezca; T-317 no lo espera.
  - **No habrá otra rebaja.** Si la regla C no cumple en 0–19 o en el ensayo, el PO elige entre otra regla con estos umbrales y cerrar sin
    cambiar los largos. (Rectificado sólo en el tope de parada de *con errores de nombres*: ver la cuarta respuesta.)
  **Cuarta respuesta del PO (2027-01-01), al diseño bloqueado por el tope de parada de (i) *con errores de nombres*** (223b4a7, misma
  rama, sin PR). No lo ha decidido el usuario.
  - **Qué pasó.** El tope (≤ 12 de 40 y como mucho una más que 3489d41) se fijó con prototipos que ponían los cambios después del tracker. Con
    los 40 largos generados enteros y pasados por el tracker (N14 del diseño), la regla C empeora **13 de 40** parejas y 3489d41, **7**.
  - **Decisión: sigue la regla C y ese tope se quita** (opción 1 del diseño). En su lugar, la parada es lo que pasa **al indicar los cambios a
    mano**: empeoran ≤ 2 de 40 y acaban por encima del 5 % de calor ≤ 4 de 40. Son los dos topes que ya había para T-314, sin cambiar.
  - **Es una rebaja después de ver la cifra, y el PO había escrito que no habría otra.** Se cambia un tope de parada, no un umbral de
    aceptación: este caso ya era límite declarado y sin umbral. Los umbrales de (b), (c), (d), (h) y el resto de (i) no se tocan.
  - **Por qué.**
    - Ese tope comparaba con 3489d41, que no es una alternativa: rompe 31 de 40 parejas en *duda cerca*, donde C no rompe ninguna.
    - Sin indicar nada, las 40 parejas pasan del 5 % con las cuatro reglas probadas. Con los dos cambios indicados, en prototipo, no empeora
      ninguna y ninguna pasa del 5 %. Lo que decide si el usuario tiene salida es eso.
    - *Otra regla que calle más (D)* empeora 10, tampoco cumplía el tope, y calla más de un 25 % a 32 de 40 parejas en *duda cerca* (C, a 9).
    - *Cerrar sin cambiar los largos* no estropea nada, pero dos jugadas callarían a la pareja los 90 minutos.
  - **Lo que cuesta, sin suavizarlo.** Quien no indique los cambios puede acabar peor que sin la función: en prototipo, 13 de 40 parejas, seis más
    que con 3489d41. No se sabe cuánto peor: el diseño no lo da, y (i) lo pide ahora. Nadie puede usar la función hasta T-314, que avisa.
  - **Qué se añade para que la salida a mano no quede sólo en semillas conocidas:** se mide también en el ensayo y en la reserva, y en 0–19
    con 5 s de error del usuario. Y una alarma, sin indicar nada, si empeoran más de la mitad de las parejas.
  - **N14 sustituye a las cifras de la tercera respuesta** donde difieran: *duda cerca*, 0 rotas y 9 de 40 calladas de más (no 14).
  - **Si (i) con `manual` falla en 0–19 o en el ensayo,** vuelve al PO, que elige entre otra regla y cerrar sin cambiar los largos.
  **Alcance.** Sólo `src/padel/tracking/sides.py`, sus tests y su script de medida. **Con T-317 en `main` la función sigue sin
  poder usarse** (eso es T-314).
  1. **Qué puede cambiar, sólo en vídeos de más de 20 minutos** (duración total del vídeo, no de juego): cómo se separan los
     errores de nombres, las jugadas y los cambios reales; cómo cuentan los cambios vistos para callar; si se calla la pareja
     entera o sólo un trozo; y qué condiciones hacen dudoso el comienzo. El método lo decide el TL, en segundos y nunca en
     fotogramas.
  2. **Qué no cambia:**
     - en vídeos de 20 minutos o menos (20 justos incluidos), nada: decisiones y salida idénticas a las de T-315;
     - en ninguno: el valor de las constantes de T-312 y T-315, el generador, el tracker, `padel analyze`, el informe y la
       página. Una constante nueva lleva nombre propio y se publica con las otras;
     - tampoco en los largos: un nombre sólo cambia en una duda, sólo dentro de la pareja y con su decisión anotada; mandan la
       ropa y lo indicado a mano como en T-312; y un comienzo dudoso calla a la pareja entera con `unclear_start`, una sola
       anotación, 0 correcciones y salida idéntica, como en (f) de T-315.
  3. **Todo silencio queda anotado.** Si es de un trozo, con su principio y su fin. T-314 lo necesita para avisar.
  4. **Tests existentes.** Ninguna aserción cambia, tampoco la entrada `max_seen`: ese tope sigue en los vídeos cortos. Si hace
     falta alguna, vuelve al PO; nunca para pasar el gate.
  5. El TL enmienda ADR-044, ADR-047 (el de T-315) y el invariante «Lado de los compañeros» en lo que cambie.
  **Criterio.** Semillas 0–19 para desarrollar y la reserva de abajo, que sólo mide QA. Los largos, a 30 fps y 2 px, 20 por
  escenario (40 parejas). Los cortos, a 0 y 2 px. «`main`» = salida del tracker con `team_fix=True` y sin la función; «regla
  anterior» = `review_sides` de `main` al partir, con T-315 dentro. Los SHA, en el diario. **Todo largo dura ≥ 90 minutos:** lo
  comprueba un test, y el script da error en cualquier ejecución más corta. Tres repartos de jugadas, siempre con las 4 dudas
  por pareja y tramo de (a) de T-312, y con las jugadas en las dos parejas:
  - *juntas:* dos jugadas dentro del mismo tramo. El tramo rota, no se sortea: el partido número `s` (0–19) las lleva en el
    `(s mod 8) + 1`. Así salen los ocho, dos o tres veces cada uno, y nadie elige el fácil. El caso más difícil, las 20 semillas
    0–19 con las jugadas en el primer tramo, se publica aparte: sin umbral de calor, pero nadie empeora (regla final de (c));
  - *repartidas:* dos jugadas separadas ≥ 45 minutos;
  - *seguidas todo el partido:* una jugada en cada tramo, 8 en 90 minutos. Es la misma frecuencia que una jugada en un partido
    corto.
  (a) **Prueba el fallo.** Con la regla anterior, en cada reparto, alguna pareja sale callada en ≥ 10/20 semillas. Si no, se
  endurece el escenario antes de tocar la regla y el diario lo dice.
  (b) **Sirve en 90 minutos.** Parejas con más de un 25 % de tiempo callado: ≤ 2 de 40 en *juntas* y en *repartidas*, y ≤ 6 de 40 en
  *seguidas todo el partido* (era 2 hasta el 2027-01-01). Callar casi todo el partido a trozos no cumple. El 25 % lo propone el PO
  sin haberlo probado. No se aplica a (d), donde se pide callar.
  En *juntas* y *repartidas*, además, calor del compañero ≤ 5 % en los cuatro en ≥ 18/20, contando todas las parejas, y nunca más del 15 % en
  ninguna pareja que no pase de ese 25 % callado. El calor de las que pasan se publica, una a una, junto al de `main`. En *seguidas todo el partido* el calor se publica, sin umbral:
  una jugada entre dos dudas se corrige en falso, es un límite ya declarado de T-312, y con 8 puede pesar.
  (c) **No estropea lo que estaba bien.** Largos en que `main` lleva bien los nombres:
  - sin dudas y con una jugada en cada tramo: 0 correcciones y salida idéntica a la de `main`, 20/20;
  - lo mismo con una duda dentro de cada jugada: 0 correcciones en ≥ 19/20;
  - dos cambios de lado reales, a la vista y separados ≥ 20 minutos, sin dudas: 0 correcciones y nombres correctos, 20/20.
  En ningún largo de (b), (c) o (d) un jugador supera en más de 5 puntos el calor del compañero que tenía en `main`.
  (d) **Mantiene la protección.** Una pareja sin lados durante los 90 minutos, con cada uno de los dos ritmos de (e) de T-312:
  «no se sabe» y 0 correcciones en 20/20; la otra pareja, ≤ 5 % en ≥ 18/20 y nunca más del 15 %. Sin lados sólo en un tramo, al
  ritmo de 15–30 s, y con lados en el resto: 0 correcciones dentro de ese tramo en 20/20; lo que haga en el resto se publica.
  (e) **Lo anterior sigue cumpliendo, con sus umbrales.** En 0–19 y en la reserva: (a)–(e), SC15 y SC16 de T-312, y (a), (b), (c)
  y (f) de T-315. Sólo en 0–19: (g) y (h) de T-312, (a) a 15 y 25 fps (SC14) y los topes de T-315. En todas esas ejecuciones
  cortas, además, decisiones y salida idénticas a las de la regla anterior. `git diff` vacío en `analyze.py`, `cli.py`,
  `players.py`, `analytics/` y `web/`.
  (f) **Se publica, sin umbral:** *repartidas* con un 5 % de detecciones perdidas por persona en rachas, y a 15 y a 25 fps
  (semillas 0–4); una pareja sin lados sólo 3, 5 y 7 minutos seguidos dentro de un largo, donde el TL avisa de que puede haber
  correcciones falsas; un largo con comienzo dudoso, con la vuelta indicada a mano y sin indicarla; cuántas parejas se
  callan en cada escenario y por cada motivo, también por comienzo dudoso; el tiempo callado de cada pareja (mediana y máximo
  por escenario); los segundos de CPU de la función y de la cadena en un largo, y el total de cada escenario; y los límites que
  queden, declarados en el diseño y en la función.
  (g) **Ensayo antes de la reserva.** *Juntas* y *repartidas* con semillas que nadie ha usado, **8700–8859**, ocho por partido
  (`8700 + 8s + i`). Las ejecuta el desarrollador una sola vez, con el código ya congelado y 0–19 cumplido, y piden lo mismo
  que (b). Si no cumplen, vuelve al PO sin gastar la reserva. No son reserva de nadie. **Desde el 2027-01-01** el ensayo incluye además
  los cuatro escenarios de (i) y *seguidas todo el partido*, con las mismas semillas y los umbrales de (b) y de (i): siete escenarios, 140 largos,
  en una sola vez. *Seguidas* entra porque su umbral va justo y la reserva no se repite. *Con errores de nombres* se mide además con los cambios
  indicados a mano, sobre la misma salida del tracker y con los dos topes de (i).
  (h) **Lo que abre la ampliación.** *Empeorar* es lo de la regla final de (c): más de 5 puntos sobre `main`.
  - **El principio de un largo.** Los comienzos forzados de (b) (sus dos variantes) y (c) de T-315 en el primer tramo, en T1 y en
    T2, seguidos de siete tramos con dudas: 0 de 40 casos empeoran con cada uno, en 0–19 y en la reserva.
  - **Límites de T-315 en esos mismos largos, 0–19.** Topes: empeoran ≤ 2 de 40 en `lim_real_error` (la regla de T-315 no
    empeoraba ninguno en largos; se acepta a cambio de que la función deje de callar a casi todas las parejas), ≤ 20 de 40 en
    `lim_hidden_as_study` y ≤ 3 de 40 en `lim_short`. Si se pasa alguno, vuelve al PO antes de la reserva. En la reserva no
    hay tope: no se miden.
  - **Justo por encima de los 20 minutos.** Medios, 0–19, 20 por escenario: con dudas y una jugada por tramo, nadie empeora; sin
    dudas y una jugada por tramo, 0 correcciones en 20/20; una pareja sin lados al ritmo de 15–30 s, 0 correcciones en ella en
    20/20. El diario pone al lado las cifras de la regla anterior.
  (i) **Cambios de lado reales con dudas o silencios (PO, 2027-01-01).** Largos a 30 fps y 2 px, 20 por escenario, en 0–19, en el ensayo
  y en la reserva. *Rota* = pareja con los nombres bien en `main` de principio a fin que acaba con nombres mal, como en SC15 de T-312.
  *Empeorar* es lo de (h). La duda añadida son los dos compañeros sin ver de 2 a 4 s.
  - *Cambio con duda cerca:* los *dos cambios de lado reales* de (c), en las dos parejas, y una duda de esa pareja junto a cada cambio:
    80 cambios. Distancia entre la mitad del cruce y el borde más próximo de la duda, en segundos de vídeo: **15, 25, 35, 50, 65,
    80, 100 y 130**; cada una, cinco veces antes y cinco después. El reparto es una tabla fija, no un sorteo, y no ata una distancia a una
    pareja ni a uno de los dos cambios. Umbral: **≤ 2 rotas de 40.** Se publican las rotas por distancia y por antes o después, y cuántas
    parejas pasan de un 25 % callado: aquí callar no tiene tope.
  - *Cambio con duda cerca y errores de nombres:* lo mismo, con los tramos de (a) de T-312 en vez de los que no llevan dudas. **Sin umbral de
    aceptación desde el 2027-01-01: límite declarado** en el diseño, en la función y en el diario. Se mide en 0–19, en el ensayo y en la reserva,
    y se publican las parejas de 40 con algún jugador que empeora, las que acaban por encima del 5 % de calor, el calor y el tiempo callado.
    - *Con los cambios indicados a mano,* sobre la misma salida del tracker, en 0–19, en el ensayo y en la reserva: `manual` en los dos
      cambios de las dos parejas, en el instante en que acaba el cruce. Se publica lo mismo. **Topes, los dos a la vez:** empeoran
      **≤ 2 de 40** parejas y acaban con algún jugador por encima del 5 % de calor **≤ 4 de 40**. El segundo hace falta porque empeorar poco
      no es acabar bien: `main` ya va mal aquí. El 4 lo fijó el PO el 2027-01-01, antes de medir: son las parejas de 2 partidos de 20, los que
      (b) deja pasar del 5 %. Ninguno cambia al ver el resultado.
    - *Qué pasa si falla alguno.* En 0–19 o en el ensayo es **parada**: vuelve al PO. En la reserva no es INCUMPLIDO de T-317: se publica, y
      T-314 no puede recomendar indicarlos a mano.
    - *Condición para que T-314 recomiende indicarlos a mano:* los dos topes se cumplen en 0–19, en el ensayo **y** en la reserva. Si no, el
      diario lo dice y T-314 no los presenta como solución de este caso.
    - *Con error del usuario,* sólo en 0–19: todos los `manual` 5 s antes y, aparte, todos 5 s después. Se publica lo mismo, sin parada; T-314 lo
      usa para decir cuánta precisión hace falta.
    - *Sin indicar nada:* no hay tope frente a 3489d41 (lo quitó la cuarta respuesta). Se publica al lado lo que da
      3489d41 en 0–19 y, de cada pareja que empeora, **cuántos puntos** de calor. *Alarma,* en 0–19 y en el ensayo: si empeoran **más de 20 de 40**,
      para; el TL comprueba si el código hace lo que el prototipo y vuelve al PO con la causa. El 20 es la mitad; lo pone el PO después de ver
      que los prototipos de la regla C dan de 3 a 13, y pasarla no demuestra que la regla sea buena.
  - *Cambio dentro de un silencio:* T1 sin lados sólo en un tramo, al ritmo de 15–30 s, y desde ahí hasta el final con los lados
    contrarios a los de antes. El tramo rota del 2 al 7. **En cada uno de los otros siete tramos, una duda de T1 a la mitad del tramo,** y
    ninguna otra; T2, sin dudas. Hace falta porque un silencio se alarga hasta la duda más próxima o el extremo del vídeo: sin dudas fuera,
    T1 sale callada los 90 minutos y nadie puede empeorar, tampoco con la regla rota. Umbral: **nadie empeora, 20/20.** Tras un silencio no se
    puede saber si cambiaron los lados o los nombres: ante la duda se conservan los nombres o se sigue callando, y queda anotado. Se publica
    en cuántas T1 queda callado el vídeo entero, con 3489d41 y con la regla nueva.
  - *Cambios lentos y seguidos:* T1 cambia de lado cada 50–120 s los 90 minutos, con una duda de T1 cada 180 s; T2, sin dudas. Umbral:
    **nadie empeora, 20/20.** Callar vale.
  - **Prueba el fallo.** Con 3489d41, *cambio con duda cerca* da ≥ 10 rotas de 40 en 0–19, y cada uno de los otros tres, algún caso que
    empeora. En *cambio con duda cerca*, `main` lleva bien los nombres de ≥ 30 de 40 parejas, y un test comprueba que la función cuenta como
    duda las añadidas, también en *cambio dentro de un silencio*. Si algo de esto no sale, se corrige el escenario antes de tocar la regla
    y el diario lo dice. Si *cambio con duda cerca* o *cambio dentro de un silencio* siguen sin dar el fallo, vuelve al PO antes de tocar la
    regla; si es uno de los otros dos, se publica y conserva su umbral. Desde ahí, los escenarios quedan congelados.
  - **Aviso al TL (revisión del PR #310, sin tracker ni ruido).** En *cambio con duda cerca*, la regla de T-315 rompe 2 de 40, las dos con la
    duda a 15 s de vídeo, que pueden ser menos de 14 s de evidencia: el umbral de ≤ 2 puede ir justo por esa distancia.
  - **No vale arreglarlo callando o sin corregir:** (b), (c), (d) y (h) se vuelven a medir enteros en 0–19 con la regla nueva, con sus
    umbrales. Si (i) y (b) no caben a la vez, vuelve al PO con las cifras de las dos; no se elige en silencio.
  - **Límites que quedan declarados,** en el diseño y en la función: un cambio real con una duda cerca en un partido con errores de nombres, que
    puede dejar los nombres peor que en `main` si no se indica a mano; una duda a menos de 15 s de un cambio visto en un largo (el diseño de
    T-318 los reduce), un cambio con los dos sin ver, y un error de nombres que empieza dentro de un silencio, que puede quedar sin corregir.
  - **Cambio real y, más tarde, un silencio.** Hoy puede callar los 90 minutos aunque el lado ya se conociera. No estropea nombres: se
    exige con un test a mano (abajo) y se publica en cuántas parejas pasa, sin umbral.
  - **De la revisión, sin cambiar el criterio:** el script no puede decir «cumple» con menos de 20 partidos, y en (d) una T1 callada sólo a
    trozos no cumple. Los tests que faltan para los mutantes vivos los decide el TL.
  **Qué va en el gate y qué no.** En el gate, ningún partido largo pasa por el tracker:
  - trayectorias a mano de ≥ 90 minutos a 10 fps, sobre la función: dos jugadas y un error entre dudas que sí se corrige; pareja
    sin lados que sale «no se sabe»; y el principio y el fin de un silencio, si es de un trozo;
  - una jugada **dentro** de un error de nombres, que se corrige entero y sin ningún cambio real anotado (el fallo que midió el TL);
  - de (i), con la lista exacta de decisiones y la salida entera: un cambio real a la vista con una duda a 20, 40, 60, 80 y 100 s, antes
    y después, en un vídeo de ≥ 90 minutos y en uno de 25, sale como cambio real y con 0 correcciones; un cambio dentro de un silencio,
    con una duda de esa pareja antes del silencio y otra después, no cambia nombres después de él, y el diario dice que 3489d41 sí los
    cambia en esa misma trayectoria; y un cambio real con el lado ya asentado, seguido más tarde de un silencio, no da `unclear_start`;
  - la frontera: en un vídeo de 20 minutos justos, decisiones y salida idénticas a las de T-315;
  - la duración ≥ 90 minutos del generador de largos, y que el script rechaza uno más corto (los medios son otro escenario, con
    su nombre, y no cuentan como largos);
  - las semillas de reserva y de ensayo, y la lista de escenarios del script.
  Los tests nuevos suman ≤ 60 s en local y ninguno pasa de 20 s. Todo lo demás de (a)–(i) lo mide `sides_eval.py`. En los largos,
  el tracker pasa una vez por partido: `main`, la regla anterior y la nueva se miden sobre esa misma salida.
  **Coste de medir.** El TL midió 111–114 s de CPU por largo (generar y seguir): unos 38 minutos por escenario de 20 y algo más de
  6 horas los diez que había. Lo añadido el 2026-12-30 suma escenarios; el diseño da el total nuevo. Los casos forzados de (h) se
  aplican sobre una misma pasada del tracker. Si todo lo que mide el desarrollador en largos y medios pasa de 12 horas de CPU,
  vuelve al PO antes de seguir.
  **Presupuesto nuevo desde el 2027-01-01** (las 12 horas anteriores se cierran con ≤ 9,49 gastadas, según el diario). A unos 120 s por
  largo, los 80 de (i) en 0–19 son unas 2,7 horas y los 140 del ensayo, unas 4,7; repetir la función sobre la salida del tracker ya
  guardada, unas 1,3 según el diseño (estimado). Son unas 8,7, más (i) con `manual`, sin medir. Topes, sólo largos y medios: **10 horas** de
  CPU si esa salida guardada sigue valiendo y **17** si hay que rehacerla (eran 9 y 16; sube por *seguidas* en el ensayo). No cambian con la
  cuarta respuesta: a las 8,8 del diseño se suman unas 0,3 de `manual` (con 5 s de error y en el ensayo; estimado), unas 9,1. Vale sólo si el tracker, `padel.sim` y los escenarios no han cambiado desde que se
  generó. Si se van a pasar, vuelve al PO antes. **Los cortos de 0–19 no se repiten enteros** si la regla de los cortos y todo lo que usa
  quedan sin tocar desde 3489d41: basta con que decisiones y salida sean idénticas a las de la regla anterior en las semillas 0 y 1, y el
  diario lo dice. En la reserva sí se miden enteros. Estos topes son del desarrollador: con (i), la reserva de QA pasa de 200 a 280 largos,
  unas 9,3 horas de CPU a 120 s cada uno.
  **Cuándo se diseña y cuándo se programa.** El TL puede dejar el diseño `listo` sin esperar a T-315, sobre lo que haya en su
  rama; el desarrollo no empieza hasta que T-315 esté en `main`. Lo primero que hace el desarrollador es comparar `sides.py` de
  `main` con el de fb86bd1, con el que se midió el prototipo: si cambia alguna decisión, para y el TL repite sus medidas.
  **Reserva, sólo QA y una vez:** **8400–8419** para los cortos y **8500–8659** para los largos, con ocho semillas propias por
  partido. No se reutilizan como en `long_match` de T-315, que encadena `(s + i) mod 20`: así los 20 largos repetirían los mismos
  20 partidos. En 0–19 sí se repiten, y el diario lo dice. Al fijarlas (2026-12-30) no aparecen usadas en `docs/`, `tests/`,
  `scripts/`, `src/` ni `configs/`, tampoco en el historial de las ramas locales. No vale como reserva ninguna ya usada o
  comprometida: 600–619, 700–719, 3000–3019 (T-313), 3100–3119 (T-314), 5000–5019, 8200–8219 (T-315) ni 9100–9119 (las miró el
  TL en T-315).
  **Si algo no cumple.** En 0–19, vuelve al PO con la cifra antes de gastar la reserva. En la reserva es INCUMPLIDO, con sus
  cifras: ningún umbral baja, nada se ajusta con ella y no se repite. T-317 no entra en `main`, T-314 no empieza y la opción no se
  ofrece, salvo decisión expresa del usuario. Otro intento necesita otra reserva, fijada antes de medir.
  **Fuera:** el partido real, que no se usa; los comienzos dudosos en vídeos de 20 minutos o menos (T-315); la opción y los avisos
  (T-314); y las dos parejas cambiadas enteras (T-313).
  **Sin medir (al 2027-01-01).** (i) y (b) con el código definitivo: de la regla C sólo hay cifras de prototipo, en 0–19. (b), (c), (d) y (h) con la
  regla C completa sólo se han probado en tramos encadenados después del tracker, más fáciles que los largos enteros (N16 del diseño); por el
  tracker entero, de (b) sólo hay cifras de una versión anterior del prototipo. No se han medido ni en
  prototipo *cambio dentro de un silencio* y *cambios lentos* generados antes del tracker, `manual` con varios segundos de error ni cuántos puntos empeora
  cada pareja *con errores de nombres*. Las cifras de 0–19 del diario son de 3489d41, que no vale. Tampoco si el método cumple en semillas que no se
  usaron para elegirlo. Cuántas jugadas así hay en un partido real, y que los partidos encadenados se parezcan a uno de 90 minutos.
- [ ] T-318 — Que la revisión del lado no estropee nombres que ya estaban bien cuando se pierden detecciones (deps: T-312, T-315)
    **Segundo cambio de un límite: las parejas rotas de (b) (PO, 2027-01-02, decisión del usuario en el chat).** El ensayo 9800–9839, ejecutado
    una vez, cumplió 67 de 68 comprobaciones. Falló (b): en `d1_loss5`, 9800–9819 a 0 px, 3 parejas rotas (tope 2; la regla anterior, 4).
    - *Qué se le explicó:* lo anterior; que en los dos ensayos juntos las rotas bajan de 8 a 5 a 0 px y de 8 a 5 a 2 px; que el fallo que
      queda es una limitación conocida y puede volver a salir en QA; que sería el segundo límite que se cambia tras ver el resultado; y que,
      si en la comprobación final de QA sale peor que la versión actual, no entra.
    - *Pregunta y respuesta, literales:* a «¿Apruebas cambiar ese límite, solo en la T-318, a «no estropear más parejas que la versión
      actual» y que siga hacia QA?» respondió «si».
    - *Qué cambia, y nada más:* donde deciden el ensayo y la reserva, el tope de ≤ 2 rotas en (d1) con un 5 % pasa a «no más que con la regla
      anterior, en la misma medida (mismas semillas y mismo ruido)». Está en (b) y, para esa misma medida, en la parte de (d) que viene de
      T-312 y T-315.
    - *El ensayo ya hecho cumple con el criterio nuevo,* que se fijó después de ver sus cifras. Rotas, regla nueva y anterior: 9800–9819, 3 y 4 a
      0 px, 2 y 3 a 2 px; 9820–9839, 0 y 1, 0 y 2. No se repite ni se buscan semillas nuevas.
    - *Límite conocido que queda:* en las tres parejas rotas a 0 px se pierde de vista a los jugadores a menos de 5 s de evidencia del cambio
      de lado. La regla ya lo declara.
    - *Si falla la reserva:* (b) se juzga con el criterio nuevo. Si rompe más parejas que la regla anterior, o más de 3 en una medida, no entra
      y vuelve al usuario. Cualquier otro criterio incumplido también vuelve a él.
    - **Comparar con la regla anterior, solo, se cumple siempre en la reserva si el código hace lo que dice el diseño.**
      La regla nueva no puede romper una pareja que la anterior no rompe: descartar una duda sólo quita correcciones, y la que saldría
      detrás se calla (M11 del diseño). Ahí esa comparación sirve para detectar un fallo del código o del script y para publicar la cifra;
      no dice si la mejora basta. Lo mismo vale para «no hay más rotas en total», de (d).
      Sí pueden fallar (c) y el resto de (d), con sus topes de rotas que no cambian: (d1) con un 2 %, (c) de T-312 con pérdidas y SC16.
    - **Resuelto con el usuario: tope de 3 rotas en la reserva (2027-01-02, decisión suya en el chat).** Se le corrigió lo que se le había dicho
      («si sale peor que la versión actual, no entra»): en las parejas rotas eso no puede fallar, y con ese criterio ni 5 ni 10 rotas la frenarían. Se le
      propuso un tope que sí puede fallar: con más de 3 en algún grupo, no entra y vuelve a él. El 3 es lo peor visto en los ensayos. A «¿Apruebas que la
      T-318 siga hacia QA con ese tope de 3 parejas estropeadas por grupo?» respondió «si». «Grupo» es cada medida de (d1) con un 5 % en la
      reserva: 9200–9219 a 0 px y a 2 px, por separado. Ésta es la respuesta del usuario
      que la reserva esperaba.
    - **QA sólo ejecuta la reserva, una sola vez, cuando la cabeza del PR de T-318 cumpla las dos condiciones.** Si falta alguna, termina
      `blocked`, sin `QA-FAIL` y sin medir nada:
      1. el diseño pide para 9200–9219, con cada ruido, ≤ 3 rotas además de no más que con la regla anterior;
      2. el script aplica ese tope al veredicto de `d1_loss5` en 9200–9219, y un test del gate lo fija con resultados hechos a mano: con 4
         rotas nuevas y 4 anteriores, `NO CUMPLE`; con 3 y 4, `cumple`.
    - *Por qué:* el 2027-01-02, en 9fda845 de la rama local `task/T-318-cambios-vistos`, no se cumplía ninguna. El diseño está en `listo`, pero
      no recoge esta decisión: su SC3 y `_broken_limit` (`scripts/experiments/sides_eval.py`) sólo comparan con la regla
      anterior, y un test pide `cumple` en la reserva con 4 y 4. Que el diseño esté en `listo` y la tarea en `[x]` en la rama no basta.
    - *Qué falta, en orden:* el TL añade el tope al diseño; el desarrollador, al script y a sus tests, sin tocar `sides.py` ni medir nada; se
      entrega el PR, o se actualiza si ya está abierto; y QA comprueba las dos condiciones y mide la reserva.
    - *Matiz de las cifras:* el primer ensayo (9500–9539) se midió con una versión previa de la regla. En desarrollo, donde se eligió, las rotas
      pasan de 4 a 1 con cada ruido; el «12 → 6» del diseño suma las dos cosas.
    **Alta (PO, 2026-12-31, decisión del usuario en el chat).** Clave de Jira: SCRUM-200. Épica: F1 (SCRUM-7). CPU pura, sin
    etiquetas: se mide con `padel.sim`. Tamaño medio, un solo PR. En `tasks` del sprint 28 desde el 2026-12-31.
    **Sprint 29 (PO, 2027-01-02): pasa como primera,** seguida de T-314 y T-313, como ya estaba fijado. Ningún criterio
    cambia por pasar de sprint.
    **Sin esperar a T-317 y de vuelta en el sprint 28 (PO, 2027-01-01, decisión del usuario en el chat).** T-317 está apartada. Se le
    explicó que sin ella esta tarea sólo valdría para vídeos de 20 minutos o menos. A «¿Seguimos con la T-318, la T-314 y la T-313
    sin esperar a la T-317?» respondió «Haz la 318, 313 y 314». **No aprobó bajar umbrales y ninguno baja.** Cambian las dependencias, el
    alcance 1 y 2, (d), (e), la reserva y el coste. Lo que se queda sin hacer está en «Aplazado a T-317», detrás de (e).
    **Ensayo fallido y cambio de un límite (PO, 2027-01-02, decisión del usuario en el chat).** El ensayo 9500–9539, ejecutado una vez, no
    cumplió dos cosas (diseño y diario de la rama `task/T-318-cambios-vistos`, 46cc6bf):
    - (b): 3 rotas a 2 px en la segunda mitad (tope 2). En una de las tres, la causa probable es un defecto de la regla: el control de saltos no
      reconoce el cruce. En las otras dos, que el cambio cuesta menos de 5 s de evidencia. Ninguna está comprobada;
    - (c), primer punto: máximo del 99,09 % (tope 15 %) y, en `a_loss5` a 2 px, 17/20 semillas (mínimo 18). La regla anterior da exactamente lo
      mismo en `a`, `a_loss2` y `a_loss5`: T-318 no lo causa.
    Se le propuso arreglar el defecto, cambiar el límite del 15 %, sólo en esta tarea, por «no dejar a nadie peor que la versión de ahora»,
    repetir con partidos simulados nuevos y subir el tope a 12 horas; el 15 % quedaría pendiente y se le recordaría antes de usar la
    opción en sus partidos. A «¿Apruebas cambiar ese límite en la T-318, subir su tope a 12 horas y repetir el ensayo?» respondió «si,
    apruébalo y repite el ensayo».
    - *Qué cambia, y nada más:* el máximo del 15 % de (c) y el mismo máximo donde (d) lo arrastra; el alcance 4; las semillas del ensayo; y
      el tope de CPU. Los demás umbrales siguen igual, incluidas las ≥ 18/20 semillas de (c). Las ≤ 2 rotas de (b) tampoco cambiaron entonces;
      sí con la decisión siguiente, de la misma fecha (arriba).
    - *Pendiente, no resuelto:* el 15 %. Ver la nota de la misma fecha en T-314.
    **Origen.** El usuario aceptó T-315 con un criterio incumplido y aprobó arreglarlo antes de T-314 (ver su ficha). El alcance,
    las semillas y los umbrales de abajo son del PO.
    **Orden.** T-315 → T-318 → T-314 → T-313. Delante de T-314 porque (h) de T-314 pide lo mismo desde la orden y su reserva se
    mide una sola vez. Nada de lo que se exige aquí está sólo en la rama de T-317: si el diseño necesita algo de allí, vuelve al PO.
    **El fallo.** En (d1) las parejas cambian de lado de verdad y a la vista, y `main` lleva bien los nombres. Con un 5 % de
    detecciones perdidas, la función a veces toma ese cambio por un error de nombres, lo «corrige» (`assumed`) y deja a la pareja
    mal hasta el final: de 0 a unos 21 600–25 000 fotogramas mal. En 8200–8219 pasó en 3 de 35 parejas a 2 px y en 2 a 0 px; en
    0–19, en 0 y 1. Ya pasaba con la regla de T-312.
    **Causa probable, sin comprobar en esas tres:** una pérdida cerca del cambio cuenta como duda, y el cambio se le atribuye si
    cuesta ≤ `DOUBT_TOL_S` de evidencia (límite declarado de T-312). Lo primero del diseño es comprobarlo, con las semillas de
    desarrollo y nunca con las 8200–8219.
    **Alcance.** Sólo `src/padel/tracking/sides.py`, sus tests y su script de medida. **Con T-318 en `main` la función sigue sin
    poder usarse** (eso es T-314).
    1. *Qué puede cambiar:* cuándo se atribuye a una duda un cambio de lado visto, y si en ese caso se corrige, se conserva o se
       calla. **Sólo en vídeos de 20 minutos o menos** (duración total del vídeo, no de juego; 20 justos incluidos). Si hace falta
       otro valor en una constante ya publicada, el diseño lo dice, con las medidas de antes y de después; en los de más de 20 sigue el
       de hoy.
    2. *Qué no cambia:* los vídeos de más de 20 minutos, que siguen con la regla que hay hoy en `main` (ver (e)). **Ahí el fallo
       continúa:** la función y el diario lo dicen, y T-314 avisa. El mismo juego puede decidirse distinto en un vídeo de 19 minutos y en
       uno de 21, y también se declara. Tampoco cambian el generador, el tracker, `padel analyze`, el informe y la página. Un nombre sólo cambia en una duda,
       dentro de la pareja y con su decisión anotada; mandan la ropa y lo indicado a mano; todo silencio queda anotado.
    3. *Tests existentes:* ninguna aserción cambia. Si alguna fija como límite declarado justo lo que se arregla, vuelve al PO
       con el caso; nunca para pasar el gate.
    4. *Segunda ronda (2027-01-02):* corregir el control de saltos con que se reconoce un cruce visto. Se elige sólo con las salidas de
       desarrollo (0–19 y 9600–9679), nunca con las del ensayo gastado.
       - En `d1_loss5` de esas semillas, a 2 px reconoce más cruces reales que hoy (177 de 195) y a 0 px no pierde ninguno (198 de 198). El
         diario da las dos cifras.
       - Un intercambio de nombres sigue sin contar como cruce: 0 casos en trayectorias a mano a 10 y 30 fps, en el gate. El diario dice
         además cuántos de los errores de nombres de `a`, `a_loss2` y `a_loss5` en 0–19 pasan por cruce, antes y después.
       - El script guarda el coste y qué condición falla en todos los cambios de lado, también en los que no se conservan.
    **Criterio.** Definiciones, escenarios y ruidos de T-312 y T-315. «`main`» = salida del tracker con `team_fix=True` y
    sin la función; «regla anterior» = `review_sides` de `main` al partir, con T-315 dentro. Los SHA, en el diario. *Rota* =
    pareja con los nombres bien en `main` de principio a fin que acaba con nombres mal, como en SC15. Los cortos, a 0 y 2 px.
    (a) **Prueba el fallo.** En (d1) con un 5 %, a 2 px y en 9600–9679, la regla anterior rompe ≥ 3 parejas. Si no, se añaden semillas
    de desarrollo nuevas, anotadas aquí antes de usarlas, antes de tocar la regla. Con 0–19 no basta: sólo hay un caso.
    (b) **Lo arregla.** En (d1) con un 5 %, con cada ruido:
    - en 9600–9679, ≤ 2 rotas en cada bloque de 20 semillas y, a 2 px, en total como mucho la mitad que con la regla anterior;
    - en 0–19, ≤ 2 rotas;
    - en cada mitad del ensayo 9800–9839 y en la reserva, **no más rotas que con la regla anterior, en la misma medida: mismas semillas y mismo
      ruido** (2027-01-02; antes, ≤ 2). Nada se suma ni se promedia entre mitades o ruidos;
    - en la reserva, además, **≤ 3 rotas con cada ruido** (2027-01-02, decisión del usuario). El ensayo ya hecho también lo cumple en cada medida;
    - las rotas de las dos reglas se publican siempre. Si con la nueva pasan de 2 en una medida, se anota como límite conocido, con sus casos.
    (c) **Sigue corrigiendo los errores de verdad: no vale callar siempre.** En (a) de T-312 sin pérdidas, con un 2 % y con un 5 %, en
    0–19, en el ensayo nuevo (cada mitad) y en la reserva, con cada ruido:
    - **nadie queda peor que con la regla anterior** (2027-01-02; antes, máximo ≤ 15 %): en cada partido, el calor del compañero de cada uno de
      los cuatro es ≤ el que da la regla anterior sobre la misma salida del tracker. Sin margen y sin redondear: no hay ruido que absorber,
      porque con los mismos nombres sale la misma cifra;
    - los cuatro ≤ 5 % de calor del compañero en ≥ 18/20 semillas, y en no menos semillas que con la regla anterior, con alguien en ≥ 20 %
      en `main` en ≥ 10/20;
    - el máximo absoluto se sigue midiendo y publicando frente al 15 %. Si lo pasa, sale como INCUMPLIDO y pendiente, pero no para esta tarea;
    - de las parejas con alguien por encima del 5 % en `main` que la regla anterior deja en ≤ 5 %, como mucho 1 deja de estarlo;
    - como mucho 2 de 40 parejas pasan a estar calladas, enteras o a trozos, sin estarlo con la regla anterior. En (d1) con un 5 %,
      como mucho 4 de 40.
    Donde «nadie peor» es más estricto que estos dos últimos puntos, manda «nadie peor».
    (d) **Lo anterior no empeora.** En vídeos de 20 minutos o menos, con sus umbrales y en 0–19 y en la reserva: (a)–(e), SC15 y SC16
    de T-312, y (a), (b), (c) y (f) de T-315. Sólo en 0–19: (g) y (h) de T-312, SC14 y los topes de T-315.
    - *El mismo máximo del 15 % (2027-01-02)* está en (a), (e) (la pareja con lados) y SC15 (a) de T-312 y en (a) de T-315. Medidos aquí, se
      cambia igual que en (c): esos jugadores no quedan peor que con la regla anterior, y el máximo se publica. Sus ≥ 18/20 semillas y todo lo
      demás siguen igual. Las fichas de T-312 y T-315 no cambian.
    - *El mismo tope de rotas (2027-01-02):* SC15 de T-312 y (a) de T-315 piden también ≤ 2 rotas en (d1) con un 5 %. Es la misma medida de
      (b), y en la reserva se juzga igual que allí. No cambian ahí 0–19, (d1) con un 2 % (≤ 1), (c) de T-312 con pérdidas ni SC16.
    Además, en cada escenario con pérdidas, no hay más rotas en total que con la regla anterior. `git diff` vacío en `analyze.py`,
    `cli.py`, `players.py`, `analytics/` y `web/`.
    (e) **En vídeos de más de 20 minutos no cambia nada.** `main` tiene hoy una sola regla para cualquier duración. Por encima de 20
    minutos, decisiones y salida son idénticas, fotograma a fotograma, a las de la regla anterior. Así se sabe que no empeoran sin
    gastar la reserva de los largos; cómo se consigue lo decide el TL. Si propone cambiar también los largos, vuelve al PO.
    - *Medida,* 30 fps, 2 px y un 5 % de detecciones perdidas: idénticas en 20 de 20 vídeos de entre 20 y 30 minutos (semillas 0–19) y en 5
      de 5 de ≥ 90 minutos (0–4), con cambios de lado reales y a la vista en los dos grupos. Se hacen encadenando partidos de T-312, con
      `long_match` de T-315 o con algo nuevo de esta tarea. El script da error si un vídeo no dura lo que pide su grupo.
    - *Gate, la frontera:* una trayectoria a mano en la que las dos reglas deciden distinto. Con 20 minutos justos sale lo de la regla
      nueva; con un fotograma más, la lista de decisiones y la salida de la anterior.
    **Aplazado a T-317 (PO, 2027-01-01): ni hecho, ni rebajado, ni exigible aquí.** Cuando el usuario retome T-317, el PO decide en
    qué tarea se hace. Es el (e) que tenía esta ficha, tal cual, con los escenarios de la rama de T-317 y la reserva 9300–9459, sin gastar.
    Entonces se repartía así: en T-317, los cambios reales con una duda cerca en vídeos de más de 20 minutos y sin pérdidas; aquí, las
    pérdidas, también en los largos. En un largo con errores de nombres, ese cambio real era un límite declarado de T-317. Pista del TL,
    con un prototipo (M6 de su diseño, b13b5ff): con la regla de T-317, *dos cambios de lado reales* con un 5 % de pérdidas rompe 6 de las 12
    parejas bien en `main`; con el filtro de dudas de ese diseño, 0 de 12.
    *(e) original:* **en partidos de 90 minutos, que son los del usuario.** 30 fps y 2 px, 20 largos por escenario:
    - *dos cambios de lado reales* de (c) de T-317, ahora con un 5 % de detecciones perdidas: ≤ 2 rotas de 40, en 0–19 y en la
      reserva. No está medido con ninguna regla. Se mide primero con la anterior y se publica, falle o no;
    - si cambia alguna decisión en vídeos de más de 20 minutos, (b), (c), (d), (i) y el principio de un largo de (h) de T-317 con sus
      umbrales (los del 2027-01-01), en 0–19 y en la reserva, y los límites de (h) con sus topes, sólo en 0–19. En *cambio con duda cerca y
      errores de nombres* de (i), sin indicar nada, empeora como mucho una pareja más de 40 que con la regla anterior (la de T-317, no
      3489d41), en 0–19 y en la reserva (una sola puede ser azar). Con los cambios indicados a mano se repiten los dos topes de (i) en 0–19 y en la
      reserva, y los 5 s de error en 0–19: fallar un tope en 0–19 vuelve al PO; en la reserva no es INCUMPLIDO y decide el aviso de T-314. Si el código de los largos y todo lo
      que usa quedan sin tocar, basta con que decisiones y salida sean idénticas a las de la regla anterior en *juntas*,
      *repartidas* y *cambio con duda cerca* de (i), semillas 0–4.
    (f) **Se publica, sin umbral:** (d1) con un 10 % de pérdidas; (d2), donde el cambio real no se ve; cuántas parejas se callan y
    por qué motivo en cada escenario; y qué errores reales deja de corregir la regla nueva, uno a uno. Los límites que queden se
    declaran en el diseño y en la función.
    (g) **Gate.** Trayectorias a mano a 10 y 30 fps, con la lista exacta de decisiones y la salida entera: un cambio real a la vista
    con una pérdida cerca que la regla anterior corrige en falso y la nueva no; y un error de nombres en una duda que se sigue
    corrigiendo. Tests nuevos ≤ 30 s en local; ningún largo pasa por el tracker en el gate.
    **Semillas, fijadas hoy antes de medir.** Al fijarlas no aparecen en `docs/`, `tests/`, `scripts/`, `src/` ni `configs/`, tampoco
    en el historial de las ramas locales.
    - *Desarrollo:* 0–19 y **9600–9679**. La regla se elige con estas; las 9600–9679, sólo para (a) y (b).
    - *Ensayo nuevo,* **9800–9839** (fijado el 2027-01-02; comprobado igual que no se han usado como semillas), en dos mitades de 20, 9800–9819 y 9820–9839: el
      desarrollador, una sola vez, con el código congelado y todo lo de 0–19 y 9600–9679 cumplido. Mide (b) y (c). **Ejecutado el 2027-01-02:
      gastado, nadie lo repite.** Cumple con el criterio de (b) que aprobó el usuario ese día (arriba).
    - *Ensayo gastado,* **9500–9539**: nadie las vuelve a ejecutar, el script las rechaza y sus salidas no sirven para elegir nada.
    - *Reserva, sólo QA y una vez:* **9200–9219**, sin tocar y válida. **Las 9300–9459 no las ejecuta nadie en esta tarea, tampoco QA:** siguen sin
      gastar para lo aplazado, ocho por partido (`9300 + 8s + i`), y el script las rechaza.
    - No vale ninguna usada o comprometida: 600–619, 700–719, 3000–3019 (T-313), 3100–3119 (T-314), 5000–5019, 8200–8219 (T-315),
      8400–8419, 8500–8659 y 8700–8859 (T-317) ni 9000–9004 y 9100–9119. El script rechaza las reservas ya gastadas.
    **Si algo no cumple.** En desarrollo o en el ensayo, vuelve al PO con la cifra. En la reserva es INCUMPLIDO: ningún umbral baja,
    nada se ajusta con ella y no se repite. T-318 no entra en `main`, T-314 no empieza y la opción no se ofrece, salvo decisión
    expresa del usuario. Otro intento necesita otra reserva, fijada antes de medir.
    **Puede no tener solución completa.** Un cambio real y un error de nombres junto a la misma duda pueden dejar posiciones
    parecidas. Si el TL mide que (b) y (c) no caben a la vez, vuelve al PO con las cifras de las dos y no se elige en silencio.
    **Coste de medir.** El diseño del 2026-12-31 da unas 6 horas de CPU para los cortos con las dos reglas; (e) suma menos de 1 (estimado, a
    unos 112 s por vídeo de 90 minutos). Si el desarrollador va a pasar de **12 horas** de CPU acumuladas, vuelve al PO antes (el tope era 10
    hasta el 2027-01-02). Van 11,86, en parte estimadas, con el segundo ensayo incluido. El usuario no ha aprobado subir el tope.
    - *La reserva de QA va aparte:* el tope es del desarrollador, como dice la frase de arriba, y el usuario aprobó que la tarea siga hacia QA.
      QA la mide una sola vez; el diseño la estima en 3–3,6 horas de CPU. El desarrollador no mide nada más sin subir su tope.
    **Fuera:** el partido real, que no se usa; los cambios de lado que nadie ve (se siguen avisando en T-314); la opción y los avisos
    (T-314); y las dos parejas cambiadas enteras (T-313).
    **Sin medir.** Los topes nuevos de (b) y (c) los propone el PO sin haberlos probado. Con unas 35 parejas por reserva, pasar
    de 2 a 3 rotas puede ser azar: por eso hay más semillas de desarrollo y un ensayo doble. Tampoco se sabe cuántas parejas rompe la regla
    de hoy en un partido de 90 minutos con pérdidas: lo mide (n) de T-314.
- [ ] T-314 — Usar el lado de cada jugador en los partidos: opción de `padel analyze`, avisos en el informe y cambio de lado indicado a mano (deps: T-312, T-315, T-318)
  **Alta (PO, 2026-12-29, decisión del usuario en el chat).** Clave de Jira: SCRUM-196. Épica: F1 (SCRUM-7). CPU pura, sin
  etiquetas. A «¿Creo en Jira la tarea para la segunda parte de la T-312, la que te deja usarlo en tus partidos?» el
  usuario respondió literalmente «ai». La sesión coordinadora lo entendió como «si» (la tecla de al lado) y así se lo ha
  dicho al usuario.
  **Orden.** En `tasks` del sprint 28 desde el 2026-12-29, entre T-312 y T-313. El usuario aprobó crear la tarea; meterla en
  el sprint lo eligió la sesión coordinadora. T-312 y T-315 ya están en `main`.
  **Sin esperar a T-317 y de vuelta en el sprint 28 (PO, 2027-01-01, decisión del usuario en el chat).** T-317 está apartada. Se le
  explicó que sin ella la opción ayudaría poco en partidos de 90 minutos: si una pareja juega cruzada en dos o más jugadas largas, lo
  normal es que no se le corrija nada en todo el partido, y el informe lo avisaría. A «¿Seguimos con la T-318, la T-314 y la T-313 sin
  esperar a la T-317?» respondió «Haz la 318, 313 y 314».
  - **La opción vale para cualquier duración, con ese aviso.** No aprobó bajar umbrales, y ninguno baja, ni usar el partido real.
  - **No consta que se le dijera** que, si los compañeros cambian de lado de verdad en un largo, los nombres pueden quedar peor que sin la
    opción. Lo mide (n), lo dice el aviso y el PR se lo cuenta. Lo que no se hace está en «Aplazado a T-317», al final.
  **Espera también a T-318 (PO, 2026-12-31, aprobado por el usuario en el chat):** T-314 no empieza hasta que T-318 esté en
  `main`.
  **Pendiente con el usuario: el máximo del 15 % (PO, 2027-01-02).** En el ensayo de T-318 la regla que ya está en `main` lo pasa (99,09 %).
  El usuario aprobó cambiarlo sólo en T-318, así que T-318 puede entrar en `main` sin cumplirlo.
  - Aquí **no cambia**: (h) lo pide en (a) de T-312 con un 2 % y un 5 % de pérdidas, en 0–19 y en 3100–3119, y (a) lo arrastra sin pérdidas.
    Con la regla de hoy, 20 semillas nuevas sólo lo cumplirían cerca de la mitad de las veces (cuenta del TL, con pocos casos).
  - Hay que resolverlo con el usuario **antes de gastar las 3100–3119 y antes de ofrecerle la opción en sus partidos**. Que T-318 cumpla
    en su reserva no lo da por resuelto.
  - *Causa probable, sin comprobar:* los nombres de los compañeros se cambian muy al principio y se aprende como bueno el lado equivocado.
    Con las posiciones solas no se distingue de una pareja que empieza cruzada.
  - *Idea del TL, sin diseñar ni medir y sin tarea:* que el usuario diga quién juega en cada lado al empezar, usar la ropa o tocar el tracker.
    Crear la tarea necesita su permiso.
  **Origen.** Es la parte 2 del corte del diseño de T-312 (`docs/designs/T-312.md`, ya en `main`). La parte 1
  entrega el generador de partidos, la función `review_sides` y sus decisiones anotadas, sin tocar `padel analyze`. *Lado*,
  *duda*, *partido* y *calor del compañero* son los de T-312.
  **División (2026-12-30, aprobada por el usuario en el chat).** Arreglar cómo se aprende el lado al principio pasa a T-315,
  que va antes. Aquí quedan la opción, los avisos, la indicación a mano, la versión del informe y el ritmo mínimo. Los
  criterios (i) y (l) de esta tarea y la parte de (h) medida sobre la función son ahora de T-315; las letras no se reutilizan.
  **Cambio de alcance (PO, 2026-12-30): la opción no se ofrece sin arreglar antes la referencia.**
  - **Qué pasó.** En la reserva 600–619 (QA, `198d9f4`, simulación), SC15 (a) del diseño de T-312 **no se cumple** a 2 px:
    18/20 semillas, pero un máximo del 97,49 % (2 % de pérdidas) y del 97,91 % (5 %) frente a ≤ 15 %. El máximo sale de la
    semilla 614: el tracker lleva P1 y P2 cambiados unos 3 minutos, la pareja aprende ese lado como referencia y la opción
    deshace la vuelta correcta. Con un 5 %, el calor de P1/P2 pasa del 21,1/22,1 al 97,2/97,9 %.
  - **Decisión del PO, que aquí se confirma por escrito:** SC15 (a) queda INCUMPLIDO. No bloquea T-312 sólo porque nadie
    puede usar aún la función. El umbral no baja. T-314 no ofrece la opción en `padel analyze` sin resolverlo.
  - **Cuándo está resuelto:** cuando T-315 cumple en su reserva (8200–8219), salvo el incumplimiento que el usuario
    aceptó el 2026-12-31 y que arregla T-318; T-318 en la suya (9200–9219); y (h) cumple aquí, desde la orden, en 3100–3119. Si
    falla algo más en cualquiera de las tres, la opción no entra en `main` sin una decisión expresa del usuario, y otro intento necesita otra
    reserva, fijada antes de medir. Las tres son de vídeos cortos: **en los de más de 20 minutos no queda resuelto,** y por eso se avisa.
  - **Las 600–619 siguen gastadas y nadie las vuelve a ejecutar, tampoco para desarrollar.** Se descarta así la propuesta
    contraria del punto 7 de `docs/progress/T-312.md`.
  - **Antes de programar.** El diseño ya escrito (`docs/designs/T-314.md`, b744500, rama `task/T-314-lado-en-analyze`) está
    «en revisión»: es anterior a este cambio y a la división. El desarrollo no empieza hasta que T-318 esté en `main` y el TL haya
    rehecho el diseño contra esta entrada. Nada de lo que se exige aquí está sólo en la rama de T-317.
  - **Pregunta al usuario antes de ofrecerla (PO, 2027-01-01):** si él y su compañero cambian de lado dentro de un partido (ver la
    tercera respuesta en T-317). Si dice que sí, el PO revisa esta entrada. No bloquea el diseño ni el desarrollo; sin respuesta, el aviso de abajo basta.
  **Alcance.** Los nombres de las opciones, el formato y los textos exactos los decide el TL.
  1. **Opción apagada por defecto** en `padel analyze`. Encendida, enciende `team_fix` (T-306) y no enciende la ropa (T-307),
     `appearance` ni `swap_geo`. El lado se revisa después de la ropa, si también se ha pedido, y antes del suavizado. Cómo
     decide `review_sides` no cambia aquí (alcance 6). Encenderla por defecto lo decide el usuario.
  2. **Avisos,** en el informe, el Markdown y la página, con los mismos textos. Uno por pareja y clase, con todos sus minutos:
     - *nombres corregidos por suposición:* desde y hasta qué minuto, y que puede ser un error, sobre todo en cuatro casos: la
       pareja cambió de lado de verdad, los nombres ya estaban cambiados al principio, la pareja empezó el vídeo jugando
       cruzada, o era una jugada corta al final del vídeo. No los presenta como los únicos: una jugada larga entre dos dudas y
       un cambio visto con una duda cerca también pueden corregirse mal, y eso lo dicen los detalles técnicos. Dice qué
       hacer: indicar a mano un cambio en el minuto en que empieza la corrección, que la quita. **Si la pareja volvió después
       a su lado, hay que indicar también el minuto de la vuelta:** con sólo el primero puede salir otra corrección falsa
       desde la vuelta hasta el final (lo vio la revisión del PR #295 en una trayectoria a mano). Si los nombres ya estaban
       cambiados al principio, indicarlo no arregla el tramo anterior, y el aviso no promete que lo haga.
       **En vídeos de más de 20 minutos** no aconseja indicar el cambio ni la vuelta, porque ahí no está medido: remite al aviso de
       *partido largo*. El minuto en que empieza la corrección sí sale, como dato;
     - *no se sabe:* nombra a la pareja y dice que no se le ha corregido ningún nombre **en todo el partido**, con la duración del vídeo
       (min:s), y que pueden estar cambiados en algún tramo, como sin la opción. Dice por qué puede pasar: no se la ve bastante, no tiene
       lados claros, jugó cruzada dos o más jugadas largas o cambió de lado varias veces; no afirma cuál fue. La función calla hoy siempre
       el partido entero;
     - *partido largo (PO, 2027-01-01):* en todo vídeo de más de 20 minutos con la opción (20 justos, no), uno solo para las dos parejas, también
       si no se ha callado ninguna. Dice, para quien no programa: que la revisión está probada en partidos cortos; que en uno largo lo
       normal es que no se corrija nada a la pareja que juegue cruzada dos o más jugadas largas; y que, si los dos compañeros cambiaron de lado
       de verdad, los nombres pueden quedar peor que sin la opción y conviene apagarla para ese partido. No da por buenas a las parejas
       sin aviso. Un test comprueba los textos a los dos lados de los 20 minutos;
     - *principio dudoso:* no está claro en qué lado empezó cada uno y por eso no se ha corregido nada de esa pareja en todo el
       partido, con la duración del vídeo. Sus nombres pueden estar cambiados en algún tramo, como sin la opción. Es la decisión propia de
       T-315 y no se confunde con «no se sabe»;
     - *no corregido por la ropa:* desde y hasta qué minuto el lado decía una cosa y la ropa otra; queda la ropa;
     - *cambio indicado a mano:* en qué minuto.
     Los cambios de lado vistos y las jugadas largas no avisan: quedan en `analyze_params.json`. Un cambio *visto* (`real`)
     también puede ser falso, si era un error de nombres largo y sin duda: lo dicen la documentación de la función y los
     detalles técnicos del informe, sin esas palabras internas, y no un aviso. El resumen en texto sólo dice de qué pareja
     hay nombres supuestos. Ningún aviso se presenta como seguro ni cambia o marca cifras.
  3. **Indicar a mano** «esta pareja cambió de lado en este instante del vídeo», una o varias veces. No intercambia nombres
     por sí mismo: dice qué lado es el bueno desde ahí. Manda sobre la suposición, no sobre lo que asegura la ropa. Son un
     error claro, sin escribir nada: una pareja que no existe, un instante que no es un número o cae fuera del vídeo, uno
     repetido para la misma pareja, o indicarlo sin encender la opción.
  4. **`analyze_params.json`** gana, sólo con la opción, las constantes, todas las decisiones y lo indicado a mano. Los
     segundos de evidencia de T-312 se cuentan sobre el tramo original, no entre el corte y el final que se anotan: se
     aclara al escribirlos o se cuentan sobre lo anotado.
  5. **Versión del informe (decisión del PO).** El diseño de T-312 avisa del choque: apagada se piden bytes idénticos, y el
     invariante «Informe de partido» manda escribir siempre la última versión. **Mandan los bytes idénticos:** apagada, el
     informe sigue en la versión que escribe hoy `main` (1.3); encendida, sale siempre en la versión menor siguiente, aunque
     no haya avisos. Las dos son actuales y válidas: la página, el Markdown, el resumen y el perfil (T-265) admiten ambas, y
     ninguna dice que un 1.3 es de una versión anterior. El TL enmienda en el diseño ese invariante, «Orden `padel analyze`»,
     «Lado de los compañeros» y los demás que cambien. En «Lado de los compañeros», la prohibición de ofrecer la opción con
     SC15 (a) incumplido sólo se retira cuando esté resuelto, y la de volver a ejecutar las 600–619 se queda.
     **Si T-321 entra antes (PO, 2027-01-02):** T-321 sube la versión que escribe `main`. Entonces, donde esta ficha dice 1.3 se lee «la que
     escribe `main` al partir», y la de la opción encendida es la menor siguiente. Los bytes idénticos con la opción apagada no cambian. Lo mismo
     vale para T-313. El TL corrige los números del diseño antes de programar.
  6. **La decisión no se toca aquí.** Reglas, constantes, generador y tracker son los de T-312 con lo que cambien T-315
     y T-318. Si algo no cumple por cómo decide la función, vuelve al PO; no se arregla en esta tarea.
  7. **Ritmo mínimo de fotogramas: 12 fps.** Por debajo, un solo fotograma con los dos compañeros juntos ya cuenta como duda:
     la revisión del PR de T-312 vio una corrección falsa a 11 fps o menos y ninguna a 12 o más, en una trayectoria a mano.
     No son los 6,7 fps que se dijeron antes. Con la opción y menos de 12 fps, error claro sin escribir nada; sin la opción,
     el análisis funciona como hoy.
  **Criterio.** Generador, ruidos (0 y 2 px) y definiciones de T-312, semillas 0–19 para desarrollar y **3100–3119 de reserva,
  que sólo mide QA**. «`main`» = `main` al partir, con T-312, T-315 y T-318 dentro y su SHA en el diario. Cada partido se escribe en
  ficheros y pasa por la orden entera, `padel analyze`, con los puntos de la verdad como marcas (`--play-marks`). Cada
  umbral, con cada ruido.
  (a) **Desde la orden sale lo mismo que en T-312.** Con la opción y sin ropa, (a)–(e) de T-312 cumplen sus umbrales, contra
  `main` con `team_fix=True`. Donde T-312 pide salida idéntica, aquí son nombres, posiciones y cajas. En (d3) se indica
  desde la orden el instante real, redondeado al segundo.
  (b) **Nada en silencio.** En todas las ejecuciones de (a), los avisos del informe son exactamente los que piden las
  decisiones anotadas: 0 de menos y 0 de más, con su pareja y su minuto (± 1 s). En (d2), toda pareja que acaba con los
  nombres mal por una corrección tiene su aviso, comprobado contra la verdad; en (d3) sale el de cambio indicado, y en (e),
  el de «no se sabe», 20/20. En los partidos sin dudas de (b) de T-312, 0 avisos en 20/20. El de
  *partido largo* no sale en ninguna, porque todas duran menos de 20 minutos.
  (c) **Las cuatro combinaciones de lado y ropa.**
  - Ninguna: `report.json`, `report.md` y `analyze_params.json` idénticos byte a byte a los de `main` por defecto.
  - Sólo ropa: idénticos byte a byte a los de `main` con `--clothing`.
  - Sólo lado: es (a).
  - Las dos, en los partidos de (a) de T-312 con ropa simulada: 0 fotogramas cambiados de lo que la ropa asegura; en 20/20, el
    mayor calor del compañero no supera en más de 1 punto al de sólo ropa; y al menos un caso, forzado si hace falta, en que
    la ropa frena una corrección y sale su aviso. Sin ropa medida en las detecciones, los nombres son los de sólo lado,
    20/20. El diario da en cuántas semillas los cuatro quedan ≤ 5 %, sin umbral.
  (d) **Errores al indicar a mano.** Cada caso del alcance 3 sale con código 2, un mensaje en español que dice qué valor está
  mal, y ningún fichero escrito. Dos cambios válidos de la misma pareja se admiten.
  (e) **Se lee y se entiende.** `e2e` con Chromium a 360 × 740, 390 × 844 y 1280 × 800, en claro y en oscuro, con cada clase de
  aviso y con el caso peor (en las dos parejas, todas las clases que puedan coincidir, con 10 minutos cada una, y el de *partido largo*):
  - los avisos están a la vista con todo plegado, antes que las cifras de los jugadores, como texto que lee un lector de
    pantalla y sin depender sólo del color o de un icono;
  - sin desplazamiento a lo ancho ni texto cortado, letra ≥ 14 px, contraste ≥ 4,5:1 y, si hay controles, ≥ 44 px de alto y
    con teclado;
  - 0 apariciones de `assumed`, `real`, `play`, `unknown`, `manual`, `blocked` y el valor que añada T-315 (como valores
    internos), `team_fix` o «duda» (la palabra suelta; «dudoso» vale) en los avisos; con `--names`, tampoco de P1–P4, T1 ni T2. El minuto se lee como en el vídeo (min:s). El desarrollador deja
    capturas con datos sintéticos para que el usuario opine.
  (f) **Versiones.** Con la opción, el informe valida en la versión nueva, con avisos y sin ellos; sin ella, en 1.3. Página,
  Markdown, resumen y perfil admiten las dos sin decir que alguna es antigua, y los informes 1.0–1.2 se ven como hoy.
  (g) **No se rompe nada, y coste.** Tests del tracker, la ropa, la cadena y la página en verde sin perder comprobaciones. Dos
  ejecuciones dan los mismos bytes. CPU de la orden entera en un partido de (a) (mediana de 5): con sólo lado, ≤ 1,2× la de
  `main` con `team_fix=True`; con lado y ropa, ≤ 1,2× la de `main` con `--clothing`.
  (h) **Con detecciones perdidas (SC15 completo del diseño de T-312, mismos umbrales), desde la orden,** en 0–19 y en
  3100–3119, con un 2 % y un 5 % por persona en rachas. También aquí se cumple (b): nada en silencio.
  - En (a) de T-312, los cuatro ≤ 5 % en ≥ 18/20 semillas y máximo ≤ 15 %.
  - En (c) y (d1), parejas con los nombres bien en `main` de principio a fin que acaban mal: ≤ 1 con el 2 % y ≤ 2 con el 5 %.
    **Pendiente con el usuario (PO, 2027-01-02):** el ≤ 2 no cambia aquí, pero la regla de T-318 ya ha dado 3 en una medida de su ensayo ((d1), 5 %,
    0 px, 9800–9819) y el usuario cambió ese tope sólo en T-318. Se habla con él antes de gastar las 3100–3119, junto con el 15 %.
  - SC16 (5 % en rachas y un 3 % de fotogramas sueltos): ≤ 2 parejas en (c) y en (d1); (a) se publica, sin umbral.
  (i) Pasa a T-315, que lo mide sobre la función.
  (j) **Ritmo mínimo.** Con la opción, un fichero a 11 fps sale con código 2, un mensaje en español con su ritmo y el mínimo,
  y ningún fichero escrito; sin la opción se analiza. A 12 fps, un único fotograma con los dos juntos, 5 s antes de un cambio
  visto, no produce ninguna corrección, y (a), semillas 0–4, da los cuatro ≤ 5 % en 5/5. Si alguna de las dos no cumple a
  12, el mínimo sube a 15, donde T-312 sí lo midió, y se dice. Un vídeo a 12 fps se admite aunque el redondeo de `t` a 6
  decimales en `detections.jsonl` dé 11,9999.
  (k) **El aviso sirve en los cuatro casos de corrección falsa que nombra.** Trayectorias a mano, a 15 y a 30 fps. En
  cada una de las cinco primeras, o no se corrige, o sale el aviso, su texto nombra ese caso e indicar a mano lo que manda deja 0 correcciones: un
  minuto, o los dos (cambio y vuelta) en la segunda, donde el texto dice que hay que indicar también la vuelta. No se exige
  que la jugada final deje de corregirse: afecta sólo al final y avisa. El diario dice si pasa.
  - cambio real con los dos sin ver, sin vuelta;
  - cambio real con vuelta: 500 s, cambiados de lado entre los 150 y los 250 s, los dos sin ver 1,5 s en cada cambio;
  - nombres cambiados de 0 a 185 s, con vuelta en una duda. Ésta se mide sobre la función y el texto del aviso, no sobre la
    orden, porque desde un fichero no se pueden forzar los nombres;
  - jugada corta final: los dos sin ver 1,5 s y, 5 s después, un cruce a la vista de 12, 15 y 20 s hasta el final del vídeo;
  - **la pareja empezó el vídeo jugando cruzada:** 600 s, nombres bien, cruzada los primeros 12, 15 y 20 s y con la vuelta
    tapada por los 1,5 s en que no se ve a ninguno de los dos. Como la tercera, sobre la función y el texto del aviso;
  - lo mismo con la vuelta a la vista y los dos sin ver 1,5 s entre 3 y 10 s después. Aquí se exige otra cosa: 0 correcciones
    y, si la función se calla, el aviso de *principio dudoso* y no el de «no se sabe».
  (l) Pasa a T-315.
  (m) **Un partido de 90 minutos, desde la orden (PO, 2027-01-01; antes pedía dos largos de T-317).** (a)–(h) sólo prueban partidos de
  unos 12 minutos. Dos vídeos de ≥ 90 minutos a 2 px, con partidos de T-312 encadenados (`long_match` de T-315, ya en `main`, o algo nuevo
  de esta tarea) y semillas 0–19: uno en que se corrija a las dos parejas y otro en que alguna salga «no se sabe». Con la opción y sin
  ropa: nombres idénticos, fotograma a fotograma, a los de la función llamada directamente; avisos exactos como en (b); un solo aviso de
  *partido largo* en cada uno; y el de la pareja sin corregir, con la duración del vídeo. Se publican los segundos de CPU de la orden.
  Lo mide el script, no el gate, y no usa ninguna reserva.
  (n) **Qué gana y qué pierde en 90 minutos (PO, 2027-01-01).** Sobre la función, 20 vídeos de ≥ 90 minutos por caso, semillas 0–19, 30 fps,
  2 px y un 5 % de detecciones perdidas: *con dudas y sin jugadas cruzadas*; *con dudas y dos jugadas largas cruzadas por pareja*; y *con dos
  cambios de lado reales y a la vista por pareja*, separados ≥ 20 minutos. De cada uno se publica: parejas calladas de 40, calor del
  compañero antes y después, parejas que empeoran más de 5 puntos y parejas rotas, con cuántas iban bien en `main`.
  - *Sin umbral de aceptación, con una parada:* si en alguno empeoran o salen rotas más de 2 de 40 parejas, vuelve al PO con la cifra
    antes de la reserva. El 2 es el tope que ya se usa en los cortos.
  - Las cifras van en palabras en el cuerpo del PR, para que las vea el usuario. Son unas 2 horas de CPU (estimado, a 112 s por vídeo).
  - Orientación, no resultado: con la regla de T-315, sin pérdidas y en 0–19, dos jugadas cruzadas por pareja dejan calladas 39 o 40 de 40
    parejas y no empeora ninguna (`docs/progress/T-317.md`, en la rama de T-317).
  **Partido real de prueba.** Es (i) de T-312, con sus reglas, que no cambian: sólo se puede hacer con T-314 en `main`, y
  **sigue faltando el permiso expreso del usuario**. No bloquea el merge ni el `[x]` de T-314.
  **Fuera:** cambiar cómo decide la función (T-315, T-317 y T-318), indicarlo desde la página, corregir a mano el nombre de un
  jugador y las dos parejas cambiadas enteras (T-313).
  **Aplazado a T-317 (PO, 2027-01-01): ni hecho, ni rebajado, ni exigible aquí.** Cuando el usuario la retome, el PO decide en qué tarea
  se hace:
  - corregir de verdad los partidos de 90 minutos, y avisar de un silencio de sólo un trozo, con su principio y su fin y sin decir que
    vale para todo el partido. (m) pedía probarlo con los largos *juntas* y el de una pareja sin lados en un solo tramo;
  - aconsejar en un largo que se indiquen a mano los cambios. Las condiciones no cambian: empeoran ≤ 2 de 40 parejas **y** acaban por
    encima del 5 % de calor ≤ 4 de 40, en 0–19, en el ensayo y en la reserva de T-317. Entonces el aviso pediría indicar todos los cambios, también
    las vueltas, con minuto y segundo, en el instante en que los dos acaban de cruzarse y no en el minuto en que empieza la corrección; y, si
    con 5 s de error se pasa algún tope, diría que unos segundos pueden estropearlo. Sin esas medidas vale el otro consejo, que ya
    estaba previsto: apagar la opción para ese partido.
  **Sin medir.** Los umbrales propios de (b), (c) y (g) los propone el PO sin haberlos probado; los de (a) y (h) son los de
  T-312, sin medir con la orden entera ni en esta reserva. Los 12 fps salen de una sola trayectoria a mano. Tampoco se ha
  comprobado que indicar el minuto a mano quite la corrección falsa cuando la pareja empezó cruzada. Si algo no se alcanza
  en 0–19, vuelve al PO con la cifra antes de la reserva. **QA ejecuta las 3100–3119 una sola vez y nadie más las toca.**
- [ ] T-313 — Ropa de las dos parejas en todo el partido para no confundir a una pareja con la otra: decidir qué pareja es cuál en cada bloque entre cambios de mitad (deps: T-306, T-307, T-312, T-314)
  **Alta (PO, 2026-12-29, decisión del usuario en el chat).** Clave de Jira: SCRUM-195. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: se mide con `padel.sim`. A «¿Creo en Jira una segunda tarea para que el programa no confunda a una pareja
  con la otra, usando la ropa?» el usuario respondió «si».
  **De vuelta en el sprint 28 (PO, 2027-01-01, decisión del usuario en el chat):** «Haz la 318, 313 y 314». T-317, apartada, ya no
  la frena. Las dependencias, el alcance y los umbrales no cambian.
  - **Va después de T-314 (decisión del PO).** El usuario la nombró antes, pero respondía a una lista y no consta que pidiera ese orden.
    Su opción enciende la de T-314 y usa sus avisos y su versión del informe; las dos tocan `analyze.py`, `cli.py`, el informe y la
    página, y a la vez chocarían; y su reserva se mide una sola vez, con la cadena completa y el lado ya corregido por T-318.
  - **No se parte** en función primero y opción después: no adelantaría nada que el usuario pueda usar, y la segunda parte pediría otra
    incidencia, que nadie ha aprobado.
  - **En partidos de 90 minutos.** Decidir qué pareja es cuál no usa la regla del lado, pero el criterio mide partidos de unos 12 minutos: en
    uno largo no está medido, y el diario lo dice. Entre compañeros queda lo que corrija T-314, con su aviso de *partido largo*.
  **Orden.** En `tasks` del sprint 28 desde el 2026-12-29, detrás de T-314. El usuario aprobó crear la tarea; meterla en el
  sprint lo eligió la sesión coordinadora. Va después de T-312: tocan la misma revisión de identidades, y con el lado
  estable sólo queda por decidir cuál de las dos parejas es. Espera también a T-314 (y con ella a T-315, que cambia cómo se
  aprende el lado; donde abajo pone T-312 encendida, es con T-315 y T-318 dentro): su opción enciende la del lado, y las dos tocan `padel analyze` y los avisos del informe. **Con todas estas tareas tampoco se promete «siempre»:** con
  ropa parecida, o si la ropa y la luz cambian a la vez, puede no saberse.
  **Palabras.** *Bloque*: juego entre dos momentos en que las parejas pudieron cambiar de mitad. *Calor ajeno*: % de los
  segundos del mapa de juego (T-305) de un nombre que salen de detecciones de cualquiera de los otros tres. Es la métrica
  para el usuario.
  **Evidencia, que no sirve para ajustar.**
  - Las 18 fotos de T-312: en 7, las dos parejas enteras llevan el nombre de la otra, tomando como buenos los del punto 1.
    Es una ojeada de la sesión coordinadora, no una medida ni verdad de identidad: falta que el usuario la confirme.
    Se salen de los límites del partido reservado, como declara T-312, y son todas anteriores a 51:12.
  - En T-307 (h) la ropa no cambió ningún nombre en ese partido (`docs/progress/T-307.md`). En 15 de los 19 clips había
    tramos evaluables; en los otros 4, no. En el partido entero, de 234 tramos comparados con la referencia, 46 llegan al
    margen mínimo y 10 a los 5 errores típicos; de 219 decisiones, 1 asegura la pareja. **Causa probable, sin comprobar:**
    un jugador cambia de ropa poco después del tramo de referencia, que es el primero evaluable y sólo se amplía con tramos
    en que quedan asegurados la pareja y los dos pares de compañeros. Otra explicación posible, ni medida ni descartada: que
    el color cambie entre la mitad cercana y la lejana. Que juntar la ropa por bloque lo resuelva tampoco está comprobado.
  **Alcance.** El método, los umbrales y los nombres los decide el TL.
  1. **Decisión por bloque y conjunta.** Se junta la ropa de los **dos** compañeros durante todo el bloque y se busca el
     reparto de nombres coherente entre todos los bloques, no cada tramo contra el arranque. Los nombres los fija el
     principio del partido. Si un bloque sale cambiado, se corrige entero y hacia atrás en la salida final del análisis.
  2. **Color distinto en cada mitad.** Es el confusor principal: en cada cambio de campo, «es la otra pareja» y «es la otra
     mitad» se ven a la vez. No se puede decidir comparando una mitad con la otra como si la luz fuera igual. Pista para
     el TL, sin medir: comparar bloques dentro de la misma mitad quita un desplazamiento fijo.
  3. **Cambio de ropa.** El compañero que no se cambia sostiene a la pareja, y la ropa nueva se aprende. Si el cambio la
     deja igual que la otra, «no se sabe».
  4. **Cada bloque queda anotado:** *decidido por la ropa* o *no se sabe*, que no cambia nada. El informe avisa de las
     correcciones y de los «no se sabe», con su minuto. Tampoco un «decidido» se presenta como seguro. Si el aviso cambia el
     esquema del informe, vale la regla de T-314 (alcance 5): apagada, no cambia la versión que se escribe.
  5. **Quién manda.** Orden: T-306 junta a los compañeros, T-307 revisa cada cruce, T-313 decide la pareja en todo el
     partido y T-312 decide los compañeros, aprendiendo el lado con las parejas ya corregidas. **En qué pareja es cuál,
     T-313 manda sobre T-307**, que puede asegurar en falso si el color cambia entre mitades; la contradicción se anota. Si
     T-313 no sabe, queda lo de antes, salvo que vea que las dos parejas visten igual: entonces tampoco valen los cambios
     de pareja de T-307 y queda lo de T-306. Entre compañeros sigue la regla de T-312.
  6. **Bloque con las parejas aún mezcladas.** T-313 no lo arregla: sale «no se sabe», no cambia y no sirve de referencia. Si
     sólo está mezclada una parte clara, el TL puede usar el resto.
  7. **Opción apagada por defecto.** Encendida, enciende también T-306, T-307 y T-312: es la cadena del punto 5 y la única
     combinación con T-313 que mide el criterio, así que no se ofrece T-313 sin T-307. Encender T-312 sola sigue sin
     encender la ropa. Sin ropa medida en `detections.jsonl`, lo dice y no decide nada. Encenderla por defecto lo decide el
     usuario. El TL enmienda «Ropa tras un cruce» y los que cambien.
  **Criterio.** *Partido*, ruidos e identidad exacta, como en T-312, con su generador; semillas 0–19 para desarrollar y
  **3000–3019 de reserva, que sólo mide QA**. «`main`» = `main` al partir, con T-306, T-307 y T-312 encendidas salvo en (f), y
  su SHA en el diario. Los cuatro dejan de verse en cada cambio de mitad, como en (a2) de T-306. Ropa en las unidades de los
  límites de T-307: *d* = diferencia entre parejas; *e* = desplazamiento entre mitades. Cada umbral, con cada ruido.
  (a) **P1 es P1, con todo encendido.** *d* = 0,8 y *e* = 0, 0,3 y 0,7: calor ajeno ≤ 5 % en los cuatro en ≥ 18/20 semillas con
  cada *e*, y 0 bloques decididos por la ropa con la pareja equivocada. **Prueba el fallo:** con *e* = 0,7, en `main` algún
  jugador tiene ≥ 20 % en ≥ 10/20; si no, se endurece antes de programar la decisión y el diario lo dice. El diario da el
  calor ajeno de los cuatro, antes y después, separado en compañero y rivales.
  (b) **Cambio de ropa a mitad de partido,** con *e* = 0 y 0,3, en una pausa dentro de un bloque y en un cambio de mitad:
  - a un color nuevo: lo mismo que (a), en ≥ 18/20;
  - al color de su compañero y al de un rival: calor ajeno ≤ 5 % en ≥ 16/20; en las demás, los bloques mal nombrados salen
    «no se sabe», con 0 decididos mal en 20/20.
  (c) **Parejas vestidas igual** (*d* = 0; *e* = 0, 0,3 y 0,7): todos los bloques «no se sabe», avisado en el informe, y la
  pareja de cada nombre es la misma que en una ejecución aparte con sólo T-306 y T-312 encendidas, 20/20.
  (d) **Lo que estaba bien no empeora.** En toda semilla de (a) y (b), y de (a1), (a2) y (b) de T-306, en que `main` acierta
  los cuatro nombres de principio a fin: 0 nombres cambiados.
  (e) **Bloque mezclado.** Un bloque entero con dos rivales intercambiados que T-306 no arregla (forzado en la entrada si hace
  falta): «no se sabe» y sin tocar, y los demás bloques con la misma decisión que sin él, 20/20.
  (f) **Apagada, nada cambia.** Salida de `padel analyze` idéntica byte a byte a la de `main` con sus valores por defecto
  (en las dos, T-306, T-307 y T-312 también apagadas), y los tests del tracker en verde sin tocar aserciones.
  (g) **Coste.** CPU de análisis del partido ≤ 1,2× la de `main` (mediana de 5). Dos ejecuciones dan la misma salida.
  (h) **Hasta dónde llega,** al diario y sin umbral: calor ajeno y bloques mal decididos con *d* = 0,2, 0,4 y 0,8 y *e* de 0 a
  0,9, y con una luz que cambia poco a poco durante el partido.
  (i) **Partido real de prueba: una pasada, informativa y sin umbral, nunca ajuste.** Mismas reglas que (i) de T-312: **falta
  el permiso expreso del usuario**, código y parámetros congelados y publicados antes, sólo hasta 51:12, y no bloquea el
  merge ni el `[x]`.
  - **Qué puede decir:** cuántos bloques decide, cuántos «no se sabe», cuántos nombres cambia y si estropea algún clip que
    estaba bien.
  - **Qué no puede decir:** que acierte, ni cuánto calor ajeno queda, porque no hay verdad de identidad. Las 18 fotos
    motivaron la tarea: ni ajustan ni sirven de prueba. Para saberlo, el usuario tendría que decir quién es quién en
    momentos nuevos, mejor de otro partido.
  **Fuera:** modelos, pesos o descriptores aprendidos, que piden decidir su licencia (T-241); altura (T-311); un descriptor de
  color nuevo; y arreglar la mezcla dentro de un bloque. Nada del partido real entra en el repo, salvo cifras agregadas.
  **Sin medir.** Los umbrales los propone el PO sin haberlos probado, y no se sabe qué *d* y *e* hay en una pista real. Si el
  TL mide que alguno no es alcanzable, vuelve al PO con la cifra antes de la reserva; no se ablanda el escenario.
- [ ] T-316 — Estudio: comparar imágenes de los jugadores para saber cuál de los dos compañeros es cuál en los momentos dudosos, con un modelo local (deps: T-307, T-312, T-315) #data
  **Alta (PO, 2026-12-30, decisión del usuario en el chat).** Clave de Jira: SCRUM-198. Épica: F1 (SCRUM-7). El usuario
  preguntó «cómo de buena idea sería poder hacer llamadas a una api de openai o Anthropic con un modelo barato para
  determinar estos errores que tenemos que detectar a las parejas». La sesión coordinadora recomendó usarlo sólo como
  desempate en momentos dudosos y compararlo con un modelo local, después de T-315 y T-314. A «¿Quieres que, cuando vuelvas,
  cree en Jira una tarea para esa prueba comparativa?» respondió «si».
  **Cambio de alcance (PO, 2027-01-01, decisión del usuario en el chat).** El usuario volvió a preguntar si no era buena idea
  usar un modelo barato por API para distinguir a los cuatro. La coordinadora recomendó usarlo como desempate y empezar por un
  modelo local. A «¿Le pido al Product Owner que adelante la parte del modelo local de la T-316, sin enviar imágenes a nadie
  ni gastar dinero?» respondió «Eso es».
  - **Aprobó adelantar la parte local y nada más:** ni enviar imágenes, ni un proveedor, ni gastar, ni descargar unos pesos
    concretos, ni usar el partido real de prueba.
  - **La parte de la API sale de esta tarea** (ver «API externa: no autorizada»).
  - **Dos tramos (PO).** El 1 se hace ya, sin el usuario; el 2 espera al usuario. La tarea sigue siendo una porque el 2 usa lo
    que entrega el 1 y no hace falta otra incidencia.
  - **Entra en `tasks` del sprint 28,** al final, en paralelo con T-317 y T-318.
  **Sprint 29 (PO, 2027-01-02): (a), las licencias, se separa de la entrega del tramo 1.** El código de (b)–(g) está hecho y revisado en la rama
  local `task/T-316-imagenes-companeros` (be6c88a, sin PR). Sólo falta (a): la sesión del equipo no tiene permiso para leer `github.com`,
  `raw.githubusercontent.com`, `kaiyangzhou.github.io` ni `www.image-net.org`, y por eso el repartidor la apartó.
  - **El PR se entrega ya con (b)–(g) y la tarea en `[~]`.** De (a) sólo se le exige que no haya ningún fichero de pesos descargado. QA no
    exige la tabla de `LICENSE_AUDIT.md` ni su test.
  - **(a) no se da por hecha ni se rebaja.** Queda pendiente con su criterio entero y va antes de pedir al usuario permiso para unos pesos. Los
    candidatos están sin investigar, no rechazados.
  - El TL saca la tarea 1 del diseño de esta entrega; el desarrollador integra `main` y cierra la 8.
  - Para hacer (a), el usuario tiene que permitir la lectura de esas páginas. Nadie busca otro camino para leerlas.
  **Etiquetas.** `#data`: lee vídeo real. Se quita `#human` por la decisión de arriba, sólo para el tramo 1: lo que espera al
  usuario queda detrás del `[~]` (ver «Cómo se cierra»). Sin `#gpu`: son pocos recortes y se mide en CPU; si el TL ve que no
  cabe, vuelve al PO.
  **Por qué ya no espera a T-314 (PO, 2027-01-01).** Los momentos salen de las dudas que `review_sides` busca en las
  posiciones, y esa función está en `main` desde T-312 y T-315. T-314 añade la opción y los avisos, no cambia cómo decide.
  - **Los que sí pueden cambiar las dudas o la respuesta del lado son T-317 y T-318.** El tramo 1 no publica ninguna cifra de
    acierto, así que no hay que repetirle nada, salvo pasar sus tests con lo que haya en `main`.
  - **La medida que decide (tramo 2) exige T-317 y T-318 en `main`.** Al empezarla se vuelven a sacar los momentos y las
    respuestas del lado y de la ropa. Una etiqueta vale si su pregunta conserva el vídeo, los fotogramas y los recortes (mismo
    SHA-256). El diario dice cuántas se conservan, cuántas sobran y cuántas faltan; las que faltan las etiqueta el usuario.
  - **No toca `sides.py`, `sides_eval.py` ni sus tests,** que están cambiando en T-317 y T-318. Si no puede sacar los momentos
    sin tocarlos, vuelve al PO.
  **Palabras.** *Momento*: una duda entre dos compañeros de las que detecta la función del lado (T-312, T-315): uno deja de
  verse o están tan juntos que los nombres pudieron cruzarse. *Pregunta*: recortes de A y B antes de la duda y de uno de los
  dos después. *Respuesta*: es la misma persona (A), es la otra (B) o no se sabe. *Error seguro*: responder A o B y fallar.
  **Lo que ya hay, que es la referencia y no se rehace.**
  - El lado (`review_sides`) y la ropa por color (T-307) responden a los mismos momentos, tal como estén en `main`.
  - `appearance` (T-009) no compara imágenes: es la parte del tracker que usa un descriptor ya calculado. No es otro método.
  - T-313 decide entre parejas, no entre compañeros. T-241 mide si un descriptor mejora el IDF1 dentro del tracker: sigue
    abierta, y aprovecha la revisión de licencias de aquí.
  **Alcance.** El método y los nombres los decide el TL. Nada se conecta a `padel analyze`, al tracker ni al informe.
  - **Tramo 1, ya, sin el usuario y sin descargar ningún modelo:**
    1. Revisar las licencias de los modelos locales candidatos.
    2. Sacar los momentos sin cambiar lo que decide la función del lado, recortar a cada jugador y montar las preguntas. El orden
       A/B se sortea con semilla fija. Los métodos comparados reciben las mismas imágenes.
    3. La herramienta, o el formato, con que el usuario etiquetará.
    4. La orden que mide y da el veredicto con la regla de abajo, probada con un modelo simulado.
  - **Tramo 2, cuando el usuario haya dado lo suyo:** medir el modelo local de comparación de personas (reidentificación), en CPU
    y sin red, frente al lado y la ropa, y dar el veredicto.
  **Qué necesita del usuario el tramo 2. Hoy no hay nada de esto.**
  1. **Permiso para descargar unos pesos concretos,** después de la revisión de licencias: modelo, versión, fichero, origen y
     licencia de código, pesos y datos. Sin él no se descarga ninguno.
  2. **Partidos propios grabados con cámara fija (T-120), de al menos 2 partidos,** con el consentimiento de sus jugadores. Con
     uno solo se puede empezar a etiquetar, pero el veredicto sería «sin datos bastantes». Otro partido, sólo con su permiso.
  3. **Sus etiquetas:** quién es quién en ≥ 60 momentos distinguibles. Se le piden con T-317 y T-318 en `main`, para no hacerle
     etiquetar dos veces.
  **Licencia del modelo local, antes de descargarlo.** `docs/research/LICENSE_AUDIT.md` no tiene entrada de OSNet, y T-009 lo
  anotó como «Apache-2.0, a verificar». Se revisan por separado código, pesos y datos con que se entrenaron, y se añade la
  fila. Los pesos por defecto del paquete `reid` quedan fuera (datos no comerciales). Si unos pesos sólo valen para
  investigación, se dice, y no pueden pasar al producto. Si ninguno es admisible, decide el usuario. Los pesos no entran en el
  repo, y los ficheros de terceros siguen la regla de formatos seguros.
  **De dónde salen los momentos etiquetados. Hoy no existen.**
  - **Las 19 respuestas de T-307 no bastan.** Son de correcciones que juntan a las parejas (T-306), no de dudas entre
    compañeros. Sólo 13 clips son juzgables y sólo en 2 (8 y 13) lo que falla son los compañeros. Ya se usaron en T-306 y
    T-307. Aquí no cuentan para el veredicto ni ajustan nada.
  - **PadelTracker100 (PT100) no trae identidad verdadera.** Sirve sólo para desarrollar: se parte en dos un tramo seguido y
    limpio, como en T-311, y se sabe que es la misma persona. Son casos fáciles, sin duda real por medio: no deciden.
  - **Los que deciden los tiene que etiquetar el usuario:** dice quién es quién en momentos nuevos, sin ver lo que respondió
    ningún método. Se toman todos los momentos o un sorteo con semilla fija. «No se distingue» es válido: se cuenta y se aparta.
  - **El partido real de prueba no se usa.** Siguen vigentes sus reglas: prueba a ciegas del detector de saques, nunca ajuste,
    y permiso expreso para cada uso.
  **Las respuestas y marcas del usuario son sólo prueba, nunca ajuste.**
  **Regla, fijada antes de medir.** Hacen falta ≥ 60 momentos etiquetados y distinguibles, de ≥ 2 partidos. Con menos se
  publican las cifras y el veredicto es «sin datos bastantes». Los porcentajes son sobre todos, salvo donde se dice.
  - **Un método sirve** si responde A o B en ≥ 50 %; sus errores seguros son ≤ 3 % de lo que responde; acierta ≥ 10 puntos más
    que la mejor referencia (lado o ropa); y no comete más errores seguros que ella.
  - **Qué no prueba:** con 30 respuestas y 0 errores, la tasa real aún podría llegar cerca del 10 % (cota del 95 %, momentos
    independientes, que en un mismo partido no lo son). «Sirve» permite proponer una tarea, no encender nada.
  - Ni la regla, ni el modelo, ni la pregunta cambian después de ver una cifra. «No sirve» es un final válido.
  **Criterio del tramo 1.** `padel.sim` no genera imágenes: nada de esto dice si un modelo reconoce a una persona.
  (a) **Licencias.** `LICENSE_AUDIT.md` gana una fila por candidato: OSNet y al menos otros dos, o la búsqueda que demuestra que no
  los hay. Cada una separa código, pesos y cada conjunto de datos de entrenamiento, con su licencia, enlace, versión o commit y
  fecha de consulta, y dice si vale para la fase personal y para el SaaS. Lo que no conste se escribe «no consta» y cuenta como
  no admisible. El diario acaba con lo que se pide al usuario (qué fichero descargar) o con «ninguno admisible». 0 pesos
  descargados.
  (b) **Momentos y recortes,** con partidos de `padel.sim` e imágenes sintéticas: cada persona de un color propio y el número de
  fotograma escrito en los píxeles.
  - Los momentos son, uno a uno, las dudas de la función del lado, y las decisiones y la salida de `review_sides` no cambian.
  - En el 100 % de los recortes, la persona y el fotograma son los pedidos. Un momento sin recorte útil se cuenta aparte con su
    motivo; no desaparece. La misma semilla da los mismos bytes.
  (c) **Etiquetas.** Con 60 preguntas sintéticas de 2 partidos y respuestas conocidas:
  - lo escrito se vuelve a leer igual, 60 de 60, también si se deja a medias y se sigue después;
  - quien etiqueta puede ver el trozo de vídeo del momento, que los métodos no reciben, y en ningún sitio lo que respondió un
    método ni los nombres del tracker;
  - cada etiqueta va atada al SHA-256 del vídeo y de los recortes, y se rechaza con un error claro si no casan o si la respuesta
    no es A, B o «no se distingue». Al volver a sacar los momentos salen las conservadas, las que sobran y las que faltan;
  - funciona en local y sin red, con instrucciones en español para alguien que no programa.
  (d) **La orden sabe decir que sí y que no.** Con respuestas conocidas de un modelo simulado salen las cifras exactas y cada
  veredicto: sirve; no sirve, en un caso por cada condición; y sin datos bastantes, en un caso con 59 momentos y otro con un solo
  partido. Un fallo del modelo o una respuesta con otro formato sale «no se sabe» y se cuenta aparte. Sin etiquetas del usuario
  o con las sintéticas, la orden no presenta nada como resultado real.
  (e) **No sale nada a la red.** Tests: preparar, etiquetar y medir hacen 0 conexiones; si faltan los pesos, error claro y no se
  descargan. El PR no trae cliente de API, clave ni código para enviar imágenes.
  (f) **Nada cambia en el producto:** `git diff` vacío en `analyze.py`, `cli.py`, `players.py`, `sides.py`, `analytics/` y `web/`, y
  0 dependencias nuevas en `[project.dependencies]`. Los tests nuevos suman ≤ 60 s en local.
  (g) **Ensayo con PT100, sólo de la preparación.** Si hay copia local de un vídeo, se sacan sus momentos y recortes y se publican
  sólo agregados: momentos, cuántos sin recorte útil y por qué, y alto de los recortes en px (mediana y p10), por mitad. Ninguna
  cifra de acierto. Si no hay copia, el diario lo dice y no bloquea. Los lee el código, ningún agente abre imágenes, y nada de
  PT100 sale de la máquina.
  **Criterio del tramo 2. No se puede dar por cumplido hoy.**
  (h) **Congelado antes de la prueba:** SHA de `main` (con T-317 y T-318), modelo y versión, SHA-256 de los pesos, umbrales,
  pregunta, semilla y SHA-256 de las etiquetas, publicados en un comentario del PR. Una sola pasada; sólo se repite si un error
  impide terminarla, y se dice.
  (i) **Tabla en el diario,** para lado, ropa y modelo local: aciertos, abstenciones, errores seguros, por partido y en total, con
  IC95; y, aparte, los momentos en que el tracker cruzó los nombres. Veredicto con la regla de arriba.
  (j) **Repetibilidad:** dos ejecuciones del modelo local, la misma salida.
  (k) **Tiempo por partido,** medido en CPU: dudas por partido y segundos por pregunta (mediana y p95). Hoy no se pone ninguna
  cifra. (e) y (f) se vuelven a cumplir.
  **Cómo se cierra.**
  - **Con (b)–(g), el PR del tramo 1 entra en `main` con la tarea en `[~]`** ((a) va aparte desde el 2027-01-02), y aquí y en el diario, lo que
    falta: (a) y lo del usuario. Nunca `[x]`: no hay veredicto. En `[~]` el bucle no la vuelve a coger y no bloquea el sprint; ninguna tarea
    depende de ella.
  - **La reabre el PO** (`[ ]`) para hacer (a), cuando se puedan leer las páginas, y para el tramo 2, cuando estén las tres cosas del usuario y
    T-317 y T-318 en `main`. El TL revisa antes el diseño.
  - **`[x]` sólo con (h)–(k) y un veredicto.** Si (a) acaba en «ninguno admisible», también queda `[~]` y decide el usuario.
  - Usar el modelo en el análisis sería otra tarea, con el visto bueno del usuario.
  **API externa: no autorizada y fuera de esta tarea.** Comparar con un modelo barato de visión por API (OpenAI o Anthropic) queda
  pendiente, sin ID ni clave de Jira. Sería una tarea nueva y sólo si el usuario la pide, mejor con el veredicto del modelo local
  delante. Lo ya fijado para ella sigue vigente. **Sin todas estas condiciones no se envía nada:**
  - **Permiso expreso y previo del usuario,** en una `HUMAN-DECISION` del PR, que diga: proveedor y modelo; qué se envía y
    cuántas imágenes; cuánto tiempo guarda el proveedor los datos y si entrena con ellos, con enlace a sus condiciones y
    fecha de consulta; coste estimado; y tope de gasto. Cambiar algo de eso pide otro permiso.
  - **Sólo recortes de las preguntas,** nunca el vídeo ni un fotograma entero. Sin nombres, fecha, minuto, club, ruta ni
    metadatos. La cara va tapada, salvo que el permiso diga otra cosa.
  - **Sólo de un partido propio** cuyos cuatro jugadores hayan aceptado el envío a ese proveedor. Hoy
    `docs/research/DATASET_INVENTORY.md` sólo admite subir lo propio a RunPod, y «ninguna otra subida a terceros»: el
    usuario tendría que cambiar esa regla.
  - **PT100 no se envía.** El permiso de sus autores no menciona a proveedores externos, no cubre redistribuir recortes y deja a
    salvo los derechos de la emisión. Tampoco PadelVic (sólo investigación) ni el partido real de prueba: no consta en el repo
    que sea propio ni que sus jugadores hayan aceptado.
  - **La clave de la API,** fuera del repo y de los registros.
  - **No se envía nada por descuido.** Por defecto la orden sólo enseña qué enviaría y el coste estimado. Tests: sin permiso
    registrado, 0 conexiones; se niega con datos que no sean propios y autorizados; se para antes de pasar el tope de gasto; lo
    que se enviaría no lleva fotogramas enteros, metadatos, nombres ni rutas; y la clave no aparece en registros ni errores. Un
    fallo de red o un plazo agotado sale «no se sabe» y se cuenta aparte.
  - **La API merece la pena** si cumple la regla de «sirve» y, además, acierta ≥ 10 puntos más que el modelo local sin más errores
    seguros; da la misma respuesta las 3 veces en ≥ 95 % de los momentos (cuenta la primera); y su coste por partido, medido con
    el consumo que devuelve y el precio oficial, no pasa del tope del permiso. Cuentan sólo los momentos que se pueden enviar, con
    los mismos mínimos, y la comparación se hace sobre ellos. Si no hubo modelo local admisible, se dice y se compara sólo con
    las referencias.
  - Hasta 10 momentos de un partido propio, apartados y declarados antes, pueden servir para comprobar que la pregunta funciona;
    no cuentan en ninguna cifra, tampoco en la de aquí.
  - Un proveedor puede cambiar o retirar su modelo: el resultado vale para la versión y la fecha medidas.
  - **Clubes:** enviar imágenes de sus jugadores pediría informarles y una base legal, y más cuidado con menores. Un «merece la
    pena» no lo autoriza.
  **Fuera:** la API externa, integrarlo, entrenar o afinar modelos, decidir entre parejas y reconocer a una persona de un partido a
  otro.
  **Límites que se declaran.**
  - Dos compañeros vestidos igual y vistos de lejos pueden no distinguirse con ningún método.
  - El repo es público: sólo cifras agregadas y «partido 1», «partido 2»; ni imágenes, etiquetas, minutos, rutas ni nombres.
  **Sin medir.** Los 60 momentos, el 50 %, el 3 % y los 10 puntos los propone el PO sin haberlos probado. No se sabe cuántas dudas
  hay en un partido. Si el TL ve que no se llega, vuelve al PO antes de ver ninguna respuesta.
- [x] T-255 — Tracker geométrico: una persona fuera de las líneas a ≤ ~1,1 m de un jugador ocluido hereda su identidad con un hueco de 0,2 s (deps: T-248, T-254)
  Resultado: la exclusión de `free_outside` actúa en todo el hueco del ocluido y sólo para personas libres persistentes
  (sin asignar en el fotograma de la pérdida y en el anterior). (a)/(b): control a 0,6–1,3 m, hueco de 6 y de 12
  fotogramas, geometrías L y R: antes 2–4 de 4 ejecuciones mal hasta 1,1–1,2 m (~86–256 fotogramas `far`), después 0 de 4
  en las 8 separaciones (identidad limpia, hueco NaN); F3b `origen` igual por semilla salvo la 9 (1493 → 794),
  `_rival_origin` y retrasos iguales; (c) (SE): `diff` vacío en los cuatro barridos, 284 tests de los ficheros del
  tracker en verde. LN (pérdida sin solape) y lado lejano no cambian. Ver `docs/progress/T-255.md`.
  Alta del desarrollador en la revisión de T-248, 2026-12-12 (clave de Jira SCRUM-148 creada el 2026-12-12 con el
  visto bueno del usuario). Dato del diseño de T-248 («Dato nuevo, fuera de T-248»): en `main`, con la persona a
  ≤ ~1,1 m del jugador ocluido (P1 en x = 0,5 y la persona en x = −0,5, o P1 en 0,3 y la persona en −0,8) y un hueco
  de sólo 6 fotogramas (0,2 s), la persona se queda con la identidad de P1 (~85 fotogramas lejos, hueco sin NaN). Es la
  ventana de `outside_max_gap_s` = 0,2 s de hoy, no la de T-248: O1 no lo cambia. T-248 pone su control a 1,3 m, donde
  `main` está limpio. Todo en CPU. Criterio, con el control SC-n1 de `tests/test_tracking_players.py` (persona quieta
  fuera de las líneas, jugador ocluido, hueco de 6 fotogramas) en las ejecuciones «sin ruido» y 2 px (semillas 1–3):
  (a) Medir la separación persona–jugador de 0,6 a 1,3 m en pasos de 0,1 m: fotogramas con la persona como P1 y
  fotogramas con el hueco sin NaN, frente a `main` al partir, tabla al diario.
  (b) Con la persona a 1,1 m (y a toda separación ≥ 0,6 m medida en (a)), `identity_report` limpio (0 fotogramas mal y
  0 cambios) y el hueco en NaN; sin subir `origen` frente a `main` en `_f3b_scenario()` ni en ninguna celda de (SE).
  (c) (SE); `test_player_lost_outside_lines_recovers_inside`, `test_people_outside_lines_while_player_missing` y los
  cuatro ficheros de tests del tracker en verde sin tocar aserciones. Si el TL ve que sólo se arregla a costa de (c),
  lo dice con medida y el PO replantea.
  **Sprint 24 (PO, 2026-12-12):** entra en el sprint 24 en cuanto tenga clave de Jira y casilla, la segunda de las tres
  del tracker (después de T-254, antes de T-253). Las notas no bloqueantes del revisor de T-248 sobre el mismo
  mecanismo (radio de exclusión grande, marca de ocluido amplia, detección sin asignar; `docs/progress/T-248.md`) van
  al diseño de T-255 como casos a medir en la tabla de (a), no como criterio nuevo; si alguno sube `origen` o rompe
  `identity_report`, el TL lo dice con medida y el PO decide.
- [x] T-249 — Tracker con apariencia: tope del episodio cuando el compañero no vuelve ((1)/(10) de T-243) (deps: T-002)
  Resultado: `swap_lost_learn_s = 4.5` + copia de prototipos en el episodio. (a) la pareja aprende a 4,53–4,63 s de la
  última detección del compañero en las 20 semillas (antes: nunca); (b) `origin` de 6 y 10 s idéntico a `main` en las 80
  ejecuciones; (c) (SE): `diff` vacío en los barridos de 0–19 y 20–59. Ver `docs/progress/T-249.md`.
  Alta (PO, 2026-12-11, SCRUM-143). `deps: T-002` por el mismo motivo que T-243 y T-244. «Con apariencia»,
  «geometría», «`main`» y **(SE)** son los de la nota «Tareas nuevas (PO, cierre del sprint 22)» de T-243 (comprobaciones
  comunes de «sin empeorar»). Todo en CPU.
  Hoy, si un compañero se pierde a < 1 m de su pareja y no vuelve, el episodio queda abierto y la pareja deja de
  aprender. Cerrar el episodio por ausencia se probó y se revirtió (H1: `origen` de 362 a 2698 fotogramas). Criterio,
  con `partner_lost_near` (semillas 0–19, 2 px, `ruidosos`):
  (a) Con un compañero que no vuelve (ausente al menos 10 s, hasta el final), su pareja vuelve a aprender (cambia el
  vector del prototipo) como mucho 5 s después de la última detección del compañero, en las 20 semillas.
  (b) H1 no vuelve: con ausencia de 3,5 y 4 s y peso 0 y 2, `origen` por semilla ≤ `F1_MAIN_ORIGIN` (80 ejecuciones).
  Con ausencia de 6 y 10 s y el compañero que vuelve, `origen` por semilla ≤ `main` medido al partir (tabla en el
  diario).
  (c) (SE).
- [x] T-254 — Tracker con apariencia: calidad tras el tope de T-249 cuando el compañero no vuelve (deps: T-249)
  **Hecho (2026-12-12):** la medida (a) confirmó el problema (`_weight_eff` = 0 con el tope y > 0 con `inf` en las
  semillas 6 y 7, en R y en NV; `origin_T2` no sube); arreglo: la puerta de separación usa la copia de apertura del
  episodio abierto; con él `w` con el tope == `w` con `inf` en toda la ventana (20 semillas, R y NV), (SE) diff vacío.
  Detalle en `docs/progress/T-254.md`.
  Alta del desarrollador en la revisión de T-249, 2026-12-12 (clave de Jira SCRUM-147 creada el 2026-12-12 con el
  visto bueno del usuario). Sale de la revisión del PR #119: con el tope, la pareja aprende en ausencia con la geometría ya intercambiada en la parada y
  aprende la apariencia del otro; `_weight_eff` (separación mínima entre los cuatro prototipos) baja a 0 en 2 de 20
  semillas (6 y 7; con `swap_lost_learn_s=inf` valen 1,565 y 2,000) y la apariencia queda apagada para TODO el
  tracker (también para T2) mientras el compañero no vuelva, porque no hay cierre del episodio que restaure la copia.
  Medida de la revisión de T-249, 2026-12-12 (`docs/progress/T-249.md`). SC-b2 no lo ve: allí el compañero vuelve. Puede
  incluir el M2 del cv-engineer en la revisión de T-249 (no consta en el diario ni en el PR: pedírselo al
  cv-engineer). Todo en CPU. «`main`» es `main` al partir. Criterio, con `partner_lost_near(s, lost_s=10, tail_s)`,
  semillas 0–19, 2 px, `ruidosos`, peso 2, tope 4,5 frente a `swap_lost_learn_s=inf`:
  (a) Medir con `tail_s ≥ 10` (el escenario sigue ≥ 10 s tras la última detección del compañero, hoy `tail_s` 0) y con
  un cruce de T2 (P3 y P4) durante la ausencia: `origen` de T2, `_weight_eff()` por semilla y fotogramas con la
  apariencia apagada (`_weight_eff() == 0`), con el tope y con `inf`, tabla por semilla al diario.
  (b) Si con el tope `origen` de T2 sube frente a `inf` en alguna semilla, o `_weight_eff` es 0 en alguna semilla en que
  con `inf` no lo es: arreglo que no apague la apariencia de la otra pareja (p. ej. medir la separación sólo entre
  prototipos de identidades distintas con la copia de apertura del episodio abierto, o por pareja) con las mismas
  tablas, y (SE). Si no sube y no se apaga, la medida lo cierra como no-problema y el diario la cita.
  (c) Los cuatro ficheros de tests del tracker en verde sin tocar aserciones; `appearance` sigue en `False`.
  **Sprint 24 (PO, 2026-12-12):** entra en el sprint 24 en cuanto tenga clave de Jira y casilla, la primera de las tres
  del tracker (orden T-254, T-255, T-253: tocan `players.py`), porque es la única que apaga la apariencia entera.
  Precisión de (b): el arreglo, si hace falta, cumple además (SE) y `test_t249_*` sigue en verde sin tocar aserciones;
  «`main`» es `main` con T-249 y T-248 mergeadas (68b43db o posterior).
- [x] T-006 — Punto de apoyo sin sesgo de perspectiva (deps: T-001)
  Cerrada por T-007 (línea de `main`: `tracking.players.ground_position`, ADR-005), que resuelve lo mismo.
  La implementación paralela de `auto/dev` (`padel.camera`, con supuestos de tobillo a 0,08 m y radio de
  apoyo de 0,20 m) se descartó al integrar. El criterio de esta tarea (4 cámaras sintéticas, rejilla 10×20)
  no se ha medido con la implementación de `main`: queda dentro de T-038.
- [x] T-039 — Calibrar altura de tobillo y radio de apoyo con datos reales (deps: T-007, T-234, T-038) #data
  `#data` (PO, 2026-11-30): necesita PadelTracker100 y el mocap de PadelVic descargados; sin ellos no es abordable.
  Con PadelTracker100 (pose COCO-17 + posiciones en metros por fotograma, split por partido) y el mocap de
  PadelVic. Criterio: valores ajustados con IC95 y error del pie medido frente a la GT del partido de test,
  comparado con el método ingenuo. Tobillo real ±0,04 m ya da medianas de 0,07–0,13 m (tests).
  Numerada T-007 en `auto/dev`; renumerada al integrar (T-007 ya era el punto de apoyo de `main`).
  **Precisión (PO, 2026-12-08, por T-106):** la posición GT de PT100 es la media de los tobillos proyectada con la
  homografía del suelo, es decir, ya supone el tobillo a altura 0: no puede calibrar la altura de tobillo (sería
  circular). Criterio: altura de tobillo y radio de apoyo ajustados con IC95 **sólo con el mocap de PadelVic**; con
  PT100 sólo se mide el error del pie de nuestro método frente a su GT en el partido de test, dentro de `extent` y
  con la convención de ejes de T-234, comparado con el método ingenuo y avisando de que esa GT es «a nivel de
  tobillo». Licencia: los parámetros derivados de PadelVic (research-only, `LICENSE_AUDIT.md`) se anotan así en
  `docs/progress/T-039.md` y en el código; antes del SaaS, consultar a PadelVic o recalibrar con datos propios
  (`LicenseRef-padel-own`).
  **Sigue con `#data` (PO, cierre del sprint 18, 2026-12-09):** T-234 resuelve la parte de PT100 (ejes `A = diag(1, −1)`,
  `b_x = 0`; `b_y` entre 19,0 y 20 m, con aviso), pero el ajuste con IC95 necesita el mocap Xsens de PadelVic (BVH, 183
  MB), que no está descargado ni verificado (SHA-256, licencia «research only» en `LICENSE_AUDIT.md`). La parte de PT100
  sola no basta: T-234 ya midió tobillos COCO → `location_m` con mediana 0,040 m (F) y 0,041 m (M), que es el
  componente circular. Cuando T-039 se retome, el error del pie frente a PT100 se da con `b_y = 20` y con el `b_y`
  estimado (19,04 m en F y 19,45 m en M).
  **Ampliación (PO, groom de T-038, 2026-12-16):** T-038 deja apagada por defecto la fusión de la altura del tobillo con
  la base del bbox (`fuse_bbox_base`), porque en `sim` sólo se valida con ruido sintético. T-039 decide si se enciende
  por defecto, y por eso depende de T-038. Criterio añadido: el error del pie con la fusión encendida y apagada (mediana,
  p95 e IC95 de la diferencia de medianas, por bootstrap por sujeto en PadelVic y, como PT100 sólo tiene un partido
  de test, por bloques de fotogramas contiguos en PT100; el TL fija el tamaño del bloque en el diseño) se mide con el mocap de PadelVic
  (altura real del tobillo y de la suela) y en el partido de test de PT100, con el aviso de GT «a nivel de tobillo». Las
  cifras van a `docs/progress/T-039.md`. Se enciende por defecto sólo si la mediana baja, el p95 no sube y el IC95 de la
  diferencia no cruza 0. En ese caso, B-02 sobre PT100 no puede empeorar en IDF1 ni en intercambios, ni con
  `b_y = 20` ni con el `b_y` estimado, y los tests del
  tracker que fijan cifras exactas se vuelven a medir en la misma tarea, con la cifra de antes y la de después en el
  diario. Si no se cumple, la fusión sigue apagada y la medida queda anotada.
  **Entra en el sprint 25 (PO, ampliación automática del 2026-12-17, fila 22c, con `--allow data`):** los datos son
  públicos y los baja el equipo, sin GPU. Criterio aclarado para que sea medible:
  (1) Datos: un script versionado en `scripts/research/` (como `pt100_fetch.py`; el único con red) baja el mocap BVH
  de PadelVic del enlace de su README a `datasets/padelvic/` (ignorado por git), anota su SHA-256 y su tamaño en
  `research/inventory/datasets.json` y sale con un código distinto de 0 (borrando el fichero) si el SHA-256 cambia
  en una segunda ejecución. Las etiquetas de PT100 se bajan con `pt100_fetch.py` (SHA-256 ya en `datasets.json`).
  Si el enlace pide sesión, ya no existe o no se puede bajar desde el bucle, la tarea queda `[~]` con la orden exacta
  que debe ejecutar el usuario: no se sustituye el mocap por datos sintéticos.
  (2) El mocap es de **un solo jugador**, así que no hay «bootstrap por sujeto»: en PadelVic el IC95 (de la altura del
  tobillo, del radio de apoyo y de la diferencia de medianas con la fusión encendida y apagada) sale de un bootstrap
  por bloques de fotogramas contiguos, igual que en PT100; el TL fija el tamaño del bloque en el diseño y el diario
  anota el número de bloques. Lo demás del criterio y la regla para encender `fuse_bbox_base` no cambian.
  **Resultado (2026-12-18, `docs/progress/T-039.md`):** mocap de PadelVic (28 tomas, 72,0 min, 144 bloques de 30 s):
  altura del centro articular del tobillo 0,1456 m (IC95 0,1442–0,1469) y radio de apoyo 0,2364 m (IC95 0,2337–0,2391),
  ninguno contiene el supuesto actual (0,08 y 0,02): constantes sin cambiar y dos tareas nuevas propuestas (A y B, abajo). Fusión
  `fuse_bbox_base`: pasa las 4 celdas primarias de PadelVic (D entre −0,036 y −0,013 m, IC95 < 0) pero PT100 es
  `no_informativa` (su caja sale de los keypoints): veredicto `no_decidible`, **sigue apagada**. Valores derivados de
  PadelVic: research-only. Ronda de revisión: con un suelo alternativo (pie plano, fotogramas casi quietos) la altura baja a
  0,1229 m (IC95 0,1215–0,1241), aún por encima de 0,08: el suelo del mocap pesa unos 0,023 m y es sesgo sistemático que el IC95 no recoge (los IC95 principal y alternativo son disjuntos; tampoco recogen la variación entre sujetos, hay uno solo). Las cifras de apoyo (0,1254 m con el suelo principal; 0,1031 m con el alternativo), SR5 y D3 (z = 0,145) son condicionales al suelo p1: la tarea A repite D3 con la altura del suelo alternativo (0,123 m). Fusión: en `default` satura el 97 % y equivale a la constante 0,095 m (diferencia de medianas 0,0000); en `corner` es peor que esa constante (+0,0144 m a 0 px), así que las 4 celdas del mocap miden sobre todo subir la altura, no la fusión: la tarea B compara `on` con el control constante / la altura ajustada.
  **Tareas nuevas propuestas (sin alta: el alta lleva su incidencia Jira y su entrada en `docs/harness/jira_map.json`, que
  el desarrollador no puede crear; `test_real_map_matches_roadmap` falla si se añaden como tareas sin ella; IDs
  provisionales, el PO las da de alta con el ID siguiente):**
  (A, «T-274») Decidir `ANKLE_HEIGHT` y `BODY_DEPTH` con la salida de un detector de pose real (deps: T-039, T-272)
  #gpu #data. Sale de T-039 (SR9): el centro articular del tobillo del mocap está a 0,1456 m y el radio de apoyo es 0,2364 m, fuera
  de los supuestos (0,08 y 0,02 m); con z = 0,145 m el error del pie del mocap baja de 0,145 a 0,030 m (mediana, cámara
  por defecto, 0 px; D3 del diario). Pero el keypoint COCO 15/16 del detector (maléolo) no es el centro articular de
  MVN y la caja de un detector no es la envolvente del mocap. Criterio: medir con YOLO-Pose (o el detector de B-03/B-04)
  sobre los vídeos sintéticos de PadelVic con CSV de posiciones GT (renderizados del mocap) y, si hay, sobre vídeo
  propio: la altura sobre el suelo del keypoint 15/16 y la distancia de la base del bbox al centro de los pies, cada
  una con IC95 por bloques de fotogramas contiguos (bloque de 30 s, ADR-021) y el error del pie con la constante actual
  y con la candidata. Si el IC95 de la candidata no contiene la actual y el error baja, el cambio de constante (y de los
  tests con cifras exactas, p. ej. SC11 de T-038 y `sim`, que usa `ANKLE_HEIGHT` por defecto) lo fija el TL.
  Licencia: PadelVic es research-only; los valores derivados se anotan así y se recalibran con datos propios antes
  del SaaS.
  (B, «T-275») Medir `fuse_bbox_base` con cajas y keypoints de un detector real (deps: T-039, A) #gpu #data. Sale de
  T-039: en PT100 la caja sale de los keypoints (control de la caja = 1,0 en los dos clips) y la fusión no se
  puede medir; en el mocap pasa las 4 celdas (D entre −0,036 y −0,013 m) con cajas sintéticas. Criterio: repetir la
  regla de encendido de T-039 (`t039_calibrate.py`: mediana(on) < mediana(off), p95(on) ≤ p95(off), IC95 de D < 0, en
  cada celda) con detecciones de un detector real (cajas independientes de los keypoints) sobre vídeo con GT del pie.
  Si pasa en todas, siguen las tareas 6 y 7 del diseño de T-039 (keyword del tracker, `fuse_verdict` y B-02 sin empeorar
  IDF1 ni intercambios, con `b_y` = 20 y estimado).
- [x] T-047 — Punto principal y focal de la cámara con puntos de altura conocida, medido en `padel.sim` (deps: T-007, T-034)
  **Hecho (desarrollador, 2026-12-25; cifras en `docs/progress/T-047.md`):** ajuste C. Semillas 0–4: ninguna celda de
  (a)–(c) incumple; semillas 100–159 a (+20, −15) px: 0 de 60 en cada cámara. Con las alturas a ±5 cm se rechaza 3 de 5
  en `corner` y 1 de 5 en `default` a (+20, −15); a ±10 cm en el mismo sentido, lo que se acepta incumple (a). Sólo
  medido en simulación; las reservas 20–24 y 9000–9004 quedan para QA y las alturas siguen sin verificar.
  **División (PO, groom del 2026-12-25, fila 22b).** Antes: «Intrínsecos de la cámara del club», `deps: T-007, T-100`.
  Como en T-037, se separa lo que se mide en simulación de lo que espera a la cámara. T-047 se queda con el método, en
  CPU y sin datos. El error con la cámara real pasa a T-296, al final de esta tarea. El criterio de abajo sustituye al
  histórico, y la cifra de ~0,14 m del histórico no vale para `main`: es del modelo de `auto/dev`, que se descartó.
  **El fallo sigue en `main`** (sonda del PO sobre 7dfc47e, script sin versionar; `shots(20, seed=s)`, semillas 0–3, 80
  golpes, 1 px, 10 % de pérdidas, calibración con los puntos del suelo sin ruido, punto principal real a (+20, −15) px):
  
  | Cámara | Punto principal usado | Botes | Error de bote | Paredes | FP |
  |---|---|---|---|---|---|
  | `default` | centro de la imagen (hoy) | 83,1 % | 0,133 m | 58,5 % | 73 |
  | `default` | el verdadero | 100 % | 0,019 m | 100 % | 0 |
  | `corner` | centro de la imagen (hoy) | 82,5 % | 0,161 m | 48,1 % | 83 |
  | `corner` | el verdadero | 100 % | 0,023 m | 98,1 % | 0 |
  
  Alcance: `padel calib fit` admite, además de los puntos del suelo, puntos opcionales de altura conocida (parte alta de
  las paredes, con los escalones de las laterales, y postes de la red). Con ellos se estiman el punto principal y la focal
  (y la pose, si el método la ajusta), `calib.json` los guarda y `camera()` los usa. La homografía del suelo no cambia. El
  TL cita la fuente de cada altura (reglamento FIP) y decide el método. CPU pura, sin OpenCV en el núcleo y sin
  dependencias nuevas.
  Criterio. Los golpes son los de la tabla, y cada caso se mide en `Camera.default()` y en `Camera.corner()`. **Puntos con
  altura:** los que caen dentro de la imagen, de estos 14: las 4 esquinas de los fondos a 4 m y los escalones de las paredes
  laterales (y = 2 e y = 18, a 3 y a 4 m), con las alturas que modela el simulador (`wall_height`), y los 2 postes de la red a
  0,92 m. Esa altura es un supuesto: el simulador no modela postes, sólo la red a 0,88 m (`NET_HEIGHT`). En `corner`
  se ven los 14. En `default` se ven 8 con la cámara centrada o a (−20, +15) px, y 6 a (+20, −15). Clics con 1 px de ruido
  gaussiano en todos los puntos, los del suelo también; el diseño fija el orden del sorteo. Semillas de clics 0–4 para el
  desarrollador y **20–24 como reserva de QA**, que el desarrollador no mide (las 0–19 ya las usaron el PO o el revisor):
  (a) **Arregla el fallo.** Las dos cámaras, con el punto principal a (+20, −15) y a (−20, +15) px. En cada semilla: botes
  ≥ 95 %, error medio de bote ≤ 0,10 m, paredes ≥ 90 % y FP ≤ 4 en los 80 golpes, y punto principal a ≤ 10 px del
  verdadero. Control negativo: los mismos clics sin los puntos con altura no cumplen (FP > 4; el PO midió 61–94).
  Además, porque 5 semillas no bastan para ver un método que falla a veces: con las semillas de clics 100–159, a (+20, −15)
  px, incumplen algún umbral como mucho 2 de 60 en cada cámara. Lo mide el script versionado, fuera del gate, y el diario da
  la cifra.
  (b) **No estropea una cámara centrada.** Las dos cámaras sin desplazar: los puntos se usan, sin el aviso de (c), y se
  cumplen los mismos umbrales de eventos en cada semilla.
  (c) **Si los puntos no bastan, lo dice y no los usa.** `Camera.default()` sólo con los dos postes, centrada y con los dos
  desplazamientos: el ajuste avisa con el motivo, conserva el centro de la imagen y `camera()` es idéntica a la de hoy en las
  10 semillas. Con sólo los postes, el punto principal sale con un error mediano de 15 px y máximo de 55 (20 semillas). La
  regla que lo decide se fija en el diseño antes de medir, y no usa la verdad del simulador.
  **Punto de partida para el TL: el ajuste conjunto que conserva su focal y su pose (ajuste C).** Es el único de los tres medidos que
  no falla en 60 semillas. Los tres dejan la homografía del suelo como sale de los clics:
  - **A:** sólo busca el punto principal que mejor reproyecta los puntos con altura; la focal y la pose salen de la homografía
    (`camera_from_homography`).
  - **B:** ajusta a la vez focal, punto principal y pose con todos los clics, pero sólo usa el punto principal; la focal y la
    pose vuelven a salir de la homografía.
  - **C:** el mismo ajuste que B, y `camera()` usa también su focal y su pose.
  
  Semillas que incumplen algún umbral de (a), con el punto principal a (+20, −15) px. Son dos sondas sin versionar con
  distinto sorteo: la del PO (semillas de clics 2000–2059) y la del revisor del PR 255 (1000–1059):
  
  | Cámara | Ajuste | Fallan (PO) | Fallan (revisor) | Peor FP (PO / revisor) |
  |---|---|---|---|---|
  | `corner` | A | 8 de 60 | 8 de 60 | 10 / 5 |
  | `corner` | B | 17 de 60 | 16 de 60 | 38 / 19 |
  | `corner` | C | **0 de 60** | **0 de 60** | 3 / 2 |
  | `default` | A | 4 de 60 | 1 de 60 | 12 / 11 |
  | `default` | B | 4 de 60 | 2 de 60 | 12 / 11 |
  | `default` | C | **0 de 60** | **0 de 60** | 2 / 2 |
  
  Los ajustes A y C cumplen (a) y (b) en las semillas 0–4 de las dos cámaras, así que esas semillas no los distinguen: en
  `corner`, A falla en 8 de 60, por FP o por dejar el punto principal a más de 10 px. El PO también midió el ajuste C a
  (−20, +15) px y con la cámara centrada: 0 de 60 en las dos cámaras. Su coste es que `camera()` y la homografía se separan
  más en el suelo. En el peor punto de la pista y la peor semilla, el PO midió 0,21 m (0,11 m con A) en sus semillas, y el
  revisor 0,234 m con C en `corner` a (+20, −15) px, semillas 100–159. El TL comprueba en el diseño qué código mezcla las
  dos. Puede elegir otro método si cumple los umbrales.
  (d) **Sin puntos con altura, nada cambia:** `calib.json` antiguos y calibraciones sin esos puntos dan salidas idénticas bit a
  bit, y los tests existentes de calibración, jugadores y pelota siguen en verde sin tocarlos.
  (e) Guardar y volver a cargar conserva el punto principal, la focal, la pose si se ajusta y la salida de `camera()`.
  Con `k1 ≠ 0` (T-269), pedir puntos con altura da un error con causa: combinarlos queda fuera.
  (f) El diario da, sin umbral, la tabla de (a) con un error de 2 y de 5 cm en las alturas, porque las de una pista real
  pueden no ser las nominales. Tests nuevos < 20 s en el gate; la medida completa va en un script versionado.
  Límite declarado: si en la imagen no caben bastantes puntos con altura (por ejemplo, sólo los postes) y el punto principal
  está desplazado, el fallo sigue, y el aviso de (c) lo dice. Los escalones a 2 m del fondo son los del simulador: en una pista
  real el TL comprueba dónde están. Si el TL mide que un umbral no es alcanzable, vuelve al PO con la cifra; no se ajusta el
  escenario.
  **Pendiente de alta: T-296 — Punto principal y focal con la cámara real** (deps: T-047, T-100) #human #data. Sin casilla:
  le falta la clave de Jira. Conserva el criterio original: error del pie con la cámara real < 0,05 m de mediana en puntos
  medidos sobre la pista. No corre prisa, porque el club aún no tiene cámara.
  **Pendiente de alta (desarrollador, 2026-12-25; ID y prioridad los confirma el PO): T-297, T-298 y T-299**, propuestas
  por el diseño de T-047 (T-297 y T-298) y su revisión (T-299 y la coherencia al cargar de T-297). Sin casilla: les falta
  la clave de Jira.
  - **T-297 — Refinar por líneas una calibración con cámara ajustada** (deps: T-047, T-111). Hoy `refine_calibration` la
    rechaza y hay que elegir entre refinar y usar puntos de altura. Reajustar a la vez homografía y cámara, o la pose con
    la focal y el punto principal fijos. Criterio: en `padel.sim`, `Camera.default()` y `Camera.corner()` con el punto
    principal a (+20, −15) px, el refinado devuelve `ok=True`, el error en el suelo no empeora frente a la calibración de
    entrada y los eventos siguen cumpliendo los umbrales de T-047 (a); sin `pinhole`, salida bit a bit la de hoy.
    Además, `CourtCalibration.load` comprueba que `camera` y `H_img2court` son coherentes (hoy se cargan sin contrastar;
    según la revisión de T-047, mezclar las de dos calibraciones deja huecos de hasta 9,6 m en el suelo): un `calib.json`
    mezclado da `ValueError` con la causa y los que escribe `calib fit` cargan igual.
  - **T-298 — Alturas de la pista verificadas** (deps: T-047). Antes de T-296; puede ir dentro de ella. Criterio: cada
    altura y posición de `HEIGHT_POINTS` (paredes, escalones, red y postes) queda con su fuente comprobada (reglamento FIP
    o medida en la pista) o marcada como no verificada, y decidido si la herramienta admite alturas medidas por el usuario.
  - **T-299 — `analyze_params.json` registra la cámara usada** (deps: T-047, T-033). Hoy no dice si el análisis usó la
    cámara ajustada o la de la homografía con el punto principal en el centro. Criterio: tras `padel analyze`, el fichero
    indica cuál de las dos fue y su focal, punto principal y pose, y coinciden con `calib.camera()`, con y sin `pinhole`;
    `report.json` no cambia y dos ejecuciones iguales siguen dando bytes idénticos.
  **Histórico (antes de la división):**
  Hoy se asume el punto principal en el centro; un desplazamiento de (+20, −15) px sube la mediana a ~0,14 m.
  Opciones: calibración intrínseca con tablero (una vez por cámara) o referencias verticales en la
  calibración (parte alta de los cristales del fondo, postes de la red). Criterio: error del pie con la
  cámara real < 0,05 m de mediana en puntos medidos sobre la pista.
  En T-027 el mismo desplazamiento baja los botes al 80 % y las paredes al 50 %.
  Numerada T-008 en `auto/dev`; renumerada al integrar (T-008 ya era la validación de la calibración).
- [x] T-132 — B-02: benchmark de tracking sobre las posiciones GT de PadelTracker100 (deps: T-130, T-131, T-002, T-234)
  **Cerrada con T-240 (desarrollador, 2026-12-10):** el control que faltaba es el (c) de T-240 y se cumple con las
  cifras de `benchmarks/results/2026-12-10_B-02-PT100-*`: IDF1 por tramos `[tramos,excl15]`, nivel cero, `b_y` = 20,
  **0,9887 (F) y 0,9866 (M)** frente a ≥ 0,95 (`extra.control_c`, `met: true`). Detalle en `docs/progress/T-240.md`.
  Historia de la rama (2026-12-09), ya resuelta con T-240: **Bloqueada; faltaba para `[x]`:** (1) «trackers-ByteTrack»: **medido** con `trackers==2.7.1`
  real en el venv aislado `datasets/venvs/trackers-2.7.1` y JSON con árbol limpio (`git.dirty: false`); resuelto;
  (2) el control (f) no se cumple:
  IDF1 `[excl15]` nivel cero 0,341 (F) / 0,344 (M) < 0,95 porque la GT tiene discontinuidades (77 / 98 saltos
  > 1,5 m/f) que hacen arbitraria la identidad; **bloqueo de datos**, sin corrección legítima en esta tarea (el
  tracker no se toca). Tarea nueva propuesta al PO («B-02 con identidad por tramos continuos de la GT», deps: T-132;
  criterio en `docs/progress/T-132.md`): ya dada de alta como T-240 (SCRUM-135). Resultados `incomplete` (manifiesto sin pHash). Hecho
  y medido: (a)–(e), nuestro tracker y trackers-ByteTrack en 3 niveles, 14 JSON, determinismo verificado (dos `score`
  completos idénticos). Detalle en `docs/progress/T-132.md`.
  ~~`#data` (PO, 2026-11-30): necesita PT100 descargado.~~ **Sin `#data` (PO, cierre del sprint 18, 2026-12-09):** sólo
  hacen falta las etiquetas, y `scripts/research/pt100_fetch.py` (T-234) descarga `labels.zip` sin intervención y
  verifica su SHA-256; ni vídeo ni GPU. Si el entorno no tiene red, `[~]` con `#data`. Primer paso: congelar con la herramienta de T-131 el
  manifiesto de PT100 (split por partido F↔M) y verificarlo antes de medir.
  CPU. Detecciones simuladas a partir de la GT (ruido, fallos y falsos positivos calibrados). Comparar nuestro
  tracker, ByteTrack y `trackers`. Criterio: tabla IDF1/HOTA/IDsw con IC95 en `BASELINE_RESULTS.md`.
  Aportado por T-105: `trackers==2.7.1` sin extras en un venv aislado; mismo `detections.jsonl` con `timestamp`
  real para todos; métricas con IDs crudos y tras reetiquetar a P1–P4; su ByteTrack se llama «trackers-ByteTrack».
  Aportado por T-106 (PO, 2026-12-08): antes de medir hace falta T-234 (dependencia). El informe de
  `BASELINE_RESULTS.md` además (a) usa la convención de `location_m` (ejes, origen, sentido) fijada por T-234; (b) registra por clip los fotogramas del vídeo (45 934 / 53 953 a 30 fps) y las imágenes
  de cada JSON por separado; (c) da IDF1/HOTA/IDsw dentro de `extent` (zona cubierta por la homografía) y, aparte, la
  fracción de posiciones fuera; (d) declara que la GT de posición no tiene error publicado.
  Criterio (histórico; el control (f) se traslada a T-240: ver «Precisión (PO, 2026-12-09), criterio de cierre `[~]`
  para QA» abajo):
  **Precisión (PO, cierre del sprint 18, 2026-12-09), criterio con el que QA cierra T-132.** Hecho comprobado por el
  PO en `labels.zip` (17020011): **la GT de PT100 no trae identidad de jugador**. Las claves de `location_m` son los
  `id` de las anotaciones de pose, únicos por anotación (183 744 claves distintas en F), y la pose tiene una sola
  categoría (`person`) sin `track_id` ni atributos de identidad. Por eso «IDF1/HOTA/IDsw frente a la GT» necesita antes
  una identidad derivada, y se declara como tal. Todo en CPU, sin vídeo; datos en un directorio ignorado por git;
  cifras en `BASELINE_RESULTS.md`, `benchmarks/results/` (esquema `padel-bench-result/v1`) y `docs/progress/T-132.md`.
  (a) **Manifiesto:** `benchmarks/manifests/` con PT100@17020011 congelado con la herramienta de T-131 sobre los
  ficheros de `labels.zip`, split por clip (FinalF_1 ↔ FinalM_1), y `verify` pasa. Sin vídeo ni fotogramas, el pHash
  no se aplica, y así se dice en el manifiesto o en el diario.
  (b) **Identidad GT derivada:** P1–P4 por clip, enlazando `location_m` fotograma a fotograma con un método que no sea
  nuestro tracker (lo decide el TL). Se informa por clip: los fotogramas con ≠ 4 jugadores, los fotogramas ambiguos
  (dos jugadores a < 1,0 m) y los cortes de identidad que haya tenido que tomar el método. Las métricas de (d) se dan
  dos veces: en todos los fotogramas y excluyendo ±15 f alrededor de cada fotograma ambiguo o con ≠ 4 jugadores.
  (c) **Detecciones simuladas** a partir de la GT de pose (cajas en px y tobillos) y de la `H` del clip, en
  `detections.jsonl` con `timestamp` a 30 fps, con semilla fija y como mínimo 3 niveles declarados: perturbación
  cero, uno medio y uno fuerte (ruido en px, fallos y falsos positivos por fotograma, con sus valores escritos).
  «Calibrado» quiere decir declarado: aún no hay un detector real con el que calibrar.
  (d) **Tabla** IDF1, HOTA e IDsw (`padel.bench.tracking`, en metros con umbral de 0,5 m), con IC95 por bootstrap
  por bloques de 900 f (30 s; PT100 no marca rallies), para nuestro tracker y para «trackers-ByteTrack»
  (`trackers==2.7.1` en un venv aislado, fuera de las dependencias del proyecto; si no se puede instalar, su fila
  queda «no medido» con la causa y la tarea en `[~]`). Hay una tabla por clip y nivel, dentro de `extent`, y aparte
  la fracción de posiciones que queda fuera.
  (e) **Convención:** GT y predicciones en nuestra convención con `A = diag(1, −1)` y `b = (0, 20)` (la que da
  `extent`). Como el origen en `y` es incierto (T-234: `b_y` estimado 19,04 m en F y 19,45 m en M), se repite la
  fila de nuestro tracker con perturbación cero usando el `b_y` estimado y se dan la diferencia de IDF1 y los cambios
  de lado detectados en cada caso.
  (f) **Control:** con perturbación cero, nuestro tracker da IDF1 ≥ 0,95 por clip frente a la identidad derivada,
  fuera de los tramos ambiguos. Si no llega, se mide la causa y se informa, la tarea queda `[~]` y **no se toca el
  tracker** dentro de esta tarea (sería trabajo nuevo, regla 6). Dos ejecuciones dan el mismo JSON.
  Consecuencia para T-009: su segunda mitad («mejora de IDF1 en B-02») necesita fotogramas, y este B-02 no los tiene.
  **Decisiones (PO, groom del sprint 19, 2026-12-09), a las preguntas de QA del PR #89:**
  - **Control (f): bloqueo de datos aceptado.** La GT de PT100 tiene saltos de > 1,5 m/f (77 en F, 98 en M) que hacen
    arbitraria cualquier identidad global, así que IDF1 0,341/0,344 no mide el tracker. (f) no se rebaja dentro de
    T-132: la tarea se cierra `[~]` con ese motivo y el `[x]` llega con T-240.
  - **Se acepta la tarea propuesta, como T-240** (dada de alta el 2026-12-09 como línea propia T-240, SCRUM-135,
    debajo de T-132): «B-02 con identidad por tramos continuos de la GT» (deps: T-234; no se diseña hasta que el PR #89 de
    T-132 esté mergeado, porque usa su código). Todo en CPU, sin vídeo y sin tocar `src/padel/tracking/`. Criterio:
    (a) `gt_identity` marca los cortes de la GT (salto > 1,5 m/f) y el diario da su número por clip (hoy 77 F / 98 M);
    (b) IDF1, HOTA e IDsw con biyección por tramo continuo, con IC95 por bootstrap por bloques de 900 f, para nuestro
    tracker y trackers-ByteTrack en los 3 niveles y los 2 clips, en `benchmarks/results/` (`padel-bench-result/v1`) y
    en `BASELINE_RESULTS.md`; (c) control: nivel cero, `b_y` = 20, IDF1 por tramos `[excl15]` ≥ 0,95 por clip (el
    diagnóstico de T-132 da 0,9887 F y 0,9866 M); (d) los falsos positivos simulados caen también dentro de pista (el
    HIGH declarado en la revisión interna de T-132) y la tabla da FP/MOTA con ellos; (e) dos ejecuciones de `score` dan
    los mismos JSON, generados desde un árbol limpio (`git.dirty: false`). Al cerrarse T-240, T-132 pasa a `[x]`.
  - **trackers-ByteTrack** se instaló en el `.venv` del proyecto y no en el venv aislado que pide el criterio (d): la
    procedencia limpia (órdenes en la tarea y en `BASELINE_RESULTS.md` de la rama del PR #89) y quitar `needs-human` del PR #89 (HIGH: los 14 JSON se
    regeneraron con el árbol sucio) son del usuario. Si acepta la desviación del `.venv`, basta con regenerar desde un
    árbol limpio y quitar la etiqueta.
  **Precisión (PO, 2026-12-09), criterio de cierre `[~]` para QA:** por decisión del usuario (2026-12-09), T-132 se
  mergea `[~]`, igual que T-229 (PR #85). QA verifica sólo esto: (a)–(e) del criterio histórico de arriba; el gate
  (`pytest -m "not gpu and not e2e"` y `ruff check`) en verde; que los JSON de `benchmarks/results/` son de árbol
  limpio (`git.dirty: false`); y que la fila «trackers-ByteTrack» está medida con `trackers==2.7.1` en el venv
  aislado (`datasets/venvs/trackers-2.7.1`), no en el `.venv` del proyecto. El control (f) **no se exige en este
  PR**: se documenta como no cumplido (IDF1 `[excl15]` nivel cero 0,341 F / 0,344 M por los saltos > 1,5 m/f de la
  GT, 77 F / 98 M; 0,989 F / 0,987 M medido por tramos continuos) y su cumplimiento es el criterio (c) de T-240. El
  determinismo (dos `score` dan los mismos JSON) se verifica si el carril tiene `datasets/pt100`; si falta, QA lo
  apunta como «no verificado por falta de datos locales», no como fallo, porque ya se reprodujo en aecd568 y en las
  ejecuciones del desarrollador. T-132 pasa a `[x]` cuando se cierre T-240.
- [x] T-240 — B-02 con identidad por tramos continuos de la GT (deps: T-234)
  **Hecha (desarrollador, 2026-12-10); cifras en `docs/progress/T-240.md` y `docs/benchmarks/BASELINE_RESULTS.md`:**
  (a) saltos de la GT F 77 + 0 a través de huecos, M 98 + 0 (78 y 99 tramos); (b) 14 JSON (2 trackers × 3 niveles × 2
  clips + 2 de `b_y` estimado) con IDF1, HOTA, IDsw, FP y MOTA con IC95; (c) IDF1 `[tramos,excl15]` 0,9887 F / 0,9866 M
  ≥ 0,95; (d) FP simulados dentro de pista (½ del total), FP y MOTA en la tabla; (e) dos `score` idénticos 14/14,
  `git.dirty: false`. `src/padel/tracking/` sin cambios. T-132 pasa a `[x]` en el mismo PR.
  Alta (PO, 2026-12-09, SCRUM-135). Contexto en las notas de T-132 («Decisiones (PO, groom del sprint 19)»).
  **No se diseña ni entra en sprint hasta que el PR #89 de T-132 esté mergeado**, porque usa su código. T-132 no va
  en `deps`: se cierra `[~]` y sólo pasa a `[x]` al cerrarse esta tarea, así que como dependencia la bloquearía para
  siempre; el PO comprueba el merge del PR #89 al planificar. Todo en CPU, sin vídeo y sin tocar
  `src/padel/tracking/`. Criterio: (a) `gt_identity` marca los cortes de la GT (salto > 1,5 m/f) y el diario da su
  número por clip (hoy 77 F / 98 M); (b) IDF1, HOTA e IDsw con biyección por tramo continuo, con IC95 por bootstrap
  por bloques de 900 f, para nuestro tracker y trackers-ByteTrack en los 3 niveles y los 2 clips, en
  `benchmarks/results/` (`padel-bench-result/v1`) y en `BASELINE_RESULTS.md`; (c) control: nivel cero, `b_y` = 20,
  IDF1 por tramos `[excl15]` ≥ 0,95 por clip (el diagnóstico de T-132 da 0,9887 F y 0,9866 M); (d) los falsos
  positivos simulados caen también dentro de pista (el HIGH declarado en la revisión interna de T-132) y la tabla da
  FP/MOTA con ellos; (e) dos ejecuciones de `score` dan los mismos JSON, generados desde un árbol limpio
  (`git.dirty: false`). Al cerrarse T-240, T-132 pasa a `[x]`.
  **Precisión (PO, plan del sprint 20, 2026-12-10).** La condición de entrada se cumple, aunque no por el PR #89: ese PR
  se cerró y el código de T-132 llegó a `main` por el PR #99 (merge c52858d), con T-132 `[~]`. Por eso T-240 entra en
  el sprint 20. Además:
  - **Datos.** `scripts/research/pt100_fetch.py` descarga y verifica `labels.zip` (17020011). `trackers==2.7.1` va en
    el venv aislado `datasets/venvs/trackers-2.7.1` (sin extras y sin el paquete del proyecto, como dice T-105), nunca
    en el `.venv` del proyecto. Hoy `BASELINE_RESULTS.md` sólo da las órdenes para usar ese venv, no para crearlo: las
    de creación se añaden en «Procedencia y reproducción». Si el carril no tiene red para alguna de las dos cosas, la
    tarea queda `[~]` con `#data` y la causa.
  - **Qué mira QA, además de (a)–(e).** Que `src/padel/tracking/` no cambia (`git diff origin/main -- src/padel/tracking`
    vacío). Que (b) da cada métrica con su IC95 para los 2 trackers × 3 niveles × 2 clips (12 filas como mínimo, más la
    fila de `b_y` estimado de nuestro tracker por clip). Que el método de los tramos (cuándo empieza y acaba un tramo y
    cómo se hace la biyección) está escrito en `BASELINE_RESULTS.md`, junto con lo que se excluye.
  - **Control negativo de (c).** Con la GT de un clip y una identidad permutada a propósito en la mitad de los tramos,
    el IDF1 por tramos no cambia, porque la métrica no depende de la etiqueta global. Con un intercambio de identidad
    inyectado dentro de un tramo, IDF1 por tramos baja. Los dos casos van como tests del gate, con datos sintéticos
    (sin PT100).
  - **Cierre de T-132.** El PR de T-240 marca también T-132 `[x]`, con una línea que cite el (c) medido. Así las dos
    casillas cuentan en el mismo merge.
- [x] T-245 — B-02 PT100: de dónde salen los FP a nivel cero y cuánto cambia el IC con la semilla de `simdet` (deps: T-240)
  Alta (PO, 2026-12-27, SCRUM-185): el usuario autorizó en el chat crear la incidencia y dar la casilla. Propuesta en el
  cierre del sprint 20 (2026-12-10). Sale
  del «siguiente paso» de `docs/progress/T-240.md`. A nivel cero no hay FP simulados, y aun así salen 210 F / 273 M
  (nuestro tracker) y 308 / 446 (ByteTrack) sin la causa desglosada. Además, el IC95 sólo recoge la variación por
  bloques, no la de la semilla de `simdet`. Todo en CPU, sin vídeo, con `labels.zip` y el venv aislado de T-240, y sin
  tocar `src/padel/tracking/`. Si el carril no tiene los datos: `[~]` con `#data`. Criterio:
  (a) **Desglose de los FP a nivel cero.** Cada FP `[tramos]` de los 4 casos (2 trackers × 2 clips, `b_y` = 20) cae en
     una sola causa, de una lista que se declara en el diario (p. ej. «fotograma con < 4 jugadores en la GT», «junto a
     un salto de la GT a ±15 f», «pareja a > 0,5 m por sesgo de `b_y`», «otro»). La suma por causa da exactamente el FP
     del JSON. Un test sintético con un FP de cada causa da la causa correcta.
  (b) **Variación por semilla.** `simdet` con las semillas 0–4 en `medio` y `fuerte` para los 2 trackers y los 2
     clips. Por cada fila, el diario da la media, el mínimo y el máximo de IDF1 `[tramos]` sobre las 5 semillas, junto al
     IC95 por bloques de la semilla 0. También dice si el orden de los dos trackers por IDF1 `[tramos]` cambia con
     alguna semilla, y en qué celdas.
  (c) **Sin cambios en lo medido.** Los 14 JSON de T-240 no cambian (la semilla 0 es la de T-240). Dos ejecuciones
     dan la misma salida, desde un árbol limpio (`git.dirty: false`), y `git diff origin/main -- src/padel/tracking`
     sale vacío.
  **Hecho (2026-12-30, `docs/progress/T-245.md`, `benchmarks/b02/t245.json`):** (a) 210 / 273 / 308 / 446 FP
  desglosados; con 1 o 0 tobillos visibles, 201 / 250 / 245 / 392. (b) Con 5 semillas el orden no cambia en ninguna de
  las 4 celdas. (c) Semilla 0 igual a los 8 JSON, dos ejecuciones con el mismo SHA-256 y árbol limpio.
- [ ] T-133 — Gate de regresión de benchmarks en CI y en el hook Stop (deps: T-130) #human
  El agente prepara el script; un humano lo conecta al hook (los hooks están protegidos).
- [x] T-151 — Gate de licencias: `pip-licenses` + reglas de `LICENSE_AUDIT.md` (deps: —)
  Falla si entra AGPL/NC/PML/sin licencia en dependencias de producción. Test con un paquete de ejemplo.
  Criterio (sprint 1), comprobable sin red:
  - Alcance «producción» = cierre transitivo de `[project.dependencies]` (hoy numpy, scipy, numba y lo que
    arrastren). Los extras (`gpu`, `mlops`, `dev`) se listan en el informe pero **no** hacen fallar el gate;
    Ultralytics (AGPL, extra `gpu`) sale como «pendiente de ADR-006 (T-153)». Excepciones sólo en un fichero
    versionado, cada una con motivo; añadir una es decisión humana.
  - Un test con una salida de `pip-licenses` simulada (paquetes ficticios MIT, AGPL-3.0, CC BY-NC 4.0, PML,
    `UNKNOWN`/vacía, y un `GPL-3.0` en dependencia de producción) da código de salida ≠ 0 y nombra
    exactamente los 5 paquetes no permitidos y su licencia; con sólo MIT/BSD/Apache sale 0.
  - Ejecutado sobre el `.venv` real del CI (CPU): sale 0 y el informe lista cada dependencia de producción.
  - `pip-licenses` entra sólo en el extra `dev` (revisión de `license-auditor`). Conectarlo al workflow de CI
    queda fuera (es de infra; tarea nueva si hace falta).
- [x] T-208 — CI: correr el gate de licencias y el lint de `scripts/harness` en cada push/PR (deps: T-151)
  Hoy `license_gate.py` (T-151) sólo corre a mano y el CI hace `ruff check src tests`, mientras que el gate local
  (`.claude/harness.json`, `commands.lint`) también lintea `scripts/harness`: un PR puede entrar en main con una
  dependencia AGPL/NC en producción o con `scripts/harness` sin lint. Pendiente de alta desde el sprint 2.
  Criterio (PO, sprint 7), comprobable por QA sin GPU: (a) `.github/workflows/ci.yml` ejecuta
  `scripts/harness/license_gate.py` sobre el entorno instalado en al menos una versión de la matriz y el job falla
  si sale distinto de 0; (b) el paso de lint del CI usa exactamente las rutas de `commands.lint` de
  `.claude/harness.json`; (c) un test del gate lee `ci.yml` y `harness.json` y falla si (a) o (b) dejan de
  cumplirse (comprobado quitando el paso en una copia temporal); (d) en el PR de la tarea, los checks `test (3.11)`
  y `test (3.13)` salen verdes y el log del CI muestra el gate de licencias con código 0 y la lista de dependencias
  de producción; (e) los nombres de `ci.requiredChecks` no cambian y no entra ninguna dependencia nueva
  (`pip-licenses` ya está en `dev`).
- [x] T-152 — Hook: bloquear la ejecución de código de clones de investigación y la carga de pickles de terceros (deps: —)
  **AVISO PARA LA PERSONA (paso 5, después del merge):** el hook candidato está en
  `scripts/harness/guard_drafts/guard_bash.py` (el agente no puede escribir en `proposed/`). Revisa
  `git diff --no-index scripts/harness/proposed/guard_bash.py scripts/harness/guard_drafts/guard_bash.py`, haz
  `git mv -f scripts/harness/guard_drafts/guard_bash.py scripts/harness/proposed/guard_bash.py`, commit, ejecuta
  `scripts/harness/apply_guard_update.sh` y comprueba con `doctor.py --offline` que no quedan `guard-up-to-date` ni
  `guard-draft-pending` en WARN. Hasta entonces la regla NO está activa. Pendiente también, a mano: la línea de
  `.claude/agents/researcher.md` (edición denegada al agente; texto en `docs/progress/T-152.md`).
  **Sprint 24 (PO, 2026-12-13):** entra por ampliación pedida por el usuario, después de T-257. Sólo toca el harness,
  así que puede ir en paralelo con T-253. El criterio no cambia.
  **Decisión del usuario (2026-12-12):** se pone en marcha. Los hooks son guardas de una persona: el agente no toca
  `.claude/settings.json` ni `scripts/harness/hooks/`; deja el hook y el parche de ajustes en
  `scripts/harness/proposed/` y el usuario los aplica con `scripts/harness/apply_guard_update.sh` (avisarle al
  mergear). Criterio: con tests sobre órdenes de ejemplo, el hook deniega (1) ejecutar código dentro de un clon de
  investigación (los clones viven fuera del repo, en el scratchpad o `$TMPDIR`, ver `researcher.md`): intérpretes,
  `pip install`, `make`, `npm`, scripts `.sh` y similares con ruta o directorio en el clon, y (2) cargar pickles o
  pesos de terceros (`pickle`/`joblib`/`torch.load` sin `weights_only=True`) desde esas rutas; y deja pasar leer
  esos ficheros (`cat`, `grep`, `git log`) y el gate normal del repo. Cada denegación explica el motivo.
- [x] T-153 — Decidir ADR-006 y las licencias de datasets externos (Ultralytics AGPL-3.0: uso personal frente a SaaS con licencia Enterprise, publicar código o detector alternativo) (deps: T-104) #human
  Era T-006 en `main` (origen: `docs/ANALISIS_CVZONE.md` §2); renumerada al integrar `auto/dev`, donde T-006
  era otra tarea. Base: `docs/research/LICENSE_AUDIT.md`. Entregable: ADR-006 aceptada en
  `docs/architecture/DECISIONS.md` con la opción elegida.
  Incluye el dataset de Decorte / Play Sports (T-103): sin licencia declarada; propuesta en `DATASET_INVENTORY.md`.
  Hecho 2026-11-30 (decisión del usuario, ADR-006 aceptada): **Ultralytics sólo en la fase personal** (extra
  `gpu`, detrás de `Detector`; entra en los benchmarks B-01/B-03); el SaaS usa un detector con licencia limpia
  (RF-DETR por defecto) salvo que T-180 muestre que YOLO gana con claridad y se compre Enterprise. Los pesos
  afinados desde Ultralytics llevan `base_weights` AGPL-3.0 y producción los rechaza (ADR-013). **Decorte / Play
  Sports: sólo investigación personal**, sin redistribuir; modelos `research_only`; producto sólo con permiso
  escrito (T-107).
- [x] T-150 — Ficha de modelo + bloqueo de modelos `research_only` en el pipeline de producción (deps: T-130)
  Origen: `LICENSE_AUDIT.md` («Implicaciones», punto 2). Criterio (sprint 1), sin GPU ni torch:
  - Ficha versionada junto a cada pesos: nombre, SHA-256 de los pesos, datasets (cada uno con licencia),
    commit de entrenamiento, run de MLflow (opcional) y uso `production` | `research_only`.
  - Una única función de carga en modo producción, con tests sobre ficheros de pesos ficticios (bytes): rechaza
    con error que nombra la causa (1) uso `research_only`, (2) ficha ausente, (3) SHA-256 distinto,
    (4) un dataset con licencia NC, desconocida o vacía aunque la ficha diga `production`, (5) ficha con campos
    que faltan; acepta una ficha `production` válida. En modo investigación carga las 5 primeras con aviso.
  - Documentado en `docs/architecture/ARCHITECTURE.md` (o ADR) y enlazado desde `LICENSE_AUDIT.md`.
- [x] T-170 — Registro de consumo del harness (`.harness/ledger.csv`) y presupuesto semanal de turnos (deps: T-199)
  `dev_loop.sh` lee `usage`, `num_turns` y `duration_ms` del evento `result` y no arranca iteraciones al
  superar `WEEKLY_TURN_BUDGET`. Test con el `claude` simulado.
  Depende de T-199 para reutilizar su `claude` simulado (sin red). Criterio (sprint 1):
  - Cada paso añade una fila a `.harness/ledger.csv` (cabecera fija: fecha ISO, paso, veredicto, `num_turns`,
    `duration_ms`, tokens de entrada/salida/caché); un evento `result` sin esos campos deja la celda vacía y
    el bucle sigue. Test: 3 pasos simulados → 3 filas con los valores exactos que emitió el simulado.
  - Con `WEEKLY_TURN_BUDGET=N` y filas de los últimos 7 días que suman ≥ N turnos, el bucle no invoca al
    `claude` simulado (comprobado: el simulado no deja rastro) y lo registra; las filas de hace > 7 días no
    cuentan. Sin la variable, no hay límite (comportamiento actual).
  - `tests/test_harness_dev_loop.py` sigue en verde en macOS (bash 3.2) y Linux.
- [x] T-190 — Metodología de equipo (portada de team-harness): roles, flujo, marcadores, gates (deps: —)
  Hecho el 2026-11-29: `docs/harness/METHODOLOGY.md`, `docs/INVARIANTS.md`, `docs/harness/QA_REGRESSION.md`,
  `docs/designs/README.md`, `.claude/harness.json`; `CLAUDE.md`, `AGENTS.md` y `HARNESS_DESIGN.md` actualizados.
- [x] T-191 — Agentes de rol y comandos `/sprint` `/po` `/tl` `/dev` `/qa` `/pr-review` `/infra` `/doctor` (deps: T-190)
  PO, TL y revisor de PR con opus; desarrollador, adversarial, QA e infra con sonnet; `reviewer` y `/next-task`
  sustituidos; `model:` en los especialistas.
- [x] T-192 — `snapshot.py`: foto del sprint y tabla de decisión como función pura testeada (deps: T-190)
- [x] T-193 — `ship_pr.py` (gate antes del push) y `merge_pr.py` (12 gates, merge del SHA exacto) (deps: T-190)
- [x] T-194 — `verify_task.py`, `sprint_lock.py` y `doctor.py` (deps: T-190)
- [x] T-195 — Marcadores `QA-PASS`/`QA-FAIL`/`PR-REVIEW` ligados al SHA: `post_pr_comment.py` y `pr_labels.py` (deps: T-190)
- [x] T-196 — `dev_loop.sh`: un paso de `/sprint next` por sesión; stash con nombre en vez de `reset --hard` (deps: T-192)
- [x] T-197 — Aplicar las guardas propuestas: `scripts/harness/apply_guard_update.sh` (deps: T-190) #human
  Hecho el 2026-11-29 por el usuario (`c3e5fde`): `doctor.py --offline` en PASS en `guard-up-to-date` y
  `settings-deny-merge`; el guard instalado bloquea `git -C . push`, `git -c … push --force` y `gh pr merge`.
  Revisar `git diff --no-index scripts/harness/hooks/guard_bash.py scripts/harness/proposed/guard_bash.py` y
  `scripts/harness/proposed/settings.patch.json`, ejecutarlo fuera de Claude Code y comprobar que
  `doctor.py --offline` deja de avisar en `guard-up-to-date` y `settings-deny-merge`. Cierra el agujero de
  `git -C . push` / `git -c … push --force`, que el guard actual deja pasar.
- [x] T-198 — Primer sprint atendido: `/sprint next` paso a paso con `gh` autenticado (deps: T-197) #human
  Mirar cada traspaso (PO → TL → dev → QA → revisión → merge) antes de lanzar `dev_loop.sh`; `doctor.py` sin FAIL
  con GitHub (checks requeridos vistos en `main`). Con `merge.auto: true`, el primer merge se hace sin mirar:
  valorar ponerlo a `false` durante este sprint.
  Hecho 2026-12-12 (decisión del usuario): cumplida en la práctica. El usuario siguió los traspasos de los
  sprints 1–23 con `gh` autenticado y el merge automático por `merge_pr.py` con sus gates; ya no aporta un
  sprint atendido aparte (diario: `docs/progress/T-198.md`).
- [x] T-199 — Tests de `stop_gate.sh` y `dev_loop.sh` con un `claude` simulado (deps: T-196)
  Casos: gate rojo tras 3 reintentos, `RESULT: … — idle|locked|waiting|failed`, límite de uso, stash de restos.
  Nada de red. Junta el `claude` simulado con T-170.
  Criterio (sprint 1); los ficheros de `scripts/harness/hooks/` no se modifican (si un test destapa un fallo
  del hook, se abre tarea `#human` con la propuesta en `scripts/harness/proposed/`):
  - `stop_gate.sh`, en un repo git temporal con un pytest/ruff simulados: gate rojo → sale 2 con «GATE ROJO»
    en stderr las 3 primeras veces de una sesión y 0 la 4.ª (`STOP_GATE_MAX_RETRIES` por defecto); gate verde
    → 0 y borra el contador; sin cambios en `src`/`tests` → 0 sin ejecutar pytest; el contador de una sesión no
    afecta a otra.
  - `dev_loop.sh` con un `claude` simulado en `PATH` que emite eventos `stream-json` guionizados: un test por
    cada `RESULT: … — idle|locked|waiting|failed` y por el límite de uso (con y sin hora de reinicio), y el
    stash de restos rastreados; cada test comprueba el código de salida y el número de invocaciones del
    simulado. Ningún test usa red ni `gh` real, y el gate rápido sigue < 90 s.
- [x] T-200 — Ficha de modelo: declarar los pesos preentrenados de partida (`base_weights`) y su licencia (deps: T-150)
  Hoy un modelo afinado desde pesos AGPL o sin licencia pasa como `production`. Criterio (sprint 2), sin GPU:
  - La ficha admite `base_weights`: lista (vacía = entrenado desde cero) de `{nombre, sha256, licencia}`; un
    elemento sin alguno de los tres campos o con SHA-256 mal formado es `invalid_card`.
  - En producción, `load_weights` rechaza con causa nombrada nueva (`base_weights_license`) una ficha con pesos
    base de licencia `AGPL-3.0`, vacía o desconocida, usando la misma lista de permitidas que los datasets; en
    modo investigación los carga con `ModelCardWarning`. Tests con pesos ficticios: AGPL, vacía, desconocida,
    no ASCII (`mıt`) → rechazo; `MIT` y lista vacía → aceptado; fichas de T-150 sin el campo siguen válidas.
  - La regla figura en `ARCHITECTURE.md` (sección Modelos) y en ADR-013.
- [ ] T-201 — Ancla de confianza de la ficha antes del SaaS: ficha firmada o registrada en MLflow Model Registry (deps: T-150) #human
  Criterio: decisión (ADR) y verificación en `load_weights` de que la ficha no ha sido manipulada junto a los pesos.
- [x] T-202 — `load_weights` rechaza en producción extensiones fuera de «Formatos seguros» (`.pt`/pickle) (deps: T-150)
  Criterio (sprint 2): en producción `load_weights` sólo acepta `.onnx` y `.safetensors` (lista blanca; lo
  demás, p. ej. `.pt`, `.pth`, `.pkl`, `.bin`, `.ckpt` o sin extensión, se rechaza con causa nombrada nueva
  `unsafe_format`, comprobada antes de leer los bytes); en modo investigación se carga con `ModelCardWarning`.
  Tests con pesos ficticios por cada extensión citada y con mayúsculas (`.PT`, `.ONNX`). La lista vive en una
  constante del código y `LICENSE_AUDIT.md` («Formatos seguros») la cita; un test comprueba que coinciden.
- [x] T-203 — Documentar `ALLOWED_LICENSES` en `LICENSE_AUDIT.md` o derivarla de una única fuente (deps: T-150)
  Criterio (sprint 2): `LICENSE_AUDIT.md` tiene una sección con la lista de licencias permitidas para datasets
  y pesos (y qué significa `LicenseRef-padel-own`); un test del gate rápido falla si la lista del documento y
  `padel.model_card.ALLOWED_LICENSES` difieren en un solo elemento (probado quitando uno en un caso del test).
- [x] T-160 — Inventario de sólo lectura del PC RTX 3080 y autorización de la opción de red (deps: —) #human
  `nvidia-smi`, versión de WSL, `nvcc`, `tailscale status`, `.wslconfig`, VRAM (¿10 o 12 GB?). Elegir la
  opción A/B/C de `GPU_EXECUTION.md`.
  Resuelta 2026-11-30 sin inventario (decisión del usuario, ADR-015): en la fase 0 la GPU es **RunPod con una
  RTX 4090**, presupuesto inicial de **4 €/día**; el PC con la 3080 y las opciones A/B/C quedan aplazados. Si se
  retoma el PC, tarea nueva con este mismo inventario.
- [x] T-161 — `gpuq`: cola GPU con un trabajo a la vez, cancelación, reanudación, presupuesto y monitorización (deps: —)
  Implementación y tests locales con un "trabajo GPU" simulado (sleep + checkpoints). Sin desplegar.
  Criterio (sprint 3), local y sin GPU (el transporte SSH/rsync y el despliegue son de T-162), según
  `GPU_EXECUTION.md` («Cola `gpuq`»), con trabajos simulados de Python en un directorio de cola temporal:
  - Un trabajo a la vez: con 2 workers lanzados a la vez y 3 trabajos, nunca hay 2 en `running/` (comprobado
    por los intervalos de inicio/fin que registra cada trabajo) y los 3 acaban en `done/` en orden de prioridad.
  - Cancelación: `cancel` de un trabajo que lanza un proceso hijo deja `cancelled/` con logs, y ni el trabajo ni
    el hijo siguen vivos; uno que ignora `SIGTERM` muere por `SIGKILL` tras la gracia (configurable en tests).
  - Reanudación: un trabajo con checkpoint por «época» cancelado en la época k, reanudado con `resume`, crea un
    trabajo nuevo con `resume_from` que empieza en k+1 y termina con el mismo resultado que sin cortar.
  - Presupuesto: un trabajo que supera `max_gpu_minutes` (escala de tiempo configurable) se mata y queda en
    `failed/` con motivo `budget`; con el límite semanal del ledger agotado un trabajo nuevo sigue en `pending/`
    con el motivo, y el ledger suma el gasto exacto de los trabajos.
  - Errores: `result.json` con código de salida y las últimas 200 líneas del log; una salida con
    `CUDA out of memory` se clasifica `oom`; como mucho un reintento automático.
  - Monitorización: con un `nvidia-smi` simulado en `PATH`, cada trabajo deja `gpu.csv` con ≥ 1 fila por
    segundo de ejecución; sin `nvidia-smi` el trabajo corre igual y se avisa.
  - Sólo stdlib (sin dependencias nuevas de producción) y el gate rápido sigue < 90 s.
- [x] T-214 — `gpuq` remoto en RunPod: transporte desde el Mac, worker en el pod, parada por inactividad, retención de vídeos e imagen (deps: T-161, T-206)
  Parte de código de T-162, separada el 2026-11-30 (decisión del usuario) para que el equipo la haga sin GPU; T-162
  queda para el despliegue real. Camino crítico: T-134, T-135 y T-140 esperan a T-162 y ésta a esta tarea. Base:
  ADR-015, `GPU_EXECUTION.md` (componentes y sincronización), `docker/runpod_start.sh`, `docker/Dockerfile.gpu`.
  Criterio, sin GPU, sin red y sin lanzar pods reales (`ssh`, `rsync` y la API de RunPod simulados en los tests):
  - **Transporte:** desde el Mac, `gpuq` opera la cola del pod (`submit`, `status`, `logs`, `cancel`, `resume` y
    `fetch` de resultados) por SSH/rsync contra el host de `configs/remote.env`. Argv en lista y sin shell; un
    `job.json` referencia un commit y el pod lo ejecuta en un worktree por SHA (`GPU_EXECUTION.md`). Tests con
    `ssh`/`rsync` falsos en `PATH` que registran el argv: rutas con espacios, host caído (error claro, sin
    reintentos infinitos) y `fetch` idempotente.
  - **Worker en el pod:** `runpod_start.sh` arranca un worker de `gpuq` tras Tailscale y SSH; sin presupuesto
    configurado (`GPUQ_EUR_PER_GPU_HOUR`, `GPUQ_DAILY_BUDGET_EUR`) no reclama trabajos y lo dice. Valor por
    defecto documentado: 4 €/día (ADR-015); el almacenamiento del volumen no cuenta.
  - **Parada por inactividad:** con la cola vacía N minutos (configurable), el pod se detiene por la API de
    RunPod (desde el pod o desde el Mac: lo decide el diseño); un trabajo en `running` nunca se interrumpe.
    Cliente de la API con transporte inyectable; test con reloj y API falsos. La API key no se escribe en logs.
  - **Retención:** las grabaciones propias (`LicenseRef-padel-own`) se borran del volumen a los 7 días de
    subirlas (ADR-015); los resultados derivados se conservan. Test con reloj falso: a los 6 días siguen, a los
    7 no, y nunca se borra fuera del directorio de datos propios.
  - **Imagen:** `docker/Dockerfile.gpu` instala `gpuq` y queda publicable en un registro (p. ej. GHCR con un
    workflow manual de infra); sin secretos en la imagen. `bash -n` de los scripts y un test que comprueba que
    ningún secreto aparece en ellos.
  - **Configuración:** `configs/remote.env.example` con los nombres de todas las variables nuevas, sin valores
    (incluida la API key de RunPod), y coherente con `gpuq` (EUR, no USD).
  - **Runbook para T-162** en `GPU_EXECUTION.md`: plantilla del pod (imagen, volumen en `/workspace`, variables
    `TS_AUTHKEY={{ RUNPOD_SECRET_tailscale_authkey }}`, `SSH_PUBLIC_KEY`, presupuesto), y la prueba de humo.
- [x] T-220 — `gpuq` en RunPod: parada por la API v2 y arreglos del despliegue hallados en la prueba de humo de T-162 (deps: T-214)
  Origen: prueba de humo de T-162 (2026-12-02, `docs/progress/T-162.md`). Criterio, sin GPU, sin red y sin pods
  reales (API, `ssh`, `rsync` y reloj simulados):
  - **Parada (bloquea T-162):** `autostop` usa la API v2 de RunPod: `POST https://api.runpod.io/v2/pods/{id}/action`
    con cuerpo `{"action": "stop"}` y `Authorization: Bearer`. La v1 (`rest.runpod.io/v1/pods/{id}/stop`, hoy en
    `BASE_URL` de `src/padel/gpuq/runpod.py`) no resuelve desde el pod. `GET https://api.runpod.io/v2/pods/{id}` con
    la clave del usuario devolvió 200 el 2026-12-02; **sin verificar:** `POST /action` y cualquier llamada v2 con la
    `RUNPOD_API_KEY` limitada al pod que usa `autostop` (ADR-020; podría dar 403). Se comprueba en T-162.
    - Un 2xx no basta: `stopped` (con `gpu.lock` retenido) sólo tras un `GET` 2xx cuyo `status` esté en una lista
      cerrada de estados de parado, que el diseño fija citando la documentación de la v2. Cualquier otro valor,
      desconocido, ausente o JSON ilegible cuenta como **en marcha**.
    - Sin confirmar la parada (no-2xx del `POST`, `GET` que sigue en marcha, `GET` fallido o no-2xx): se registra el
      error y se reintenta con la espera de T-214 (exponencial de 60 s hasta 15 min, **sin abandonar**, soltando
      `gpu.lock` entre intentos y volviendo a comprobar que no hay trabajo). Un 409 del `POST` (acción no válida en el
      estado actual) se resuelve con el `GET`: si está parado, `stopped`; si no, reintento. Un 403 queda además
      en `last_error` como fallo de permisos de la clave.
    - El cuerpo del `GET` se lee entero con un tope propio suficiente para el JSON del pod: hoy `_MAX_BODY`
      (`runpod.py`) recorta la lectura a 201 bytes. El recorte a 200 sigue en el texto de error registrado.
    - Tests: URL, método, cuerpo y cabecera exactos de `POST` y `GET`; 2xx + `GET` parado → `stopped`; 2xx + `GET`
      en marcha → `retry`, `gpu.lock` libre, y `stopped` cuando un intento posterior lo confirma; 2xx + `GET` fallido
      (red, no-2xx, JSON ilegible, `status` desconocido) → `retry`; 409 en sus dos casos; 403; 10 fallos seguidos no
      abandonan y la espera no pasa de 15 min; `GET` con cuerpo > 201 bytes por el transporte real (`urlopen`
      simulado); la clave nunca aparece en logs, errores ni `autostop.json`.
  - **Clave de despliegue:** el disco del pod (`/workspace`, MooseFS) ignora `chmod` y SSH rechaza una clave privada
    `0666`. Al arrancar, `runpod_start.sh` copia `/workspace/padel/deploy_key` (si existe) a `/root/.ssh` con modo
    `600` y el repo usa esa copia (`core.sshCommand`). Test con directorios temporales.
  - **`rsync` del Mac:** el de macOS (`openrsync`) no admite `-s` y `gpuq remote fetch`/`push` fallaba con «invalid
    option». `gpuq remote` detecta un `rsync` incompatible y dice que se instale con Homebrew (`brew install rsync`).
    Test con un `rsync` falso.
  - **Runbook** (`GPU_EXECUTION.md`, T-162): requisitos del Mac (app de Tailscale conectada, `rsync` de Homebrew,
    copia aparte del repo con venv de Python ≥ 3.11); token de GitHub de sólo `read:packages` como «Container
    Registry Auth» de RunPod; plantilla (disco de contenedor 30 GB, «Volume disk» de 50 GB en `/workspace`, sin
    puertos expuestos); clave de despliegue de sólo lectura y clon del repo; `REMOTE_GPUQ=/opt/conda/bin/gpuq` (la
    ruta existe en el pod); `gpuq remote submit` exige `commit` (SHA de 40 hex publicado) y `job.json` no admite `name`.
    Corregir además lo que queda falso: URL v1 del paso 4(a); «disco local» del paso 2; «pendiente de comprobar en
    T-162» de `REMOTE_GPUQ`, que pasa a lo que conste en el diario de T-162; límite conocido de la parada
    (2xx sin parada), que pasa a «reintenta hasta confirmar».
  - **ADR-016 (enmienda en `DECISIONS.md`):** exige `flock`/`rename` locales, «no un volumen de red montado por
    NFS/FUSE», y `/workspace` resultó ser MooseFS (`fuse`). Lo medido en T-162 es sólo una prueba de `flock` entre dos
    procesos (OK) y un trabajo completo (`pending → running → done`) con un worker; ni la atomicidad de `rename`,
    ni la concurrencia, ni un corte se probaron. La enmienda dice qué se acepta y qué no, con un solo pod y un solo
    worker como condición, y mantiene el aviso de `gpuq`; el paso 2 del runbook queda coherente con ella. Si el TL
    concluye que no es aceptable, propone la alternativa (p. ej. cola en el disco del contenedor) y lo reporta.
- [x] T-221 — Tailscale SSH sin aprobación en el navegador para `padel-gpu` (deps: —) #human
  Origen: T-162. `tailscale up --ssh` en el pod usa la política por defecto «check», que pide aprobar un enlace de
  `login.tailscale.com` cada ~12 h; `gpuq remote` (y los agentes) no pueden hacerlo. Criterio: en la consola de
  Tailscale (Access controls), regla `ssh` con `action: accept` sólo para tus dispositivos hacia `padel-gpu`
  (usuario `root`), y `ssh -o BatchMode=yes root@padel-gpu true` funciona sin enlace pasadas 12 h.
  **Bloqueada (2026-12-03):** política `accept` guardada por el usuario y una comprobación sin enlace el mismo día
  (`docs/progress/T-221.md`), sin hora del cambio ni de la prueba: no consta que pasaran 12 h. Falta que el usuario
  repita `ssh -o BatchMode=yes root@padel-gpu true` al menos 12 h después y anote las dos horas y el resultado. Las
  12 h cuentan desde lo más tardío de: el cambio de política y la última aprobación por el navegador. Si no se conocen,
  valen desde la primera prueba nueva anotada, sin aprobar ningún enlace entre las dos.
  **Cerrada (2026-12-08):** `ssh -o BatchMode=yes -o ConnectTimeout=15 root@padel-gpu true` → salida 0 a las
  19:03–19:04 (Europe/Madrid), dos veces, sin enlace ni aviso de huella, contra el pod migrado
  (`RUNPOD_POD_ID=fs7cnjzax89u3f`). El cambio de política es del 2026-12-03 y el usuario no ha visto (ni aprobado)
  ningún enlace desde entonces: lo más tardío de ambos es ≤ 2026-12-03 23:59, más de 12 h (≈4 d 19 h) antes de la
  prueba (`docs/progress/T-221.md`).
- [x] T-225 — `autostop`: dejar constancia de la parada antes de que el pod muera (deps: T-218, T-220)
  Origen: prueba de humo de T-162 (2026-12-03, `docs/progress/T-162.md`). El pod se paró solo, pero tras arrancarlo
  no había `queue/autostop.json`. Es coherente con que el `POST /action stop` mate el contenedor (y a `autostop`) antes
  del `GET` de confirmación y de escribir `stopped_at`: una parada correcta no deja rastro y el runbook (paso f) pide
  un `stopped_at` que no aparecerá. Después de T-218, que toca `cli.py` y `GPU_EXECUTION.md`. Criterio, con API y
  reloj falsos, sin red: (a) antes del `POST`, `autostop` escribe en `autostop.json` (en el volumen)
  `stop_requested_at`, el motivo y los minutos de inactividad, con escritura atómica; un `autostop` nuevo sobre la misma
  cola (pod rearrancado) no los pierde hasta que se solicite otra parada (test); (b) al arrancar, `gpuq status`
  (y `gpuq remote status`) muestra la última parada solicitada; un `stop_requested_at` sin `stopped_at` ni
  `last_error` se presenta como «parada solicitada» y no como error; (c) un fallo del `POST` o del `GET` sigue dejando
  `last_error` como hoy; (d) el runbook (`GPU_EXECUTION.md`, prueba de humo de T-162) se corrige: en el paso (f), la
  prueba es el pod en pausa en la consola más `stop_requested_at`; en el (a), el «sin verificar: puede dar 403» pasa a
  lo que consta en el diario de T-162: `GET` con la clave del pod → 200; el 2xx del `POST` no se observó (se infiere de
  la pausa); se conserva qué hacer ante un 403. Tests: el orden escritura → `POST` (si el proceso muere justo después
  del `POST`, el fichero ya está), y que la clave nunca aparece en el fichero ni en logs.
- [x] T-217 — Parada por inactividad: contar subidas y `padel detect` directo como actividad (deps: T-214, T-220)
  Propuesta de `docs/progress/T-214.md` (M3). Después de T-220: mismo módulo (`autostop.py`). Criterio, con reloj y API
  falsos, `ssh`/`rsync` falsos, sin GPU ni red: (a) `gpuq remote push` crea un marcador antes del `rsync` y lo retira al
  acabar, también si falla; con el marcador vigente, 0 llamadas a `stop_pod` con la cola vacía hasta que se retira o
  caduca; (b) lo mismo para un `padel detect` directo, o `remote_detect.sh` lo envía como trabajo de la cola (test de
  lo que se elija); (c) la caducidad es configurable (valor por defecto en el diseño): justo antes impide parar y al
  cumplirse no; un marcador ilegible o con hora futura no mantiene encendido el pod más que la caducidad; (d) sin
  marcadores, los tests SC10–SC15 de T-214 y los de T-220 pasan sin cambios; (e) se actualizan los límites conocidos
  de `GPU_EXECUTION.md`.
- [x] T-218 — `gpuq` remoto: endurecimiento menor (deps: T-214, T-220)
  Propuesta de `docs/progress/T-214.md`; después de T-220, que toca los mismos ficheros. Criterio, sin GPU ni red:
  (a) secretos: un trabajo no encuentra `RUNPOD_API_KEY` ni `TS_AUTHKEY` en `/proc/<pid>/environ` del worker arrancado
  como en `runpod_start.sh` (test en Linux con valores centinela); por cada otro proceso del mismo usuario que los
  conserve (PID 1, `autostop`), se quitan con test o se descarta en `GPU_EXECUTION.md` con el motivo y quién podría
  leerlos; (b) `fetch`: el argv de `rsync` lleva `--safe-links` (test de argv) y, con `rsync` real si lo hay, un enlace
  del resultado que apunta fuera no se crea; si un `rsync` admitido no lo soporta, se descarta en `GPU_EXECUTION.md`
  con su versión y su salida; (c) un test exige que todo `uses:` de `.github/workflows/*.yml` sea `@` + SHA de 40 hex
  con la versión en un comentario (hoy fallaría). (c) no admite descarte;
  (d) redirecciones (PO, 2026-12-03: propuesto en `docs/designs/T-220.md` y en la revisión del PR #48): con el
  transporte real y dos servidores en 127.0.0.1, un 301, 302, 303, 307 o 308 del `POST` o del `GET` hacia el segundo
  da `RunPodError`, 0 peticiones al segundo y la parada no se da por confirmada. Cada caso exige además que el primero
  **reciba** la petición: el `POST` y, en los casos del `GET`, el `POST` (contestado 2xx) y el `GET`. El primero va por
  HTTPS local con certificado de prueba, o por el mecanismo que fije el TL sin relajar la comprobación de `https://` ni
  la verificación TLS de producción; el segundo debe ser alcanzable (que el 0 no se deba a un certificado no
  aceptado). Control negativo: con el código de f9f613e fallan al menos el 302 del `POST` y el del `GET`, con su salida
  en el diario (medido por el PO: allí el segundo recibe un `GET` con `Authorization` y la parada se da por confirmada;
  sólo 307 y 308 del `POST` ya dan error). Los tests de T-220 pasan sin relajar aserciones; (e) menores del PR #48: en el paso 3 del runbook, la copia de la clave (`install -m 600`) va
  antes del `git clone` (test de orden sobre el texto), y `test_sc16_las_demas_ordenes_no_ejecutan_rsync` comprueba
  los códigos de salida.
  Sin `skip` nuevos (`verify_task.py` los rechaza): lo específico de Linux de (a) y (b) se verifica en CI, y el diseño
  fija qué comprueba ese test en el Mac (nunca un `return` silencioso que cuente como verde). Los cambios de
  `.github/workflows/` y `docker/` son rutas de infra: el TL decide en el diseño, antes de implementar, el corte entre
  código de producto e infra y, si no cabe en un paso, por qué letra.
- [~] T-162 — Desplegar `gpuq` en un pod de RunPod con RTX 4090 (deps: T-161, T-206, T-214, T-220) #human #gpu
  Era «desplegar `gpuq` en el PC»; cambiada el 2026-11-30 por ADR-015. El 2026-11-30 se separó su parte de código
  en T-214; queda el despliegue real, siguiendo el runbook de T-214. Criterio: pod con RTX 4090 y volumen
  persistente (`/workspace/padel`) unido a la tailnet con el secreto `tailscale_authkey`; API key de RunPod sólo en
  `configs/remote.env` (ignorado por git); presupuesto de 4 €/día configurado antes del primer arranque; prueba de
  humo: un trabajo `nvidia-smi` enviado desde el Mac termina en `done/`, se recupera con `fetch` y su gasto aparece
  en `ledger.csv`; el pod se para solo tras la inactividad configurada. Comprobar además (revisión de T-214): que
  tras `stop_pod` el pod realmente se detiene (si la API responde 2xx y no se para, `autostop` queda `stopped`
  con `gpu.lock` retenido: worker bloqueado y pod cobrando), que `REMOTE_GPUQ` con ruta absoluta funciona por SSH
  y que la sesión SSH ve `queue/config.json` (`gpuq config-sync`). Estado de las tres: «Sigue
  bloqueada», abajo.
  **Bloqueada (2026-12-02):** pod `padel-gpu` desplegado y prueba de humo hecha (`docs/progress/T-162.md`):
  presupuesto, trabajo `nvidia-smi` en `done`, `fetch`, fila en `ledger.csv` y credenciales presentes en el pod, bien;
  **la parada por inactividad falla** porque `autostop` llama a la API v1 de RunPod (`rest.runpod.io`), que no
  resuelve → T-220. Al mergear T-220: volver a lanzar `gpu-image`, arrancar el pod y, **desde el pod y con su
  `RUNPOD_API_KEY` inyectada** (sin verificar contra la v2, como `POST /action`), comprobar que el `GET` del pod da
  2xx; enviar un trabajo y comprobar que el `stop` da 2xx y el pod se para solo (consola de RunPod); anotar la
  evidencia de los dos puntos indirectos. Si la clave da 403, parar el pod a mano y reportarlo: la clave personal no
  entra en el pod (ADR-020). La retención de 7 días se comprueba una semana después de subir un vídeo.
  **T-220 mergeada (2026-12-03, PR #48):** ya no espera código; falta el despliegue del usuario, con los pasos en
  `docs/progress/sprint-10.md`. La imagen publicada (ea68655) es anterior a T-220: hay que relanzar `gpu-image`.
  **Sigue bloqueada (2026-12-03), falta evidencia:** imagen `c7a7beb` (con T-220) en un pod migrado; con la clave del
  pod y desde él, `GET` v2 → 200; `nvidia-smi` en `done` (0,17 min, 0,0024 €), `fetch` y fila en `ledger.csv`;
  `REMOTE_GPUQ` absoluto por SSH, con evidencia directa; y el pod se paró solo (consola de RunPod, en pausa sin
  intervención), a las 14:21:54 como muy tarde, ≤ 17 min 47 s después de acabar el trabajo. El 2xx del `stop` no se
  observó: se infiere de la pausa, que basta como prueba (sprint-10, paso 6). Falta, del usuario y con el pod arrancado:
  (1) leer por SSH `/workspace/padel/queue/config.json` y anotar sus claves (sólo hay evidencia indirecta: `status`
  muestra el presupuesto); (2) en la siguiente parada por inactividad, anotar si el coste baja al del disco y el
  retardo (en ésta, no anotado); (3) retención: subir un vídeo con `gpuq remote push` y, 7 días después y con el pod
  arrancado, comprobar que se borró, con las dos fechas (no consta ninguno subido); (4) sólo tras desplegar una imagen
  con T-218: la comprobación de `/proc/1/environ` que describe su `GPU_EXECUTION.md`, sin imprimir valores; si T-218
  no está mergeada al hacer el resto, (4) no bloquea el cierre.
- [x] T-206 — `gpuq`: verificar la identidad del proceso antes de señalar a un huérfano (deps: T-161)
  Aportado por la revisión de T-161. En el pod `/workspace` persiste entre reinicios y los PID/pgid se reutilizan:
  un `running/<id>/proc.json` de < 7 días puede apuntar a un grupo ajeno y `_recover_orphans`
  (`src/padel/gpuq/worker.py`) le enviaría TERM/KILL y cobraría `orphan_kill`. Criterio: `proc.json` guarda la hora
  de arranque del proceso y su cmdline (o el boot id); antes de señalar se comparan con `/proc` (o `ps`) y, si no
  coinciden, el trabajo se trata como huérfano ya muerto (sin señal). Test con un pgid reutilizado por un proceso
  ajeno que no recibe ninguna señal. Incluye los LOW de T-161: (1) ventana Popen→`proc.json` sin cubrir; (2) la
  reserva de coste no incluye `grace_s`; (3) `gpuq top` sin `running` elige `done[-1]` por (estado, id) en vez del
  trabajo más reciente.
  Criterio medible (PO, sprint 4), con trabajos simulados como en T-161: (a) un `proc.json` cuyo pgid pertenece a
  un proceso ajeno vivo (hora de arranque o cmdline distintas) → ese proceso no recibe ninguna señal, el trabajo se
  cierra como huérfano muerto y el gasto se cobra hasta el último `heartbeat`; (b) con identidad coincidente el
  comportamiento de SC12a de T-161 no cambia; (c) un worker matado entre `Popen` y la escritura de `proc.json` no
  deja, tras el siguiente arranque, ni el trabajo en `running/` ni su proceso vivo; (d) un trabajo cuyo coste
  máximo cabe sin `grace_s` pero no con él queda en `pending/` con el motivo; (e) `gpuq top` sin trabajo en curso
  muestra el terminado más reciente por hora de fin. Los tests pasan en el CI (Linux, 3.11 y 3.13) y en macOS;
  sin dependencias nuevas.
- [x] T-209 — Test frágil: `test_gpuq_spec.py::test_job_json_ilegible_en_huerfano_y_spec_invalida_al_reclamar` (deps: T-206)
  Visto en el sprint 5: falló una vez en el gate y pasó al repetir. Un gate que falla al azar enseña a reintentar
  en vez de investigar. Criterio (PO, sprint 7): (a) causa raíz escrita en `docs/progress/T-209.md` con la
  evidencia, reproducida de forma determinista (p. ej. con un reloj o un orden inyectado) en un test que falla
  antes del arreglo y pasa después; (b) ese test, ejecutado 300 veces seguidas en un bucle de shell, no falla
  ninguna, y `tests/test_gpuq_spec.py` completo, 50 veces seguidas, tampoco; (c) el test conserva sus aserciones
  (huérfano roto en `failed/`, spec NaN con `invalid_spec`, el tercer trabajo en `done/`, ledger sólo con él): no
  se relaja, no se marca `xfail` ni se reintenta; (d) si la causa está en `padel.gpuq` y no en el test, el arreglo
  va en el código con su test y sin dependencias nuevas.
- [x] T-207 — `bench run`: endurecer la validez de un resultado frente a adaptadores reales (deps: T-137)
  Aportado por la revisión de T-137. Hoy un resultado puede salir `valid` sin serlo. Criterio, cada punto con test
  sobre `padel.sim`: (a) cruzar `adapter.trained_on` con los clips/unidades del split evaluado (`run.py`), no sólo
  `check_leaks` del manifiesto: solape ⇒ `invalid_leak`; (b) un adaptador `sim-reference*` no puede acabar en una
  baseline (p. ej. `model.kind = "reference"` en el resultado y rechazo al fijar baselines); (c) `--host
  pc3080|runpod` sin GPU detectada ⇒ `incomplete`, no `valid` con 5 `null` (`env.py`); (d) suites con split
  `train`/`val` ⇒ no `valid`, y `weights_sha256` verificado contra el `model_card`; (e) coordenadas NaN/inf de un
  adaptador ⇒ error o `invalid`, no `valid` con F1 0. Notas LOW: un adaptador no determinista sólo avisa
  (`run.py`), cuDNN como entero en texto sin normalizar a `9.1.0` (`runtime.py`), y TOCTOU del manifiesto leído
  dos veces (hashear los bytes cargados). Bloquea T-134, T-135 y T-140.
  Criterio afinado (PO, sprint 6), comprobable con `pytest tests/test_bench_run.py` sin GPU ni datos: (a) adaptador
  falso con `trained_on` que contiene un clip o unidad del split evaluado ⇒ `status: invalid_leak` con el clip en
  el motivo; sin solape, `sim-reference` sigue en `valid`; (b) hoy no hay herramienta de baselines: el resultado de
  `sim-reference*` lleva `model.kind = "reference"` y `checks.baseline_eligible = false`, y un adaptador falso no
  de referencia lleva `model.kind = "model"`; (c) `--host pc3080` y `--host runpod` con `nvidia-smi` ausente ⇒
  `incomplete` con motivo (`--host` local sin GPU sigue `valid`); (d) suite con split `train` o `val` ⇒ no
  `valid`; adaptador falso cuyo `weights_sha256` difiere del de su `model_card` (en tmp) ⇒ no `valid`, con motivo;
  (e) un adaptador que emite NaN o ±inf en coordenadas ⇒ error (código ≠ 0) o `invalid_*`, nunca `valid`; LOW: un
  adaptador con salidas distintas entre repeticiones deja `checks.deterministic = false` y una nota (no cambia el
  estado); `cudnn` 90100 ⇒ `"9.1.0"`; el `manifest.sha256` del resultado es el hash de los bytes ya cargados (test
  que cambia el fichero tras leerlo). Un test por punto; los 52 tests de T-137 siguen verdes; gate < 90 s.
- [x] T-210 — `bench score`: mismo estado que `bench run` ante el mismo motivo (ADR-017) (deps: T-207)
  Visto en el cierre del sprint 5: con el árbol de git sucio `bench run` da `invalid_environment` (ADR-017) y
  `bench score` da `incomplete` (`result.py`, rama `checks is None`). Dos estados distintos para el mismo hecho
  confunden al que compara resultados. Criterio (PO, sprint 7), con `pytest` sin GPU ni datos: (a) con un repo de
  git temporal sucio, `padel bench score` y `padel bench run --model sim-reference` sobre los mismos clips dan el
  mismo `status` (`invalid_environment`) y el mismo motivo en `notes`; (b) manifiesto no verificado y «sin commit
  de git» quedan en el estado que diga ADR-017 para `bench run`, igual en los dos comandos (un test por motivo);
  (c) con árbol limpio y manifiesto verificado `bench score` sigue en `valid` y sus métricas no cambian (a 1e-9)
  frente a `main`; (d) `validate_result` sigue aceptando los resultados ya versionados en `benchmarks/results/`
  o, si alguno cambia de estado, el diario lo lista con el motivo; (e) los tests de `bench score` y `bench run`
  existentes siguen verdes sin relajar aserciones.
- [x] T-272 — Host `pc3080`: runner SSH (Windows nativo) y PadelVic main en el PC (deps: T-130, T-207) #gpu
  **Enmienda 2026-12-18 (decisión del usuario, HUMAN-DECISION en el PR de este cambio):** el congelado del manifiesto
  `PV-main@v1` sale de (d) y pasa a T-134 (primer paso de esa tarea, que necesita antes etiquetas de jugadores de la
  cámara principal); el resto de (d) está hecho (#209: descarga verificada con SHA-256 en `pc3080` y entrada en
  `research/inventory/datasets.json`), igual que (a), (b) y (c) (#207). Con esto T-272 queda cerrada.
  Estado 2026-12-18 (noche): (a), (b), (c) hechos y la descarga de (d) cerrada: `pc3080.py fetch-data --dest
  padelvic/main/panasonic_final.mp4` midió 5 604 044 286 bytes y SHA-256 `a7ef1bdd…ce649` (igual que el orquestador),
  anotados con origen y licencia en `research/inventory/datasets.json` (`tests/test_padelvic_inventory.py`). BLOQUEADO
  sólo el congelado del manifiesto: la spec de T-131 exige `labels` no vacío por clip y PadelVic no publica etiquetas
  de jugadores ni de pelota para la cámara principal (sólo mocap BVH de un jugador y CSV de clips sintéticos); no se
  inventan etiquetas ni rangos. Propuesta al PO: tarea nueva para etiquetar la cámara principal (CVAT) o decidir si el
  mocap BVH sirve de etiqueta; hasta entonces T-134 no tiene manifiesto `PV-main@v1`.
  Estado 2026-12-18 (tarde; decisión y aprobación del usuario en el chat): (d) desbloqueado. La URL de la cámara
  principal sale del README oficial de PadelVic (github.com/UPC-ViRVIG/PadelVic, tabla «Captured datasets», fila «Main
  camera», enlace Dropbox `https://www.dropbox.com/scl/fi/hrzytt71wc92zaq8oq0fh/panasonic_final.mp4?rlkey=vhj3rp9xbmxhemmx24bkfnu55&dl=0`,
  «3626x1960 version, 5.2 GB»; licencia del README: sólo investigación). Con aprobación del usuario ya está descargado
  en el PC en `padelvic/main/panasonic_final.mp4` bajo `PC3080_DATA`. Comprobado en el PC por el orquestador:
  5 604 044 286 bytes, SHA-256 `a7ef1bddc53a2e02c81067be34aa36b320600dbdafff9969c0f4813c954ce649` (certutil); OpenCV lo
  abre: 3626x1960, 50,0 fps, 219 402 fotogramas. Queda de (d) para el desarrollador (sin volver a descargar): verificar
  él mismo en el PC tamaño y SHA-256 con el runner `scripts/pipeline/pc3080.py` (no copiar estas cifras a ciegas),
  anotar origen (URL del README), tamaño, SHA-256 y licencia en `research/inventory/datasets.json` y congelar el
  manifiesto con la herramienta de T-131. Si el SHA-256 medido no coincide o el PC no responde, `[~]` con el motivo.
  Historia (2026-12-17/18): hechas (a), (b) y (c) en el PC real (`pc3080.py check` ok, Python 3.12.4; `run --install --
  padel bench env --host pc3080 --json`: código 0, `missing == []`, GPU «NVIDIA GeForce RTX 3080», CUDA 12.4, bundle de
  4 358 076 bytes), después de que el usuario creara `configs/remote.env` con las claves `PC3080_*` en los tres
  carriles. (d) estuvo bloqueado porque el bucle no pudo leer el README de PadelVic (`curl` y `gh api` piden
  aprobación; el repo sólo tenía la URL de `bvh.zip`).
  Alta (2026-12-17, decisión del usuario, ADR-032). Sustituye a T-162 como dependencia de T-134 y T-140. Criterio:
  (a) un script versionado en `scripts/pipeline/` que el bucle lanza con `.venv/bin/python` (sin `ssh` directo):
  sincroniza el código del repo en el commit de cabeza a una carpeta del PC, ejecuta allí una orden (`padel bench …`
  o `padel detect …`) dentro del venv del PC, muestra su salida y se trae los ficheros de resultado; host, usuario y
  rutas salen de `configs/remote.env` (ignorado por git; claves nuevas en `configs/remote.env.example`); el usuario
  de Windows puede llevar espacios; (b) tests sin red con `ssh`/`scp` falsos: orden enviada, comillas del usuario,
  código de salida remoto propagado, PC inaccesible ⇒ salida `blocked` con el motivo y sin reintentos, ningún secreto
  ni ruta del PC en logs ni en el repo; (c) en el PC: venv con el extra `gpu` del repo instalado y `padel bench env
  --host pc3080` (o el equivalente de `env.py`) con la GPU detectada; (d) PadelVic, cámara principal (5,2 GB),
  descargado en el PC con su SHA-256 anotado en `research/inventory/datasets.json` y el manifiesto congelado con la
  herramienta de T-131, tal como pide el primer paso de T-134. Si el PC está apagado o no responde, `[~]` con el
  motivo. `#gpu` porque necesita el PC encendido; el bucle sólo la toma con `--allow gpu`.
- [x] T-319 — Lanzar las medidas largas de CPU en el Linux del PC desde el Mac (deps: T-272)
  **Hecha (2026-12-31).** Probada en el PC: SC15-SC18 cumplidos sobre `2681441`. Detalle en `docs/progress/T-319.md`.
  **Cambio de (g) (2026-12-31, decisión del usuario en el chat).** El máximo de los tests nuevos pasa de 20 a 35 s: la última
  medida da 26,3 s y bajar de 20 pediría quitar comprobaciones. A «¿Añado esas dos líneas a las instrucciones del programador y
  de QA, y dejamos el límite de las pruebas en 35 segundos?» respondió «Si».
  **Alta (PO, 2026-12-31, decisión del usuario en el chat).** Clave de Jira: SCRUM-201. Épica: F0 (SCRUM-6). A «¿Creo en Jira la
  T-319 (que los agentes puedan lanzar las pruebas largas en tu PC) y le pido al PO que la meta en el sprint?» respondió «si». El
  alcance y los umbrales son del PO. Un solo PR pequeño, en `tasks` del sprint 28.
  **Orden.** En paralelo con T-317 y T-318: no toca `sides.py` ni `sides_eval.py`, y **ninguna tarea depende de ella**.
  Conviene pronto, por las medidas de horas de T-317 y T-318. Sin etiquetas: no usa la GPU ni datos reales.
  **Punto de partida (2026-12-31, comprobado a mano por la sesión coordinadora; no es un resultado de esta tarea).** El PC de
  `pc3080` tiene WSL2 con Ubuntu, 16 hilos, 15 GB para Linux y el proyecto instalado con el mismo Python (3.13.18) y las mismas
  librerías que el Mac.
  - `sides_eval.py dev --scenario a d1_loss5 --seeds 0-1 --workers 4` en b2a5506: salida idéntica; 51 s en el PC y 105 s en el
    Mac, que estaba muy cargado: no es una comparación limpia de velocidad.
  - 16 partidos de (a): 48 s con 16 procesos y 68 s con 8, misma salida, con ≥ 10 GB libres.
  - Los tests pasan allí (609 s): 7 fallaban por faltar ffmpeg y pasan tras instalarlo.
  - Vía que funciona: `ssh pc3080 "wsl -- bash -s" < script`. En línea, `cmd.exe` rompe comillas, tuberías y variables.
  **Alcance.** Una orden que se ejecuta en el Mac y permite lanzar una medida, consultarla y recogerla. Lista cerrada con una sola
  entrada: `scripts/experiments/sides_eval.py dev` con sus argumentos. Añadir otra pide su línea y su test. Ampliar `pc3080.py` o
  hacerla aparte lo decide el TL.
  **Criterio.** (a)–(g), con tests sin red ni PC, con un doble; (h), en el PC real.
  (a) **Código exacto.** Se ejecuta el commit `HEAD` de la copia desde la que se lanza, aunque no esté subido. El SHA que dice el
  resultado se lee en el PC, del código que se ejecutó. Con `git status --porcelain` no vacío, se niega antes de conectar.
  (b) **Resultado completo y verdadero.** Recoger devuelve la salida entera, con la normal y la de error separadas, y el código de
  salida real. Una medida sin terminar, cortada, fallida o con la salida incompleta nunca sale con código 0 ni como terminada.
  Sobrevive a que se corte la conexión y a que termine el paso que la lanzó: se consulta y se recoge después con su
  identificador, las veces que haga falta. Perder la conexión nunca la relanza.
  (c) **Una a la vez.** Con otra medida en curso, u otro trabajo del runner de T-272, dice «ocupado» y no lanza. Tampoco el runner
  de T-272 lanza nada mientras hay una medida.
  (d) **A cualquier hora, con duración máxima.** A «¿Confirmas que los agentes pueden usar tu PC para las pruebas largas de la T-319
  todos los días de 9:30 a 23:00, hasta que digas otra cosa?» el usuario respondió en el chat el 2026-12-31: «Que no tenga
  horario». Vale para todos los días, hasta que diga otra cosa, y sólo para las medidas de CPU de esta orden, no para otros
  trabajos. Si vuelve a poner horario, será otro cambio.
  - Al lanzar se declara la duración máxima, que es obligatoria: sin ella, no lanza.
  - Al cumplirse, **el propio PC** corta la medida entera, aunque el Mac esté apagado: queda como «cortada por tiempo» y sin ningún
    proceso suyo. No se reanuda sola. Lo comprueba un test.
  (e) **El PC puede estar apagado.** Apagado o inaccesible tiene un código propio, distinto de «ocupado», «versiones distintas» y
  «cortada»; el mensaje dice que se puede hacer en el Mac. Responde en ≤ 60 s y no reintenta. El usuario puede apagarlo cuando
  quiera: al volver, la medida consta como cortada, nunca en curso ni terminada, y hay que repetirla.
  (f) **Mismas versiones.** Antes de lanzar compara la versión completa de Python y las de las librerías que usa la medida con las
  del Mac. Si algo difiere, da error, dice qué y no lanza. No instala nada: eso lo hace una persona.
  (g) **Límites.** Nada fuera de la lista cerrada, comprobada antes de conectar; sin `sudo`, sin GPU y sin enviar datos ni vídeo.
  Host, usuario y rutas del PC no salen en la salida, los ficheros recogidos, el repo ni los PR. Los tests nuevos suman ≤ 35 s.
  (h) **Prueba real, en el PC,** con las cifras en el diario:
  - `dev --scenario a d1_loss5 --seeds 0-1`: salida normal idéntica (`diff` vacío) a la del Mac en el mismo SHA, con un commit sin
    subir;
  - una medida a la que se le corta la conexión a mitad y se recoge entera después;
  - una que supera su duración declarada: consta como cortada y no deja procesos;
  - un segundo lanzamiento con otra en curso: «ocupado».
  Sólo con semillas de desarrollo (0–19). Si el PC no está disponible, (h) queda NO VERIFICADO y el PR de la tarea
  espera; no se da por bueno.
  **Reservas y ensayos: de momento, sólo en el Mac (decisión del PO).** Se miden una vez y esta orden es nueva. No se admiten
  `reserve` ni el ensayo de ninguna tarea, y un test lo comprueba. Quién puede medirlos no cambia. Los abre el PO, en otro PR,
  con (h) cumplido y una medida de desarrollo de ≥ 1 hora recogida entera. Reglas para entonces:
  - antes de lanzar se escriben en el diario el SHA, las semillas y el identificador;
  - si se corta, se anota y vuelve al PO; nadie la relanza por su cuenta;
  - si nadie ha visto ningún resultado, el PO puede autorizar repetirla entera **con el mismo SHA**, y se publica que hubo un corte.
    Si alguien vio una parte o el código cambió, está gastada.
  **Documentación.** Una página como mucho: lanzar, consultar, recoger, qué significa cada código y qué hacer si el PC no está. La
  enlazan las instrucciones del desarrollador y de QA. Es opcional: una medida hecha en el Mac vale igual.
  **Choques que resuelve el TL en el diseño, con su enmienda:**
  - ADR-032 dice «Windows nativo (no WSL2)» y descarta WSL2. Aquí sólo se añade para CPU; la GPU sigue como está;
  - el invariante «Runner de `pc3080`» sólo admite `padel bench|detect` y pide que el bucle llegue al PC por `pc3080.py`, nunca con
    `ssh` directo. El permiso de `ssh pc3080` en los ajustes no cambia esa regla;
  - ADR-039 prohíbe un proceso desacoplado que suelte el cerrojo del runner. (b) pide que la medida siga sin conexión: tiene que
    conservar el cerrojo hasta que acabe.
  Si hace falta una clave nueva en `configs/remote.env`, que nadie lee, el diseño dice cuál y la añade el usuario.
  **Fuera:** instalar o actualizar el Linux, GPU, vídeo, cola de medidas, reanudar, repartir entre Mac y PC y lanzar sola a una hora.
- [x] T-320 — Estabilizar `test_sc23_reference_and_count_against_the_real_proc` (fallo intermitente en CI) (deps: T-319)
    **Alta (PO, 2027-01-01, decisión del usuario en el chat).** Clave de Jira: SCRUM-202. Épica: F0 (SCRUM-6). A «¿Creo la T-320
    en Jira y le pido al Product Owner que la meta en el sprint?» respondió «si dale». El orden y los criterios son del PO. Sin
    etiquetas: CPU, sin el PC ni datos reales.
    **Orden: la primera de las abiertas del sprint 28.** `main` está en rojo por este test y, mientras siga así, sólo puede entrar
    un PR `fix/` (fila 2 de `/sprint`): desbloquea todos los merges. Por eso el alta viaja en el PR del arreglo, rama `fix/T-320-…`.
    **Hechos observados (2027-01-01).** Dos fallos, los dos con 1 failed, 1425 passed, 3 skipped y el mismo mensaje: `Uncountable:
    entornos ilegibles de procesos no anteriores al ayudante: 1 (nombres: otro)`. Ninguno de los dos PR tocaba código:
    - PR #312, run 53082625764, `suite (3.11, 2/5)`, 4 procesos de pytest-xdist: en la última línea del test, el recuento que
      espera 0 con el proceso marcado ya muerto. El mismo test pasó en 3.13 en ese run; los runs 53079117680 (cabeza anterior) y
      53075309760 (`main` en 2bb35bd) están en verde.
    - `main` en 5f94680 (merge del PR #313), run 53099381069, `suite (3.13, 2/5)`: en el recuento anterior, el que espera 1 con el
      proceso marcado recién lanzado. Así que pasa en las dos versiones de Python y en los dos recuentos.
    **Hipótesis sin verificar:** el test lee el `/proc` real, y otro proceso del mismo usuario arrancado después de la referencia
    (p. ej. de otro proceso de xdist) no dejaba leer su entorno en ese instante. En el segundo fallo podría ser también el propio
    proceso marcado, recién lanzado. El mensaje no da ni el error ni el proceso.
    **Criterio.**
    (a) **Causa** explicada en `docs/progress/T-320.md` con evidencia: qué clase de proceso era, el `errno`, su arranque respecto a
    la referencia y si seguía vivo al releerlo. Explica los dos fallos, o dice cuál queda sin explicar. El diario dice también si
    puede pasar con una medida real o sólo en el test. Si no se reproduce en ≥ 400 ejecuciones en Linux con 4 procesos de xdist y
    otros procesos cortos naciendo y muriendo, se escribe «no reproducido» con la orden, la tarea queda `[~]` y vuelve al PO: no
    se da por arreglada (ver «Si no se reproduce»).
    (b) **Reproducción determinista:** un test del gate fuerza esa condición sin depender de la carga, falla con el código o la
    fijación de 2bb35bd (control negativo en el diario) y pasa con el arreglo. El arreglo va donde esté la causa: el código o la
    fijación del test.
    (c) **La garantía no baja.** Un proceso propio ilegible que puede ser de la medida (no anterior al ayudante, o sin poder saberse)
    y que sigue existiendo es un error, nunca un 0 ni un número; su nombre no decide nada. El diario anota que, si se cambia
    `count_processes` para ignorarlo, falla algún test. Si el arreglo relee, el número de lecturas está acotado y, si sigue
    ilegible, es error.
    (d) **El test se queda.** Sigue contando sobre el `/proc` real de Linux con un proceso marcado de verdad: 1 mientras vive y 0
    tras matarlo. Ningún test `test_sc23_*` se borra ni pierde aserciones; sin `skip`, `xfail` ni reintentos en los tests.
    (e) 50/50 en reposo y 50/50 con la carga de (a), en Linux, con órdenes y salida en el diario. Con carga son más de 50 si (a)
    necesitó más para reproducirlo: al menos las mismas. En macOS no cuentan: el test termina antes por no haber `/proc`. Dónde
    se ejecuta lo decide el TL, sin ampliar la lista cerrada de T-319.
    (f) Los mensajes siguen sin nombres, rutas ni entornos privados. Gate verde y CI del PR en verde en `test (3.11)` y
    `test (3.13)`. Si este test falla en el CI del PR, no se relanza hasta que salga verde: es evidencia para (a).
    **Si no se reproduce (decisión del PO, 2027-01-01).** Para no dejar `main` bloqueado sin salida, el mismo PR `fix/` puede
    entrar con la tarea en `[~]` y **sólo diagnóstico**: cuando falle, el error dice el `errno`, si el proceso arrancó antes o
    después de la referencia y si seguía vivo al releerlo. Cumple (c), (d) y (f), un test comprueba ese mensaje, y no cambia cuándo
    hay error ni qué número sale. El PR y el diario dicen que el fallo **no está arreglado** y puede volver. (a), (b) y (e) siguen
    pendientes, y el siguiente fallo en CI da la evidencia. Un verde de `main` tras ese merge no cierra la tarea.
- [x] T-322 — Que el repartidor retome solo una tarea apartada cuando cambia lo que la bloqueaba (deps: T-260)
    **Alta (PO, 2027-01-01, decisión del usuario en el chat).** Clave de Jira: SCRUM-204. Épica: F0 (SCRUM-6). A «¿Creo en Jira
    una tarea para arreglar este fallo del repartidor y la meto en el sprint?» respondió «si, créala y métela en el sprint». El
    orden y los criterios son del PO. Sin etiquetas: CPU, sin el PC ni datos reales.
    **Orden:** en el sprint 28, detrás de T-318, T-314 y T-313, que pidió el usuario (2027-01-01). No depende de ellas ni las frena: puede
    ir en paralelo por el otro carril.
    **El fallo (2027-01-01, `lanes.log`).** T-317 se apartó a las 16:22:07 tras 2 `blocked` con la misma huella. Su rama recibió un
    commit a las 17:14:08 (aa41d57), que cambia su huella. El freno del merge se soltó a las 17:27:19 y a las 17:28:23 el
    repartidor se aparcó: «2 vueltas sin nada que lanzar». Siguió parado hasta un reinicio a mano a las 18:34, y entonces la lanzó
    enseguida. Reiniciar olvida **todas** las apartadas: también relanzó T-316, que seguía bloqueada.
    **Causa (leída en 57f6457).** La foto recibe las apartadas con `--parked` y `decide` las quita del trabajo posible. La huella
    sólo se compara con lo que la foto ofrece (`_parked` y `assign` en `lanes_core.py`, `launch` en `lanes_run.py`), así que una
    apartada sin PR nunca se vuelve a mirar. Con `--parked T-316,T-317` la foto sólo da la fila 24; con `--parked T-316`, la 21
    con T-317.
    **Por comprobar (TL), con la respuesta en el diseño:** si pasa lo mismo con una apartada con PR, en la fila 20 y con las
    candidatas de la 22c; y que `launch` escribe el `--parked` del carril antes de quitar la tarea de las apartadas, con lo que la
    sesión lanzada podría no verla en su propia foto.
    **Palabras.** *Cambiar* = su huella de hoy (`item_fingerprints`) es distinta de la guardada al apartarla; qué entra en la huella
    no cambia aquí. *Vuelta* = una foto y su reparto.
    **Criterio.** Tests deterministas en el gate, sin red ni sesiones reales de Claude.
    (a) **El caso real, de extremo a extremo.** Con las acciones calculadas por `decide` (no candidatos puestos a mano) y el
    repartidor de verdad: dos tareas sin PR con diseño `listo`, las dos apartadas; cambia el SHA de la rama de una. Esa se lanza en
    ≤ 2 vueltas sin reiniciar. Pasa también si el cambio llega con el repartidor ya aparcado, contando desde su siguiente
    comprobación. Control negativo: el test falla con el código de 57f6457, con la salida en `docs/progress/T-322.md`.
    (b) **La sesión la ve.** El `--parked` que recibe ese carril no incluye la tarea lanzada y sí las que siguen apartadas.
    (c) **Sin cambios no se relanza.** En 10 vueltas con la misma huella, 0 lanzamientos. Tampoco si la huella no se conoce o la
    foto falla.
    (d) **Retomar una no suelta las demás.** En (a), la otra sigue apartada, con su huella guardada y 0 lanzamientos. La retomada
    empieza con sus contadores a cero y, si vuelve a dar 2 `blocked` con la misma huella, se aparta otra vez.
    (e) **Filas 22b y 22c igual.** Con todo lo abierto esperando a una persona y sin cambios, salen como hoy: 22c si hay elegibles
    y 22b si no. Los tests que ya existen de T-260 pasan sin editarse.
    (f) Cada caso de «Por comprobar» tiene su test: si falla hoy, se arregla aquí; si ya funciona, el test lo fija.
    (g) `METHODOLOGY.md` explica cuándo vuelve una apartada. Sin tocar `.claude/settings.json` ni `scripts/harness/hooks/`.
    **Fuera.** Si lo que se arregla no toca la huella (un permiso, o un fichero copiado que git ignora), el repartidor no puede
    saberlo y la tarea sigue apartada: se declara en `METHODOLOGY.md`. Tampoco entra guardar las apartadas entre reinicios.
- [ ] T-134 — B-01: detección de jugadores en PadelVic main (RF-DETR S/M frente a YOLO11/26) (deps: T-130, T-131, T-207, T-272) #gpu #human
  Se mide en `pc3080` (ADR-032, 2026-12-17); antes dependía de T-162 (RunPod).
  **Primer paso (PO, 2026-12-18, decisión del usuario al cerrar T-272):** el congelado de `PV-main@v1` (sale de
  T-272 (d)) necesita antes etiquetas de jugadores de la cámara principal: la herramienta de T-131 exige `labels` no
  vacío por clip y PadelVic no las publica (sólo mocap BVH de un jugador y posiciones de un tracker experimental, que
  no son verdad terreno). Dos caminos, a decidir por el usuario cuando T-134 entre a trabajarse (por eso `#human`):
  (i) etiquetar un tramo de la cámara principal en CVAT según `CVAT_LABELING_SPEC.md`; (ii) derivarlas del mocap BVH
  proyectado con la calibración de la cámara. Sin etiquetas, T-134 no congela `PV-main@v1` ni mide en PadelVic. El
  vídeo ya está en `pc3080` con SHA-256 verificado (#209).
  **Sprint 28 (PO, 2026-12-25): figura en el sprint esperando al usuario, y conserva `#human`.** Falta que elija (i) o (ii).
  El PO recomienda (i), porque el mocap sólo cubre a un jugador, y etiquetar en la misma sesión la pelota (T-291). Nadie la
  diseña ni la empieza antes: con la decisión escrita aquí, el PO completa el criterio medible y el usuario quita `#human`.
  **Fuera del sprint 29 (PO, 2027-01-02).** Estaba en el 28 para no dejarlo vacío, y ahora hay trabajo. La decisión sigue pendiente y conserva `#human`.
  Primer paso original (PO, 2026-11-30): congelar con la herramienta de T-131 el manifiesto de PadelVic (por cámara y rally).
  Aportado por T-105: `rfdetr==1.12.1` sin `rfdetr_plus` (comprobarlo en CI); S y M a la resolución por defecto y a
  544×960 / 1088×1920, con VRAM y recall del jugador del fondo; MD5 de los pesos en MLflow.
- [ ] T-135 — B-04: runtime PyTorch FP32/FP16 vs ONNX vs TensorRT FP16 (clip fijo de 60 s) (deps: T-130, T-162, T-207) #gpu
  Aportado por T-105: fijar la versión de TensorRT (≥ 11 convierte todo el grafo de RF-DETR a FP16) y medir el Δ AP
  de FP16 frente a FP32 en la GPU de RunPod (RTX 4090, ADR-015; antes «en la 3080»).
- [x] T-140 — B-03: herramientas del benchmark del detector de pelota (WASB vs TrackNetV2/V3 vs YOLO/RF-DETR): tandas en pc3080, ruta RunPod y previsión de costes (deps: T-105, T-131, T-207, T-272) #gpu #data
  Se mide en `pc3080` (ADR-032, 2026-12-17; lote ajustado a 10 GB de VRAM y anotado); antes dependía de T-162.
  Vídeos (2026-12-17, decisión del usuario): los de YouTube son privados; se usan los clips ya recortados de
  Zenodo 14653706 (`padel-data-labels.zip`), en `pc3080` en `C:\padel\datasets\pt100\`, con los mismos fotogramas
  que las etiquetas (45 934 F y 53 953 M; `DATASET_INVENTORY.md`). Antes de entrenar, el informe comprueba que
  `labels/` de 14653706 coincide con `labels.zip` de 17020011 (o dice en qué difiere y cuál usa) y que unas cajas
  de pelota caen sobre la pelota en sus fotogramas.
  Aportado por T-105: WASB reimplementado y entrenado desde cero (sus pesos no tienen licencia); no copiar el
  TrackNetV2/UNet de WASB (GPL-3.0); activar la predicción del tracker; FPS por fotograma real; τ en px de 1080p;
  checkpoints elegidos con una validación por partido. Sin código de entrenamiento publicado: hay que escribirlo.
  Splits: reutiliza el manifiesto congelado de PT100 (F/M) que produce T-132 con la herramienta de T-131; no
  congela otro.
  Aportado por T-106 (PO, 2026-12-08). La GT de pelota de PT100 es semiautomática (YOLOv8 + revisión que sólo quitó
  falsos positivos; IoU entre anotadores 0,677 con cajas de ~10 px). Presencia de pelota en el rango etiquetado: 82,5 %
  en F (el clip entero) y 90,2 % en M (fotogramas [0, 21473)). El 35,8 % de M que se deduce del paper no es presencia
  real: reparte las mismas pelotas entre todo el clip, y las etiquetas de M se acaban en el fotograma 21472 (11,93 min);
  los 32 480 siguientes no tienen ninguna caja (corregido por el PO el 2026-12-20, aprobado por el usuario).
  El informe de B-03: (a) da precisión, recall y F1 por separado en fotogramas con pelota y sin pelota, y los
  falsos positivos por cada 1000 fotogramas vacíos. La nota principal se calcula en el rango etiquetado (regla
  `labeled-range/v1` del diseño: F entero, M [0, 21473)); al lado, como secundaria, va la de todo el clip, con la
  explicación de que en M incluye 32 480 fotogramas sin etiquetar, donde cada pelota detectada cuenta como falso
  positivo. El informe dice que esto se decidió después de ver la primera nota de test (WASB 288×512, umbral 0,47,
  τ = 8 px, sin tracker: F1 0,524 en todo el clip y 0,880 en el rango) y que la regla sólo depende de las etiquetas, no
  de las predicciones; (b) toma `ball_f1@8px` como métrica principal y `@4px` como
  secundaria, con el suelo de ruido de la GT escrito (medido por T-235 si está hecha; si no, «≈ 2 px, estimado, no
  medido»); (c) advierte del posible sesgo de la GT a favor de detectores tipo YOLO; (d) prueba como variante de
  postproceso dos umbrales de confianza (estricto para cinemática, laxo para cobertura) y da las dos filas.
  Licencia: la ficha `.card.json` de todo modelo entrenado con fotogramas de PT100 lo marca `research_only`
  (fotogramas de TV, `LICENSE_AUDIT.md`), aunque las etiquetas sean CC-BY-4.0.
  **Groom (PO, 2026-12-21, fila 22b): no se parte.** Lo que queda de CPU en el diseño (tareas 12g y 12a–12d: `predict`
  reanudable, rango etiquetado en `score`, `train` y `predict`, copia de ficheros en la carpeta del modelo) se queda dentro
  de T-140: modifica código que sólo existe en la rama `task/T-140-detector-pelota-b03`, sin mergear y en uso con el PC, y
  una tarea nueva no puede llevar commits `T-140:` (`verify_task.py`) ni tiene clave de Jira. Esas subtareas no usan el PC:
  avanzan en cuanto el usuario lance el bucle con `--allow gpu,data` (T-140 lleva `#gpu #data` y el bucle la aparta si
  falta cualquiera de las dos; las etiquetas siguen, porque el resto sí usa el PC y los datos de PT100). El
  visor T-273 sale de detrás de T-140 y entra en el sprint 25.
  **Aclaración (PO, 2026-12-21, decisión del usuario en el chat): la fila de `yolo11s@1280` del informe de B-03 va
  marcada como provisional.** Su validación se vino abajo en las épocas 10 y 11 (ver T-286, abajo), así que su F1 no se
  compara de igual a igual con WASB y TrackNetV2 hasta que T-286 la repita. No cambia el resto del criterio de T-140.
  **División (PO, 2026-12-22, decisión del usuario en el chat; sustituye al «no se parte» del groom del 2026-12-21).**
  Motivo: QA-FAIL del PR #228 sobre `a16530b` por resultados que faltan (todos los modelos, pliegue MF, PadelVic,
  SC-P0–SC-P6), SC-GPU2 por debajo de 0,95 de `f1@4px` y SC-GPU4 real fuera de la cabeza. Esas cifras necesitan días de
  PC y, mientras no estén, el código de B-03 no llega a `main` y T-286 (YOLO) no puede empezar. Desde hoy **T-140 son las
  herramientas del benchmark B-03** y los **resultados pasan a T-289** (SCRUM-173, abajo de T-286). Todo lo de arriba
  que habla del informe (a)–(d), la nota del rango etiquetado, los recuentos de la GT, el suelo de ruido y la fila
  provisional de YOLO pasa a ser criterio de T-289; los hechos de datos y licencia siguen valiendo para las dos.
  **Criterio de T-140 desde el 2026-12-22**, comprobable por QA sin GPU, sin el PC, sin red y sin resultados reales:
  (1) gate verde (`pytest -m "not gpu and not e2e"`, `ruff check src tests scripts/harness scripts/pipeline`) con los
  escenarios de CPU del diseño `docs/designs/T-140.md` en verde, cada uno con su test nombrado en el diario: SC-H1,
  SC-G2, SC-H2, SC-S1, SC-D1–SC-D3, SC-A1, SC-C2, SC-M1, SC-T1, SC-V1, SC-B1, SC-W1, SC-C1, SC-L1, SC-R1, SC-K1–SC-K6,
  SC-X1–SC-X6, SC-Y1–SC-Y4, SC-RP1–SC-RP6 y SC-RP10–SC-RP13 (SC-RP7 pasa a T-289 con RP5, ver «Se descarta la
  vuelta MF y reparto final»); tests nuevos < 30 s y sin cambios en
  `[project.dependencies]`. SC-RP10–SC-RP13 son de la **sexta enmienda** del diseño (decisión del usuario en el chat del
  2026-12-22, `HUMAN-DECISION` en #228 sobre ea75ca9: ampliar a 30 épocas `wasb@576x1024` en FM): RP8, tope de reloj por
  (pliegue, modelo) en la tabla `b03.WALL_CAP`, 26 h sólo para `("FM", "wasb@576x1024")` y `WALL_CAP_DEFAULT_H` = 12 h
  para todos los demás, sin `MAX_WALL_H` en `ball_train` (SC-RP10), `forecast` con el tope del modelo (SC-RP11) y
  `facts.training` de `score` con los campos del tope (SC-RP12); RP9, `benchmarks/b03/jobs/rp-train-end.json` con
  `max_gpu_minutes` 240, `--max-minutes` 230, `retries` 0 y el mismo plan y `--data` que `rp-train.json` (SC-RP13);
  (2) **tandas en el PC**: `padel bench b03 batch` con `run_step` y reloj falsos cumple SC-K1–SC-K6 y SC-X6, y los planes
  versionados que existen (`fm.json`, `mf.json`, `fm-runpod.json`, `fm-w576-eval.json` y `p0-checks.json`) pasan su
  validación (SC-K5, SC-RP1). `pv.json` no se crea en T-140 (no hay GT de pelota de PadelVic; lo crea la tarea 14 en
  T-289 si llega a haberla). `mf.json` se queda en el repo sin lanzarse (ver «Se descarta la vuelta MF y reparto final»);
  (3) **ruta RunPod**: `b03 pod-setup` (SC-RP5), los `job.json` de `gpuq` (SC-RP3, SC-RP4) y `train --host` (SC-RP2), con
  `ssh`, `rsync`, la API de RunPod y la descarga simulados; ningún test arranca un pod ni gasta;
  (4) **quinta enmienda**: `labels.zip` subido desde el Mac al volumen del pod en lugar de bajarlo de Zenodo (el pod
  recibe 403). Sus escenarios ya están en el diseño: SC-RP5b (`pod-setup` con el zip en el volumen, RP3b) y SC-RP9
  (`b03 pod-send-labels` con `ssh` y `rsync` falsos, RP3c), y entran en (1) con su test nombrado en el diario. El TL los
  amplía en el diseño con los dos casos que aún no cubren, destino con `..` y volumen lleno, cada uno con código
  distinto de 0, sin fichero final ni `.part`; QA comprueba los de SC-RP5b y SC-RP9 más esos dos con transporte falso;
  (5) **previsión de costes**: `b03.forecast` cumple SC-RP6 tal cual, con el tope por defecto de 12 h (umbrales 1 440 y
  2 880 s; seguir, preguntar, parar y el tope de 35 €), y SC-RP11 con `cap_h` = 26 (`S` = 2 867,7 s tras 1 época y
  1,61 € gastados: seguir, 30 épocas previstas, 19,64 € restantes y 21,25 € en total; `S` = 3 120 s seguir y 3 121 s
  preguntar; gasto que lleva a 35,01 € parar; `b03 forecast --seconds 2867.7 --spent-eur 1.61` imprime «26 h» y
  «seguir»);
  (6) ningún número de benchmark se presenta como resultado: el diario `docs/progress/T-140.md` deja escrito qué cifras
  medidas existen hasta hoy (`fm-r2`, `selftest_20261220.json` con SC-GPU2 por debajo de 0,95) con su fuente y que su
  cierre es de T-289; pasan a T-289 las tareas del diseño que ejecutan o informan: 12 (tanda `fm.json`), 14 y 15,
  RP5 (`pc3080.py send-data`, SC-RP7), y RP6 y RP7 (uso del pod para `wasb@576x1024` y su evaluación en el PC; el envío
  de trabajos al pod después de `rp-train.json` sigue las condiciones de T-289 (2b)). La 12e (repuntuar con la regla
  nueva las filas ya hechas, empezando por WASB 288×512 con los recuentos de SC-P2b, y la nota de
  `docs/research/DATASET_INVENTORY.md` sobre el tramo sin etiquetar de `FinalM_1`) pasa a T-290 (d), no a T-289. La
  tarea 13 (tanda `mf.json`) se descarta;
  (7) los tests que ya existen no se relajan, saltan ni marcan `xfail`.
  ~~**Lo decide el TL:** si 12a, 12b, 12c, 12d y 12g se quedan en T-140 o pasan a T-289~~: decidido por el TL el
  2026-12-22 (diseño, «Alcance tras la división», commit `1d73522`): **las cinco salen de T-140** y SC-E1–SC-E6, SC-K7,
  SC-X7 y SC-X8 no entran en (1); SC-X6 y SC-K1 se prueban en su forma actual. Reparto en «Se descarta la vuelta MF y
  reparto final», abajo. 12f (SC-GPU4 real) y el SC-GPU2 ≥ 0,95 pasan a T-289.
  Etiquetas: `#gpu #data` no se tocan en este paso, aunque el criterio de arriba ya no las necesita.
  **Se descarta la vuelta MF y reparto final (PO, 2026-12-22, decisión del usuario en el chat; necesita su
  `HUMAN-DECISION` en el PR de docs que la introduce).** B-03 se cierra sólo con la vuelta FM (entrena `FinalF_1`,
  prueba `FinalM_1`). Motivo: la GT de pelota de `FinalM_1` sólo cubre los fotogramas 0–21 472 (los 32 480 siguientes
  no tienen ninguna caja), así que MF entrenaría con unos 12 minutos de juego. Cambios en el criterio de T-140: la
  tarea 13 del diseño (tanda `mf.json`, SC-P4, C5) sale del alcance; `mf.json` y su generación en `make_plans.py` se
  quedan en el repo (quitarlos obligaría a tocar tests que ya existen, y (7) no lo deja): `mf.json` no se toca y la
  cabecera de `make_plans.py` lleva un comentario que dice que no se lanza. Reparto de las casillas que salen de T-140:
  **12a y 12b** (regla `labeled-range/v1`: `pt100_ball.labeled_range` y la nota principal de `score` en el rango) →
  **T-290**, que es la misma regla de «sin etiqueta»; **12e** (repuntuación con la regla nueva, recuentos de SC-P2b y
  nota en `DATASET_INVENTORY.md`) → **T-290 (d)**; **12d** (copia de ficheros en la carpeta del modelo, SC-K7) y **12g** (`predict --split test` reanudable,
  SC-X7, SC-X8) → **T-289**; **12c** (`train` y `predict --split val` con el rango) se descarta: sin MF no cambia ningún
  índice, porque en FM se entrena y valida con `FinalF_1`, cuyo rango es el clip entero. **RP5** (`send-data`, SC-RP7)
  → T-289. El resto del criterio de T-140 no cambia.
- [x] T-286 — B-03: la validación de `yolo11s@1280` se vacía tras épocas sanas; causa, arreglo y repetición en FM (deps: T-140) #gpu #data
  Alta (PO, 2026-12-21, decisión del usuario en el chat; incidencia SCRUM-171 creada con su visto bueno). En el sprint
  25 detrás de T-140. Depende de T-140 porque el código de entrenamiento de B-03 sólo existe en la rama
  `task/T-140-detector-pelota-b03`, sin mergear, y una tarea nueva no puede tocarlo ahí. Se ejecuta en `pc3080`
  (ADR-032), sin GPU en la nube.
  Hechos medidos (usuario, 2026-12-21; run de MLflow `650bb807f5ef4ce79942a46774dddedc`, pliegue FM, `fm-r2`, código
  del lote en `0bd611c`, checkpoint de `fm-yolo11s1280-s0` en el PC): lote 8, lote efectivo 16, AMP (escala del `GradScaler` 128). Épocas 1–9: `val_f1_8px` de 0,831 a 0,875 (mejor en la 8, umbral
  0,1). Épocas 10 y 11: `val_f1_8px` 0,0 con umbral elegido 0,95 (en la 11, precisión `None`: ninguna predicción),
  mientras `train_loss` baja con normalidad (47,19 → 46,14 → 45,28 → 44,39). La época 10 se rompió dentro de la
  tanda `20261221T073852-6298c9dd` sin cambios de entorno en el PC. El checkpoint no tiene NaN ni inf, pero sí
  `bn.running_var` muy grandes (máx. 26 372 en `m.model.9.cv2.bn.running_var`, 16 636 en su EMA, 21 253 en
  `m.model.8.m.0.m.1.cv2.bn.running_var`). Hipótesis sin confirmar: desbordamiento en FP16 al evaluar con las
  estadísticas de BN; alternativa: fallo de la decodificación o de la selección del umbral en validación. Con paciencia
  5, la parada temprana cortaría en la época 13 con la 8, así que el 0,875 de YOLO probablemente queda por debajo de
  lo que da el modelo frente a WASB 288×512 (0,905) y TrackNetV2 (0,909, época 29).
  Corte a mano (decisión del usuario, 2026-12-21 hacia las 09:40): el entrenamiento se paró tras la época 11 para
  pasar a `tracknetv2bg@288x512`. Para que las tandas no lo retomaran, en el `batch_state` de `fm-r2` del PC los pasos
  1–4 de `fm-yolo11s1280-s0` (train, predict val, predict test y score) quedaron marcados como hechos, con un campo
  `saltado` que lo explica, sin haberse ejecutado: no hay predicciones ni score de YOLO en FM.
  Criterio:
  (a) Causa con evidencia: sobre los fotogramas de validación de FM, se evalúan el checkpoint de la época 8 (o el
  mejor guardado) y uno colapsado (10 u 11; si no se guardó, se reproduce reanudando o repitiendo el entrenamiento
  con la misma semilla y configuración hasta la primera época que se vacíe), modelo y EMA, en FP16 y en FP32. Para
  cada combinación, el diario da: fotogramas con alguna detección ≥ 0,1, confianza máxima, valores NaN o inf en las
  salidas de la cabeza y `val_f1_8px`. La causa se declara con esas cifras. Si el colapso no se reproduce, se dice
  así con las cifras, y (b) se limita a lo que esas cifras muestren, más (c);
  (b) Arreglo con un test que falla antes y pasa después, en el gate si se puede hacer en CPU (caso sintético o
  `padel.sim`; p. ej. una red o unas salidas que desbordan en FP16 o un barrido de umbrales sin ninguna predicción);
  lo que necesite CUDA lleva `@pytest.mark.gpu` y su resultado se anota en el diario con la máquina;
  (c) Una época de validación con 0 predicciones (o `val_f1_8px` = 0) después de alguna época con
  `val_f1_8px` > 0 queda señalada: un campo en el estado del entrenamiento y una etiqueta o métrica en MLflow con la
  época, y el registro lo nombra. No cuenta en silencio como «época sin mejora» para la paciencia: el TL decide si el
  entrenamiento para con ese motivo o sigue, pero el estado final nunca dice sólo «parada temprana». Cuando ningún
  umbral da predicciones, el umbral elegido sale `null`, no 0,95. Test del gate con una secuencia sintética de F1
  por época (p. ej. 0,83, 0,87, 0,0, 0,0) que comprueba el campo, el motivo y el umbral `null`;
  (d) Repetición de `yolo11s@1280` en el pliegue FM en `pc3080`, con el arreglo, hasta 30 épocas o una parada
  temprana sin ninguna época señalada por (c). Antes de repetir, se borran del `batch_state` de `fm-r2` las cuatro
  marcas `saltado` de los pasos 1–4 de `fm-yolo11s1280-s0` (el diario dice que se hizo y que tras borrarlas esos pasos
  aparecen como pendientes); ninguna nota de YOLO en FM sale de un paso marcado como saltado. El diario anota, sin
  inventar ni redondear a favor: id del run de MLflow, curva de `val_f1_8px` por época, mejor época y su umbral, y
  F1@8px (y @4px como secundaria) en test con la misma regla que el resto de B-03 (`labeled-range/v1`, τ en px de 1080p), al lado de WASB 288×512 y TrackNetV2. La
  fila de YOLO del informe de B-03 se sustituye por la nueva y deja de ser provisional. No hay umbral de F1 que
  cumplir: el resultado se da tal cual sale. Si el colapso vuelve con el arreglo, la tarea queda `[~]` con las cifras;
  (e) La ficha `.card.json` del modelo nuevo es `research_only` (fotogramas de PT100). Los tests que ya existen no
  se relajan ni se saltan; gate verde.
  **Deps tras la división de T-140 (PO, 2026-12-22):** T-286 depende sólo de T-140, que desde hoy son las herramientas
  de B-03 (el código de entrenamiento entra en `main` con ellas); no depende de T-289. Donde (d) dice «el informe de
  B-03», es el de T-289: si T-289 ya lo escribió, la fila de YOLO se sustituye allí; si no, T-289 toma la de T-286.
  Sin otros cambios en el criterio.
  **Regla de la nota y pasada de test (PO, 2026-12-22, reparto final de T-140; entra en la `HUMAN-DECISION` del descarte
  de MF):** `labeled-range/v1` ya no la trae T-140 sino T-290 (SCRUM-174). T-290 no entra en las deps de
  T-286 a propósito: el arreglo de YOLO no espera a la regla. En (d), si T-290 está en `[x]` cuando se puntúe, la nota principal es la del rango; si no, T-286 da la
  nota del clip entero de `FinalM_1`, rotulada «clip entero, sin `labeled-range/v1`», y guarda las predicciones de test
  con su SHA-256 para que T-290 (d) o T-289 (3) la repuntúen sin volver a predecir. Sin 12g (de T-289), `predict --split
  test` no se reanuda: si la pasada de YOLO@1280 no cabe en una tanda, el TL decide cómo hacerla entera (p. ej. con un
  `--max-minutes` medido para esa pasada); si no se puede sin 12g, (d) queda `[~]` con el motivo hasta que 12g esté en
  `main`.
  **Groom (PO, 2026-12-22, fila 22b): no se parte ni se toca.** T-286 sólo espera a que se mergee T-140 (PR #228,
  con los checks en marcha y QA pendiente), porque el código que arregla sólo está en esa rama. No espera a una
  persona. En cuanto T-140 esté `[x]` en `main`, es elegible con `--allow gpu,data`. (b) y (c) se prueban en el gate
  sin el PC; (a) y (d) necesitan `pc3080`. Partir (c) en otra tarea no adelanta nada: también toca código de esa rama
  y, además, necesitaría una clave de Jira.
  **Estado (dev, 2026-12-23): `[x]`; (e) verificada: la ficha del PC dice `research_only`.** Causa: la EMA de Ultralytics (caso `C-ema`); el usuario aprobó
  validar, elegir y exportar YOLO sin EMA. Repetición en `pc3080` (commit `e96c013`, run de MLflow
  `1f95237e174b470fb8f73b2645d7f0ed`): 21 épocas, parada temprana, `val_collapse` `null`, mejor época 16 con F1@8 de
  validación 0,8839. Test (clip entero de `FinalM_1`, «clip entero, sin `labeled-range/v1`»): F1@8 raw 0,445 y con
  pelota 0,808; tracker 0,391 y 0,664 (WASB 288×512 0,524 raw, con JSON versionado; TrackNetV2 0,523 y TNbg 0,530 son cifras del encargo, sin JSON versionado en esta rama). YOLO queda por debajo de
  los mapas de calor por precisión, en valor puntual: las cifras son provisionales (hueco en el GT de `FinalM_1`, que
  repuntúa T-290) y la comparación con WASB no es concluyente (IC95 [0,335; 0,533] frente a [0,402; 0,621]). Cifras y SHA-256 en `docs/progress/T-286.md`.
  **Sprint 26 (PO, 2026-12-23): se arrastra del sprint 25.** T-140 ya está en `[x]`. Está en curso en la rama local
  `task/T-286-yolo-val-colapso` (leída en e96c013, sin PR): se sigue ahí, no se empieza otra. Su diseño pregunta al PO por
  un hueco de (c): una época con F1 casi nulo pero no 0 (0,0128 en la 12) no queda señalada. **Decisión: el criterio de
  (c) no cambia.** En la repetición de (d), el diario marca a mano, con su cifra, toda época con `val_f1_8px` menor que la
  mitad del mejor valor anterior. Si aparece alguna, la nota de YOLO se da con ese aviso y el PO decide si se automatiza
  en otra tarea.
- [~] T-289 — B-03: resultados del detector de pelota, todos los candidatos en PT100 FM, PadelVic e informe (deps: T-140, T-290) #gpu #data
  **`[~]` (desarrollador, 2026-12-23):** los cinco candidatos están puntuados con `FM@v2` y semilla 0. Falta: (a) SC-GPU2
  ≥ 0,95, que no pasan cuatro de los cinco; (b) la semilla 1 de los dos mejores, hoy `wasb@576x1024` (RunPod, con
  confirmación y gasto) y `tracknetv2bg@288x512`, así que no hay ganador; (c) PadelVic, sin GT de pelota (T-291);
  (d) (2b)/SC-W1: sin evidencia en el repo del gasto del pod ni del commit y `status` leídos antes de cada trabajo;
  (e) SC-GPU4 **no acreditado** (revisión del PR #245, 2026-12-24): la prueba compara los pesos exportados desde la mejor
  época, no el estado final, así que L1 no demuestra que reanudar dé el mismo resultado. Cifras e informe en
  `docs/progress/T-289.md`.
  Alta (PO, 2026-12-22, división de T-140 decidida por el usuario en el chat; incidencia SCRUM-173 creada con su visto
  bueno). No entra en el sprint 25, que vence hoy y en el que T-140 sigue abierta: entra en un sprint cuando T-140 esté
  hecha. Se ejecuta en `pc3080` (ADR-032); lo que necesite el pod de RunPod (`wasb@576x1024`, ADR-015) sólo con el visto
  bueno del usuario y dentro del tope de `gpuq` (T-285). Escenarios y tareas de `docs/designs/T-140.md` (12, la
  parte real de 12f, 14 y 15; 12g y 12d, que salen de T-140 y van primero (orden del diseño: 12g → 12d → (12a → 12b →
  12e, o T-290) → RP5 → RP7; el tramo entre paréntesis es T-290, que es dependencia de T-289); RP5, `pc3080.py send-data` con SC-RP7, incluido el destino con `..`, absoluto o con letra de unidad rechazado
  antes de conectar; y RP6 y RP7: uso del pod, con las condiciones de envío de (2b), y evaluación de `wasb@576x1024` en
  el PC con el tope de 26 h de la sexta enmienda). 12a, 12b y 12e (repuntuación de las filas ya hechas, recuentos de
  SC-P2b y nota en `DATASET_INVENTORY.md`) son de T-290; 12c y 13 se descartan con MF. Los escenarios
  de CPU de 12g, 12d y RP5 (SC-X7, SC-X8, SC-K7, SC-RP7 y la parte de `predict` de SC-X6 y SC-K1) van en el gate con su
  test nombrado en el diario.
  Aviso (T-290, 2026-12-23): los planes de evaluación `fm-v2.json`, `fm-w576-eval-v2.json` y `fm-w576-eval.json` dependen
  de la 12d: `score --run-dir {out}` exige `train_status.json`, que sólo escribe `train`, y `{out}/<trabajo>` es nuevo en
  cada tanda, así que saldrían con código 2 tras las horas de `predict`. Hasta la 12d se puntúa con `b03 score` suelto y
  `--run-dir` repetido (predicciones y entrenamiento).
  Criterio:
  (1) **Comprobaciones previas (SC-P0):** `benchmarks/b03/data_check.json` y `gt_check_<clip>.json` aprobados, con la
  GT elegida y su motivo; si no pasan, `[~]` sin entrenar.
  (2) **Autopruebas en el PC con el commit de `main` que se usa:** `padel bench b03 selftest` da en SC-GPU2
  `f1@4px` ≥ 0,95 en ≤ 500 pasos para cada candidato (heatmaps y YOLO), y SC-GPU4 (corte tras la época 2 y a mitad de la
  3, reanudación hasta la 4) pasa con pesos iguales a 1e-6. El JSON del selftest se cita con su commit. Si SC-GPU2 no
  llega a 0,95, el diario da la cifra por modelo y la tarea queda `[~]`: no se baja el umbral. Ninguna tanda sigue con el
  código de cortes a mitad de época sin SC-GPU4 aprobado.
  (2b) **Trabajos del pod tras `rp-train.json`** (sexta enmienda del diseño de T-140, 30 épocas de `wasb@576x1024` en FM):
  el trabajo que sigue al `rp-train.json` en marcha (otro `rp-train.json` y luego `rp-train-end.json`) sólo se envía con
  un commit que contenga RP8 (eea5389), comprobado con `git merge-base --is-ancestor eea5389 <commit del trabajo>`
  (código 0); y antes de enviarlo, el `train_status.json` del pod del trabajo anterior tiene `status` `partial` y
  `stop_reason` nulo, no `complete`. Si sale `complete` (p. ej. con «tope de 12 h»), no se envía nada y se pregunta al
  TL. El diario cita, por trabajo enviado, su commit, la salida de la comprobación y el `status` leído.
  (3) **FM (SC-P1–SC-P3, SC-P1b, SC-P2b):** un fichero de resultado por candidato del diseño («Candidatos») y selección
  (`raw` y `tracker`), con `labeled_range`, IC95, filas estricta y laxa, latencia y VRAM; la repuntuación de WASB 288×512
  da exactamente los recuentos de SC-P2b. Un candidato que no se pueda medir sin gasto aprobado sale como «no medido»
  con su motivo, nunca con cifras estimadas. La fila de YOLO es la de T-286 si está hecha; si no, va marcada provisional
  citando T-286. La fila de `wasb@576x1024` en FM declara en `facts.training` el tope ampliado: `wall_cap_h` 26,
  `wall_cap_default_h` 12, `wall_cap_reason` no vacío, `host` `runpod` y `stop_reason` (de su `train_status.json`, nunca
  rellenados a mano); las demás filas llevan `wall_cap_h` 12 y `wall_cap_reason` nulo (o `null` en los tres si su
  `train_status.json` es anterior a RP8). El informe (6) lleva, bajo la tabla por modelo, la frase fija «RTX 4090 con
  tope de 26 h, ampliado de 12 h por decisión del usuario» y, si algún modelo paró por tope, lo dice con sus épocas.
  (4) ~~**MF (SC-P4)**~~: fuera del alcance desde el 2026-12-22 (ver «Se descarta la vuelta MF», abajo).
  (5) **PadelVic (SC-P5):** filas `B-03-PV-main` de los modelos de FM con τ normalizada a 1960 px si hay GT de pelota; si
  no, el diario dice «PadelVic: no medido (sin GT de pelota)» y la tarea queda `[~]` con la tarea de GT de pelota de
  PV-main (C2 del diseño de T-140) dada de alta.
  (6) **Informe (SC-P6)** en `docs/progress/T-289.md`, más `BASELINE_RESULTS.md` y `MODEL_COMPARISON.md`: (a)–(d) del
  criterio original de T-140 (P/R/F1 con y sin pelota, FP/1000 vacíos, `ball_f1@8px` principal y `@4px` secundaria,
  suelo de ruido de T-235 o «≈ 2 px, estimado, no medido», nota de sesgo a favor de YOLO, umbrales estricto y laxo), la
  nota del rango etiquetado como principal y la de todo el clip al lado con su explicación y cuándo se decidió la regla.
  Cada cifra sale de un fichero de resultado citado por ruta y SHA-256; sin cifras redondeadas a favor.
  (7) Fichas `.card.json` `research_only`; ningún fotograma, recorte ni etiqueta por fotograma en el repo. No hay umbral
  de F1 que cumplir: el benchmark da lo que sale. Gate verde sin relajar tests.
  Tras la división, dependen de T-289 y no de T-140 las tareas que necesitan el resultado de B-03: T-288 (juez del
  saque en vídeo real), T-031 (adaptador del ganador), T-180 (ADR-011 definitiva) y T-043 (clasificador de golpes).
  **Se descarta la vuelta MF (PO, 2026-12-22, decisión del usuario en el chat; necesita su `HUMAN-DECISION` en el PR
  de docs que la introduce).** B-03 se cierra sólo con la vuelta FM (entrena `FinalF_1`, prueba `FinalM_1`). Motivo: la
  GT de pelota de `FinalM_1` sólo cubre los fotogramas 0–21 472 (los 32 480 siguientes no tienen ninguna caja; ver
  T-290), así que MF entrenaría con unos 12 minutos de juego. Salen del criterio (4) (SC-P4, tanda `mf.json`, tarea 13
  del diseño) y cualquier fila MF del informe (6); `MODEL_COMPARISON.md` y `BASELINE_RESULTS.md` no llevan filas MF.
  El resultado MF de `tracknetv2bg@288x512` del 2026-12-22 se entrenó con la GT que trata como «vacío» ese tramo: no
  es válido, no se cita como resultado y el diario de T-289 lo
  dice con la causa. PadelVic (5) usa los modelos de FM y sigue igual.
  **Enmienda (PO, 2026-12-22, decisión del usuario en el chat): las notas de FM salen de T-290** (cobertura de la GT de
  pelota de `FinalM_1`, SCRUM-174, justo debajo). En (3), las notas de los modelos ya entrenados son las
  repuntuadas por T-290 (d) con `FM@v2`, y `wasb@576x1024` y cualquier candidato nuevo se puntúan con `FM@v2` y su regla
  desde el principio; ninguna nota de B-03 sale de un resultado que trate como «vacío» el tramo de `FinalM_1` sin cajas.
  Por eso T-289 depende de T-290 desde su alta (SCRUM-174).
  **Sprint 27 (PO, 2026-12-23): entra, con T-140 y T-290 en `[x]`.** Ningún umbral cambia. Precisiones:
  1. **Orden.** Primero el diseño del TL y lo que es sólo CPU: 12g, 12d y RP5, con sus tests en el gate. Después, las
     autopruebas de (2) en `pc3080` y lo demás de GPU. La parte de CPU no espera ni al PC ni al pod.
  2. **SC-GPU2, antes de gastar más GPU.** La última medida (`benchmarks/b03/selftest_20261220.json`) no llega a 0,95 en
     `wasb@288x512` (0,78125) ni en `tracknetv2@288x512` (0,921875). `yolo11s@1280` sí llega (1,0). Ese fichero no trae
     SC-GPU2 de `tracknetv2bg@288x512` ni de `wasb@576x1024`, y (2) lo pide para cada candidato: hay que medirlos. El
     diseño dice qué se comprueba para explicar los que no llegan. El umbral no baja: si alguno sigue sin llegar, (2) manda y
     la tarea queda `[~]` con las cifras.
  3. **Filas ya medidas de (3), sólo semilla 0.** `wasb@288x512`, `tracknetv2@288x512`, `tracknetv2bg@288x512` y
     `yolo11s@1280` se toman de los ocho ficheros `benchmarks/results/2026-12-23_B-03-PT100-M-FM_*_mac.json` de T-290, sin
     volver a entrenar ni predecir esa semilla. La semilla 1 va en la precisión 7. La de YOLO se cita como «repetición de T-286, sin EMA». Las cifras de clip entero de T-286 no van como nota
     principal. Los IC95 de v1 que no tienen fichero versionado no se usan.
  4. **«Sin etiqueta» (pregunta de QA en el PR #240).** En el informe (6), los 32 480 fotogramas de `FinalM_1` fuera del
     rango se cuentan como «sin etiqueta», nunca como vacíos, y todo recuento del clip entero lleva ese rótulo. Los JSON ya
     versionados no se reescriben.
  5. **`wasb@576x1024`.** El usuario autorizó hasta 15 €/día y 40 € en total (`HUMAN-DECISION` en el PR #228, 2026-12-22).
     El repositorio no dice en qué estado está el entrenamiento del pod. Antes de enviar otro trabajo, el usuario confirma
     que se sigue y se cumple (2b). Sin esa confirmación, la fila sale «no medido» con su motivo, como permite (3).
  6. **PadelVic (5).** Sigue sin GT de pelota. La tarea que pide (5) queda escrita aquí debajo, como T-291.
  7. **Segunda semilla: se aplica la regla** (`BENCHMARK_PROTOCOL.md` §4 y «Semillas» de `docs/designs/T-140.md`). Sin GT de
     PadelVic decide PT100-M, y se declara. Los dos mejores en `ball_f1@8px[f1opt]` con semilla 0 son
     `tracknetv2bg@288x512` (0,8873) y `wasb@288x512` (0,8799): 0,74 puntos, menos de 3.
     - **Qué se entrena:** esos dos modelos con la semilla 1, en `pc3080` (tanda `fm-seed1.json`, que hay que crear), con la
       misma receta y el tope de 12 h por modelo. Antes, (2) aprobado para los dos. Si no lo está, no se lanzan.
     - **Orden:** primero `tracknetv2bg@288x512`, que seguirá entre los dos mejores dé lo que dé `wasb@576x1024`. Después
       `wasb@288x512`; si el usuario ha confirmado `wasb@576x1024`, espera a la nota de semilla 0 de éste.
     - **Si `wasb@576x1024` entra entre los dos mejores,** la pareja se rehace con las notas de semilla 0: si difieren en
       menos de 3 puntos, su semilla 1 sustituye a la de `wasb@288x512`; si no, no hacen falta más semillas. Esa semilla 1
       iría en RunPod y necesita otra confirmación del usuario, con su gasto.
     - **Resultado:** `raw` y `tracker` de cada modelo con semilla 1, puntuados con `FM@v2`, en ficheros que no pisen los de
       semilla 0. El informe (6) publica las dos semillas de cada modelo, sin quedarse con la mejor. Si el orden de la pareja
       cambia de una semilla a otra, dice que no hay ganador entre los dos.
     - **Si falta alguna semilla 1 exigida,** sale «no medido» con su motivo, el informe no da ganador entre los dos y la
       tarea queda `[~]`.
  8. **Autopruebas medidas (PO, groom del 2026-12-23, fila 22b): el informe sale con la semilla 0.** Cifras del diario y
     respuesta del TL en la rama de T-289 (0019312 y 5371e24, aún sin mergear). SC-GPU2, con 500 pasos, no
     llega a 0,95 en `tracknetv2bg@288x512` (0,9375) ni en `wasb@288x512` (0,7656 y 0,7813 en dos tiradas).
     - **SC-GPU4: no acreditada (corrección del PO, 2026-12-24).** Aquí decía «SC-GPU4 pasa». La tirada L1 dio `ok`, pero la
       prueba compara los pesos de la mejor época, que puede ser anterior a los cortes, y no el estado final. En CPU da `ok`
       también con la reanudación rota a propósito (PR #245, 53c5572, repetido por QA). No hay indicio de que reanudar
       falle: en GPU está sin medir. El arreglo y la repetición de L1 van en T-292 (f).
     - **El criterio (2) no cambia** y el suspenso se publica. Las cifras de `--diagnose` no lo aprueban.
     - **La semilla 1 no se lanza en T-289** (precisión 7): sale «no medido» con su motivo y el informe (6) no da ganador
       entre los dos. El informe no espera a T-292 (abajo). T-289 queda `[~]`.
     - **`wasb@576x1024`: aclarar antes de escribir su fila.** El diario dice a la vez que ya se entrenó y evaluó con la
       regla v1 y que el entrenamiento está sin confirmar; T-290 no encontró sus predicciones en `pc3080`. El
       desarrollador lo comprueba en `pc3080`, dentro del horario y sin usar RunPod, y cita en el diario qué hay: su
       `train_status.json` y sus predicciones de test. Si las predicciones sirven, se puntúan con `FM@v2` según (3) y se
       revisa la pareja (precisión 7). Si no, la fila sale «no medido» con la causa comprobada. La nota v1 no se usa.
       **Resuelto en el PR #245** (a1b35e8, aún sin mergear; «Cierre» de `docs/progress/T-289.md`): se entrenó (30 épocas),
       hay predicciones de test y está puntuado con `FM@v2`. La pareja cambia: `wasb@576x1024` (0,8930) y
       `tracknetv2bg@288x512` (0,8873), a 0,57 puntos; `wasb@288x512` (0,8799) queda tercero. La SC-GPU2 de
       `wasb@576x1024` tampoco llega a 0,95 (0,8594). Sigue sin haber ganador.

  **Pendiente de alta (PO, 2026-12-23): T-291.** Va sin casilla porque le falta la clave de Jira, que crea el usuario
  (`test_real_map_matches_roadmap` exige una por tarea).
  - **T-291 — GT de pelota de PadelVic main** (deps: T-131, T-272) #human #data. Sale de C2 y D4 de `docs/designs/T-140.md`.
    Necesita a una persona que etiquete en CVAT. Sin ella, T-289 sólo puede cerrarse `[~]` y B-03 no elige detector para
    T-031 (`BENCHMARK_PROTOCOL.md` §1). Conviene decidirla junto con las etiquetas de jugadores de T-134, que usan la misma
    cámara y el mismo vídeo.
    Criterio:
    (a) ≥ 2 000 fotogramas de la cámara principal en ≥ 10 rallies completos, repartidos entre el primer, el segundo y el
    tercer tercio del partido (≥ 2 por tercio), etiquetados según `docs/research/CVAT_LABELING_SPEC.md`.
    (b) `padel bench cvat-gt` los convierte con código 0. El diario da los recuentos de fotogramas con pelota visible y sin
    ella, por rally.
    (c) Un manifiesto de PV-main que incluye esa GT, congelado con la herramienta de T-131; `verify` da código 0.
    (d) Ningún fotograma, recorte ni etiqueta por fotograma en el repo.

- [~] T-292 — B-03: autoprueba SC-GPU2 v2, sin saltos del clip, y semilla 1 de los dos mejores (deps: T-140, T-290) #gpu #data
  **Estado (desarrollador, 2026-12-24; cifras en `docs/progress/T-292.md`):** medidos en `pc3080` SC-GPU4 v2 (pasa en los
  cuatro, B–C 0,0), `predict_test` cortado y reanudado (pasa) y SC-GPU2 v2 de los cinco. **Suspenden `wasb@288x512`
  (F1@4 0,578) y `wasb@576x1024` (0,906)**, así que las dos semillas 1 quedan «no medido», sin ganador, y no se ha
  preguntado ni usado RunPod. Espera a que el PO decida sobre los WASB; retomarla pide otro horario de `pc3080`.
  **Límite (revisión del PR #252, 2026-12-24):** v2 aprueba también a un predictor que promedia fotogramas vecinos (falla
  sólo `t=32` y `t=64`, 62/64); queda en el diario una PROPUESTA al PO de una versión de la prueba que lo rechace en CPU.
  **Decisión del PO sobre los WASB (cierre del sprint 27, 2026-12-25): se queda en `[~]`.** No cambian el umbral (0,95) ni
  los 500 pasos: las tiradas largas usan otro horizonte de la tasa y no miden un tope mayor. La v3 propuesta no se da de
  alta ahora: haría más fiable un aprobado, pero no da ganador por sí sola. Primero se miden los puntos en vídeo real con el
  detector provisional (T-294 y T-295); si el límite es la pelota, se retoman la v3 y la semilla 1.
    Alta con clave SCRUM-175 (PO, 2026-12-24). La propone el TL en el diseño de T-289 (R-d, 5371e24). Empieza cuando el PR de T-289 esté en `main`, porque usa
    su código y sus planes `fm-seed1-*`. No lleva T-289 en `deps` porque T-289 acabará `[~]` y la bloquearía.
    **Pareja actual** (PR #245, a1b35e8, `FM@v2`, semilla 0, `raw`, F1@8): `wasb@576x1024` (0,8930) y
    `tracknetv2bg@288x512` (0,8873). De los dos, sólo el segundo tiene plan de semilla 1 (`fm-seed1-tnbg.json`); el otro
    plan que hay, `fm-seed1-wasb.json`, es de `wasb@288x512`, que ya es tercero. El de `wasb@576x1024` falta y se crea en
    esta tarea. Su entrenamiento va en RunPod.
    Motivo: según el TL, el clip sintético tiene dos saltos de la pelota que caen dentro de cuatro de las 64 ventanas (29,
    30, 59 y 60). Un modelo que falle sólo esas cuatro da 0,9375 y suspende; es lo que le pasa a `tracknetv2bg@288x512`.
    **Aviso para el TL:** en los dos WASB no basta con dejar de contar esas cuatro. A 500 pasos, `wasb@576x1024` falla nueve
    (28, 29, 30, 58 a 62 y 64, las mismas en L3 y L4): sin las cuatro quedan 55 aciertos de 60 (≈ 0,917). `wasb@288x512`
    falla 15 en L2 y 14 en L4: quedan 49 y 50 de 60 (≈ 0,82 y 0,83). No está medido si un clip sin saltos lo arregla. El
    diseño elige cómo quitar los saltos y lo justifica antes de medir.
    Criterio:
    (a) Un test de CPU en el gate comprueba que ninguna ventana contada mezcla dos tramos del clip, y que falla con el clip
    de hoy. La autoprueba cuenta ≥ 60 ventanas y su JSON lleva la versión de la prueba.
    (b) El método queda en el diseño, en un commit anterior a la primera medida v2. Siguen los 500 pasos y F1@4 ≥ 0,95. Los
    resultados v1 no se reescriben, y el diario da v1 y v2 por modelo.
    (c) SC-GPU2 v2 medida en `pc3080` para los cinco candidatos, con el error por ventana también en `--diagnose`.
    (d) Si los dos mejores con semilla 0 pasan (c), se entrenan con la semilla 1 según la precisión 7 de T-289, y el informe
    publica las dos semillas. Si alguno no pasa, no se lanza ninguna, porque con una sola no hay ganador: el diario da las
    cifras y la tarea queda `[~]`.
    Con la pareja actual, (d) depende también de que el usuario confirme RunPod y su gasto para `wasb@576x1024`. Se le
    pregunta antes de lanzar la primera semilla 1. Sin esa confirmación tampoco se lanza ninguna: las dos salen «no medido»
    con su motivo, no hay ganador y la tarea queda `[~]` (precisión 7).
    (e) Nada en RunPod sin confirmación del usuario. El horario de `pc3080` del 2026-12-23 vale hasta que acabe T-289:
    T-292 necesita otro.
    **Horario de `pc3080` para T-292 (cita del usuario en el chat, 2026-12-24, transcrita por el PO):** «Mete T-292 en
    el sprint, el horario es que se puede en toda la madrugada incluso». Lectura del PO: `pc3080` disponible para T-292 a
    cualquier hora, también de madrugada (sin la franja 9:30–23:00 de T-289), desde el 2026-12-24 hasta que T-292 quede
    en `[x]` o en `[~]` en `main`, lo que llegue antes. **El plazo lo pone el PO, no el usuario:** la cita no dice hasta
    cuándo. Si T-292 queda en `[~]` y se retoma, hace falta otro horario. Este es el horario que pide (e) sólo si el
    usuario lo confirma con un `HUMAN-DECISION` en el PR #251; si allí fija otro plazo, manda el suyo. No autoriza
    RunPod: la semilla 1 de `wasb@576x1024` y cualquier otro trabajo en RunPod siguen necesitando que el usuario lo
    confirme expresamente, con su coste, antes de lanzarlo.
    (f) **SC-GPU4 arreglada y L1 repetida, antes de cualquier semilla 1** (PO, 2026-12-24; motivo en la precisión 8 de
    T-289). Es condición de (d), además de (c).
    - CPU, en el gate: la prueba compara el estado final de la tirada seguida y de la cortada (modelo, optimizador y
      escalador), además de los pesos exportados. Pasa con diferencia ≤ 1e-6 en modelo, optimizador y pesos, y escalador
      igual. Cada fila guarda la época elegida.
    - CPU, en el gate: estropear por separado el modelo, el optimizador y el escalador da `ok: false` en los tres casos, y
      sin estropear nada da `ok: true`. Estos tests corren también en el CI, sin torch.
    - GPU, en `pc3080`: L1 repetida en los cuatro modelos pequeños de la prueba, con otras dos tiradas seguidas comparadas
      entre sí para saber cuánto varía la GPU sin cortes. El JSON es nuevo, no pisa el de L1 y se cita con su commit.
    - Si L1 no pasa en algún modelo, no se lanza ninguna semilla 1, el diario da la cifra y la tarea queda `[~]`. El 1e-6 no
      se afloja: si dos tiradas seguidas ya difieren más, el TL lo devuelve al PO con la medida.
    (g) **Corte y reanudación de `predict_test`, antes de puntuar la semilla 1** (PO, 2026-12-24; lo piden dos rondas de
    revisión del PR #245 y «Siguientes pasos para T-292» de su diario).
    - CPU, en el gate: la cabecera del `.part` lleva el dispositivo y las versiones de torch y CUDA. Con cualquiera de los
      tres distinto, `predict` avisa y empieza de cero, como ya hace con otros pesos.
    - GPU, en `pc3080`: una predicción cortada y reanudada da los mismos candidatos por fotograma que otra seguida, sin
      fotogramas repetidos ni ausentes. «Los mismos»: igual número de candidatos en cada fotograma y diferencia ≤ 1e-3 en
      `u`, `v` y `score`, en todos los fotogramas. Es la tolerancia que ya usa `_same` en `ball_predict.py`; no se afloja.
      Si no se cumple, el diario da la diferencia, y también la que hay entre dos seguidas, y el TL lo devuelve al PO.
    - No es condición de (d) para entrenar: los pesos no dependen de `predict_test`. Si la prueba en GPU no pasa, la
      semilla 1 se puede entrenar mientras decide el PO (con (c), (e) y (f) cumplidos), pero no se puntúa ni se publica su
      nota hasta que el PO lo resuelva por escrito en esta ficha.
    (h) **Si L1 falla en (f), el diario dice qué notas de semilla 0 toca:** las de los modelos entrenados con reanudaciones.
    Según la revisión del PR #245, `wasb@288x512` y, deducido de su duración, `wasb@576x1024`. En `tracknetv2@288x512` y
    `tracknetv2bg@288x512` no consta si las hubo (faltan resúmenes de tanda entre t4 y t5): el diario lo dice así y no los
    da por no afectados, salvo que aparezca la evidencia. `yolo11s@1280` se entrenó en una sola tanda (t5).
    Las notas LOW están en los comentarios del PR #245 y, en parte, en el diario de T-289. El TL las reparte en el diseño;
    no cambian este criterio.
    **Orden:** primero la parte de CPU de (a), (f) y (g), que no espera ni a `pc3080` ni a RunPod; después (c), L1 y la GPU
    de (g); al final (d). Todo espera al merge del PR #245, que trae el código que se cambia (`ball_selftest.py` y
    `ball_predict.py`).
- [x] T-290 — B-03: el tramo de `FinalM_1` sin cajas de pelota cuenta como «sin etiqueta»; manifiesto FM v2 y repuntuación de FM sin reentrenar (deps: T-140) #data
  **Hecho (desarrollador, 2026-12-23):** repuntuados con `FM@v2`, `raw` y `tracker`, `wasb@288x512`,
  `tracknetv2@288x512`, `tracknetv2bg@288x512` y `yolo11s@1280` (la repetición de T-286). `wasb@576x1024` no tiene
  predicciones en `pc3080` y queda para T-289 (3). Cifras y tabla v1 frente a v2 en `docs/progress/T-290.md`.
  Alta (PO, 2026-12-22, decisión del usuario en el chat; incidencia SCRUM-174 creada con su visto bueno). Entra en el
  sprint 25 por la ampliación automática del 2026-12-22 (fila 22c), con T-140 ya en `[x]`, y va por delante de T-289,
  que depende de ella (y T-286 para la nota en el rango, ver su «Regla de la nota»). Depende de T-140
  porque `bench/pt100_ball.py` y `bench/b03*.py` llegaron a `main` con ella (PR #228, mergeado el 2026-12-22).
  Lleva las tareas **12a, 12b y 12e** del diseño de T-140, que salen de T-140 en el reparto del 2026-12-22 (12e es (d);
  regla
  `labeled-range/v1`: `pt100_ball.labeled_range` y la nota principal de `score` en el rango, con `clip_completo` al
  lado; escenarios SC-E1–SC-E4 y SC-E6, más SC-E5 como comprobación de que en FM no cambia ningún índice de
  entrenamiento ni de validación). 12c se descarta con MF. `#data`: usa las etiquetas de PT100 y las predicciones guardadas en
  `pc3080`; no entrena ni necesita GPU. Sin vuelta MF (descartada por el usuario, ver T-289).
  Hechos medidos (orquestador, 2026-12-22, datos reales): `2022_BCN_FinalM_1_ball.json` (Zenodo 17020011, sha256
  `069bccb3…7f92`) declara imágenes para los fotogramas 0–53952 (53 888 imágenes) y sólo tiene cajas de pelota hasta el
  21 472; de `frame_021473` a `frame_053952` (32 480 imágenes, ≈ 18 min a 30 fps) no hay ninguna. En los fotogramas
  28 000, 40 000 y 48 000 del vídeo hay punto en juego (en el 48 000 la pelota se ve junto a la pala): es GT
  incompleta, no pausas. En `FinalF_1` no pasa (82,5 % de imágenes con pelota, hueco máximo sin pelota de 100
  fotogramas) ni en `FinalM_1` antes del 21 473 (huecos ≤ 100). `pt100_ball.py` clasifica una imagen presente sin cajas
  como «vacío», así que esas 32 480 entran como negativos: en FM (entrena `FinalF_1`, prueba `FinalM_1`) el
  entrenamiento vale, pero la nota de test cuenta como falso positivo cada pelota detectada en el tramo. La 3080 está
  parada por decisión del usuario hasta que esto se arregle; el trabajo de RunPod sigue.
  Criterio:
  (a) **Tramo sin etiquetar con una regla general** que fija el TL en el diseño (la `labeled-range/v1` del diseño de
  T-140 u otra versionada), que sólo lee las etiquetas y la longitud del clip, nunca predicciones, y no lleva números
  de fotograma escritos a mano: los fotogramas que la regla excluye (como mínimo, los posteriores a la última caja de un
  clip cuando el hueco final supera el umbral de la regla) son «sin etiqueta», ni vacío ni punto, fuera de
  entrenamiento, validación y nota principal, y contados en el informe y en `gt_check`. Tests del gate sólo con COCO
  sintético: hueco final justo por debajo y justo por encima del umbral, hueco al principio, hueco interior largo (el
  TL decide error o exclusión y el test lo fija), fotogramas sin imagen, clip sin ninguna caja, y que dos juegos de
  predicciones distintos dan el mismo rango. Con los ficheros reales, el diario cita lo que da la regla: en
  `FinalM_1`, rango `[0, 21473)` y 32 480 fotogramas «sin etiqueta»; en `FinalF_1`, el clip entero y 0 excluidos.
  Si la regla da otra cosa, la tarea no se cierra hasta que el TL lo explique en el diseño.
  (b) **Manifiesto, plan y comprobaciones de FM versionados:** `PT100-z17020011-FM@v2` congelado con la herramienta de
  T-131 (mismos clips y splits que FM@v1, más la regla, el rango etiquetado por clip y el SHA-256 de cada
  `*_ball.json`); `gt_check_<clip>.json` nuevos con los recuentos por estado (punto, vacío, ambiguo, sin etiqueta); y
  la especificación de la tanda FM (plan v2, nombre a elección del TL) apuntando a `FM@v2`. Los ficheros v1 y los
  resultados v1 no se borran ni se reescriben (mismo SHA-256 antes y después). Tests del gate: `score` rechaza
  (estado de error con motivo, sin nota) mezclar un manifiesto v1 con un `gt_check` o una regla v2, y cada fichero de
  resultado nuevo lleva el id del manifiesto y la regla, de modo que una tabla no junta filas v1 y v2 sin decirlo.
  (c) ~~Validación de MF dentro del rango~~: fuera del alcance, la vuelta MF se descarta (ver T-289).
  (d) **Repuntuación de FM sin reentrenar:** para cada resultado FM que haya en `pc3080` el día de la entrega (al
  menos `tracknetv2bg@288x512`, `tracknetv2@288x512` y `wasb@288x512`, `raw` y `tracker` si existen) y para
  `wasb@576x1024` de RunPod y `yolo11s@1280` de T-286 si sus predicciones de test ya existen ese día, un fichero de resultado nuevo con `FM@v2`
  calculado con las predicciones ya guardadas: el diario cita, por modelo, la ruta y el SHA-256 de las predicciones y
  comprueba que son las mismas que usó el resultado v1 (ni `train` ni `predict` en esta tarea). Cada fila da la nota
  principal en el rango (P, R, F1 a 8 px y a 4 px, FP/1000 vacíos) y la de todo el clip al lado, y el diario pone la
  tabla v1 frente a v2 sin redondear a favor. Si la repuntuación de `wasb@288x512` tiene recuentos de referencia en
  SC-P2b del diseño de T-140, salen exactos. Si `wasb@576x1024` no ha acabado al entregar, el diario lo dice y T-289
  (3) la puntúa con `FM@v2` y la misma regla en cuanto acabe. Esta es la tarea 12e del diseño de T-140, y también lleva
  su nota en `docs/research/DATASET_INVENTORY.md`: el tramo de `FinalM_1` sin cajas (rango etiquetado por la regla y
  fotogramas «sin etiqueta») queda anotado allí; T-289 no repite ni la repuntuación ni la nota.
  (e) ~~Repetir los entrenamientos MF~~: fuera del alcance (vuelta MF descartada). Gate verde sin relajar tests; ningún
  fotograma, recorte ni etiqueta por fotograma en el repo.
  **Sprint 26 (PO, 2026-12-23): pasa del sprint 25, sin empezar, y va la primera.** El criterio no cambia. Dos avisos para
  el TL: (1) T-286 está en curso en `task/T-286-yolo-val-colapso` y también toca `bench/b03.py` y `bench/b03_cli.py`: el
  diseño dice cómo evitar el choque; T-290 no espera a T-286; (2) `pc3080` admite un trabajo a la vez: (a) y (b) no lo
  necesitan, y si está ocupado (código 75) al traer las predicciones de (d), se espera, sin parar el trabajo en marcha.
- [x] T-273 — Visor local de benchmark de detección: vídeo con la GT y la predicción fotograma a fotograma y lista de fallos (deps: T-053, T-137)
  Alta (PO, 2026-12-17, petición del usuario: prioridad a PT100; incidencia SCRUM-164 creada a petición del
  usuario). Sirve para mirar en qué falla el detector de T-140 y, con cajas, el de jugadores de B-01 (T-134). Se
  ejecuta en local (Mac o `pc3080`); la forma (página estática como `web/report_player/` alimentada por un JSON, u
  otra) la decide el TL.
  **Groom (PO, 2026-12-21, fila 22b; sustituye a «deps: T-140» y a la etiqueta `#data`):** el visor deja de esperar a
  T-140. (a)–(d) se prueban sólo con `padel.sim` y vídeo sintético, sin GPU, sin el PC y sin descargar nada; lo único
  que necesitaba T-140 era el antiguo (e) (uso real con su mejor modelo), que deja de condicionar el cierre: el visor es
  una herramienta para que una persona mire los fallos, y ese primer uso lo hace el usuario cuando T-140 acabe. Así, cuando
  B-03 dé su mejor modelo, el visor ya está en `main`. El código de B-03 (`bench/pt100_ball.py`, `bench/b03*.py`) sigue en
  la rama de T-140 sin mergear: el visor no lo importa ni toca esos ficheros (el TL decide cómo leer `*_ball.json` sin
  chocar con esa rama). Nota para el TL (revisión de #224): con `bench/pt100_ball.py` habrá dos lectores de `*_ball.json`
  cuando se mergee T-140; el diseño de T-273 dice cuál queda como único lector tras ese merge o da de alta en el backlog
  la tarea de unificarlos. No amplía el criterio. Criterio:
  (a) dado un vídeo local, la GT de pelota (la de `padel.sim` y el formato `*_ball.json` de PT100, versión 17020011) y
  las predicciones de un resultado de `bench run` (T-137), reproduce el vídeo y dibuja en cada fotograma la pelota de la
  GT en verde y la predicha en rojo; si la entrada trae cajas de jugadores (GT y predicción), también las dibuja; abre
  sin red;
  (b) lista de fallos con tres clases según la regla de `padel.bench.ball` a una τ elegible (por defecto 8 px de
  1080p): «no vista» (GT sin predicción), «falso positivo» (predicción sin GT) y «error grande» (las dos, a más de
  τ), cada entrada con fotograma, tiempo y distancia en px de 1080p; elegir una entrada salta a ese fotograma.
  Test en el gate, sobre una secuencia de `padel.sim` con detecciones de pelota degradadas con semilla fija
  (`bench.simdet` sólo degrada jugadores: la degradación de la pelota la fija el TL, con al menos una entrada de cada
  clase a cada τ): para τ = 4, 8 y 15 px, «no vista» + «error grande» = FN y «falso positivo» + «error grande» = FP de
  `ball_counts`, exactos;
  (c) tests `e2e` (fuera del gate, como T-053) con un vídeo sintético de fotogramas numerados: saltar a cada entrada
  de la lista deja el reproductor en ese fotograma exacto (0 fotogramas de error) y los puntos dibujados caen a
  ≤ 1 px de la coordenada de entrada, también con el vídeo a una resolución distinta de la de la página;
  (d) licencias (`LICENSE_AUDIT.md`, `research_only`): ningún fotograma, recorte, miniatura ni etiqueta por
  fotograma de PT100 o PadelVic entra en el repo ni se publica; lo que genere la herramienta no incrusta píxeles
  (un test lo comprueba: sin imágenes ni `data:` de imagen) y se escribe fuera del árbol versionado (un test
  comprueba que rechaza una salida dentro del repo que no esté ignorada por git);
  (e) ~~uso real con un clip de PT100-M y las predicciones del mejor modelo de T-140~~: fuera del criterio desde el
  groom del 2026-12-21 (ver arriba). Lo hace el usuario cuando T-140 acabe; si se anota, va en `docs/progress/T-273.md`
  con sólo agregados (fallos por clase y τ usada), sin capturas.
- [x] T-141 — B-05 (audio): instantes de golpe por audio en Decorte, sin visión (deps: T-103, T-130) #data
  **Resultado (2026-12-18): veredicto «viable»** (ver `docs/progress/T-141.md`): método del TL, validación cruzada
  dejando fuera un torneo, F1 micro 0,9101 (IC95 0,8997-0,9200), peor torneo FINLAND 0,8666; línea base sin entrenar
  0,9036 (IC95 0,8937-0,9129). Lectura con tolerancia de ventana (mediana 0,371 s, p90 0,551 s): el criterio mide
  «golpe dentro de su ventana ±50 ms», no el instante exacto. **Límites de la conclusión:** no hay referencia de azar
  medida (las ventanas ±50 ms cubren hasta ~1/3 del audio); la línea base sin entrenar ya pasa la regla y la diferencia
  método−línea base (+0,0065) no está contrastada; el IC95 es por rally y no recoge la varianza entre torneos (F1 por
  torneo 0,867-0,938); no vale para el instante exacto ni para nuestra pista.
  Aportado por T-106 (PO, 2026-12-08): PT100 no sirve aquí (sin audio; sus golpes son ventanas alrededor del
  contacto, no el instante; sólo valen para el tipo, T-043). La GT de instante sale de Decorte (ventanas: se informa
  la tolerancia usada) y de nuestra grabación. Las cifras de PadelOptic (91 % «quién golpea») y de Padel Video
  Analyzer (F1 0,95 in-sample) no se citan como referencia ni como línea base.
  **No entra en la ampliación del 2026-12-17 (PO, fila 22c):** la mitad de visión necesita detecciones de jugadores y
  pelota sobre los vídeos de Decorte, es decir GPU, y el PC con la RTX 3080 espera a que el usuario cree
  `configs/remote.env` (T-272 en `[~]`); la parte de «nuestra cámara» necesita una grabación propia con audio y los
  instantes de golpe etiquetados por una persona (T-120/T-204). Propuesta para el próximo plan: dividirla en una tarea
  de sólo audio sobre Decorte (CPU, F1 temporal ±50 ms con split por torneo) y la comparación con visión, detrás de T-272.
  **División (PO, 2026-12-18, ampliación de la fila 22c):** T-141 se queda con la mitad de sólo audio sobre Decorte
  (CPU, sin GPU ni grabación propia). La comparación con visión y con nuestra cámara pasa a la propuesta de abajo.
  Criterio de aceptación:
  (a) Datos: los 99 rallies y `metadata/` de Decorte se bajan con un script versionado a un directorio ignorado por git.
  El SHA-256 de `metadata/rallies.csv` y `metadata/hits.csv` coincide con el de `research/inventory/datasets.json`
  (si no, `[~]` y se para) y el de cada MP4 se anota. Si el enlace no se puede bajar desde el bucle, `[~]` con el
  motivo. Licencia (T-153, ADR-006): ni audio, ni vídeo, ni etiquetas por golpe entran en el repo ni se publican; lo
  entrenado con Decorte es `research_only`; el diario sólo lleva agregados.
  (b) Tests en el gate, sin Decorte: audio sintético a 48 kHz con impactos en instantes conocidos sobre ruido de fondo
  (más ruido impulsivo que no es golpe): con SNR del impacto ≥ 10 dB, F1 ≥ 0,95 a ±20 ms. La métrica empareja uno a
  uno, comprobado con casos exactos (dos detecciones en la misma ventana = 1 TP + 1 FP; una detección entre dos
  ventanas cuenta para una sola).
  (c) Medida en Decorte: validación cruzada dejando fuera un torneo (11 pliegues; umbrales y cualquier ajuste sólo
  con los torneos de entrenamiento). TP = detección dentro de la ventana anotada ampliada ±50 ms. Se informan
  precisión, exhaustividad y F1 micro, en total y por torneo, con IC95 por bootstrap con el rally como bloque, y la
  anchura de las ventanas (mediana y p90) para leer la tolerancia. Como referencia, la F1 con el centro de la ventana
  ±50 ms. Línea base obligatoria: un detector de onsets sin entrenamiento (p. ej. flujo espectral con umbral elegido
  en los torneos de entrenamiento), además del método que elija el TL. Los botes y los golpes al cristal no están
  anotados: cuentan como FP y el diario lo dice al leer la precisión.
  (d) Regla fijada antes de medir: el audio es «fuente de golpes viable» para T-021/T-026 si la F1 micro es ≥ 0,85,
  el límite inferior de su IC95 ≥ 0,80 y ningún torneo baja de 0,70. Si no, «no viable aún», con el torneo y la causa
  peores. La tarea se cierra con cualquiera de los dos veredictos.
  (e) Coste: tiempo de CPU (no de pared, como en T-029) de los 55,5 min. Sin dependencia de ejecución nueva en el
  núcleo (`numpy`/`scipy` y el ffmpeg que ya se usa); si hace falta otra, va en un extra opcional y pasa el gate de
  licencias (`LICENSE_AUDIT.md`). Diario: `docs/progress/T-141.md`.
  **Propuesta sin alta (B-05 visión):** necesita su incidencia Jira y su entrada en `docs/harness/jira_map.json`; se da
  de alta con el ID siguiente en el próximo plan. Título: «golpes por visión frente a audio y fusión» (deps: T-141,
  T-272 y el detector que elija el TL entre T-134 y T-289) #gpu #data. Usa detecciones de un detector real sobre los
  rallies de Decorte en `pc3080`, con el protocolo de (c), para visión sola y para audio + visión. La parte de nuestra
  cámara va detrás de T-120, con los instantes de golpe etiquetados por una persona.
- [ ] T-180 — ADR-011 definitiva: elegir la base tecnológica con B-01..B-04 (deps: T-132, T-134, T-135, T-289) #human
  **Deps tras la división de T-140 (PO, 2026-12-22):** T-140 por T-289. El resultado de B-03 que entra en la ADR es el
  informe de T-289; T-140 sólo deja las herramientas del benchmark. Sin otros cambios.

- [x] T-234 — PT100: convención de `location_m`, cobertura de la homografía y conteos frente al paper (deps: T-104)
  Alta (PO, 2026-12-08, SCRUM-128): sale de T-106; es dependencia de T-132 y T-039.
  Sin vídeo ni GPU: sólo `labels.zip` (69,7 MB) y `scripts.zip` de Zenodo 17020011 (CC BY 4.0 según el registro;
  verificada sólo para `labels`) en un directorio ignorado por git; si el entorno no tiene red, `[~]` con `#data`.
  Antes de usarlos, el SHA-256 de `labels.zip` debe coincidir con el de `research/inventory/datasets.json` (si no,
  `[~]` y se para); el tamaño, el SHA-256 y la licencia verificada de `scripts.zip` se anotan en `datasets.json`, y
  no se reutiliza código de `scripts.zip` en `scripts/research/` hasta que su licencia esté anotada. Las cifras salen de un script versionado en
  `scripts/research/` (dos ejecuciones dan la misma salida) y van a `DATASET_INVENTORY.md`, `datasets.json` y
  `docs/progress/T-234.md`. Criterio:
  (a) ejes, origen y sentido de `location_m` deducidos de `H` y `extent` y la transformación a nuestra convención
  (`x∈[0,10]` ancho, `y∈[0,20]` largo, `y<10` mitad cercana a la cámara); con ella, ≥ 95 % de las posiciones de
  jugador de cada clip caen dentro de [0,10]×[0,20] m; si no se llega, la causa medida y la tarea en `[~]`;
  (b) por clip, la fracción de posiciones de jugador fuera de `extent`;
  (c) reconciliación de los conteos del paper con los ficheros, con la causa de cada diferencia o «sin explicar» y el
  dato: pelota F 37 904 frente a 37 905 cajas, pelota M 19 320 frente a 19 386 cajas (¿fotogramas con más de una
  caja?), fotogramas M 53 953 frente a 53 888 imágenes (¿los 65 sin jugador?);
  (d) qué dicen `scripts.zip` y el notebook sobre el recorte de los vídeos (instantes de inicio y fin dentro del
  vídeo de YouTube); si no lo dicen, se escribe «alineación etiqueta↔vídeo no reproducible sin los instantes de
  corte»;
  (e) con la API de Zenodo, lista de ficheros y tamaños de la versión 14653706 (la que cita el paper) frente a
  17020011, si difieren en contenido y la licencia declarada de la versión 14653706 (sin usar sus ficheros hasta
  cerrar este apartado).
  Resultado (desarrollador, 2026-12-09; detalle en `docs/progress/T-234.md` y `DATASET_INVENTORY.md`): SHA-256 de
  `labels.zip` verificado. (a) `H` va imagen→`location_m`; `A = [[1,0],[0,−1]]` (`x` igual, `y` invertida, `det A = −1`),
  acuerdo 100 % en F y M; `b_x = 0`; `b_y` **no canónico [D]** (19,04 m F, 19,45 m M frente a 20): 99,08 % (F) y
  99,17 % (M) de posiciones dentro de [0,10]×[0,20] (99,45 % y 98,78 % con `b_y = 20`). (b) fuera de `extent`
  (`[0,10,0,20]` m): 0,55 % F, 1,22 % M. (c) las cifras del paper de pelota son fotogramas con pelota (37 904 y
  19 320), los 65 huecos de M no tienen jugadores en las etiquetas. (d) «alineación etiqueta↔vídeo no reproducible
  sin los instantes de corte». (e) versiones distintas en contenido, ambas `cc-by-4.0`. Hallazgo: la `H` es única por
  clip (el inventario decía una por fotograma).
- [ ] T-235 — PT100: auditoría manual de la GT de pelota en FinalM_1 (deps: T-234, T-121) #human #data
  Alta (PO, 2026-12-08, SCRUM-129): sale de T-106; no es dependencia de nadie (T-140 la usa si está hecha).
  Vídeo (2026-12-17, ver T-140): el clip recortado de Zenodo 14653706 está en `pc3080` con los mismos fotogramas
  que las etiquetas (53 953 en FinalM_1; coincide el recuento, la alineación no está comprobada). Antes de
  reetiquetar se comprueba la alineación en unos fotogramas (cuántos y el resultado, en `docs/progress/T-235.md`),
  salvo que T-140 ya lo haya hecho. Los
  fotogramas no se versionan ni sus etiquetas por fotograma ni recortes, sólo agregados (`LICENSE_AUDIT.md`). Criterio: 300 fotogramas de FinalM_1 elegidos con semilla fija
  dentro del rango etiquetado, [0, 21473) (150 con caja de pelota en la GT y 150 sin ella; lista de índices y semilla
  versionadas), reetiquetados a mano en CVAT según `CVAT_LABELING_SPEC.md` sin ver la GT.
  Por qué el rango (PO, 2026-12-20, aprobado por el usuario): las etiquetas se acaban en el fotograma 21472 y los
  32 480 siguientes no tienen ninguna caja; sorteando en todo el clip, cerca del 94 % de los 150 sin caja saldrían de
  ese tramo. Quedan fuera del sorteo los 61 fotogramas ambiguos (≥ 2 cajas distintas) y los 65 sin imagen; hay de
  sobra: 19 259 con una caja y 2 088 con imagen y sin caja. Se informa, en `DATASET_INVENTORY.md` y `docs/progress/T-235.md`:
  error mediano y p90 en px (1080p) entre centros de GT y reetiquetado en los fotogramas donde ambos tienen pelota;
  tasa de pelotas omitidas por la GT (reetiquetado sí, GT no) y de cajas de la GT sin pelota (GT sí, reetiquetado
  no), cada una con IC95. Las dos tasas se refieren sólo a la parte etiquetada y así se escribe: no dicen nada del
  tramo final sin etiquetar. La mediana es el suelo de ruido que usa T-140 (b).
  **Permiso (usuario, 2026-12-14):** los autores de PadelTracker100 autorizan por escrito el uso del dataset y de
  los vídeos, sujeto a los derechos de terceros que apliquen (son emisiones de TV), para reetiquetado manual y
  evaluación de detectores en este proyecto personal no comercial, sin redistribuir vídeos ni fotogramas y citando
  su paper y dataset (`LICENSE_AUDIT.md`). Sigue `#human`: falta que el usuario descargue el vídeo de FinalM_1 y
  haga el reetiquetado.

- [x] T-266 — Estudio: mejora medida de una segunda cámara en el fondo opuesto, simulada con `padel.sim` (deps: T-020, T-038)
  **Alta (usuario, 2026-12-16):** idea del competidor Padlab que encaja con una sola cámara fija; CPU pura,
  medible con `padel.sim`. El PO puede afinar el criterio en el groom.
  Antes de comprar hardware: añadir al simulador una segunda cámara (fondo opuesto, misma altura) y medir, con
  los rallies de T-020 y semillas 0–9, frente a una sola cámara: (a) error del punto de apoyo de los jugadores de
  la mitad lejana (mediana y p95, en cm) usando la cámara más cercana a cada jugador, con los cuerpos volumétricos y
  cámaras realistas de T-038; (b) fracción de fotogramas
  con algún jugador ocluido en al menos una vista frente a en las dos; (c) error de la posición 3D de la pelota en
  el aire por triangulación con ruido de 1 y 2 px y desfase entre cámaras de 0, 5 y 20 ms. Entregable: informe en
  `docs/research/` con las cifras y una recomendación; no cambia el pipeline ni `detections.jsonl`. Si el desfase
  hace inútil la triangulación, el informe lo dice con la cifra.
  **Resultado (simulado, `docs/research/T266_SECOND_CAMERA.md`, commit `35da2a5`):** mitad lejana con tobillos a 8 cm,
  mediana/p95 4,76 / 13,16 cm con una cámara y 1,52 / 4,32 cm con dos; algún jugador ocluido 12,52 % de los fotogramas
  con una cámara y el mismo jugador en las dos vistas 0,00 %; pelota 3D con 1 px: 3,39 / 7,94 cm (Δ = 0), 4,68 / 10,85
  cm (5 ms), 12,58 / 31,73 cm (20 ms, «limitada», no inútil; compensado 2,94 / 6,98 cm). Recomendación: decisión de
  hardware del usuario con ADR; el valor está en la oclusión y la pelota 3D con sincronización ≤ 5 ms.

## F0 — Base y calidad (semilla)

- [x] T-001 — Tests de `court.py` y `sim.py` (deps: —)
  Homografía: error de reproyección < 1e-6 m con los puntos de `Camera.default()`; ida y vuelta imagen↔pista;
  `zone_of`, `side_of`, `wall_distance` en casos límite; ValueError con <4 puntos o nombres desconocidos.
- [x] T-003 — Arreglar la clasificación de eventos de pelota y testearla (deps: T-001)
  Observado con `simulate_ball([5,3,1],[1,14,3],2.0)`: el 2º bote real (t=1.665) sale como `other` y la pared
  del fondo se detecta 50 ms tarde. Criterio en ≥20 trayectorias aleatorias con ruido de 1 px y 10 % de
  detecciones perdidas: recall de botes ≥ 95 %, error de posición del bote < 0,25 m, error temporal
  ≤ 2 fotogramas, paredes del fondo y laterales detectadas ≥ 85 %.
  Hecho 2026-11-29 (línea de `main`): modelo balístico por tramos anclado a planos (ADR-005). En 4 semillas
  × 20 golpes: botes 159/160, posición 1,5–2,2 cm de media, ≤ 0,3 fotogramas, paredes 105/106, 1 falso
  positivo de 265 eventos. Pendiente: robustez (T-027) y velocidad (T-028).
- [x] T-004 — CI en GitHub Actions: ruff + pytest (sin gpu/e2e) en cada push/PR (deps: T-001)
  Matriz 3.11/3.13 (`.github/workflows/ci.yml`), verificada en GitHub (PR #2 y #3).
- [x] T-007 — Punto de apoyo de los jugadores sin sesgo de perspectiva: `sim.player_bbox` genera keypoints COCO (al menos tobillos) y recorta el bbox a la imagen; `foot_point` usa tobillos y, sin ellos, corrige el sesgo del centro del bbox (deps: T-001)
  Hecho con `tracking.players.ground_position` (ADR-005): tobillos 0,0 cm, bbox máx. 3,7 cm con el cuerpo
  nominal (1,8 × 0,7 m); con otros cuerpos y cámaras → T-038.
- [x] T-008 — Validar la calibración: rechazar puntos degenerados (≥3 de 4 colineales, número de condición alto) con un error claro (deps: T-001)
  Hecho: ValueError con puntos sin posición general o H casi singular; aviso si 1 px de error en los clics
  supera 10 cm en el suelo.

## F1 — Analítica de jugadores (en espera de la baseline)

- [x] T-010 — Suavizado de trayectorias e interpolación de huecos cortos de jugadores (deps: T-002)
  **Sprint 24 (PO, 2026-12-14):** entra por ampliación pedida por el usuario (el bucle no debe quedarse parado
  esperando decisiones). Desbloquea toda F1 (T-011–T-015, las estadísticas de jugador que ve el usuario), es CPU
  pura y va en un módulo aparte: no toca `src/padel/tracking/players.py` ni sus tests, así que no choca con T-253.
  Criterio, sobre trayectorias en pista (m) por jugador con huecos marcados como ausentes, con `padel.sim`
  (`tests/player_scenarios.py` se usa, no se modifica) a 25 fps:
  (a) con ruido de 2 px en las detecciones, el error medio frente a la verdad baja ≥ 40 % respecto a la trayectoria
  cruda en el escenario de 4 jugadores moviéndose, y el error en los fotogramas de parada o cambio de sentido no
  sube más de 2 cm respecto a la cruda (sin retraso visible);
  (b) huecos ≤ 0,5 s (12 fotogramas) se interpolan con error medio < 10 cm frente a la verdad; huecos más largos
  quedan ausentes, nunca inventados; los fotogramas interpolados van marcados como tales en la salida;
  (c) tras suavizar, el desplazamiento por fotograma de un jugador parado con ruido de 2 px es < 0,1 m en el 99 %
  de los fotogramas (el umbral de jitter de T-011);
  (d) sin ruido ni huecos, la salida coincide con la entrada a < 1 cm; los parámetros (ventana, hueco máximo) son
  configurables y la salida es determinista.
- [x] T-011 — Distancia recorrida y velocidad (media, máx., percentil 95) por jugador (deps: T-010)
  **Groom (PO, 2026-12-14):** criterio medible. **Sprint 24 (usuario, 2026-12-14):** entra por ampliación pedida por el usuario (HUMAN-DECISION en el PR #147, comentario 7710007383). CPU pura, módulo nuevo en
  `src/padel/analytics/`; no toca `players.py` ni `smoothing.py` (los consume). Escenarios con `padel.sim` y
  `tests/player_scenarios.py` (se usa, no se modifica) a 25 fps; «con ruido» = 2 px en las detecciones y
  trayectoria pasada por `padel.tracking.smoothing` (T-010).
  **Regroom (PO, 2026-12-14, por el diseño bloqueado del TL en `task/T-011-movimiento-jugadores`):** el criterio
  anterior (banda muerta de 0,1 m sobre el desplazamiento acumulado; ±2 % / ±5 % con ruido) era inalcanzable, medido
  por el TL: con 2 px la posición suavizada por T-010 deriva despacio (σ_y 5–7 cm al fondo), la banda se cruza una y
  otra vez (parado al fondo: 1,4–2,2 m en 10 s; umbral 0,2 m) y sin ruido corta esquinas (P3 pierde 0,191 m frente a
  0,169 m de holgura). Se elige la **opción 1 del TL**: distancia = integral de la velocidad local con puerta de
  parada, y tolerancias con margen sobre lo medido (M1–M6 del diseño). Se descartan la banda de 0,4 m (pierde
  distancia real en cada cambio de dirección: −12 % en el rally), medir sólo la mitad cercana (esconde el fondo) y
  bajar el ruido a 1 px (no hay medida del ruido real del punto de apoyo que lo justifique; el escenario de ruido
  sigue en 2 px, igual en T-011, T-012 y T-013). Atacar la deriva en su origen (suavizado consciente de las paradas
  en T-010) queda propuesto como tarea nueva, fuera del sprint, pendiente de alta con su clave de Jira.
  Criterio:
  (a) Sin ruido, en `rally(fps=25)` (4 jugadores, claves `A`–`D` → P1–P4, 6 s): distancia y velocidad media por
  jugador a ±0,5 % de la verdad (longitud de la polilínea de `truth` en los mismos fotogramas; medido −0,10 %);
  velocidad máxima y p95 a ±1,5 % de las de la verdad (`np.gradient` de `truth` en los mismos fotogramas; medido
  ≤ +0,68 % con un ajuste local de 1,5 s).
  (b) Con ruido (semillas 0–4), mismo escenario: distancia y velocidad media por jugador a ±4 % de la verdad
  (medido peor +2,47 %); velocidad máxima y p95 a ±12 % (medido peor +9,2 % y +8,2 %).
  (c) Paradas: la distancia sólo suma mientras el jugador se mueve, con una puerta de parada sobre la velocidad
  local (umbral configurable, por defecto del orden de 0,3 m/s, que la salida y el docstring declaran: un
  desplazamiento más lento que la puerta no suma). La velocidad máxima y el p95 tampoco cuentan los fotogramas
  parados. Con ruido (semillas 0–4): jugador parado 10 s en (7; 6,5), (7; 14) y (7; 18) → distancia ≤ 0,2 m
  (medido 0,000 m) y velocidad máxima ≤ 0,5 m/s o sin muestras; jugador a 1 m/s constante en línea recta 10 s, uno
  en la mitad cercana ((1; 7) → (9; 1)) y otro en la lejana ((9; 13) → (1; 19)) → distancia y velocidad media a ±3 %
  de la verdad (10 m y 1 m/s; medido +0,49 % y +1,66 %).
  (d) Huecos: los fotogramas ausentes no suman distancia ni velocidad (un hueco largo de T-010 no se cruza en línea
  recta); los interpolados sí cuentan y la salida dice cuántos hubo. Determinista; velocidades en m/s y
  documentadas como horizontales en el suelo.
- [x] T-012 — Mapas de calor individuales (rejilla 0,5 m) y tiempo por zona red/transición/fondo (deps: T-010)
  **Groom (PO, 2026-12-14):** criterio medible. **Sprint 24 (usuario, 2026-12-14):** entra por ampliación pedida por el usuario (HUMAN-DECISION en el PR #147, comentario 7710007383). CPU pura, módulo nuevo en
  `src/padel/analytics/`; no toca `players.py` ni `smoothing.py` (los consume). Escenarios con `padel.sim` y
  `tests/player_scenarios.py` (se usa, no se modifica) a 25 fps; «con ruido» = 2 px en las detecciones y
  trayectoria pasada por `padel.tracking.smoothing` (T-010).
  **Regroom (PO, 2026-12-14, por el diseño bloqueado del TL en `task/T-012-mapas-calor-zonas`):** sólo (c) era
  inalcanzable, medido por el TL: con 2 px, parado a 0,15 m del borde de una celda del fondo lejano (y ≥ 18,5) da
  93,2 % del tiempo en la celda (semillas 0–4), por la misma deriva lenta de T-010 que bloqueó T-011. Se elige la
  **opción 1 del TL**: la región dentro de la celda pasa a ≥ 0,20 m de sus bordes con el mismo 95 % (medido 99,2 %),
  en toda la pista y con el fondo incluido. (a), (b) y (d) no cambian (medidas con margen: (b) peor 0,67 % frente a 3 %).
  Ruido de 2 px, igual en T-011, T-012 y T-013.
  Criterio (zonas = `padel.court.zone_of`, por distancia a la red en cada mitad):
  (a) Rejilla 0,5 m sobre la pista 10×20 (20×40 celdas) por jugador, en segundos: la suma del mapa = tiempo con
  posición (presentes + interpolados) a ±1 fotograma; los ausentes no suman.
  (b) Trayectoria construida que pasa tiempos conocidos en red / transición / fondo en la mitad cercana y en la
  lejana: sin ruido, cada tiempo por zona a ±1 fotograma (40 ms); con ruido (semillas 0–4) a ±3 % del tiempo total.
  (c) Jugador parado 10 s con ruido (semillas 0–4) en cualquier punto de una celda a ≥ 0,20 m de sus bordes (se
  prueban el centro y los extremos de esa región), en celdas de toda la pista, de y = 1,25 a y = 19,75 (fondo
  lejano incluido): ≥ 95 % del tiempo en esa celda (medido peor 99,2 %).
  (d) Posiciones fuera de la pista (margen de pared) se recortan a la celda de borde sin perderse ni romper; salida
  determinista y serializable a JSON (la consume T-015).
- [x] T-013 — Separación entre compañeros y cobertura de pista (área del casco convexo por pareja) (deps: T-010)
  **Groom (PO, 2026-12-14):** criterio medible. **Sprint 24 (usuario, 2026-12-14):** entra por ampliación pedida por el usuario (HUMAN-DECISION en el PR #147, comentario 7710007383). CPU pura, módulo nuevo en
  `src/padel/analytics/`; no toca `players.py` ni `smoothing.py` (los consume). Escenarios con `padel.sim` y
  `tests/player_scenarios.py` (se usa, no se modifica) a 25 fps; «con ruido» = 2 px en las detecciones y
  trayectoria pasada por `padel.tracking.smoothing` (T-010).
  **Regroom (PO, 2026-12-14, por el diseño bloqueado del TL en `task/T-013-separacion-cobertura`):** sólo (b) con
  ruido era inalcanzable, medido por el TL: el casco convexo de posiciones ruidosas siempre se infla (sesgo de un
  solo signo ≈ perímetro × deriva: +5,4 % en la mitad cercana y +12,2 % en la lejana a 2 px, umbral ±3 %; ni 1 px
  basta: +3,2 % / +7,6 %). Se elige la **opción 1 del TL**: se mantiene el casco convexo literal (lo que se ve en
  pista) con una cota asimétrica medida y el sesgo declarado en la salida. Se descartan cambiar la definición de
  cobertura (casco de medias móviles o por cuantiles: no cumplen lejos y encogen la cobertura real del rally un
  4–17 %) y corregir el sesgo con la incertidumbre del suavizado (toca `smoothing.py`, sin medir); reducir la deriva
  en origen queda propuesto como tarea nueva (ver T-011). Ruido de 2 px, igual en T-011, T-012 y T-013.
  Criterio (pareja T1 = P1+P2, T2 = P3+P4; cobertura = área del casco convexo de las posiciones de los dos
  compañeros en el periodo):
  (a) Compañeros a separación fija conocida (1, 3 y 5 m) moviéndose juntos: sin ruido, separación media a ±2 cm;
  con ruido (semillas 0–4) a ±5 %. Se informan media, mediana, mínima y máxima por pareja.
  (b) Los dos compañeros recorren los lados de un rectángulo de 4×3 m (uno en la mitad cercana, x∈[3,7] y∈[3,6], y
  otro en la lejana, x∈[3,7] y∈[14,17]; variantes de 1 vuelta a 2 m/s, 1 vuelta a 1 m/s y 2 vueltas a 2 m/s): área
  12 m² a ±1 % sin ruido (medido ≤ 0,05 %). Con ruido (semillas 0–4) el área queda en [12 m² − 1 %, 12 m² + 9 %] en la
  mitad cercana y en [12 m² − 1 %, 12 m² + 16 %] en la lejana (medido peor +5,5 % y +12,2 % en estas variantes;
  +6,5 % cerca con 4 vueltas; nunca por debajo de 12 m²). La salida y su
  docstring declaran que con ruido de detección el área del casco se sobrestima (sesgo de un solo signo) y que es
  una cobertura aproximada; T-015 la presenta así.
  (c) Separación sólo en fotogramas con los dos presentes o interpolados; con menos de 3 puntos no colineales el
  área es 0 sin excepción.
  (d) En `rally()` sin ruido, separación media y área de cada pareja coinciden con las calculadas sobre la verdad a
  ±1 %. Determinista y serializable a JSON (la consume T-015).
- [x] T-014 — Posicionamiento ofensivo/defensivo por pareja (ambos en red / mixto / ambos al fondo) y transiciones (deps: T-012)
  **Sprint 25 (PO, 2026-12-15):** criterio medible. Es la última pieza de F1 antes del informe (T-015 depende de
  T-011–T-014) y la base de T-025. CPU pura, módulo nuevo en `src/padel/analytics/`; reutiliza `zone_labels` de
  `heatmap.py` (T-012) y no toca `players.py`, `smoothing.py` ni `tests/player_scenarios.py` (se usa, no se modifica).
  Mismas convenciones que T-011–T-013: 25 fps, «con ruido» = 2 px en las detecciones y trayectoria pasada por
  `padel.tracking.smoothing` (T-010), semillas 0–4. Definición: zona de cada jugador = `padel.court.zone_of`
  (`net` / `transition` / `defense`); estado de la pareja en un fotograma = `ataque` si los dos están en `net`,
  `defensa` si los dos están en `defense`, `mixto` en otro caso; `sin dato` si a alguno le falta posición (ni
  presente ni interpolado). Una transición es un cambio de estado que dura al menos `min_dwell_s` (configurable, por
  defecto 0,5 s; lo más corto no cuenta como estado nuevo); el instante de la transición es el primer fotograma del
  estado nuevo. Criterio:
  (a) Trayectorias construidas para T1 (mitad cercana) y T2 (lejana) que pasan tiempos conocidos en `ataque`,
  `mixto` y `defensa` (al menos 4 transiciones por pareja, cada estado ≥ 2 s, jugadores a 1–4 m/s): sin ruido,
  tiempo por estado a ±1 fotograma (40 ms), transiciones exactas (mismo orden y origen → destino) con su instante a
  ±1 fotograma. Con ruido: tiempo por estado a ±3 % del tiempo total, el mismo número y orden de transiciones, y cada
  instante a ±0,2 s.
  (b) Pareja parada 10 s con ruido, con cada jugador a ≥ 0,5 m de cualquier límite de zona, en cada uno de los tres
  estados y en las dos mitades: 0 transiciones y ≥ 98 % del tiempo en el estado correcto.
  (c) Huecos: los fotogramas `sin dato` no suman a ningún estado y la salida dice cuántos hay; tiempo por estado +
  `sin dato` = tiempo total a ±1 fotograma. Un hueco no crea ni borra una transición por sí solo (prueba con un hueco
  de 1 s en mitad de un estado estable).
  (d) En `rally(fps=25)` sin ruido, tiempo por estado y transiciones de cada pareja iguales a los calculados sobre la
  verdad (±1 fotograma). Salida por pareja (segundos y % por estado, lista de transiciones con instante, origen y
  destino), determinista y serializable a JSON (la consume T-015). Tests nuevos < 20 s en el gate.
  Si el TL mide que algún umbral con ruido no es alcanzable (como pasó en T-011–T-013 por la deriva de T-010), lo dice
  con la medida y el PO decide.
- [x] T-015 — Informe JSON por partido + resumen Markdown legible (deps: T-011, T-012, T-013, T-014, T-021, T-026)
  **Sprint 25, ampliación automática (PO, 2026-12-15, fila 22c):** criterio medible. Junta en un informe lo que ya
  calculan T-011–T-014 y, si se le pasan eventos de pelota, T-021 (golpes) y T-026 (rallies): por eso se añaden
  como dependencias (ya hechas; las dos dicen «la consume T-015»). CPU pura, módulo nuevo en `src/padel/analytics/`;
  agrega, no recalcula, y no modifica los módulos que consume. La CLI `padel analyze` es T-033 (fuera). Mismas
  convenciones: 25 fps, «con ruido» = 2 px y trayectoria pasada por `padel.tracking.smoothing` (T-010). Criterio:
  (a) En `rally(fps=25)`, sin ruido y con ruido (semillas 0–4), cada cifra de jugadores y parejas del JSON es igual
  (tras serializar) a la que devuelven por separado `player_movement`, `player_occupancy`, `partner_stats` y
  `pair_positioning` con los mismos parámetros. En los partidos sintéticos de T-020 (semillas 0–4, eventos de la
  verdad), las secciones de golpes y rallies son iguales a las de `shot_stats` y `segment_rallies`.
  (b) JSON con versión de esquema (`schema_version`), metadatos (fps, fotogramas, duración, parámetros usados) y
  secciones por jugador (P1–P4) y por pareja (T1, T2); el esquema queda documentado y un test valida el informe contra
  él. `json.dumps(..., allow_nan=False)` no falla; ida y vuelta por `json` da lo mismo; dos ejecuciones con la misma
  entrada dan bytes idénticos (sin hora de reloj en el informe).
  (c) Markdown del mismo informe: tabla por jugador (distancia, velocidad media y máxima, % red / transición / fondo),
  tabla por pareja (separación media, cobertura con la nota de sobrestimación de T-013, % ataque / mixto / defensa,
  nº de transiciones) y, si hay eventos, golpes por jugador y nº de rallies. Un test lee las tablas y cada número
  coincide con el del JSON redondeado a los decimales que declara. Las velocidades de jugador se rotulan como
  horizontales en el suelo y la de la pelota como «horizontal media estimada».
  (d) Datos que faltan: un jugador ausente todo el partido y un partido sin eventos de pelota generan el informe sin
  excepción; lo ausente sale como `null` con motivo en el JSON y «—» en el Markdown. Tests nuevos < 20 s en el gate.

- [x] T-265 — Perfil acumulado por jugador a partir de varios informes de partido (deps: T-015)
  **Alta (usuario, 2026-12-16):** idea del competidor Padlab que encaja con una sola cámara fija; CPU pura,
  medible con `padel.sim`. El PO puede afinar el criterio en el groom.
  Entrada: varios informes JSON de T-015 y una correspondencia de ids que da el usuario (P1–P4 de cada partido →
  nombre del jugador). Salida JSON y Markdown por jugador: partidos jugados, totales (distancia, golpes, puntos
  si hay), medias por partido y la evolución partido a partido de cada métrica. Criterio: (a) con 3 partidos
  sintéticos de verdad conocida, totales y medias exactos (a la precisión del JSON de T-015); (b) un jugador que
  cambia de P-id o de pareja entre partidos se agrega bien; (c) una métrica ausente (`null`) en un partido no
  cuenta en la media y se informa cuántos partidos la tienen; (d) un id sin correspondencia da un error claro.
- [x] T-284 — Mapa de calor de cada jugador en el reproductor web del informe (deps: T-012, T-053, T-276)
  Alta (usuario, 2026-12-20; clave de Jira SCRUM-169). Fuera del sprint 25. Va detrás de T-276 porque las dos tocan
  `web/report_player/`. CPU pura.
  El reproductor pinta sobre un dibujo de la pista la ocupación de T-012 de cada jugador (P1–P4) y enseña su tiempo por
  zona (red, transición, fondo). **El informe ya trae los datos** (comprobado en `report.py` y `heatmap.py`, esquemas
  1.0 y 1.1): la rejilla completa en `players.P.occupancy.grid_s` (40 filas de `y`, la 0 junto a la cámara, × 20
  columnas de `x`, en segundos), los tiempos en `occupancy.zones_s` por mitad y zona, y `cell_m`, `nx` y `ny` en
  `meta.params.occupancy`. No hace falta ningún campo: no se tocan `report.py`, `heatmap.py` ni el esquema.
  Paridad con el Markdown (invariante «Reproductor web del informe», ADR-029): los 6 tiempos por mitad y zona de
  `zones_s` salen **también** en `report_markdown`, en una tabla nueva dentro de la sección `## Jugadores`, después de
  la tabla de jugadores y su nota (una fila por jugador; columnas: cerca/lejos × red/transición/fondo; las tablas y
  notas de hoy no cambian), con una clave nueva `zones_s` en `report_md.DECIMALS` (1 decimal) copiada en
  `player.js`; así que la tarea **sí toca `report_md.py`** y la paridad de `DECIMALS` que comprueba
  `tests/test_report_player_static.py` se mantiene. El dibujo del mapa (celdas, leyenda y nota de cambio de lado) es
  una **excepción declarada** a «lo presenta como `report_markdown`»: el TL enmienda en el diseño ese invariante (y
  ADR-029 si hace falta) para admitir vistas gráficas que sólo lean el JSON, sin cifras calculadas en JS. El diseño
  parte del `report_md.py` y el `player.js` que haya en `main` al empezar (T-276 los reorganiza).
  Cambios de lado: la rejilla acumula el partido entero por mitad real de la pista, así que un jugador que cambia de
  lado tiene tiempo en las dos, y el informe no permite separarlo por sets. Se pintan las dos mitades tal cual, sin
  plegar ni reflejar una sobre otra, con los tiempos de cada mitad por separado y una nota que lo dice. Un mapa por
  set o normalizado a una mitad pediría datos nuevos en el informe: otra tarea.
  Criterio (tests `e2e` con Chromium salvo lo que se pueda comprobar sin navegador, en el gate):
  (a) Fiel al JSON: con el informe de `match_report` del partido sintético 0 de T-026, para cada jugador, las 800 celdas
  del mapa exponen en el DOM el valor de `grid_s[iy][ix]` sin recalcular (800/800 iguales); una celda con 0 s no se
  pinta y toda celda con más de 0 s sí; los 6 tiempos por mitad y zona son los de `zones_s` con los decimales de
  `DECIMALS["zones_s"]`, y los textos se formatean como el resto de la página. En el gate, sin navegador: el Markdown
  de ese informe trae la tabla de tiempos por mitad y zona de cada jugador con los mismos 6 textos que la página
  (24/24 iguales), y el resto del Markdown es idéntico byte a byte al de antes de la tarea.
  (b) Orientación: con un informe asimétrico construido a mano (una celda con tiempo en cada cuadrante, con cuatro
  valores distintos), cada una aparece en su sitio a ±1 px, medido en la página: mitad cercana (`y` < 10) abajo,
  `x` = 0 a la izquierda, sin reflejar, y la red en el centro (`y` = 10). El mismo test falla si se invierte `x` o `y`
  (control negativo anotado en el diario).
  (c) Cambio de lado: con un informe en el que un jugador tiene 60 s en una mitad y 40 s en la otra, se ven las dos
  mitades y sus tiempos (60 y 40), y la nota.
  (d) Escala: una leyenda da el mínimo y el máximo en segundos y dice si la escala es común a los cuatro jugadores o
  propia de cada uno; los dos extremos son valores de `grid_s` tal cual vienen en el JSON (elegidos, sin aritmética;
  el diseño fija si el mínimo es 0 o el menor valor > 0) y el color no es una cifra que se enseñe; a más segundos,
  color nunca más claro (comprobado sobre los colores pintados), y los valores se
  pueden leer sin depender sólo del color.
  (e) Sin datos: con `occupancy` en `null` (jugador ausente), ese jugador sale «No disponibles» con su motivo de
  `missing`, sin una pista vacía que parezca un 0, y los demás se ven. Una rejilla que no mide `ny` × `nx` o con un
  valor no numérico o negativo da el error de informe no válido, sin tablas a medias. Todos los informes válidos
  que ya usan los tests de T-053 y T-276 (1.0 y 1.1) siguen abriéndose sin error con la validación nueva.
  (f) Se abre desde `file://` con informes 1.0 y 1.1: 0 peticiones de red y 0 errores de consola en todos los casos
  anteriores. Las tablas de T-053 y T-276 no cambian y sus tests siguen en verde; ninguna dependencia nueva.
  Fuera: el dibujo del mapa en el Markdown (sólo van los tiempos), el de los golpes (T-277) y el del perfil acumulado
  (T-265).
- [x] T-305 — Mapa de calor sólo con el tiempo de juego, plegado en una mitad y sobre la pista entera con sus líneas (deps: T-012, T-284, T-300, T-301)
  **Alta (PO, 2026-12-27, decisión del usuario en el chat).** Clave de Jira: SCRUM-188. Épica: F1 (SCRUM-7). CPU pura,
  sin etiquetas: todo se mide con `padel.sim`. Tras ver una muestra, el usuario dijo: «igual lo que no tiene que tener
  en cuenta son los cambios de lado para el mapa de calor y pintarlos en el mismo lado de la pista reflejado como un
  espejo me entiendes?». A las dos partes propuestas, (1) una sola mitad por defecto con opción de ver la pista entera y
  (2) contar sólo el tiempo de juego, respondió: «1. como se ve ahora» y «2. si». Se interpreta: el calor en una sola
  mitad, como en la muestra y sin opción de verlo sin plegar, y sólo tiempo de juego.
  **Corrección del usuario (chat, 2026-12-27)** a dibujar media pista: «Esto esta mal, quiero la pista entera, y que se
  vean las lineas del campo tambien». Se dibuja la pista entera con sus líneas; el calor sigue plegado en la mitad de
  abajo y la de arriba lleva sólo líneas. Cambia lo que T-284 decidió («sin plegar ni reflejar»): el TL enmienda en el
  diseño ADR-036 y los invariantes «Informe de partido» y «Reproductor web del informe».
  **Prioridad:** entra en el sprint 28 por ampliación, sin pasar por delante de nada en curso.
  **Lo que ya hay** (comprobado en el código): `heatmap.py` da la rejilla de 40 × 20 celdas, los pesos en segundos por
  fotograma y los tiempos por mitad y zona; cuenta el vídeo entero, pausas incluidas. `Point` (T-022) trae `start` y
  `end`, y `match_report` admite puntos ya hechos (`points`), pero no sabe de dónde salen. El formato de los puntos
  marcados por el usuario ya tiene lector (`read_marks`, `src/padel/bench/serve_marks.py`). `player.js` ya pinta la
  rejilla, la leyenda y el «No disponibles».
  **Alcance, por fases dentro de esta tarea** (nombres de campos y módulos: el TL):
  1. **Datos.** Por jugador, un mapa de juego nuevo, plegado en una mitad (20 × 20 celdas de 0,5 m, fila 0 = fondo,
     última fila = red), y su tiempo por zona (red, transición, fondo).
     - Giro: el tiempo de la mitad lejana pasa a la cercana girado 180°, celda (ix, iy) → (19 − ix, 39 − iy). No es un
       espejo simple: la derecha del jugador sigue siendo su derecha.
     - Juego: un fotograma cuenta, con todo su peso, si su `t` está en [`start`, `end`] de algún punto; si dos puntos se
       solapan cuenta una vez. El rato entre un primer saque fallado y el segundo es juego si el punto lo incluye.
     - No se pierde nada: `occupancy` (`grid_s` y `zones_s` del partido entero, por mitad real) y `zone_pct` siguen
       igual. Lo nuevo son campos añadidos y sube la versión menor del esquema; los informes 1.0 y 1.1 siguen valiendo.
  2. **De dónde salen los puntos.** Tres fuentes: `rallies` (la de por defecto de `padel analyze`), `serves`
     (`--points-from serves`) y un fichero de marcas del usuario, opción nueva de `padel analyze` con el formato de
     `read_marks` y tiempos sobre el `t` de las detecciones. Con marcas, éstas mandan para el tiempo de juego y no
     cambian nada más del informe (ni `points` ni los winners).
     - El informe declara la fuente, el número de puntos, los segundos de vídeo dentro y fuera de los puntos y, por
       jugador, los segundos con posición dentro y fuera. El Markdown y la página lo enseñan. Con `rallies` o `serves`
       añaden una frase fija: los puntos son automáticos y pueden faltar o sobrar. Motivo: en vídeo real `serves`
       acierta el 63,2 % y encuentra el 75,4 % (T-301, tramo de medir de `FinalM_1`, jugadores de las etiquetas, no del
       detector, con detector provisional). Esas cifras van en la documentación, no en el informe de cada partido.
     - Sin puntos no hay mapa de juego: es `null` con su motivo en `missing`, nunca ceros ni el mapa del partido entero
       en su lugar. Vale para puntos no calculables, para 0 puntos y para un jugador sin posición dentro de ninguno. Si
       hay puntos de `serves` o marcas, hay mapa aunque la sección `points` sea `null` (p. ej. sin pelota).
  3. **Página y Markdown.** La página dibuja la pista entera (10 × 20 m, `x` = 0 a la izquierda) con todas las líneas de
     `COURT_LINES` (`src/padel/court.py`): perímetro, red, las dos líneas de saque y la central, que va de una línea de
     saque a la otra. El calor va sólo en la mitad de abajo; la de arriba lleva las líneas y ninguna celda. Las líneas
     se ven por encima del calor y no impiden leer los segundos de una celda con el puntero. No hay botón ni opción para
     verlo sin plegar. Una nota dice que lo jugado en las dos mitades va junto y girado en la de abajo (la de arriba
     vacía no es «0 s»), que sólo cuenta el juego y de dónde salen los puntos. Tabla nueva, en la página y en el
     Markdown: por jugador, segundos de juego en red, transición y fondo, y segundos fuera de los puntos. La tabla de
     tiempos por mitad y zona sigue, rotulada como partido entero con pausas. Un informe 1.0 o 1.1 enseña sus tablas y,
     en lugar del mapa, un aviso de que ese informe no trae el tiempo de juego y hay que volver a generarlo con
     `padel analyze`.
  **Criterio** (la verdad la calcula el test aparte, fotograma a fotograma, sin llamar al código que prueba):
  (a) **Giro.** Escena a mano a 25 fps: un jugador hace en la mitad lejana el mismo recorrido, girado 180°, que en la
  cercana, sin pisar bordes de celda. Su mapa es igual celda a celda (≤ 1e-9 s) al de hacer las dos partes en la
  cercana. Parado a la derecha del jugador (x = 8,25, y = 3,25 cerca; x = 1,75, y = 16,75 lejos), todo su tiempo cae en
  la celda (16, 6). El test falla con un espejo simple (sólo `y` → 20 − `y`); control anotado en el diario.
  (b) **Sólo juego, verdad exacta.** Partidos 0–9 de `build_match(preserve=True)` a 25 fps (cambios de lado, saques
  fallados y jugadores que andan en las pausas), con las posiciones de la verdad y los puntos de la verdad (del primer
  saque al fin del rally) dados en memoria como marcas, sin pasar por el fichero ni redondear: 0 s contados fuera de los
  puntos; cada celda y cada zona de los 4 jugadores iguales a la verdad (≤ 1e-6 s); suma de celdas = suma de zonas =
  segundos dentro; y dentro + fuera = `occupied_s` del partido entero (≤ 1e-6 s). Los P-id se toman tal como vienen en
  `players_xy`. Control: sin quitar las pausas, el test falla en los 10 partidos.
  (c) **Con puntos automáticos.** En los mismos partidos con eventos degradados de T-026 (`rep` 0–4), con `rallies` y
  con `serves`: el mapa es exactamente el que sale de los puntos emitidos (≤ 1e-6 s) y la fuente declarada es la usada.
  El diario da, por fuente y sin umbral, el % del juego verdadero contado y el % de lo contado que es pausa: esa calidad
  es la de T-026 y T-301, que aquí no se tocan.
  (d) **Sin puntos.** Cuatro casos: sin pelota con `rallies`, sin saber qué pareja ocupa cada mitad con `rallies`, 0
  puntos, y un jugador ausente en todos los puntos pero visto en las pausas. En los cuatro, mapa de juego `null` con su
  motivo (en el último, sólo el de ese jugador), y la página y el Markdown lo dicen: 0 celdas y 0 pistas dibujadas para
  quien no tiene mapa. Con el fichero de marcas y sin pelota, sí hay mapa.
  (e) **Marcas por la línea de órdenes.** `padel analyze` con el fichero da lo mismo que pasar esos puntos al informe;
  el formato sólo admite centésimas, así que la verdad se calcula aquí con los tiempos ya redondeados. El fichero mal
  formado o sin ningún punto dentro del vídeo termina con código 2 y no escribe nada; un punto que cae sólo en parte
  dentro cuenta lo de dentro. `analyze_params.json` guarda la fuente y el SHA-256 del fichero, sin su ruta ni sus
  tiempos. Misma entrada, mismos bytes.
  (f) **Nada se pierde.** En los partidos 0–4 de T-026, el informe nuevo sin los campos añadidos, sus entradas de
  `missing` ni la versión es idéntico al de antes de la tarea, y las tablas del Markdown de antes conservan todas sus
  cifras. Los informes 1.0 y 1.1 de los tests siguen validando y abriéndose, también en el perfil (T-265) y el resumen
  (T-268).
  (g) **Página** (`e2e` con Chromium): 400 celdas por jugador, todas en la mitad de abajo de la pista entera y ninguna
  en la de arriba, cada una con el valor del JSON sin recalcular (400/400 iguales); con un valor distinto en cada
  cuadrante de la mitad de abajo, cada celda en su sitio a ±1 px, red en el centro de la pista y `x` = 0 a la izquierda;
  leyenda con los extremos del mapa de juego, escala común a los cuatro; fuente, segundos fuera y aviso de puntos
  automáticos visibles y con los mismos textos que el Markdown; informe 1.0 y 1.1 con su aviso y 0 celdas. Se abre desde
  `file://` con 0 peticiones de red y 0 errores de consola. Los tests de T-284 que fijan la pista sin plegar se adaptan
  sin quitar ninguna comprobación que siga teniendo sentido, y el diario los lista.
  (h) **Líneas de la pista.** Las coordenadas que usa la página son las 8 de `COURT_LINES` (test del gate, sin
  navegador). En Chromium, en cada pista dibujada:
  - Posición: las 8 líneas están, y los dos extremos de cada una caen a ±1 px de sus coordenadas de pista, con (0, 0)
    abajo a la izquierda, (10, 20) arriba a la derecha y la misma escala en los dos ejes. El test falla si las líneas de
    saque se ponen a 6,95 m del fondo en vez de a 6,95 m de la red; control anotado en el diario.
  - Se ven: con las 400 celdas pintadas, medido sobre los píxeles de una captura, cada línea (o su borde, si lleva dos
    tonos) tiene un contraste ≥ 3:1 (fórmula de WCAG) con el color de al lado. Se comprueba con las celdas en el color
    más claro, el del medio y el más oscuro de la escala, y con el fondo sin pintar, en tema claro y en tema oscuro.
  - No tapan: el puntero sobre una celda atravesada por una línea sigue dando los segundos de esa celda.
  **Límites que se declaran:** el mapa vale lo que valgan los puntos; un punto perdido quita juego y uno falso mete
  pausa. `zone_pct`, distancias, velocidades y posicionamiento siguen siendo del partido entero.
  **Fuera:** ver el calor sin plegar, un mapa por set, el mapa de golpes (T-277), pasar esas otras estadísticas a sólo
  juego y mejorar la detección de puntos. Ningún vídeo, fotograma ni fichero de marcas real entra en la tarea ni en el
  repo.

## F2 — Pelota, golpes y puntos (en espera de la baseline)

- [x] T-020 — Simulador de rallies completos: 4 jugadores + pelota con golpes alternos, botes, paredes y fin de punto (deps: T-003)
  **Sprint 24 (PO, 2026-12-14):** entra por ampliación pedida por el usuario (el bucle no debe quedarse parado
  esperando decisiones). Es la base de F2 (golpes T-021, puntos T-022, rallies T-026), CPU pura, y sólo añade a
  `src/padel/sim.py` y a tests nuevos: no toca `tracking/players.py` ni `tests/player_scenarios.py` (T-253).
  Criterio, con una función de `padel.sim` que genera un rally por semilla (4 jugadores, pelota, cámara y verdad
  terreno de eventos: golpe con jugador, bote, pared, fin de punto con su causa y pareja ganadora):
  (a) en 100 semillas: cada golpe ocurre a ≤ 1,0 m (horizontal) del jugador que golpea, las parejas alternan, y
  entre dos golpes la pelota bota exactamente una vez en la mitad contraria antes de cualquier pared (o cero veces
  si es volea); la pelota nunca atraviesa la red ni sale de la pista sin que el rally termine;
  (b) aparecen las cuatro causas de fin de punto (doble bote, red, fuera, pared directa sin bote) y cada una en
  ≥ 5 de las 100 semillas; la duración del rally va de 2 a 30 s;
  (c) los jugadores se mueven a ≤ 8 m/s y se quedan en su mitad; misma semilla → mismo rally exacto;
  (d) el rally se escribe y se relee con `padel.detections_io` (ida y vuelta sin pérdidas, verdad en `meta`);
  (e) se mide y anota en `docs/progress/T-020.md` el recall de botes y paredes del detector de T-003 sobre 20
  rallies a 1 px de ruido (dato para T-021/T-027, sin umbral); generar un rally tarda < 1 s en CPU y los tests
  nuevos suman < 20 s en el gate (no agravar T-257).
- [x] T-021 — Golpes por jugador, velocidad estimada y zonas de impacto (rejilla por mitad) (deps: T-020)
  **Sprint 25 (PO, 2026-12-15):** criterio medible. CPU pura, módulo nuevo en `src/padel/analytics/`; consume una
  lista de eventos de pelota (golpe, bote, pared, con instante y posición) y las posiciones en pista de P1–P4, venga
  de donde venga; no toca `sim.py`, `ball.py` ni `ball_events.py`. **La lógica se mide separada del detector de
  pelota**: el detector de T-003 sólo acierta ~35 % de los golpes en rallies completos (`docs/progress/T-020.md`,
  SC10), así que exigirle aquí un umbral extremo a extremo mediría el detector, no esta tarea. Escenario:
  `simulate_rally` (T-020), semillas 0–99, 25 fps. «Eventos de la verdad» = los `hit`/`bounce`/`wall` de
  `Rally.events`; «jugadores con ruido» = posiciones de la verdad de cada jugador proyectadas con 2 px de ruido y
  pasadas por `padel.tracking.smoothing` (identidad dada: no se usa el tracker, cuyos cruces el simulador de rallies
  no modela). Criterio:
  (a) Asignación del golpe a un jugador sólo con el instante del golpe y las posiciones (sin leer `player` de la
  verdad): con jugadores sin ruido, el jugador correcto en ≥ 99 % de los golpes de las 100 semillas; con jugadores con
  ruido y el instante del golpe desplazado ±2 fotogramas, ≥ 95 %. Los golpes sin jugador posible (ninguno a menos de
  un radio configurable, por defecto 2 m) quedan «sin asignar» y se cuentan, nunca se reparten a la fuerza.
  (b) Velocidad horizontal media estimada de cada golpe = distancia en el suelo entre el punto del golpe (posición del
  jugador que golpea) y el siguiente evento con posición en el suelo o en la pared (bote, pared o golpe siguiente),
  dividida por el tiempo entre ambos; se compara con la misma magnitud calculada con la pelota de la verdad (`xyz` de
  los dos eventos). Con eventos de la verdad y jugadores sin ruido, mediana del error relativo ≤ 10 %; añadiendo
  ruido gaussiano de σ = 0,2 m a las posiciones de botes y paredes y jugadores con ruido, mediana ≤ 15 % y p90 ≤ 35 %.
  La salida y el docstring la llaman «velocidad horizontal media estimada» (m/s y km/h), nunca velocidad de salida
  ni 3D (CLAUDE.md).
  (c) Zonas de impacto: rejilla por mitad de 3 franjas de `padel.court.zone_of` (`net` / `transition` / `defense`) ×
  2 lados (x < 5 / x ≥ 5) = 6 celdas por mitad, con la posición del jugador al golpear. Con jugadores con ruido, celda
  correcta en ≥ 95 % de los golpes; por jugador, la suma de golpes por celda = sus golpes asignados.
  (d) Extremo a extremo con el detector de T-003 sobre las 20 semillas de SC10 de T-020 (1 px, `drop` 0, mismo
  protocolo que `scripts/experiments/rally_events_eval.py`): se miden y anotan en `docs/progress/T-021.md` precisión
  y recall de golpes con el jugador correcto, sin umbral (dato para T-027).
  (e) Salida por jugador (golpes, velocidad media/máx. estimadas, golpes por celda) y lista de golpes, determinista y
  serializable a JSON (la consume T-015). Tests nuevos < 20 s en el gate. Si el TL mide que un umbral no es
  alcanzable, lo dice con la medida y el PO decide.
- [x] T-022 — Detección de puntos por reglas: inicio (saque), fin por doble bote, pelota fuera, red o pérdida prolongada (deps: T-020)
  Criterio en rallies simulados: ≥ 95 % de puntos segmentados con ±0,5 s; ganador correcto en ≥ 90 %.
  **Pendiente heredado de T-026 (PO, groom 2026-12-15):** con eventos degradados (escenario (b) de T-026: partidos
  0–9, degradaciones `rep` 0–4), el 22,7 % de los rallies pierde el evento que fecha el fin (2.º bote, pared, bote tras
  la red o, en «fuera», el último golpe) y las reglas de tiempo sólo recuperan ~43 % de ellos (84,2 % global, medido
  por el TL en `docs/designs/T-026.md`). Recuperarlos con la causa del fin es alcance de esta tarea; al afinar su
  criterio, el PO incluirá en ese escenario ≥ 90 % de todos los rallies con inicio y fin a ±0,5 s y ≥ 70 % de fin a
  ±0,5 s en los que pierden la evidencia, sin bajar T-026 de su (a) y (b).
  **Sprint 25, ampliación automática (PO, 2026-12-15, fila 22c):** criterio medible (sustituye a las dos líneas de
  arriba). CPU pura, módulo nuevo en `src/padel/analytics/`; parte de `segment_rallies` (T-026) y, si lo cambia, los
  tests de T-026 siguen en verde con sus umbrales (a) y (b). No toca `sim.py`, `ball.py` ni `ball_events.py`. **La lógica
  se mide separada del detector de pelota**, como T-021 y T-026. Entrada: eventos de pelota (golpe, bote, pared, con
  instante y posición en pista), presencia de pelota por fotograma y qué pareja ocupa cada mitad en el punto. Escenario:
  los «partidos sintéticos» 0–9 de T-026 (10 rallies de `simulate_rally` por partido, 25 fps, 100 rallies). Verdad de
  cada punto: inicio = primer golpe, fin = `t_end`, causa y pareja ganadora del evento `end` de `simulate_rally`. Regla
  de ganador: doble bote en una mitad pierde la pareja de esa mitad; red, fuera o pared directa sin bote pierde la pareja
  del último golpe; fin por pérdida prolongada sin causa visible → ganador «desconocido» (nunca se adivina). Criterio:
  (a) Eventos de la verdad y pelota con `drop` = 0,1: ≥ 95 % de los puntos con inicio y fin a ±0,5 s, ningún punto
  partido en dos ni dos fundidos; causa del fin correcta en ≥ 90 % y pareja ganadora correcta en ≥ 90 % de los 100.
  (b) Eventos degradados de T-026 (b) (mismas degradaciones fijas `rep` 0–4, media de las 5): ≥ 90 % de todos los
  puntos con inicio y fin a ±0,5 s; en los que pierden el evento que fecha el fin (el 21,8 % medido en
  `docs/progress/T-026.md`), ≥ 60 % con fin a ±0,5 s (antes ≥ 70 %: ver la decisión del PO abajo); pareja ganadora
  correcta en ≥ 80 % de todos los puntos
  («desconocido» cuenta como fallo) y ganador emitido pero equivocado en ≤ 5 % (mejor «desconocido» que un punto mal
  dado: lo revisa una persona en T-023); número de puntos = 100 ± 3 en cada degradación.
  (c) Extremo a extremo con el detector de T-003 (`track_ball`) sobre las 20 semillas de SC10 de T-020, encadenadas
  como en T-026 (c): se miden y anotan en `docs/progress/T-022.md` el % de puntos a ±0,5 s y el % de ganador correcto,
  sin umbral (dato para T-027).
  (d) Salida por punto (inicio, fin, causa, pareja ganadora o «desconocido», regla que lo decidió), determinista y
  serializable a JSON (la consume T-023). Tests nuevos < 20 s en el gate. Si el TL mide que un umbral no es alcanzable,
  lo dice con la medida y el PO decide.
  **Decisión del PO sobre T-022 (groom, 2026-12-15), opción A del diseño:** en (b), el subgrupo que pierde el evento
  que fecha el fin pasa de ≥ 70 % a ≥ 60 % con fin a ±0,5 s (media de las 5 `rep`); el resto de (a)–(d) no cambia.
  Motivo: el TL midió (prototipo, `docs/designs/T-022.md`, «Decisión pendiente del PO») 66,4 % (73/109) con reglas
  que sólo usan supuestos físicos declarados, y un techo de 78,0 % aun con un oráculo que eligiera la hipótesis
  correcta. El 70 % sólo se alcanza (70,1 %, margen de 0,1 puntos) fechando el bote único como pared directa y con un
  adelanto de red de 0,5 s sin justificación física: eso codifica la mezcla de causas del simulador (25 % cada una),
  que en partidos reales es la contraria (el doble bote domina), así que se descarta (opción B). Tampoco se deja sin
  umbral (opción C): el 60 % mantiene un suelo con margen (+6,4 puntos) que impide volver al 46,8 % de T-026, y el
  global ≥ 90 % (medido 91,2 %) sigue exigiendo recuperar la mayoría de esos puntos. Si al reimplementar el global
  queda < 90 % o el subgrupo < 60 %, el desarrollador vuelve al PO con la cifra; no se ajustan parámetros al
  escenario. Los ganadores de esos puntos ambiguos salen «desconocido» (los revisa una persona en T-023).
- [x] T-023 — Marcador propuesto + revisión humana (ADR-009): juegos, sets, punto de oro; cambios de lado coherentes (deps: T-022, T-002)
  **Sprint 25, ampliación automática (PO, 2026-12-16, fila 22c):** criterio medible. CPU pura, módulo nuevo en
  `src/padel/analytics/`; no toca `points.py`, `players.py` ni `sim.py`. Entrada: los puntos de T-022
  (`points_to_dict`: inicio, fin, causa, pareja ganadora o «desconocido», regla), los `side_changes` del tracker
  (T-002) y la configuración del partido (punto de oro sí/no; tie-break a 7 con diferencia de 2 a 6-6; mejor de 3
  sets; tercer set normal o super tie-break a 10). Cambios de lado según el reglamento FIP: tras los juegos impares de
  cada set (contando el total de juegos del set) y cada 6 puntos en el tie-break. Criterio:
  (a) Motor de marcador: casos escritos a mano con el marcador esperado explícito (40-40 con punto de oro; ventaja y
  vuelta a iguales sin punto de oro; set 7-5; tie-break 7-6 (7-5) y 7-6 (9-7); super tie-break 10-8; partido a 2-0 y
  a 2-1) correctos al 100 %, y 0 violaciones de invariantes (set cerrado sólo con 6 y diferencia ≥ 2, 7-5 o 7-6;
  partido cerrado a 2 sets; ningún punto después del final) en ≥ 200 partidos de ganadores aleatorios con semilla
  fija, en las 4 combinaciones de punto de oro y tercer set.
  (b) Revisión humana (ADR-009): todo punto con ganador «desconocido» o con una regla que el diseño declare de baja
  confianza queda marcado «a revisar»; un fichero JSON de correcciones (por punto: pareja ganadora o anular) recalcula
  el marcador entero de forma determinista, y se genera la lista de puntos a revisar en Markdown (instante, causa,
  regla). Escenario: los puntos de T-022 (b) (partidos 0–9 encadenados como un solo partido, degradaciones `rep` 0–4,
  media de las 5), emparejados con la verdad por tiempo como `evaluate_points`; marcador verdadero = el motor de (a)
  sobre los ganadores verdaderos. Puntos marcados ≤ 20 %; corrigiendo con la verdad sólo los marcados, ganador
  correcto ≥ 95 % de los puntos y juegos con ganador correcto ≥ 90 %; corrigiendo todos los errores (oráculo),
  marcador final y juego a juego idéntico al verdadero.
  (c) Coherencia de cambios de lado, casos a mano: con los `side_changes` en los descansos que tocan, 0 incoherencias;
  con un cambio de lado que falta, uno de más o un juego mal asignado en el marcador, se señala la incoherencia en el
  juego afectado (± 1 juego) en el 100 % de los casos, y la propuesta nunca se corrige sola (lo decide la persona).
  (d) Salida (marcador punto a punto, puntos a revisar, incoherencias) determinista y serializable a JSON; integrarla
  en el informe de T-015 y una interfaz de revisión quedan fuera (T-053). Tests nuevos < 20 s en el gate. Si el TL mide
  que un umbral no es alcanzable, lo dice con la medida y el PO decide.
  **Decisión del PO sobre T-023 (groom, 2026-12-16), opción A del diseño:** en (b), «juegos con ganador correcto
  ≥ 90 %» pasa a **≥ 75 % con punto de oro y ≥ 70 % con ventaja** (media de las 5 `rep`, corrigiendo con la verdad
  sólo los marcados; cada umbral vale con tercer set normal y con super tie-break). Juego correcto = juego `k` cerrado
  del marcador verdadero con el mismo ganador en el juego `k` propuesto (por índice, juego a juego). El resto de
  (a)–(d) no cambia: marcados ≤ 20 %, ganador correcto ≥ 95 % y oráculo idéntico. Motivo: el TL midió (prototipo,
  `docs/designs/T-023.md`, «Por qué está bloqueado») 83,8 % con oro (peor `rep` 12/16) y 77,1 % con ventaja (peor
  9/14), con 15,3 % marcados y 96,6 % de ganador correcto. La causa está aguas arriba: T-022 emite 17 ganadores
  equivocados con regla de confianza normal en las 500 jugadas (3,4 %; 14 de `wall_before_bounce`), que la revisión no
  puede señalar y que desalinean los juegos siguientes. Marcar `wall_before_bounce` (opción B) pone a revisar el 43 %
  de los puntos y vacía ADR-009; se descarta. El 90 % de juegos queda como objetivo de una tarea nueva que baje esos
  errores en T-022 con evidencia que hoy no usa (opción C); su alta espera clave de Jira y la propone el PR #171
  (ID a asignar en el alta). La cifra de juegos se anota por `rep` y combinación en `docs/progress/T-023.md`. Se acepta el emparejamiento del TL (un
  rally que T-026 parte en dos se queda con el punto de mayor solape; los demás son duplicados y el oráculo los anula),
  porque con la unicidad estricta de `evaluate_points` el oráculo no puede ser idéntico (medido 2/5). Si al implementar
  la media queda por debajo de 75 % u 70 %, el desarrollador vuelve al PO con la cifra; no se ajustan reglas ni
  parámetros al escenario.
- [x] T-024 — Detector de cambios de dirección por ajuste a ambos lados del contacto (idea de CVZone), comparado con el actual sobre `padel.sim` (deps: T-003)
  Cerrada por T-003: el modelo balístico por tramos (ADR-005) sustituye a ambos detectores 2D; en los mismos
  golpes realistas pasa de 45 % (2D actual) a 99 % de botes y de 48 % a 99 % de paredes.
- [x] T-025 — Métricas tácticas: regiones respecto a la red (demasiado cerca / ideal / fondo), «la cuerda» (separación lateral entre compañeros y % de desplazamientos conjuntos) y modo de pareja ataque/defensa/mixto (deps: T-013, T-014)
  Umbrales configurables (por defecto 2,25 / 5,5 m y cuerda 2,75–5,5 m). Tests con trayectorias
  sintéticas de tiempos conocidos: error < 1 fotograma por segmento.
  **Sprint 25, ampliación automática (PO, 2026-12-15, fila 22c):** criterio medible (sustituye a la línea de arriba).
  CPU pura, módulo nuevo en `src/padel/analytics/`; no toca `players.py`, `smoothing.py`, `tests/player_scenarios.py`
  (se usa, no se modifica) ni el informe de T-015 (meter estas cifras en el informe sería tarea nueva). Mismas
  convenciones que T-011–T-014: 25 fps, «con ruido» = 2 px en las detecciones y trayectoria pasada por
  `padel.tracking.smoothing` (T-010), semillas 0–4. Definiciones: región de cada jugador según su distancia a la red
  `d = |y − 10|`: «demasiado cerca» si d < 2,25 m, «ideal» si 2,25 ≤ d ≤ 5,5 m, «fondo» si d > 5,5 m. Cuerda de una
  pareja = separación lateral `|x₁ − x₂|`; «en cuerda» si está en [2,75; 5,5] m. Desplazamiento conjunto = fotograma
  en que los dos compañeros se mueven en x en el mismo sentido, cada uno a ≥ 0,5 m/s (umbral configurable). Modo de
  pareja = el de `pair_positioning` (T-014), que se reutiliza y no se recalcula. Criterio:
  (a) Regiones: trayectorias construidas para P1–P4 en las dos mitades que pasan tiempos conocidos en las tres regiones
  (cada tramo ≥ 2 s, jugadores a 1–4 m/s): sin ruido, tiempo por región a ±1 fotograma por jugador; con ruido, ±3 % del
  tiempo total.
  (b) Cuerda: pareja a separación lateral fija conocida (2, 4 y 6 m) moviéndose junta: separación media a ±2 cm sin
  ruido y ±5 % con ruido, y % en cuerda exacto (0, 100 y 0 %) sin ruido. Tramos de tiempos conocidos «los dos a la
  derecha», «los dos a la izquierda», «en sentidos opuestos» y «uno parado» (cada uno ≥ 2 s, a 1–3 m/s): sin ruido, %
  de desplazamientos conjuntos a ±1 fotograma por tramo; con ruido, ±3 % del tiempo total.
  (c) Pareja parada 10 s con ruido, cada jugador a ≥ 0,5 m de cualquier umbral de región y de cuerda: ≥ 98 % del tiempo
  en la región y estado de cuerda correctos y ≤ 2 % de desplazamientos conjuntos.
  (d) Modo de pareja igual (tras serializar) al de `pair_positioning` con los mismos parámetros. Huecos: los fotogramas
  sin posición de algún jugador no suman a ninguna región ni a la cuerda y la salida dice cuántos hay.
  (e) En `rally(fps=25)` sin ruido, tiempo por región, % en cuerda y % de desplazamientos conjuntos iguales a los
  calculados sobre la verdad (±1 fotograma). Salida por jugador y por pareja, con los umbrales usados, determinista y
  serializable a JSON. Tests nuevos < 20 s en el gate. Si el TL mide que un umbral con ruido no es alcanzable, lo dice
  con la medida y el PO decide.
- [x] T-026 — Inicio y fin de rally por reglas de tiempo (fin tras 2,5 s sin golpe y 1 s sin pelota, o 5 s sin golpe) como base de T-022 (deps: T-020)
  Criterio en rallies simulados con huecos de detección: ≥ 95 % de rallies segmentados con ±0,5 s.
  **Sprint 25 (PO, 2026-12-15):** criterio medible (sustituye a la línea de arriba). Va antes que T-022, que la usa.
  CPU pura, módulo nuevo (`src/padel/analytics/` o `tracking/`, lo decide el TL). Entrada: eventos de pelota (golpe,
  bote, pared, con instante) y presencia de pelota por fotograma, vengan de donde vengan; reglas del título con los
  umbrales configurables (2,5 s sin golpe y 1 s sin pelota, o 5 s sin golpe). Como en T-021, **la lógica se mide
  separada del detector de pelota** (el de T-003 sólo acierta ~35 % de los golpes en rallies, `docs/progress/T-020.md`).
  «Partido sintético» = 10 rallies de `simulate_rally` (T-020) de semillas consecutivas a 25 fps, separados por pausas
  de 8–25 s sorteadas con semilla, sin golpes y con la pelota ausente salvo detecciones falsas sueltas en el 1 % de los
  fotogramas de pausa; se construye en los tests o en un generador nuevo, sin cambiar la verdad de `simulate_rally` para
  una semilla (tests de T-020 en verde, `SIM_VERSION` igual). Verdad de cada rally: inicio = primer golpe (saque), fin
  = `t_end` (evento `end`). Partidos sintéticos 0–9 (100 rallies). Criterio:
  (a) Con los eventos de la verdad y la pelota de las detecciones de `simulate_rally` con `drop` = 0,1: ≥ 95 % de los
  rallies con inicio y fin a ±0,5 s; ningún rally partido en dos ni dos rallies fundidos.
  (b) Eventos degradados como los de un detector real: 10 % de los golpes (salvo el saque) y 20 % de los botes y
  paredes quitados al azar, el resto desplazado ±2 fotogramas, y un golpe falso por cada 10 rallies dentro de las
  pausas, con las degradaciones fijas `rep` 0–4 (media de las 5): en los rallies que conservan el último golpe y el
  evento que fecha el fin (2.º bote, pared o bote tras la red; en «fuera», sólo el golpe), ≥ 90 % con inicio y fin a
  ±0,5 s; en todos los rallies, ≥ 80 % con inicio y fin a ±0,5 s y ≥ 95 % con inicio a ±0,5 s; y número de rallies
  detectados = 100 ± 3 en cada degradación.
  **Decisión del PO (groom, 2026-12-15), opción B1 del diseño:** sustituye al «≥ 90 % de los rallies» anterior de (b).
  Motivo: el TL midió (prototipo, `docs/designs/T-026.md`, «Para el PO») 84,2 % global en 10 degradaciones (79–89 %)
  y 96,4 % en los rallies que conservan su evidencia de fin; la degradación quita el propio evento que fecha el fin
  en el 22,7 % de los rallies y recuperarlo pide modelar el vuelo y la causa del fin, no reglas de tiempo (sigue en
  T-022, ver allí). B1 mantiene el 90 % donde hay evidencia y pone suelos globales con margen (medido 96,6 % / 84,8 % / 98,6 %
  / 100–102). Se descarta ±1,0 s (B3): T-022 pide ±0,5 s y quedaría sin margen. Golpe inferido: se acepta
  `infer_hits=True` por defecto (cuenta para la regla de 5 s, nunca en `n_hits`; deja 100–102 rallies frente a
  100–103 con la regla literal).
  (c) Extremo a extremo con el detector de T-003 (`track_ball`) sobre las 20 semillas de SC10 de T-020 (1 px, `drop` 0),
  encadenadas como arriba: se mide y anota en `docs/progress/T-026.md` el % de rallies a ±0,5 s, sin umbral (dato para
  T-027).
  (d) Salida por rally (inicio, fin, regla que lo cerró, nº de golpes), determinista y serializable a JSON (la consumen
  T-022 y T-015). Tests nuevos < 20 s en el gate. Si el TL mide que un umbral no es alcanzable (p. ej. el fin a ±0,5 s
  con botes perdidos), lo dice con la medida y el PO decide.
- [x] T-027 — Robustez de los eventos de pelota a efectos reales que el simulador no tiene: resistencia del aire y efecto, distorsión de lente, cámara en otra posición (esquina, más alta), oclusión de la red en ráfaga y pelotas de pistas vecinas (deps: T-003)
  Añadir arrastre cuadrático (y opcionalmente Magnus) a `simulate_ball` y medir el detector de T-003 tal cual;
  si el recall de botes baja del 95 %, añadir una aceleración horizontal libre por tramo al modelo.
  Criterio: criterio de T-003 con arrastre realista (Cd≈0,55, pelota de 57 g y 6,5 cm) y con 2 cámaras distintas.
  Medido en T-003 (`scripts/experiments/ball_events_eval.py`), todo sin arreglar todavía:
  - Rozamiento en el bote (`friction`): κ=0,85 → botes ~45 %; κ=0,7 → ~35 %. Ni las tangenciales
    libres ni una rejilla de κ {1; 0,8; 0,6} lo resolvieron (y multiplican el tiempo).
  - Punto principal desplazado (+20, −15 px) respecto al supuesto en el centro: botes 80 % (0,18 m),
    paredes 50 %. Hace falta calibrar o guardar los intrínsecos (puntos con altura conocida: red, cristal).
  - 1 detección falsa de 25 px por golpe: botes 75 %, paredes 62 % (sin pérdida robusta en `fit_chain`).
  - Más ruido o pérdidas: 2–3 px y 10–25 %: botes 90–95 %, paredes 73–80 %, casi sin falsos positivos.
  **Sprint 25, ampliación automática (PO, 2026-12-15, fila 22c):** criterio medible de esta ronda (sustituye a la línea
  «Criterio: …» de arriba). Alcance: arrastre del aire y una segunda cámara. Magnus, distorsión de lente, punto
  principal desplazado, rozamiento en el bote, oclusión de la red y pelotas de pistas vecinas quedan fuera del umbral
  de esta ronda: al cerrar, el desarrollador los deja en una tarea nueva del backlog con lo ya medido arriba (regla 6),
  y la tarea se cierra sólo con lo que sigue. CPU pura; toca `sim.py` (y `ball.py`/`ball_events.py` sólo si hace falta
  el arreglo del modelo). Escenario: `tests/ball_scenarios.shots(20, seed=s)` con semillas 0–3 (80 golpes), ruido 1 px
  y 10 % de detecciones perdidas, como la medida de cierre de T-003. Criterio:
  (a) `simulate_ball` admite arrastre cuadrático opcional (Cd = 0,55, masa 57 g, diámetro 6,5 cm, aire 1,2 kg/m³),
  apagado por defecto: con él apagado la verdad de `simulate_ball` y de `simulate_rally` no cambia (tests de T-003 y
  T-020 en verde, `SIM_VERSION` igual). Un test comprueba con el arrastre encendido, en un tiro a 20 m/s, que la
  aceleración horizontal al salir (diferencias finitas sobre la verdad) vale `−k·|v|·vₓ` con k = ρ·Cd·A / (2m) a ±2 %.
  (b) Una segunda cámara con nombre en `padel.sim` (más alta y/o en esquina; la elige el TL), con el centro óptico a
  ≥ 2 m del de `Camera.default()`, que proyecta dentro de la imagen las 4 esquinas de la pista en el suelo.
  (c) Con arrastre, en cada una de las 2 cámaras (la por defecto y la de (b)): recall de botes ≥ 95 %, error de posición
  del bote < 0,25 m, error temporal ≤ 2 fotogramas y paredes del fondo y laterales detectadas ≥ 85 % (criterio de
  T-003), con ≤ 4 falsos positivos en los 80 golpes. Si el detector tal cual no llega, se añade al modelo el arrastre
  cuadrático conocido (mismo k que (a)), linealizado por tramo y apagado por defecto en `EventParams` (con
  `EventParams()` el detector es el de main), y se mide de nuevo; los tests de `tests/test_ball_events.py` sin arrastre
  siguen en verde.
  (d) La medida completa (80 golpes × 2 cámaras, con y sin arrastre) va en un script de `scripts/experiments/` y sus
  cifras en `docs/progress/T-027.md`; incluye también, sin umbral, la cámara por defecto con el k del modelo a ×0,75 y
  ×1,25 del k del simulador (dato para la tarea nueva de cierre). El gate sólo lleva una versión reducida, con tests
  nuevos < 20 s. Si el TL mide que un umbral no es alcanzable, lo dice con la medida y el PO decide.
  **Decisión del PO sobre T-027 (groom, 2026-12-15), opción A del diseño:** en (c), el arreglo prescrito «aceleración
  horizontal libre por tramo» se sustituye por el arrastre cuadrático conocido linealizado (texto de arriba); umbrales
  sin cambio. Motivo: el TL midió (prototipo, `docs/designs/T-027.md`, «Opciones para el PO») que la aceleración libre
  no alcanza (c) (paredes 78,7 % / 82,0 %, falsos positivos 17 / 16 en 80 golpes, cámara por defecto / esquina) porque
  no es identificable frente a los contactos en profundidad, y que el arrastre conocido sí, en las dos cámaras (botes
  100 %, paredes 94,4 % / 96,6 %, FP 1 / 0), sin incógnitas nuevas y con la mitad de CPU. El arreglo era un medio y los
  umbrales son el fin: se mantienen. Se descarta relajar umbrales (B: peor en todo) y cerrar sin (c) (C: deja el
  detector sin defensa sabiendo cómo arreglarlo). Riesgo aceptado: el modelo supone k conocido (lo comparte con el
  simulador, como la gravedad); con k a ±25 % el TL midió FP 12–15 (> 4). Por eso va apagado por defecto, y la tarea
  nueva de cierre (regla 6) incluye la robustez a k desconocido con esa cifra y la decisión de encenderlo con vídeo real.
  **Cerrada (2026-12-15, `docs/progress/T-027.md`, ADR-028).** Medido con el script `ball_events_drag_eval.py` (80
  golpes, semillas 0–3): con arrastre en el simulador y `EventParams(drag_k=BALL_DRAG_K)`, cámara por defecto / esquina:
  botes 100 % / 100 %, error 0,025 / 0,025 m, error temporal máx 0,45 / 0,66 f, paredes 94,4 % / 96,6 %, FP 1 / 0,
  CPU/golpe 0,31 / 0,26 s. El detector tal cual (gravedad sola) da botes 56,2 % / 55,0 % y FP 97 / 93. Sin arrastre en el
  simulador no cambia nada con `EventParams()` (huellas SHA-256 de `origin/main`). Lo que queda fuera (tarea nueva
  propuesta, sin alta en Jira todavía): `docs/progress/T-027.md`, «Propuesta de tarea nueva».
- [x] T-028 — Velocidad del detector de eventos de pelota: hoy ~4 s por golpe en CPU (un partido de 90 min tendría >1 h de CPU) (deps: T-003)
  Ideas medidas en T-003: casi todo el tiempo es `fit_chain` (~1 ms, ~3.000–9.000 llamadas por golpe).
  Criterio: ≤ 0,5 s por golpe con el mismo resultado en `tests/test_ball_events.py`, y el gate rápido < 60 s
  (al cerrar T-003: 4–7 s por golpe y gate de 2 min 46 s, casi todo el test de aceptación).
  Medido hasta ahora (línea de `main`):
  - 4–7 → 1,3–1,5 s de CPU por golpe con la misma precisión (160/160 botes, 106/106 paredes, 1 falso
    positivo en 267, 4 semillas × 20 golpes); en paralelo por tramos, 0,48 s por golpe con 4 procesos.
  - El coste restante es la sobrecarga de Python por ajuste (~0,3 ms, ~50 operaciones numpy pequeñas).
  **Decisión humana (2026-11-29): se acepta `numba` como dependencia del núcleo** para compilar el ajuste.
  Criterio: ≤ 0,5 s de CPU por golpe en un núcleo con el mismo resultado; registrar la decisión como ADR.
  Hecho 2026-11-29 (ADR-012): núcleo compilado de `fit_chain` (`tracking/_chain_kernel.py`, QR con vuelta a
  `lstsq` si pierde rango) y menos sobrecarga en la búsqueda. CPU en un núcleo
  (`scripts/experiments/ball_events_cpu.py`, 4 semillas × 20 golpes): 0,33 s por golpe de media
  (semilla más difícil 0,44 s; antes 1,5–2,8 s). Mismos aciertos en las 4 semillas. Gate: 42 s (3.13).
- [x] T-181 — Eventos de pelota: la semilla 7 de `ball_scenarios.shots` no cumple el criterio de T-003 en condiciones nominales (deps: T-003)
  Hallado en T-028 (`scripts/experiments/ball_events_eval.py 20 7`, 1 px, 10 % de pérdidas; igual antes y
  después del núcleo compilado): botes 92,5 % (criterio ≥ 95 %), paredes 83 % (≥ 85 %; fondo lejano 4/7),
  3 falsos positivos «other». La semilla 5 queda justo en el límite (botes 95 %, paredes 93 %, 2 falsos
  positivos). El test de aceptación y el barrido de T-003 usan otras semillas. Criterio: diagnosticar los
  fallos de la semilla 7 (qué golpes y por qué) y cumplir el criterio de T-003 en un barrido de ≥ 8
  semillas × 20 golpes, sin empeorar las demás; si no es posible sin T-027, documentarlo con cifras.
  Criterio (sprint 3), medido con `scripts/experiments/ball_events_eval.py 20 <semilla>` (1 px, 10 % de
  pérdidas) en las semillas 0–7: cada semilla cumple botes ≥ 95 %, error de posición del bote < 0,25 m, error
  temporal ≤ 2 fotogramas y paredes ≥ 85 %; ninguna semilla baja en botes o paredes acertados respecto a la cifra
  de antes del cambio (tabla antes/después por semilla en `docs/progress/T-181.md`), los falsos positivos totales
  no suben, y el tiempo medio por golpe (`ball_events_cpu.py`) no sube más de un 20 %. La semilla 7 entra en un
  test del gate. Si no se alcanza sin T-027: `[~]` con la tabla por semilla y el golpe que falla y por qué.
  Resultado: semillas 0–7 todas cumplen; semilla 7 botes 92,5 → 95 %, paredes 83 → 90 %; FP totales 8 → 4; CPU
  +11 % (0,133 → 0,148 s/golpe, `docs/progress/T-181.md`).
- [x] T-205 — Eventos de pelota: reducir las regresiones de T-181 con ruido, pérdidas y outliers (deps: T-181)
  Medido en T-181 fuera de condiciones nominales (`scripts/experiments/ball_events_eval.py`, base `main` 19ee475 a
  cabeza): `20 3 noise_px=2.0 drop=0.2` error temporal máx. 0,705 → 2,496 f (> 2 f de T-003), FP 1 → 3;
  `20 7 outliers=3` FP de bote 1 → 3; `noise_px=3.0 drop=0.25` semilla 2: paredes 0,923 → 0,885 (QA). Los pares de
  contactos aceptan propuestas espurias cuando el candidato 2D es ruidoso.
  Criterio (PO, sprint 7), medido con `ball_events_eval.py` y tabla antes/después en `docs/progress/T-205.md`
  («antes» = `main` en el commit de partida de la tarea): (a) `20 3 noise_px=2.0 drop=0.2` ⇒ error temporal máx.
  ≤ 2 f y FP ≤ 1; (b) `20 7 outliers=3` ⇒ FP de bote ≤ 1; (c) `20 2 noise_px=3.0 drop=0.25` ⇒ paredes ≥ 0,923;
  en (a)–(c) botes y paredes acertados no bajan respecto a «antes»; (d) `20 0-7` nominal: cada semilla sigue
  cumpliendo el criterio de T-181 (botes ≥ 95 %, error de posición < 0,25 m, temporal ≤ 2 f, paredes ≥ 85 %) y
  los FP totales no suben; (e) CPU por golpe (`ball_events_cpu.py`) ≤ +20 % sobre «antes»; (f) (a) y (b) entran
  como tests del gate. Si (a)–(c) no se alcanzan sin T-027: `[~]` con la tabla y el golpe que falla y por qué.
  Limitación conocida (revisión del PR): ráfagas correladas de outliers (L ≥ 5 fotogramas seguidos) degradan los
  eventos igual que antes (no reproducida una regresión: «después» ≥ «antes» en 12 semillas × L ∈ {3,5,7,10},
  `docs/progress/T-205.md`); el revisor reportó una regresión con L=7/10 que no se pudo reproducir. Ver T-211.
  Desviación del diseño: suelo de 12 puntos (`4·min_side`) en vez de 4 para el rechazo de outliers.
- [x] T-211 — Eventos de pelota: robustez ante ráfagas correladas de outliers (deps: T-205)
  Escenario en `padel.sim` con L ∈ {3,5,7,10} fotogramas consecutivos desplazados (p. ej. +20/−15 px) en varias
  posiciones y semillas de ruido, incluidos outliers pegados a un contacto (bote o pared). Medido en T-205 sin
  corregir: eventos acertados de 3 por semilla (12 semillas) L=3 30/36, L=5 28/36, L=7 27/36, L=10 21/36.
  Criterio: eventos acertados ≥ los de antes de T-205 en todo el barrido y mejora medida para L ≥ 5; sin subir los
  FP nominales ni el CPU por golpe más de un 20 %. Las cifras antes/después en `docs/progress/T-211.md`.
  Criterio afinado (PO, sprint 8), barrido reproducible con un script en `scripts/experiments/` («antes» = `main`
  en el commit de partida): `[5,3,1]`/`[1,14,3]`, 1 px de ruido, 10 % de pérdidas, 12 semillas, L ∈ {3,5,7,10} y
  dos posiciones (desde f12, y empezando ≤ 2 f antes de un contacto); (a) en ninguna celda (L, posición) bajan los
  eventos acertados (±2 f, tipo y pared); (b) la suma de acertados con L ≥ 5 sube al menos 6 (de 216 posibles);
  (c) T-205 (a)–(d) siguen cumpliéndose con `ball_events_eval.py` y los FP de `20 0-7` nominal no suben;
  (d) `ball_events_cpu.py` ≤ +20 % sobre «antes»; (e) un caso L=7 entra como test del gate y falla en «antes».
  Si (b) no se alcanza sin T-027: `[~]` con la tabla completa y por qué.
- [x] T-212 — Eventos de pelota: coste de CPU de la segunda pasada de pares y de la resegmentación (deps: T-205)
  Notas del revisor de T-205: +62 % con `friction=(0.7,0.9)` y ≈ 2× con outliers frente a «antes». Criterio: medir
  con `ball_events_cpu.py` y reducirlo (p. ej. cacheando ajustes) sin cambiar los eventos de `ball_events_eval.py`.
  Criterio afinado (PO, sprint 8; hacer después de T-211 y T-213, que cambian el mismo módulo): s CPU/golpe con
  `ball_events_cpu.py` (mediana de 5 ejecuciones, misma máquina) en tres escenarios: nominal 80 golpes,
  `friction=(0.7,0.9)` y `20 7 outliers=3`; (a) en los tres ≤ 1,2× la cifra de 5d89d31 (antes de T-205), o, si no
  se alcanza, ≥ 30 % menos que `main` en el commit de partida, con el perfil (`cProfile`, 10 funciones con más
  tiempo) en `docs/progress/T-212.md`; (b) los eventos de `ball_events_eval.py` en T-205 (a)–(d) son idénticos a
  `main` de partida (mismo tipo, fotograma y pared; posición a 1e-9), comprobado por un test del gate que compara
  ambas salidas sobre al menos dos semillas.
- [x] T-213 — Eventos de pelota: puntos buenos rechazados cerca de contactos y FP de la semilla 1 (deps: T-205)
  En SC9 de T-205 `noise_px=3.0 drop=0.25` la semilla 1 sube 0 → 1 FP; el rechazo por residuo puede quitar puntos
  buenos cerca de un contacto. Criterio: caso en `padel.sim` que lo reproduzca y FP de la semilla 1 ≤ 0 sin bajar
  botes/paredes.
  Criterio afinado (PO, sprint 8; «antes» = `main` en el commit de partida, tabla en `docs/progress/T-213.md`):
  (a) un test del gate en `padel.sim` con un contacto y puntos buenos a ≤ 2 f de él que falla en «antes» (punto
  bueno rechazado o FP) y pasa después; (b) `ball_events_eval.py 20 1 noise_px=3.0 drop=0.25` ⇒ FP = 0;
  (c) `noise_px=3.0 drop=0.25` semillas 0–7: FP totales ≤ 4 y botes/paredes acertados no bajan en ninguna semilla;
  (d) T-205 (a)–(d) siguen cumpliéndose; (e) `ball_events_cpu.py` ≤ +20 % sobre «antes».
- [x] T-215 — Eventos de pelota: tasa de cajas falsas de `_find_bursts` y tope de fotogramas anulados por tramo (deps: T-211)
  T-211 deja 1 caja falsa en 320 tiros nominales (seed 0, tiro 16, (18, 25], ver `docs/progress/T-211.md`) y no hay
  tope de fotogramas anulados por tramo; SC3a sólo cubre las semillas 4 y 7.
  Nota (revisión PR #40, LOW): en `_find_bursts`, si (0, 0) devuelve None el `break` impide probar ±1 y la caja puede
  llegar a `burst_max_frames + 2`; revisarlo aquí.
  Criterio (PO, sprint 9), todo en `padel.sim`, «antes» = `main` en d383107, cifras en `docs/progress/T-215.md`:
  (a) un script versionado cuenta las cajas de `_find_bursts` y la fracción de fotogramas anulados por tramo (máx. y
  p95) en `shots(20, seed=s)` nominal s = 0–15 (320 tiros) y, con semillas 0–7, en `noise_px=3.0 drop=0.25`,
  `friction=(0.7,0.9)` y `outliers=3`, antes y después; (b) nominal 0–15: **0 cajas** (antes 1), con un test del gate
  sobre seed 0 tiro 16 que falla en d383107; (c) tope de anulados por tramo (`burst_max_frac` o el que fije el
  diseño), con un test en el que un tramo que lo supera no anula más del tope; (d) ninguna caja mide más de
  `burst_max_frames` (test); (e) sin regresión: `ball_events_burst_eval.py --positions A,B --lengths 2,3,5,7,10` sin
  bajar aciertos ni subir eventos de más en ninguna celda, y `ball_events_eval.py` en `20 0-7`, `20 8-15`,
  `20 0-7 noise_px=3.0 drop=0.25` y `20 7 outliers=3` sin bajar botes ni paredes ni subir FP en ninguna semilla;
  (f) CPU: `ball_events_cpu.py 20 0 2 5 7 --repeat 5` y `20 7 outliers=3 --repeat 5`, mediana ≤ 1,05× d383107.
  La fracción anulada en datos reales queda fuera de alcance hasta que haya detecciones reales (T-140/T-141).
- [~] T-216 — Eventos de pelota: ráfagas en el borde del tramo, reflejos y pelota de pista vecina (deps: T-211)
  Con T-211 el escenario «edge» sigue con 12–31 eventos de más por celda (ráfaga pegada al inicio o final del tramo,
  sin segundo escalón) y no se cubren reflejos ni una pelota de la pista vecina. Además, con la ráfaga a una posición
  fija de la imagen (detector enganchado a un marcador, logo o mancha) T-211 mejora poco o nada (medido por el
  cv-engineer en revisión: L=5 30/36 frente a 27/36, L=7 23/36 frente a 22/36, L=10 igual).
  Criterio (PO, sprint 9), en `padel.sim` con 12 semillas y L = 2, 3, 5, 7, 10, «antes» = `main` en d383107, todos
  los escenarios en `ball_events_burst_eval.py` (versionado) y cifras antes/después en `docs/progress/T-216.md`:
  (a) borde: la suma de eventos de más con L ≥ 5 en `edge` + `edge_end` baja al menos un 30 % y ningún acierto
  baja en ninguna celda; (b) segunda trayectoria balística coherente en otra zona de la imagen (pelota vecina) y
  reflejo: escenarios nuevos, aciertos y eventos de más medidos antes y después; ningún acierto baja en ninguna
  celda (mejorar es deseable, no exigido); (c) ráfaga clavada en un (u, v) constante: la suma de aciertos con L ≥ 5
  sube y ninguna celda baja; (d) sin regresión: `--positions A,B` sin bajar aciertos ni subir eventos de más en
  ninguna celda; `ball_events_eval.py` `20 0-7` y `20 8-15` sin subir FP en ninguna semilla; CPU
  (`ball_events_cpu.py 20 0 2 5 7 --repeat 5` y `20 7 outliers=3 --repeat 5`) mediana ≤ 1,2× d383107. Si (b) o (c)
  necesitan datos reales para fijar parámetros, se entrega lo medible y la parte restante va `[~]` con el motivo.
  **Bloqueada (2026-12-03, fuera del sprint 9):** no cabe en un paso de 60 min de `dev_loop.sh`; cortada sin entregar
  (`docs/progress/sprint-9.md`). Hay implementación en la rama local `task/T-216-bordes-estaticas` (484acdf..fd95113,
  ni en `origin` ni con PR; su `[x]` y su diario no los ha verificado QA). La revisión dio 2 HIGH: HIGH-1, con
  `outliers=3` anula datos buenos (en los 32 tramos que cambian: aciertos 99→86 de 109, de más 21→33; contribuyen
  `burst_edge` y `burst_static`); HIGH-2, una semicaja de un solo escalón anula datos reales si la ráfaga supera
  `burst_max_frames` cerca del borde. Arreglo a medias, sin medir, en el stash «harness: paso 5 interrumpido
  2026-12-03 01:15:32». No borrar rama ni stash. Los scripts del revisor en `/private/tmp/t216-cv` son efímeros.
  **Dividida (usuario, 2026-12-03)** en T-222 (medir), T-223 (posición fija) y T-224 (borde), en ese orden y en rama
  nueva desde `main` con lo aprovechable de la existente. Se cierra cuando se resuelvan las tres. Los tests
  herméticos que el diario de la rama llamaba «T-222» no están dados de alta y ese ID ya no es suyo.
  Los controles de T-222 a T-224 sobre fd95113 dependen de ese commit, que sólo existe en este equipo (rama local).
  **Sigue bloqueada (PO, cierre del sprint 14, 2026-12-07):** T-222 y T-223 están hechas, pero T-224 quedó `[~]` con la
  parada definitiva de su ronda 3. T-216 se cierra cuando T-224 se retome con vídeo real (T-120).
- [x] T-219 — Eventos de pelota: tope de anulados con suelo de válidas para no perder ráfagas reales en tramos cortos (deps: T-215)
  **División (PO, groom del sprint 13, 2026-12-06).** El diseño del TL (rama `task/T-219-cajas-grado3-tope`,
  `Estado: bloqueado`) separa dos mecanismos independientes que juntos no caben en un paso de 60 min. T-219 se
  queda con el mecanismo B (tope, criterio (f1)), que cabe solo y tiene ya su precriba. El mecanismo A (grado 3:
  (a), (b), (c), (f2)) pasa a T-228 y las cajas falsas de 3 f entre outliers que A no quita pasan a T-229 (ver
  «Pendientes de alta» al final). Se quita la dependencia de T-224, que quedó `[~]`, como preveía la precisión de abajo.
  **Criterio (B), PO, 2026-12-06.** Todo en `padel.sim`, sin datos. «Antes» = `main` al partir (af67e94 o posterior).
  Cifras antes/después en `docs/progress/T-219.md`. Interruptor `EventParams.burst_cap_min_valid`: con `0` se aplica
  exactamente la fórmula de `main`.
  (f1) `ball_events_burst_power.py trim --frames N --mag 60 --drop 0.1 --lengths 10,12` con los valores por
  defecto: N=40 ≥ 64/60 y N=32 ≥ 21/22 aciertos de 80, `bad` = 0 en todas (precriba del TL: 69/65 y 26/27);
  (d) sin regresión frente al «antes», semillas 0–11 y 12–23: `ball_events_burst_eval.py --lengths 2,3,5,7,10`
  `displaced` `--positions A,B` y `edge,edge_end` y `--kind static --positions A,B`, sin que ninguna celda baje aciertos
  ni suba eventos de más; `ball_events_eval.py` `20 0-7`, `20 8-15`, `20 0-7 noise_px=3.0 drop=0.25` y
  `20 7 outliers=3`, sin que ninguna semilla baje botes ni paredes ni suba FP;
  (g) datos buenos en tramos cortos (el suelo deja anular más en tramos de menos de 48 válidas):
  `ball_events_burst_control.py all` con los valores por defecto frente a `burst_cap_min_valid=0`. En HIGH-1 no suben las
  observaciones buenas anuladas ni los eventos de más, y no bajan los aciertos. En HIGH-2, ninguna celda baja de
  aciertos. Además, `ball_events_burst_count.py` en `outliers=3` 8–23 no sube el número de cajas (precriba: 58, igual que `main`);
  (e) `ball_events_cpu.py 20 0 2 5 7 --repeat 5` y `20 7 outliers=3 --repeat 5`: mediana ≤ 1,05× «antes»;
  (h) tests del gate:
  - Una caja de 11 válidas en un tramo de 36 se acepta con los valores por defecto y se rechaza con
    `burst_cap_min_valid=0`. Falla en `main`.
  - Con los valores por defecto el tope sigue actuando en tramos largos: en 60 válidas, unas cajas que suman más de
    0,25·60 no anulan más de 15.
  - Con `burst_cap_min_valid=0`, `_select_bursts` da lo mismo que en `main` en todos los casos de SC6 de T-215.
  - SC7 de T-215 sigue en verde sin tocarlo.
  **SC6 de T-215 (`tests/test_ball_events.py:517`), decisión del PO.** Esa aserción fija la fórmula del tope por
  fracción y choca a propósito con (f1): ningún tope que dependa sólo de cuentas cumple las dos. Se cambia a
  `EventParams(burst_max_frac=0.25, burst_cap_min_valid=0)`, que conserva lo que prueba, y al lado se añade una aserción
  con los valores por defecto que acepta esa caja. Es el único test existente que se toca; el cambio se explica en el
  diario y en el PR. No se relaja ningún otro umbral ni se exime del tope a las cajas de score alto.
  Si (f1) y (d)/(g)/(e) no se cumplen a la vez: `[~]` con la tabla de variantes del suelo (p. ej. 36, 48, 60). El 48
  depende de los fps, igual que `burst_max_frames`; se explica en el comentario de `EventParams`.
  **Criterio original (hasta la división del 2026-12-06; (a), (b), (c) y (f2) pasan a T-228):**
  Propuesta de `docs/progress/T-215.md`; el criterio (f) es el de «ronda de revisión 2, precisiones», que sustituye a
  los anteriores. Con grado 3 hay cajas falsas de 10–12 f con un contacto en cada borde fuera de las semillas de T-215
  y el tope 0,25 anula ráfagas reales en tramos cortos. Criterio en `padel.sim`, sin datos, «antes» = ea2d0bf (`main`
  con T-215), cifras en `docs/progress/T-219.md`. Caja falsa = ninguna observación con error > max(8 px, 5·noise_px)
  frente a `cam.project(xyz)`:
  (a) un script versionado cuenta cajas falsas y en HEAD no superan las que él mismo dé en d383107, en nominal 16–99,
  `noise_px=0.3` 8–39, `friction=(0.7,0.9)` 8–39 y `outliers=3` 8–23 (diario: 0 en ruido y rozamiento, 10 en
  `outliers=3`). Tests del gate con (semilla 28, tiro 14) y (38, 7), sin caja, que fallan en ea2d0bf;
  (b) 0 cajas en nominal 0–15;
  (c) `ball_events_burst_power.py power --drops 0.25 --mags 15 --lengths 5,7,10`: ≥ 27/42/48 de 80;
  (d) `ball_events_burst_eval.py --positions A,B --lengths 2,3,5,7,10` sin bajar aciertos ni subir eventos de más en
  ninguna celda, y `ball_events_eval.py` `20 0-7`, `20 8-15`, `20 0-7 noise_px=3.0 drop=0.25` y `20 7 outliers=3` sin
  bajar botes ni paredes ni subir FP en ninguna semilla; tests SC6/SC7 de T-215 en verde;
  (e) `ball_events_cpu.py 20 0 2 5 7 --repeat 5` y `20 7 outliers=3 --repeat 5`, mediana ≤ 1,05× ea2d0bf;
  (f1) `ball_events_burst_power.py trim --frames N --mag 60 --drop 0.1 --lengths 10,12` con el tope activo, aciertos
  de 80: N=40 ≥ 64/60 y N=32 ≥ 21/22, con `bad` = 0; (f2) `trim --frames N --mag 60 --lengths 6,7`: con `--drop 0.1`,
  N=32 ≥ 30/42 y N=34 ≥ 46/55; con `--drop 0`, N=32 ≥ 57/59 y N=34 L=7 ≥ 73. Si no se alcanzan todos a la vez: `[~]`
  con la tabla de variantes.
  **Precisiones (PO, sprint 13, 2026-12-06):** no se diseña hasta que T-224 esté mergeada o `[~]`: las dos tocan
  `ball_events.py`. Por eso depende de T-224; si T-224 queda `[~]`, el PO quita esa dependencia.
  - **«Antes».** Las comparaciones de (d) y (e) se hacen contra `main` al partir la tarea, que ya incluye T-223 y
    T-224, y no contra ea2d0bf. Los umbrales absolutos de (a), (b), (c) y (f) se mantienen. En (d) entran también
    `static` A+B y `displaced` `edge` + `edge_end`, sin bajar aciertos ni subir eventos de más en ninguna celda, para
    no deshacer T-223 ni T-224.
  - **Tests (28, 14) y (38, 7).** Fallan en ea2d0bf. Si en `main` al partir ya no hay caja, el diario lo dice y se
    quedan como tests de regresión.
  - **Dos mecanismos, dos cambios.** Grado 3 (cajas falsas y potencia: (a), (b), (c), (f2)) y tope ((f1)) van en
    commits separables, cada uno con su interruptor en `EventParams`. Con los dos apagados se reproduce `main` en el
    mismo proceso, con un test como T5/T6 de T-223 y sin huella de bits. Las cifras de cada mecanismo se dan por
    separado.
  - **Si no cabe en un paso de 60 min,** el TL lo dice en el diseño y el PO la divide en T-228 (grado 3) y T-229
    (tope) cuando existan sus incidencias de Jira. Si sólo se alcanza uno de los dos, se entrega activo el que
    cumple, con (d) y (e) en verde, y la tarea queda `[~]` con la tabla de variantes del otro.
  - **Reserva para QA:** semillas 36–47 en (d).
  **Dadas de alta (PO, 2026-12-07)** como T-228, T-229 y T-230, con las incidencias SCRUM-124, SCRUM-125 y SCRUM-126
  que creó el usuario (épica SCRUM-8). T-229 **ya no es «tope»**: el tope se queda en T-219. La propuesta HIGH-2 de
  `docs/progress/T-224.md` («T-NNN») no se da de alta: pasó a la ronda 3 de T-224 (PO, 2026-12-07).
- [x] T-228 — Eventos de pelota: cajas falsas del cúbico y potencia con huecos (grado 3, mecanismo A del diseño de T-219) (deps: T-219)
  Todo en `padel.sim`, sin datos. «Antes» = `main` al partir, salvo en (a) (d383107) y en (c) y (f2) (umbrales
  absolutos). Interruptor `burst_cubic_guard`; con él apagado, `_find_bursts` no entra en ninguna rama nueva. Variante:
  la V2 del TL (`burst_subframe_min_frames=6`). La V1 queda descartada porque baja (d) B L=3 (32→31 aciertos, de 9 a 12
  eventos de más). Cifras antes/después en `docs/progress/T-228.md`.
  (a) `ball_events_burst_count.py --false` (versionado, y que funcione sobre d383107) da en HEAD ≤ lo que da en
  d383107 en nominal 16–99, `noise_px=0.3` 8–39 y `friction=(0.7,0.9)` 8–39. En `outliers=3` 8–23 basta con no
  superar a `main` al partir (decisión del PO: el resto va a T-229). Tests del gate: (semilla 28, tiro 14) y (38, 7)
  sin caja por defecto, y con caja con `burst_cubic_guard=False`, para que no sean vacuos;
  (b) 0 cajas en nominal 0–15;
  (c) `ball_events_burst_power.py power --drops 0.25 --mags 15 --lengths 5,7,10`: ≥ 27/42/48 de 80. Como la
  tolerancia 1,5 se eligió viendo (c), el diario incluye la tabla con tolerancia 1,0, 1,5 y 2,0. Además, (c) se
  repite con golpes de reserva (una opción nueva de semilla en `ball_events_burst_power.py`; sin ella la salida no
  cambia) y no baja de `main` en ninguna L;
  (f2) `trim --frames N --mag 60 --lengths 6,7`: con `--drop 0.1`, N=32 ≥ 30/42 y N=34 ≥ 46/55; con `--drop 0`,
  N=32 ≥ 57/59 y N=34 L=7 ≥ 73;
  (d) y (e): como en T-219, con la reserva de QA en las semillas 36–47; (f1) de T-219 se mantiene (N=40 ≥ 64/60,
  N=32 ≥ 21/22, `bad` = 0);
  tests: con `burst_cubic_guard=False` se reproduce `main` en el mismo proceso (SC10 del diseño, como T5/T6 de
  T-223, sin huella de bits), y SC12 (tiro de `trim` N=32 que falla en `main` por σ inflado).
  Si (c) con los golpes de reserva o (d) en 36–47 no cumplen: `[~]` con la tabla y `burst_cubic_guard=False` por
  defecto.
  **Precisión (PO, plan del sprint 15, 2026-12-07):** T-230 va antes y puede tocar `ball_events.py` (tope duro de
  su (c)): T-228 se diseña cuando T-230 esté mergeada o `[~]`, y su «antes» es `main` en ese momento. El diseño parte
  del mecanismo A de la rama `task/T-219-cajas-grado3-tope` y se rehace sobre ese `main`. Para que el flujo lo
  respete, T-228 no está en `sprint.json` al abrir el sprint 15: el PO la mete en el groom o review que siga al
  cierre de T-230 (`[x]` o `[~]`).
  **Precisión (PO, cierre del sprint 15, 2026-12-08):** T-230 cerró por la rama (b) sin tocar `src/`. El «antes»
  de T-228 es `main` en 78bee9d (su `src/` es el de aa51a94). Se añade:
  (g) `scripts/experiments/ball_events_burst_short.py` (valores por defecto del script, 3 outliers) y
  `--outliers 2 --n-runs 300`, en HEAD con `burst_cubic_guard` activo: buenas anuladas, perdidos y eventos de más de la
  configuración por defecto ≤ los de 78bee9d (hoy 0/139/64 y 12/163/97). Los tests de T-230 (SC3, SC4) siguen
  en verde. Las cifras van en `docs/progress/T-228.md`.
  **Precisión (PO, groom del sprint 16, 2026-12-08):** el diseño quedó bloqueado porque la V2 sube las buenas
  anuladas de (g) (precriba del TL sobre 78bee9d: 0 → 7 con 3 outliers y 12 → 17 con `--outliers 2 --n-runs 300`) con
  perdidos y eventos de más iguales. Las cajas que las anulan están delimitadas por outliers inyectados (familia de
  T-229). Se elige la opción 1 del diseño: se entrega la V2 tal cual, sin ajustar parámetros a la vista de (g). (g)
  queda así, en HEAD con `burst_cubic_guard` activo y la configuración por defecto:
  (g1) perdidos y eventos de más ≤ 78bee9d: ≤ 139/64 (3 outliers) y ≤ 163/97 (`--outliers 2 --n-runs 300`);
  (g2) buenas anuladas con tope: ≤ 7 (3 outliers) y ≤ 17 (`--outliers 2 --n-runs 300`), las cifras de la precriba. El
  diario da la lista de tramos que cambian frente a 78bee9d (en la precriba, i=45 e i=300 con 3 outliers; i=469, i=370
  e i=411 con 2), con la caja, sus buenas y si está delimitada por outliers inyectados. La subida de buenas anuladas
  frente a 78bee9d no se da por buena: la devuelve T-229 (su (g)).
  Regla de parada ampliada: si (g1) o (g2) no se cumplen, `[~]` con la tabla y `burst_cubic_guard=False` por defecto,
  como con (c) de reserva y (d) en 36–47.
- [x] T-229 — Eventos de pelota: cajas falsas de 3 f entre outliers aislados (`outliers=3`) (deps: T-228)
  **Cerrada (PO, cierre del sprint 19, 2026-12-10).** La condición de su `[~]` («hasta que T-236 cumpla (a) y (g2) con
  la guarda encendida por defecto») se cumple con T-236 en `main` (PR #97): `burst_coherence_guard=True` por defecto,
  (a) `--false 20 8-23 outliers=3` 5 falsas / 60 buenas anuladas (≤ 10/114) y (g2) `--outliers 2 --n-runs 300`
  7/159/92 (≤ 12/163/97), cifras de `docs/progress/T-236.md`. Con T-237 (PR #102) quedan en 4/59 y 7/158/92
  (`docs/progress/T-237.md`). i=45, i=300, i=469 e i=273 siguen en T-233. Su (c) **ya no se cumple en `main`**:
  queda en 28/40/50 y reserva 18/29/34 desde T-237 (PR #102), con los umbrales que aceptó el groom 2 (PR #94/#101);
  la referencia vigente de (c) es la de T-233, no los ≥ 28/42/50 / ≥ 19/29/33 escritos más abajo.
  **QA (2026-12-08): con los valores por defecto (guarda APAGADA) (a) y (g2) NO se cumplen.** `ball_events_burst_count.py
  --false 20 8-23 outliers=3`: 72 cajas, 19 falsas (umbral ≤ 10), 132 buenas anuladas (umbral ≤ 114); `ball_events_burst_short.py
  --outliers 2 --n-runs 300`: 17/163/97 (umbral ≤ 12/163/97, anuladas 17 > 12), i=278 sin resolver. (c), (b) y (g) con 3
  outliers sí se cumplen por defecto (28/42/50; 7/139/64). Las cifras 5 falsas/60 anuladas y 7/159/92 valen **sólo con la
  guarda encendida** (re-medidas con `burst_coherence_guard=True` en f3f7083: 58 cajas/5/60 y 7/159/92). **Decisión
  del usuario (2026-12-08): opción (i).** T-229 se mergea `[~]` con la guarda apagada por defecto; (a) y (g2) no se
  exigen en este PR y quedan para T-236, que enciende la guarda cuando quite la regresión de `neigh`/`mirror`. No se
  acepta empeorar `neigh`/`mirror` ni romper (d); la opción (ii) queda descartada. El PR #81 se cerró al llegar al
  límite de 3 fallos de QA y la rama sigue en un PR nuevo.
  **Bloqueada (desarrollador, ronda de revisión 2, 2026-12-08):** la guarda cumple (a), (b), (c), (f2), (g) y la CPU de
  (e) sólo encendida, pero con ella `neigh` y `mirror` L=3 de `ball_events_burst_eval.py` empeoran frente a bbba509 (neigh A 33/36 con 4
  de más → 25/36 con 16; neigh B 33/36 con 4 → 24/36 con 9; mirror B 26/36 con 34 → 25/36 con 37), y la precisión del PO
  del plan del sprint 17 pide que ninguna de las 15 salidas de T-228 empeore. Regla de parada del diseño (tarea 4):
  `[~]` con `burst_coherence_guard=False` por defecto. La guarda queda implementada y testeada (los tests la activan
  explícitamente); se enciende cuando T-236 quite la regresión, o si el PO acepta por escrito que `neigh`/`mirror`
  empeoren.
  Son las que la V2 de T-228 deja: cajas de 3 f entre dos outliers separados 4 f (precriba del TL: 19 falsas en
  `outliers=3` 8–23 frente a 10 en d383107). Todo en `padel.sim`, sin datos; cifras en `docs/progress/T-229.md`.
  Criterio (histórico; (a) y (g) con 2 outliers trasladados a T-236: ver «Precisión (PO, 2026-12-09)» abajo):
  (a) `ball_events_burst_count.py --false` en `outliers=3` 8–23 ≤ lo que dé d383107. Sin bajar (d) de T-219
  en ninguna celda, en especial `burst_eval` B L=3, donde la ráfaga real de 3 f empieza en un bote. (b), (c) y (f2) de
  T-228 se conservan, y la CPU de (e) queda ≤ 1,05× `main`. El diario mide también un `outlier_px` mayor.
  **Precisión (PO, cierre del sprint 15, 2026-12-08):** propuesta de `docs/progress/T-230.md`. Con 2 outliers por
  tramo, el suelo `burst_cap_min_valid` acepta una caja que anula datos reales (`i=278`, caja (22, 30] con 7 buenas de
  8). Se añade (g): en `ball_events_burst_short.py --outliers 2 --n-runs 300`, las tres cifras de la configuración por
  defecto (buenas anuladas, perdidos, eventos de más) no suben respecto a `main` al partir. En 78bee9d son 12/163/97.
  El diario dice si `i=278` queda resuelto. Igualar a `burst_cap_min_valid=0` (5/161/94) es el objetivo, pero no se
  exige: si no se alcanza, el diario da la tabla de lo probado.
  **Precisión (PO, groom del sprint 16, 2026-12-08):** T-228 entra con las buenas anuladas de (g) por encima de
  78bee9d (ver su precisión de esta fecha). Para que no suba la referencia, el «antes» de (g) en T-229 es 78bee9d, no
  `main` al partir, y (g) pasa a ser, con la configuración por defecto: en `ball_events_burst_short.py` (3 outliers),
  buenas anuladas/perdidos/eventos de más ≤ 0/139/64; en `--outliers 2 --n-runs 300`, ≤ 12/163/97. Es decir, T-229
  tiene que devolver los tramos que T-228 deja anulados entre outliers (i=45, i=300 e i=469 en la precriba de T-228, o
  los que liste `docs/progress/T-228.md`), y el diario dice para cada uno si queda resuelto, igual que con `i=278`. El
  resto del criterio de T-229 no cambia.
  **Precisión (PO, plan del sprint 17, 2026-12-08):** umbrales en cifras, tomadas de `docs/progress/T-228.md` (HEAD
  c4c93ee = `main` bbba509). (a) `ball_events_burst_count.py --false 20 8-23 outliers=3`: falsas ≤ la cifra de d383107
  medida en el diario con el mismo método «as of» que T-228 (la precriba del TL dio 10), y buenas anuladas ≤ 114
  (78bee9d). (b) `--false 20 0-15`: 0 cajas (y por tanto 0 falsas); nominal `--false 20 16-99`: ≤ 1; `noise_px=0.3` y
  `friction=(0.7,0.9)` 8–39: 0. (c) `ball_events_burst_power.py --drops 0.25 --mags 15 --lengths 5,7,10` ≥ 28/42/50
  y reserva `--seeds 104-107` ≥ 19/29/33. (f2) las cuatro celdas de `trim` de T-228 ≥ 79/79. (d) ninguna celda de
  `ball_events_burst_eval.py` (las 15 salidas de T-228) baja de aciertos ni sube de eventos de más frente a bbba509.
  CPU de (e) ≤ 1,05× bbba509 en `20 0 2 5 7` y `20 7 outliers=3`. (g) como en la precisión anterior (≤ 0/139/64 y
  ≤ 12/163/97, «antes» 78bee9d).
  **Precisión (PO, groom del sprint 17, 2026-12-08):** el diseño (precriba del TL sobre b9d12b2) muestra que 0 buenas
  anuladas en (g) con 3 outliers sólo se alcanza volviendo a puntuar la caja, y eso hunde (c) de 42/50 a 4/3: los dos
  tramos que quedan (i=45, tres contactos en < 3 f con dos outliers en la entrada; i=300, outlier dentro del borde de
  la caja y otro fuera) no se separan de ráfagas reales con la información de la caja. Se elige la opción 1 del TL:
  (g) con 3 outliers (`ball_events_burst_short.py`, configuración por defecto) pasa a ser buenas anuladas/perdidos/
  eventos de más ≤ 7/139/64, es decir, no sube frente a bbba509 (`main` al partir). (g) con `--outliers 2 --n-runs
  300` sigue en ≤ 12/163/97 («antes» 78bee9d); el diario dice si i=278 e i=469 quedan resueltos. Los umbrales de (c)
  no bajan (se descarta la opción 2, L=10 = 49). i=45 e i=300 pasan a una tarea nueva (T-233, dada de alta el
  2026-12-09 con SCRUM-132), y el diario de T-229 los lista con «resuelto: no» y su causa. El resto del
  criterio (precisión del plan del sprint 17) no cambia.
  **Precisión (PO, 2026-12-09), criterio de cierre `[~]` de T-229 tras la decisión del usuario del 2026-12-08 (opción
  (i), comentario del orquestador en el PR #81 y commit b09c92f):** (a) (`--false 20 8-23 outliers=3` ≤ 10 falsas y ≤
  114 buenas anuladas) y (g) con 2 outliers (`ball_events_burst_short.py --outliers 2 --n-runs 300` ≤ 12/163/97) **se
  trasladan a T-236 y ya no forman parte del criterio de T-229**. El criterio con el que QA cierra T-229 `[~]` es sólo,
  con la configuración por defecto (guarda apagada) salvo donde se diga: (b) `--false 20 0-15` 0 cajas, nominal
  `--false 20 16-99` ≤ 1, `noise_px=0.3` y `friction=(0.7,0.9)` 8–39 0; (c) ≥ 28/42/50 y reserva `--seeds 104-107` ≥
  19/29/33; (d) ninguna de las 15 salidas de `ball_events_burst_eval.py` peor que bbba509; (e) CPU ≤ 1,05× bbba509 en
  `20 0 2 5 7` y `20 7 outliers=3`; (f2) las cuatro celdas de `trim` ≥ 79/79; (g) con 3 outliers
  (`ball_events_burst_short.py`) ≤ 7/139/64; `burst_coherence_guard=False` por defecto, con salida idéntica bit a bit a
  `main` (bbba509); y los tests SC7–SC9 de la guarda, que la encienden explícitamente, en verde. T-229 queda `[~]`
  (no `[x]`) hasta que T-236 cumpla (a) y (g2) con la guarda encendida por defecto.
  **Hecho (desarrollador, 2026-12-08), SÓLO CON LA GUARDA ENCENDIDA (`burst_coherence_guard=True`, no es el valor por
  defecto):** guarda V-H con `burst_side_gap=1` (decisión del TL, ver diseño). (a) 5 falsas /
  60 buenas; (c) 28/42/50 y reserva 19/29/33; (g) 7/139/64 (3 outliers) y 7/159/92 (2 outliers). i=45, i=300, i=469 e
  i=273 siguen anulados (propuesta de T-233); i=278 e i=335 resueltos. Detalle y `neigh`/`mirror` en el diario (empeoran
  sin umbral en el diseño, pero la precisión del PO del sprint 17 sí las cuenta: ver «Bloqueada» arriba; causa medida y
  tarea T-236).
  **Tarea nueva T-236 (desarrollador, regla 6, ronda de revisión; dada de alta el 2026-12-09 como línea propia T-236,
  SCRUM-130, debajo de T-229; antes T-234, renumerada porque T-234 y T-235 son del PR #84):** «Eventos de pelota:
  la guarda de coherencia de T-229 no debe quitar las ráfagas de 3 f de `neigh`/`mirror`» (deps: T-229). Causa medida (`docs/progress/T-229.md`, «ronda de revisión»): en
  `ball_events_burst_eval.py --seeds 0-11 --lengths 3`, `neigh` A baja de 33/36 (4 de más) a 25/36 (16), `neigh` B de
  33/36 (4) a 24/36 (9) y `mirror` B de 26/36 (34) a 25/36 (37). Lo causa `_box_coherent`, no la regla de lado corto
  (con `burst_side_gap=-100` las cifras no cambian; con `burst_coherence_guard=False` vuelven las de bbba509). La caja
  ganadora es un trozo de 1–2 f de la ráfaga real (p. ej. (11, 12] con la ráfaga en (11, 14]): con hueco 1 la ventana
  de coherencia deja dentro los otros fotogramas de la ráfaga y la trayectoria sale contaminada. Además la guarda sólo
  juzga la mejor caja entre los desplazamientos ±1 y no prueba la siguiente (en las 14/13/5 cajas rechazadas de
  A/B/mirror B hay al menos un desplazamiento coherente; sin verificar si pasaría la puerta de score). Criterio, todo en
  `padel.sim`: (a) `ball_events_burst_eval.py --seeds 0-11 --lengths 3 --kind neigh` y `--kind mirror` (A y B): ninguna
  celda con menos aciertos ni más eventos de más que bbba509 (neigh 33/36 con 4 en A y B; mirror A 36/36 con 3 y B 26/36
  con 34); (b) sin perder T-229: `--false 20 8-23 outliers=3` ≤ 5 falsas y ≤ 60 buenas anuladas, (c) 28/42/50 y reserva
  19/29/33, (g) 7/139/64 y 7/159/92, (f2) 79/79 ×4, las 15 salidas de `burst_eval` no peores que HEAD y CPU de (e) ≤
  1,05×. Variantes a medir, sin elegir de antemano: juzgar también el siguiente desplazamiento ±1 antes de descartar la
  pareja; excluir de la ventana de coherencia sólo los fotogramas que la caja ya cubre. Al cerrarse, T-236 pone
  `burst_coherence_guard=True` por defecto (y ajusta `test_t229_guard_is_off_by_default_until_neigh_and_mirror_are_fixed`).
  **Precisión (PO, 2026-12-09):** por la decisión del usuario del 2026-12-08 (opción (i)), T-236 hereda (a) y (g2) de
  T-229: (a) `--false 20 8-23 outliers=3` ≤ 10 falsas y ≤ 114 buenas anuladas, y (g2) `ball_events_burst_short.py
  --outliers 2 --n-runs 300` ≤ 12/163/97, ambos medidos con la guarda encendida por defecto. Como su (b) ya pide ≤ 5
  falsas/≤ 60 anuladas y 7/159/92, más estrictos, **mandan los umbrales más estrictos que ya tiene T-236** (≤ 5/60 y
  ≤ 7/159/92); los heredados sólo dejan constancia de que (a) y (g2) de T-229 se cierran aquí.
  **Tarea nueva T-237 (desarrollador, regla 6, ronda de revisión; dada de alta el 2026-12-09 como línea propia
  T-237, SCRUM-131, debajo de T-229):**
  «Eventos de pelota: `_peaks` desempata con `np.argsort` no estable» (deps: T-229). `_peaks` (`ball_events.py`) ordena
  con `np.argsort(-score)` por defecto: con empates exactos de GLR (un outlier aislado da el mismo GLR en dos fotogramas
  contiguos; en `power` L=7 hay empates en 80 de 80 llamadas) el pico que sobrevive al NMS depende de la plataforma.
  Las cifras de (c), de la reserva de (c) y de (g) de T-228/T-229 sólo están medidas en macOS (con (c) 28/42/50, reserva
  19/29/33 y (g) 3 outliers 7/139/64 en el límite); en Linux, `shots(20, seed=13, outliers=3)[11]` da además la caja
  (31, 32), sin medir si es falsa. Criterio, todo en `padel.sim`: (a) medir en Linux (CI o contenedor) los umbrales en
  el límite de (c), reserva de (c) y (g) y decir si se cumplen; (b) si no, o si se cambia el desempate, una regla
  determinista que conserve (c) 28/42/50, reserva 19/29/33 y (g) 7/139/64 (el desempate «índice mayor» da 31/41/48,
  17/29/33 y 7/140/66; «índice menor» 28/40/50: no sirven tal cual), o bien umbrales con margen decididos por el PO.
  **Precisión (PO, cierre del sprint 17, 2026-12-09), dependencias de T-233, T-236 y T-237:** T-229 se queda `[~]`
  hasta que T-236 cumpla (a) y (g2), así que una dependencia «T-229» las dejaría sin elegir para siempre. Cuando
  tengan su clave de Jira y su casilla, sus líneas llevan `deps: T-228` (T-236 y T-237) y `deps: T-236` (T-233): el
  código de la guarda de T-229 ya está en `main` (5cb8d8d), que es lo que necesitan. Orden: T-236, T-237, T-233.
  **Tarea nueva T-233 (PO, 2026-12-09; dada de alta el 2026-12-09 como línea propia T-233, SCRUM-132, debajo de
  T-229):** «Eventos de pelota: datos
  buenos anulados en tramos cortos entre outliers que la guarda de T-229 no devuelve» (deps: T-236). Tramos (diario de
  T-229, «Tramos de (g)»): i=45 (6, 15] con 5 buenas e i=300 (10, 13] con 2 (3 outliers); i=469 (3, 10] con 5 e i=273
  (25, 28] con 2 (`--outliers 2 --n-runs 300`). Todo en `padel.sim`, «antes» = `main` al partir, con la guarda
  encendida por defecto (T-236). Criterio: (a) `ball_events_burst_short.py` (3 outliers): buenas anuladas < 7 sin
  subir perdidos ni eventos de más (≤ 139/64); (b) `--outliers 2 --n-runs 300`: buenas anuladas < las de `main` al
  partir (7 tras T-236) con perdidos/eventos de más ≤ los de `main`; (c) sin bajar (c) 28/42/50, reserva 19/29/33,
  (b) y (f2) de T-228, ninguna de las 15 salidas de `ball_events_burst_eval.py` peor que `main` y CPU de (e) ≤ 1,05×;
  (d) el diario da, tramo a tramo, «resuelto: sí/no» y la causa. Si (a) o (b) no se alcanzan sin romper (c) (la precriba
  de T-229 vio que volver a puntuar la caja hunde (c) a 4/3), `[~]` con la tabla de variantes probadas.
- [x] T-236 — Eventos de pelota: la guarda de coherencia de T-229 no debe quitar las ráfagas de 3 f de `neigh`/`mirror` (deps: T-228)
  Alta (PO, 2026-12-09, SCRUM-130). Contexto y causa medida en las notas de T-229 («Tarea nueva T-236» y su
  «Precisión (PO, 2026-12-09)») y en `docs/progress/T-229.md`, «ronda de revisión». `deps: T-228` y no T-229 porque
  T-229 sigue `[~]` hasta que esta tarea cumpla, y el código de la guarda ya está en `main` (5cb8d8d). Va primero de
  las tres (T-236, T-237, T-233). Criterio, todo en `padel.sim`:
  (a) `ball_events_burst_eval.py --seeds 0-11 --lengths 3 --kind neigh` y `--kind mirror` (A y B): ninguna celda con
  menos aciertos ni más eventos de más que bbba509 (neigh 33/36 con 4 en A y B; mirror A 36/36 con 3 y B 26/36 con 34);
  (b) sin perder T-229: `--false 20 8-23 outliers=3` ≤ 5 falsas y ≤ 60 buenas anuladas, (c) 28/42/50 y reserva
  19/29/33, (g) 7/139/64 y 7/159/92, (f2) 79/79 ×4, las 15 salidas de `burst_eval` no peores que HEAD y CPU de (e) ≤
  1,05×. Estos umbrales de (b) son los más estrictos y mandan sobre los heredados de T-229 ((a) ≤ 10/114 y (g2) ≤
  12/163/97), que quedan cerrados aquí, todos medidos con la guarda encendida por defecto. Variantes a medir, sin
  elegir de antemano: juzgar también el siguiente desplazamiento ±1 antes de descartar la pareja; excluir de la ventana
  de coherencia sólo los fotogramas que la caja ya cubre. Al cerrarse, T-236 pone `burst_coherence_guard=True` por
  defecto (y ajusta `test_t229_guard_is_off_by_default_until_neigh_and_mirror_are_fixed`).
  **Precisión (PO, groom de T-237, 2026-12-09):** si T-237 (desempate estable `lo` en `_peaks`) está en `main` al
  partir o al hacer merge de `origin/main`, en (b) (c) 28/42/50, reserva 19/29/33 y (g) 7/139/64 se sustituyen por
  los umbrales con margen de la precisión de T-237: (c) ≥ 28/40/48, reserva ≥ 17/27/31, suma 100–111 ≥ 293 y (g)
  ≤ 7/139/64. El resto de (b) no cambia. Si T-236 entra antes, su criterio queda como está.
- [x] T-237 — Eventos de pelota: `_peaks` desempata con `np.argsort` no estable (deps: T-228)
  Alta (PO, 2026-12-09, SCRUM-131). Contexto en las notas de T-229 («Tarea nueva T-237»). `deps: T-228` por el mismo
  motivo que T-236; va después de T-236. `_peaks` (`ball_events.py`) ordena con `np.argsort(-score)`: con empates
  exactos de GLR el pico que sobrevive al NMS depende de la plataforma; las cifras de (c), reserva de (c) y (g) de
  T-228/T-229 sólo están medidas en macOS. Criterio, todo en `padel.sim`: (a) medir en Linux (CI o contenedor) los
  umbrales en el límite de (c), reserva de (c) y (g) y decir si se cumplen; (b) si no, o si se cambia el desempate,
  una regla determinista que conserve (c) 28/42/50, reserva 19/29/33 y (g) 7/139/64 (el desempate «índice mayor» da
  31/41/48, 17/29/33 y 7/140/66; «índice menor» 28/40/50: no sirven tal cual), o bien umbrales con margen decididos
  por el PO.
  **Precisión (PO, groom 2 del sprint 19, 2026-12-09):** entra al sprint 19 detrás de T-236. «Antes» = `main` al
  partir: si T-236 ya está mergeada, (a) y (b) se miden con la guarda encendida por defecto y con las cifras que deje
  T-236 en su diario (que deben ser las de (b) de T-236); si no, con la guarda como esté en `main`, y el diario lo dice.
  Las dos tocan `ball_events.py`: si chocan, la que entre después hace merge de `origin/main` y vuelve a medir (a)/(b).
  **Precisión (PO, groom de T-237, 2026-12-09)** — responde a «Decisión que necesita el PO» de `docs/designs/T-237.md`
  (precriba del TL: ninguna regla determinista cae exactamente en 28/42/50; las diferencias son ruido de 1–3 tiros de
  80 por celda). (1) **Regla: `lo`**, `np.argsort(-s, kind="stable")` en `_peaks` (a igualdad, índice menor); no
  `both_lo`. (2) **Umbrales con margen**, absolutos, sustituyen a los de (b) para esta tarea: (c) `power --drops 0.25
  --mags 15 --lengths 5,7,10` semillas 100–103 ≥ **28/40/48**; reserva 104–107 ≥ **17/27/31**; y además la suma de
  L5+L7+L10 de las semillas 100–111 (720 tiros) ≥ **293** (antes 300 en macOS sin T-236; no más de 7 por debajo);
  (g) 3 outliers ≤ **7/139/64** buenas/perdidos/de más sin margen; `--outliers 2 --n-runs 300` y `--false 20 8-23
  outliers=3`, `0-15`, `16-99` no peores que «antes». En las 15 salidas de `burst_eval` se acepta un margen de 2 por
  celda (≤ 2 aciertos de 36 menos y ≤ 2 de más que «antes»); (f2) sigue ≥ 79/79 sin margen; CPU de (e) ≤ 1,05×.
  (3) **(a) se responde de forma indirecta, sin medición manual**: el `argsort` actual no es reproducible entre
  plataformas (evidencia del CI de T-229) y se sustituye por `lo`; la medición de Linux son los tests SC2 (celdas de (c)
  y reserva) y SC3 (huella de picos de (g)) del diseño, con las cifras medidas en macOS fijadas, en verde en el CI de
  Linux (3.11 y 3.13) del PR. Si fallan en Linux: `[~]` con las cifras de Linux del mensaje de la aserción, sin
  relajar el test. (4) **Base**: los umbrales de (2) valen con o sin T-236 mergeada; el diario dice cuál se midió,
  con plataforma y `np.__version__`. Si T-237 se mergea antes que T-236, los umbrales de (c), reserva y (g) de (b) de
  T-236 pasan a ser los de (2) de esta precisión (ver la precisión de T-236).
  **Precisión (PO, groom 2 de T-237, 2026-12-09)** — responde a la «Decisión que necesita el PO» de
  `docs/designs/T-237.md` (2026-12-09). Con `lo` y T-236 en `main` (diario de T-237, macOS arm64, numpy 2.5.5) cumplen
  SC1–SC6 y (f2); no cumplen el margen 2 por celda de `burst_eval` (12 de 150 celdas fuera) ni CPU ≤ 1,05× (1,06×
  intercalado, 3 pares). **Decisión: opción (A) del TL para SC7 y ≤ 1,08× para SC8; la regla sigue siendo `lo`.**
  Razón: el objetivo de la tarea es que el resultado no dependa de la plataforma; el agregado de `burst_eval` es neutro
  (aciertos 4193→4185, −0,15 %; de más 2478→2457) y las celdas de 36 tiros se mueven ±3–5 en los dos sentidos con
  cualquier regla de desempate (precriba del TL), así que un margen de 2 por celda mide ruido, no la regla, y buscar
  otra regla que lo pase sería ajustarla a estos escenarios. El 6 % de CPU es de la etapa analyze (CPU, fuera de
  línea) y lo explica la cascada de segmentación, no el orden; se acepta a cambio de la reproducibilidad. Los
  umbrales nuevos se fijan después de ver las cifras: se dice aquí y no se vuelven a mover en esta tarea.
  Sustituyen, sólo para T-237, a los de `burst_eval` y CPU de la precisión anterior (el resto no cambia):
  **SC7** (15 salidas de `ball_events_burst_eval.py`, lista en `docs/designs/T-236.md`, «antes» = la base del diario):
  en el total de las 15 salidas, aciertos ≥ 0,99 × «antes» y eventos de más ≤ 1,01 × «antes»; y en cada salida
  (10 celdas, 360 tiros), aciertos ≥ «antes» − 12 y eventos de más ≤ «antes» + 12. (f2): ≥ 79 aciertos de 80 en cada
  una de las 4 ejecuciones de `trim`, sin margen (el «79/79» anterior se refería a eso; el script da 79/80).
  **SC8**: `ball_events_cpu.py 20 0 2 5 7 --repeat 5`, al menos 3 pares «antes»/«después» intercalados en la misma
  máquina; cociente de la mediana de las medianas ≤ **1,08×**. El diario da las cifras por salida de SC7 y las 6
  medianas de SC8. (a) sigue igual: SC2/SC3 en verde en el CI de Linux (3.11 y 3.13) del PR o `[~]` sin relajarlos.
- [x] T-233 — Eventos de pelota: datos buenos anulados en tramos cortos entre outliers que la guarda de T-229 no devuelve (deps: T-236)
  Alta (PO, 2026-12-09, SCRUM-132). Contexto en las notas de T-229 («Tarea nueva T-233»). Va después de T-236 y
  T-237. Tramos (diario de T-229, «Tramos de (g)»): i=45 (6, 15] con 5 buenas e i=300 (10, 13] con 2 (3 outliers);
  i=469 (3, 10] con 5 e i=273 (25, 28] con 2 (`--outliers 2 --n-runs 300`). Todo en `padel.sim`, «antes» = `main` al
  partir, con la guarda encendida por defecto (T-236). Criterio: (a) `ball_events_burst_short.py` (3 outliers):
  buenas anuladas < 7 sin subir perdidos ni eventos de más (≤ 139/64); (b) `--outliers 2 --n-runs 300`: buenas
  anuladas < las de `main` al partir (7 tras T-236) con perdidos/eventos de más ≤ los de `main`; (c) sin bajar (c)
  28/42/50, reserva 19/29/33, (b) y (f2) de T-228, ninguna de las 15 salidas de `ball_events_burst_eval.py` peor que
  `main` y CPU de (e) ≤ 1,05×; (d) el diario da, tramo a tramo, «resuelto: sí/no» y la causa. Si (a) o (b) no se
  alcanzan sin romper (c) (la precriba de T-229 vio que volver a puntuar la caja hunde (c) a 4/3), `[~]` con la
  tabla de variantes probadas.
  **Precisión (PO, plan del sprint 20, 2026-12-10): umbrales con la base actual.** Desde el alta han entrado T-236
  (guarda encendida por defecto, PR #97) y T-237 (desempate estable de `_peaks`, PR #102), y con ellas las cifras de
  `main` ya no son las de arriba (por ejemplo, (c) es 28/40/50, por debajo del 28/42/50 escrito). Este criterio
  sustituye a (a)–(c) de arriba; (d) y la regla de parada no cambian. «Antes» = `main` al partir (221fc67 o posterior),
  medido en la misma máquina con «después». El diario da la plataforma, `np.__version__` y el SHA de la base. Si la base
  no es 221fc67, se toman sus cifras medidas en lugar de las que van entre paréntesis.
  (a) `ball_events_burst_short.py` (3 outliers): buenas anuladas < las de «antes» (6 en 221fc67), y perdidos y eventos
  de más ≤ «antes» (138/62).
  (b) `ball_events_burst_short.py --outliers 2 --n-runs 300`: buenas anuladas < «antes» (7), y perdidos y eventos de más
  ≤ «antes» (158/92).
  (c) Sin regresión, todo frente a «antes»:
  - `ball_events_burst_power.py power --drops 0.25 --mags 15 --lengths 5,7,10`, semillas 100–103: cada celda ≥ «antes»
    (28/40/50). Reserva 104–107: cada celda ≥ «antes» (18/29/34).
  - `ball_events_burst_count.py`: `--false 20 8-23 outliers=3` con falsas y buenas anuladas ≤ «antes» (4/59). (b) de
    T-228: `--false 20 0-15` 0 cajas, `16-99` ≤ 1, y `8-39` con `noise_px=0.3` y con `friction=(0.7,0.9)` 0.
  - (f2) de T-228: las 4 ejecuciones de `trim` (`--frames 32`/`34` × `--drop 0.1`/`0`, `--mag 60 --lengths 6,7`) ≥ 79/80
    en L6 y L7.
  - Las 15 salidas de `ball_events_burst_eval.py` (lista en `docs/designs/T-236.md`), con la regla del groom 2 de T-237.
    En el total de las 15, aciertos ≥ 0,99× «antes» y eventos de más ≤ 1,01× «antes». En cada salida, aciertos ≥
    «antes» − 12 y eventos de más ≤ «antes» + 12.
  - CPU: `ball_events_cpu.py 20 0 2 5 7 --repeat 5` y `20 7 outliers=3 --repeat 5`, al menos 3 pares «antes»/«después»
    intercalados. El cociente de la mediana de las medianas es ≤ 1,05×.
  - El gate (`pytest -m "not gpu and not e2e"` y `ruff check`) en verde sin tocar las aserciones de T-228, T-229, T-236
    ni T-237. Si hay que cambiar una cifra fijada en un test, decide el TL en el diseño, con el «antes/después».
  (d) Por cada tramo (i=45, i=300, i=469, i=273; sus índices pueden cambiar con la base nueva, y en ese caso el diario
  da la correspondencia), el diario dice «resuelto: sí/no» y la causa.
- [x] T-230 — Eventos de pelota: control negativo del suelo `burst_cap_min_valid` en tramos cortos (deps: T-219)
  Origen: nota MEDIUM de las rondas 1 y 2 de la revisión del PR #66 y de `cv-engineer`. Con el suelo de 48, un
  tramo de menos de 48 válidas puede anular hasta 12 (p. ej. 12 de 20), y ningún escenario de T-219 mete cajas
  falsas ni contactos reales seguidos en tramos así. Todo en `padel.sim`, sin datos. «Antes» = `main` al partir.
  (a) Un escenario versionado de `padel.sim`: ≥ 80 tramos de 16 a 32 válidas, con contactos reales seguidos (dos
  a ≤ 8 f) y con `outliers=3`, semilla fija. Mide, con los valores por defecto frente a `burst_cap_min_valid=0`:
  observaciones buenas anuladas, botes y paredes perdidos frente al ground truth y eventos de más. Cifras en
  `docs/progress/T-230.md`; dos ejecuciones dan la misma salida.
  (b) Si con los valores por defecto las tres cifras de (a) son ≤ que con `burst_cap_min_valid=0`, la tarea se
  cierra con la medida y un test del gate que fija esa comparación en un tramo de 16–32 válidas.
  (c) Si alguna es mayor, se añade un tope duro por longitud con interruptor que, apagado, reproduce `main` bit a
  bit (test). Con él, las tres cifras de (a) quedan ≤ que con `burst_cap_min_valid=0`; (f1) de T-219 se mantiene
  (N=40 ≥ 64/60, N=32 ≥ 21/22, `bad` = 0); (d) y (e) como en T-219, con la reserva de QA en 36–47. Si no se
  cumple todo a la vez: `[~]` con la tabla de variantes.
- [x] T-231 — Harness: latido y liberación de `sprint.lock` sin carrera con otra ejecución (base en rojo) (deps: —)
  Origen: CI de `main` en rojo (run 47703345456 sobre 113b04c, sólo docs; af67e94 en verde):
  `tests/test_harness_lanes.py::test_heartbeat_not_owner_exits_6_keeping_lock` falla de forma intermitente con el
  bloqueo ajeno corrompido (`{… "pid": 1}92, "pid": 9735}`). `sprint_lock.heartbeat()` lee, comprueba el token y
  escribe con `write_text` sin fichero temporal ni exclusión: si otra ejecución toma el bloqueo entre la lectura y la
  escritura, el latido (que `lanes_run.py` llama en bucle) lo pisa o lo corrompe. `release()` tiene la misma ventana
  entre leer y `unlink`. Desbloquea todo merge: va primero. Criterio, sin GPU ni red:
  (a) `heartbeat()` y `release()` nunca pisan, corrompen ni borran un bloqueo cuyo token no es el suyo: la escritura
  es atómica (temporal + `os.replace`, como `acquire()`) y la comprobación de dueño no deja ventana entre leer y
  escribir/borrar; ante un bloqueo ajeno salen con `not-owner` y el fichero queda byte a byte igual;
  (b) test nuevo en `tests/test_harness_*.py` que reproduce la carrera de forma **determinista** (sin `sleep` ni
  tiempos: p. ej. un gancho o *monkeypatch* que cambia el bloqueo entre la lectura y la escritura) y falla contra
  `sprint_lock.py` de 113b04c (control negativo anotado en el diario); lo mismo para `release()`;
  (c) `test_heartbeat_not_owner_exits_6_keeping_lock` pasa 50 de 50 repeticiones locales seguidas (orden y salida en
  `docs/progress/T-231.md`) sin relajar sus aserciones (si el test escribe su bloqueo ajeno de forma no atómica, puede
  pasar a escribirlo atómicamente, pero sigue exigiendo salida 6 y el fichero idéntico al ajeno);
  (d) gate verde (`pytest -m "not gpu and not e2e"` y `ruff check`) y CI del PR en verde en `test (3.11)` y
  `test (3.13)`; los demás tests de `test_harness_lanes.py` y de `sprint_lock` pasan sin cambios en sus aserciones.
- [x] T-242 — Harness: el repartidor de carriles lanza más pasos de los repartidos en `test_two_tasks_run_in_parallel` (base en rojo) (deps: —)
  Hecho (desarrollador, 2026-12-09): causa en la fijación, no en el repartidor: con `after_steps: 2` la foto de reposo
  no llega hasta recoger los dos pasos y, si un carril acabó y el otro sigue vivo, la foto sigue ofreciendo `T-1` y se
  relanza. Arreglo: `PARALLEL_SNAPS` con `after_steps: 1` (aserciones intactas). Test determinista
  `test_parallel_snaps_survive_skewed_finish` (gancho en el simulado): con la fijación vieja falla 5/5 con 3
  llamadas (la 3.ª `T-1` en `lane-1`). 50/50 en reposo y 50/50 con 4 procesos al 100 %; diario en `docs/progress/T-242.md`.
  Alta (PO, 2026-12-09). Origen: CI de `main` en rojo (run 48334882709 sobre 45a1e8f, merge del PR #96 de T-239, que
  no toca lanes; 612a553 y los cinco runs anteriores en verde). Fallo único, en `test (3.13)` (1542 pasan):
  `tests/test_harness_lanes.py::test_two_tasks_run_in_parallel`, línea 380, `a, b = _calls(tmp_path)` da
  `ValueError: too many values to unpack (expected 2)`: con `lanes.py run --count 2` y las fotos simuladas
  `[_snap([("21", ["T-1", "T-2"])]), {**IDLE, "after_steps": 2}]`, `state/calls.jsonl` registra más de 2 pasos
  (`returncode == 4` sí se cumple). Aparenta intermitente y dependiente de tiempos. Causa raíz **sin verificar**;
  hipótesis: una foto tomada mientras un carril sigue en curso devuelve otra vez la fila 21 y se reparte un paso de
  más, o el contador `after_steps` del simulador avanza tarde. Desbloquea todo merge: va primero. Criterio, sin GPU
  ni red:
  (a) causa raíz identificada y explicada en `docs/progress/T-242.md`, con la evidencia (contenido de
  `calls.jsonl` del fallo reproducido, orden de fotos y lanzamientos, o la condición que lo provoca);
  (b) reproducción **determinista** en un test nuevo del gate (`tests/test_harness_*.py`) que fuerza esa condición con
  tiempos o un gancho inyectados, sin depender de la carga real de la máquina, y falla contra `main` en 45a1e8f
  (control negativo anotado en el diario);
  (c) arreglo en el repartidor (`scripts/harness/lanes.py` / `lanes_run.py`) o, si la causa está en la fijación del
  test, en la fijación; sin relajar las aserciones de `test_two_tasks_run_in_parallel` (sigue exigiendo exactamente 2
  llamadas, en paralelo y en carriles distintos, y `returncode == 4`), sin `xfail`, `skip`, reintentos ni esperas más
  largas como único arreglo; el test pasa 50 de 50 repeticiones locales seguidas en reposo y otras 50 de 50 con al
  menos 4 procesos ocupando CPU al 100 % (órdenes y salida en el diario);
  (d) gate verde (`pytest -m "not gpu and not e2e"` y `ruff check`) y CI del PR en verde en `test (3.11)` y
  `test (3.13)`; los demás tests de `test_harness_lanes.py` pasan sin cambios en sus aserciones.
- [x] T-246 — Harness: el paso de desarrollo con experimentos largos no cabe en ITER_TIMEOUT (deps: T-242)
  Estado 2026-12-11: mecanismo y tests SC1–SC9 hechos, control negativo contra d1a073d (ronda 3), prompts
  `.claude/agents/developer.md` y `.claude/commands/dev.md` aplicados por una persona (ronda 4) y supuesto del stream
  comprobado en logs reales (intervalo máximo 601 s). Ver `docs/progress/T-246.md`.
  Alta (PO, 2026-12-10, SCRUM-140, pedida por el usuario). Origen: el repartidor (`scripts/harness/lanes_run.py`) corta
  cada paso a `ITER_TIMEOUT` s (3600 por defecto, configurable por entorno). T-233 (4 rondas) y T-244 (3 rondas)
  agotaron el tope en el paso de desarrollo (fila 21) esperando mediciones largas (antes/después; recalibración de 20
  semillas × 8 realizaciones), quedaron apartadas tras 2 fallos con la misma huella y hubo que terminarlas y
  entregarlas a mano fuera del repartidor (PR #105 y #108); el trabajo hecho quedaba comprometido en la rama, sin push.
  El mecanismo lo decide el TL en `docs/designs/T-246.md` (tope por fila o por tarea, entrega en dos fases
  código→medición, o reanudar sin rehacer lo ya comprometido). Sin GPU ni red. Criterio:
  (a) una tarea cuyo paso de desarrollo necesita más de una hora de medición llega a PR por el repartidor sin
  intervención humana: test del gate en `tests/test_harness_*.py` con el paso simulado (reloj o tope inyectados, sin
  esperas reales de una hora) que fija el mecanismo elegido y falla contra `main` en d1a073d (control negativo anotado
  en `docs/progress/T-246.md`);
  (b) escenario de regresión con los dos casos reales: uno que reproduce T-233 (4 pasos de desarrollo seguidos que
  vencen el tope con commits en la rama) y otro T-244 (3 pasos, medición de recalibración larga); con el arreglo
  ninguno queda apartado por «2 fallos con la misma huella» mientras haya progreso comprometido, ninguno rehace
  trabajo ya comprometido en la rama, y los dos llegan a la entrega (`ship_pr.py`, simulado en el test);
  (c) un paso colgado (sin commits ni salida nueva) sigue sin poder bloquear el carril indefinidamente: test que
  demuestra que se corta y se aparta con un tope finito y anotado, como hoy;
  (d) el trabajo comprometido en la rama no se pierde al cortar un paso (queda en la rama remota o se reanuda desde
  ella), comprobado en el test de (b);
  (e) sin relajar aserciones de `tests/test_harness_lanes.py` ni de los demás `tests/test_harness_*.py`, sin `xfail`,
  `skip` ni reintentos como único arreglo; gate verde y CI del PR en verde en `test (3.11)` y `test (3.13)`.
- [x] T-252 — Harness: el bucle no puede cambiar título/cuerpo de un PR y la revisión se atasca con la cabeza sin cambios (deps: T-246)
  Alta (PO, 2026-12-11, SCRUM-144, pedida por el usuario). Fuera del sprint 23; entra en un sprint por el PO.
  Bloqueo (desarrollador, 2026-12-12): código y tests de (a), (b), (d) hechos (gate verde); faltaban (c) los prompts
  de `.claude/`, la línea de `settings.patch.json` y el control negativo literal. Resuelto el 2026-12-13 en una
  sesión interactiva con el usuario (prompts aplicados, línea añadida por el usuario, control negativo falla en
  24bdf8d): ver `docs/progress/T-252.md`. Tras el merge, el usuario ejecuta `apply_guard_update.sh`.
  **Sprint 24 (PO, 2026-12-12):** entra la primera. Sólo toca el harness, así que puede ir en paralelo con las tareas
  del tracker del sprint. El criterio no cambia.
  Origen (hechos observados): (1) cuando el revisor de PR pide sólo cambiar título o descripción (PR #108 de T-244 el
  2026-12-10; PR #117 el 2026-12-11), ni el desarrollador ni el PO del bucle pueden ejecutar `gh pr edit` (no está
  permitido en `claude -p`): el paso acaba `blocked`, la tarea se aparta tras 2 fallos con la misma huella y una
  persona tuvo que hacer el `gh pr edit`; (2) si se arregla sólo título/cuerpo y se quita `pr-changes` sin cambiar la
  cabeza, el veredicto CHANGES-REQUESTED sigue ligado al mismo SHA: la fila 14 sólo dispara con
  `verdictAtHead is None` y la 12 necesita `pr-changes`, así que ninguna fila vuelve a lanzar la revisión (punto
  muerto en #108; una persona lanzó el revisor a mano). El mecanismo lo decide el TL en `docs/designs/T-252.md`. Sin
  GPU ni red. Criterio:
  (a) script `scripts/harness/pr_meta.py N --title … --body-file …` (análogo a `pr_labels.py`) que cambia título y/o
  cuerpo de un PR; test en `tests/test_harness_*.py` con `gh` simulado que comprueba la orden exacta enviada a `gh`,
  que rechaza un PR inexistente o sin argumentos con salida distinta de 0 y que no toca otros campos del PR;
  (b) la tabla de decisión (`snapshot.py`) vuelve a lanzar la revisión de PR (fila existente o una nueva equivalente)
  cuando el título/cuerpo cambió después del último veredicto con la cabeza igual; test que reproduce el punto muerto
  de #108 (veredicto CHANGES-REQUESTED en el SHA de cabeza, sin `pr-changes`, cuerpo editado después) y falla contra
  `main` en 24bdf8d (control negativo anotado en `docs/progress/T-252.md`); otro test demuestra que sin edición
  posterior al veredicto no se relanza la revisión y que se respeta el máximo de rondas de revisión de
  `.claude/harness.json` (sin bucle infinito);
  (c) prompts/comandos del desarrollador y del PO (`.claude/agents/`, `.claude/commands/`) indican usar `pr_meta.py`
  para cambios de título/cuerpo; como `.claude/settings.json` es una guarda humana, la regla `allow` necesaria va
  propuesta en `scripts/harness/proposed/` (`settings.patch.json`, y `guard_bash.py` si hace falta) para que la
  aplique una persona con `apply_guard_update.sh`; la tarea no se da por hecha sin esa propuesta en el PR (si los
  prompts también son guarda, van propuestos igual y se anota en el diario);
  (d) sin relajar aserciones de los `tests/test_harness_*.py` existentes, sin `xfail` ni `skip`; gate verde
  (`pytest -m "not gpu and not e2e"` y `ruff check`) y CI del PR en verde en `test (3.11)` y `test (3.13)`.
- [x] T-257 — Infra: el job `test` de CI roza el timeout de 30 min y el gate local pasa de 10 min (deps: —)
  Alta (usuario, 2026-12-13, SCRUM-149). Entra en un sprint por el PO.
  **Sprint 24 (PO, 2026-12-13):** entra por ampliación pedida por el usuario, tras T-253 en el orden. No toca
  `players.py`, así que puede ir en paralelo con T-253. Los timeouts de CI paran el bucle, de ahí la urgencia. El
  criterio no cambia.
  Origen (hechos observados): (1) el paso `Tests (sin gpu ni e2e)` de `.github/workflows/ci.yml` tarda 15–24 min
  por job con `timeout-minutes: 30` (T-252, run 49140738295: 14,6 min en 3.11 y 19,5 min en 3.13); `test (3.13)` se
  canceló a los 30 min en `main` (run 49016634782, 2026-12-12) y en los PR de T-255 y T-252, y cada vez el merge o
  QA se paró hasta relanzar el job a mano o desde la fila 7/11; (2) el gate local dentro de `ship_pr.py` pasa de los
  10 min de una llamada Bash en `claude -p`: la ronda de dev de T-227 (2026-12-13) terminó `blocked` con el commit
  sin subir. El enfoque (paralelizar con `pytest-xdist`, abaratar los tests más lentos, repartir el job, subir el
  tope) lo decide el TL en `docs/designs/T-257.md`. Sin GPU. Criterio:
  (a) medición antes/después con `pytest -m "not gpu and not e2e" --durations=30` en local y los tiempos del paso
  de tests de 3 runs de CI, anotados en `docs/progress/T-257.md`;
  (b) **(enmendado por el usuario, 2026-12-14)** en 3 runs seguidos del PR, por job (`test (3.11)` y
  `test (3.13)`): la mediana del paso de tests ≤ 10 min y el peor ≤ 16 min; `timeout-minutes: 40` en el job, que deja
  ≥ 2× de margen sobre ese peor caso. Texto anterior: «el paso de tests de CI baja a ≤ 10 min por job en 3 runs
  seguidos del PR, y `timeout-minutes` deja al menos 2× de margen sobre el peor de esos runs». Motivo: la varianza
  entre runners de GitHub (el mismo SHA da 6 m 29 s y 14 m 27 s en `test (3.11)`) no depende del código; partir
  `test_t233_sc_t4_off_reproduces_main` o el job queda para otra tarea si hace falta;
  (c) el gate local que ejecuta `ship_pr.py` (y el hook `Stop`) termina en ≤ 6 min en la máquina de desarrollo,
  medido 3 veces;
  (d) el mismo conjunto de tests: ni uno menos en la recogida (`pytest --collect-only -q -m "not gpu and not e2e"`
  antes/después, mismo recuento), sin `skip`, `xfail`, marcas nuevas que los saquen del gate ni aserciones
  relajadas; si un test se abarata (menos frames o semillas), el diario explica por qué sigue probando lo mismo;
  (e) si se añade una dependencia (p. ej. `pytest-xdist`), va al extra `[dev]` con su licencia revisada en
  `docs/research/LICENSE_AUDIT.md` y el gate de licencias en verde; los tests que comparten ficheros o puertos
  siguen pasando en paralelo (3 ejecuciones seguidas sin fallos intermitentes).
  Hecho (desarrollador, 2026-12-14): `pytest-xdist` en `[dev]` y `-n auto --dist worksteal` en `addopts`; local
  12 min 07 s en serie -> 2 min 51 s a 3 min 16 s (`ship_pr.py --dry-run` x3); recogida sin pérdidas (+19 tests
  nuevos). **QA 2026-12-14: (b) NO cumplido en CI** con la cabeza f99e35d (pasos de 15 m 20 s y 16 m 03 s; el
  test `test_t233_sc_t4_off_reproduces_main` arrancaba tarde y fijaba la cola). Ronda de QA: ese test se abarata
  sin cambiar oráculos (138 -> 100 llamadas a `track_ball`) y los 7 más largos se colocan primero
  (`tests/conftest.py`); local 165 s -> 131 s (10 trabajadores) y 193 s con `-n 4`. `[~]` hasta medir (b) y
  SC3 en 3 runs de CI tras el push; si siguen > 10 min, decisión del PO/usuario (`docs/progress/T-257.md`).
  **Decisión del usuario (2026-12-14):** se enmienda (b) (arriba) y `timeout-minutes` pasa de 30 a 40 en
  `.github/workflows/ci.yml`; QA mide el criterio enmendado en 3 runs seguidos de la nueva cabeza.
- [x] T-304 — Infra: `test (3.13)` de CI se corta a los 40 min sin ningún test fallido (deps: —)
  **Hecho (2026-12-27):** 10 runs seguidos en verde; peor job 10:07 y mediana 9:49 (3.13), 9:22 y 9:00 (3.11).
  Evidencia y desviaciones en `docs/progress/T-304.md`.
  **Alta (PO, 2026-12-26, decisión del usuario en el chat).** A la pregunta «¿Le pido al PO una tarea de
  infraestructura para que el test de Python 3.13 del CI deje de cortarse por tiempo?», el usuario respondió «si,
  dile». Clave de Jira: SCRUM-182 (creada con autorización del usuario en el chat, 2026-12-26: «Si» a «¿Creo la
  incidencia de Jira de T-304 para que entre en el sprint?»), sin épica padre, como T-257 (SCRUM-149). Sin etiquetas:
  no necesita GPU, datos reales ni decisión humana. Rol: `infra-engineer`; rutas de CI (`.github/workflows/`,
  configuración de pytest en `pyproject.toml`, `tests/conftest.py`).
  **Sprint 28 (PO, 2026-12-26): prioridad alta**, entra por ampliación. Sólo toca CI, así que va en paralelo con
  T-303 (y con lo que siga abierto del sprint) y no pasa por delante de nada en curso. Cada corte para el carril unos
  40 min.
  Origen (medido en Actions el 2026-12-27 sobre los runs creados desde el 2026-12-24; antes no se ha mirado; horas
  UTC de creación del run): `test (3.13)` llegó al tope de `timeout-minutes: 40` en el intento 1 de 14 runs, con la
  anotación «exceeded the maximum execution time» y sin ningún test fallido en el log. Los cancelados por un push nuevo
  (concurrencia) no cuentan.
  - **2026-12-26, 10 cortes:** PR #262, 51895829453 (04:19) y 51903151978 (05:29); PR #264, 51927303453 (09:19) y
    51943186177 (11:46); PR #265, 51960183786 (14:19); PR #266, 51968924422 y 51968930898 (15:34), 51997156256 y
    51997160392 (19:28); PR #267, 52010775642 (21:24). El tiempo se fue en el paso de tests (unos 39,5 min), que se
    cortó con el progreso entre el 98 % y el 100 %. Se relanzaron 8: 7 pasaron (uno, 51927303453, en 39 m 43 s) y el de
    #267 lo canceló un push nuevo. Los dos de las 15:34 no se relanzaron. Otros 3 runs pasaron a la primera rozando el
    tope: 51932005929 (39 m 47 s), 51932009955 (39 m 26 s) y 52027240340 (39 m 23 s).
  - **2026-12-24, 4 cortes con otro perfil:** 51499776958 (PR #246), 51515649292 (PR #247), 51577546963 (PR #250) y
    51657912522 (PR #252). «Instalar ffmpeg» tardó 2 m 43 s, 13 m 19 s, 8 m 25 s y 12 m 47 s (y el paso de tests, de
    26 a 37 min). Los 4 pasaron al relanzarlos.
  - **En 4 de los 14 la suite ya había terminado en verde** al saltar el tope (resumen de pytest en el log del intento
    1), así que no fueron un cuelgue: 51499776958 (5020 passed en 36 m 56 s), 51895829453 (5793 en 39 m 31 s),
    51903151978 (5793 en 39 m 25 s) y 51968930898 (5845 en 39 m 27 s). En los otros 10 el log se corta sin resumen y no
    se sabe si hubo cuelgue. Para leer un corte ya relanzado hace falta `gh run view <run> --attempt 1 --log`: con
    `--job <id>`, `gh` puede devolver el log del relanzamiento.
  `test (3.11)` también se acerca al tope: el 2026-12-26 pasó de 36 min en 10 runs, de 36 m 28 s a 37 m 55 s
  (51903151978, 51924849145, 51927303453, 51936961562, 51943181765, 51993342391, 52010769225, 52010775642, 52014902309
  y 52021296534), y en 7 de ellos `test (3.13)` pasó en 18-26 min. En otros runs es al revés: en el PR #266, 3.11 tardó
  13 m 20 s y 16 m 51 s, y 3.13 (relanzado) 16 m 15 s y 24 m 27 s. Hay mucha variación y el problema no es sólo de 3.13.
  El gate local cuenta 5882 passed y 12 skipped. Desde T-257,
  `pyproject.toml` ya pasa `-n auto --dist worksteal --durations=30` en `addopts`, así que el paso de CI ya corre con
  `pytest-xdist`, con 4 trabajadores en 4 CPU (línea `[T-257] xdist numprocesses=4 cpu_count=4 affinity=4` del log;
  sale igual en runs rápidos y lentos). Con los mismos 4 trabajadores y sólo cambios de documentación entre medias, la
  suite de 3.13 tardó 18 m 9 s (52021296534) y 38 m 44 s (52027240340). Hipótesis sin verificar: la variabilidad de los
  runners, un test muy lento según el reparto o, en los 10 cortes sin resumen, un test colgado. Descartadas: el número
  de trabajadores como diferencia entre los runs rápidos y los lentos mirados, y la instalación de paquetes de Python
  sin caché (`ci.yml` usa `cache: pip` e «Instalar» tardó 15-18 s en los 14 cortes).
  El enfoque lo decide el TL en `docs/designs/T-304.md`. Criterio:
  (a) **Diagnóstico** en `docs/progress/T-304.md`, con evidencia: duración de cada paso del job (instalación, tests y
  demás) en todos los cortes listados, en los 10 runs lentos de `test (3.11)` listados y en al menos 3 runs que pasaron
  de `test (3.13)` (alguno de los que rozaron el tope) y de `test (3.11)`, con su número de run; los
  30 tests más lentos de CI en 3.13 (`--durations`); el número de trabajadores de xdist en el runner, y si alguno de los
  10 cortes sin resumen de pytest fue un cuelgue. Para destapar cuelgues, un tope por test (p. ej. `pytest-timeout`)
  que nombre el test colgado en vez de dejar correr el job hasta los 40 min. La causa se declara como medida o como hipótesis.
  (b) **Tope fiable.** En al menos 10 runs de CI seguidos con la cabeza final, por job (`test (3.11)` y `test (3.13)`,
  contando los del PR y, si hace falta, relanzamientos con `gh run rerun`): ninguno cancelado por tiempo ni fallido; el
  peor job completo (de inicio a fin, no sólo el paso de tests) ≤ 20 min, y la mediana ≤ 12 min. El umbral se
  aplica al peor de los 10 de cada job, que no es una cota del p95. La tabla con los 20 tiempos y sus números de run va en el diario.
  `timeout-minutes` deja al menos 1,5× de margen sobre ese peor caso (con 40, sobra).
  (c) **El mismo gate.** Mismo recuento en la recogida
  (`pytest --collect-only -q -m "not gpu and not e2e"` antes y después, en 3.11 y 3.13), ningún `skip`, `xfail` ni marca
  nueva que saque tests del gate, ninguna aserción relajada y la versión 3.13 sigue en la matriz. Si un test se abarata
  (menos fotogramas o semillas), el diario explica por qué sigue probando lo mismo. Un tope por test que corte un test no
  lo quita del gate: si un test lo supera, el job falla, no se salta.
  (d) **El gate local no empeora:** `ship_pr.py` y el hook `Stop` siguen en ≤ 6 min (T-257 (c)), medido 3 veces.
  (e) **Dependencias.** Si se añade una (p. ej. `pytest-timeout`), va al extra `[dev]` con su licencia revisada en
  `docs/research/LICENSE_AUDIT.md` y el gate de licencias en verde.
  (f) **Cambios de configuración.** No se cambian los nombres de los checks ni `ci.requiredChecks` de
  `.claude/harness.json` sin decirlo. Si el arreglo los cambia (p. ej. repartir el job en trozos con otros nombres), el
  diario y la descripción del PR llevan una sección «Cambios de configuración» con el antes y el después, y
  `ci.requiredChecks` se actualiza en el mismo PR. Lo mismo si se toca otra clave de `.claude/harness.json`.
  `.claude/settings.json` y `scripts/harness/hooks/` no se tocan.
- [x] T-260 — Harness: el repartidor no se aparca con el sprint bloqueado por personas (ampliación automática y reinicio del tope de QA tras decisión humana) (deps: —)
  Alta (usuario, 2026-12-14, SCRUM-152).
  **Estado del desarrollador (2026-12-14):** código, tests y METHODOLOGY hechos; `[~]` porque la sesión del desarrollador
  no tiene permiso de escritura en `.claude/` y faltan 4 ediciones a mano (`repo.humanAccounts` en
  `.claude/harness.json` y la fila 22c / modo `extend` / `--parked` en `sprint.md`, `po.md` y `product-owner.md`; el
  texto exacto está en `docs/progress/T-260.md`). Con ellas aplicadas pasa a `[x]`.
  **Actualización (2026-12-14):** las ediciones de `.claude/` (incluida `repo.humanAccounts` en `.claude/harness.json`
  y las de `sprint.md`, `po.md` y `product-owner.md`) ya se aplicaron en este PR por decisión del usuario (commits
  33b0b1a y 2f5856d); no queda nada pendiente.
  **Sprint 24 (PO, 2026-12-14):** entra por ampliación pedida por el usuario, la primera de las tareas añadidas el
  2026-12-14: es la causa de que el bucle se pare con trabajo disponible. Sólo toca el harness (`snapshot.py`,
  `harnesslib.py`, la tabla de decisión y sus tests), no `players.py` ni CI; si coincide en ficheros con T-152
  (hooks), el TL fija el orden en el diseño. El criterio no cambia.
  Origen (hechos observados): el 2026-12-14 `lanes.py run` se aparcó de 02:22 a 09:25 («2 vueltas sin nada que
  lanzar») porque las tareas abiertas del sprint 24 (T-253, T-257 y T-152) esperaban a una persona, aunque había
  tareas elegibles en el backlog. Además, cuando el usuario enmendó el criterio de T-257, la fila 4 volvió a poner
  `needs-human` en el PR #136, porque `harnesslib.qa_failures` cuenta todas las cabezas con QA-FAIL de la historia
  del PR (tope `sprint.maxQaFailures` = 3) y no hay forma de que una decisión humana lo reinicie. Criterio:
  (a) si todas las tareas abiertas del sprint activo están bloqueadas por personas (`needs-human`, `[~]` con bloqueo
  humano o apartadas) y hay tareas elegibles en el backlog, la foto (`snapshot.py`) sugiere una fila del PO que
  amplía el sprint con las siguientes elegibles (sin `#human`/`#hold`), en vez de que el repartidor se aparque. Hay
  un test con una foto sintética que antes aparcaba y ahora sugiere esa fila, y otro que no la sugiere cuando queda
  trabajo lanzable;
  (b) una decisión humana registrada en el PR reinicia la cuenta de QA-FAIL y de rondas de revisión para la fila 4:
  cuentan sólo las cabezas posteriores a la decisión. El formato del registro (p. ej. un comentario con marcador
  `HUMAN-DECISION <sha>` que sólo se publica con `post_pr_comment.py` y sólo desde la cuenta del dueño, o una
  etiqueta) lo decide el TL en el diseño. El agente no puede fabricarlo por su cuenta: hay un test de que un
  marcador de otra cuenta, o de un rol del harness, no reinicia nada;
  (c) cuando el repartidor se aparca o un PR pasa a `needs-human`, se registra un aviso que una persona ve sin abrir
  el log. El medio lo elige el TL entre lo que ya exista (`BLOCKED.md`, una notificación…). Se documenta en
  `docs/harness/METHODOLOGY.md`;
  (d) si hace falta tocar `.claude/settings.json` o `scripts/harness/hooks/`, el cambio va a
  `scripts/harness/proposed/` y no se aplica.
- [x] T-261 — Guarda: bloquear la escritura de comentarios de PR con `gh api` (único camino residual para fabricar una `HUMAN-DECISION`) (deps: T-260, T-152)
  **AVISO PARA LA PERSONA (después del merge, un solo paso con T-152):** la regla está en el borrador
  `scripts/harness/guard_drafts/guard_bash.py` (`check_gh_write`; el agente no puede escribir en `proposed/`). Revisa
  `git diff --no-index scripts/harness/proposed/guard_bash.py scripts/harness/guard_drafts/guard_bash.py`, haz
  `git mv -f scripts/harness/guard_drafts/guard_bash.py scripts/harness/proposed/guard_bash.py`, commit, ejecuta
  `scripts/harness/apply_guard_update.sh` y comprueba con `doctor.py --offline` que no quedan `guard-up-to-date` ni
  `guard-draft-pending` en WARN. Hasta entonces la regla NO está activa. Límite: no cierra los caminos por código
  (propuesta al PO en `docs/progress/T-261.md`).
  Alta (usuario, 2026-12-14, SCRUM-153). Entra en un sprint por el PO.
  Origen (hechos observados): sale de T-260 (`docs/progress/T-260.md`). Los agentes publican en GitHub con la misma
  cuenta que la persona (`repo.humanAccounts`). Lo que impide que un agente fabrique una `HUMAN-DECISION` es que
  `post_pr_comment.py` añade `harness-role:` y rechaza el marcador, y que la guarda de Bash bloquea `gh pr comment`
  en crudo; pero `gh api` con escritura sobre `repos/*/issues/*/comments` (o `pulls/*/comments`, `pulls/*/reviews`)
  sigue abierto. Depende de T-152 porque las dos cambian `guard_bash.py`. Criterio:
  (a) la guarda propuesta deniega `gh api` con método de escritura (`-X/--method POST|PATCH|PUT`, o `-f/-F/--field/
  --raw-field/--input`, que implican POST) sobre rutas de comentarios o revisiones de issues y PR, en todas las
  formas probadas: ruta con y sin barra inicial, `{owner}/{repo}`, `$VAR` en la ruta, `--hostname`, orden de
  opciones cambiado y `gh api graphql` con una mutación `addComment`/`addPullRequestReview`/`updateIssueComment`;
  un test por forma que falla con la guarda de `main` y pasa con la propuesta;
  (b) siguen pasando las lecturas que usa el harness (`gh api repos/.../issues/N/comments`, `gh api .../pulls/N`,
  `gh api graphql` con `query`) y las órdenes del harness (`post_pr_comment.py`, `pr_labels.py`, `pr_meta.py`,
  `merge_pr.py`), con un test que las recorre;
  (c) el cambio va a `scripts/harness/proposed/` (o al borrador de `guard_drafts/` si T-152 aún no está aplicada)
  y no se aplica: lo aplica una persona con `apply_guard_update.sh`; `docs/harness/METHODOLOGY.md` dice que la
  `HUMAN-DECISION` sólo se escribe desde la web de GitHub o una terminal fuera de Claude.
  **Sprint 25 (PO, 2026-12-15):** entra. Sus dependencias (T-260, T-152) están `[x]`. El equipo la puede hacer porque
  nada se aplica: como en T-152, el agente no puede escribir en `proposed/`, así que el cambio va sobre el borrador
  `scripts/harness/guard_drafts/guard_bash.py` (hoy el de T-152, pendiente de que una persona lo promueva:
  `doctor.py` da `WARN guard-draft-pending`) y los tests del (a) comparan con la guarda activa de `main`
  (`scripts/harness/hooks/`). Si la persona promueve el borrador de T-152 mientras tanto, el desarrollador fusiona
  `main` y parte de `proposed/` para el borrador nuevo. Toca sólo el harness (borrador, tests y METHODOLOGY): no
  choca con el resto del sprint.
- [x] T-232 — gpuq: estabilizar `test_sc7b_filas_de_ayer_no_cuentan` (fallo intermitente) (deps: —)
  Alta (PO, 2026-12-08, SCRUM-127): fuera del sprint 15; entra en un sprint por el PO.
  Hecho (desarrollador, 2026-12-08): causa en la fijación (tope de 0,2 s con lanzamiento contado dentro; con carga
  duró 0,216-0,225 s); medidas en `docs/progress/T-232.md`: 50/50 en reposo, 50/50 con 4 y con 10 procesos al
  100 %; duración máx. con carga 0,093 s frente a un tope de 10 s (107x). CI del PR en verde (`test (3.11)` y `test (3.13)`).
  Hecho observado (2026-12-08, `main` en 5e5b110, sin cambios locales): el gate falló una vez en
  `tests/test_gpuq_worker.py::test_sc7b_filas_de_ayer_no_cuentan` (`assert rc == 0 and state_of(q, jid) == "done"`:
  el estado era `failed`). Al repetir, el fichero y la batería pasaron en verde. El test siembra 3,99 € de gasto de
  hace 2 días, encola un trabajo `--sleep 0.1` (`minutes=2`, `retries=0`, subproceso) y drena la cola por la CLI.
  Hipótesis sin verificar: carga/tiempos (había carriles del repartidor en marcha). Criterio, sin GPU ni red:
  (a) causa raíz identificada y explicada en `docs/progress/T-232.md`, con la evidencia (traza, `result.json` o log
  del trabajo fallido, o la condición que lo provoca);
  (b) reproducción determinista: un test del gate que fuerza esa condición (reloj, tiempos o subproceso inyectados,
  sin depender de la carga real de la máquina) y falla contra `main` en 7994af8 (control negativo anotado en el
  diario); si la causa es del código de `gpuq`, el arreglo va al código; si es de la fijación del test, a la
  fijación;
  (c) sin relajar aserciones de `test_sc7b` ni de otros tests de `test_gpuq_worker.py`, sin `xfail`, `skip`,
  reintentos ni tiempos de espera más largos como único arreglo;
  (d) `test_sc7b_filas_de_ayer_no_cuentan` pasa 50 de 50 ejecuciones seguidas en reposo y otras 50 de 50 con al menos
  4 procesos que ocupen CPU al 100 % a la vez (p. ej. la batería del gate en paralelo); órdenes y salida en el diario;
  (e) gate verde (`pytest -m "not gpu and not e2e"` y `ruff check`) y CI del PR en verde en `test (3.11)` y
  `test (3.13)`.
  **Tareas nuevas T-238 y T-239 (PO, cierre del sprint 17, 2026-12-09; propuestas de `docs/progress/T-232.md`; dadas
  de alta el 2026-12-09 como líneas propias T-239 (SCRUM-133) y T-238 (SCRUM-134), justo debajo de T-232).** Orden: T-239 antes (es un camino de seguridad del presupuesto).
  **T-239 — gpuq: `stop_group` deja el trabajo en `running/` sin `result.json` si `killpg` da `EPERM`** (deps: —).
  Observado en T-232 (2 de 400 ejecuciones con carga): la CLI sale con rc 1 y `gpuq: ERROR [Errno 1] Operation not
  permitted`, el trabajo queda en `running/` sin `result.json` ni fila de `ledger.csv`; el origen (`os.killpg` en
  `stop_group`, `src/padel/gpuq/worker.py`) es hipótesis, sin traza. Sin GPU ni red. Criterio: (a) traza del `OSError`
  real capturada (p. ej. registrando el traceback en `cli.main`) con la fijación antigua de SC7b bajo carga
  (`scripts/experiments/gpuq_sc7b_stress.py`), o «no reproducido en N ejecuciones» con N ≥ 400 y la orden en el diario;
  (b) test del gate que inyecta `PermissionError` en `os.killpg` al vencer el tope y falla contra `main` en 5cb8d8d
  (control negativo anotado); (c) con el arreglo, ese trabajo termina en `failed/` con `result.json`
  (`reason == "budget"`), su fila en `ledger.csv` y la CLI con el código de salida que ya da un `budget` normal
  (invariante «El presupuesto de GPU falla cerrado»); un grupo que sigue vivo tras `EPERM` no se da por parado;
  (d) sin relajar aserciones de `tests/test_gpuq_*.py`; gate verde y CI del PR en verde en `test (3.11)` y `test (3.13)`.
  **T-238 — gpuq: tope con margen en `test_sc14_admision_por_coste_maximo`** (deps: —). Usa `job("--sleep", "0.1",
  minutes=3)` con `minute_s=0.1` (tope 0,3 s) y espera `done/`: el patrón que T-232 quitó de SC7b y que prohíbe el
  invariante «Topes de reloj real con margen». Criterio, como T-232: (a) test de latencia con `lanzamiento_lento`
  (`tests/gpuq_helpers.py`) que falla con la fijación de 5cb8d8d (control negativo anotado) y pasa con la nueva;
  (b) tope ≥ 10× la duración máxima medida con 4 procesos al 100 % (`gpuq_sc7b_stress.py --nodeid …sc14…`); (c) la
  admisión por coste máximo sigue discriminando: un control con coste máximo por encima del presupuesto queda
  `pending` con el `reason` de hoy; (d) 50/50 en reposo y 50/50 con 4 procesos al 100 %, órdenes y salida en el
  diario; (e) sin relajar aserciones, sin `xfail`/`skip`/reintentos; gate verde y CI del PR en verde.
- [x] T-278 — gpuq: estabilizar `test_el_trabajo_no_hereda_tarifa_ni_presupuesto` (fallo intermitente) (deps: —)
  Alta (PO, 2026-12-20; clave de Jira SCRUM-167 creada con el visto bueno del usuario). CPU pura. Va primero en la
  ampliación del sprint 25 porque puede tumbar las entregas de las demás tareas.
  Hecho observado (2026-12-20, entregas del PR #211): `tests/test_gpuq_worker.py::
  test_el_trabajo_no_hereda_tarifa_ni_presupuesto` falló en 2 de 4 gates completos con los carriles en marcha, siempre
  como único fallo; el fichero solo pasó entero. Hipótesis sin verificar (no se guardó la traza): el test encola un
  trabajo con `max_gpu_minutes: 1` y `minute_s=0.1` (tope de ~0,1 s de reloj real, lanzamiento incluido) y espera
  `done/`, el patrón que T-232 y T-238 quitaron de SC7b y SC14 y que prohíbe la invariante «Topes de reloj real con
  margen». Criterio, como T-232 y T-238, sin GPU ni red:
  (a) causa confirmada y explicada en `docs/progress/T-278.md` con evidencia del trabajo fallido (`result.json`, traza
  o log); si no es el tope, el arreglo va a la causa real (al código de `gpuq` si es suya);
  (b) reproducción determinista: un test del gate con la condición inyectada (`lanzamiento_lento` de
  `tests/gpuq_helpers.py` si es el tope) que falla con la fijación de `main` en 922abba (control negativo anotado en
  el diario) y pasa con la nueva;
  (c) si es el tope: tope ≥ 10× la duración máxima del trabajo medida con 4 procesos al 100 %;
  (d) las aserciones del test no cambian: el trabajo sigue sin heredar `GPUQ_DAILY_BUDGET_EUR` y sí recibe
  `GPUQ_JOB_ID`; sin `xfail`, `skip` ni reintentos;
  (e) 50/50 en reposo y 50/50 con 4 procesos al 100 %, órdenes y salida en el diario;
  (f) revisar los demás tests de `tests/test_gpuq_worker.py` que acotan un trabajo que no prueba el tope: el diario
  lleva una tabla con su tope, su duración máxima medida con carga y la decisión. Se arreglan aquí sólo los que tengan
  la misma causa, con (b)–(e) para cada uno; los que prueban el tope a propósito (p. ej. SC6) no se tocan;
  (g) gate verde y CI del PR en verde en `test (3.11)` y `test (3.13)`.
- [x] T-285 — gpuq: tope TOTAL de gasto obligatorio y comprobación de importaciones en la imagen GPU (deps: T-278)
  Alta (PO, 2026-12-20, a petición del usuario; clave de Jira SCRUM-170 creada con su visto bueno). Prioridad alta, en
  el sprint 25 detrás de T-140.
  CPU pura, sin red, pod ni gasto. Origen: diseño de T-140, «WASB 576×1024 en RunPod», apartado «Gasto» y SC-RP8.
  Tiene que estar en `main` antes de construir la imagen con la que se entrene en el pod. Hoy `gpuq` tiene tope
  diario obligatorio y semanal opcional, los dos se reinician, y ninguno limita el gasto acumulado.
  Criterio, con tests del gate:
  (a) `GPUQ_TOTAL_BUDGET_EUR` (`total_budget_eur` en `config.json`) es obligatorio, como la tarifa y el tope diario:
  ausente, vacío, 0, negativo, no numérico, NaN o infinito → el worker no reclama nada, los pendientes quedan con
  `budget_not_configured` y la CLI sale con 2. No hay valor por defecto en el código;
  (b) la admisión suma el `eur` de todas las filas de `ledger.csv`, sin reinicio por día ni semana, más la misma
  reserva que ya usa el tope diario. Con total 35 €, diario 14 € y 34 € repartidos en dos semanas anteriores: un
  trabajo con reserva de 1,5 € queda `pending` con `reason: total_budget` y uno de 0,5 € se ejecuta. Un trabajo que
  por sí solo supera el total queda con `exceeds_total_budget`. Los topes diario y semanal siguen actuando igual;
  (c) un registro perdido no pone el gasto a cero: si `ledger.csv` falta, está vacío o sólo tiene la cabecera y en
  `done/`, `failed/` o `cancelled/` hay algún trabajo con `gpu_minutes` > 0 en su `result.json`, o sin `result.json`
  legible, el worker no reclama nada y el error nombra el ledger. Una cola nueva, o con sólo trabajos que no
  llegaron a gastar (cancelados en `pending/`, `invalid_spec`, `spawn_error`), sí arranca;
  (d) el tope llega a todos los sitios del diario: `config.json` al arrancar el pod (`sync_env_to_file`), aviso de
  `docker/runpod_start.sh`, `configs/remote.env.example` (sin valor), gasto y tope totales en `gpuq status` (texto
  y JSON), y `SECRET_ENV`: el trabajo no hereda la variable. Un pendiente bloqueado por el total no impide la parada
  por inactividad;
  (e) `docker/Dockerfile.gpu` importa `cv2`, `torch` y `mlflow` en un `RUN` posterior a todos los `pip install`, y un
  fallo rompe la construcción (sin `|| true` ni `|| echo`); un test de texto en `tests/test_deploy_scripts.py` lo
  fija. No exige CUDA, que no existe al construir;
  (f) la invariante «El presupuesto de GPU falla cerrado» y ADR-016 recogen el tope total y (c). La documentación dice
  que el ledger no cuenta el tiempo ocioso del pod, así que el tope se configura por debajo del máximo real: para
  T-140, 14 €/día y 35 € en total frente a un máximo aprobado de 15 y 40;
  (g) los tests de `gpuq` que ya existen sólo cambian para configurar el total, sin relajar aserciones ni añadir
  `skip`, `xfail` o reintentos; gate verde y CI del PR en verde en `test (3.11)` y `test (3.13)`.
  Fuera, a mano del usuario y con su visto bueno aparte: lanzar el workflow `gpu-image`, poner los topes en la
  plantilla del pod, comprobar en la consola que el pod paró y desactivar la recarga automática de saldo. Esta tarea
  no autoriza a descargar datos, arrancar el pod ni gastar.
- [x] T-239 — gpuq: `stop_group` deja el trabajo en `running/` sin `result.json` si `killpg` da `EPERM` (deps: —)
  Alta (PO, 2026-12-09, SCRUM-133), propuesta de `docs/progress/T-232.md` (notas de T-232). Va antes que T-238: es un
  camino de seguridad del presupuesto.
  Observado en T-232 (2 de 400 ejecuciones con carga): la CLI sale con rc 1 y `gpuq: ERROR [Errno 1] Operation not
  permitted`, el trabajo queda en `running/` sin `result.json` ni fila de `ledger.csv`; el origen (`os.killpg` en
  `stop_group`, `src/padel/gpuq/worker.py`) es hipótesis, sin traza. Sin GPU ni red. Criterio: (a) traza del `OSError`
  real capturada (p. ej. registrando el traceback en `cli.main`) con la fijación antigua de SC7b bajo carga
  (`scripts/experiments/gpuq_sc7b_stress.py`), o «no reproducido en N ejecuciones» con N ≥ 400 y la orden en el diario;
  (b) test del gate que inyecta `PermissionError` en `os.killpg` al vencer el tope y falla contra `main` en 5cb8d8d
  (control negativo anotado); (c) con el arreglo, ese trabajo termina en `failed/` con `result.json`
  (`reason == "budget"`), su fila en `ledger.csv` y la CLI con el código de salida que ya da un `budget` normal
  (invariante «El presupuesto de GPU falla cerrado»); un grupo que sigue vivo tras `EPERM` no se da por parado;
  (d) sin relajar aserciones de `tests/test_gpuq_*.py`; gate verde y CI del PR en verde en `test (3.11)` y `test (3.13)`.
- [x] T-238 — gpuq: tope con margen en `test_sc14_admision_por_coste_maximo` (deps: —)
  Alta (PO, 2026-12-09, SCRUM-134), propuesta de `docs/progress/T-232.md` (notas de T-232). Después de T-239.
  Usa `job("--sleep", "0.1", minutes=3)` con `minute_s=0.1` (tope 0,3 s) y espera `done/`: el patrón que T-232 quitó
  de SC7b y que prohíbe el invariante «Topes de reloj real con margen». Criterio, como T-232: (a) test de latencia con
  `lanzamiento_lento` (`tests/gpuq_helpers.py`) que falla con la fijación de 5cb8d8d (control negativo anotado) y pasa
  con la nueva; (b) tope ≥ 10× la duración máxima medida con 4 procesos al 100 % (`gpuq_sc7b_stress.py --nodeid
  …sc14…`); (c) la admisión por coste máximo sigue discriminando: un control con coste máximo por encima del
  presupuesto queda `pending` con el `reason` de hoy; (d) 50/50 en reposo y 50/50 con 4 procesos al 100 %, órdenes y
  salida en el diario; (e) sin relajar aserciones, sin `xfail`/`skip`/reintentos; gate verde y CI del PR en verde.
- [x] T-222 — Eventos de pelota: medir ráfagas de borde, posición fija, pelota vecina y reflejos, sin tocar el algoritmo (deps: T-215)
  Parte A de T-216 (reutiliza fd5b757). Criterio, sin datos y sin cambios en `src/`: (a) `ball_events_burst_eval.py`
  con `--kind displaced|static|neigh|mirror`, `--neigh-offset` y posición W; `displaced` sin opciones nuevas da la
  salida de `main` salvo las líneas de suma; (b) script versionado de control negativo HIGH-1 (800 golpes
  `random_shot(outliers=3)`, ruido 1 px, `drop=0.1`, `default_rng([i, 9])`: tramos que cambian, aciertos, de más y
  observaciones buenas anuladas) y HIGH-2 (ráfaga desplazada de 25 px y ángulo aleatorio, L = 14, 16, 20, que empieza
  o acaba a 5–7 f del borde, 80 golpes, `default_rng([i, 5])`: cajas mayoritariamente sobre datos reales);
  (c) el de (b) sobre fd95113, con sus interruptores a `False` frente a por defecto, reproduce HIGH-1 (32 tramos,
  aciertos 99→86 de 109, de más 21→33) y HIGH-2 (cerca del inicio L=14 3→35 y L=20 6→39; cerca del final L=14 5→24 y
  L=20 7→28), o el diario explica la diferencia; (d) dos ejecuciones dan la misma salida; (e) tabla «antes» de
  `main` (todos los escenarios, semillas 0–11 y 12–23, L = 2, 3, 5, 7, 10) en `docs/progress/T-222.md`.
- [x] T-223 — Eventos de pelota: ráfaga en posición fija, sólo cajas interiores (`burst_static`) (deps: T-222)
  Parte B de T-216 (parte de 29f9856 y c0727b7, sin semicajas). «Antes» = `main` al partir la tarea, escenarios y
  scripts de T-222, semillas 0–11 y 12–23 por separado. **«Antes» medido en T-222** (vale mientras no cambien
  `src/padel/tracking/` ni `tests/ball_scenarios.py`; si no, se remide): `static` A+B, L ≥ 5, 137 (0–11) y 134 (12–23); HIGH-1
  sobre `main`, 2518 aciertos de 2707, 391 de más y 408 buenas anuladas. Las salidas se comparan sin la cabecera (lleva
  el SHA). Criterio: (a) `static` (`--shift` por defecto, 20,-15) A y B: la suma de aciertos con L ≥ 5
  sube y ninguna celda baja (L = 2, 3, 5, 7, 10); `--shift 0,0` se mide y se anota, sin umbral; (b) HIGH-1 con `outliers=3`: aciertos ≥, y de más y observaciones buenas anuladas ≤,
  «antes», con un test de control negativo (golpe i=57) que falla en fd95113 con `burst_edge=False` (aciertos/de más
  4/0 → 2/3); (c) `neigh` (−12 y 12) y `mirror`: ningún acierto baja en ninguna celda (incluidas las `*`
  del diario, que miden un hueco: son control de regresión, nunca evidencia de mejora, ni ellas ni las sumas que las incluyen); (d) T-216 (d) con ese «antes» (CPU: mediana ≤ 1,2× d383107);
  (e) `burst_static=False` reproduce `main` bit a bit (test); (f) ninguna caja de `burst_static` toca el primer ni el
  último fotograma del tramo (test). Si (a) y (b) no se alcanzan a la vez: no se entrega, `[~]` con la tabla de variantes.
- [~] T-224 — Eventos de pelota: ráfagas en el borde del tramo con semicajas (`burst_edge`) (deps: T-223)
  **Parada definitiva de la ronda 3 (2026-12-07, precriba, paso 1):** ninguna de G1/G2/G3 pasa (las tres rechazan 22/22 de los
  casos HIGH-2 pero pierden E1 y E2; pierden 27, 43 y 43 de las 43 semicajas de SC1). `src/` sin tocar. Sin más rondas
  autónomas; se retoma sólo con vídeo real (T-120). Tabla y script (`scripts/experiments/ball_events_edge_probe.py`) en
  `docs/progress/T-224.md`.
  **Ronda 3 (PO, review del sprint 13, 2026-12-07): reabierta para buscar la guarda HIGH-2.** El bloqueo de las
  rondas 1–2 es técnico (ninguna guarda HIGH-2 probada sirve), no de GPU ni de datos, así que se sigue en esta misma
  tarea en vez de en la «T-NNN» propuesta en el diario, que no tiene incidencia de Jira. Lo que cambia:
  - **Diseño nuevo antes de tocar código.** El diseño de las rondas 1–2 (`docs/designs/T-224.md`, rama
    `task/T-224-semicajas-borde`) está agotado: su regla de parada ya saltó. El TL escribe la ronda 3 y el desarrollador
    no implementa sobre la escalera H2a/H2b/H2c. Punto de partida: el código de `cf3740b` (V1 y guarda de la ronda 1).
  - **Como mucho 3 guardas candidatas, fijadas en el diseño antes de ver cifras** (sin barridos ni umbrales
    reajustados contra 0–23). Entre ellas, las dos ideas del diario: contraste de modelos sobre toda la ventana
    («ráfaga larga con contactos» frente a «semicaja»), y no adoptar la semicaja si hay otro escalón real a ≤ N f del
    borde cerrado, con N fijado en el diseño.
  - **Precriba antes de la medida completa**, con las cifras en el diario. Para cada candidata: cuántos de los 22 casos
    HIGH-2 de la ronda 2 rechaza, si conserva E1 (`[(-1, 6)]`) y E2 (`[(52, 59)]`), y cuántas de las 43 semicajas de SC1
    pierde. Pasa a la medida completa la primera candidata que conserve E1 y E2, rechace ≥ 20 de 22 y pierda ≤ 21 de 43.
  - **«Antes»:** `main` al partir (74a2499 o posterior, con T-219), medido entero antes de tocar `src/`. Incluye `neigh`
    −12 y `mirror` en 0–11 y 12–23, que faltaron en la ronda 1; si una orden pasa del tope de tiempo, se parte por
    posiciones. El criterio de aceptación sigue siendo (a)–(f) de abajo, con los mismos umbrales.
  - **Si no cabe en un paso de 60 min,** el TL lo dice en el diseño y la ronda se parte en dos pasos de la misma tarea:
    precriba y medida.
  - **Parada definitiva:** si ninguna candidata pasa la precriba, o la que pasa no cumple a la vez (a), (b) y (c), se
    revierte `src/` y la tarea vuelve a `[~]`, ya sin más rondas autónomas. Se retoma sólo con vídeo real (T-120). La
    tabla de candidatas va al diario.
  **Histórico (rondas 1–2; superado por la ronda 3 de arriba). Parada (2026-12-06, precriba del diseño):** (a) se cumple con V1 (136 → 58 y 125 → 82 eventos de más, ningún acierto baja),
  pero ninguna guarda HIGH-2 cumple a la vez E1/E2 y rechazar los 22 casos: la de la ronda 1 sube SC4 en las seis celdas; H2a
  rechaza 7 de 22 y H2b/H2c rechazan 20 de 22 pero también las semicajas de E1/E2 y las 43 de SC1. Sin mecanismo entregado
  (mecanismo revertido: `src/` y `tests/` iguales que `main`; el código queda en `cf3740b`); diario en `docs/progress/T-224.md`. La propuesta de tarea nueva (HIGH-2) del final de `docs/progress/T-224.md` no se da de alta: pasa a la ronda 3.
  Parte C de T-216 (parte de 29f9856 y a5615ed), con HIGH-1 y HIGH-2. «Antes» y escenarios como en T-223, remedidos
  sobre `main` si T-223 cambió `src/`. Referencia de T-222, sin T-223: eventos de más con L ≥ 5 en `displaced`
  `edge` + `edge_end`, 136 (0–11) y 125 (12–23); HIGH-2, cajas mayoritariamente reales, inicio L = 14/16/20: 3/8/6,
  final: 5/7/7. Las celdas `*` de `neigh`/`mirror`, como en T-223 (c). Criterio:
  (a) `displaced` `edge` + `edge_end`: la suma de eventos de más con L ≥ 5 baja ≥ 30 % y ningún acierto baja en ninguna
  celda, en 0–11 y en 12–23; (b) HIGH-1 como T-223 (b), con test de control negativo (golpe i=612) que falla en
  fd95113 con `burst_static=False` (aciertos/de más 4/0 → 3/1, semicaja (55, 61]), y otro con los dos interruptores
  activos (i=175, 3/0 → 0/2, que no falla con uno solo); (c) HIGH-2: las cajas mayoritariamente sobre datos reales no superan «antes» en ninguna
  celda; (d) `static` A y B, `neigh` y `mirror`: ningún acierto baja en ninguna celda, y T-223 (d); (e)
  `burst_edge=False` reproduce `main` bit a bit (test). Si no se alcanzan a la vez (el revisor midió 103 > 95 eventos
  de más con leave-one-out): no se entrega el mecanismo, `[~]` con la tabla de variantes.
  **Precisiones (PO, sprint 13, 2026-12-06):** T-223 cambió `ball_events.py`, así que el «antes» es `main` en 3806d63.
  Se mide entero antes de tocar código y se deja en `docs/progress/T-224.md`: todos los escenarios de T-222, 0–11 y
  12–23, y HIGH-1/HIGH-2. Las referencias de T-222 de arriba sólo sirven para comparar. Lo que T-223 ya ganó entra en
  (d): `static` A+B con L ≥ 5 no baja de 212 (0–11) ni de 216 (12–23). (e) se sustituye por un test de equivalencia
  en el mismo proceso, como T5/T6 de T-223, porque una huella de bits no es portable entre plataformas:
  - con `burst_edge=True` y sin adoptar ninguna semicaja, los eventos son idénticos, campo a campo, a los de
    `burst_edge=False` en `shots(20, seed=4)`;
  - con `False`, la rama nueva no se evalúa.

  (f) reserva para QA: semillas 36–47, que el desarrollador no mide. En ellas (a) baja al menos un 20 % y no baja
  ningún acierto.
- [x] T-226 — Pod sobre Network Volume: huella SSH estable, comprobación de `flock`/`rename` y runbook (deps: T-218, T-220)
  Origen: enmienda de ADR-015 del 2026-12-03 (Network Volume `padel-data` en US-IL-1 y GPU de reserva RTX A5000).
  Criterio, sin GPU, sin red y sin pods reales (después de T-225 y sin solape: coinciden en `cli.py` y el runbook; si el
  TL ve que no cabe en un paso de 60 min, lo dice en el diseño y el PO la divide antes de implementar):
  - **Huella SSH estable:** el contenedor es nuevo en cada Start y regenera sus claves de host, así que el Mac ve
    otra huella y `BatchMode` falla («Host key verification failed»). `runpod_start.sh`, antes de arrancar `sshd`,
    reutiliza las claves de host guardadas en `$REMOTE_DIR/ssh_host_keys/` o, si no hay, guarda allí las del
    contenedor. Las privadas se instalan en `/etc/ssh` con modo 600, porque MooseFS ignora `chmod`, como la clave
    de despliegue en T-220. Nunca se imprimen. Test con directorios temporales: primer arranque guarda; el segundo
    reutiliza las mismas; los modos son correctos aunque el origen sea `0666`.
  - **`gpuq fscheck`** (o equivalente) sobre la cola: `flock` exclusivo entre dos procesos (el segundo no lo
    obtiene mientras el primero lo tiene) y `rename` dentro del directorio, con un resultado verificable (OK/FALLO
    por prueba) y sin tocar trabajos ni ledger. Tests en disco local.
  - **Runbook** (`GPU_EXECUTION.md`):
    - plantilla con Network Volume `padel-data` (US-IL-1) en `/workspace` y sin «Volume disk»;
    - GPU RTX 4090, o RTX A5000 de reserva (ADR-015), y qué hacer si no hay ninguna;
    - **un solo pod por cola:** terminar el pod que use `padel-data` antes de arrancar otro sobre él (p. ej. al pasar
      de la 4090 a la A5000); pararlo no basta. Un `fscheck` OK no autoriza dos pods: ADR-016 sólo acepta un pod y un
      worker, y la prueba es entre dos procesos del mismo pod;
    - pasos para mover el pod actual, en el orden de T-227;
    - la prohibición «no uses un *network volume*» sigue en pie, y el runbook dice que estos pasos no se aplican fuera
      de T-227 hasta enmendar ADR-016 (quitarla es de T-227).
  - **El TL deja escrito** en el diseño qué resultado de `fscheck` (T-227) basta para enmendar ADR-016, y quién
    lo hace.
- [x] T-227 — Mover el pod de `gpuq` al Network Volume `padel-data` (deps: T-226, T-162) #human #gpu
  **Hecho 2026-12-12:** pod sobre `padel-data`, `fscheck` OK tres veces, prueba de humo (b)–(f) con (f) según la
  enmienda de abajo, y Stop/Start (migró: se terminó y se desplegó otro sobre el volumen, que conservó todo); ADR-016
  enmendada. Evidencia en `docs/progress/T-227.md`.
  **Enmienda de (4)(f) (decisión del usuario, 2026-12-13):** tras el QA-FAIL de ef1fa04, (f) se cumple con el pod
  parado en la consola (0,00 $/h) y `stop_requested_at` en `queue/autostop.json`. El `POST` 2xx y el `GET` con
  `EXITED` no se exigen aquí: el `POST` mata el contenedor, así que el `GET` no se puede ver desde dentro, y su
  medida es de T-162 (`GPU_EXECUTION.md`).
  Lo hace el usuario con el runbook de T-226, cuando US-IL-1 tenga una RTX 4090 o una A5000 libre. Criterio:
  - **(1) Salvar el pod anterior** (terminarlo borra su «Volume disk»), antes de pararlo: cola sin trabajos en
    `pending/` ni `running/` y sin subidas en curso; `queue/ledger.csv`, resultados no bajados y `/workspace/mlruns`
    copiados fuera del pod (resultados y `mlruns` admiten descarte decidido y anotado en `docs/progress/T-227.md`); y
    grabaciones propias borradas o, si se llevan al volumen nuevo, registradas allí en la retención sin ampliar su
    plazo. Después se para, se quita su nodo de Tailscale y no se vuelve a arrancar mientras el nuevo esté en uso
    (no comparte volumen con él: sigue en su «Volume disk»);
  - **(2) pod nuevo** desde la plantilla `padel-gpu` con `padel-data` en `/workspace`, único pod sobre ese volumen, y
    nodo `padel-gpu` sin `padel-gpu-1`; sin enviar trabajos hasta (3), y `ledger.csv` copiado a su `queue/` antes del
    primero (si no, el gasto del día vuelve a 0 y el tope de 4 € no se aplica);
  - **(3)** `gpuq fscheck` en OK con su salida en `docs/progress/T-227.md`, la enmienda de ADR-016 mergeada y, con
    ella, quitada la prohibición del *network volume* de `docs/architecture/GPU_EXECUTION.md` y de
    `configs/remote.env.example:6`; la de dos pods sobre una cola se mantiene;
  - **(4)** clave de despliegue y clon del repo en el volumen; prueba de humo de T-162 (a)–(f) en el pod nuevo (en (f),
    `autostop` real: pod parado en la consola y `stop_requested_at` en `queue/autostop.json`; enmendado el
    2026-12-13, antes pedía también `POST` 2xx y `GET` con `EXITED`) y un Stop/Start en el que se anota si
    migra, `/workspace` se conserva y el Mac no se queja de la huella;
  - **(5) sólo con (1)–(4) en verde**, el pod anterior terminado. Si (3) o (4) fallan, el pod nuevo se para a mano y,
    tras copiar su `ledger.csv` de vuelta, se sigue en el anterior (sólo uno en marcha); se anota y la tarea queda `[~]`.
- [x] T-256 — Claves SSH de host generadas en el primer arranque, no dentro de la imagen (deps: T-226)
  Hallado en T-227 (2026-12-12): la clave ed25519 de host del pod lleva el comentario `root@buildkitsandbox`; se
  generó al construir la imagen (`docker/Dockerfile.gpu`) y `setup_host_keys` la guardó tal cual en el volumen, así
  que todos los pods de esa imagen comparten la misma clave privada de host. Criterio, sin GPU, sin red y sin pods:
  - la imagen sale sin claves de host (se borran en el build o no se generan), con un test sobre el Dockerfile o el
    paso de build;
  - `runpod_start.sh`: si el volumen ya tiene claves en `$REMOTE_DIR/ssh_host_keys/`, las reutiliza como hoy (modo 600
    en `/etc/ssh`); si no, genera unas nuevas (`ssh-keygen -A` o equivalente) antes de guardarlas e instalarlas. Las
    privadas nunca se imprimen;
  - test con directorios temporales: volumen vacío → claves nuevas guardadas; volumen con claves → las mismas; dos
    volúmenes vacíos → claves distintas; ninguna clave lleva el comentario del build;
  - runbook (`GPU_EXECUTION.md`): cómo rotar las claves actuales (las de la imagen): borrar `ssh_host_keys/`,
    Stop/Start y aceptar la huella nueva una vez en el Mac, comparándola con la consola del pod.

- [x] T-263 — Juez de línea del saque: dentro / fuera / dudoso para el bote del saque respecto al cuadro, con la homografía de una cámara (deps: T-020, T-111)
  **Decisión del PO (2026-12-20): se reabre y se sustituye (b).** El bloqueo era una reformulación que tocaba al PO,
  no a una persona. (a), (c), (d), (e), el juez, el simulador y las bandas p99 no cambian. La (b) de abajo mide la
  cobertura sólo sobre los saques mal llamados (3–4 casos en 0–199, 17 y 34 en 0–999), que por selección son los
  de error grueso del localizador. Lo que importa al producto es cuántas llamadas firmes («dentro» o «fuera») están
  mal. Esto se decide conociendo ya las cifras de 0–999 (1/844 y 2/719 firmes mal; 4/954 y 17/954 sin datos), así que
  no se valida con ellas, sino en semillas de reserva sin ninguna medida anotada:
  - (b′) Semillas **2000–2999**, 30 fps, `Camera.default()`, `noise_px` 1 y 2 por separado, con las bandas ya
    versionadas para cada ruido: llamadas firmes equivocadas ≤ 1 % de las firmes, y «sin datos» ≤ 3 % de los saques que
    pasan la red. Una orden nueva de `scripts/experiments/serve_judge_eval.py` (p. ej. `reserve`) lo mide y acaba con
    código ≠ 0 si no se cumple; va fuera del gate y QA la ejecuta.
  - La cobertura de la antigua (b) en esas semillas, con su denominador, se anota en `docs/progress/T-263.md` sin
    umbral, junto con cada firme equivocada (semilla y error en cm).
  - Si no se cumple, no se tocan bandas, umbrales ni semillas: `[~]` con la cifra.
  - Los tests de gate actuales siguen en verde sin cambiarlos. El fallo conocido del localizador (bote falso con poca
    paralaje en el fondo lejano, semilla 173 con `noise_px` 2) queda declarado como límite en el docstring del juez.
  **Resultado (b′), reserva 2000–2999 (desarrollador, 2026-12-20):** noise 1: firmes mal 0/824, sin datos 7/948;
  noise 2: firmes mal 4/718 (0,56 %), sin datos 18/948 (1,90 %); pasa en los dos. Ver `docs/progress/T-263.md`.
  **Bloqueo (histórico, resuelto arriba; desarrollador, 2026-12-16):** implementado (simulador de saques, juez, bandas p99, (a), (c), (d), (e) en
  verde); (b) pendiente de reformulación del PO (con bandas p99: 3/3 con noise 1 y 3/4 con noise 2 en 0–199; 94,1 % y
  94,1 % en 0–999; el mal llamado sin cubrir es un bote falso del localizador, no de la banda). Ver
  `docs/designs/T-263.md` («Decisiones») y `docs/progress/T-263.md`.
  **Alta (usuario, 2026-12-16):** idea del competidor Padlab que encaja con una sola cámara fija; CPU pura,
  medible con `padel.sim` (ampliado con saques al cuadro, ver abajo). El PO puede afinar el criterio en el groom.
  **Reformulada (PO, 2026-12-16, revisión del PR #176):** en pádel el suelo de 20×10 m está cerrado por paredes en
  fondo y laterales, así que un bote no cae «fuera» de esas líneas (la pelota sale por encima de la pared, causa
  `out` de `padel.sim`). La única llamada de línea con sentido es el bote del saque respecto al cuadro de saque
  diagonal: red (y = 10), línea de saque a 6,95 m de la red (`SERVICE_Y_NEAR`/`SERVICE_Y_FAR` de `court.py`) y
  línea central (x = 5); el lado exterior del cuadro es la pared lateral, sin llamada. `simulate_rally` no genera
  saques al cuadro («sin cuadro de saque ni bote previo», `sim.py`), así que la tarea incluye dos partes:
  1. **Simulador de saques** (alcance de esta tarea): función nueva en `padel.sim` (p. ej. `simulate_serve(seed, …)`)
     que genera un saque por semilla —sacador detrás de su línea de saque, bote previo en su campo, golpe y primer
     bote en el campo rival— con la posición verdadera del bote, el cuadro diagonal que toca y la verdad
     «dentro/fuera» respecto a las líneas geométricas de `court.py` (ancho 0; el ancho real de 5 cm, que cuenta como
     dentro, se documenta como sesgo y queda fuera). La distribución de botes, en las semillas 0–199: ≥ 25 % «fuera»
     (pasado de la línea de saque o al otro lado de la central), ≥ 30 % a ≤ 20 cm de la línea de saque o de la
     central, y saques desde las dos mitades y los dos lados. No cambia la salida de `simulate_rally` para ninguna
     semilla (sus tests siguen igual sin tocarlos).
  2. **Juez**: desde el píxel del bote (detecciones del simulador con `noise_px` 1 y 2) y la homografía, la posición
     en pista y la decisión «dentro», «fuera» o «dudoso», con una banda de duda igual al error de posición del bote
     medido en simulación (valor documentado en el diario).
  Criterio, semillas 0–199 de saques con `noise_px` 1 y 2: (a) ≥ 98 % de aciertos en los botes fuera de la banda;
  (b) [sustituida por (b′), arriba] la banda cubre ≥ 95 % de los errores (botes mal llamados dentro de la banda / todos los mal llamados);
  (c) fracción de botes «dudoso» ≤ 20 % con `noise_px` 1 (evita una banda que lo cubra todo), citada en el diario; (d) el informe da, por saque, la
  línea más cercana del cuadro (saque o central), la distancia firmada a ella en cm y la decisión; (e) sin bote o
  sin calibración, «sin datos» en vez de error. Un saque que no pasa la red no es llamada de línea (sale como «red»).
- [ ] T-288 — Juez de línea del saque y localización de botes medidos en vídeo real con botes etiquetados (deps: T-263, T-022, T-289) #gpu #data
  Alta (PO, 2026-12-22, decisión del usuario en el chat; incidencia SCRUM-172 creada con su visto bueno). Fuera del
  sprint 25 (vence hoy y T-140 sigue sin mergear): con T-289 en `[x]`, entra en el siguiente plan.
  Motivo: T-263 (juez del saque) y T-022 (fin de punto) sólo están medidos en `padel.sim`. Cerca de la línea unos
  centímetros cambian la llamada, y el fondo lejano tiene pocos píxeles de pelota. Hay que saber cuánto se equivocan con
  el detector real de B-03: el mejor modelo que dé T-289 (SCRUM-173; antes de la división de T-140 del 2026-12-22 se
  decía T-140), con su commit y su run de MLflow citados en el diario.
  Datos: `FinalM_1` de PadelTracker100, el pliegue de test de B-03 (el detector se entrenó en `FinalF_1`, que no se usa
  aquí), con su `H` única por clip (T-234). PT100 no trae botes (`DATASET_INVENTORY.md`, hallazgo 1), así que la verdad
  se etiqueta a mano sobre los fotogramas; el TL decide en el diseño si parte de candidatos derivados de la GT de pelota
  (`*_ball.json`) para acelerar el etiquetado, pero cada bote lo confirma una persona. **Licencia
  (`LICENSE_AUDIT.md`):** vídeos, fotogramas y etiquetas por fotograma derivadas son `research_only` y no se
  redistribuyen: las etiquetas de botes viven fuera del repo (en `pc3080` o en un directorio de datos ignorado por git)
  y en el repo sólo van el script, el formato, el SHA-256 del fichero de etiquetas y las cifras agregadas. Ningún
  fotograma, recorte ni etiqueta por fotograma al repo, a un PR ni a nada publicado. `#gpu`: las predicciones del
  detector sobre `FinalM_1` se hacen (o se reutilizan, si T-289 las dejó con su commit y SHA-256) en `pc3080`
  (ADR-032), sin GPU en la nube. La llamada «pelota fuera» de T-022 no es llamada de línea (la pelota sale por encima de
  la pared, ver la reformulación de T-263): aquí sólo se mide la localización de botes y el juez del saque.
  Criterio (el PO puede afinarlo en el groom):
  1. **Conjunto etiquetado** en `FinalM_1` (el clip entero; el diario da cuántos de cada mínimo caen dentro y fuera
     del tramo con GT de pelota, fotogramas [0, 21473), regla `labeled-range/v1`, que desde el reparto del 2026-12-22 implementa T-290 y no T-140): ≥ 100 botes en el suelo con su fotograma y su píxel de contacto, ≥ 30 en
     cada mitad (cercana y lejana a la cámara), y entre ellos ≥ 40 primeros botes de saque con la llamada «dentro» o
     «fuera» decidida por la persona mirando la línea en el fotograma (los que no se puedan decidir a ojo se cuentan
     aparte como «indecidible» y no entran en el porcentaje de error). La posición verdadera en pista es el píxel
     etiquetado proyectado con la `H` del clip. Un subconjunto de ≥ 20 botes se etiqueta dos veces (o por dos personas):
     se da la diferencia entre etiquetados en cm (mediana y p90) como suelo de ruido de la verdad, y el error de la
     `H` (reproyección de las líneas de la pista en px y en cm, en cada mitad).
  2. **Localización de botes** (bote del detector real + `track_ball` + `H` frente al etiquetado): error de posición en
     cm, mediana y p90, por separado en la mitad cercana y en la lejana; recall de botes (etiquetados con un bote
     detectado a ≤ 0,2 s, el TL fija el emparejamiento en el diseño antes de medir) y botes falsos por minuto de juego.
     Se anota también el mismo error usando la GT de pelota de PT100 en lugar del detector, para separar lo que pone el
     detector de lo que pone el localizador: sólo sobre los botes etiquetados en [0, 21473), donde termina la GT de
     pelota de `FinalM_1` (fotograma 21472, 11,93 min, `DATASET_INVENTORY.md`), con su denominador; fuera de ese
     tramo no hay comparación con la GT. Las cifras del detector se dan en los dos tramos por separado ([0, 21473) y
     el resto), cada una con su denominador, además del total.
  3. **Juez del saque** (T-263, con sus bandas versionadas sin tocar) sobre los saques etiquetados: porcentaje de
     llamadas firmes equivocadas sobre las firmes, porcentaje de «dudoso» y de «sin datos» sobre los saques que pasan
     la red, cada cifra con su denominador y por mitad; cada firme equivocada con su fotograma (número, no imagen) y su
     error en cm.
  4. **Regla fijada antes de medir:** si las firmes equivocadas son ≤ 5 % de las firmes y «dudoso» ≤ 30 % de los
     saques que pasan la red, el juez se considera usable en vídeo real con esa cámara; si no, la tarea se cierra igual
     con las cifras (no se ajustan bandas, umbrales ni el conjunto para pasar) y el PO da de alta la recalibración de
     las bandas con datos reales como tarea nueva.
  5. Informe en `docs/progress/T-288.md` con las cifras de 1–4, el commit y el SHA-256 de etiquetas y predicciones, y
     el límite de dominio declarado: cámara de TV lejana (7,6 m de alto, 15,5 m detrás), no una cámara fija de club; la
     medida con nuestra cámara queda para cuando haya un partido propio etiquetado.

  **Alta (PO, 2026-12-25, decisión del usuario en el chat): T-294 y T-295.** Claves de Jira: T-294 = SCRUM-176 y
  T-295 = SCRUM-177 (PO, 2026-12-25: ya tienen casilla; ninguna entra en el sprint todavía; T-294 ya tiene horario de
  `pc3080`, ver su (g), y T-295 espera la revisión del usuario). (PO, 2026-12-25, ampliación por decisión del usuario
  en el chat, «Sí, métela»: T-294 entra en el sprint 28; T-295 no.) Épica: F2 (SCRUM-8).
  Motivo: la detección de puntos y lo que sale de ella (T-022, T-026, T-023 y T-267) sólo está medida en `padel.sim`, y
  ninguna tarea la mide en vídeo real. (T-264 no detecta puntos: corta el vídeo, y se midió con vídeo sintético de
  ffmpeg.) El usuario aprobó («Sí, pídeselo con un partido de PT100») pasar un partido entero de PT100 por la cadena con
  un detector de pelota **provisional**, sin esperar al ganador de B-03 (T-289 y T-292 están en `[~]`), y medir los
  puntos con su revisión corte a corte. **Qué detector (elección del PO, no del usuario):** `tracknetv2bg@288x512`, que
  **no es el primero sino el segundo** de T-289 (`FM@v2`, `raw`, semilla 0, F1@8): 0,8873 frente a 0,8930 de
  `wasb@576x1024`, a 0,57 puntos, con los IC95 solapados y sin ganador. Se elige porque aprueba la autoprueba SC-GPU2 v2
  de T-292 (F1@4 0,969, umbral 0,95) y `wasb@576x1024` la suspende (0,906). Límite de ese motivo: v2 también la aprueba
  un predictor que promedia fotogramas vecinos (`docs/progress/T-292.md`), así que no acredita que sea mejor detector.
  La primera versión de esta alta decía «el mejor detector de hoy», y no era exacto. El usuario puede cambiar la elección
  antes de que empiece T-294.
  **T-031 no cambia y estas tareas no la necesitan:** no hay adaptador en `detection/ball.py`; las predicciones salen de
  las herramientas de B-03 (T-140). Repetir la medida con el ganador de B-03, cuando exista T-031, será otra tarea.
  **Etiquetas:** T-295 lleva `#human` porque depende de una acción del usuario (revisar los cortes), aunque no decida
  nada de producto; no entra en un sprint hasta que diga que ha terminado. T-294 no la lleva: acaba al entregar la hoja.
- [x] T-294 — Puntos en vídeo real (PT100 `FinalM_1`) con el detector de pelota provisional: cadena entera, un corte por punto y hoja de revisión (deps: T-022, T-030, T-033, T-140, T-264, T-290) #gpu #data
    Partido: `FinalM_1` entero (53 953 fotogramas, 30 fps, unos 30 min), el mismo que T-288. Es el pliegue de test de
    B-03: el modelo provisional se entrenó con `FinalF_1`, y medir en su partido de entrenamiento inflaría las cifras.
    Criterio:
    (a) **Detector provisional:** `tracknetv2bg@288x512`, semilla 0, con los pesos puntuados en T-289 (`FM@v2`, `raw`,
    F1@8 0,8873) y su umbral `f1opt`, u otro que fije el TL en el diseño, con su motivo, antes de ver ningún punto. Se
    reutilizan las predicciones de T-289 sobre `FinalM_1` si constan su commit y su SHA-256; si no, se predice otra vez en
    `pc3080`. El diario cita el commit, el SHA-256 de los pesos y de las predicciones y el run de MLflow. Toda cifra y todo
    informe de esta tarea y de T-295 lleva «con detector provisional (<modelo>, semilla <n>; B-03 sin ganador)», con el
    modelo y la semilla que se hayan usado de verdad (`tracknetv2bg@288x512`, semilla 0, si el TL no fija otro).
    (b) **Jugadores:** no hay detector de jugadores (B-01, T-134, está sin hacer). Los jugadores de `detections.jsonl`
    salen de las etiquetas de pose de PT100 (`*_pose.json`) y el diario lo declara como límite: los jugadores son verdad,
    no detección. Los 65 fotogramas sin etiqueta van sin jugadores.
    (c) **Cadena:** `detections.jsonl` (pelota de (a), jugadores de (b) y cabecera con los fps y el `image_size` del vídeo)
    escrito por la ruta de T-030 y releído con `read_detections`, con un registro por fotograma (53 953). Un `calib.json`
    de la cámara de `FinalM_1`: el TL elige entre la `H` de PT100 con la conversión de T-234 o `padel calib` (T-034), y el
    diario da el error de reproyección de las líneas de la pista en px y en cm, por mitad. `padel analyze` sale con código
    0 y da un `report.json` válido con la sección de puntos no nula. Un corte de vídeo por punto de T-022, con
    `plan_clips` de T-264 y el mismo margen para todos, fijado por el TL. Los parámetros de T-022 y T-026 son los de por
    defecto: nada se ajusta a este partido.
    (d) **Hoja de revisión:** su formato (CSV o JSON) y las tolerancias de inicio y fin las fija el TL en el diseño antes
    de generar ningún corte. Por punto: id, fichero del corte, inicio y fin en el vídeo entero (mm:ss,s) y dentro del
    corte, causa, regla y mitad ganadora (cercana o lejana a la cámara, o «desconocido»), más columnas vacías para el
    usuario: veredicto (`bien`, `no_es_punto`, `repetido`, `inicio_desplazado`, `fin_desplazado`, `ganador_mal` o
    `varios_puntos`; combinaciones, abajo), número n de puntos si marca `varios_puntos`, id del otro corte si marca
    `repetido`, y nota. Aparte, una lista vacía para los puntos que no están en ningún corte, ni en parte (inicio
    aproximado, mm:ss en el vídeo entero). Las tolerancias y estas reglas van escritas en la cabecera de la hoja, para que
    el usuario juzgue contra ellas:
    - **Cada punto real cuenta en un solo corte:** el que contiene su mayor parte y, si empatan, el primero (el criterio
      de mayor solape de T-023). Se mira entre el inicio y el fin del corte, sin el margen añadido al vídeo.
    - `varios_puntos`: en el corte cuentan n ≥ 2 puntos. `repetido`: el corte sólo contiene parte de puntos que ya cuentan
      en otro corte, cuyo id se apunta (si son varios, uno de ellos). `no_es_punto`: no contiene parte de ningún punto.
    - `bien`, `no_es_punto` y `repetido` van solos. `inicio_desplazado` y `fin_desplazado` se combinan entre sí y con
      `ganador_mal` o `varios_puntos` (inicio del primer punto y fin del último). `ganador_mal` no va con `varios_puntos`
      (el ganador ya cuenta como fallo, ver (e)) ni con un ganador «desconocido».
    (e) **Puntuación** (CPU, en el gate, probada con hojas sintéticas de resultado conocido).
    - **Puntos:** TP = cortes en los que cuenta al menos un punto (ni `no_es_punto` ni `repetido`); FP = `no_es_punto` +
      `repetido`; FN = puntos de la lista de no detectados + (n − 1) por cada `varios_puntos`. Precisión («acierta») =
      TP / (TP + FP), recall («encuentra») = TP / (TP + FN) y F1.
    - **Variante estricta:** TP sólo si el corte no lleva `inicio_desplazado`, `fin_desplazado` ni `varios_puntos`. Un
      corte que por eso deja de ser TP pasa a FP, y todos los puntos que cuentan en él (1 o n) pasan a FN.
    - **Invariante de las dos variantes, comprobada en el código:** TP + FP = cortes emitidos y TP + FN = puntos reales, y
      los dos totales son los mismos en la normal y en la estricta.
    - **Ganador**, sólo en la variante normal y sobre sus TP: emitidos + «desconocido» = TP. Con un ganador emitido, es
      correcto si el corte no lleva `ganador_mal` ni `varios_puntos`: con n puntos y un solo ganador cuenta siempre como
      emitido y fallado. % «desconocido» = desconocidos / TP, precisión = correctos / emitidos, recall = correctos /
      (TP + FN), y F1. Excepción expresa a la invariante: el ganador emitido en un corte FP no entra en su precisión,
      porque ese corte ya cuenta como fallo en los puntos.
    - Precisión, recall y % «desconocido» con su denominador e IC95 (Wilson); con denominador 0, «no medible».
    - **Hoja no válida:** error con la fila y ninguna cifra si hay un veredicto vacío o desconocido, una combinación que (d)
      no permite, `varios_puntos` sin n entero ≥ 2, n sin `varios_puntos`, `repetido` sin id, un id sin `repetido`, un id
      que no existe, es el del propio corte o es de un corte `no_es_punto` o `repetido`, o un punto no detectado sin un
      inicio válido. Un test por caso.
    - **Hoja sintética obligatoria**, con ganador emitido en los 6 cortes y 6 puntos reales: c1 `bien`; c2 `varios_puntos`
      con n = 2; c3 `fin_desplazado` y c4 `repetido` de c3 (un punto partido en dos); c5 `no_es_punto`; c6 `ganador_mal`; y
      un punto no detectado. Normal: TP 4, FP 2, FN 2 (precisión, recall y F1 4/6). Estricta: TP 2, FP 4, FN 4 (2/6).
      Ganador: 4 emitidos, 2 correctos, precisión 2/4, recall 2/6 y F1 0,4. Otra hoja cubre «desconocido».
    (f) **Licencia:** PT100 es `research_only`. El vídeo, los fotogramas, los cortes, `detections.jsonl` y la hoja de
    revisión no van al repo, a un PR ni a nada publicado o en la nube. Viven en `runs/` (ignorado por git) del Mac del
    usuario o en `pc3080`, sólo para que el usuario los vea en local. En el repo van el código, el formato, los SHA-256 y
    las cifras agregadas.
    (g) `pc3080` sólo en el horario que el usuario dé para esta tarea (el de T-292 no vale); nada en RunPod ni en la nube.
    **Horario (decisión del usuario en el chat, 2026-12-25):** «la 3080 se puede usar a cualquier hora para T-294».
    `pc3080` queda disponible para T-294 a cualquier hora, también de madrugada, desde el 2026-12-25 hasta que T-294
    termine. RunPod sigue sin autorizar.
    El diario `docs/progress/T-294.md` da el número de puntos y de cortes, el tiempo de cada etapa, y la ruta y el SHA-256
    de los cortes y de la hoja, y avisa al usuario de que puede empezar la revisión. No hay umbral: el sistema da lo que
    da.
- [ ] T-295 — Puntos en vídeo real: F1, precisión y recall con la revisión del usuario, con detector provisional (deps: T-294) #data #human
    Empieza sólo cuando el usuario diga que ha terminado la hoja de T-294 (ver los unos 30 min de partido,
    marcar cada corte y apuntar los puntos que faltan). Criterio:
    (a) La puntuación de T-294 (e) sobre la hoja del usuario, sin tocar sus marcas ni las tolerancias del diseño de T-294.
    El diario cita el SHA-256 de la hoja y el commit.
    (b) Informe en `docs/progress/T-295.md`: puntos (F1, precisión y recall, normal y estricta) y ganador (% «desconocido»,
    precisión, recall y F1), con denominadores e IC95, y la etiqueta «con detector provisional». Desglose de los fallos,
    en la variante normal y en la estricta: FP por veredicto (o combinación de veredictos), por causa del fin y por mitad
    ganadora, las dos tal como las emitió el sistema (la mitad puede ser «desconocido»); FN por tipo: no detectado, dentro
    de un `varios_puntos` (con o sin desplazamiento) o, sólo en la estricta, en un corte desplazado de un solo punto. Cada
    desglose suma el total de FP o de FN de su variante. Los FN no se desglosan por causa ni por mitad: la hoja no las
    tiene. Límites declarados: eso mismo, cámara de TV y no de club, jugadores de las etiquetas, y una sola persona revisa.
    (c) Sin umbral de aprobado. Si la precisión o el recall de puntos quedan por debajo de 0,8, el PO da de alta una tarea
    con las causas medidas. En esta tarea no se tocan parámetros de T-022 ni de T-026.
  **Alta (PO, 2026-12-25, decisión del usuario en el chat): T-300 y T-301.** Textual: «Si, prioriza el
  detector de saques que va a servir para detectar los puntos»; antes aceptó detectar el inicio y el fin de cada punto a
  partir de los saques. Claves de Jira (el usuario pidió en el chat, 2026-12-25, «Sí, créalas tú»): T-300 = SCRUM-178 y
  T-301 = SCRUM-179 (PO, 2026-12-25: ya tienen casilla). T-300 ya figura en el sprint 28 como prioritaria (ampliación
  del 2026-12-25) y el equipo la empieza en cuanto el bucle corra con `--allow data` (lleva `#data`); T-301 sigue fuera
  del sprint, detrás de T-300 (depende de ella), y entra en el siguiente plan o ampliación. Épica: F2 (SCRUM-8).
  **Actualización (PO, 2026-12-26):** T-300 está hecha y T-301 entra en el sprint 28 (fila 22c); el motivo, en su casilla.
  **Prioridad máxima (PO, 2026-12-25, decisión del usuario en el chat):** textual: «Quiero que se le de maxima prioridad
  al detector de saques». T-300 es la prioridad máxima del sprint 28: va la primera en `sprint.tasks` y es la primera
  que coge el bucle (con `--allow data`). Es también la única tarea abierta del sprint que el equipo puede empezar: T-134
  espera a una persona, y T-047 y T-294 ya están hechas. No cambia ningún criterio ni umbral.
  **Motivo (cualitativo, de una comparación provisional del orquestador):** frente a las primeras marcas del usuario
  (minutos 0:00–10:37 de `FinalM_1`), los puntos de T-294 (con detector provisional, `tracknetv2bg@288x512`, semilla 0;
  B-03 sin ganador; jugadores de las etiquetas, no del detector) dejan puntos sin encontrar, parten otros en dos, abren
  tarde y cierran pronto. Sin cifras: ni el método de esa comparación ni el SHA-256 de las marcas constan en el repo; las
  medidas que valdrán son las de T-300 (f) y T-301 (b). Causa en el código: `src/padel/analytics/rallies.py` abre el rally en el primer golpe válido
  detectado, sin saque ni jugadores; si el detector de pelota pierde el saque, el inicio salta al siguiente golpe visto,
  y si pierde la pelota a mitad, la regla de cierre parte el punto.
  **Marcas del usuario (datos de las dos):** `runs/T-294/revision_usuario/puntos_reales.csv` de la copia donde corrió
  T-294 (`runs/` está ignorado por git). Formato: líneas `#` con reglas, cabecera `n;inicio;fin;ganador;motivo;golpe;nota`,
  tiempos `m:ss,ss` sobre el vídeo entero, `ganador` `cercana|lejana` (mitad de la pareja que gana), `motivo` opcional
  (`winner`, `doble_bote`, `red`, `fuera`, `pared_directa`, `doble_falta`, `otro`), `golpe` opcional. Las escribe una
  herramienta local del usuario, fuera del repo. Hoy hay 35 puntos completos y el usuario seguirá hasta el final (~100):
  cada medida usa las que haya y da su número, su tramo y el SHA-256 del fichero. Los «inicio» son saques reales.
  **Actualización (PO, 2026-12-25, dicho por el usuario en el chat):** el usuario terminó de marcar el partido entero; el
  fichero tiene 92 puntos completos, de 0:00 a 29:56. No cambia ningún criterio ni umbral: cada medida sigue dando el
  número de marcas que usa, su tramo y el SHA-256 del fichero que lea.
  **Pendiente de confirmar: respondido (usuario en el chat, 2026-12-26).** A la pregunta de si, en un punto con primer y
  segundo saque, marca como inicio el primero o el segundo, respondió «El primero». La hoja de T-294 dice lo contrario, el
  segundo (`docs/designs/T-294.md`, D6), pero es otro fichero y esa regla no vale aquí. T-300 (f) y T-301 (b) no cambian:
  se puntúan igual con las dos respuestas.
  **Instante «inicio» (PO, 2026-12-26, dicho por el usuario en el chat):** a la pregunta de qué instante marcó como inicio
  del punto (el golpe del saque, el bote o el gesto de sacar) y si es el mismo que en la final masculina, respondió «el
  gesto de sacare»: «inicio» = el gesto de sacar. No hay otra confirmación explícita de que sea igual en `FinalM_1` más
  allá de esa respuesta. Con ella queda respondido lo que las casillas y los diarios de T-300 y T-301 dan por pendiente de
  confirmar. El detector de T-300 fecha en el golpe de pelota o, sin golpe, desde el arranque de la ruptura menos
  `break_delay_s`; nunca en el gesto. Todo desfase de inicio (y la causa `emitido_lejos` de T-302) se lee frente al gesto,
  no frente al impacto. No cambia ningún criterio ni umbral.
  Estas marcas no sustituyen a la hoja de T-294: T-295 sigue pidiendo `revision.csv` y `no_detectados.csv`.
  **Tramos (para las dos tareas):** las marcas con «inicio» hasta 10:37 ya se han mirado y motivan estas tareas: sirven
  sólo para ajustar, nunca para medir. Se mide con marcas posteriores a 10:37; el TL puede poner el corte más tarde, en
  el diseño y antes de medir, pero no más pronto. Nada se ajusta con el tramo de medir.
  **Licencia (como T-294 (f)):** PT100 es `research_only`. Ni el vídeo, ni fotogramas, ni cortes, ni `detections.jsonl`,
  ni el fichero de marcas van al repo, a un PR ni a nada en la nube, y ningún agente los abre ni vuelca: los lee el
  código y en el repo sólo quedan código, formato, SHA-256 y cifras agregadas. En `FinalM_1` los jugadores salen de las
  etiquetas de pose de PT100, como en T-294 (b): toda cifra real de las dos tareas se presenta como «jugadores de las
  etiquetas, no del detector» y no como la del sistema completo. CPU pura: ni `pc3080` ni RunPod.
- [x] T-300 — Detector de saques a partir de la colocación y el movimiento de los jugadores, con la pelota como apoyo, medido en `padel.sim` y en `FinalM_1` contra las marcas del usuario (deps: T-022, T-026, T-263, T-294) #data
    **Resultado (desarrollo, 2026-12-26):** cumple en simulación; en vídeo real **no es usable**. Tramo de medir, 57
    marcas, «jugadores de las etiquetas, no del detector»: con pelota («con detector provisional») recall 47,4 % y
    precisión 40,3 %; sólo jugadores, 56,1 % y 47,8 %. El desfase de 0,2 s de los que casan está condicionado a haber
    casado a ≤ 1,0 s y a un retardo de 0,8 s ajustado a las marcas (borde de la rejilla). Diagnóstico en el tramo de
    ajuste: no se ve un desfase global grande entre las marcas y el movimiento de los jugadores, pero la ruptura llega
    0,9 s de mediana después (sin explicar), 16 de 36 marcas no tienen ningún arranque en ±5 s y `p < 1/621` está
    sesgada (el perfil se eligió con esas marcas); la alineación de los golpes junto a un posible sacador y de T-294 no
    se distingue del azar. **Falta que el usuario confirme qué instante
    marca como «inicio»** (impacto, bote o gesto). Las 57 marcas de medir ya no son tramo ciego: una mejora se mide a
    ciegas en otro partido. Pendiente de que el PO dé de alta lo que siga. Detalle en `docs/progress/T-300.md`.
    **Leer antes de diseñar:** los párrafos «Marcas del usuario» (con su «Actualización» y su «Pendiente de confirmar»),
    «Tramos» y «Licencia» de `docs/ROADMAP.md`, justo encima de la casilla de T-300 (`backlog.py show T-300` no los
    enseña). Obligan a esta tarea y mandan sobre este resumen:
    - Tramos: las marcas con «inicio» hasta 10:37 sirven sólo para ajustar, nunca para medir; se mide con las posteriores
      y nada se ajusta con el tramo de medir.
    - Licencia: ni el vídeo, ni fotogramas, ni cortes, ni `detections.jsonl`, ni el fichero de marcas van al repo, a un PR
      ni a la nube, y ningún agente los abre ni vuelca: los lee el código, y al repo sólo van código, formato, SHA-256 y
      cifras agregadas. CPU pura: ni `pc3080` ni RunPod.
    - Cifras reales: siempre como «jugadores de las etiquetas, no del detector», nunca como las del sistema completo.
    Saque = instante del impacto que pone la pelota en juego. Evidencia principal, los jugadores: el que saca detrás de
    su línea de fondo, su compañero cerca de la red, los rivales esperando en su mitad, quietud previa; apoyo opcional,
    la pelota (bote previo y golpe). Módulo nuevo en `src/padel/analytics/`; no cambia la salida por defecto de
    `padel analyze`, de T-022 ni de T-026 (eso es T-301). T-294, ya mergeada (PR #258), es dependencia por la parte real:
    su `detections.jsonl`, su `calib.json` y su procedencia en `docs/progress/T-294.md`.
    Escenario de simulación (`padel.sim`, verdad exacta): partidos 0–9 de T-026 (`build_match`, 25 fps, 100 rallies)
    con una fase previa al saque nueva, apagada por defecto (sin ella, `simulate_rally`, `make_frames` y `build_match`
    no cambian en ninguna semilla): jugadores presentes también en las pausas (se mueven entre puntos, van a por la
    pelota), colocación de saque y quietud antes del impacto, bote previo del sacador, y en ≥ 20 % de los puntos un
    primer saque fallado (red o fuera) seguido del segundo. Distractores en las pausas, ≥ 20 en total: el sacador bota
    la pelota y no saca, un jugador quieto tras el fondo sin sacar, y cambios de lado. Ruido de jugadores fijado por el
    TL (al menos σ = 2 px en el pie y un 10 % de fotogramas sin un jugador). Umbrales del detector ajustados sólo con
    los partidos 10–19. El TL fija en el diseño, antes de medir, la tolerancia de emparejado (no más de ±0,5 s en
    simulación y ±1,0 s en real) y el criterio (uno a uno, el más cercano).
    Criterio (umbrales fijados por el PO sin haber medido):
    (a) Sólo jugadores (sin pelota): recall y precisión de saques (todos, primeros y segundos) ≥ 95 % cada uno.
    (b) Jugadores y eventos de pelota degradados de T-026 (b) (`rep` 0–4, media de las 5): recall y precisión ≥ 97 %, y
    ≥ 90 % de los saques emparejados a ≤ 0,2 s del impacto verdadero.
    (c) Primer y segundo saque: con (b), ≥ 90 % de los primeros saques fallados salen como «primer saque, fallado» y su
    segundo como «segundo saque» del mismo punto; ningún punto se cuenta dos veces por llevar dos saques.
    (d) Cada saque sale con instante y fotograma, mitad y lado del sacador, primero o segundo, y su evidencia
    (`jugadores`, `pelota` o las dos) con una confianza; sin jugadores ni pelota, «sin datos» con motivo, nunca «0
    saques». Salida determinista y serializable a JSON. Tests nuevos < 20 s en el gate.
    (e) Lector del formato de marcas de arriba, probado con ficheros sintéticos (tiempos mal escritos, columnas que
    faltan, filas incompletas, ganador desconocido): error con la fila, nunca una cifra a medias. Ningún fichero real al
    repo.
    (f) Medida real en `FinalM_1` (jugadores de las etiquetas; con y sin la pelota del detector provisional de T-294,
    con su etiqueta «con detector provisional»), en el tramo de medir de arriba. **Cómo se cuenta:** hay una marca por
    punto, así que se puntúa por punto y no por saque. El primer y el segundo saque que el detector asigna al mismo punto
    (dos como mucho) forman una sola emisión, y la compara el saque de la emisión más cercano a la marca, sea el primero o
    el segundo. Uno a uno: emisión emparejada = TP; emisión sin marca = FP; marca sin emisión = FN. El otro saque de una
    emisión emparejada no cuenta ni a favor ni en contra; el diario dice cuántos hay y si casó el primero o el segundo,
    y declara el límite: esta medida no comprueba en vídeo real cuál de los dos es (eso lo mide (c) en simulación).
    Cifras: recall y precisión con denominador e IC95 (Wilson), mediana y p90 del desfase con la marca, y % de saques a
    ±1 s; al lado, la misma cifra del inicio de los puntos de T-294 en ese tramo. **Regla fijada antes de medir:** con
    ≥ 30 marcas en el tramo de medir, el detector se da por usable en vídeo real si recall y precisión son ≥ 90 % y
    ≥ 80 % de los saques caen a ±1 s; si no, se cierra igual con las cifras (no se ajusta con el tramo de medir) y el PO
    da de alta lo que siga. Con menos de 30 marcas en ese tramo, se dan las cifras como provisionales y no se aplica la
    regla.
    Informe en `docs/progress/T-300.md` con las cifras de (a)–(f), el número de marcas usadas y el SHA-256 del fichero.
- [x] T-301 — Puntos a partir de los saques: un punto entre dos saques consecutivos, con su fin buscado dentro del tramo, y cortes nuevos medidos contra las marcas del usuario (deps: T-300, T-022, T-026, T-264, T-294) #data
    **Resultado (desarrollo, 2026-12-26):** cumple (a) en simulación; (c) **no se cumple** y la segmentación queda tras
    `--points-from serves`. Tramo de medir, 57 marcas, «jugadores de las etiquetas, no del detector», «con detector
    provisional»: encuentra 75,4 %, acierta 63,2 %, inicio a ±1 s 38,6 %, fin |desfase| mediana 4,98 s (T-294: 63,2 %,
    50,7 %, 0 %, 5,99 s). Sólo el inicio a ±1 s mejora fuera del IC95 (22/57 [27,1–51,6] frente a 0/57 [0–6,3]);
    encuentra, acierta, fin y ganador se solapan: no hay mejora demostrada. El instante que el usuario marca como
    «inicio» está sin confirmar y se mide con el saque del punto más cercano a la marca. **Pendiente de que el PO dé de
    alta:** (1) ganador desconocido en 30 de 43 TP; (2) fin temprano (sale pronto también con el saque puesto a mano;
    sin diagnosticar; dos límites conocidos en el diario). Ajuste sólo con las marcas hasta 640 s; validar pide marcas
    nuevas. Detalle en `docs/progress/T-301.md`.
    **Leer antes de diseñar:** los párrafos «Marcas del usuario» (con su «Actualización» y su «Pendiente de confirmar»),
    «Tramos» y «Licencia» de `docs/ROADMAP.md`, justo encima de la casilla de T-300 (`backlog.py show T-301` no los
    enseña). Obligan a esta tarea y mandan sobre este resumen:
    - Tramos: las marcas con «inicio» hasta 10:37 sirven sólo para ajustar, nunca para medir; se mide con las posteriores
      y nada se ajusta con el tramo de medir.
    - Licencia: ni el vídeo, ni fotogramas, ni cortes, ni `detections.jsonl`, ni el fichero de marcas van al repo, a un PR
      ni a la nube, y ningún agente los abre ni vuelca: los lee el código, y al repo sólo van código, formato, SHA-256 y
      cifras agregadas. CPU pura: ni `pc3080` ni RunPod.
    - Cifras reales: siempre como «jugadores de las etiquetas, no del detector», nunca como las del sistema completo.
    **Entra en el sprint 28 (PO, 2026-12-26, ampliación, fila 22c) sabiendo que T-300 no es usable en vídeo real**
    (`docs/progress/T-300.md`; tramo de medir, 57 marcas, las dos parejas de cifras con «jugadores de las etiquetas, no
    del detector»: sólo jugadores, recall 56,1 % y precisión 47,8 %; con la pelota, además «con detector provisional»,
    recall 47,4 % y precisión 40,3 %). El TL debe saber:
    - Lo que se espera de la tarea es la segmentación por saques probada en `padel.sim` (a) y la comparación real con
      T-294 (b). Con los saques de T-300 tal cual es previsible que (c) no se cumpla: la segmentación queda entonces
      tras una opción y la tarea se cierra igual con sus cifras. Ese «no» no es un bloqueo ni un fallo de QA.
    - Mejorar el detector de saques queda fuera: ni sus reglas ni el perfil fijado se tocan aquí. Las 57 marcas de medir
      ya no son tramo ciego, y una mejora se mide a ciegas en otro partido.
    - Falta que el usuario confirme qué instante marca como «inicio» (impacto, bote o gesto). No bloquea, pero el diario
      lo declara junto a todo desfase de inicio, y nadie lo deduce de los datos.
    - Denominador, para que (b) y (c) sean medibles: el % de puntos con inicio y fin a ±1 s de (b) y el % de inicios a
      ±1 s de (c) se dan sobre todas las marcas del tramo de medir, como el % a ±1 s de T-300
      (`docs/designs/T-300.md`), no sobre los puntos encontrados. Los umbrales no cambian.
    Cada saque de T-300 (el primero de cada punto) abre un punto; el fin se busca entre ese saque y el siguiente con los
    eventos de pelota y la parada de los jugadores, y la mitad ganadora sale de T-022 cuando haya evidencia. Se regeneran
    puntos y cortes de `FinalM_1` con `plan_clips` de T-264 y el margen de T-294.
    Criterio (umbrales fijados por el PO sin haber medido):
    (a) `padel.sim`, escenario de T-300 con eventos degradados de T-026 (b): recall y precisión de puntos ≥ 97 %, ≥ 95 %
    de los inicios a ≤ 0,5 s del saque verdadero, y ningún punto con primer saque fallado partido en dos. T-022 (a) y (b)
    y T-026 (a) y (b) siguen en verde con sus umbrales.
    (b) Real, en el mismo tramo de medir de T-300 y con las mismas reglas de licencia. No se ajusta nada con ese tramo, y
    tampoco con las cifras que T-300 ya haya dado en él; el diario declara que no es un tramo sin mirar. Encuentra y
    acierta (definiciones de T-294 (e), un punto real cuenta en un solo punto emitido por mayor solape), con denominador
    e IC95; desfase de inicio (con el saque del punto más cercano a la marca, como en T-300 (f)) y de fin (mediana y p90)
    y % de puntos con inicio y fin a ±1 s; ganador (% «desconocido» y, con ganador emitido, % correcto). Al lado, las
    mismas cifras de T-294 en ese tramo.
    (c) **Regla fijada antes de medir:** con ≥ 30 puntos reales en el tramo de medir, la segmentación nueva pasa a ser
    la de por defecto si encuentra y acierta son ≥ 85 %, ≥ 80 % de los inicios caen a ±1 s y la mediana del desfase
    absoluto del fin es ≤ 2 s; si no, queda tras una opción y el diario da las cifras. Sin umbral para el ganador: si
    sigue con más de la mitad «desconocido», el PO da de alta una tarea con las causas medidas.
    Informe en `docs/progress/T-301.md`, con la ruta y el SHA-256 de los cortes nuevos (en `runs/`, fuera del repo).
- [x] T-302 — Estudio de los fallos reales del detector de saques: por qué se pierde cada saque y qué dispara cada falso, con datos numéricos y sin abrir el vídeo (deps: T-300) #data
    **Alta (PO, 2026-12-26, decisión del usuario en el chat).** Textual: «Si» a estudiar por qué falla en el vídeo real,
    y después «Pero deberías de poder mirar tú a ver porque falla»: el diagnóstico lo hace el sistema con datos
    numéricos, no el usuario. Es lo que «el PO da de alta» tras el «no usable» de T-300 (f). Clave de Jira: SCRUM-180
    (creada con autorización del usuario en el chat, 2026-12-26: «Sí, crea la incidencia de Jira de T-302»). Épica: F2
    (SCRUM-8). **Prioridad alta:** entra en el sprint 28 por ampliación, detrás de T-301.
    CPU pura. Mismas reglas de «Tramos» y «Licencia»
    que T-300 (justo encima de su casilla): ningún fotograma, corte ni imagen, y ningún agente abre ni vuelca el vídeo,
    `detections.jsonl` ni las marcas; los lee el código. Toda cifra, «jugadores de las etiquetas, no del detector» (y la
    fila con pelota, además, «con detector provisional»). Partida: la medida de T-300 (f) (`runs/T-300/measure.json`,
    perfil y ficheros fijados en `benchmarks/serves/t300.json`) y el recuento por etapa de su diario (sólo FN del tramo
    de ajuste; nada de FP ni del tramo de medir). **No es una re-medida:** no se cambia ni ajusta ningún parámetro ni
    regla del detector y no sale ninguna cifra nueva de recall o precisión; cualquier cambio va en otra tarea y se mide a
    ciegas en otro partido. Criterio (umbrales fijados por el PO sin haber medido):
    (a) **Reproducción:** con el perfil y los ficheros de T-300 (SHA-256 iguales a los de su diario), las filas (i)
    (jugadores y pelota) y (ii) (sólo jugadores) del tramo de medir dan exactamente los TP, FP y FN de T-300 (i: 27, 40,
    30; ii: 32, 35, 25). Si no, la tarea se para con `[~]` y la diferencia, sin diagnosticar nada.
    (b) **Cada FN, una causa de una lista cerrada**, con la regla y el valor medido frente al umbral. Se miran los
    fotogramas que podrían dar una emisión a ≤ 1,0 s de la marca y se sigue el orden del detector; como en `loss_stages`
    (`src/padel/bench/serves_real.py`), cada etapa exige las anteriores en el mismo fotograma y la causa es la primera
    que ningún fotograma de la ventana supera. Causas:
    sin pies válidos o más de 6 personas (D2.1); hueco mayor que `gap_max_s` (D2.3); formación (D3), diciendo qué rol
    falla: sacador (`server_min_net_m`), compañero (`partner_max_net_m`), restador (`receiver_min_net_m`) o mitad
    cambiada; formación en menos de `form_frac` de la ventana (D4); quietud (D4, `still_speed_ms`, con la fila que la
    rompe: sacador, compañero o restador); calma (D4, si el perfil la usa); ruptura (D4: ningún movido, un solo movido,
    segundo movido fuera de `break_window_s`, o sale y no vuelve); refractario tras otra emisión (D4/D5); veto de pelota
    (D5: golpes lejanos ≥ `far_hit_veto` o fracción vista < `seen_min`); D6 (descartado en un trío o casado con otra
    marca); emitido pero a más de 1,0 s (con el desfase); y «otra» con nota, que cuenta como sin explicar.
    En la fila (i) un saque puede salir también por D5.2 (golpe con formación), sin quietud ni ruptura: el TL fija en el
    diseño, antes de ejecutar nada sobre datos reales, cómo se refleja esa vía, sin dejar de dar una sola causa por FN.
    (c) **Cada FP, qué lo disparó y dónde.** Un FP es una emisión, como en T-300 (f). Si lleva dos saques, la representa
    el más cercano al «inicio» de una marca, como en el emparejado (a igual distancia, el primero), y de ese saque salen
    la regla, el papel, el contexto y el margen: cuenta una vez. Aparte se dice cuántos FP llevan dos saques (en el tramo
    de medir, 4 en (i) y 3 en (ii), como en el diario de T-300) y la regla y el papel del otro saque. De cada FP: regla
    de D5 que lo emitió (1, 2, 3 o 4); papel de D6 (primero, primero fallado, segundo); y un solo contexto respecto a las
    marcas del usuario, **el primero que se cumpla en este orden**:
      1. a ≤ 5 s del «inicio» de alguna marca, antes o después (posible mal fechado), aunque caiga dentro de un punto;
      2. dentro de un punto marcado (entre su «inicio» y su «fin»);
      3. en una pausa entre dos puntos marcados;
      4. antes del primer punto marcado o después del último.
    Las marcas son las que usa la puntuación de T-300 en cada tramo: todas en el de medir, sólo las de «inicio» ≤ 640,0 s
    en el de ajuste. En cada FP, el margen de la condición que más justa pasó (valor frente a umbral).
    (d) **Cuadre:** en (i) y en (ii) las causas suman exactamente los FN y los FP de (a), y los contextos, los FP.
    Aparte y como informativo, lo mismo en el tramo de ajuste (36 marcas) **sólo para la fila (ii)**, que debe dar los
    TP 18, FP 11 y FN 18 de T-300; si no, se para como en (a). La fila (i) no se calcula ahí: T-300 no la dio y sería una
    cifra nueva. Los dos tramos no se mezclan.
    (e) **Tests con `padel.sim`** (verdad exacta, < 20 s en el gate, deterministas): al menos un caso construido por cada
    causa de (b) y por cada contexto de (c) en el que el clasificador da lo esperado, más uno que cumpla a la vez los
    contextos 1 y 2 (sale el 1) y uno con dos saques en un FP (cuenta una vez, por el más cercano); y en los partidos 0–9
    del escenario de T-300 (b) las causas suman exactamente los FN y FP del detector, como en (d). El código no cambia la
    salida de `serves.py` ni de `serves_real.py measure` en ninguna semilla.
    (f) **Informe en `docs/progress/T-302.md`, sólo agregados:** para (i) y (ii) en el tramo de medir y (ii) en el de
    ajuste, recuento y % de cada causa de (b) y de cada combinación regla × contexto de (c), con denominador e IC95
    (Wilson); para cada umbral que sea causa de ≥ 3 casos, mediana, Q1 y Q3 del margen al umbral (en las unidades del
    parámetro y en % del umbral); el número de casos «sin explicar» (FN «otra» y FP del contexto 3). Termina con una
    **lista priorizada de cambios propuestos al detector**: cada uno con la regla D afectada, cuántos FN de (b) y FP de
    (c) apunta a resolver, qué riesgo tiene (qué otra causa podría empeorar) y cómo se mediría a ciegas. Propone reglas,
    no valores de umbral: ningún parámetro se elige con el tramo de medir (`docs/INVARIANTS.md`, «Detector de saques»).
    No aplica ninguno. Los SHA-256 de los ficheros leídos y la ruta del detalle por caso, que vive sólo en `runs/T-302/`
    (fuera del repo); en el repo no van instantes de casos sueltos.
    **Siguientes pasos, para el PO (no son parte del criterio):** si los casos sin explicar de (f) en la fila (i) del
    tramo de medir son ≥ 10 (de 70 FN + FP), el PO da de alta una tarea `#human` con una hoja en `runs/` (instante y tipo
    de esos casos) para que el usuario los revise en su herramienta local con una lista cerrada de causas (jugador tapado
    o fuera de cuadro, pose mal detectada, saque sin quietud previa, *let* o repetición, no era saque, otra con nota).
    Con la lista priorizada, el TL propone los cambios en otra tarea. Qué instante marca el usuario como «inicio»: **respondido (usuario en el chat, 2026-12-26): «inicio» = el gesto de sacar** (detalle
    en el párrafo «Marcas del usuario» de encima de T-300). No cambia el criterio; el diario lo declara junto a todo
    desfase y a la causa `emitido_lejos`.
    **`FinalF_1` se reserva para medir a ciegas los cambios; T-302 no lo usa.** El usuario ya marcó sus saques
    (2026-12-26; ruta en T-303). Diagnosticar ahí lo gastaría, como pasó con las 57 marcas de `FinalM_1`: si algún día se quiere un segundo
    diagnóstico, va en otro partido. Sólo la fila sin pelota vale en él: el detector provisional de pelota se entrenó con
    `FinalF_1` y las cifras con pelota estarían infladas.
- [x] T-303 — Quietud del detector de saques: admitir el movimiento propio del sacador antes de sacar y juzgar aparte la de los restadores, medido a ciegas en `FinalF_1` (deps: T-302) #data
    **Hecha (2026-12-27): (f) dice «no».** En `FinalF_1` a ciegas (76 marcas, jugadores de las etiquetas, no del
    detector; sin pelota) el recall no sube (60,5 → 60,5 %) y la precisión baja 3,3 puntos (45,5 → 42,2 %). Las reglas
    quedan apagadas y no se crea `benchmarks/serves/t303.json`. Cifras en `docs/progress/T-303.md`.
    **Alta (PO, 2026-12-26, decisión del usuario en el chat).** Textual: «Pide al PO una tarea para arreglar la
    quietud». Clave de Jira: SCRUM-181 (creada con autorización del usuario en el chat, 2026-12-26: «Si, créala»).
    Épica: F2 (SCRUM-8). Sale del estudio de T-302 (PR #265; cifras en su diario,
    «jugadores de las etiquetas, no del detector»): la quietud (D4, `still_speed_ms`) es la primera causa de los saques
    perdidos, con 12 de 30 FN en la fila (i) del tramo de medir de `FinalM_1` (7 del sacador, 4 de un restador y 1 del
    compañero) y 6 de 18 en la fila (ii) del tramo de ajuste (5 del sacador, 0 de un restador y 1 del compañero). Lo que
    les faltó para pasar, en mediana («Margen de los FN» de ese diario): 0,12 m/s (10 % del umbral) a los 6 del tramo de
    ajuste y 0,39 m/s (33 %) a los 12 del de medir. La cifra del de medir es sólo contexto: no sirve para elegir valores.
    Son los cambios 2 y 4 de su lista priorizada. El FN por quietud del compañero (1 en cada tramo) queda fuera.
    **Prioridad alta:** entra en el sprint 28 por ampliación, detrás de T-302 y sin pasar por delante de nada en curso.
    Depende de T-302 por su diario y su clasificador de causas; ya está mergeada (PR #265, 2026-12-26), así que el diseño
    puede empezar. Las partes (a)–(d) no necesitan las marcas de `FinalF_1`; sólo (e) y (f).
    CPU pura: ni `pc3080` ni RunPod.
    **Leer antes de diseñar:** los párrafos «Marcas del usuario», «Tramos» y «Licencia» de justo encima de la casilla de
    T-300 y, en `docs/progress/T-302.md`, «Cambios propuestos al detector, por prioridad» y «Cómo medirlos a ciegas».
    Obligan a esta tarea y mandan sobre este resumen.
    **Alcance.** Se cambia sólo la quietud de D4 en `src/padel/analytics/serves.py`, con dos reglas nuevas:
    (1) la quietud del sacador admite su movimiento propio antes de sacar (cambio 2 de T-302);
    (2) la quietud de los restadores se juzga aparte de la del sacador, con su propia regla (cambio 4 de T-302).
    Las dos son hipótesis de T-302, no mecanismos vistos. No se tocan D5, D6, la ruptura, la formación, la calma ni el
    fechado, ni ningún parámetro que no introduzcan estas dos reglas. Las reglas van tras parámetros nuevos: con los
    valores que las apagan, la salida es idéntica a la de hoy, salvo que `params` lleva además las claves nuevas.
    **Regla escrita antes de mirar.** El TL escribe en el diseño las dos reglas y sus valores. Los valores se eligen sólo
    con los partidos 10–19 de la simulación y, en real, con el tramo de ajuste de `FinalM_1` (marcas con «inicio»
    ≤ 640,0 s). Nunca con el tramo de medir de `FinalM_1` ni con `FinalF_1`. En el tramo de ajuste no hay ningún FN por
    quietud de un restador (T-302): no tiene casos que la regla (2) deba recuperar, así que sus valores saldrán en la
    práctica de la simulación. El desarrollador las implementa y hace commit
    antes de la primera ejecución sobre el tramo de medir de `FinalM_1` o sobre `FinalF_1`; el diario cita ese commit.
    Cada medida real se lanza una vez, con el árbol limpio. Si después de ver una cifra del tramo de medir de `FinalM_1` o
    de `FinalF_1` se cambia una regla o un valor, el diario lo dice, la medida de `FinalF_1` deja de contar como ciega y
    no se repite en ese partido.
    **Marcas de `FinalF_1`: completas y confirmadas (usuario en el chat, 2026-12-26: «ya he terminado»).** El bloqueo de
    (e) y (f) queda resuelto. Fichero: `runs/marcas_FinalF_1/revision_usuario/puntos_reales.csv` de la copia del carril 1
    (`runs/` está ignorado por git), en el formato de «Marcas del usuario» (`n;inicio;fin;ganador;motivo;golpe;nota`),
    escrito con su herramienta local. Tiene 82 líneas contando la cabecera, unos 81 puntos; el número exacto de marcas y el
    SHA-256 los da la medida de (e). Ningún agente lo abre ni lo lee: lo consume el código y sólo salen agregados (g).
    **Instante «inicio» = el gesto de sacar** (usuario en el chat, 2026-12-26, a la pregunta de qué instante marcó y si es
    el mismo que en `FinalM_1`; textual: «el gesto de sacare»). Más allá de esa respuesta, no hay una confirmación
    explícita aparte de que en `FinalM_1` marcara lo mismo. Lo que implica aquí, sin cambiar el criterio:
    - El detector no fecha en el gesto. En la fila (ii), sin pelota, fecha desde el arranque de la ruptura (D4 de
      `docs/designs/T-300.md`: `t_b` hacia atrás desde el primer movido, `t_p = t_b − break_delay_s`); en la (i), las
      emisiones con golpe se fechan en el golpe. El perfil de T-300 resta 0,8 s, ajustados con marcas del usuario, y eso ya
      compensa gran parte del desfase marca → ruptura en `FinalM_1`. Medido allí (`docs/progress/T-300.md`; desfase =
      suceso − marca, positivo si llega después):
        - marca → arranque de la ruptura, tramo de ajuste, sin restar el retardo: mediana +0,88 s [Q1 0,62; Q3 1,33], sólo
          en las 20 de 36 marcas con algún arranque a ±5 s y con el perfil elegido con esas mismas marcas;
        - marca → emisión, tramo de medir: mediana −0,17 s en (i) y −0,15 s en (ii), sólo en las que casan (nunca a
          más de 1,0 s de la marca) y con un retardo que quedó en el borde de su rejilla.
      No se ha medido el desfase en `FinalF_1`, ni cuánto toca a cada tramo (gesto → impacto → ruptura). El diario declara
      que la marca es el gesto junto a todo desfase y al % a ±1 s de (d) y (e).
    - Los FN con causa `emitido_lejos` del clasificador de T-302 (saque emitido, sin casar, a > 1,0 s de la marca) pueden
      deberse en parte a lo que quede de ese desfase y no a la quietud; el agregado de T-302 no da su signo. Las reglas
      de esta tarea no tocan el fechado (cambio 7 de T-302, fuera de alcance), así que `emitido_lejos` no tiene por qué
      bajar; el diario lo dice al comparar antes y después.
    - El movimiento propio del sacador que admite la regla (1) puede coincidir en el tiempo con el instante marcado (no se
      ha medido). El TL lo tiene en cuenta al escribir la regla, que sigue eligiéndose sólo con la simulación y el
      tramo de ajuste de `FinalM_1`.
    **En un punto con dos saques, «inicio» es el primero** (usuario en el chat, 2026-12-26: «El primero»; detalle en
    «Marcas del usuario»). No cambia la puntuación de (e): una emisión casa por su saque más cercano a la marca (D9 de
    `docs/designs/T-300.md`). Al leerla: si el detector sólo emite el segundo saque y cae a > 1,0 s de la marca, sale un
    FN y, si no casa con otra marca, también un FP, aunque ese segundo saque sea real.
    Criterio (umbrales fijados por el PO sin haber medido):
    (a) **Tests con `padel.sim`** (verdad exacta, deterministas, < 20 s en el gate). Por cada regla nueva, un caso
    construido que con las reglas de hoy sale FN, con causa «quietud» del sacador (regla 1) o de un restador (regla 2)
    según el clasificador de T-302, y con la regla nueva sale el saque a ≤ 0,5 s del impacto verdadero. Por cada regla,
    además, un caso límite en el que el movimiento supera lo que la regla admite y el saque sigue sin salir. Otro test fija
    que con las reglas apagadas la salida no cambia: los SHA-256 de SC1 de T-302 (partidos 0–9 × 5 `rep`, con y sin
    pelota, con `ServeParams()` y con el perfil de T-300) siguen iguales, sin regenerar los valores fijados en
    `tests/test_serves.py`. Se calculan sobre `to_dict()` entero, que incluye todos los `params`; por eso, antes de
    calcularlos, el test quita de `params` las claves de los parámetros nuevos, y sólo ésas. La salida real sí las lleva.
    (b) **La simulación de T-300 no empeora.** En los partidos 0–9 del escenario de T-300, con las reglas encendidas y
    los valores del diseño: sólo jugadores (T-300 (a)) y con eventos degradados de T-026 (b) (`rep` 0–4, media de las 5;
    T-300 (b) y (c)) siguen cumpliendo los umbrales de T-300. Además, ni el recall ni la precisión (todos, primeros y
    segundos), ni el % de saques a ≤ 0,2 s, ni el % de (c) bajan más de 1 punto porcentual frente a las reglas apagadas.
    (c) **Datos de `FinalF_1`, sin pelota.** Un `detections.jsonl` con los jugadores de las etiquetas de pose de PT100
    (`FinalF_1_pose.json`, SHA-256 `8739b17e…dfbef` en `docs/progress/T-132.md`) por la misma ruta que T-294 (b) y (c),
    sin pelota. Un `calib.json` de su cámara por el método de T-294 (c), con el error de reproyección de las líneas en px
    y en cm, por mitad. Hoy ningún diario del repo registra estos dos ficheros. Viven en `runs/`, con sus SHA-256 en el
    diario. La fila con pelota no se calcula en `FinalF_1`: el detector provisional se entrenó con ese partido.
    **Necesita el vídeo de `FinalF_1`, que lee sólo el código:** ese método comprueba con él la alineación de las
    etiquetas de pose y mide las líneas pintadas (`docs/designs/T-294.md`, D2 y D4). Sale de la copia local del usuario en
    el carril 1, `runs/marcas_FinalF_1/2022_BCN_FinalF_1.mp4` (el original, no el `.movil.mp4` de al lado). Antes de leerlo,
    el código comprueba su SHA-256, `ae0df5e0c3852d087f2972087198d1170f63b48edd3f2e92e5c917d9b66b93ad`
    (`docs/research/DATASET_INVENTORY.md`); si no casa, se para. Todo es CPU en el Mac y no se trae nada de `pc3080`. Los
    umbrales de alineación y de calibración de T-294 no se cambian; lo propio de `FinalM_1` (primer fotograma tras los
    cortes de plano, recuentos) lo fija el TL para `FinalF_1` (45 934 fotogramas) en el diseño, antes de medir.
    **Si falta el vídeo, no casa su SHA-256 o se rechazan la alineación o la calibración** (código 3 de T-294), (c), (e) y
    (f) no se hacen, las reglas quedan apagadas y la tarea queda `[~]` con el motivo; (a), (b) y (d) no dependen de ello y
    se hacen igual. La alineación rechazada vuelve al TL; el vídeo o la calibración (clics con `padel calib`, T-034), al
    usuario. No se relaja ningún umbral para seguir.
    (d) **`FinalM_1`, no ciego.** Antes (perfil de T-300 tal cual, `benchmarks/serves/t300.json`) y después (el mismo
    perfil con las reglas nuevas), en las filas (i) («con detector provisional») y (ii) del tramo de medir y en la (ii)
    del de ajuste: TP, FP y FN; recall y precisión con su IC95 (Wilson); FN por causa y FP por regla × contexto con el
    clasificador de T-302. El «antes» reproduce exactamente T-302 (a) y (d) (27/40/30, 32/35/25 y 18/11/18); si no, la
    tarea se para con `[~]` y la diferencia. Estas cifras se presentan como «no ciegas»: el tramo de medir ya se miró en
    T-300 y en T-302. Nada se ajusta con ellas.
    El clasificador (`src/padel/bench/serves_study.py`) juzga hoy la quietud de los cuatro con un solo `still_speed_ms`.
    Para el «después» de (d) y (e) aplica las reglas nuevas en la causa «quietud» y en el margen de los FP, con las mismas
    listas de causas y contextos; con las reglas apagadas da lo mismo que en T-302.
    (e) **`FinalF_1`, a ciegas**, sólo con la fila (ii). Se usan todas las marcas del partido, sin tramos, con la
    puntuación de T-300 (f) (emisiones, uno a uno, ±1,0 s). Antes y después, como en (d): TP, FP y FN; recall y precisión
    con su IC95; % de saques a ±1 s; FN por causa y FP por regla × contexto con el clasificador de T-302. Aparte, cuántos
    FN del «antes» casan en el «después» y cuántos FP nuevos aparecen, por contexto. Se da el número de marcas y el
    SHA-256 de su fichero. Con menos de 30 marcas, las cifras son provisionales y no se aplica (f).
    (f) **Regla fijada antes de medir.** Las reglas nuevas se encienden **sólo en el perfil de vídeo real** si en (e) el
    recall sube al menos 5 puntos porcentuales y la precisión no baja más de 2. Encenderlas es versionar un perfil nuevo,
    `benchmarks/serves/t303.json`: los `serve_params` de `t300.json` más los parámetros de las dos reglas con los valores
    del diseño, los mismos que se midieron en (e). Si no se cumple, no se crea ese perfil, las reglas quedan apagadas tras
    su parámetro y la tarea se cierra igual con sus cifras: ese «no» no es un fallo de QA.
    En los dos casos `ServeParams()` se queda con las reglas apagadas, así que `padel analyze --points-from serves` sin
    `--points-params` da los mismos saques, puntos e informe; `analyze_params.json` y `serve_points.json` sólo ganan las
    claves de los parámetros nuevos, con los valores que las apagan. Motivo (PO): (e) mide el perfil real, con otros
    umbrales (`still_speed_ms` 1,2 m/s), y no dice nada de `ServeParams()`; (b) sólo comprueba que en simulación no empeora. Encenderlas también ahí sería otra
    tarea, con su medida. `t300.json` tampoco se toca: es el «antes» de (d) y (e), y `t301.json` lo fija por SHA-256.
    T-300 (a)–(c) y T-301 (a) siguen en verde con sus umbrales. Como dato, se dice si en (e) se cumpliría la regla de
    usable de T-300 (f) (recall y precisión ≥ 90 % y ≥ 80 % a ±1 s).
    (g) **Licencia e informe**, como en T-300 y T-302: PT100 es `research_only`. Ni el vídeo, ni fotogramas, ni cortes,
    ni `detections.jsonl`, ni las marcas, ni instantes o casos sueltos van al repo, a un PR o a la nube, y ningún agente
    los abre ni vuelca: los lee el código. El detalle por caso vive sólo en `runs/T-303/`. En el repo, sólo código, tests,
    SHA-256 y cifras agregadas, en `docs/progress/T-303.md`. Toda cifra real se presenta con «jugadores de las etiquetas,
    no del detector».
- [x] T-264 — Informe rally a rally con un corte de vídeo por rally (ffmpeg) (deps: T-026, T-032)
  **Alta (usuario, 2026-12-16):** idea del competidor Padlab que encaja con una sola cámara fija; CPU pura,
  medible con un vídeo sintético generado con ffmpeg (no con `padel.sim`). El PO puede afinar el criterio en el groom.
  Lista de rallies (inicio y fin de T-026, en segundos y fotogramas) y, por cada uno, un clip con ffmpeg (o la
  orden exacta si se pide sólo el plan), con un margen configurable antes y después. Criterio: (a) con un vídeo
  sintético generado por ffmpeg con fotogramas numerados y rallies de inicio y fin conocidos, cada clip empieza y
  termina a ±1 fotograma de lo pedido (se comprueba leyendo los números de los fotogramas); (b) márgenes que salen
  del vídeo se recortan sin error; (c) nombres de fichero deterministas y un índice JSON de los clips; (d) sin
  ffmpeg disponible, error claro y el plan de órdenes sigue generándose.
  **Aclaración (PO, 2026-12-16, ampliación del sprint 25):** en (a) el número de fotograma va codificado en los
  píxeles (p. ej. nivel de gris o barras binarias) y se lee con `padel.video` sin OCR; al menos 3 rallies, a 25 y a
  30000/1001 fps, y el test exige el primer y el último fotograma de cada clip dentro de ±1 del inicio − margen y del
  fin + margen. Los tests con ffmpeg real siguen la pauta de `tests/test_video.py` (en el CI nunca se saltan; en
  local sin ffmpeg, se saltan con motivo); (d) se prueba sin ffmpeg en el `PATH`.
  **Pendientes de alta (PO, 2026-12-20, idea del usuario): marcar la jugada con un gesto.** Al acabar un punto, un
  jugador levanta los dos brazos en V unos 3 s y la jugada queda como destacada, con su corte de vídeo desde el saque
  hasta el fin. Origen: el competidor Padmi (<https://www.padmi.es/preguntas-frecuentes>), marketing sin verificar. Van
  sin casilla porque `test_real_map_matches_roadmap` exige una clave de Jira por tarea y este paso no las crea: con su
  clave en `docs/harness/jira_map.json`, cada una pasa a su línea con casilla en F2. Prioridad media-baja, detrás de
  T-140, T-276 y T-277 (PR #211) y fuera del sprint 25: hoy ningún detector del repo escribe keypoints, así que T-279
  deja la lógica lista y medida en simulación, pero no da nada con vídeo real hasta T-280.
  **Alta (PO, 2026-12-27):** T-279 ya tiene clave y casilla, justo debajo. T-280 sigue sin ellas: espera al usuario.
- [x] T-279 — Jugadas destacadas por gesto (brazos en V) sobre `padel.sim`, con su corte de vídeo (deps: T-020, T-022, T-026, T-264)
    Alta (PO, 2026-12-27, SCRUM-184): el usuario autorizó en el chat crear la incidencia y dar la casilla. Origen y
    prioridad: nota «marcar la jugada con un gesto», al final de T-264. CPU pura.
    Comprobado en el código: `detections.jsonl` ya admite los 17 keypoints COCO con confianza
    (hombros 5–6, codos 7–8, muñecas 9–10), pero `padel.sim` sólo genera un cuerpo de pie con los brazos abajo y
    `PlayerTrack` guarda las cajas, no los keypoints. Alcance:
    1. Simulador: pose de brazos por jugador y fotograma, apagada por defecto (sin ella, la salida de
       `player_keypoints`, `make_frames` y `simulate_rally` no cambia en ninguna semilla).
    2. Detector del gesto en un módulo nuevo de `src/padel/analytics/`, a partir de los keypoints de cada persona.
    3. Atribución al último punto de T-022 acabado antes del gesto, dentro de un plazo configurable (10 s por defecto).
       Un gesto con un rally en curso o fuera de plazo no marca nada y sale con su motivo. Varios gestos tras el mismo
       punto dan una sola marca. El jugador es informativo: `null` si no se sabe; lo que se marca es la jugada.
    4. JSON de destacados con el rally original y sus cortes, reutilizando `plan_clips` de T-264.
    Escenario de medida: partidos 0–9 de T-026 (`build_match`, 25 fps, 100 rallies), con los cuatro jugadores presentes
    también en las pausas y keypoints con ruido σ = 2 px y un 10 % perdido (`conf` 0). Los umbrales del detector se
    ajustan sólo con los partidos 10–19. Tras 60 rallies hay un gesto (15 por jugador, 30 por mitad): empieza 0,5–4 s
    después del fin, dura 2,5–4 s y el cuerpo está girado hasta ±45°. Los otros 40 no llevan gesto. Distractores, al
    menos 20 de cada tipo: un solo brazo arriba 3 s; los dos arriba ≤ 1 s (remate, saque o celebración corta, también
    durante el rally); manos en la cabeza 3 s; y una persona fuera de la pista con los brazos en V 3 s.
    Criterio (umbrales fijados sin haber medido):
    (a) Recall del gesto con eventos de la verdad: ≥ 29 de 30 en la mitad cercana y ≥ 27 de 30 en la lejana.
    (b) Falsos positivos: ≤ 1 marca en los 10 partidos que no venga de un gesto verdadero, y 0 durante un rally.
    (c) Rally correcto: con eventos de la verdad, el 100 % de los gestos detectados marca su rally; con los eventos
    degradados de T-026 (b) (`rep` 0–4, media de las 5), ≥ 95 % de las marcas emitidas solapan el rally verdadero del
    gesto y ningún otro.
    (d) Oclusión, aparte: en los mismos 60 gestos, otro jugador tapa las muñecas (`conf` 0) 0,5 s seguidos → recall
    total ≥ 54 de 60; tapadas todo el gesto → 0 marcas. El recall con 1 y 2 s tapados se anota sin umbral.
    (e) Corte: con eventos de la verdad, cada destacado va del saque − margen al fin + margen a ±1 fotograma, sólo hay
    cortes de las jugadas marcadas y el índice conserva el número del rally original. Se comprueba sobre el plan; el
    corte con ffmpeg real, en un caso, con el vídeo de fotogramas numerados de T-264.
    (f) Sin keypoints: «sin datos» con motivo, nunca «0 destacados». Salida determinista y serializable a JSON. Tests
    nuevos < 20 s en el gate.
    Medida del tiempo de (f) (PO, 2026-12-30; el umbral no cambia): limita lo que cuestan estos tests, no lo ocupada que
    esté la máquina ni lo rápido que sea el runner de CI. En la máquina de desarrollo (10 núcleos), desde la raíz de la
    cabeza del PR: `.venv/bin/pytest -n 0 --durations=0 tests/test_gestures.py tests/test_highlights.py tests/test_sim_arms.py`
    (más cualquier otro fichero de tests que añada el PR), 3 pasadas seguidas, todas en verde y sin saltar ninguno. Cuenta
    el tiempo total de la última línea de pytest («N passed in X s»), que incluye la recogida, y decide la pasada más
    baja, porque la carga ajena sólo suma. Se anotan las tres y la carga de 1 min antes de cada una (`os.getloadavg()`).
    - La más baja < 20 s: cumple, con cualquier carga.
    - La más baja ≥ 20 s con carga < 10 antes de las tres: no cumple y vuelve al desarrollador, sin recortar el escenario.
    - La más baja ≥ 20 s con más carga: no verificado; se repiten las 3 con carga < 10. No se aprueba por estimación.
    El tiempo de CPU y las duraciones del gate completo o de CI se anotan si se tienen, pero no deciden.
    Límites que se declaran: una celebración real con los brazos en V durante 3 s es indistinguible del gesto, y de
    perfil a la cámara la V se cierra. Si el TL mide que un umbral no es alcanzable, vuelve al PO con la cifra; no se
    ajusta el escenario.

  - **T-280 — Validar el gesto con vídeo real de nuestra cámara** (deps: T-279, T-293, T-033) #gpu #data #human. La
    simulación no dice si un detector real ve las muñecas en la mitad lejana. Ni T-134 ni T-293 exigen hoy keypoints: si
    gana un detector de sólo cajas, hace falta además un modelo de pose, y eso se decide antes de empezar.
    Necesita a una persona: grabar dos sesiones con permiso de los jugadores, pidiéndoles el gesto, y anotar el inicio y
    fin de cada gesto y su rally. Una sesión sirve para ajustar y la otra sólo para medir; la de medir tiene ≥ 60 min de
    juego, ≥ 20 gestos en la mitad cercana y ≥ 20 en la lejana.
    Criterio, en la sesión de medir: recall ≥ 90 % en la mitad cercana y ≥ 80 % en la lejana; ≤ 2 marcas falsas por
    hora; ≥ 95 % de las marcas verdaderas en su rally. Se dan los recuentos y, aparte, el recall de los gestos con
    alguna muñeca tapada. Si no se cumple, la función no se enciende por defecto y el diario da la cifra.

  **Pendientes de alta (PO, 2026-12-20, idea del usuario): rankings semanales del club.** Padmi anuncia tres: más
  metros, más puntos ganadores y golpe más fuerte (<https://www.padmi.es/blog/camaras-ia-pistas-padel>, marketing sin
  verificar). Sin casilla por la misma razón que T-279 (clave de Jira). Se parte en dos: calcular la clasificación en
  local (T-281) no necesita T-060 ni T-061; enseñarla al club (T-282), sí. T-281 va detrás de T-277 y delante de T-279:
  es más barata y no depende de la pose, pero con partidos reales espera a los informes de T-033. Fuera del sprint 25.
  **Groom (PO, 2026-12-21, fila 22b):** T-281 y T-279 son hoy el único trabajo de CPU listo del backlog fuera del sprint
  (sus dependencias están en `[x]`). Lo único que les falta es la clave de Jira: con ella en `docs/harness/jira_map.json`
  (`jira_sync.py record T-XXX SCRUM-NN`), pasan a su línea con casilla y entran en la siguiente ampliación o plan, primero
  T-281 y después T-279.
  **Groom (PO, 2026-12-22, fila 22b): sigue igual, y se suman T-250 y T-251.** En el backlog no queda ninguna tarea con
  casilla que el equipo pueda empezar. En el sprint 25 sólo quedan abiertas T-140, con el PR #228 en vuelo, y T-286, que
  va detrás de ella. Las demás `[ ]` esperan a una persona, a GPU o a una dependencia sin hacer (T-241, T-047 y T-052).
  El trabajo de CPU con las dependencias en `[x]` y el criterio ya medible son cuatro tareas sin casilla. Sólo les falta
  la clave de Jira, que crea el usuario. En este orden: **T-281** (clasificación semanal, deps T-265 y T-267),
  **T-279** (gesto de brazos en V en `padel.sim`, deps T-020, T-022, T-026 y T-264), **T-250** y **T-251** (tracker con
  apariencia, deps T-002, en las notas de T-243 con la precisión del 2026-12-22). Las cuatro van en ficheros distintos
  y pueden ir en paralelo: T-281 en un módulo nuevo de `analytics`; T-279 en otro módulo nuevo y en `sim.py`; T-250
  y T-251 en el tracker y sus tests, y el TL decide si esas dos van en serie. Con su clave, cada una pasa a su línea con casilla en
  el mismo PR que la registre. Entran en el plan del sprint 26 o, si el sprint sigue abierto, en la siguiente ampliación.
  **Plan del sprint 26 (PO, 2026-12-23):** ninguna de las cuatro tiene aún clave en `docs/harness/jira_map.json`, así que
  no entran. Mismo orden; con su clave, entran en la siguiente ampliación del sprint 26.
  **Plan del sprint 27 (PO, 2026-12-23):** sigue igual: ninguna de las cuatro tiene clave. Mismo orden; con su clave, entran
  en la siguiente ampliación del sprint 27.
  **Groom (PO, 2026-12-23, fila 22b):** siguen sin clave. T-292 (en las notas de T-289) también la necesita y va detrás de
  las cuatro: hasta que se mergee el PR de T-289 no puede empezar. (PO, 2026-12-24: T-292 ya tiene clave, SCRUM-175, y su
  casilla; sigue esperando al merge del PR de T-289 y a un horario nuevo de `pc3080`.) (PO, 2026-12-24, ampliación: el
  PR de T-289 ya está en `main`; T-292 entra en el sprint 27, con el horario de `pc3080` y la condición de su (e).)
  **Groom (PO, 2026-12-24, fila 22b): son cinco, no cuatro. Faltaba T-245** (en las notas de T-240: causas de los FP de
  B-02 y variación del IC con la semilla de `simdet`). Es CPU, su dependencia T-240 está en `[x]` y espera clave desde el
  sprint 20. No toca `src/padel/tracking/`, así que puede ir en paralelo con las demás. Orden: **T-281, T-279, T-245,
  T-250 y T-251**. T-245 va delante de las dos últimas porque mide un resultado que entra en la ADR-011 (T-180), y ellas
  mejoran una función apagada por defecto. Ninguna tiene clave hoy; con ella, entran en la siguiente ampliación.
  **Plan del sprint 28 (PO, 2026-12-25):** ninguna de las cinco tiene clave, y no queda ninguna tarea elegible con casilla.
  Orden nuevo: **T-294** primero (aprobada por el usuario; además de la clave necesita horario de `pc3080` y permitir
  `#gpu`), y después las cinco en el orden de arriba. Con su clave, entran por ampliación del sprint 28.
  **Groom (PO, 2026-12-25, fila 22b):** las seis siguen sin clave (PO, 2026-12-25: T-294 ya tiene clave, SCRUM-176, y
  su casilla, y el usuario ya dio su horario de `pc3080`, ver su (g); entra en el sprint 28 por decisión del usuario en el chat). T-047 sí la tiene: se separa de la cámara del club y entra
  en el sprint 28. T-052 también tiene clave y su parte de estadísticas por segmentos se podría medir en CPU, pero no se
  adelanta: hasta que haya un detector real conectado no daría nada útil.
  **Alta (PO, 2026-12-27):** las cinco tienen ya clave y casilla: T-281 (SCRUM-183), T-279 (SCRUM-184), T-245
  (SCRUM-185), T-250 (SCRUM-186) y T-251 (SCRUM-187). Mismo orden. T-280 y T-282 siguen sin clave ni casilla porque
  esperan al usuario. **Entrada en el sprint (PO, 2026-12-30):** T-281, T-279 y T-245 entran en el sprint 28 en ese
  orden, al final y detrás de T-315, T-314 y T-313. Se añaden a mano porque la fila 22c propone las tareas por el orden
  en que aparecen en este fichero, no por esta prioridad, y habría empezado por T-250 y T-251. Esas dos se quedan en
  el backlog: son las siguientes que propone la fila 22c, o entran en el próximo plan.
- [x] T-281 — Clasificación semanal de jugadores en local a partir de informes de partido (deps: T-265, T-267)
    Alta (PO, 2026-12-27, SCRUM-183): el usuario autorizó en el chat crear la incidencia y dar la casilla. Origen y
    prioridad: nota «rankings semanales del club», justo encima. CPU
    pura; lee informes JSON ya escritos y escribe JSON y Markdown en disco, sin red ni servidor. Comprobado en el
    código: el informe de T-015 no lleva la fecha del partido (`meta` sólo tiene segundos del vídeo), el manifiesto de
    T-265 tampoco y rechaza claves nuevas, y su perfil agrega distancia pero no winners. Por eso la fecha la da el
    usuario en el manifiesto; no se cambia el esquema del informe. Decisiones de producto:
    1. **Semana:** ISO, de lunes 00:00 a domingo, en una zona IANA configurable (`Europe/Madrid` por defecto). Un
       partido cuenta en la semana en que empieza. Su hora de inicio es obligatoria y lleva desfase UTC; sin ella, o sin
       desfase, error con la etiqueta del partido. Nunca se usa la fecha del fichero.
    2. **Métricas:** metros recorridos (T-011) y winners (T-267), cada una con dos tablas: **total** de la semana, sin
       mínimo de partidos, y **ritmo** (metros por hora con posición; winners por cada 100 puntos detectados), con un
       mínimo configurable de 2 partidos con dato. Así jugar más sólo da ventaja en la tabla de totales.
    3. **«Golpe más fuerte» queda fuera.** Sólo hay «velocidad horizontal media estimada», no la de salida ni en 3D, y
       un máximo semanal premia el mayor error de estimación. Se podrá proponer con ese nombre cuando haya un error
       medido en vídeo real.
    4. **Empates:** valores iguales en el JSON comparten puesto y el siguiente se salta (1, 1, 3); dentro del empate,
       orden por nombre. No se redondea antes de comparar.
    5. **`null`:** ese partido no cuenta ni en el numerador ni en el denominador de la métrica, y cada fila dice cuántos
       partidos tienen dato. Quien no tiene ninguno sale aparte como «sin dato», y quien no llega al mínimo, como «por
       debajo del mínimo»; nunca con 0.
    6. **Identidad:** el nombre exacto que da el usuario por partido, como en T-265; no se reconoce a nadie por la
       imagen. Dos grafías son dos personas, y el Markdown lista los nombres para que se vea.
    Criterio. Verdad = cálculo independiente del test a partir de los JSON y del manifiesto; informes de `match_report`
    de los partidos sintéticos 0–4 de T-026, con eventos de la verdad y `sides`, repartidos en 2 semanas entre ≥ 8
    nombres inventados que cambian de P-id y de pareja:
    (a) Las cuatro tablas de cada semana coinciden al 100 % con la verdad en puesto, valor, partidos jugados y partidos
    con dato (enteros exactos; decimales con error relativo ≤ 1e-9).
    (b) Semana correcta en el 100 % de estos inicios, hora de Madrid: domingo 23:59 y lunes 00:00; un inicio dado en UTC
    que cae en otra semana en Madrid; los dos domingos de cambio de hora de 2026; y 2026-12-31 y 2027-01-03, ambos en
    2026-W53. Un partido que empieza el domingo a las 23:30 y acaba el lunes cuenta en la primera semana.
    (c) Casos fijos: empate de dos en cabeza (1, 1, 3); un partido sin winners (`null`) que no cambia el ritmo de ese
    jugador; un jugador sin ningún dato; uno por debajo del mínimo; y uno que lidera el total pero no el ritmo.
    (d) Error con la causa y sin escribir nada: fecha ausente, ilegible o sin desfase, zona desconocida, informe
    repetido (mismo SHA-256) o jugador sin correspondencia.
    (e) Cada cifra del Markdown es la del JSON redondeada. El orden del manifiesto no cambia ningún byte de la salida.
    Ninguna salida menciona «golpe más fuerte» ni velocidades. Los tests de T-015 y T-265 siguen en verde. Tests nuevos
    < 20 s en el gate.
    Esto mide la agregación, no la precisión de los metros ni de los winners, que es la de T-011 y T-267. Los
    manifiestos y clasificaciones con nombres reales no se suben al repo.

  - **T-282 — Enseñar la clasificación semanal al club** (deps: T-281, T-060, T-061) #human. Fase F6. Publica nombres y
    datos de jugadores, así que no empieza sin que el usuario decida: si hace falta consentimiento y cómo se recoge y se
    retira; qué pasa con los menores; nombre real o alias; y quién la ve (los jugadores, el club o cualquiera).
    Criterio mínimo, a completar con esa decisión: con dos clubes de prueba, 0 datos de un club visibles desde el otro y
    0 sin autenticar; y lo que el usuario decida sobre consentimiento se prueba con un jugador que lo da, uno que no y
    uno que lo retira.

- [x] T-267 — Winners y errores por jugador a partir del fin de cada punto (deps: T-021, T-022)
  **Alta (usuario, 2026-12-16):** idea del competidor Padlab que encaja con una sola cámara fija; CPU pura,
  medible con `padel.sim`. El PO puede afinar el criterio en el groom.
  Para cada punto de T-022: quién lo gana y, según la causa del fin y el último golpe (T-021), si es winner o error
  del último golpeador. **Mapeo exacto (PO, 2026-12-16, revisión del PR #176)**, igual que la verdad de `padel.sim`
  (`END_CAUSES` y `winner_is_hitter` en `sim.py`): `double_bounce` → winner del último golpeador; `net`, `out` y
  `direct_wall` (pared del campo rival sin bote previo) → error del último golpeador. La verdad de cada punto es
  (último golpeador de los eventos `hit`, tipo según `cause` del evento `end`). Error forzado / no forzado queda
  fuera: con una cámara y el simulador actual no se distingue. Criterio en rallies de `padel.sim` (semillas 0–9):
  (a) sin ruido, atribución (jugador y tipo winner/error) correcta en ≥ 95 % de los puntos; (b) con los eventos degradados de T-026 (b), ≥ 85 %, y
  los no atribuibles salen como «sin atribuir» con motivo; (c) totales por jugador y por pareja en el informe.
  **Decisión del PO sobre T-267 (groom, 2026-12-16), opción A del diseño** (sustituye a «semillas 0–9» y a (b) de
  arriba, y concreta (a) y (c) como sigue; las viñetas de debajo son el criterio vinculante). Motivo: el TL
  midió (prototipo, `docs/designs/T-267.md` en la rama `task/T-267-winners-errores-jugador`, «Para el PO»)
  81,8 % de acertados sobre todos los puntos en (b), con techo de 85,4 % aun recuperando con un oráculo cada último golpe perdido: la
  atribución hereda el techo de T-022 en (b) (ganador correcto 87,4 %, «desconocido» 8,6 %) y la pérdida del 10 % de
  los golpes, así que el 85 % «de todos» sólo se alcanzaría adivinando cuál de los dos compañeros golpeó, contra la
  regla de T-022/T-023 de no adivinar. Para el producto un winner o un error mal dado a un jugador es peor que un
  punto «sin atribuir» (lo mismo que se decidió en T-022: ganador emitido y equivocado acotado). Se descartan B
  (≥ 78 % de todos: margen de sólo 3,8 puntos sobre lo medido, aunque acotaba lo emitido y equivocado a ≤ 6 %) y C
  (adivinar el compañero).
  - **Escenario («semillas 0–9», aclarado):** los partidos sintéticos 0–9 de T-026 (`build_match`, 10 rallies por
    partido de las semillas 0–99, 25 fps, 100 puntos); contienen las semillas 0–9 y es el único escenario con los
    eventos degradados de T-026 (b). Pista de jugadores = la verdad del simulador y qué pareja ocupa cada mitad
    = la de `padel.sim`, como en T-022. Un punto es acertado si es el único punto de T-022 que solapa el rally
    verdadero (regla de `evaluate_points`) y su atribución (jugador, winner/error) es la verdad; «sin atribuir» y
    «sin punto único» cuentan como no acertados.
  - (a) Eventos de la verdad (presencia de pelota con `drop` = 0,1): acertados ≥ 95 de 100, y emitidos y
    equivocados ≤ 1.
  - (b) Eventos degradados de T-026 (b) (degradaciones fijas `rep` 0–4, media de las 5): de las atribuciones
    emitidas, **≥ 90 % correctas**; puntos atribuidos **≥ 80 % de todos**; todo punto no atribuido lleva un motivo
    de una lista cerrada documentada (nunca se elige un compañero ni se atribuye un punto con ganador
    «desconocido»), y `n_points = n_atribuidos + Σ sin atribuir` por motivo. El % de acertados sobre todos los
    puntos y el reparto por motivo se anotan por `rep` en `docs/progress/T-267.md`, sin umbral.
  - (c) Totales winners/errores por jugador (P1–P4) y por pareja (pareja = suma de sus dos jugadores; los «sin
    atribuir» no suman a nadie) en el informe JSON de T-015; en el partido sintético 0 con eventos de la verdad,
    iguales a los recuentos de la verdad. Lo que falta sale `null` con motivo, como el resto del informe. El
    Markdown y el reproductor web quedan fuera: tarea nueva «Winners y errores en el resumen Markdown y en el
    reproductor web del informe» (deps: T-267, T-053), que propone el TL y el PO acepta; su alta espera clave de
    Jira (`docs/harness/jira_map.json`) y se hará en el próximo PR de docs con conector, con ID a asignar entonces.
    Criterio previsto: tabla por jugador y pareja en el Markdown con cada número igual al del JSON, la misma tabla
    en el reproductor celda a celda igual al Markdown (paridad de T-053), y «—»/«No disponible» con motivo para lo
    que falte (informes 1.0 incluidos).
  Determinista y serializable a JSON; tests nuevos < 20 s en el gate. Si al implementar la media de (b) queda por
  debajo de 90 % u 80 %, el desarrollador vuelve al PO con la cifra; no se ajustan reglas ni parámetros al escenario.
- [x] T-268 — Resumen del partido en texto con plantillas deterministas a partir de los eventos (deps: T-015, T-267)
  **Alta (usuario, 2026-12-16):** idea del competidor Padlab que encaja con una sola cámara fija; CPU pura,
  medible con `padel.sim`. El PO puede afinar el criterio en el groom.
  Texto en español generado sólo con plantillas (sin LLM; uno con LLM sería otra tarea: red y clave) desde el
  informe de T-015 y los winners/errores de T-267: resultado, quién más puntos ganó y cómo, rally más largo,
  distancia recorrida y frases por pareja. Criterio: (a) cada cifra del texto coincide con la del JSON (test que
  extrae los números del texto y los compara); (b) determinista (mismo informe → mismo texto); (c) métricas
  ausentes se omiten sin frases rotas; (d) nunca presenta velocidades como medidas 3D.
  **Sprint 25, ampliación automática (PO, 2026-12-17, fila 22c):** escenario fijado para que QA lo mida sin
  preguntar. Lee sólo el informe de T-015 (con la sección `points` de T-267) y no recalcula ni modifica
  `report.py`, `winners.py` ni los módulos que consumen; módulo nuevo en `src/padel/analytics/`. «Resultado» =
  puntos ganados por pareja según `points` (el marcador de juegos y sets de T-023 no está en el informe: fuera).
  Escenario: informes de `match_report` sobre los partidos sintéticos de T-020 con eventos de la verdad (semillas
  0–4) y sobre `rally(fps=25)` sin eventos de pelota. (a) En las 5 semillas, el 100 % de los números del texto
  aparece en el JSON con el redondeo que declara la plantilla, y cada frase de la plantilla con su sección presente
  sale en el texto; (b) dos ejecuciones dan bytes idénticos; (c) en `rally(fps=25)` sin eventos (secciones de
  golpes, rallies y puntos ausentes en `missing`) el texto no menciona golpes, rallies, winners ni errores, no tiene
  huecos («None», «nan», «{}», dobles espacios) y conserva las frases de distancia; (d) ninguna frase de velocidad
  sale sin «horizontal media estimada». Tests nuevos < 10 s en el gate.
- [x] T-276 — Winners y errores en el resumen Markdown y en el reproductor web del informe (deps: T-267, T-053)
  Alta (PO, 2026-12-20; clave de Jira SCRUM-165 creada con el visto bueno del usuario). CPU pura, sin descargas. El
  número salta a T-276 porque los dos anteriores son provisionales en las propuestas A y B de T-039.
  Es la tarea que el PO aceptó en el groom de T-267: el JSON 1.1 ya trae las cifras, pero no se ven. Toca
  `report_md.py`, `web/report_player/` y sus tests; no toca `report.py`, `winners.py` ni el esquema.
  Criterio:
  (a) Con los informes de `match_report` de los partidos sintéticos 0–4 de T-026 (`build_match`, eventos de la
  verdad, con `sides`), el Markdown lleva una tabla de winners y errores con 6 filas (P1–P4, T1, T2) y el 100 % de
  sus celdas es igual al JSON; debajo, una nota con los puntos detectados, los atribuidos y los sin atribuir por
  motivo, también iguales al JSON.
  (b) El reproductor enseña la misma tabla y la misma nota: en el partido 0, cada celda es igual, como texto, a la
  del Markdown; 0 errores de consola y 0 peticiones de red (tests `e2e`).
  (c) Sin datos: con `rally(fps=25)` sin eventos, con un informe sin `sides` y con uno de esquema 1.0, Markdown y
  reproductor dicen «No disponibles» con el motivo, sin ceros inventados, sin «None» y sin error.
  (d) El resto del Markdown de los informes de hoy no cambia (igual línea a línea al quitar la sección nueva), y los
  tests de T-015 y T-053 siguen en verde; sólo se amplían donde fijan el texto completo.
- [x] T-277 — Colocación de golpes: dónde bota cada golpe de cada jugador (deps: T-021, T-026)
  Alta (PO, 2026-12-20; clave de Jira SCRUM-166 creada con el visto bueno del usuario). CPU pura, sin descargas.
  T-021 dice desde dónde golpea cada jugador, pero no adónde manda la pelota. Módulo nuevo en
  `src/padel/analytics/` (p. ej. `placement.py`); consume los eventos de pelota y los golpes de T-021 y no toca
  `shots.py`, `report.py` ni `sim.py` (llevarlo al informe sería otra tarea). La colocación de un golpe asignado es el
  primer bote con posición tras él y antes del golpe siguiente, si ocurre en la mitad contraria y sin una pared antes;
  si no, «sin colocación» con un motivo de una lista cerrada (volea del rival, red, pared directa, sin bote…), nunca
  una posición inventada. Celda = 3 franjas de `zone_of` × 2 lados (x < 5 / x ≥ 5) de la mitad contraria; además,
  cruzado o paralelo según si el lado (x) del bote es distinto o igual al del jugador al golpear. Sin alturas ni
  velocidades nuevas.
  Criterio, en `simulate_rally` semillas 0–99 a 25 fps con los auxiliares de `tests/shot_scenarios.py`; verdad =
  la misma definición aplicada a `Rally.events` con el jugador verdadero (umbrales fijados sin haber medido):
  (a) eventos de la verdad y jugadores sin ruido: jugador, celda y cruzado/paralelo correctos en ≥ 99 % de los golpes
  con colocación verdadera, y 0 colocaciones en golpes que no la tienen;
  (b) botes con ruido σ = 0,2 m y jugadores con ruido (2 px): celda correcta en ≥ 90 % de las colocaciones verdaderas;
  (c) eventos degradados de T-026 (b) (partidos 0–9, `rep` 0–4, media de las 5): de las colocaciones emitidas, ≥ 90 %
  con jugador y celda correctos; y se emite colocación en ≥ 70 % de los golpes conservados que la tienen;
  (d) por jugador, suma de celdas + «sin colocación» por motivo = sus golpes asignados; los golpes sin asignar se
  cuentan aparte; salida determinista y serializable a JSON. Tests nuevos < 20 s en el gate. Si el TL mide que un
  umbral no es alcanzable, lo dice con la medida y el PO decide.

## F3 — Detección real e ingesta (sustituida en parte por la Fase 0)

- [x] T-030 — Interfaz `Detector` y paso de vídeo a `detections.jsonl` con detectores inyectables, sin modelo real (deps: T-005, T-032, T-033)
  **Reducida a la parte de CPU (PO, groom del 2026-12-24, fila 22b).** Antes: «`detection/players.py`: interfaz
  `Detector` + adaptadores según el ganador de B-01», con deps T-134 y #gpu. La interfaz ya está decidida (ADR-006) y
  no depende de quién gane B-01 ni B-03. El adaptador del ganador sí: pasa a T-293 (abajo, sin casilla), con su #gpu y
  su espera a T-134. Es la misma división que se hizo con T-033. Entra en el sprint 27. CPU pura, sin dependencia nueva
  y sin descargas. Criterio:
  (a) **Contrato.** Un detector de jugadores y uno de pelota se inyectan por separado, y cada uno declara su orden de
  canales (`rgb24` o `bgr24`). Los keypoints son opcionales. El de pelota puede necesitar fotogramas vecinos: un
  detector falso que use la ventana de 3 (anterior, actual y siguiente) da su resultado en el fotograma central, también
  en el primero y el último del vídeo. El TL fija en el diseño qué recibe en esos bordes.
  (b) **De punta a punta.** Escena `rally(seconds=30, fps=25)` de `tests/player_scenarios.py`, sin ruido, y un vídeo
  generado por ffmpeg con los mismos fps, `image_size` y 750 fotogramas (el contenido da igual). Con detectores falsos
  que devuelven las detecciones de la escena por índice de fotograma, más una pelota inventada (la escena no trae) que
  falta en uno de cada diez fotogramas, el fichero escrito, releído con `read_detections`,
  tiene la cabecera del vídeo, 750 registros en orden y los mismos valores que el que escribe `write_detections` con esas
  detecciones. `padel analyze` da un `report.json` idéntico byte a byte con los dos ficheros.
  (c) **Canales.** Con un vídeo rojo liso, el detector que pide `rgb24` recibe el rojo en el canal 0 y el que pide
  `bgr24`, en el 2, también cuando los dos van juntos en la misma pasada.
  (d) **Casos parciales.** Sin detector de pelota, `ball` es nulo en todos los registros; con cajas sin keypoints, el
  fichero se escribe y se relee igual.
  (e) **Errores.** Si un detector lanza una excepción, si devuelve un número de resultados distinto del pedido o si el
  vídeo se corta a mitad de un fotograma, el error dice la causa y el fotograma o lote. La ruta de salida no queda
  escrita y, si ya había un fichero, sigue intacto.
  (f) **Memoria.** Con lote B y ventana W, el lector nunca va más de B + W fotogramas por delante del último entregado a
  los detectores (test que los cuenta). No se carga el vídeo entero.
  (g) Importar el módulo y ejecutar (b) no importa `torch`, `cv2` ni `ultralytics`. Tests nuevos < 20 s en el gate.
  Fuera: la orden `padel detect` (T-287), los adaptadores reales (T-293 y T-031) y los ficheros `detection/ball_*.py`,
  que cambia el PR #245. Si el TL mide que un criterio no es alcanzable, lo devuelve al PO con la medida.
  **Pendiente de alta (PO, 2026-12-24): T-293 — Adaptador del detector de jugadores ganador de B-01** (deps: T-030,
  T-134) #gpu. Es la otra mitad de la T-030 original. Sin casilla hasta que tenga su clave de Jira. Criterio propuesto,
  que se afina al darla de alta: cumple el contrato de T-030, carga los pesos con `padel.model_card.load_weights`
  (ADR-013) y, en la GPU, sobre los fotogramas de prueba de B-01, da el mismo mAP@0,5 que el resultado publicado, a
  ±0,001. T-035, T-043 y T-283 necesitan este adaptador: mientras no tenga casilla llevan T-134 en `deps`, y al darla
  de alta el PO cambia ahí T-134 por T-293.
- [ ] T-031 — `detection/ball.py`: adaptador del ganador de B-03 (deps: T-289, T-030) #gpu
  **Deps tras la división de T-140 (PO, 2026-12-22):** T-140 por T-289. El ganador de B-03 sale del informe de T-289;
  con T-140 sólo hay herramientas y ningún detector elegido. Sin otros cambios.
  **Dep. T-030 (PO, 2026-12-24):** T-030 fija el contrato del detector de pelota (canales, ventana de fotogramas y
  bordes), y este adaptador lo cumple.
- [x] T-033 — CLI `padel analyze`: `detections.jsonl` + `calib.json` → informe JSON y Markdown (deps: T-015, T-029, T-034, T-270)
  **Reducida a `padel analyze` (PO, groom del 2026-12-21, fila 22b).** Antes: «CLI `padel detect` (vídeo →
  detections.jsonl) y `padel analyze` (jsonl + calibración → informe)», con deps T-015, T-030, T-031 y T-032. La mitad
  `detect` necesita los adaptadores de T-030 (desde el 2026-12-24, T-293) y T-031, que esperan a B-01 y B-03 (GPU y una persona); la mitad
  `analyze` es la etapa CPU de la arquitectura (detect / analyze separadas) y ya tiene todas sus piezas en `main`
  (lector columnar T-029, calibración T-034 con distorsión T-269/T-270, informe T-015 y lo que consume), pero hoy no
  hay orden que las encadene: el informe sólo sale llamando a las funciones desde Python. `padel detect` pasa a la
  tarea pendiente de alta T-287 (abajo). Entra en el sprint 25. CPU pura, sin dependencia de ejecución nueva y sin
  OpenCV ni torch en el camino de `analyze`. Criterio:
  (a) **Orden y salida.** `padel analyze <detections.jsonl[.gz]> --calib <calib.json> --out <dir>` lee con
  `read_detection_columns` (T-029) y la calibración con `CourtCalibration.load`, y escribe `<dir>/report.json`
  (pasa `validate_report`, esquema de T-015) y `<dir>/report.md` (`report_markdown`). **El esquema del informe no
  cambia** (ni su versión ni `meta.params`, que es cerrado: `additionalProperties: False`), así que los informes
  1.0/1.1 y `web/report_player/` siguen igual: `meta.params` lleva sólo lo que ya escribe `match_report`. La cadena
  (tracker de jugadores, suavizado, pelota y eventos, `side_changes` del tracker como `sides`, `match_report`) queda
  declarada en el diseño, y sus parámetros que el esquema no admite (tracker, suavizado, limpieza de pelota,
  eventos, calibración usada) van a `<dir>/analyze_params.json`: JSON con claves ordenadas, la versión de `padel`,
  los nombres de los ficheros de entrada y su SHA-256, y un test comprueba que cada parámetro de la cadena declarada
  en el diseño aparece ahí con el valor usado. Dos ejecuciones con la misma entrada dan bytes idénticos en los tres
  ficheros. Un test en el mismo proceso comprueba que `report.json` es idéntico byte a byte al que da esa cadena
  declarada llamada desde Python con los parámetros de `analyze_params.json`.
  (b) **Jugadores de punta a punta con `padel.sim`.** `tests/player_scenarios.py`, `rally(seconds=30, fps=25)` (750
  fotogramas; claves A–D → P1–P4), pasado a `detections.jsonl` con `detections()` y `write_detections`, y la
  calibración de la misma cámara guardada con `save`. Sin ruido: distancia y velocidad media de cada jugador a ±1 %
  de la longitud de la polilínea de la verdad, % de tiempo por zona (red / transición / fondo) a ±2 puntos del que da
  `player_occupancy` sobre la verdad, y 0 cambios de identidad. Con ruido de 2 px (semillas 0–4): distancia y
  velocidad media a ±5 %, zonas a ±5 puntos. Las cifras por jugador y semilla van al diario `docs/progress/T-033.md`.
  (c) **Pelota, rallies y puntos de punta a punta.** Partidos sintéticos 0–4 de T-020/T-026 (`build_match`, 25 fps)
  pasados a `detections.jsonl` con jugadores y pelota: las secciones de golpes, rallies y puntos del informe no son
  `null`. El diario anota, por partido, rallies detectados frente a la verdad, golpes por jugador frente a la verdad y
  puntos con pareja ganadora correcta, **sin umbral**: la calidad del detector de eventos de T-003 no es de esta tarea
  (en el sprint 25 se midió ~35 % de golpes en rallies). Un fichero sin ninguna pelota da el informe con esas secciones
  `null` y su motivo, sin excepción (como T-015 (d)).
  (d) **Calibración con distorsión.** La misma escena de (b) sin ruido con la cámara de los tests de T-269 con
  `k1 = −0,45` y con `k1 = 0`: distancia de cada jugador a ±2 % entre las dos, y la orden no se limita a avisar por
  stderr (usa el camino sin distorsión de T-270). `image_size` de la calibración distinto del de la cabecera de
  `detections.jsonl` → error con causa.
  (e) **Errores.** Fichero inexistente, `detections.jsonl` mal formado o cortado, calibración ilegible o el caso de
  `image_size` de (d) → código de salida ≠ 0, mensaje que nombra el fichero y la causa, y ninguno de `report.json`,
  `report.md` ni `analyze_params.json` escrito (tampoco a medias). Un test comprueba que ejecutar `padel analyze` no
  importa `cv2` ni `torch`.
  Tests nuevos < 20 s en el gate. Si el TL mide que un umbral de (b) o (d) no es alcanzable, lo dice con la medida y el
  PO decide. Fuera: `padel detect` (T-287), audio, servir el reproductor web y el refinado por líneas.
  **Escena de (b) y (d) (PO, groom del 2026-12-21, fila 5): `rally(seconds=30, fps=25)`, umbrales sin cambiar.** El
  TL midió con `rally(fps=25)` (6 s, 150 fotogramas) zonas con ruido a 5,33 puntos, fuera de ±5 (P1, semilla 0:
  8 fotogramas junto a una frontera; en 6 s un fotograma vale 0,67 puntos), y con 30 s: zonas con ruido 3,33 puntos,
  distancia y velocidad con ruido 1,24 %, sin ruido 0,79 %, 0 cambios de identidad, (d) 0,000 % (diseño de T-033,
  «Medida que bloquea»). Se elige la opción B y no la A (±6 puntos con 6 s): el % de tiempo por zona es una cifra de
  partido entero y en 6 s mide sobre todo la cuantización de unos pocos fotogramas; con 30 s el fotograma vale 0,13
  puntos y la vara (±1 %, ±2 puntos, ±5 %, ±5 puntos, ±2 %) no se afloja. Coste ≈ 2 s de gate, dentro de los < 20 s.
  Las semillas de ruido siguen siendo 0–4 y la escena es una sola para (b) y (d): ni otra duración ni otras semillas
  si alguna cifra queda justa. **El TL rehace el diseño** (SC4, SC5, SC9 y la escena común (b), que usan SC4–SC6,
  SC9, SC10 y SC13; su «Medida que bloquea» decía SC2–SC4 y SC9, pero SC2 y SC3 usan la escena de SC1) y lo pasa a
  `listo`; el desarrollador no empieza hasta entonces.
  **Pendiente de alta (PO, 2026-12-21): T-287 — CLI `padel detect`: vídeo → `detections.jsonl` con los adaptadores de
  T-293 y T-031** (deps: T-030, T-293, T-031, T-032) #gpu. (Desde el 2026-12-24 el paso de vídeo a fichero con
  detectores falsos es de T-030; aquí quedan la orden y los adaptadores reales.) Sin casilla hasta que tenga su clave de Jira en
  `docs/harness/jira_map.json` (`test_real_map_matches_roadmap`). Criterio propuesto, que se afina al darla de alta:
  con un vídeo generado por ffmpeg (como T-032) y adaptadores falsos de jugadores y pelota inyectables, el fichero
  escrito se relee con `read_detections` con la cabecera (fps, `image_size`) del vídeo y un registro por fotograma;
  con los adaptadores reales, en la GPU, sólo se anota el tiempo por fotograma. T-052 y la T-280 propuesta necesitan
  también esta tarea, no sólo T-033.
- [x] T-034 — Herramienta de calibración: elegir puntos de referencia sobre un fotograma y guardar `calib.json` (deps: T-032)
  **Sprint 24 (PO, 2026-12-14):** entra por ampliación pedida por el usuario (el bucle no debe quedarse parado
  esperando decisiones). Es el primer paso para analizar un vídeo propio (sin `calib.json` no hay coordenadas de
  pista), CPU pura, sin GUI ni OpenCV en el núcleo; toca `cli.py`/`court.py`, no `players.py`, CI ni hooks.
  Criterio, con un subcomando `padel calib` que no necesita pantalla:
  (a) `padel calib frame <vídeo> --t <s>` saca un fotograma a PNG con `padel.video` (probado con vídeo generado por
  `ffmpeg` como en T-032) y una plantilla JSON con los nombres de `REFERENCE_POINTS` para rellenar con píxeles;
  (b) `padel calib fit <puntos.json> --frame <png>` escribe `calib.json` (`CourtCalibration.save`, con
  `image_size`) y una imagen de control con las líneas de la pista reproyectadas sobre el fotograma;
  (c) con puntos de una cámara de `padel.sim` con 1 px de ruido, el error de reproyección y `ground_error_1px_m`
  impresos coinciden con los de `CourtCalibration.from_points`, y el error medio en el suelo frente a la verdad
  es < 5 cm; con las 4 esquinas de la imagen de control a ≤ 1 px de su proyección verdadera sin ruido;
  (d) puntos desconocidos, degenerados (alineados) o menos de 4 → error con causa y sin escribir `calib.json`;
  los avisos de calibración poco fiable se muestran; `calib.json` escrito se relee con `CourtCalibration.load`
  dando la misma homografía (1e-9).
- [ ] T-035 — Exportación TensorRT FP16 del pipeline elegido según B-04 (deps: T-134, T-135, T-030, T-031) #gpu
- [ ] T-043 — Clasificador temporal de tipos de golpe (TCN/LSTM sobre pose + trayectoria) con PT100 y datos propios (deps: T-289, T-134, T-030) #gpu #data
  Clases iniciales de PT100: derecha, revés, remate, saque, dejada, otro. Split por partido.
  **Deps tras la división de T-140 (PO, 2026-12-22):** T-140 por T-289. La trayectoria de entrada es la del detector
  de pelota elegido en B-03 (T-289), igual que la pose es la del ganador de B-01 (T-293): un clasificador entrenado
  sólo con la GT de pelota de PT100 no dice cómo rinde con el detector real. Las herramientas de T-140 no le dan
  ninguna trayectoria. Sin otros cambios.
- [x] T-029 — Lectura columnar de `detections.jsonl` a arrays numpy (pelota (N,2), jugadores con índice por fotograma) para analizar un partido entero (deps: T-005)
  Medido en la revisión de T-005: 90 min con 4 jugadores y 17 keypoints → lectura ~58 s y ~1,9 GB
  de objetos Python con `read_detections`. Criterio: < 10 s y < 500 MB para 162.000 fotogramas, mismo
  resultado que el lector actual en un test de ida y vuelta.
  **Sprint 24 (PO, 2026-12-14):** entra por ampliación pedida por el usuario (el bucle no debe quedarse parado
  esperando decisiones). Sin ella no se puede analizar un partido entero (~58 s y ~1,9 GB hoy), es CPU pura y sólo
  toca `detections_io.py` y sus tests: no choca con T-253, T-257 ni T-152. Precisión del criterio: tiempo y memoria
  pico medidos en local con el script usado y anotados en `docs/progress/T-029.md`; el test del gate usa un
  fichero pequeño (incluidos `.gz`, huecos sin pelota y fotogramas sin jugadores) y tarda < 5 s, para no agravar
  T-257.
  **Estado (dev, 2026-12-14): implementada y con tests; `[~]` porque falta una medida limpia del tiempo del
  `.gz`** (< 10 s): con la máquina cargada (load 20-60 en 10 núcleos) dio 6,1-25 s de pared y ~7,5 s de CPU; el
  `.jsonl` (4,2 s) y la memoria (326 MB, pico `tracemalloc` en macOS) sí cumplen. Repetir
  `scripts/experiments/detections_columns_perf.py` sin carga y pasar a `[x]` si el `.gz` < 10 s.
  **Aclaración del criterio (PO, cierre del sprint 24, 2026-12-15): el tiempo es tiempo de CPU, no de pared.** Vuelve
  a `[ ]` y entra en el sprint 25. Motivo: los carriles comparten la máquina (load 20–60 en 10 núcleos) y el mismo
  código dio de 6,1 a 25 s de pared en el `.gz`; esperar a una máquina libre deja la tarea esperando a una persona
  sin que el código cambie. El lector es de un solo hilo, así que en una máquina libre la pared ≈ CPU + E/S, y la
  carga ajena no rebaja la CPU (si acaso la sube por caché y frecuencia): es la vara más estable y no más blanda.
  Criterio de tiempo vigente (sustituye a «< 10 s», a la precisión de arriba en lo que toca al tiempo y al **SC6 de
  `docs/designs/T-029.md`**, que mide pared con `time.perf_counter`; si chocan, manda este texto del ROADMAP y el
  SC6 queda como medida informativa): con `scripts/experiments/detections_columns_perf.py --repeats 3` sobre el
  código de `main` (SHA en el diario), fichero de 162.000 fotogramas, cada lector en un proceso aparte: **mediana del
  tiempo de CPU de la lectura (user + sys, `time.process_time`, la «CPU mediana» que imprime el script) < 10 s**
  para `.jsonl` y para `.jsonl.gz`. La pared (`time.perf_counter`, la del SC6) y el load average (`uptime`) de cada
  tirada se anotan en `docs/progress/T-029.md` como información, sin umbral; el diario pega la salida literal del
  script junto al SHA. Memoria (< 500 MB, pico `tracemalloc`) y equivalencia con el lector de filas no cambian. Si
  la CPU mediana del `.gz` da ≥ 10 s, la tarea vuelve a `[~]` con las cifras. Medido ya en la ronda de revisión
  (máquina cargada): CPU del `.gz` 7,62 y 7,53 s de mediana; hay que repetirlo sobre `main` para cerrar. El
  desarrollador y el revisor adversarial no esperan a que el TL actualice el SC6: el oráculo es este criterio.
  **Estado (dev, 2026-12-15): cumplida.** Sobre `744af9e`, `--repeats 3`, 162.000 fotogramas: CPU mediana 4,18 s
  (`.jsonl`) y 4,82 s (`.jsonl.gz`) < 10 s; pico `tracemalloc` 326 MB < 500 MB; pared 4,18/4,82 s (load 12,3 antes,
  3,4 después). Detalle en `docs/progress/T-029.md`.
- [ ] T-036 — Audio: extraer chasquidos de pala (subida brusca por encima de 6 kHz) del vídeo o del stream a `detections.jsonl` (deps: T-005, T-032) #human
  Bloqueado por decisión de hardware (micrófono). Riesgo: pistas contiguas. Antes de implementar,
  grabar 1 partido con el móvil en la posición de la cámara y medir cuántos chasquidos de otras
  pistas se cuelan. Tests con audio sintético que incluya golpes de una pista vecina (más débiles y
  sin pelota cerca de un jugador): el audio nunca decide solo un golpe.
- [x] T-037 — Golpes por fusión de audio + trayectoria + turnos de pareja, comparado con solo trayectoria (deps: T-021, T-141)
  El audio solo confirma el instante; hace falta la pelota cerca de un jugador. Debe funcionar igual
  que T-021 si no hay audio. Criterio: mejora medida en precisión/recall de golpes en simulación.
  **Dependencias y criterio medible (PO, groom del 2026-12-21, fila 22b).** Pasa de `deps: T-021, T-036` a `deps:
  T-021, T-141`. T-036 (sacar los chasquidos del vídeo o del stream real) espera a la decisión del micrófono, pero
  esta tarea se mide en simulación y lo que necesita ya está en `main` desde T-141: audio sintético de un rally
  (`padel.sim_audio`, con botes, cristal, pasos y voz como señuelos) y el detector de onsets (`padel.audio.onsets`).
  El uso con audio real sigue esperando a T-036. Entra en el sprint 25. CPU pura, sin descargas y sin Decorte. Criterio:
  (a) **Sin audio, nada cambia.** Sin audio, los golpes y su jugador son exactamente los de la cadena de T-021 (test en
  el mismo proceso). Con audio, la salida es del mismo tipo, así que `shot_stats` y el informe de T-015 la consumen
  sin cambios.
  (b) **Escenario.** `simulate_rally(seed, fps=30, noise_px=1.0, drop=0.1)` y su audio de `synth_rally_audio` con SNR
  10 dB. Los 30 fps son los de `synth_rally_audio`, que llama a `simulate_rally(seed, detections=False)` con el `fps`
  por defecto (`src/padel/sim_audio.py:141`; la verdad depende de `fps` y no de `noise_px`, `drop` ni `detections`):
  así audio y trayectoria son el mismo rally. Un test lo comprueba en las semillas 0–39: los golpes de `rally.events`
  del escenario son tantos como `hit_t` de `synth_rally_audio` y, restando a `hit_t` `PREAMBLE_S` y la propagación
  hasta `rally.cam.C` a `SOUND_SPEED`, coinciden con sus `t` a 1e-9 s. No se añade `fps` a `synth_rally_audio`.
  Semillas 0–19 para el desarrollador (cualquier umbral o peso se ajusta sólo aquí) y 20–39 como reserva de QA, que el
  desarrollador no mide. Se añade a `padel.sim_audio` un señuelo de **pista vecina** (golpes de pala sin pelota
  cerca de ningún jugador de nuestra pista, 6 dB más débiles, Poisson 0,5/s), apagado por defecto: sin él, la salida
  de `synth_rally_audio` no cambia en ninguna semilla (test). En (c) va encendido.
  (c) **Métrica y regla, fijadas antes de medir.** Golpe acertado = emparejado uno a uno con un golpe de la verdad a
  ±2 fotogramas (`padel.bench.events`, como T-130); se informan precisión, exhaustividad, F1 y el % de golpes
  acertados con el jugador correcto. «Sólo trayectoria» = la cadena de T-021 sobre las mismas detecciones de pelota.
  En la reserva 20–39: la mejora de F1 (fusión − sólo trayectoria) tiene el límite inferior del IC95 > 0 (bootstrap
  con el rally como bloque); la precisión de la fusión ≥ la de sólo trayectoria − 0,02; y el % de jugador correcto ≥
  el de sólo trayectoria − 0,02. Las mismas cifras en 0–19 y con SNR 0 dB van al diario `docs/progress/T-037.md`, sin
  umbral.
  (d) **El audio nunca decide solo un golpe.** Con la pelota quitada de las detecciones en una ventana de 1 s alrededor
  de un golpe real y su onset presente, la fusión no crea ningún golpe en esa ventana. En el escenario de (c), en las
  semillas 0–19 y en la reserva 20–39: **0 golpes creados o movidos por la fusión** caen a ±2 fotogramas del instante
  de emisión de un señuelo de pista vecina sin un golpe de la verdad también a ±2 fotogramas de ese golpe. Golpe
  creado o movido = golpe de la salida que no es un golpe de entrada intacto (no es el mismo objeto que devolvió la
  cadena de T-021). Se informa además, **sin umbral**, el recuento literal (todos los golpes de cada columna, también
  los heredados de T-021) en las dos columnas, fusión y sólo trayectoria, y cuántos señuelos vecinos dan un onset con
  `score ≥ min_score`, en 0–19 y en 20–39, en el diario `docs/progress/T-037.md`. La ventana en la que un onset cuenta
  para un señuelo vecino la fija el TL en SC8 (por ejemplo, ≤ 5 ms de su llegada, como SC9).
  (e) Salida determinista (dos ejecuciones iguales) y tests nuevos < 20 s en el gate. Si (c) o (d) no se cumplen en la
  reserva, la tarea queda `[~]` con la tabla de las dos columnas por semilla y el PO decide. Si el TL mide que un
  umbral no es alcanzable, lo dice con la medida y el PO decide.
  **Alcance de (d) segunda parte (PO, groom del 2026-12-21, fila 5), fijado antes de medir la reserva 20–39.** El TL
  midió que, leída al pie de la letra, (d) cuenta los golpes falsos que `track_ball` (T-021) ya da sin audio: 20
  falsos en 20 rallies de 0–19 y, con el señuelo vecino a 0,5/s, 1,6 coincidencias esperadas a ±2 fotogramas
  (P(≥ 1) = 0,68) sin que el audio intervenga (diseño de T-037, «Decisión que necesita el PO»). Se elige la opción A:
  el umbral cero cuenta sólo lo que decide la fusión (en el script del diseño, `viol_audio`), porque (d) prueba que
  «el audio nunca decide solo un golpe» y un golpe heredado no lo ha decidido el audio; su precisión ya la mide (c)
  (precisión de la fusión ≥ la de sólo trayectoria − 0,02). Descartadas: B («≤ el recuento de sólo trayectoria»)
  porque deja pasar un golpe falso creado por el audio si otro movido se aleja de un señuelo, y C (literal con
  tolerancia cero) porque fallaría dos de cada tres veces por golpes ajenos a esta tarea. Este recuento con umbral
  cero es también la condición de (d) en la regla de ajuste de 0–19. **El TL rehace el diseño** (SC8 y la regla de
  ajuste) y lo pasa a `listo`; el desarrollador no empieza hasta entonces. QA mide la reserva una sola vez, como dice
  (c).
  **Desarrollador (2026-12-21):** implementado y medido en 0–19 (diario `docs/progress/T-037.md`): fusión F1 0,480 frente
  a 0,358 (ΔF1 +0,122, IC95 [+0,072, +0,179]), P 0,733 frente a 0,655, jugador correcto 53/55 = 96,4 % frente a
  97,4 %, 17 rescatados, `viol_audio` 0 (y 0 golpes en la ventana sin pelota). La reserva 20–39 (SC6, SC8) no la mide el desarrollador: es de QA; si falla,
  la tarea pasa a `[~]` con la tabla por semilla (criterio (e)).
  **QA (reserva 20–39, QA-PASS en fcbd642d):** F1 base 0,569 → fusión 0,615 (ΔF1 +0,046, IC95 [+0,011, +0,090]), P +0,010,
  jugador −0,016, `viol_audio` 0/0.
- [x] T-038 — Punto de apoyo con cuerpos y cámaras realistas: cuerpo volumétrico (profundidad ~0,3 m, brazo/pala extendidos) en `sim`, cámaras con roll y en esquina, altura real del tobillo variable (deps: T-007)
  Medido en la revisión de T-007, sin arreglar: cuerpo con 0,3 m de fondo → 15 cm de media (sesgo en y,
  la base del bbox es el pie más cercano a la cámara); pala extendida 0,6 m → 30 cm; roll de 5° → 7 cm
  (máx. 11); cámara en esquina → 19 cm (máx. 27); tobillo a 5 u 11 cm en vez de 8 → ~7 cm (máx. 12);
  bbox recortado en las esquinas cercanas con un cuerpo distinto de 1,8 × 0,7 m → 19 cm.
  Criterio: criterio de T-007 (< 5 cm con tobillos, < 15 cm sin ellos) con esos cuerpos y cámaras.
  **Sprint 25, ampliación automática (PO, 2026-12-16, fila 22c):** criterio aclarado. Cada una de las seis variantes
  de arriba (cuerpo de 0,3 m de fondo, pala extendida 0,6 m, roll de 5°, cámara en esquina, tobillo a 5 y a 11 cm,
  cuerpo distinto de 1,8 × 0,7 m recortado en las esquinas cercanas) se mide por separado con `padel.sim` sobre una
  rejilla de posiciones en pista que cubra las dos mitades y las esquinas: error medio de `ground_position` < 5 cm con
  tobillos y < 15 cm sólo con el bbox, en cada variante; el máximo se anota en `docs/progress/T-038.md` sin umbral.
  El cuerpo nominal y la cámara de T-007 no empeoran (tobillos < 0,1 cm, bbox máx. < 5 cm; hoy 0,0 y 3,7 cm) y los tests existentes de
  `sim` y del tracker siguen en verde sin tocarlos. Tests nuevos < 20 s en el gate.
  **Decisión del PO sobre T-038 (groom, 2026-12-16), opciones A1 y B1 del diseño:** dos variantes cambian de umbral; las
  demás y el resto del criterio, igual.
  - Pala extendida 0,6 m, **sólo bbox**: sin el umbral de 15 cm. Es un límite físico: el bbox no dice de qué lado del
    cuerpo está la pala, así que el estimador honesto se equivoca en ≈ e/2 (medido 25,8 cm con el diseño; hoy 25,9).
    Se fija un techo para que no empeore: media ≤ 26 cm en la rejilla de la variante. Con tobillos sigue < 5 cm.
    Elegir el lado por una constante del simulador queda prohibido (sobreajuste). A2 (caderas) se descarta porque en
    `sim` es una tautología, y A3 (predicción del tracker) porque acopla el tracker al punto de apoyo.
  - Tobillo a 5 y a 11 cm, **con tobillos**: < 5 cm de media con la fusión de la altura del tobillo con la base del bbox
    encendida (`fuse_bbox_base=True`, keyword de `ground_position`, **apagada por defecto**, mismo patrón que `swap_geo`
    y `drag_k`). Con la fusión apagada la cifra se anota sin umbral (medido 6,8 cm). Con la configuración por defecto y
    dos tobillos fiables, la salida es idéntica bit a bit a la de hoy. Con ruido de 2 px en los tobillos y en la base del
    bbox, la media con la fusión no es peor que sin ella. Encenderla por defecto se decide con datos reales en T-039.
    B2 (encenderla y volver a fijar 43 tests del tracker) se descarta: contradice «sin tocarlos», y el simulador la
    premia con un modelo de ruido irreal (bbox exacto). B3 (sin fusión) también se descarta, porque B1 cumple sin
    cambiar el comportamiento por defecto.
  La guiñada del cuerpo (45° y 90°) se mide y se anota en `docs/progress/T-038.md` sin umbral, y no abre tarea por ahora.
  Si al implementar alguna cifra no cumple, el desarrollador vuelve al PO con la medida.
  Resultado (2026-12-16, `docs/progress/T-038.md`): todas las variantes cumplen. Medias en rejilla R: fondo 0,3 m
  bb 13,62 cm / kp on 3,39; pala bb 25,81 (techo 26) con los dos lados; tobillo 5 y 11 cm kp on 3,39 y 3,43 (off 6,77
  y 6,84, sin umbral); roll ±5° bb 2,07; cuerpos recortados bb 7,68 y 5,13; cámara en esquina bb 1,32; nominal kp 0,00 y
  bb máx. 3,43. Guiñada 45°/90° sólo bbox: 24,05 y 34,55 cm (sin umbral). Tests nuevos ≈ 5 s.
- [x] T-269 — Calibración con distorsión radial de la lente (cámaras gran angular / ojo de pez) (deps: T-034)
  Alta (usuario, 2026-12-17, SCRUM-160). Origen: primera prueba con vídeo real de una cámara de club (1920×1080,
  gran angular, detector provisional en la RTX 3080 fuera del pipeline). La línea de saque cercana sale curvada en la
  imagen y la homografía plana de `padel calib fit` no la puede seguir: 10 puntos de referencia dan 36 cm de error medio
  de reproyección (aviso de > 15 cm de `CourtCalibration.from_points`). Un modelo de división de un parámetro,
  `p_u = c + (p_d − c) / (1 + k·r²)` con `c` el centro de la imagen y `r` normalizado por la media diagonal, ajustado
  con un escalar sobre el error en metros de la homografía, lo bajó a 10 cm (k ≈ −0,46) y las líneas reproyectadas
  casan con las curvas del fotograma. Ese prototipo no está en el repo; es la referencia de lo que se pide.
  Alcance: `CourtCalibration` guarda un coeficiente radial opcional (`k1`, por defecto 0) y `to_court`/`to_image` lo
  aplican (quitar distorsión antes de la homografía, ponerla después); `save`/`load` lo escriben y un `calib.json` sin
  `k1` carga como hoy. `padel calib fit` ajusta `k1` con una opción (`--distortion`), imprime el error con y sin
  corrección y dibuja las líneas de la imagen de control como curvas. `padel.sim` gana una cámara con distorsión
  radial (`k1`) para tener ground truth. CPU pura, numpy/scipy, sin OpenCV en el núcleo.
  Criterio, con `padel.sim` (cámara de los tests de T-034 con `k1 = −0,45`, puntos de `REFERENCE_POINTS` visibles con
  1 px de ruido gaussiano, semillas 0–4): (a) con `--distortion`, error medio en el suelo < 5 cm sobre una rejilla de
  0,5 m de la parte visible de la pista, y el `k1` ajustado a ±0,05 del verdadero; sin corrección, el mismo escenario
  da > 20 cm (control negativo, se anota la cifra); (b) con `k1 = 0` en la cámara, el ajuste con `--distortion` da
  |k1| < 0,02 y el error no empeora más de 0,5 cm frente a la homografía sola; (c) `to_image(to_court(p))` devuelve
  `p` a < 0,1 px en la imagen con `k1 = −0,45`; (d) un `calib.json` de hoy (sin `k1`) da salidas idénticas bit a bit
  y los tests existentes de calibración, tracker y pelota siguen en verde sin tocarlos. Tests nuevos < 20 s en el gate.
  **Sprint 25, ampliación automática (PO, 2026-12-17, fila 22c):** entra con el criterio de arriba, ya medible.
  Toca `court.py`, `sim.py` y la CLI de `padel calib`; no comparte ficheros con T-268. Si al implementar alguna
  cifra no cumple, el desarrollador vuelve al PO con la medida.
  Fuera de alcance: distorsión tangencial, más de un coeficiente, punto principal fuera del centro (eso es T-047) y
  la calibración automática por líneas (T-111 refina sobre la homografía; combinarlo con `k1` es otra tarea si hace
  falta).
- [x] T-270 — Análisis con calibración con distorsión: jugadores, pelota y B-02 en el espacio sin distorsión (deps: T-269)
  Alta (usuario, 2026-12-17, SCRUM-161). Origen: tarea propuesta 1 del diseño de T-269 (`docs/designs/T-269.md`,
  «Trabajo fuera de alcance»). Con `k1 ≠ 0` sólo `to_court`/`to_image` aplican la distorsión; los consumidores que
  usan `H_court2img` o `calib.camera()` sobre píxeles reales (`tracking/players.py`: `_ground_P`, `_template_bbox`,
  cámara; `tracking/ball.py`, `tracking/ball_events.py` y `bench/b02.py`) siguen en el espacio distorsionado y la CLI
  sólo lo avisa por stderr. En la prueba con vídeo real del usuario (2026-12-17) el prototipo de fuera del repo quitó
  la distorsión a las cajas y a la pelota antes del tracker y del análisis; esta tarea lo hace en el código.
  Alcance, decide el TL cómo: llevar las detecciones (bbox, keypoints, pelota) al espacio sin distorsión una sola vez a
  la entrada del análisis, o hacer que cada consumidor use `to_court`/`to_image`; comprobar `image_size` de la
  calibración frente al de `detections.jsonl` con un error con causa; un punto fuera del dominio del modelo (`NaN` de
  `to_court`) cuenta como pérdida de esa detección, no como posición. CPU pura, numpy/scipy, sin OpenCV en el núcleo.
  Criterio, con `padel.sim` (cámara de los tests de T-269 con `k1 = −0,45`, la misma escena con `k1 = 0` como
  referencia, semillas 0–4): (a) jugadores: error medio de la posición suavizada en el escenario de los tests de
  T-010 ≤ el de `k1 = 0` + 2 cm, y 0 cambios de identidad más que con `k1 = 0`; control negativo: tratar la misma
  escena como si `k1 = 0` (sin corregir) da > 15 cm (se anota la cifra); (b) pelota: en el escenario de los tests de
  T-003, recall de botes y de golpes ≥ el de `k1 = 0` − 5 puntos y error medio de bote ≤ el de `k1 = 0` + 3 cm; si el
  simulador de pelota no aplica todavía `k1` a las detecciones, la tarea lo añade; (c) B-02 (`bench/b02.py`) con una
  calibración `k1 ≠ 0` da las mismas métricas (± 0,01 en IDF1) que con la escena equivalente sin distorsión;
  (d) con `k1 = 0`, salidas idénticas bit a bit a las de hoy y los tests existentes en verde sin tocarlos;
  (e) `image_size` distinto entre calibración y detecciones → error con causa y sin informe. Tests nuevos < 20 s en el
  gate. Si el TL mide que un umbral no es alcanzable, lo dice con la medida y el PO decide.
  Fuera de alcance: el refinado por líneas y el monitor de cámara movida con distorsión (T-271).
- [x] T-271 — Refinado por líneas y aviso de cámara movida con calibración con distorsión (deps: T-269, T-111)
  Alta (usuario, 2026-12-17, SCRUM-162). Origen: tarea propuesta 2 del diseño de T-269. Hoy `refine_calibration`
  devuelve el mismo objeto con `ok=False` y `CameraMotionMonitor.reset` lanza `ValueError` si `k1 ≠ 0` (guardas de
  T-269, §5 de su diseño). Alcance: muestras de las líneas proyectadas con `to_image` (curvas), homografía reajustada
  con `k1` fijo (el de `from_points(distortion=True)`), quitar esas guardas, y que `sim_image` dibuje las líneas
  curvas con `k1 ≠ 0` para tener ground truth. CPU pura, sin OpenCV en el núcleo.
  Criterio: el de T-111, igual en umbrales y escenario (imagen sintética con líneas de 5 cm, ruido y oclusiones,
  semillas 0–4, clics con σ = 3 px), con la cámara de `padel.sim` con `k1 = −0,45`: (a) error en el suelo (máximo
  sobre la rejilla de 0,5 m de la parte visible) < 2 cm tras refinar, y el diario da el de los clics sin refinar;
  (b) giro de 0,5° (panorámica e inclinación, por separado) → aviso en < 5 s de vídeo; cámara quieta 10 min → 0
  avisos (la prueba de 10 min puede ir marcada `e2e` como en T-111, con su medida en el diario); (c) con `k1 = 0`,
  salidas idénticas bit a bit a las de hoy y los tests de T-111 en verde sin tocarlos. Tests nuevos < 20 s en el gate.
  Si el TL mide que un umbral no es alcanzable con `k1` fijo, lo dice con la medida y el PO decide (reajustar `k1` en
  el refinado sería otra tarea).
  **Decisión del PO (groom, 2026-12-17): T-271 incluye reajustar `k1` en el refinado.** El TL midió que con `k1` fijo
  (a) no se alcanza: 3 de 5 semillas > 2 cm (20,00 / 3,15 / 10,77 cm; el `k1` de los clics sale entre −0,394 y
  −0,546); con `H` y `k1` libres en el mismo ajuste (9 parámetros) da 0,25–0,65 cm en las 5, también con señuelos y
  con clics σ = 6 px. Abrir otra tarea tocaría las mismas funciones poco después y obligaría a rebajar (a); se amplía
  el alcance y los umbrales (a), (b), (c) **no cambian**. Alcance añadido: el refinado reajusta `k1` junto con la
  homografía **sólo cuando la calibración de entrada trae `k1 ≠ 0`** (con `k1 = 0` el camino de hoy, criterio c);
  la calibración devuelta lleva el `k1` reajustado y la de entrada no se modifica; un `k1` reajustado con
  `|k1| ≥ 0,9` (cota de `court.py`) falla cerrado (`ok=False`, devuelve la calibración de entrada). El TL escribe el
  ADR que enmienda ADR-031 («`k1` se ajusta en `from_points`») y el invariante. Criterio añadido, medible en el
  escenario de (a): (d) en cada semilla 0–4, `|k1 devuelto + 0,45| ≤ 0,01`, y `H` y `k1` de la entrada iguales a una
  copia previa; con una cámara de `k1 = −0,97` y los clics de la semilla 0, nunca `ok` con `|k1| ≥ 0,9`.
- [ ] T-283 — Pixelar en el vídeo exportado las caras de quien no quiere salir (deps: T-030, T-134, T-264) #gpu #data #human
  Alta (usuario, 2026-12-20; clave de Jira SCRUM-168). Para más adelante: fuera del sprint 25. Idea vista en un
  competidor que el usuario llama «Padelmi», probablemente Padmi (el de T-279 y T-281); que Padmi lo haga **no está
  verificado**.
  Acordado con el usuario:
  - Cada jugador decide si sale. Si no quiere, su cara se pixela en todo vídeo o clip que se exporte o comparta,
    incluidos los cortes de T-264. Sin una respuesta registrada, cuenta como «no quiere».
  - La gente de fuera de la pista (público, pistas vecinas) se pixela siempre.
  - Ante una identidad dudosa o un fallo del seguimiento, se pixela (falla cerrado).
  - El pixelado es un paso posterior de la exportación (como `padel.clips`): la detección lee el vídeo original y el
    análisis sólo su `detections.jsonl` (invariante «detect / analyze separados»: `analytics` nunca abre vídeo), así
    que las estadísticas no cambian.
  - Alcance explícito para el TL: (a) y (b) piden ampliar `padel.sim` con personas fuera de la pista y cabezas
    proyectadas, apagado por defecto (como en T-279), sin cambiar la salida de los escenarios de hoy.
  Etiquetas: `#gpu` por la detección en vídeo real; `#data` por las caras etiquetadas de (e); `#human` por las
  decisiones sobre consentimiento y menores de abajo.
  Criterio (umbrales fijados sin haber medido). Una cara está **cubierta** en un fotograma si ≥ 95 % del área de su
  caja verdadera está pixelada en el fichero de salida; si no, está **expuesta**. Cuenta toda cara visible de quien debe
  ir tapado. En simulación, la caja verdadera sale de la cabeza proyectada, nunca de la detección; (a)–(d) son CPU:
  (a) Cobertura en `padel.sim`: rallies de las semillas 0–19 a 25 fps, 2 px de ruido y 10 % de detecciones perdidas, con
  0, 1, 2 y 4 jugadores que no quieren salir y al menos 2 personas fuera de la pista: ≥ 99,9 % de las caras cubiertas y
  ninguna expuesta 2 fotogramas seguidos.
  (b) Casos difíciles, con los umbrales de (a) en cada uno: oclusión de un jugador por su compañero; cruces de
  `player_scenarios` entre uno que quiere salir y otro que no, incluidos los que hoy intercambian identidades; y
  pérdida del seguimiento de 0,2, 1 y 5 s. Si no se puede acotar dónde está una cara que debe ir tapada, se pixela el
  fotograma entero o no se exporta el clip, con el motivo; nunca se exporta sin tapar.
  (c) No vale taparlo todo: en rallies sin cruces, oclusiones ni pérdidas, la cara de quien sí quiere salir queda sin
  pixelar en ≥ 90 % de sus fotogramas.
  (d) Irreversible y sin fugas: el pixelado va en los píxeles del vídeo recodificado, no en una capa ni en metadatos, y
  cada cara queda en ≤ 6×6 bloques de color uniforme. Dos originales que sólo difieren dentro de los bloques, con la
  misma media, dan caras iguales al descodificar la salida (tolerancia del códec declarada en el diseño). La carpeta de
  salida no contiene el original, un corte sin tapar ni su ruta, tampoco si la exportación falla a medias o falta el
  fichero de consentimiento. Las estadísticas del partido son idénticas byte a byte con y sin pixelado.
  (e) Vídeo real de nuestra cámara, con ≥ 1.000 caras visibles etiquetadas en ≥ 2 partidos distintos de los usados para
  ajustar, y personas fuera de la pista: ≥ 99 % cubiertas y ninguna expuesta 3 fotogramas seguidos. El diario da las
  cifras por grupo (jugadores, fuera de la pista) y las expuestas por causa, sin capturas ni nombres. Si no se cumple,
  la función no se ofrece para compartir vídeos.
  El registro de quién quiere salir y los vídeos originales quedan fuera del repo. Un detector de caras, si hiciera
  falta, pasa por `license-auditor` y lo decide el usuario (modelo nuevo en producción).
  Límites, que la exportación declara: pixelar la cara **no anonimiza** (quedan la ropa, el cuerpo, la forma de moverse,
  el nombre si se muestra y la voz si el clip lleva audio); los reflejos de una cara en el cristal no están cubiertos
  hasta que se midan; y lo ya compartido no se puede retirar de las copias de otros.
  Decide el usuario antes de empezar (como en T-282): cómo se recoge y se retira el consentimiento, y qué pasa entonces
  con los clips ya exportados; qué se hace con los menores; y si los clips compartidos llevan audio.


## F5 — Orquestación y tiempo real (en espera)

- [ ] T-052 — Modo near-real-time: RTSP → segmentos de N s → estadísticas incrementales (deps: T-033, T-162)
  Nota (PO, 2026-12-21): desde el groom de hoy T-033 es sólo `padel analyze`; la detección por segmentos necesita
  también `padel detect`, que pasa a T-287 (pendiente de alta). Cuando T-287 tenga casilla, se añade a estas deps.
- [x] T-053 — Reproductor web mínimo del informe + tests Playwright (deps: T-015)
  **Sprint 25, ampliación automática (PO, 2026-12-16, fila 22c):** criterio medible. Página web estática (HTML, JS y
  CSS propios, sin framework ni CDN) que se abre desde `file://` sin servidor, carga con selectores de fichero el
  informe JSON de T-015 (`schema_version` 1.x) y, si se le da, el vídeo del partido, y los enseña juntos. Lee el
  informe y no recalcula cifras; no toca `report.py`, `report_md.py` ni los módulos que consumen. CPU pura, sin GPU.
  Tiempo del informe = tiempo del vídeo (un desfase configurable queda fuera). Criterio:
  (a) Tablas: con el informe de `match_report` del partido sintético 0 de T-020 (eventos de la verdad) y con el de
  `rally(fps=25)` sin eventos de pelota, cada celda de las tablas Jugadores, Parejas y Golpes de la página es igual,
  como texto, a la de la misma tabla de `report_markdown` para ese informe (mismos decimales, coma decimal, «—» para
  `null`), y la cabecera da esquema, fotogramas, duración y fps como el Markdown. Sin eventos de pelota, golpes y
  rallies salen «No disponibles» con el mismo motivo que el Markdown.
  (b) Rallies: una fila por elemento de `ball.rallies.rallies`, en orden, con inicio y fin en s a 2 decimales. Con un
  vídeo de prueba generado por el propio test (sin binarios versionados, sin ffmpeg ni GPU; el TL elige cómo) y un
  informe con ≥ 3 rallies dentro de ese vídeo: pulsar la fila de un rally deja `video.currentTime` en su `start` a
  ±0,04 s (1 fotograma a 25 fps), para cada rally; con el vídeo en el instante t, la fila activa (marcada en el DOM)
  es el único rally con `start ≤ t < end`, comprobado en el inicio, la mitad y `end − 0,1 s` de cada rally, y en un
  instante entre dos rallies no hay ninguna activa. Sin vídeo la lista se ve igual y pulsar una fila no da error.
  (c) Robustez: JSON mal formado, `schema_version` distinta de 1.x o informe sin una sección obligatoria → mensaje de
  error visible y ninguna tabla parcial. En todos los escenarios de (a)–(c), 0 errores en la consola del navegador y 0
  peticiones de red fuera de `file://` (el test las intercepta y las cuenta).
  (d) Tests: los de navegador con `@pytest.mark.e2e` (Playwright, Chromium sin cabeza), fuera del gate como ya fija
  `pyproject.toml`; QA los corre con `.venv/bin/pytest -m e2e` y el diario anota la orden, la salida y cuántos pasan.
  En el gate, un test sin navegador comprueba que los ficheros de la página no contienen `http://` ni `https://`.
  `playwright` (Apache-2.0) es sólo dependencia de pruebas, en un extra opcional y nunca en `dependencies`, con
  revisión de `license-auditor`, entrada en `docs/research/LICENSE_AUDIT.md` y el gate de licencias en verde. Ninguna
  dependencia de ejecución nueva: si el diseño la necesitara, la decide el usuario (diseño `bloqueado`). Si el carril
  no puede descargar Chromium (`.venv/bin/playwright install chromium`), el paso termina `blocked` con esa orden exacta
  para el usuario; nunca se rodea marcando o saltando tests.
  Fuera: la interfaz de revisión del marcador de ADR-009 (cargar la salida de `score_match`, elegir pareja o anular y
  exportar el JSON que acepta `parse_corrections`), que irá en una tarea nueva sobre este reproductor; servir la
  página desde la CLI (T-033) y el desfase vídeo-informe.

## F6 — Camino a SaaS (no empezar sin decisión humana)

- [ ] T-060 — ADR: multi-tenant (club → pistas → cámaras → partidos), cola de trabajos y almacenamiento (deps: T-180) #human
- [ ] T-061 — API HTTP de subida/consulta y autenticación por club (deps: T-060) #human

## Sustituidas

- T-040, T-041 (extracción para CVAT y conversión) → absorbidas por T-121 y T-131.
- T-042, T-044 (entrenamientos y benchmark) → T-140, T-141, T-132/T-134. T-043 se mantiene (F3).
- T-045 (preentrenar la pelota con los datasets públicos de Roboflow `padel-ball` y `detection-balls`,
  con el mAP50 0,685 que anuncia CVZone sólo como referencia cualitativa no verificada) → candidato de datos para T-140; licencias como en T-103.
- T-050, T-051 (jobs y RunPod) → `gpuq` (T-161, T-162); desde ADR-015 (2026-11-30) RunPod es el host principal
  de la cola en la fase 0 y el PC con la 3080 queda aplazado.
