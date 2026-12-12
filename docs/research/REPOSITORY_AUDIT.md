# Auditoría de repositorios (P0 + P1)

Fecha: 2026-11-29 · Rama: `auto/dev` · Reproducible con `scripts/research/run_audit.sh`.

## Método y niveles de evidencia

Cada afirmación lleva su nivel de evidencia:

| Código | Significado |
|---|---|
| **[A]** | **Anunciado**: lo dice el README, la web o el paper. No comprobado. |
| **[C]** | **Verificado leyendo el código** en el SHA indicado. |
| **[E]** | **Verificado ejecutando**. En esta fase: **ninguno**. Ver "Qué NO se ha hecho". |

Pasos aplicados a cada repositorio:

1. `scripts/research/fetch_repos.sh` clona fuera del repo, con `--filter=blob:limit=2m` y sin ejecutar hooks.
   Los pesos y vídeos grandes quedan listados con su tamaño, pero no se descargan.
2. `scripts/research/audit_repos.py` extrae los hechos objetivos a `research/inventory/repos.json`: SHA,
   fechas, licencia por patrón de texto, dependencias, tests, CI y pesos.
3. `scripts/research/capability_signals.py` cuenta indicios por funcionalidad en el código, para saber dónde leer.
4. Lectura manual de los módulos clave y comparación de hashes de ficheros entre repos para detectar copias.

**Qué NO se ha hecho:**
- No se ha ejecutado código externo ni cargado ningún peso. Los pesos `.pt`/`.pth` son pickles y ejecutan
  código al cargarse.
- No hay GPU en el entorno de auditoría.
- No se ha accedido a CVZone, que es de pago (resuelto en T-101, 2026-12-12: ver su sección en P0).

Por tanto, ninguna métrica de terceros de este documento está reproducida por nosotros.

## Tabla factual (generada)

Fuente: `docs/research/_generated_repo_table.md`. Regenerar con `scripts/research/run_audit.sh`.

> **Nota (T-101, 2026-12-12):** la tabla generada y `research/inventory/{candidates,repos}.json` son anteriores
> a T-101 y siguen marcando cvzone-padel como `not_accessible` / `access: paid`. El estado vigente es el de
> la sección de CVZone en P0: auditado sin ejecutar, condiciones propietarias que impiden reutilizarlo.

| Repo | Prior. | SHA analizado | Último commit | Licencia (fichero) | .py / LOC | Ficheros test | CI | Pesos en repo |
|---|---|---|---|---|---|---|---|---|
| cvzone-padel | P0 | — | — | propietaria (CV Academy; auditado en T-101, no reutilizable) | — | — | — | — |
| padex | P0 | `d1b95137ea` | 2026-03-10 | GPL-3.0 | 60 / 12 488 | 18 | no | — (GitHub Releases) |
| padeltracker | P0 | `176f47ca22` | 2026-04-06 | **ninguna** | 12 / 2 669 | 3 | no | `padel_ball_best.pt` 6,3 MB |
| padel-cv-pipeline | P0 | `f6ba8ee71b` | 2026-01-06 | **ninguna** (sólo badge "MIT") | 29 / 7 133 | 1 (vacío) | no | — |
| padel_analyzer | P1 | `ea9500febc` | 2026-07-19 | **ninguna** | 168 / 23 564 | 56 | no | — (no publicados) |
| ball_tracking_padel | P1 | `4506a4d12e` | 2023-10-18 | MIT | 26 / 5 303 | 0 | no | — (no publicados) |
| yashsakhuja-padel-analytics | P1 | `d6b41fa00d` | 2026-02-19 | ninguna | 12 / 3 404 | 0 | no | — |
| padelytics-ai-system | P1 | `1af205d8fe` | 2025-04-28 | ninguna (código compartido con un repo NC-SA) | 32 / 6 149 | 0 | no | — |
| shaylesh121-padel-analytics | P1 | `f5fc3284d9` | 2026-05-12 | ninguna | 2 / 223 | 1 | no | — |
| joao-padel_analytics | P1 | `c9f8042ea1` | 2024-10-22 | **CC BY-NC-SA 4.0** | 30 / 5 824 | 0 | no | — (Google Drive) |
| muneebsaddal-padel-analytics-system | P1 | `0034b80550` | 2026-10-21 | ninguna (código compartido con un repo NC-SA) | 49 / 9 711 | 1 | no | 4 × YOLO `.pt` (150 MB) |
| simrangupta-padel-analytics | P1 | `7516291b9a` | 2026-05-20 | ninguna | 7 / 946 | 0 | no | — |
| andresgilvicente-padel-ai-system | P1 | `0723c6e595` | 2026-10-29 | ninguna | 5 / 1 964 | 0 | no | yolov8n-pose `.pt/.onnx/.engine` |
| awesome-padel | P1 | `a93c8eb248` | 2026-04-26 | ninguna | 5 / scrapers | 0 | no | — |
| wasb-sbdt | P1 | `923462cacd` | 2023-11-23 | MIT | 60 / 6 511 | 1 | no | — (Google Drive, sin pádel) |
| padelvic | P1 | `7ab7f482f3` | 2024-01-27 | "sólo investigación", licencia definitiva pendiente | 0 | 0 | no | — (dataset en Dropbox) |

> **Sin licencia = todos los derechos reservados.** Podemos leer el código para aprender, pero no copiarlo,
> modificarlo ni redistribuirlo, y tampoco sus pesos. Afecta a 10 de los 15 repos públicos (11 contando PadelVic, que sólo tiene un texto "sólo investigación" en el README). Ver `LICENSE_AUDIT.md`.

---

## P0

### CVZone — Real Time Padel Analysis

- **Estado:** auditado en T-101 (ver «Resuelto» abajo). En esta auditoría inicial (2026-11-29) no había acceso: el código y los modelos están tras la membresía de CV Academy, y `www.computervision.zone`
  tampoco era accesible desde el entorno de auditoría.
- **Anunciado [A]** (vídeo de YouTube y web): YOLO11, BoT-SORT, OpenCV, detección de pelota, impactos por
  audio, estadísticas y segmentación de puntos, en tiempo real.
- **Riesgos:**
  - Legal: las condiciones de la membresía son desconocidas; es probable que prohíban redistribuir y, quizá, el
    uso comercial.
  - Técnico: YOLO11 es de Ultralytics, con licencia AGPL-3.0.
- **Acción (cumplida, ver abajo):** tarea `#human` T-101. Que el usuario obtenga los ficheros y las condiciones de uso. Después se
  auditan con el mismo procedimiento, sin ejecutar nada hasta revisarlo.
- **Resuelto (T-101, 2026-12-12):** código auditado sin ejecutar (`docs/ANALISIS_CVZONE.md`). Las condiciones
  de CV Academy confirman el riesgo legal: licencia de visualización personal, no comercial y temporal, que prohíbe
  modificar, copiar, usar comercialmente, exhibir en público, descompilar y transferir o replicar en otro
  servidor. No se reutiliza nada literal; sólo ideas reimplementadas con nuestros tests.

### Padex (`rondo-labs/Padex`)

| Campo | Valor |
|---|---|
| URL / SHA | https://github.com/rondo-labs/Padex · `d1b95137ea559ea0150939faf7232a9eb884d590` |
| Mantenimiento | 61 commits, 1 autor; el último, 2026-03-10 (hace 264 días). Alpha (`Development Status :: 3`). v0.1.0 en PyPI. |
| Licencia | **GPL-3.0** [C]. Dependencias: Ultralytics **AGPL-3.0**, SAHI (MIT), Polars/PyArrow (MIT/Apache), pydantic (MIT), lap (BSD-2). |
| Arquitectura [C] | Paquete `src/padex` con estrategias intercambiables (ABC) para detección de jugador, pose, pelota, bote, golpe y punto. Esquemas pydantic, E/S en JSONL y Parquet, visualización y CLI `padex process/calibrate`. Muy modular y limpia. |
| Dependencias | numpy, opencv-python, ultralytics≥8.1, polars, pyarrow, pydantic, lap, sahi, plotly, scipy. Python ≥3.11. |
| Hardware | [A] "~5 FPS en Apple Silicon"; un vídeo de 2 min tarda unos 12 min. Sin cifras CUDA. Selector de dispositivo en `tracking/device.py`. |
| Modelos [C] | `yolo26m.pt`, `yolo26m-pose.pt`, `ball_detection_TrackNet.pt` (BallTrackerNet a 640×360) y `ball_detection_TrackNetV3.pt` (arquitectura de qaz812345/TrackNetV3, de **bádminton**). Fallback con SAHI+YOLO. MLP de eventos (`events/bounce.py: EventMLP`). |
| Pesos | Se descargan de GitHub Releases v0.1.0 al primer uso, en formato pickle. **Procedencia y datos de entrenamiento no documentados** [C]. |
| Datos | El README menciona "broadcast footage". No documenta el dataset de entrenamiento. `scripts/generate_weak_labels.py` sugiere etiquetado débil. |
| Funcionalidades | Lo [A] vs [C]: |
| · Jugadores | [C] YOLO + ByteTrack, clasificador de equipo por color de camiseta (k-means de histogramas). |
| · Calibración | [C] homografía interactiva de 12 puntos. |
| · Pelota | [C] TrackNet / TrackNetV3 / SAHI-YOLO + Kalman. |
| · Botes | [C] por velocidad, con clasificador de superficie por geometría (suelo / pared). |
| · Golpes | [A] "15 tipos". [C] la taxonomía tiene 15 tipos y hay un `PoseBasedShotTypeClassifier`, un árbol de reglas sobre pose y zona; el docstring del módulo dice "Phase 2: only SERVE + UNKNOWN". **Sin evaluación publicada.** |
| · Puntos | [C] segmentación por pausas de pelota visible (> 3 s). |
| · Ganador / marcador | [C] **no**. Sólo cuenta "winners" por golpe. |
| · Exportación | [C] vídeo anotado, informe HTML, JSON/Parquet. |
| · RTSP / tiempo real / audio | [C] no. |
| Instalación | `pip install padex` o `uv sync`. |
| CUDA / WSL2 | Sin restricciones específicas. Depende de PyTorch y Ultralytics, que sí soportan CUDA en WSL2. **No verificado.** |
| Tiempo real | **No** en su diseño actual (procesa fotograma a fotograma en batch, ~5 FPS [A]). |
| Calidad de código | Alta para su tamaño: tipado, ABC, docstrings, esquemas, `CLAUDE.md`. Sin CI. |
| Tests | 18 ficheros [C]. No ejecutados por nosotros. |
| Reutilización | **Alta como referencia de arquitectura** (interfaces y esquemas de datos). Copiar código obliga a GPL-3.0 en lo que distribuyamos. Un SaaS sin distribución no activa la GPL, pero sí la AGPL de Ultralytics. |
| Riesgos técnicos | Pensado para broadcast, no para cámara fija. Pesos sin procedencia. Clasificador de golpes por reglas sin validar. Un solo autor y sin actividad desde marzo. |
| Riesgos legales | GPL-3.0 (copyleft) + AGPL-3.0 (Ultralytics) + pesos de licencia desconocida. |

### PadelTracker (`HugoFernandezz/PadelTracker`)

| Campo | Valor |
|---|---|
| URL / SHA | https://github.com/HugoFernandezz/PadelTracker · `176f47ca22…` |
| Mantenimiento | 3 commits el mismo día (2026-04-06): publicación única de un proyecto académico. |
| Licencia | **Ninguna** [C] → no reutilizable, pesos incluidos. Además, los pesos derivan de `yolov8n.pt` (AGPL-3.0). |
| Arquitectura [C] | 9 scripts numerados (`00_descargar_modelos` … `08_comparar_val_baseline_v2`) que se comunican por CSV. Sin paquete ni orquestador. |
| Modelos | `padel_ball_best.pt` (YOLOv8n fine-tuned, 6,3 MB, pickle) [C]. YOLOv8-Pose + ByteTrack para jugadores [C]. El `padel_wpt.onnx` que cita el README **no está en el repo** [C]. |
| Dataset | PadelTracker100 [C]: sólo 2 vídeos (`2022_BCN_FinalF_1`, `2022_BCN_FinalM_1`). |
| Métricas | [A] test: mAP@0,5 = 0,9103 · mAP@0,5:0,95 = 0,6397 · P = 0,881 · R = 0,863 · hit-rate 75 %. |
| **Validez de las métricas** | **[C] Sobreestimadas.** `07_preparar_dataset.py` baraja fotogramas de los 2 vídeos y los divide 80/10/10 *por fotograma* (`random.shuffle(todos)`). Fotogramas consecutivos casi idénticos caen en train y test: la cifra mide memorización del mismo partido, no generalización a otra pista o cámara. |
| Rendimiento GPU / ONNX / TensorRT | [A] Entrenado en una RTX 4090 (unas 6,6 h). Aparece "onnx" en el código, pero no hay benchmarks de inferencia ni motor TensorRT. |
| Adaptación a cámara fija | Ninguna: todo es broadcast del WPT. |
| Calidad | Media-baja: scripts lineales, desarrollado con "vibecoding" [A]. 3 ficheros de test. Su propia salida incluye `heatmap_jugador_26.png` [C], señal de que el tracking crea IDs espurios (debería haber 4). |
| Reutilización | Ninguna legal. Utilidad: confirma que un YOLOv8n a 1280 px detecta pelotas de unos 10 px en broadcast. |

### padel-cv-pipeline (`FilDro/padel-cv-pipeline`)

| Campo | Valor |
|---|---|
| URL / SHA | https://github.com/FilDro/padel-cv-pipeline · `f6ba8ee71b…` |
| Mantenimiento | 17 commits, 1 autor; el último, 2026-01-06. |
| Licencia | **Ninguna** (badge "MIT" en el README sin fichero LICENSE) [C]. Sus pesos de pelota vienen de `Joao-M-Silva/padel_analytics` (**CC BY-NC-SA**) [C]. |
| Arquitectura [C] | Paquete `padel_cv` (detección, tracking, transformación, post-proceso, visualización) con configuración YAML. Bien organizado. |
| Contradicciones | El README dice "TrackNetV4 (TypeA/TypeB)"; `models/README.md` usa **TrackNetV2** (27 canales: 8 fotogramas + fondo) descargado de Google Drive [C]. Badge "Status-Production" sin tests reales: `tests/` sólo tiene `__init__.py`. |
| Jugadores | [C] YOLOv8 + BoT-SORT. **Consolidación de tracks offline**: fusiona por ejemplo "10 IDs → 4 jugadores" con clustering espacio-temporal por cuadrantes, y huecos de hasta 250 fotogramas. Útil como idea, pero **incompatible con tiempo real** (mira al futuro). |
| Rendimiento | [A] CPU i7: 5-10 fps; RTX 3090: 25-30 fps. Sin metodología ni scripts de benchmark. |
| Reutilización | Ninguna legal. Idea aprovechable: post-proceso de consolidación como etapa offline opcional. |

## P1

### padel_analyzer (`jpliem/padel_analyzer`) — la referencia metodológica más sólida

- **SHA y actividad:** `ea9500febc`. 122 commits entre 2026-03-24 y 2026-07-19, 1 autor.
- **Licencia:** **ninguna** [C].
- **Arquitectura** [C]: backend FastAPI + frontend React.
  - **Detectores conectables:** TrackNet, YOLO, "fast".
  - **Tracking de pelota:** compuerta de "pelota activa" + Kalman.
  - **Jugadores:** YOLO + **re-ID con OSNet**.
  - **Audio:** impulsos de audio (`cv/audio_events.py`) y fusión de contactos (`logic/contact_fusion.py`).
  - **Altura de la pelota:** ajuste balístico monocular con `z` restringida por la gravedad.
  - **Reglas y marcador:** motor de reglas FIP (`logic/padel_rules.py`) y marcador con punto de oro, deuce y tie-break
    (`logic/scoring_engine.py`).
  - **Revisión humana:** cada punto propuesto pasa por un "review ledger" que un humano confirma.
  - **Auditoría VLM:** auditoría opcional con un VLM local (Ollama) que nunca puntúa.
- **Cámara fija:** sí, es su caso de uso [A][C], con datos de PadelVic Panasonic.
- **Métricas publicadas** [C] en `cv/model_registry.py`:
  - Pelota con `tracknet_padel.pt`: **P = R = 0,635 a 15 px**.
  - Evaluado sobre **52 etiquetas visibles** de un rally reservado, con split *group-safe* por rally
    (`models/ball_labels.py: group_safe_split`).
  - Registra los candidatos rechazados (uno "colapsó" a 0,0) y sus limitaciones: una sola cámara, benchmark
    pequeño, parte de las etiquetas nacieron de sugerencias del modelo.
  - Es la evaluación **más honesta** de todo el conjunto, pero el test es demasiado pequeño para concluir nada.
- **Tests:** [A] "550+". [C] 56 ficheros y unas 565 funciones `def test_` (incluidos métodos de clase),
  coherente con lo anunciado. No ejecutados.
- **RTSP** [C]: el modo live acepta `rtsp_url` (`backend/main.py:1358-1388`, `POST /live/start`) y abre
  la fuente con `cv2.VideoCapture` (`src/pipeline/live_manager.py:43`). El estado se emite por WebSocket.
  Latencia y robustez **no verificadas**.
- **No implementado [C]:**
  - Detección de cambios de lado.
  - Clasificación de tipos de golpe.
- **Pesos:** `tracknet_padel.pt` no está en el repo.
- **Reutilización:** ninguna legal del código. **Muy alta como referencia de diseño:**
  - registro de modelos con evidencia;
  - split por rally;
  - compuerta de etiquetas antes de cambiar el modelo;
  - motor de reglas con revisión humana;
  - honestidad sobre la profundidad monocular.
- **Acción opcional:** pedir licencia al autor (T-102 `#human`).

### ball_tracking_padel (`michele98/ball_tracking_padel`) — MIT

- **SHA y actividad:** `4506a4d12e`. Último commit 2023-10-18; está inactivo.
- **Licencia:** MIT [C], la única con código de pelota específico de pádel y **licencia permisiva**.
- **Qué es:** el código de la tesis de máster "Ball Tracking for Padel Videos" (UPC/URV/UB, M. Calvanese).
- **Método** [C, PDF]:
  - TrackNetV2 (UNet con encoder VGG13) para detección por heatmap.
  - Ajuste de **parábolas** a partir de "tripletes semilla" y conexión de trayectorias mediante un grafo (networkx).
  - Filtra los rebotes en pared según la dirección de la aceleración.
- **Métricas** [A, tesis] en validación (WPT broadcast 1280×720 a 25 fps):
  - tasa de detección 93,0 %;
  - error medio 1,42 px;
  - 96,9 % de las detecciones a menos de 5 px.
- **Validez de las métricas:** la validación sale del **mismo partido de 2020** que se usa en train ("split between
  train and validation set"), así que probablemente hay fuga.
- **Disponibilidad:** pesos y datos **no publicados** ("will be made available soon").
- **Calidad:** notebooks + paquetes, sin tests. Dependencias de 2022 (torch 1.12).
- **Reutilización: alta para el ajuste de trayectorias**, que es portable y MIT. Hay que conservar el aviso de
  copyright.

### WASB-SBDT (`nttcom/WASB-SBDT`) — MIT

- **SHA:** `923462cacd`. 6 commits (2023-11). Paper BMVC 2023 (arXiv 2311.05237).
- **Qué ofrece:** baseline y reimplementaciones de 6 métodos de detección de pelota (DeepBall, BallSeg,
  TrackNetV2, ResTrackNetV2, MonoTrack, WASB). Pesos en Google Drive para fútbol, tenis, bádminton, voleibol y
  baloncesto. **Nada de pádel.**
- **Probado por los autores** con Python 3.8 y CUDA 11.3 (Dockerfile). Hay que portarlo a versiones actuales.
- **Reutilización: alta**:
  - el código de entrenamiento y evaluación (MIT) para comparar arquitecturas con un mismo protocolo;
  - los pesos de tenis como punto de partida del fine-tuning, con su licencia por verificar.

### Familia "padel_analytics" (Joao-M-Silva → Padelytics, muneebsaddal)

- **Copia de código** [C]: `joao-padel_analytics` (**CC BY-NC-SA 4.0**) comparte por hash git exacto 22 ficheros
  `.py` con `padelytics-ai-system` y 21 con `muneebsaddal-padel-analytics-system`. Estos dos comparten 18 entre
  sí, y ninguno incluye licencia. Las cifras incluyen el `__init__.py` vacío y algunos ficheros diminutos; sin
  el vacío son 21, 20 y 17. La conclusión de copia se mantiene.
- **Quién copió a quién:** no se puede determinar. El primer commit de Padelytics (2024-08-10) es anterior al
  primero del repo de Joao (2024-09-10), pero ese repo puede ser una re-publicación.
- **Consecuencia:** se trata toda la familia como **NC-SA o de licencia incierta**. No se usa nada en un
  producto comercial.
- **Funcionalidad** [A][C]:
  - jugadores (YOLO + ByteTrack vía `supervision`);
  - pose de 13 puntos;
  - clasificación de gestos (volea de derecha/revés, bandeja, remate…);
  - pelota con TrackNet;
  - keypoints de pista;
  - velocidades;
  - Streamlit.
- **muneebsaddal** añade 4 pesos YOLO (150 MB), uno de ellos entrenado con "zenodo" según el nombre, y
  utilidades de conversión de datasets. Sin licencia.

### Resto de P1

- **yashsakhuja/Padel-Analytics:**
  - Lo bueno: detección **automática** de líneas de pista para la homografía [A], que conviene revisar como idea
    (T-110), y dashboard Streamlit.
  - Riesgo: **descarga partidos de YouTube** como paso del pipeline, contrario a los términos de YouTube.
  - Sin licencia ni tests.
  - Calibración automática revisada en T-110: ver la subsección siguiente.

### Calibración automática por líneas de yashsakhuja (T-110, sólo lectura)

Revisado `src/court_detector.py` @ `d6b41fa` (sin ejecutar nada; sin licencia: **no se copia código**).

- **Qué hace** [C]: tres estrategias sobre **un solo fotograma**, en este orden (`court_detector.py:69-73`):
  1. segmenta la superficie por color HSV (5 rangos fijos: azul, celeste, turquesa, verde, naranja) y aproxima el
     mayor contorno a un cuadrilátero (`:122-159`); si no sale, Hough sobre las líneas blancas dentro de la máscara
     (`:161-175`) y, en último caso, el **rectángulo rotado mínimo** del contorno (`:177-180`);
  2. Hough global sobre Canny, dos grupos por ángulo y la recta más extrema (por ρ) de cada grupo; sus 4
     intersecciones son las esquinas (`:184-196`, `:230-276`);
  3. el mayor contorno cuadrilátero de la imagen de bordes (`:200-226`).
  Con esas 4 esquinas calcula la homografía (`findHomography` con RANSAC, `:78`). La validación sólo exige que la
  imagen proyectada tenga una relación de aspecto entre 0,3 y 8 y que toque la pista (`:331-350`).
- **Problemas con nuestra cámara fija** (análisis propio):
  - Usa sólo las **4 esquinas exteriores**. Con la cámara tras el fondo cercano, las esquinas cercanas suelen
    quedar fuera de la imagen o tapadas (ya lo vimos en T-007 con los bboxes recortados): entonces la "esquina"
    es el borde de la imagen y la homografía sale mal.
  - En una pista real, las rectas más extremas de Hough suelen ser los perfiles de los cristales, la malla, la
    red o la publicidad, no las líneas del suelo. Nada comprueba que sean líneas blancas sobre la superficie.
  - El color de la superficie no basta: el contorno de la moqueta incluye zonas fuera de las líneas, y el color
    del exterior suele ser el mismo. El rectángulo rotado de último recurso no es una proyección en perspectiva.
  - La validación acepta homografías plausibles pero erróneas (p. ej. tomar la línea de saque como fondo). No
    usa las líneas de saque, la central ni la red, que darían redundancia y error de reproyección.
- **Viabilidad:** baja como calibración automática completa, y poco necesaria: con una cámara fija se calibra
  **una vez** a mano (12 puntos, validada por T-008) y se reutiliza.
- **Lo que sí vale la idea** (a implementar desde cero, con tests en `padel.sim`):
  - **refinado por modelo**: partir de la calibración manual, proyectar las líneas conocidas de la pista
    (fondo, saque, central, laterales) y ajustar la homografía a los bordes blancos encontrados a lo largo de
    cada línea (subpíxel, robusto a oclusiones), con el error de reproyección como control;
  - **detección de movimiento de la cámara**: comprobar periódicamente que las líneas siguen donde la
    calibración dice y avisar (o recalibrar) si la cámara se ha movido o girado.
  Propuesto como T-111 (`#hold`).
- **shaylesh121/padel-analytics:** 223 líneas. Clasificación derecha/revés/remate por pose. Demostración sin
  valor reutilizable.
- **Simrangupta001/padel-analytics:** 946 líneas, sin tests. Funcionalidades anunciadas muy por encima del
  código. Descartado.
- **andresgilvicente/padel-ai-system:** proyecto de asignatura (ICAI):
  - "árbitro de saque" con YOLOv8n-pose sobre la cámara de un móvil, más calibración intrínseca con tablero;
  - incluye un `.engine` TensorRT que **no es portable** entre GPU y versión de TensorRT;
  - sin licencia.
- **Awesome-Padel:** lista de enlaces más 5 scripts `.py` de scraping (Reddit, TikTok, Quora) para generar
  datasets. Sirve para descubrir recursos; el código no aporta al pipeline.
- **PadelVic:** dataset, no software. Ver `DATASET_INVENTORY.md`.

## Conclusiones de la auditoría

1. **Ningún repositorio sirve como base directa** para un sistema de cámara fija y casi tiempo real con licencia
   limpia:
   - Padex es el único con licencia, pero está orientado a broadcast, es offline y obliga a GPL.
   - padel_analyzer es el más maduro funcionalmente, pero no tiene licencia.
2. **Los componentes reutilizables con licencia permisiva** son genéricos:
   - detección: RF-DETR (Apache-2.0);
   - tracking: ByteTrack y BoT-SORT (MIT), `roboflow/trackers` (Apache-2.0);
   - pelota: WASB-SBDT (MIT), `ball_tracking_padel` (MIT, ajuste de parábolas);
   - utilidades: `supervision` (MIT).
   Ultralytics (AGPL-3.0) vale para la fase personal; para el SaaS obliga a liberar el código o a comprar una
   licencia Enterprise.
3. **Las métricas publicadas de pelota en pádel no son comparables entre sí** y en dos casos tienen fuga
   train/test. Hacen falta benchmarks propios: `docs/benchmarks/BENCHMARK_PROTOCOL.md`.
4. **El cuello de botella no es el código, son los datos de cámara fija:**
   - PadelTracker100 es broadcast y sólo tiene 2 partidos;
   - PadelVic es de cámara fija, pero sólo para investigación y sin etiquetas de pelota;
   - el dataset de audio de Decorte tiene plano fijo por torneo, 99 rallies y ninguna licencia declarada (T-103).
   Grabar y etiquetar nuestros propios partidos es imprescindible (T-120).
