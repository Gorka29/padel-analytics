# Comparativa de modelos y frameworks

Fecha: 2026-11-29. Versiones y licencias tomadas de la API de PyPI (`research/inventory/frameworks_pypi.json`) y de
los ficheros LICENSE de cada repositorio. **Ninguna cifra de rendimiento de este documento está medida por
nosotros.** Las columnas "publicado" vienen de sus autores y no son comparables entre sí, porque usan datos,
resoluciones y hardware distintos.

## Detección (jugadores y pelota)

| Familia | Versión verificada | Licencia código / pesos | Notas |
|---|---|---|---|
| Ultralytics YOLOv8 / YOLO11 / YOLO26 | `ultralytics` 8.4.220 (2026-11-26) | **AGPL-3.0** / AGPL-3.0 | Ecosistema más cómodo (pose, tracking integrado, export ONNX/TensorRT). La AGPL obliga a publicar el código de un servicio en red o a comprar licencia Enterprise. Válido para la fase personal. |
| RF-DETR (N/S/M/L, Seg, Keypoint) | `rfdetr` 1.12.1 (2026-11-12) | **Apache-2.0** | Transformer de detección en tiempo real. La variante Keypoint permite pose. Los tamaños Atto/Femto/Pico/XL/2XL (`rfdetr[plus]`) van con **PML 1.0**: evitarlos. |
| SAHI (inferencia por recortes) | `sahi` 0.14.1 | MIT | Mejora objetos pequeños a costa de N inferencias por fotograma: **incompatible con el tiempo real** salvo con ROI. |

**Hipótesis a contrastar (T-131):**
- *Jugadores:* RF-DETR-S/M frente a YOLO11/26-s/m, ambos ajustados con nuestros datos.
- *Pelota en un solo fotograma:* frente a modelos temporales (siguiente apartado).

**Métricas:** mAP, P/R a la tolerancia definida, latencia p50/p95/p99 en la RTX 3080 con FP16 y TensorRT, y VRAM.

## Pelota (temporal / heatmap)

| Modelo | Origen / licencia | Pesos de pádel disponibles | Publicado (no reproducido) |
|---|---|---|---|
| TrackNetV2 (UNet-VGG13) | Varias reimplementaciones; MIC (MIT), WASB (MIT) | No con licencia utilizable (MIC no publicó pesos; JOA es NC-SA) | MIC: detección 93 % en val (WPT, posible fuga) |
| TrackNetV3 | qaz812345 (bádminton), usado por Padex | Padex: pesos de procedencia y licencia desconocidas | — |
| WASB (HRNet + entrenamiento consciente de posición) | nttcom, MIT | No (sólo fútbol, tenis, bádminton, voleibol, baloncesto) | Supera a 6 métodos en 5 deportes (BMVC 2023) |
| YOLOv8n fine-tuned (pelota) | PadelTracker (sin licencia) | Sí, **no utilizable** (sin licencia, pickle) | mAP@0,5 = 0,91, **con fuga** |
| TrackNet "padel" de padel_analyzer | sin licencia, no publicado | No | P = R = 0,64 @15 px (n = 52, split por rally) |

**Conclusión:** hay que **entrenar nuestro propio detector de pelota**.

Candidatos de partida, por orden:
1. WASB (MIT), inicializado con pesos de tenis si su licencia lo permite.
2. TrackNetV2/V3 reimplementado a partir de código MIT.
3. RF-DETR o YOLO de un solo fotograma, con ROI y alta resolución.

Datos de entrenamiento:
- PadelTracker100 (etiquetas CC-BY-4.0). Los vídeos hay que obtenerlos aparte (derechos del WPT).
- Nuestra cámara fija (CVAT).

## Tracking multiobjeto

| Tracker | Licencia | Notas |
|---|---|---|
| ByteTrack (`ifzhang/ByteTrack`) | MIT | Último commit 2022-12; integrado también en `supervision` y en `trackers`. |
| BoT-SORT (`NirAharon/BoT-SORT`) | MIT | Último commit 2022-10; re-ID + compensación de movimiento de cámara (inútil con cámara fija). |
| `roboflow/trackers` | Apache-2.0, `trackers` 2.7.1 | Implementaciones mantenidas y desacopladas del detector. |
| BoxMOT | **AGPL-3.0**, `boxmot` 26.0.0 | Evitar por licencia. |
| Nuestro `PlayerTracker` | propio | Húngaro en coordenadas de pista + restricciones de pádel. Sólo validado en sintético. |

**Hipótesis (T-132):** con 4 personas en una pista cerrada, un asignador en coordenadas de pista con restricciones
(4 identidades fijas, red como barrera) iguala o supera a ByteTrack o BoT-SORT en IDF1 e ID switches, con menos
latencia. Medir con HOTA/IDF1 usando TrackEval.

## Pose

Candidatos: YOLO-Pose (AGPL), RF-DETR Keypoint (Apache-2.0) y RTMPose / MMPose (Apache-2.0, a verificar).

Necesidad real:
- **tobillos**, para el punto de apoyo (T-006);
- **muñecas, codos y hombros**, para clasificar golpes.

## Audio

Sin modelo público de pádel. Referencia: Decorte et al. 2024, una SED-net CRNN sobre 40 bandas log-Mel con
**F1 = 0,92** en detección de golpes publicado (cámara fija de Play Sports). Es una vía barata y muy precisa para
detectar **cuándo** hay golpe; la visión decide **quién** golpea.

## Inferencia / optimización

| Runtime | Licencia | Uso previsto |
|---|---|---|
| PyTorch (`torch` 2.15.0) | BSD / Apache | Entrenamiento y referencia FP32/FP16. |
| ONNX Runtime GPU (1.32.0) | MIT | Formato intermedio **seguro** (sin pickle) y portable a la CPU/MPS del Mac. |
| TensorRT (11.5) | **Propietaria NVIDIA** (redistribución restringida) | Inferencia FP16/INT8 en la RTX 3080. Los motores no son portables: se generan en cada máquina. |

## Matriz de benchmarks pendiente

| ID | Comparación | Datos | Métrica principal |
|---|---|---|---|
| B-01 | Detector de jugadores: RF-DETR-S/M frente a YOLO11/26-s/m | PadelVic main + nuestra cámara | mAP@0,5, recall a la distancia de la cámara, latencia |
| B-02 | Tracker: propio frente a ByteTrack, BoT-SORT y trackers | Posiciones GT de PadelTracker100 + nuestra cámara | IDF1, HOTA, ID switches |
| B-03 | Pelota: WASB frente a TrackNetV2/V3 frente a YOLO/RF-DETR fine-tuned | PT100 (train F, test M) + PadelVic + nuestra cámara | F1 @ 4/8/15 px, error de bote (m), FPS |
| B-04 | Runtime: PyTorch FP32 / FP16 / ONNX / TensorRT FP16 / INT8 | Clip fijo de 60 s | Latencia p50/p95/p99, VRAM, Δ precisión |
| B-05 | Audio frente a visión para golpes | Dataset de Decorte + nuestra cámara | F1 temporal ±50 ms |
