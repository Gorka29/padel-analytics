# Comparativa de modelos y frameworks

Fecha: 2026-11-29. Versiones y licencias tomadas de la API de PyPI (`research/inventory/frameworks_pypi.json`) y de
los ficheros LICENSE de cada repositorio. **Ninguna cifra de rendimiento de este documento está medida por
nosotros.** Las columnas "publicado" vienen de sus autores y no son comparables entre sí, porque usan datos,
resoluciones y hardware distintos.

## Detección (jugadores y pelota)

| Familia | Versión verificada | Licencia código / pesos | Notas |
|---|---|---|---|
| Ultralytics YOLOv8 / YOLO11 / YOLO26 | `ultralytics` 8.4.220 (2026-11-26) | **AGPL-3.0** / AGPL-3.0 | Ecosistema más cómodo (pose, tracking integrado, export ONNX/TensorRT). La AGPL obliga a publicar el código de un servicio en red o a comprar licencia Enterprise. Válido para la fase personal. |
| RF-DETR (N/S/M/L, Seg, Keypoint) | `rfdetr` 1.12.1 (2026-11-12) | **Apache-2.0** / Apache-2.0 sólo según el README ([A]) | Transformer de detección en tiempo real. Exportación ONNX/TensorRT sin operadores propios ([C], T-105). Keypoint es «Preview». Los tamaños Atto/Femto/Pico/XL/2XL viven en el paquete aparte `rfdetr_plus` con **PML 1.0**: no instalarlo. Detalle en «Lectura a fondo». |
| SAHI (inferencia por recortes) | `sahi` 0.14.1 | MIT | Mejora objetos pequeños a costa de N inferencias por fotograma: **incompatible con el tiempo real** salvo con ROI. |

**Hipótesis a contrastar (T-131):**
- *Jugadores:* RF-DETR-S/M frente a YOLO11/26-s/m, ambos ajustados con nuestros datos.
- *Pelota en un solo fotograma:* frente a modelos temporales (siguiente apartado).

**Métricas:** mAP, P/R a la tolerancia definida, latencia p50/p95/p99 en la RTX 3080 con FP16 y TensorRT, y VRAM.

## Pelota (temporal / heatmap)

| Modelo | Origen / licencia | Pesos de pádel disponibles | Publicado (no reproducido) |
|---|---|---|---|
| TrackNetV2 (UNet-VGG13) | Varias reimplementaciones; MIC (MIT). La de WASB deriva de `milesial/Pytorch-UNet` (**GPL-3.0**, T-105): no copiarla | No con licencia utilizable (MIC no publicó pesos; JOA es NC-SA) | MIC: detección 93 % en val (WPT, posible fuga) |
| TrackNetV3 | qaz812345 (bádminton), usado por Padex | Padex: pesos de procedencia y licencia desconocidas | — |
| WASB (HRNet + entrenamiento consciente de posición) | nttcom, MIT (código; **pesos sin licencia**, T-105) | No (sólo fútbol, tenis, bádminton, voleibol, baloncesto) | Supera a 6 métodos en 5 deportes (BMVC 2023); cifras optimistas: checkpoint elegido con el test y fuga en fútbol (T-105) |
| YOLOv8n fine-tuned (pelota) | PadelTracker (sin licencia) | Sí, **no utilizable** (sin licencia, pickle) | mAP@0,5 = 0,91, **con fuga** |
| TrackNet "padel" de padel_analyzer | sin licencia, no publicado | No | P = R = 0,64 @15 px (n = 52, split por rally) |

**Conclusión:** hay que **entrenar nuestro propio detector de pelota**.

Candidatos de partida, por orden:
1. WASB (MIT) reimplementado (HRNet de `wasb.yaml`, 1,5 M parámetros) y entrenado **desde cero**: sus pesos no
   tienen licencia y están entrenados con vídeo de retransmisión (T-105). Los pesos de tenis, como mucho, en un
   experimento «sólo personal».
2. TrackNetV2/V3 reimplementado a partir de código MIT.
3. RF-DETR o YOLO de un solo fotograma, con ROI y alta resolución.

Datos de entrenamiento:
- PadelTracker100 (etiquetas CC-BY-4.0). Los vídeos hay que obtenerlos aparte (derechos del WPT).
- Nuestra cámara fija (CVAT).

### Medido en B-03 (T-289, 2026-12-23): entrena `FinalF_1`, prueba `FinalM_1`, semilla 0

**Lectura obligada de la tabla.** Las diez filas son `incomplete` (manifiesto sin control pHash y pesos no comprobados frente
a su ficha): el protocolo (§6) no permite decidir con ellas. Sólo semilla 0; **no hay ganador** y nada de esto elige detector.
Un solo partido de test, de retransmisión, no de nuestra cámara. La verdad de terreno es semiautomática (ruido de ≈ 2 px,
estimado, no medido; sesgo a favor de YOLO). La nota es la del rango etiquetado (`labeled-range/v1`, regla fijada después de
ver la primera nota de test); la del clip entero es más baja y está en el informe. Sin semilla 1 (SC-GPU2 no pasa), sin
PadelVic (sin GT de pelota, T-291) y sin filas MF. Informe completo (umbrales estricto y laxo, con y sin pelota, FP/1000,
clip entero, latencia y VRAM): `docs/progress/T-289.md`.

#### Nota principal: rango etiquetado, umbral f1opt (`ball_f1@8px` principal, `@4px` secundaria)

| modelo | semilla | selección | estado | umbral | P@8 | R@8 | F1@8 | IC95 F1@8 | P@4 | R@4 | F1@4 | IC95 F1@4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wasb@288x512 | 0 | raw | incomplete | 0.4700 | 0.9350 | 0.8309 | 0.8799 | 0.8650–0.8953 | 0.8418 | 0.7480 | 0.7921 | 0.7737–0.8115 |
| wasb@288x512 | 0 | tracker | incomplete | 0.4100 | 0.9465 | 0.7932 | 0.8631 | 0.8479–0.8793 | 0.8528 | 0.7147 | 0.7777 | 0.7582–0.7981 |
| tracknetv2@288x512 | 0 | raw | incomplete | 0.5300 | 0.9404 | 0.8156 | 0.8736 | 0.8592–0.8889 | 0.8407 | 0.7291 | 0.7810 | 0.7616–0.8015 |
| tracknetv2@288x512 | 0 | tracker | incomplete | 0.5000 | 0.9491 | 0.7733 | 0.8522 | 0.8359–0.8696 | 0.8523 | 0.6944 | 0.7653 | 0.7440–0.7877 |
| yolo11s@1280 | 0 | raw | incomplete | 0.1800 | 0.7611 | 0.7977 | 0.7790 | 0.7513–0.8047 | 0.7427 | 0.7783 | 0.7601 | 0.7321–0.7862 |
| yolo11s@1280 | 0 | tracker | incomplete | 0.2800 | 0.6917 | 0.6104 | 0.6485 | 0.5427–0.7404 | 0.6744 | 0.5950 | 0.6322 | 0.5290–0.7225 |
| tracknetv2bg@288x512 | 0 | raw | incomplete | 0.5000 | 0.9393 | 0.8407 | 0.8873 | 0.8705–0.9040 | 0.8364 | 0.7486 | 0.7901 | 0.7690–0.8122 |
| tracknetv2bg@288x512 | 0 | tracker | incomplete | 0.5100 | 0.9541 | 0.7936 | 0.8665 | 0.8478–0.8854 | 0.8545 | 0.7108 | 0.7761 | 0.7524–0.8005 |
| wasb@576x1024 | 0 | raw | incomplete | 0.5100 | 0.9494 | 0.8429 | 0.8930 | 0.8794–0.9066 | 0.8446 | 0.7498 | 0.7944 | 0.7751–0.8143 |
| wasb@576x1024 | 0 | tracker | incomplete | 0.5300 | 0.9634 | 0.7938 | 0.8704 | 0.8559–0.8858 | 0.8636 | 0.7116 | 0.7803 | 0.7594–0.8019 |

- Fila de `yolo11s@1280`: repetición de T-286, sin EMA.
- `wasb@576x1024`: «RTX 4090 con tope de 26 h, ampliado de 12 h por decisión del usuario». Los demás, RTX 3080 y tope de 12 h
  (en los JSON sólo consta el de `yolo11s@1280`; los otros tres no lo registran).
- Los IC95 de F1@8 de los dos primeros (`wasb@576x1024` y `tracknetv2bg@288x512`, `raw`) se solapan: 0,57 puntos de
  diferencia no es una mejora demostrada. También se solapan con el IC95 del primero (0,8794–0,9066) los de `wasb@288x512`
  (0,8650–0,8953) y `tracknetv2@288x512` (0,8592–0,8889); el único que no se solapa es el de `yolo11s@1280` (0,7513–0,8047).
  Que dos IC95 se solapen no demuestra que los modelos sean iguales.
- IC95: bootstrap por bloques de 900 fotogramas contiguos (30 s a 30 fps). No es por fotograma, ni por rally como pide
  [`BENCHMARK_PROTOCOL.md`](../benchmarks/BENCHMARK_PROTOCOL.md), porque PT100 no marca rallies (ADR-021 y diseño de T-140).
- Los pesos son `research_only`.
- **Reanudaciones:** `wasb@288x512` y `wasb@576x1024` (éste, deducido de su duración) se entrenaron con reanudaciones; de
  los dos TrackNetV2 no consta. Que en GPU equivalgan a un entrenamiento seguido no está acreditado (SC-GPU4, diario de
  T-289).

#### Ficheros

| fichero | SHA-256 |
|---|---|
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-288x512-raw_mac.json` | 1d97304997e9c59bfe25a2b72dbee81d779249621c36305c47644245138c289e |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-288x512-tracker_mac.json` | d9ff125fb42769496ef152c49fb7fcba42b76aeed0145abc90b01893875dae2a |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2-288x512-raw_mac.json` | 7712d9e311bcb002d2613256d34c92201822a2c33f4253ef7123f1df68db9d0c |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2-288x512-tracker_mac.json` | 13d1205b1f0e09df6189c631661e25b6442923b967c14fbc2853376587072dc5 |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_yolo11s-1280-raw_mac.json` | 44cb2afb1249d5bba86ddb518f238cad27d2aa5169fea45d3dde174adcbdfcc8 |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_yolo11s-1280-tracker_mac.json` | 60a745811dec8f79e7a2edc5156dded2d046db18bedc68a6c95945e1b8a3f9ce |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2bg-288x512-raw_mac.json` | 3c23af34ef6211511ff038412d5a42a9e2ec3af66cf25807d7a5bc20fce75d0d |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2bg-288x512-tracker_mac.json` | d5efb98012e1167a16b1f3ae7a189568ce11960a51ba5c5d1a2806f69a942c98 |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-576x1024-raw_mac.json` | 5cf07ea0223b034ce5d8d4899f92470d1d17f86924e24a6cf7c11b131637eaaf |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-576x1024-tracker_mac.json` | e498b73b6d1f6c2e80ce3096c4b0e2e52deca89f25f31c5f46c5e00c9bd1cdd7 |

## Tracking multiobjeto

| Tracker | Licencia | Notas |
|---|---|---|
| ByteTrack (`ifzhang/ByteTrack`) | MIT | Último commit 2022-12; integrado también en `supervision` y en `trackers`. |
| BoT-SORT (`NirAharon/BoT-SORT`) | MIT | Último commit 2022-10; re-ID + compensación de movimiento de cámara (inútil con cámara fija). |
| `roboflow/trackers` | Apache-2.0, `trackers` 2.7.1 (Beta) | SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU y McByte; sin DeepSORT. Sin N fijo: ID nuevo tras cada ocultación larga. Su «ByteTrack» no es el original. Re-ID por defecto con pesos NC (T-105). |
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

## Lectura a fondo (T-105, 2026-11-29)

Tres auditorías de sólo lectura (agente `researcher`, sin ejecutar código ni cargar pesos). Evidencia: [C] código
en el commit indicado, [A] documentación o paper. Afirmaciones clave revisadas a mano en los clones.

### RF-DETR (`roboflow/rf-detr` @ `2d89f9c` y la etiqueta 1.12.1 = `f29e2a8`)

- **Exportación** [C]: `export(format="onnx" | "tensorrt", opset_version=17, shape=(h, w))`, exportador clásico de
  `torch.onnx`. Alto y ancho fijos (sólo el batch puede ser dinámico); forma no cuadrada si cada lado es múltiplo
  de 32 (detección) o 24 (Keypoint/Seg). Atención deformable en PyTorch puro (`grid_sample`): **ningún operador
  propio**. TensorRT por polygraphy; con TRT ≥ 11 convierte todo el grafo a FP16 sin excluir normalizaciones
  (riesgo teórico de desbordamiento; sus cifras en T4 dan −0,1 a −0,2 AP [A]). Sin medidas en Ampere.
- **Resolución por defecto** [C]: N 384, S 512, M 576, L 704, Keypoint 576. Se puede subir (recalcula la
  codificación posicional). `predict()` estira la imagen, no hace letterbox. Cuenta propia: a 512×512 un jugador
  del fondo (60–120 px de alto a 1080p) queda en 28–57 px → probar 544×960 o 1088×1920.
- **Entrenamiento** [C]: batch 4, `grad_accum_steps` 1, `batch_size="auto"` (sonda de memoria), AMP bf16 en
  Ampere, EMA y multiescala hasta base + 160 px activados. **Sin cifras de VRAM**: que S o M quepan en 10 GB hay
  que medirlo.
- **Licencias**: código Apache-2.0 [C]; pesos de `repo.roboflow.com` con MD5, sin fichero de licencia propio
  (Apache-2.0 sólo según el README [A]); preentrenados en COCO + Objects365 (licencia de O365 sin verificar). La
  frontera PML es el paquete `rfdetr_plus`: si está instalado, el resolvedor de pesos lo usa solo [C].
  Keypoint (17 puntos COCO) está en el paquete Apache, como «Preview».
- **Seguridad** [C]: carga con `weights_only=True`; pickle completo sólo con `trust=True` (reanudar, `best_model`,
  conversión de checkpoints antiguos). Al importar activa TF32 en todo el proceso
  (`torch.set_float32_matmul_precision("high")`). Sin telemetría; red sólo al descargar pesos.
- **Para B-01** (T-134): `rfdetr==1.12.1` sin `[plus]` (comprobarlo en CI), MD5 de los pesos en MLflow; S y M a la
  resolución por defecto y no cuadrada, con VRAM y recall del jugador lejano; fijar la versión de TensorRT y medir
  el Δ AP de FP16 en la 3080. Keypoint, opcional (sólo la precisión de los tobillos).

### `roboflow/trackers` (@ `642d6bf` = 2.7.1; Re-ID en `roboflow/re-ID` @ `47dec86`)

- **Algoritmos** [C]: SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU y McByte (este último con torch/SAM); **sin
  DeepSORT**; «Development Status: Beta». El README dice «reimplementado, no copiado», pero `ocsort/utils.py`,
  `reid/fusion.py` y `eval/*` se declaran adaptados de OC-SORT, BoT-SORT, Deep-OC-SORT y TrackEval (MIT) sin
  incluir esos textos de licencia. Su ByteTrack usa estado XYXY con ruido constante (el original es XYAH con ruido
  proporcional a la altura [A]): no llamarlo «ByteTrack» a secas.
- **Interfaz** [C]: `update(sv.Detections, frame=None, timestamp=None)`; la similitud es enchufable
  (`BaseIoU._compute`), así que se puede asociar en metros, pero el Kalman está ajustado en píxeles. **No hay
  forma de fijar 4 identidades**: IDs crecientes y una pista muere tras `lost_track_buffer`. BoT-SORT trae la
  compensación de movimiento de cámara activada por defecto (desactivarla con cámara fija).
- **Re-ID** [C]: sólo BoT-SORT, mediante el extra `reid`. Encoder por defecto entrenado con MOT17
  (CC BY-NC-SA 3.0) y descargado de Google Drive sin checksum; si falla la carga segura, **vuelve a pickle** con
  un simple aviso (`loaders.py:279-298`). No usarlo; el encoder es un `Protocol` y admite uno propio.
- **Dependencias** [C]: núcleo sin torch (numpy, scipy, opencv, supervision…); `import trackers` carga cv2.
  Evaluación propia (HOTA/IDF1/CLEAR) derivada de TrackEval, con la misma forma por fotograma que
  `padel.bench.tracking`: sirve de **segunda** referencia en T-136, no sustituye a TrackEval.
- **Benchmarks publicados**: medidos con 2.6.0; las filas «Tuned» de BoT-SORT+ReID eligen la configuración con el
  test (fuga). Dominios de retransmisión, nada de cámara fija.
- **Para B-02** (T-132): `trackers==2.7.1` sin extras en un venv aislado; todos los trackers con el mismo
  `detections.jsonl` y `timestamp` real; métricas con IDs crudos **y** tras reetiquetar a P1–P4 (Húngaro global);
  nombres «trackers-ByteTrack», etc.; el ByteTrack original aparte si se quiere.

### WASB-SBDT (`nttcom/WASB-SBDT` @ `923462c`)

- **Pesos** [C]: 35 checkpoints (7 métodos × 5 deportes) sólo en Google Drive, descargados con `wget` sin
  checksum; **ninguna licencia** para los pesos (el MIT habla del «Software»). Entrenados con vídeo de terceros sin
  licencia comercial conocida (TrackNet de la NYCU, ISSIA-CNR, YouTube, NBA) [A]. Repositorio de pruebas enlazado
  privado. Las propiedades de los ficheros en Drive no se pudieron consultar (dominio no accesible desde la
  sesión). → Inicializar con ellos sólo en la fase personal; en el SaaS, entrenar desde cero.
- **Arquitectura** [C]: HRNet (1,5 M parámetros [A]), 3 fotogramas RGB apilados a 288×512 → 3 heatmaps
  a 288×512; umbral 0,5, componentes conexas y centro ponderado. A 1080p → 512 la pelota de 6–12 px queda en
  1,6–3,2 px (mismo límite que TrackNet). El detector mira hasta 2 fotogramas al futuro (latencia mínima de
  2 fotogramas); el tracker del código **no usa la predicción por aceleración del paper** (`predict()` nunca se
  llama: sólo un filtro de 300 px y la mayor puntuación). Inferencia sólo en CUDA, desde imágenes en disco.
- **Exportación**: sólo Conv2d, BN, ReLU, Upsample y sumas → ONNX/TensorRT deberían ser directos, pero no hay
  código de exportación (no verificado).
- **Entrenamiento**: **no publicado** («Training TBA»; el `Trainer` está comentado e importa un módulo que no
  existe). Habría que escribir el bucle. Anotaciones al estilo TrackNet (CSV por clip: fotograma, visibilidad, x, y).
- **Evaluación** [C]: τ = 4 px en resolución nativa (≈ 6 px en 1080p si el dataset es 720p); los fotogramas de cola
  sin ventana se excluyen; el FPS con step=1 se infla hasta 3×. **El mejor checkpoint se elige con las métricas
  de la inferencia sobre los clips de evaluación** (`train_and_test.py:146-155`), y en fútbol las cámaras de test
  son del mismo partido que las de entrenamiento: cifras publicadas optimistas.
- **Licencias del código**: MIT, salvo `models/unet2d*.py`, derivados de `milesial/Pytorch-UNet` (**GPL-3.0**):
  no copiarlos. `torch.load` sin `weights_only` en varios sitios.
- **Para B-03** (T-140): reimplementar la HRNet de `wasb.yaml` en `src/padel/detection` y entrenarla desde cero con
  PT100-F; activar la predicción del tracker; medir FPS por fotograma real y τ en píxeles de 1080p; elegir
  checkpoints con una validación por partido, nunca con el test.

