# Matriz de capacidades

Fecha: 2026-11-29. Fuentes: `REPOSITORY_AUDIT.md`, `research/inventory/capability_signals.json` (indicios en el
código) y lectura manual.

## Cómo leer esta matriz

| Estado | Significado en ESTA fase |
|---|---|
| **IMPL** | Hay código que cubre la funcionalidad de principio a fin [C]. **No implica que funcione bien**: nada se ha ejecutado. |
| **PART** | Cubre una parte (p. ej. sólo offline, sólo un subtipo o sin integrar en el pipeline). |
| **EXP** | Heurística o prototipo sin validación publicada, o con validación inválida. |
| **NO** | No implementado: el código no lo contiene. |
| **UNV** | No verificable: sólo anunciado [A] o sin acceso al código. |

Ningún estado es [E] (verificado ejecutando) todavía. Pasar a [E] es el objetivo de los benchmarks (T-130+).

Columnas: **CVZ** CVZone · **PDX** Padex · **PTK** PadelTracker · **PCV** padel-cv-pipeline · **PAN** padel_analyzer ·
**MIC** ball_tracking_padel · **JOA** familia Joao/Padelytics/muneebsaddal · **YAS** yashsakhuja · **WSB** WASB-SBDT ·
**NUE** nuestro código semilla.

| # | Funcionalidad | CVZ | PDX | PTK | PCV | PAN | MIC | JOA | YAS | WSB | NUE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Detección de 4 jugadores | UNV | IMPL | IMPL | IMPL | IMPL | NO | IMPL | IMPL | NO | PART (interfaz, sin modelo) |
| 2 | Tracking persistente P1–P4 | UNV | PART (ByteTrack) | EXP (IDs hasta 26) | PART (consolidación offline) | IMPL (OSNet re-ID) | NO | PART | UNV | NO | EXP (sólo sintético) |
| 3 | Identificación de parejas | UNV | IMPL (color camiseta) | NO | NO | IMPL | NO | NO | UNV | NO | EXP (por mitad de pista) |
| 4 | Cambios de lado | UNV | NO | NO | NO | NO | NO | NO | NO | NO | EXP |
| 5 | Calibración de pista | UNV | IMPL (12 pts manual) | IMPL (manual) | IMPL (manual) | IMPL (+ calidad) | NO | IMPL (modelo keypoints [A]) | UNV (auto líneas) | NO | PART (sin UI) |
| 6 | Homografía / coordenadas reales | UNV | IMPL | IMPL | IMPL | IMPL | NO | IMPL | IMPL | NO | IMPL (tests) |
| 7 | Distancia recorrida | UNV | PART | IMPL | PART | NO | NO | PART | PART | NO | NO |
| 8 | Velocidad de desplazamiento | UNV | PART | NO | PART | PART | NO | IMPL | NO | NO | NO |
| 9 | Heatmaps | UNV | IMPL | IMPL | IMPL | IMPL | NO | IMPL | IMPL | NO | NO |
| 10 | Posicionamiento táctico | UNV | PART (`tactics/`) | NO | PART | PART | NO | NO | PART | NO | NO |
| 11 | Detección de pelota | UNV [A] | IMPL (pesos sin procedencia) | IMPL (métrica con fuga) | IMPL (pesos NC-SA) | IMPL (P=R=0,64 @15 px, n=52) | IMPL (sin pesos) | IMPL | PART | IMPL (sin pádel) | NO |
| 12 | Reconstrucción de trayectorias | UNV | PART (Kalman) | NO | PART (suavizado) | IMPL (balística monocular) | IMPL (parábolas + grafo) | NO | NO | PART | EXP |
| 13 | Botes | UNV | IMPL (velocidad + MLP) | NO | NO | IMPL | PART | NO | NO | NO | EXP (fallo conocido) |
| 14 | Contactos con cristal / pared | UNV | IMPL (clasif. superficie) | NO | NO | IMPL | PART (filtro) | NO | UNV | NO | EXP |
| 15 | Velocidad de pelota | UNV | PART | NO | NO | PART | PART | PART | NO | NO | EXP (horizontal) |
| 16 | Impactos por audio | UNV [A] | NO | NO | NO | IMPL | NO | NO | NO | NO | NO |
| 17 | Pose | UNV | IMPL | IMPL | UNV | UNV | NO | IMPL (13 kp) | NO | NO | NO |
| 18 | Clasificación de golpes | UNV | EXP (reglas, 15 tipos) | EXP (heurísticas) | NO | NO | NO | PART (clasificador [A]) | NO | NO | NO |
| 19 | Saques | UNV | PART (sólo saque) | NO | NO | IMPL (reglas) | NO | NO | NO | NO | NO |
| 20 | Segmentación de puntos | UNV [A] | IMPL (pausas) | NO | NO | IMPL (rallies) | NO | UNV | NO | NO | NO |
| 21 | Tiempos muertos | UNV | PART | NO | NO | PART | NO | NO | NO | NO | NO |
| 22 | Highlights | UNV | NO | NO | NO | IMPL | NO | NO | NO | NO | NO |
| 23 | Ganador del punto | UNV | NO | NO | NO | IMPL (reglas FIP + revisión humana) | NO | NO | NO | NO | NO |
| 24 | Marcador | UNV | NO | NO | NO | IMPL (punto de oro, tie-break) | NO | NO | NO | NO | NO |
| 25 | Estadísticas en tiempo real | UNV [A] | NO | NO | NO | PART (modo live + WebSocket) | NO | NO | NO | NO | NO |
| 26 | Reproductor web | UNV | PART (HTML) | NO | NO | IMPL (React, 2D/3D) | NO | PART (Streamlit) | PART (Streamlit) | NO | NO |
| 27 | RTSP | UNV | NO | NO | NO | PART (`cv2.VideoCapture` con URL RTSP en modo live) | NO | NO | NO | NO | NO |
| 28 | Grabación y almacenamiento | UNV | NO | NO | NO | PART (subida + persistencia) | NO | NO | NO | NO | NO |

## Mejor implementación por componente

Separamos **mejor referencia técnica** (para estudiar) de **mejor opción reutilizable legalmente** (para usar).

| Componente | Mejor referencia | Reutilizable legalmente (licencia) | Comentario |
|---|---|---|---|
| Detección de jugadores | PAN, PDX | RF-DETR (Apache-2.0); Ultralytics YOLO (AGPL, sólo fase personal) | Comparar en benchmark (T-131). |
| Tracking P1–P4 | PAN (OSNet re-ID) | `roboflow/trackers` (Apache-2.0), ByteTrack / BoT-SORT (MIT), nuestro tracker por geometría | Con 4 jugadores fijos en una pista cerrada, la restricción geométrica pesa más que la re-ID genérica. Medir IDF1/HOTA. |
| Parejas / cambio de lado | PDX (color) | propio | Nadie implementa el cambio de lado. |
| Calibración | PAN (calidad), PDX (12 pts) | propio (ya hecho y testeado) + idea de auto-líneas de YAS | La calibración automática es "nice-to-have": la cámara es fija. |
| Pelota (detección) | PAN (evaluación honesta), MIC (tesis) | WASB-SBDT (MIT, entrenamiento/evaluación), código MIT de MIC, RF-DETR/YOLO fine-tuned | **No hay ningún peso de pelota de pádel con licencia utilizable.** Hay que entrenar (T-140). |
| Trayectorias | MIC (parábolas), PAN (balística) | MIC (MIT) | Candidato claro a reutilizar con atribución. |
| Botes / paredes | PDX, PAN | propio (semilla) + ideas de PDX | Sin etiquetas públicas de botes: hay que etiquetar. |
| Audio | Paper de Decorte (F1 = 0,92), PAN | propio a partir del paper | Dataset de plano fijo con audio de Play Sports: 99 rallies, 2377 golpes, sin licencia declarada (T-103). |
| Golpes | PTK100 (etiquetas), JOA | propio (TCN/LSTM sobre pose + trayectoria) | Las etiquetas de PadelTracker100 (CC-BY-4.0) cubren derecha/revés/remate/saque/dejada. |
| Puntos / ganador / marcador | PAN (reglas FIP + revisión humana) | propio | Copiar el **diseño** (revisión humana), no el código. |
| Tiempo real / RTSP | PAN (modo live con OpenCV) | FFmpeg / GStreamer + diseño propio | Sólo PAN lo intenta; sin cifras de latencia. Diseño propio con reconexión y descarte medido de fotogramas. |

## Viabilidad con una sola cámara fija

| Funcionalidad | Viabilidad | Motivo |
|---|---|---|
| 1–10 (jugadores, posiciones, métricas) | **Alta** | Los pies están en el suelo y la homografía es exacta. Sólo hay sesgo por perspectiva y oclusiones (ver T-006). |
| 11 pelota 2D | **Media** | Pelota de unos 10 px a 1080p, con desenfoque de movimiento y oclusiones de la red y los jugadores. Requiere modelo temporal y ≥ 50 fps idealmente. |
| 12, 15 trayectoria 3D / velocidad real | **Baja-media** | La profundidad monocular no es observable sin supuestos balísticos. Sólo velocidad horizontal entre eventos anclados. |
| 13 botes | **Media** | Bien cuando el bote es visible. Los que quedan tras la red o junto al cristal del fondo cercano son difíciles. |
| 14 cristal | **Media-baja** | Distinguir cristal de malla y la pared cercana a la cámara es ambiguo. |
| 16 audio | **Media-alta** si hay micrófono; nula si la cámara IP no graba audio o el audio no está sincronizado | Requiere comprobar la cámara del club. |
| 18 golpes | **Media** | Golpe grueso (derecha / revés / remate) viable; bandeja frente a víbora es muy difícil con una cámara a esta distancia. |
| 23–24 ganador / marcador | **Baja sin revisión humana** | Depende de encadenar bote, pared, red y fuera sin errores. PAN lo resuelve con confirmación humana: es la vía realista. |
