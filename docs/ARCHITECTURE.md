# Arquitectura

```
 Cámara fija (RTSP) ─┐
 Vídeo grabado ──────┴─► FFmpeg ─► DETECT (GPU) ─► detections.jsonl ─► ANALYZE (CPU) ─► informe.json / .md
                                    YOLO-Pose                            tracking P1–P4      dashboard
                                    TrackNet/YOLO                        pelota + eventos
                                    TensorRT FP16                        puntos, estadísticas
```

## Etapas

1. **Ingesta**: FFmpeg lee un fichero o un stream RTSP de la cámara fija y entrega
   fotogramas RGB con marca de tiempo.
2. **Calibración**: una sola vez por cámara (`calib.json`). Homografía imagen→suelo con
   ≥4 puntos de referencia de la pista. Si la cámara se mueve, hay que recalibrar.
3. **Detect (GPU)**: personas + 17 keypoints (YOLO-Pose) y pelota (TrackNet o YOLO
   fine-tuned). Salida: `detections.jsonl` (formato versionado en `padel/detections_io.py`:
   cabecera con versión, fps e `image_size`, y un fotograma por línea; admite `.gz`). Es la frontera
   entre la GPU cara y el análisis barato.
4. **Analyze (CPU)**:
   - jugadores → coordenadas reales → tracker con identidades P1–P4 → parejas y cambios de lado;
   - pelota → limpieza → interpolación → eventos (golpe/bote/pared) → golpes con velocidad;
   - puntos → marcador;
   - estadísticas → informe.
5. **Orquestación**: un agente Claude Code (`.claude/agents/pipeline-operator.md`) lanza
   los trabajos en RunPod (Tailscale + SSH), vigila su estado, recupera resultados,
   ejecuta el análisis y revisa MLflow.

## Despliegue

| Pieza | Fase personal | Fase SaaS |
|---|---|---|
| Captura | Cámara IP + PC/mini-PC en el club | Edge box por pista |
| Inferencia | RunPod bajo demanda (Docker GPU) | Pool de GPUs con cola |
| Análisis | Local o en el mismo pod | Workers CPU |
| Estado de trabajos | Ficheros en `runs/` | Base de datos + cola |
| Red | Tailscale | Tailscale / VPN por club |

## Decisiones (ADR ligeros)

- **ADR-001: separar detect y analyze por `detections.jsonl`.** Permite iterar el análisis
  sin GPU y reproducir resultados.
- **ADR-002: velocidades de pelota "horizontales estimadas".** Con una cámara sólo los
  botes y los golpes tienen posición real; no se publican velocidades 3D.
- **ADR-003: simulador sintético como fuente de verdad de los tests.** Los algoritmos se
  validan contra ground truth exacto antes de tener datos reales etiquetados.
- **ADR-004: desarrollo y orquestación con Claude Code y la suscripción Max** en la fase
  personal. Para el SaaS comercial, cualquier llamada a Claude dentro del producto debe
  hacerse con una clave de API (Agent SDK), no con la suscripción.
- **ADR-005: cámara completa derivada de la calibración y modelo balístico interno para los
  eventos de pelota (T-003).** De la homografía del suelo se recupera la cámara completa
  (K con píxeles cuadrados y punto principal en el centro de la imagen, R, t), por lo que
  `calib.json` guarda también `image_size`. La trayectoria se explica como una cadena de
  arcos con sólo gravedad unidos por contactos con planos conocidos (suelo, cuatro paredes)
  o contactos "libres" (golpes junto a un jugador). Para instantes y planos fijos el ajuste
  es lineal con restricciones lineales; la segmentación es una búsqueda con aceptación por
  coste global (RSS/σ² + BIC). Motivo: en 2D no se distingue un bote de la pared del fondo
  cercano (ambos invierten el movimiento vertical en la imagen) y la posición del bote
  necesita precisión sub-fotograma (a 20 m/s la pelota recorre 0,67 m por fotograma).
  Alcance: la altura y la velocidad 3D del ajuste son **hipótesis internas** y no se
  publican (ADR-002 sigue vigente); se publican instante, tipo, pared y posición del
  contacto. Riesgos no cubiertos por el simulador: resistencia del aire y efecto, distorsión
  de lente, reflejos en el cristal, pelotas de otras pistas (ver T-027).
  Ampliado en T-007 a los jugadores: el punto de apoyo usa los tobillos a su altura (homografía
  + centro óptico, robusto a un punto principal desplazado) o, sin tobillos, el eje vertical del
  jugador por el punto de fuga de las verticales. Las calibraciones sin `image_size` siguen
  funcionando con el método antiguo (sesgado), con un aviso si la cámara no se puede recuperar.
