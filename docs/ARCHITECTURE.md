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
   fine-tuned). Salida: `detections.jsonl`, un fotograma por línea. Es la frontera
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
