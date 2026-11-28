---
description: Analiza un partido de principio a fin (subida → GPU en RunPod → análisis → informe)
argument-hint: "<ruta/al/video.mp4> [--calib configs/calib/pista1.json] [--local]"
---
Delega en el subagente `pipeline-operator` el análisis del partido `$ARGUMENTS`.

Requisitos que debe cumplir y reportar:
- Validar el vídeo con `ffprobe` (duración, fps, resolución) antes de gastar GPU.
- Comprobar que existe la calibración de la cámara; si no, parar y pedirla.
- Comprobar la conexión con `scripts/pipeline/status.sh`; si el pod no responde, parar y
  decir qué falta (pod apagado, Tailscale caído…), sin reintentos infinitos.
- Ejecutar `scripts/pipeline/run_match.sh` y vigilar el progreso.
- Al terminar: resumen del informe (jugadores, puntos, golpes, velocidades) y ruta de
  `runs/<id>/report.md`. Si algún paso del pipeline todavía no existe en el código
  (ver backlog), dilo claramente y no inventes resultados.
