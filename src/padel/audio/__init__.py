"""Audio del partido (T-141, B-05): decodificación y detección de golpes por el sonido.

Lado **detect** aunque corra en CPU: lee el vídeo con el binario `ffmpeg` (ADR-014). `analytics` y `tracking`
nunca importan este paquete, y éste no importa `padel.sim` ni `padel.sim_audio` (verdad de simulación aparte).
Tiempo del audio = tiempo del vídeo (0 = primer fotograma).
"""
