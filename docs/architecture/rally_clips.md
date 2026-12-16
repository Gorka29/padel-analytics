# Cortes de vídeo por rally (T-264, ADR-030)

`padel clips VIDEO --rallies R.json --out DIR` corta un clip por rally con ffmpeg y escribe `DIR/clips.json`.
Módulo: `src/padel/clips.py` (stdlib + `padel.video` + `padel.analytics.report` (`validate_report`), que de forma indirecta cargan numpy; fuera de `analytics`/`tracking`).

## Entrada

`--rallies` es el informe de partido de T-015 (`kind == padel.match_report`, se valida y se toma
`ball.rallies.rallies`; si `ball.rallies` es `null` se falla con su `reason`) o la salida de `rallies_to_dict`
(`{"rules", "rallies"}`). Cada rally: `start`/`end` numéricos finitos, `0 <= start <= end`. Supuesto: el `t` de
los rallies es el tiempo del vídeo desde su primer fotograma (`index / fps`, T-032), es decir, el mismo vídeo que
pasó por detect.

## Regla de fotogramas

`frame(x) = floor(x * fps + 1/2)`, con `x` exacto (`Fraction(repr(float))`) y el fps exacto del vídeo (`ffprobe`,
nunca el `meta.fps` del informe). `start_frame`/`end_frame` son el rally; `first_frame = frame(start - before)`,
`last_frame = frame(end + after)`, recortados a `[0, n - 1]` (`clipped_start`/`clipped_end`). El rango es
inclusivo: `n_frames = last - first + 1`. Sin `ffprobe` (`--fps` obligatorio) no se conoce `n`: `clipped_end` y
`video.n_frames` son `null`. Un rally que empieza fuera del vídeo es error. Clips vecinos pueden solaparse.

## Orden de ffmpeg (por clip, `cwd` = directorio de salida)

```
ffmpeg -nostdin -hide_banner -loglevel error -y -ss <S> -i <vídeo absoluto> -map 0:v:0 -map 0:a:0?
       -af atrim=duration=<D> -c:a aac -frames:v <n_frames> -fps_mode passthrough
       -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart rally_001.mp4
```

`S = (2*first - 1) / (2*fps)` (medio fotograma antes de `first`; `0` si `first == 0`). Se re-codifica: `-c copy`
empezaría en el fotograma clave anterior. `--no-audio` sustituye las cuatro opciones de audio por `-an`. Requiere
ffmpeg >= 5.1 (`-fps_mode`). Tras cada clip, `count_frames` (ffprobe `-count_packets`) debe igualar `n_frames`.

## Índice `clips.json`

`kind = "padel.rally_clips"`, `schema_version = "1.0"`, claves ordenadas, sin NaN, sin hora ni host, sin la ruta
de salida (la orden usa el nombre del clip y se ejecuta desde el directorio del índice). Por clip: `clip`, `file`
(`rally_001.mp4`…, ancho `max(3, len(str(N)))`), `source_index` (posición del rally en la entrada), `rally` (copia
tal cual), `start_frame`, `end_frame`, `first_frame`, `last_frame`, `n_frames`, `t_first_s`, `t_last_s`,
`clipped_start`, `clipped_end`, `command`. `cut` es `true` sólo si todos los clips existen y pasaron la
comprobación. Mismos rallies en el mismo orden de entrada dan los mismos bytes; con otro orden de entrada sólo
cambia `source_index`.

## CLI y códigos

Opciones: `--before`/`--after` (s, por defecto 2.0), `--fps`, `--plan-only`, `--no-audio`, `--vcodec`, `--crf`,
`--preset`, `--timeout` (s por clip, 600). `DIR` debe no existir o estar vacío.

| Código | Significado |
|---|---|
| 0 | bien (con `--plan-only`: `clips.json` con `cut: false` y una orden por línea tras `# desde <DIR>`) |
| 1 | fallo de ffmpeg o de la comprobación posterior: se borra lo escrito, sin índice |
| 2 | error de entrada (nada escrito); incluye `--fps` ausente sin ffprobe o distinto del del vídeo |
| 3 | sin ffmpeg/ffprobe en el `PATH`: sólo el plan (`cut: false`) |

Audio: se recorta con `atrim` a `n_frames / fps`, pero el audio y el vídeo pueden desfasarse hasta medio
fotograma, y la pista de origen puede ser algo más corta que el vídeo (medido hasta 18 ms a 30000/1001).

Con fps variable (`avg_frame_rate != r_frame_rate`) se avisa por stderr (`AVISO:`) y el índice guarda `avg_fps`:
los fotogramas son nominales (mismo límite que T-032).
