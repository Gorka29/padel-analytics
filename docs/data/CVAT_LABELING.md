# Especificación de etiquetado en CVAT (T-121)

Cómo se etiqueta en CVAT el ground truth (GT) de nuestros partidos: pelota, jugadores P1–P4 y eventos.
También cubre cómo se exporta y cómo se convierte al formato del proyecto. Todavía no hay datos (T-120).
El conversor está probado con XML generado desde `padel.sim`; la primera exportación real hay que revisarla
con la lista de comprobación del final.

## Principios

- **Se etiqueta lo que se ve**, no lo que se deduce. Si hay que adivinar, la etiqueta no se pone.
- **Una tarea de CVAT por partido** (o por tramo de partido), con el vídeo original. Así los números de
  fotograma son los del vídeo, que son los que usan `detect` y los benchmarks.
- **Split por partido y sesión** (ADR-008), nunca por rally ni por fotograma. Un partido entero se reserva
  como test y no se abre para nada más hasta el final. Los manifiestos se congelan con T-131.
- **Privacidad:** consentimiento de los 4 jugadores (T-120). CVAT corre en el Mac propio y los vídeos no se
  suben a servicios de terceros.

## Etiquetas

Las etiquetas listas para pegar en CVAT están en `docs/data/cvat_labels.json`: en el proyecto, *Constructor →
Raw*. Un test comprueba que coinciden con el conversor.

| Etiqueta | Tipo | Atributos | Qué marca |
|---|---|---|---|
| `ball` | punto, en **pista** (track) | — (se usa el `occluded` de CVAT) | Centro de la pelota en juego, en cada fotograma en que se ve |
| `player` | rectángulo, en pista | `pid`: P1/P2/P3/P4 (fijo) | Cada uno de los 4 jugadores |
| `bounce` | punto, un solo fotograma | — | Bote en el suelo: el píxel del punto de contacto |
| `wall` | punto, un solo fotograma | `wall`: back_near/back_far/left/right | Contacto con un cristal o una malla |
| `hit` | etiqueta de fotograma | `player`: P1/P2/P3/P4 | Golpe de pala |
| `net` | etiqueta de fotograma | — | La pelota toca la red |
| `rally_start` | etiqueta de fotograma | — | Primer fotograma del rally: el bote previo al saque |
| `rally_end` | etiqueta de fotograma | `winner`: T1/T2/unknown; `reason`: double_bounce/out/net/error/unknown | Fotograma en que el punto queda decidido |

### Pelota (`ball`)

- Un punto en el **centro de la pelota**, en **todos** los fotogramas en que se ve, dentro de los rallies.
  CVAT interpola los puntos de una pista, pero **la pelota no se interpola**: la trayectoria cambia en cada
  bote y golpe. Se marca fotograma a fotograma, y cada punto es un fotograma clave.
- **No se ve** (tapada del todo por un jugador, fuera de imagen): se pone la pista en `outside` en ese
  fotograma. En el GT queda sin pelota, y una predicción en ese fotograma cuenta como falso positivo.
- **Se ve a medias** (tapada en parte, o detrás de la red): punto en el centro estimado y `occluded` activado.
  El conversor lo guarda en `meta.ball_occluded_frames`. Hoy `padel bench` lo puntúa como un fotograma normal.
- Una sola pelota por fotograma. **No** se etiquetan las pelotas paradas en el suelo, las de otras pistas ni
  las que tiene un jugador en el bolsillo.

### Jugadores (`player`)

- **Una pista por jugador** durante todo el partido, con `pid` fijo:
  - **P1 y P2 = pareja T1**, la que empieza en la mitad cercana a la cámara. P1 es el que empieza a la
    izquierda (vista desde la cámara).
  - **P3 y P4 = pareja T2**, P3 el que empieza a la izquierda, también vista desde la cámara. Es la misma
    regla con la que el tracker asigna los `pid` al empezar (`tracking/players.py`), así el GT y las
    predicciones son comparables sin reetiquetar.
  - El `pid` sigue a la persona en los cambios de lado.
- La caja es la del **cuerpo visible**, de la cabeza a los pies. La pala no se incluye. Si los pies quedan
  tapados (por el otro jugador o por el borde de la imagen), se activa `occluded`; la caja no se alarga para
  adivinar dónde están.
- Fuera de la imagen: `outside`. El conversor avisa de cada fotograma con menos de 4 jugadores, para revisarlo.
- Los jugadores sí se pueden interpolar: fotograma clave cada 5–10 fotogramas y en cada cambio de dirección.
  Antes de terminar se revisa la interpolación pasando el vídeo.
- **No** se etiquetan el público, los árbitros ni los jugadores de otras pistas.

### Eventos

- **Fotograma del evento:** el fotograma más cercano al contacto, **no** el primero en que se nota el cambio
  de trayectoria. A 25–30 fps el contacto suele caer entre dos fotogramas: se elige el más cercano. Los
  benchmarks admiten ±2 fotogramas (protocolo §3).
- **Bote (`bounce`):** un punto en el **píxel donde la pelota toca el suelo**, en el fotograma del bote. Con la
  calibración de la cámara, el conversor lo pasa a metros en la pista (en el suelo la homografía es exacta). Si
  el bote cae fuera de la pista más de 0,3 m, el conversor avisa: casi siempre es un error de etiquetado.
- **Pared (`wall`):** un punto donde la pelota toca el cristal o la malla, con qué pared. No hay que confundir
  la pelota con su **reflejo** en el cristal: el reflejo no se etiqueta nunca.
- **Golpe (`hit`):** fotograma del contacto con la pala, con el jugador que golpea. Si no se distingue quién
  golpea, el golpe no se etiqueta (y se apunta en las notas de la tarea).
- **Red (`net`):** la pelota toca la red, aunque luego pase al otro lado.
- **Rally:** `rally_start` en el bote previo al saque y `rally_end` cuando el punto queda decidido, con el
  ganador y el motivo. Los fotogramas entre rallies **no se exportan**; dentro de los rallies se exportan
  todos los de la tarea.

## Casos difíciles

| Caso | Qué hacer |
|---|---|
| Pelota detrás de la red (se ve a través de la malla) | Se etiqueta con `occluded` |
| Pelota tapada del todo por un jugador | `outside` en esos fotogramas; no se inventa la posición |
| Pelota borrosa (estela por la velocidad) | Punto en el **centro de la estela**, sin `occluded` |
| Pelota pegada al cristal o en el cristal | Se etiqueta la pelota real, nunca el reflejo; el contacto es un `wall` |
| Pelota sale por encima del cristal o fuera de la imagen | `outside`; si vuelve, se sigue en la misma pista |
| Pelota en la mano del jugador antes del saque | Se etiqueta (es la pelota en juego), dentro del rally |
| Dos pelotas a la vez (una de otra pista o rodando por el suelo) | Sólo la del punto en juego |
| Jugadores cruzándose | Se mantienen los `pid`; si uno tapa al otro, `occluded` en el de detrás |
| Bote y golpe casi simultáneos (volea tras el bote, globo con bote) | Dos eventos, cada uno en su fotograma |
| Bote justo en la línea | Se marca el píxel real; la decisión de dentro/fuera no se etiqueta, sale de la geometría |
| Pelota toca dos paredes seguidas (esquina) | Dos `wall`, uno por pared, aunque estén a 1 fotograma |
| Fallo de cámara o de vídeo (fotogramas congelados o saltos) | Se excluye ese tramo del rally y se apunta en las notas |

## Exportación y conversión

1. En CVAT: *Export task dataset → **CVAT for video 1.1*** (XML), sin imágenes.
2. Conversión al formato del proyecto:

   ```bash
   .venv/bin/padel labels cvat --xml annotations.xml --fps 30 --calib calib.json \
       --out-jsonl gt.jsonl --out-events gt_events.json
   ```

   - `gt.jsonl`: `detections.jsonl` de GT (`padel.detections_io`), con la pelota a conf 1, los jugadores a
     conf 1 con `track_id` 1–4 (= P1–P4), y en `meta` los rallies (`meta.rallies`), los fotogramas con la
     pelota ocluida y la procedencia.
   - `gt_events.json`: `{"events": [...], "rallies": [...]}`, el formato de `padel bench score --events-gt`.
     Los botes llevan `xy` en metros si se pasa `--calib`.
   - `--fps` son los fps **reales** del vídeo. `start_frame` y `frame_filter` (`step=N`) de la tarea se
     traducen al número de fotograma del vídeo original.
3. **Control de calidad automático.** Si hay errores, no se escribe nada:
   - errores: dos pelotas en un fotograma, un `pid` repetido o sin valor, una pared sin tipo, un golpe sin
     jugador, rallies sin cerrar o solapados;
   - avisos: eventos fuera de un rally, botes fuera de la pista, fotogramas con menos de 4 jugadores,
     etiquetas desconocidas.

## Lista de comprobación de la primera exportación real

- [ ] Los números de fotograma del GT coinciden con los del vídeo: abrir 3 fotogramas al azar con FFmpeg y
      comparar con la posición de la pelota.
- [ ] `--fps` coincide con lo que da `ffprobe` (cuidado con 29,97 frente a 30 y con el fps variable de las
      cámaras IP).
- [ ] Los botes calibrados caen sobre las líneas que se ven en el vídeo (proyectarlos de vuelta a la imagen).
- [ ] Una segunda persona re-etiqueta 1 rally: diferencia de la pelota en px y de los eventos en fotogramas,
      para fijar el ruido del propio GT (no se puede pedir a un modelo menos error que el del GT).
