# Especificación de etiquetado en CVAT (T-121)

Guía de etiquetado de nuestro dataset (ver «Nuestro dataset» en [DATASET_INVENTORY.md](DATASET_INVENTORY.md)) y
contrato del conversor `padel bench cvat-gt`, que transforma la exportación de CVAT en el GT que consume
`padel bench score` (`detections.jsonl` + JSON de eventos).

> **Pendiente de validar con una exportación real de CVAT** (riesgo R1 del diseño): el conversor y sus tests se
> han construido contra el formato documentado de «CVAT for video 1.1», sin CVAT instalado. La primera
> exportación real (T-120) puede obligar a ajustar detalles (formas sueltas sin fila `outside`, `meta/job` en
> vez de `meta/task`, posición de los atributos). El conversor ignora lo que no conoce y falla cerrado en lo
> ambiguo.

## 1. Crear la tarea

- **Un clip por tarea**, ya cortado (p. ej. con `scripts/pipeline` / ffmpeg), a la resolución y fps originales.
- Imágenes con **calidad original** (100 %), **sin salto de fotogramas** (paso 1) y `start_frame = 0`.
- Se etiqueta la tarea **entera**: un fotograma sin pelota ni jugadores etiquetados significa «no hay nada», y
  una predicción ahí contará como falso positivo.
- No se exportan proyectos con varias tareas: se exporta tarea a tarea.
- Los fps no los guarda el XML: se pasan a la conversión (`--fps`).

## 2. Etiquetas (configuración del proyecto, pestaña «Raw»)

| Etiqueta | Tipo | Atributos | Destino en la GT |
|---|---|---|---|
| `ball` | puntos (1 punto), *track* | `visibility`: `visible`/`occluded`/`out`, mutable | `ball` del fotograma |
| `player` | rectángulo, *track* | `id`: `P1`/`P2`/`P3`/`P4`, no mutable | `players[]` con `track_id` 1–4 |
| `hit`, `bounce`, `wall`, `net` | puntos (1 punto), una forma de 1 fotograma | — | JSON de eventos |
| `point_start`, `point_end` | puntos (1 punto), una forma de 1 fotograma | — | `meta.rallies` |

```json
[
  {"name": "ball", "type": "points", "attributes": [
    {"name": "visibility", "input_type": "select", "mutable": true, "default_value": "visible",
     "values": ["visible", "occluded", "out"]}]},
  {"name": "player", "type": "rectangle", "attributes": [
    {"name": "id", "input_type": "select", "mutable": false, "default_value": "P1",
     "values": ["P1", "P2", "P3", "P4"]}]},
  {"name": "hit", "type": "points", "attributes": []},
  {"name": "bounce", "type": "points", "attributes": []},
  {"name": "wall", "type": "points", "attributes": []},
  {"name": "net", "type": "points", "attributes": []},
  {"name": "point_start", "type": "points", "attributes": []},
  {"name": "point_end", "type": "points", "attributes": []}
]
```

(Los colores y atajos se asignan en CVAT; no afectan a la conversión.)

## 3. Reglas por etiqueta

- **Pelota (`ball`)**: un solo punto en el **centro de la pelota** por fotograma, en una única *track* (si hay que
  rehacerla, se cierra la anterior con `outside`). Sólo se etiqueta la pelota del partido. Sólo cuenta como GT
  con `visibility = visible` y `occluded = 0` (casilla «Occluded» de CVAT sin marcar); en cualquier otro caso
  la GT dice `ball: null` y la posición que se haya puesto se ignora (no se usa como pelota «estimada»). Pelota
  que no existe en el fotograma (fuera de imagen, fuera de juego): `Outside` (ojo) o `visibility = out`.
  Dos pelotas visibles a la vez en un fotograma son un error de etiquetado.
- **Jugadores (`player`)**: caja con atributo `id` P1–P4. P1/P2 = pareja T1 (empieza en la mitad cercana a la
  cámara), P3/P4 = pareja T2. Los `id` **no cambian** nunca, tampoco en el cambio de lado. Un mismo `id` puede
  repartirse en varias *tracks* si no se solapan (se rehízo tras perderla). No se admiten cajas rotadas. Las
  cajas con `Occluded` marcado se conservan (el jugador sigue en escena).
- **Eventos**: un punto en el fotograma del evento, en una forma suelta (una *track* con un único fotograma
  visible; CVAT la cierra con una fila `outside`). Posición: donde ocurre en la imagen (bote: el punto de
  contacto con el suelo; golpe: la raqueta/bola; pared: contacto con el cristal; red: contacto con la malla).
  - `hit` golpe de raqueta; `bounce` bote en el suelo; `wall` contacto con una pared/cristal (dos `wall` en el
    mismo fotograma son válidos: esquina); `net` la pelota toca la red.
  - `point_start` / `point_end`: primer y último fotograma del rally (el servicio hasta el final del punto).
    Deben alternar empezando por `point_start`. Sin etiquetas de punto, `meta.rallies` queda vacío.
- **Criterio temporal de los eventos**: el fotograma más cercano al instante de contacto; si duda entre dos,
  **el primero en el que ya se ve el contacto o el cambio de dirección**. La evaluación admite ±2 fotogramas.

## 4. Casos difíciles y su regla

1. **Oclusión por la red**: pelota tras la malla pero localizable con ±2 px → `visible`. Tras la cinta, el poste
   o un jugador → `occluded` (el punto, si se pone, se ignora).
2. **Desenfoque de movimiento**: la pelota es una estela → punto en el **centro de la estela**, `visible`.
3. **Pelota en el cristal / reflejos**: se etiqueta la pelota real, **nunca el reflejo**; si sólo se ve el
   reflejo → `occluded`. El contacto con el cristal es un evento `wall` en el fotograma del contacto.
4. **Jugadores solapados**: la caja de cada jugador con su **extensión completa estimada** (amodal) y
   `Occluded` marcado en el tapado; nunca se intercambian los `id` (se revisa al separarse). Los detectores dan
   la parte visible: baja el IoU en los solapes (decisión revisable en T-134).
5. **Pelota de otra pista** o pelotas que no están en juego (en el suelo, en el bolsillo): **no se etiquetan**;
   sólo la pelota del partido, dentro y fuera de los rallies.
6. **Pelota fuera de imagen** (globo alto): `Outside` o `visibility = out`.
7. **Jugador fuera de la pista** (sale por la puerta): se sigue etiquetando con su `id`; el público, el árbitro
   y los jugadores de pistas vecinas, nunca.
8. **Cambio de lado**: los `id` no cambian (P1/P2 siguen siendo T1).
9. **Red frente a cinta y paso**: `net` sólo si la pelota toca la red; un golpe en la cinta que pasa es `net`
   si cambia la trayectoria visiblemente, y si no, no se marca.

## 5. Exportar y convertir

1. En CVAT: *Actions → Export task dataset* → formato **«CVAT for video 1.1»**, con imágenes **no**. Es el
   único formato que conserva a la vez *tracks* con id, puntos, cajas, atributos por fotograma y los
   indicadores `outside`/`occluded`/`keyframe` (COCO y YOLO pierden la identidad; MOT 1.1 no tiene puntos).
2. Conversión (acepta el ZIP o el `annotations.xml`):

```bash
.venv/bin/padel bench cvat-gt --cvat export.zip --fps 30 --gt gt.jsonl --events events.json
.venv/bin/padel bench score --gt gt.jsonl --events-gt events.json --pred pred.jsonl --events-pred pred_ev.json \
    --suite ball@v1 --dataset <dataset>@<versión> --model <modelo> --host <host>
```

Sale con código 2 y un mensaje en stderr si la exportación está mal formada: el mensaje cita `track id=…` y/o
`frame=…` (etiqueta desconocida, `id` fuera de P1–P4 o repetido en un fotograma, evento fuera de rango,
rallies sin cerrar, dos pelotas visibles…). Se valida todo antes de escribir: no quedan ficheros a medias.

### Reglas de conversión

- La pelota sale `{u, v, conf: 1.0}` sólo si `outside=0`, `occluded=0` y `visibility=visible`; si no, `null`.
- No se interpola: un fotograma que una *track* no lista equivale a `outside=1`.
- Se escribe un fotograma por cada índice `0…size-1`; `t = frame / fps`.
- Jugador `P<n>` → `track_id = n`. `meta = {source, cvat_format, cvat_task, labels_sha256, rallies}`.
- Eventos: `{"frame", "kind", "xy": null, "uv": [u, v]}` ordenados por `(frame, kind)`. `xy` queda `null`
  (pasar a metros exigiría la homografía de la pista); `load_events` ignora `uv`.
- Coordenadas continuas con origen en la esquina superior izquierda; no se aplica desplazamiento de 0,5 px.
- Se rechazan `<!DOCTYPE`/`<!ENTITY` y exportaciones con `start_frame ≠ 0`, `frame_filter` no vacío o de proyecto.

### Fragmento de exportación aceptado

```xml
<annotations>
  <version>1.1</version>
  <meta><task><name>clip</name><size>4</size><start_frame>0</start_frame><stop_frame>3</stop_frame>
    <frame_filter></frame_filter><original_size><width>1280</width><height>720</height></original_size>
  </task></meta>
  <track id="0" label="ball">
    <points frame="0" outside="0" occluded="0" keyframe="1" points="640.50,360.25"><attribute name="visibility">visible</attribute></points>
    <points frame="1" outside="1" occluded="0" keyframe="1" points="0.00,0.00"><attribute name="visibility">out</attribute></points>
  </track>
  <track id="10" label="player">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="100.00" ytl="200.00" xbr="160.00" ybr="380.00" rotation="0.0"><attribute name="id">P1</attribute></box>
    <box frame="2" outside="1" occluded="0" keyframe="1" xtl="0.00" ytl="0.00" xbr="1.00" ybr="1.00" rotation="0.0"><attribute name="id">P1</attribute></box>
  </track>
  <track id="100" label="bounce">
    <points frame="2" outside="0" occluded="0" keyframe="1" points="630.00,400.00"></points>
    <points frame="3" outside="1" occluded="0" keyframe="1" points="630.00,400.00"></points>
  </track>
</annotations>
```

Es el mismo formato que genera `tests/cvat_export.py` para los tests de round-trip contra `padel.sim`.
