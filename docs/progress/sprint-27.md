# Sprint 27 — cierre

## 2026-12-25 — Cierre (PO)

- **Fechas:** 2026-12-23 → 2026-12-30. Se cierra antes de tiempo porque ninguna de sus tareas sigue en `[ ]` y las tres
  están en `main` (1c68ac6, con el CI en verde y sin PR abiertos).
- **Objetivo:** qué detector de pelota va mejor en B-03 y qué falta para elegirlo. **Cumplido a medias:** los cinco
  candidatos tienen nota y se sabe qué falta, pero B-03 sigue sin ganador.
- **Balance:** 1 de 3 tareas en `[x]` (T-030) y 2 en `[~]` (T-289 y T-292). T-030 y T-292 entraron con el sprint empezado.

### Hecho

- **T-030** (PR #250): interfaz de detectores y paso de vídeo a `detections.jsonl`, probado con detectores falsos. De punta a
  punta escribe 750 fotogramas y el `report.json` sale idéntico byte a byte. Detecta los 15 cortes de vídeo de su prueba.
  Límite: un fichero de tamaño completo con zonas a cero no se detecta. Todavía no hay ningún detector real conectado.

### A medias

- **T-289** (PR #245): `wasb@576x1024` ya tiene nota, así que están los cinco candidatos con la semilla 0. Faltan la semilla 1
  de los dos mejores, PadelVic (sin etiquetas de pelota) y la evidencia del gasto y de los envíos al pod.
- **T-292** (PR #252), medida en `pc3080`:
  - **Reanudar un entrenamiento (SC-GPU4 v2):** pasa en los cuatro modelos pequeños, con diferencia 0,0. Cubre lo que T-289
    dejó sin acreditar, pero no vale hacia atrás para las semillas 0 ya entrenadas.
  - **Cortar y reanudar la predicción:** pasa en `tracknetv2bg@288x512`, con los 53 953 fotogramas iguales.
  - **Autoprueba SC-GPU2 v2 (umbral 0,95):** la suspenden los dos WASB, así que no se lanzó ninguna semilla 1. No se usó
    RunPod.

**Notas de B-03** en test (`FinalM_1`, `FM@v2`, `raw`, semilla 0, rango etiquetado; de `docs/progress/T-289.md`) y autoprueba
(de `docs/progress/T-292.md`):

| Modelo | Precisión | Recall | F1@8 (IC95) | SC-GPU2 v2, F1@4 |
|---|---|---|---|---|
| `wasb@576x1024` | 0,9494 | 0,8429 | 0,8930 (0,8794–0,9066) | 0,906, suspende |
| `tracknetv2bg@288x512` | 0,9393 | 0,8407 | 0,8873 (0,8705–0,9040) | 0,969, aprueba |
| `wasb@288x512` | 0,9350 | 0,8309 | 0,8799 (0,8650–0,8953) | 0,578, suspende |
| `tracknetv2@288x512` | 0,9404 | 0,8156 | 0,8736 (0,8592–0,8889) | 0,953, aprueba |
| `yolo11s@1280` | 0,7611 | 0,7977 | 0,7790 (0,7513–0,8047) | 1,0, aprueba |

Cómo leerla:

- **Los cuatro primeros no se pueden ordenar.** El intervalo del primero se solapa con los de los otros tres. Sólo YOLO queda
  claramente por debajo.
- **Las cinco filas están en `incomplete`:** el protocolo no permite decidir con ellas.
- **Es un partido de televisión,** de la misma sede y cámara que el de entrenamiento. No es nuestra cámara.
- **Aprobar la autoprueba v2 dice poco:** también la aprueba un predictor que promedia fotogramas vecinos (0,969).

### Decisión del PO: los dos WASB y T-292

T-292 dejaba al PO qué hacer con los WASB. T-289 y T-292 **se quedan en `[~]`**:

- **No se cambian el umbral ni los 500 pasos.** Las tiradas largas que llegan a 0,95 usan otra curva de la tasa de
  aprendizaje, así que no demuestran que baste con dar más pasos.
- **No se da de alta ahora una autoprueba v3** que rechace al predictor que promedia. Serviría para confiar más en un aprobado,
  no para que WASB apruebe, y por sí sola no da ganador.
- **Lo siguiente es medir puntos en un partido real** con el detector provisional (T-294 y T-295, ya aprobadas por el usuario).
  Si el límite resulta ser la pelota, se retoman la v3 y la semilla 1.

### Lecciones

- **Arreglar la prueba no arregló el modelo.** Al quitar los saltos del clip aprobaron los dos TrackNetV2, pero no los WASB.
- **Un `ok` puede no probar nada.** La primera SC-GPU4 también pasaba con la reanudación rota a propósito. Desde T-292, los
  tests la estropean y exigen que falle.
- **El backlog se ha quedado sin trabajo que el equipo pueda empezar.** Lo que hay listo espera una clave de Jira desde hace
  varios sprints.

### Propuestas de los diarios que no se dan de alta ahora

- **Avisar cuando ffmpeg deje mensajes de error** y contrastar el número de fotogramas (T-030). Se retoma con `padel detect`
  (T-287), que es cuando se procesarán vídeos propios.
- **`payload.bin` si se corta `scp`, y último bloque corto de los IC95** (T-292). Son menores y no cambian ninguna decisión.

## Sprint 28 — plan

- **Fechas:** 2026-12-25 → 2027-01-01.
- **Objetivo:** conseguir lo que falta del usuario para volver a tener trabajo.
- **No hay ninguna tarea elegible.** Revisadas las que tienen casilla `[ ]`: todas llevan `#human` o dependen de otra sin
  hacer.
- **Tarea: T-134** (detección de jugadores en PadelVic), que **no es elegible**: es `#human` y conserva la etiqueta. Nadie del
  equipo la empieza hasta que el usuario decida de dónde salen las etiquetas de jugadores.
- **Por qué está en el sprint y no se deja vacío:**
  - Con la lista vacía, el harness daría el sprint por terminado y pediría cerrarlo y planificar otro una y otra vez.
  - Con una tarea abierta que espera a una persona, pide un groom (fila 22b) y, si no hay nada que hacer, se aparca con
    aviso. En cuanto haya una tarea elegible en el ROADMAP, propone ampliar el sprint (fila 22c).
  - Se elige T-134 porque sus dependencias están hechas y es la que más desbloquea: T-241 directamente, y es parte de lo que
    esperan T-180, T-035, T-043 y T-283.
- **Qué entra en cuanto tenga su clave de Jira,** en este orden:
  1. **T-294**, puntos en un partido real de PT100. Además necesita horario de `pc3080` y permitir `#gpu`.
  2. **T-281, T-279 y T-245**, sólo CPU. Pueden ir en paralelo.
  3. **T-250 y T-251**, sólo CPU. Mejoran una función que está apagada.

## Para el usuario

1. **Crear las claves de Jira** de T-294, T-295, T-281, T-279, T-245, T-250 y T-251, y pasarlas. El PO las registra y pone las
   casillas. Es lo único que falta a las cinco tareas de CPU.
2. **Horario de `pc3080` para T-294** y permitir `#gpu` en el repartidor (hoy sólo permite `data`). El horario de T-292 ya no
   vale.
3. **T-134: de dónde salen las etiquetas de jugadores de PadelVic.** El PO recomienda etiquetar un tramo en CVAT: la otra vía,
   el mocap, sólo cubre a un jugador. En la misma sesión se podría etiquetar la pelota (T-291, que también necesita clave).
4. **Detector definitivo sólo con PT100: sí o no.** El protocolo lo prohíbe hoy. T-294 no lo necesita, porque usa uno
   provisional, pero T-031 sigue parada mientras no se etiquete la pelota de PadelVic o se cambie esa regla por escrito.
5. **Grabar el partido de prueba (T-204).** Es lo que permite medir con vídeo propio.
