# Sprint 26 — cierre

## 2026-12-23 — Cierre (PO)

- **Fechas:** 2026-12-23 → 2026-12-30. Se cierra el primer día porque sus dos tareas están en `main` (d177f0a, con el CI en
  verde y sin PR abiertos).
- **Objetivo:** notas de B-03 en las que se pueda confiar, para poder elegir el detector de pelota en T-289. **Cumplido**
  para los cuatro modelos ya entrenados. B-03 todavía no tiene ganador.
- **Balance:** 2 de 2 tareas en `[x]`, sin ampliaciones.

### Hecho

Cifras de `docs/progress/T-290.md` y `docs/progress/T-286.md`.

- **T-290** (PR #240): los 32 480 fotogramas finales de `FinalM_1`, que no tienen ninguna caja de pelota, dejan de contar
  como vacíos. La nota principal sale del rango etiquetado, `[0, 21473)`. Se recalcularon las notas de cuatro modelos con
  las predicciones guardadas, sin entrenar ni predecir. QA las reprodujo.
- **T-286** (PR #241): la validación de YOLO se vaciaba por la media móvil de los pesos (EMA). En la época 12, la EMA da
  0,0128 de F1@8 y los pesos del modelo, 0,8753. El usuario aprobó validar y exportar YOLO sin EMA (enmienda de ADR-039). El
  entrenamiento repetido hizo 21 épocas sin colapso; la mejor es la 16, con F1@8 de validación 0,8839.

**F1@8 en test** (`FinalM_1`, entrenando con `FinalF_1`; selección `raw`, umbral elegido en validación):

| Modelo | Precisión | Recall | F1@8, rango etiquetado (IC95) | F1@8, clip entero |
|---|---|---|---|---|
| `tracknetv2bg@288x512` | 0,9393 | 0,8407 | 0,8873 (0,8705–0,9040) | 0,5301 |
| `wasb@288x512` | 0,9350 | 0,8309 | 0,8799 (0,8650–0,8953) | 0,5243 |
| `tracknetv2@288x512` | 0,9404 | 0,8156 | 0,8736 (0,8592–0,8889) | 0,5226 |
| `yolo11s@1280` (repetición de T-286) | 0,7611 | 0,7977 | 0,7790 (0,7513–0,8047) | 0,4448 |

Cómo leerla:

- **El orden de los tres modelos de mapa de calor no es concluyente** con una semilla y estos intervalos, que se solapan.
- **YOLO queda por debajo de los tres** en el rango etiquetado, y su intervalo no se solapa con ninguno. Esto actualiza lo
  que dice T-286, que comparaba con la nota del clip entero y no era concluyente.
- **El tracker baja el F1@8 de los cuatro:** 0,8665, 0,8631, 0,8522 y 0,6485, en el orden de la tabla.
- **Límites:**
  - es un solo partido de test y una sola semilla;
  - entrenamiento y test son retransmisiones de la misma sede y con la misma cámara, no nuestra cámara;
  - las ocho filas están en estado `incomplete`, por falta de control de duplicados y de comprobación de los pesos;
  - la regla del rango se fijó después de ver una nota de test.

### No hecho y por qué

Nada del sprint. `wasb@576x1024` no se repuntuó porque no tiene predicciones de test; queda para T-289, como admitía el
criterio de T-290.

### Lecciones

- **Casi todo el error aparente venía de las etiquetas.** Al quitar el tramo sin etiquetar, WASB pasa de 0,524 a 0,880 con
  los mismos aciertos.
- **Un F1 casi nulo también es un colapso.** La alarma de T-286 sólo salta con F1 0 o nulo; la época 12 daba 0,0128. En la
  repetición no apareció ninguna época así.
- **`pc3080` ocupado costó una ronda de QA.** T-290 se entregó a medias, con uno de los tres modelos obligatorios, y QA la
  devolvió.

## Sprint 27 — plan

- **Fechas:** 2026-12-23 → 2026-12-30.
- **Objetivo:** resultados de B-03: qué detector de pelota va mejor y qué falta para elegirlo.
- **Tarea:** **T-289** (#gpu #data, permitidas). Es la única elegible. Orden: diseño, parte de CPU (12g, 12d y RP5),
  autopruebas y GPU en `pc3080`, e informe. Las precisiones están en el ROADMAP.
- **Segunda semilla:** `tracknetv2bg@288x512` y `wasb@288x512` se llevan 0,74 puntos de F1@8. Por debajo de 3 puntos, el
  protocolo (§4) pide entrenar los dos con otra semilla. Son dos entrenamientos en `pc3080`, en ese orden, cuando pasen las
  autopruebas. Si `wasb@576x1024` se mide y entra entre los dos mejores, la pareja se revisa (precisión 7 del ROADMAP).
- **Por qué sólo una, y no de 3 a 6:** no hay más tareas que puedan empezar, y no se rellena el sprint. Con una sola, dos de
  los tres carriles se quedan sin trabajo.
- **Qué puede impedir que T-289 llegue a `[x]`:**
  - **PadelVic no tiene etiquetas de pelota.** Con el criterio actual, eso basta para que quede `[~]`.
  - **Una autoprueba no llega al umbral.** En la última medida, WASB da 0,78 y TrackNetV2 0,92, y se pide 0,95.
    Faltan por medir TrackNetV2 con fondo y `wasb@576x1024`.
  - **La segunda semilla no se llega a medir,** por las autopruebas o por falta de horas en `pc3080`.
  - Mientras T-289 no esté en `[x]`, siguen paradas T-031, T-288, T-043 y T-180.
- **Lo que no entra y por qué:**
  - **T-281, T-279, T-250 y T-251** (CPU, criterio listo): siguen sin clave en `docs/harness/jira_map.json` y por eso no
    tienen casilla en el ROADMAP.
  - **T-241** espera a T-134, y **T-135**, a T-162.
  - **T-134, T-204, T-235, T-036, T-133, T-201, T-102 y T-107**: `#human` (T-107, también `#hold`).
  - El resto depende de alguna de las anteriores o de una `[~]`.
- **Tarea nueva escrita, sin alta:** **T-291**, etiquetas de pelota de PadelVic main. La pide el criterio (5) de T-289.
- **Propuestas de T-286 que no se dan de alta ahora:** aviso cuando el F1 cae a menos de la mitad del mejor, salud de las
  capas BN por época, estudio de la precisión de YOLO y ajuste de la EMA. Todas son sobre YOLO o su entrenamiento, y hoy YOLO
  es el que peor nota tiene. Se retoman si T-289 vuelve a entrenarlo.

## Para el usuario

1. **Crear la clave de Jira de T-281, T-279, T-250 y T-251**, en ese orden. Es lo que da trabajo a los carriles libres.
2. **Etiquetas de pelota de PadelVic (T-291).** Hay dos caminos:
   - **Etiquetar unos 2 000 fotogramas.** Entonces T-291 también necesita clave.
   - **Elegir un detector provisional sólo con PT100.** No basta con relajar el criterio (5) de T-289: el protocolo lo
     prohíbe hoy («nunca sólo con PT100», `docs/benchmarks/BENCHMARK_PROTOCOL.md` §1). Hace falta una decisión tuya por
     escrito que cambie esa regla. El riesgo: PT100 es una retransmisión, no nuestra cámara, así que el modelo elegido puede
     no ser el mejor en nuestros partidos y habría que rehacer parte de T-031.

   Recomendación del PO: la segunda, si aceptas ese riesgo, para no parar T-031, y etiquetar después, junto con los jugadores
   de T-134. Mientras no lo decidas, la regla sigue vigente y T-289 no elige detector para T-031.
3. **`wasb@576x1024` en RunPod:** decir en qué estado está el entrenamiento y si se sigue. El gasto autorizado es de 15 €/día
   y 40 € en total. Si no se sigue, su fila sale «no medido». Si se sigue y queda entre los dos mejores a menos de 3 puntos,
   se te pedirá confirmar otro entrenamiento en RunPod con la segunda semilla. Los datos del volumen se borran al terminar o,
   como tarde, a los 30 días.
4. **Horario de `pc3080`:** la última autorización escrita acababa el 2026-12-23 a las 9:30. Decir cuándo puede usarlo T-289.
   Además de las autopruebas, hay dos entrenamientos de segunda semilla, con un tope de 12 h cada uno. El de WASB con la
   semilla 0 tardó 476,23 min; el de TrackNetV2 con fondo no tiene la duración versionada.
5. **Grabar el partido de prueba (T-204).** Es lo que permite medir con vídeo propio.
