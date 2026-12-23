# Sprint 25 — cierre

## 2026-12-23 — Cierre (PO)

- **Fechas:** 2026-12-15 → 2026-12-22. Se cierra vencido. `main` está en 7d125e8, con el CI en verde y sin PR abiertos.
- **Objetivo:** primeras estadísticas de partido sobre simulación, con la lógica separada del detector de pelota, y
  cerrar tres cabos del sprint 24. **Cumplido:** las seis tareas originales (T-029, T-014, T-026, T-021, T-259 y T-261)
  están en `main`.
- **Balance:** 37 de 39 tareas en `[x]`. Las 39 salen de 6 originales, 23 por la fila 22c (12 ampliaciones automáticas),
  7 a petición del usuario (que además reabrió T-263) y 3 de dos grooms. Quedan abiertas T-286 y T-290.
- **Alcance de las cifras:** casi todas son de `padel.sim`. No dicen cómo irá con vídeo propio, que sigue sin grabarse
  (T-204, T-120). Las que usan datos reales lo indican.

### Hecho

Cifras de `docs/progress/T-XXX.md`, salvo la reserva de T-037, que está en el ROADMAP.

**Del vídeo al informe (F1 y F2)**

- **T-014** (PR #157): posicionamiento de pareja. Con ruido de 2 px, peor error de tiempo por estado 0,31 % (umbral 3 %)
  y de instante 0,12 s (umbral 0,2 s).
- **T-021** (PR #156): golpes por jugador. Con eventos de la verdad, jugador correcto 99,60 % sin ruido y ≥ 98,27 % con
  ruido; error de velocidad mediano 0,61 %. Con el detector de T-003: precisión 81,03 % y recall 35,07 % (sin umbral).
- **T-026** (PR #159): inicio y fin de rally a ±0,5 s: 100/100 con eventos de la verdad y 85,2 % con eventos degradados.
  Con `track_ball`, 1/20 (sin umbral).
- **T-022** (PR #168): puntos. Con la verdad, causa y ganador 99/100. Con eventos degradados, ganador correcto 87,4 % y
  ganador equivocado 3,4 %. Con `track_ball`, ganador correcto 8/20 (sin umbral).
- **T-023** (PR #173, ADR-009): marcador propuesto con revisión. Hay que revisar el 15,3 % de los puntos; tras
  revisarlos, 96,6 % de ganadores correctos y 83,8 % de juegos correctos con punto de oro (77,1 % con ventaja).
- **T-025** (PR #167): métricas tácticas. Peor error por región 0,33 % y de separación media 0,37 %
  (semillas 0–4, 2 px).
- **T-015** (PR #163): informe JSON y Markdown del partido, con esquema validado y motivo para cada dato que falta.
- **T-267** (PR #185): winners y errores. 99/100 con la verdad; con eventos degradados, 94,1 % de las atribuciones
  correctas y 86,5 % de los puntos atribuidos.
- **T-268** (PR #188): resumen en texto con plantillas; todos los números salen del JSON.
- **T-277** (PR #217): colocación de golpes. Celda correcta 93,4 % con ruido; con eventos degradados, precisión 97,9 % y
  cobertura 73,1 % (umbral 70 %, margen estrecho). No está en el informe.
- **T-265** (PR #179): perfil acumulado por jugador; totales y medias exactos en tres partidos sintéticos.
- **T-264** (PR #184): un clip por rally; 0 fotogramas de error en los 16 extremos medidos.
- **T-033** (PR #231): orden `padel analyze`. Distancia con ruido, peor error 1,240 % (umbral 5 %); zonas, 3,333 puntos
  (umbral 5). En cinco partidos sintéticos completos salen 182 de 359 golpes (≈ 51 %) y 29 de 50 ganadores correctos
  (sin umbral), en 149–254 s por partido.

**Lo que ve el usuario**

- **T-053** (PR #177): reproductor web del informe, sin red. 28 tests e2e propios en verde.
- **T-276** (PR #216): winners y errores en el Markdown y el reproductor; 30/30 celdas iguales al JSON en cinco partidos.
- **T-284** (PR #223): mapa de calor por jugador; 800/800 celdas iguales al informe.
- **T-273** (PR #225, ADR-037): visor de fallos de detección. Saltos con 0 fotogramas de error y puntos a ≤ 1 px. Sólo
  probado con vídeo sintético.

**Cámara y calibración**

- **T-111** (PR #164): refinado por líneas, de 22,6–33,5 cm de error a 0,19–0,35 cm; 20/20 giros avisados en 1,28 s y 0
  falsos avisos en 10 min × 5 semillas. No cubre pistas sin perímetro pintado.
- **T-269** (PR #189, ADR-031): lente gran angular; de 33,9–35,4 cm a 2,18–3,67 cm.
- **T-270** (PR #194 y #196, ADR-033): análisis con lente. Error de jugadores +0,21…+0,22 cm frente a la misma escena sin
  lente. La duración de sus tests (< 20 s) no se pudo volver a medir con la máquina libre.
- **T-271** (PR #195, ADR-034): refinado con lente; peor error 0,65 cm.
- **T-038** (PR #174): apoyo con cuerpos realistas; 0,00 cm con los dos tobillos visibles. Límite: 6,51 cm de media con un
  solo tobillo y la cámara en esquina.
- **T-266** (PR #180): estudio de una segunda cámara. En la mitad lejana, mediana de 4,76 a 1,52 cm. Comprarla o no es
  del usuario.

**Pelota, saque y audio**

- **T-027** (PR #169, ADR-028): arrastre del aire. Con el coeficiente conocido, botes 100 %, paredes ≥ 94,4 % y ≤ 1 falso
  positivo en 80 golpes. Va apagado: con el coeficiente a ±25 % salen 12–15 falsos positivos.
- **T-263** (PR #181 y #214): juez del saque. En la reserva, llamadas firmes equivocadas 0/824 (1 px) y 4/718 = 0,56 %
  (2 px), con umbral 1 %. El PO cambió el criterio (b) antes de medir la reserva.
- **T-141** (PR #205, audio real de Decorte): F1 0,9101 (IC95 0,8997–0,9200), «viable» según la regla fijada. Mide «golpe
  dentro de su ventana», no el instante exacto; la línea base sin entrenar da 0,9036 y no hay referencia de azar.
- **T-037** (PR #232, ADR-038): fusión de audio y trayectoria. En la reserva, F1 de 0,569 a 0,615 (+0,046, IC95 +0,011 a
  +0,090). Sólo con audio sintético.

**Medidas y decisiones con datos reales**

- **T-259** (PR #158): `swap_geo` se queda apagada; no baja los cambios entre compañeros en ninguna de las 6 celdas de
  PT100. Casi no llegó a actuar, así que PT100 no prueba ni que ayude ni que no.
- **T-039** (PR #203): altura real del tobillo en el mocap de PadelVic 0,1456 m (IC95 0,1442–0,1469; 0,1229 m con
  otra estimación del suelo), frente a los 0,08 m del código. Veredicto `no_decidible`: la fusión
  sigue apagada y las constantes no cambian.
- **T-136** (PR #199 y #230, ADR-010): nuestras métricas coinciden con TrackEval, con diferencia 0 en las secuencias con
  verdad y predicción. También en el CI, con Python 3.11 y 3.13.
- **T-029** (PR #154): lectura columnar en 4,18 s de CPU (`.jsonl`) y 4,82 s (`.gz`), con 326 MB.

**GPU y harness**

- **T-272** (PR #201, #207 y #209; cierre en #210, ADR-032): runner del PC con la RTX 3080, probado en el PC real.
  PadelVic main está allí y verificado, sin etiquetas; el usuario pasó el congelado de su manifiesto a T-134.
- **T-140** (PR #228, ADR-039): herramientas de B-03. **No hay resultado de B-03**: el F1@8 de 0,524 de WASB 288×512 en
  test sale de un fichero `invalid_manifest` y lo hunde el tramo de `FinalM_1` sin etiquetar. Los resultados son de T-289.
- **T-285** (PR #221): tope total de gasto obligatorio en `gpuq`. La imagen no se construyó en esta tarea.
- **T-256** (PR #172): claves SSH generadas en el primer arranque. Quedan a mano publicar la imagen y rotar las claves.
- **T-278** (PR #215): test intermitente arreglado; 50/50 con y sin carga.
- **T-261** (PR #160): guarda contra escribir comentarios con `gh api`. El usuario la activó, junto con la de T-152, en el
  PR #162.

### No hecho y por qué

- **T-286** `[ ]` (#gpu #data): esperó a que T-140 se mergeara, el 2026-12-22 por la noche. Está **en curso** en la rama
  local `task/T-286-yolo-val-colapso` (e96c013), sin PR. Según su diario, todavía sin revisar:
  - la causa es la media móvil de los pesos (EMA) de YOLO: en la época 12 da 0,0128 de F1@8 en validación, y los pesos
    del modelo, 0,8753;
  - el usuario aprobó en el chat validar y exportar YOLO sin EMA;
  - falta repetir el entrenamiento en `pc3080` y puntuarlo.
- **T-290** `[ ]` (#data): entró por la fila 22c el mismo día en que vencía el sprint. No tiene diseño ni trabajo hecho.

### Lecciones

- **El cuello de botella es detectar la pelota, no la analítica.** Con eventos de la verdad casi todo pasa del 95 %; con
  el detector de eventos actual se pierden entre la mitad (T-033) y dos tercios (T-021) de los golpes, y eso con pelota
  simulada. Sin un detector de pelota elegido (B-03) no se puede medir en vídeo real.
- **Las etiquetas se comprueban antes de entrenar.** El hueco de `FinalM_1` se vio después de entrenar varios modelos;
  invalidó sus notas y acabó con la vuelta MF.
- **El trabajo de CPU se agotó por falta de claves de Jira, no de ideas.** Cuatro tareas con criterio listo no pueden
  entrar. Hace falta tenerlas dadas de alta antes de planificar.
- **Un sprint de 39 tareas ya no describe un objetivo.** El 26 vuelve a uno solo, y la fila 22c lo amplía si hace falta.

## Sprint 26 — plan

- **Fechas:** 2026-12-23 → 2026-12-30.
- **Objetivo:** notas de B-03 en las que se pueda confiar, para poder elegir el detector de pelota en T-289.
- **Tareas, en orden:**
  1. **T-290** (#data, permitida): el tramo de `FinalM_1` sin cajas cuenta como «sin etiqueta» y las notas de FM se
     recalculan sin reentrenar. Es la única tarea elegible hoy y T-289 depende de ella. Empieza por el diseño del TL.
  2. **T-286** (#gpu #data): se arrastra porque está en curso. **No es elegible para los carriles** con las etiquetas de
     este plan (`data`, sin `gpu`): sigue en su rama y la lleva quien la tiene abierta.
- **Por qué sólo dos, y no de 3 a 6:** no hay más tareas elegibles. No se rellena el sprint con tareas que no pueden
  empezar.
- **Paralelismo:** las dos tocan `bench/b03.py` y `bench/b03_cli.py`. El TL de T-290 mira antes la rama de T-286. `pc3080`
  admite un trabajo a la vez: T-290 sólo lo necesita para traer predicciones y espera si está ocupado.
- **Lo que no entra y por qué:**
  - **T-289** (resultados de B-03): espera a T-290. Es la siguiente en cuanto esté en `[x]`, con `--allow gpu,data`.
  - **T-281, T-279, T-250 y T-251** (CPU, criterio listo): siguen sin clave en `docs/harness/jira_map.json`. **T-287**
    (`padel detect`) tampoco la tiene y además espera a T-030 y T-031.
  - **T-134, T-204, T-235, T-036, T-133, T-201, T-102 y T-107**: `#human` (T-107, también `#hold`).
  - El resto depende de alguna de las anteriores o de una `[~]`.

## Para el usuario

1. **Crear la clave de Jira de T-281, T-279, T-250 y T-251**, en ese orden. Es lo que más desbloquea: sin ellas, cuando
   T-290 acabe los carriles se quedan sin trabajo de CPU.
2. **T-286:** publicar la `HUMAN-DECISION` en su PR cuando exista (YOLO sin EMA cambia ADR-039). Mientras la rama siga
   abierta en otra carpeta y sin subir, no lanzar los carriles con `--allow gpu`: podrían repetir la tarea.
3. **T-289:** decidir si los carriles pueden usar `gpu` cuando T-290 esté hecha. El gasto en RunPod sigue pidiendo su
   visto bueno.
4. **Grabar el partido de prueba (T-204).** Desbloquea T-120 y, con ella, medir todo esto con vídeo propio.
5. **T-256:** publicar la imagen nueva y rotar las claves SSH del volumen (runbook en `GPU_EXECUTION.md`).
6. **Propuestas de los diarios sin alta**, por prioridad. Si interesan, necesitan clave de Jira:
   - altura del tobillo y fusión con un detector real (A y B de T-039);
   - control de azar para el audio (T-141);
   - robustez de la pelota: coeficiente de arrastre desconocido, detecciones falsas y rozamiento (T-027);
   - error grueso del localizador del saque en el fondo lejano (T-263);
   - llevar al informe la colocación (T-277), la táctica (T-025) y el marcador (T-023).
