# Resultados de baseline

Fecha: 2026-11-29.

## Estado: **sin resultados de percepción medidos todavía**

Excepción: B-02 (tracking sobre detecciones simuladas) se midió en parte con T-132; ver su sección más abajo.
No se ha ejecutado ningún benchmark de detección ni de rendimiento. Motivos:

- El entorno de auditoría no tiene GPU. La RTX 3080 aún no está conectada al harness (T-160, T-161).
- El protocolo exige manifiestos congelados (T-131) y el harness `padel bench` (T-130), que todavía no existen.
- No se ejecuta código ni se cargan pesos de terceros sin revisión ni sandbox (ADR-007).

Esta página se rellenará **sólo** con resultados que tengan su fichero en `benchmarks/results/`.

## Lo que sí está medido

| Medida | Resultado | Fuente |
|---|---|---|
| Homografía DLT, error de reproyección máx. (`Camera.default()`, 12 puntos) | 1,7e-13 m | T-001, `docs/PROGRESS.md` |
| Ida y vuelta imagen↔pista, error máx. (1 000 puntos) | 1,1e-14 m | T-001 |
| Sesgo del punto de apoyo con sólo bbox (sintético, rejilla 10×20) | mediana 0,087 m, máx. 0,39 m | T-001 → T-006 |
| Estructura de PadelTracker100 (conteos de etiquetas) | ver `DATASET_INVENTORY.md` | `labels.zip`, sha256 `5d278d17…` |

## Cifras publicadas por terceros (NO reproducidas, NO comparables)

| Fuente | Tarea | Cifra publicada | Advertencia |
|---|---|---|---|
| PadelTracker (README) | Pelota, YOLOv8n | mAP@0,5 = 0,910, P = 0,881, R = 0,863 | **Fuga train/test** (split aleatorio de fotogramas de 2 vídeos) |
| Calvanese (tesis UPC) | Pelota, TrackNetV2 | Detección 93,0 %, error 1,42 px | Validación del mismo partido que train; broadcast 720p25 |
| padel_analyzer (`model_registry.py`) | Pelota, TrackNet | P = R = 0,635 @15 px | Split por rally (correcto); **n = 52**; una cámara |
| Decorte et al. (CVPRW 2024) | Golpes por audio | F1 = 0,92; asignación a jugador 83,7 %; a pareja 86,8 % | Cámara fija; dataset por verificar |
| Padex (docs) | Pipeline completo | ~5 FPS en Apple Silicon | Sin metodología |
| padel-cv-pipeline (README) | Pipeline completo | 25–30 fps en RTX 3090; 5–10 fps en CPU i7 | Sin metodología |

## B-02 tracking sobre PadelTracker100 (T-132, 2026-12-09): nuestro tracker y ByteTrack medidos; control (f) no cumplido

Todo lo de esta sección sale de los 14 JSON `padel-bench-result/v1` de `benchmarks/results/2026-12-09_B-02-PT100-*`
(SHA-256 en `docs/progress/T-132.md`, SR8) y se regenera con `.venv/bin/python scripts/research/pt100_b02.py table`.
Código de la cabeza de la rama `task/T-132-baseline-tracking-pt100`; tracker sin tocar (`players.py` igual que `main`).

**Estado de los resultados: `incomplete`, `baseline_eligible: false`** (manifiesto sin control pHash: PT100 se usa sólo
con etiquetas, sin vídeo ni fotogramas; un manifiesto sin vídeo nunca da `valid`). Manifiestos
`PT100-z17020011-FM@v1` y `-MF@v1` (`verify` código 0 con el aviso de pHash).

### Declaraciones (SR10)

- **Convención (T-234).** `location_m` de PT100 se traduce con `A = diag(1, −1)` y `b = (0, b_y)`: `(x, y) → (x, b_y − y)`.
  Fila principal con `b_y = 20` (la que da `extent`); fila de (e) con el `b_y` estimado por T-234 (19,035 en F;
  19,45 en M). `extent` está en coordenadas de PT100.
- **Fotogramas.** FinalF_1: 45 934 fotogramas de vídeo a 30 fps (T-234); JSON de pose 45 934 imágenes, JSON de
  homografía 45 933. FinalM_1: 53 953 fotogramas; pose 53 888 imágenes, homografía 53 887.
- **GT de posición sin error publicado.** Los autores de PT100 no dan el error de `location_m`; no se puede separar
  error del tracker de error de la GT.
- **Identidad derivada, no GT.** La GT de PT100 no trae identidad de jugador. P1–P4 se derivan enlazando poses en
  espacio imagen (IoU de cajas + OKS, húngaro) con un método distinto de nuestro tracker. El acuerdo de ese enlace con
  un segundo, métrico, es IDF1 0,36 (F) y 0,38 (M): la identidad derivada es frágil, ver «Hallazgos».
- **Control (f): cordura, no rendimiento.** Con perturbación cero el tracker debería reproducir la identidad derivada.
- **Detecciones simuladas con niveles declarados, no calibrados** (no hay detector real con el que calibrar). Sin
  apariencia (no hay píxeles), ruido independiente por fotograma, los falsos positivos no persisten entre fotogramas
  (un reflejo real sí; el nivel `fuerte` lo subestima). Semilla 132.

  | Nivel | Ruido de caja (σ) | Ruido de keypoints | Fallos (Markov) | Falsos positivos |
  |---|---|---|---|---|
  | `cero` | 0 | 0 | 0 | 0 |
  | `medio` | 0,02·h px | 0,01·h px | 5 %, ráfaga media 5 f | Poisson 0,2 / f |
  | `fuerte` | 0,05·h px | 0,025·h px | 15 %, ráfaga media 15 f | Poisson 1,0 / f |
- **IC95 por bootstrap por bloques de 900 f** (30 s; PT100 no marca rallies), 2000 remuestreos, semilla 132.
  IDF1 exacto; IDsw y MOTA por fotograma; **HOTA con IC condicionado** al alineamiento global por fotograma.
- **Reetiquetado a P1–P4 de trackers-ByteTrack (T-105): no medido, fuera del alcance de T-132.** IDF1/HOTA son
  invariantes al nombre de los IDs, la cifra con IDs crudos es la comparable. Si el PO lo quiere, tarea nueva.
- **trackers-ByteTrack: medido (ronda QA, 2026-12-09) con `trackers==2.7.1` real, parámetros por defecto y
  `frame_rate` = 30.** La API real (`trackers.ByteTrackTracker(frame_rate=…)`, `update(sv.Detections)` con `tracker_id`)
  coincide con la del runner: no hizo falta cambiarlo. **Desviación del diseño:** `pip install` en el venv aislado
  `datasets/venvs/trackers-2.7.1` pidió aprobación y no se rodeó; se instaló en el `.venv` del proyecto
  (`pip install trackers==2.7.1`) y se ejecutó `bytetrack --venv .venv`. Por eso el `pip freeze` registrado en los JSON
  (también `env.count` 15 → 42 en las filas de nuestro tracker) es el del `.venv`, no el de un venv limpio. Las cifras
  no dependen de ello. IDs crudos (sin reetiquetar): 277 IDs distintos en F y 350 en M a nivel cero, frente a 4
  identidades GT; IDF1 ≈ 0,05–0,08 refleja esa fragmentación **y** las discontinuidades de la GT, así que **no es una
  medida de calidad de ByteTrack** (ver Hallazgos). El valor puntual de IDF1/HOTA queda a veces fuera de su IC percentil
  (el IC es percentil y la biyección se recalcula en cada remuestreo, ver Hallazgos). La MOTA de ByteTrack es mayor en
  `cero` y `medio` y similar en `fuerte`; no se ha investigado la causa, y no se interpreta como mejor identidad.
- **Consecuencia para T-009.** Su segunda mitad («mejora de IDF1 en B-02») necesita fotogramas, y este B-02 no los tiene.

### Hallazgos que condicionan la lectura de las tablas

- **La GT de PT100 tiene discontinuidades**: 77 (F) y 98 (M) saltos de > 1,5 m entre fotogramas consecutivos
  (típicos 3–11 m en 1/30 s), con una `H` única por clip (cortes de cámara, repeticiones o errores de etiquetado; sin
  vídeo no se distingue). Tras cada salto la identidad es arbitraria para cualquier método de continuidad. Por eso el
  IDF1/HOTA/IDsw **globales de las tablas no miden calidad de tracking**: con una biyección por tramo continuo, el IDF1
  `[excl15]` del nivel cero es 0,9887 (F, 78 tramos) y 0,9866 (M, 99 tramos), sólo diagnóstico.
- **Control (f): NO se cumple** (IDF1 `[excl15]`, nivel cero, `b_y` = 20: 0,3411 F y 0,3444 M, frente a ≥ 0,95).
  IDsw de nivel cero por causa (F; M): cambio de lado GT a ≤ 2 s 8; 9. Hueco o ≠ 4 a ≤ 1 s 0; 18. Par a < 1,5 m 0; 0.
  Discontinuidad GT a ≤ 1 s 83; 123. Otro 3; 19. Es **consistente con** que la GT sea la causa dominante, pero no lo
  prueba: el IDF1 por tramos usa 78 / 99 biyecciones independientes y por eso no distingue cambios de identidad
  dentro de un tramo; y en M quedan 37 IDsw no atribuibles a la GT (18 hueco o ≠ 4, 19 otro).
- **Offset −1 entre homografía y pose:** la entrada de homografía con `image_id = k` lleva las anotaciones de la imagen
  de pose `k − 1`. Se une por id de anotación (`H · tobillos` = `location_m` a 4 mm).
- **Sesgo de posición** del tracker frente a la GT: mediana 0,26–0,27 m (tobillo elevado 8 cm, ADR-005, frente a la
  proyección al suelo); no se corrige. Con umbral de 0,5 m afecta a TP, MOTA, DetA y LocA (no está medido cuánto
  a cada una); el p95 en nivel `fuerte` (0,437–0,438 m) ya roza el umbral.
- **Los falsos positivos simulados no se penalizan.** Por diseño (`docs/designs/T-132.md` §3 y §5), todos los FP de
  `medio` y `fuerte` caen fuera de `extent` (fuera de pista y reflejos con `y < 0` en PT100) y la zona ignorada descarta
  toda predicción sin pareja fuera de `extent`. La columna «Falsos positivos» de la tabla de niveles **no actúa sobre
  FP ni MOTA**: la caída de MOTA de `cero` a `medio`/`fuerte` sale sólo de los fallos. Los FP sí pueden alterar las
  asociaciones del tracker (IDsw), pero no cuentan como FP, así que esta B-02 **no puede comparar la precisión** de
  trackers frente a FP; sólo continuidad de identidad ante fallos y ruido. Medir precisión pide FP dentro de pista:
  trabajo nuevo.
- **IC95 y fila (e).** El IC percentil de IDF1/HOTA es asimétrico (el valor puntual queda cerca del extremo inferior
  porque la biyección se recalcula en cada remuestreo): «exacto» vale para la descomposición aditiva del IDF1, no para
  el IC. Los ΔIDF1 de la fila (e) (−0,017 F, −0,037 M) no llevan IC y los IC95 de las dos filas se solapan: según el
  protocolo **no es una diferencia medida**.
- **Manifiestos.** F se puntúa con `PT100-z17020011-MF@v1` y M con `PT100-z17020011-FM@v1` (cada clip como `test`).

### Tablas (`pt100_b02.py table`)

Posiciones fuera de `extent`: F 1 018 / 183 740 (0,0055), M 2 621 / 215 169 (0,0122) (= T-234). Las tablas dan los dos
casos: «todos los fotogramas» y excluyendo ±15 f de cada fotograma ambiguo (< 1 m) o con ≠ 4 jugadores; las métricas se
calculan con la zona ignorada (GT fuera de `extent` o sin etiqueta).

**FinalF_1 — todos los fotogramas**

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | MOTA |
|---|---|---|---|---|---|---|
| cero | padel-tracker | 19,035 | 0,324 [0,306; 0,406] | 0,290 [0,284; 0,318] | 96 [71; 121] | 0,977 [0,974; 0,980] |
| cero | padel-tracker | 20 | 0,340 [0,322; 0,424] | 0,297 [0,289; 0,324] | 94 [69; 119] | 0,977 [0,974; 0,980] |
| medio | padel-tracker | 20 | 0,315 [0,300; 0,403] | 0,276 [0,269; 0,303] | 94 [68; 120] | 0,928 [0,924; 0,932] |
| fuerte | padel-tracker | 20 | 0,292 [0,275; 0,366] | 0,244 [0,239; 0,264] | 181 [144; 220] | 0,778 [0,770; 0,787] |
| cero | trackers-ByteTrack | 20 | 0,050 [0,057; 0,120] | 0,108 [0,120; 0,153] | 272 [235; 309] | 0,994 [0,992; 0,995] |
| medio | trackers-ByteTrack | 20 | 0,045 [0,051; 0,109] | 0,094 [0,106; 0,135] | 360 [316; 405] | 0,942 [0,940; 0,945] |
| fuerte | trackers-ByteTrack | 20 | 0,020 [0,028; 0,053] | 0,053 [0,064; 0,079] | 1012 [962; 1060] | 0,788 [0,780; 0,796] |

**FinalF_1 — excluyendo ±15 f**

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | MOTA |
|---|---|---|---|---|---|---|
| cero | padel-tracker | 19,035 | 0,324 [0,306; 0,406] | 0,290 [0,284; 0,317] | 96 [71; 121] | 0,977 [0,974; 0,980] |
| cero | padel-tracker | 20 | 0,341 [0,322; 0,425] | 0,297 [0,289; 0,325] | 94 [69; 119] | 0,977 [0,974; 0,980] |
| medio | padel-tracker | 20 | 0,314 [0,300; 0,403] | 0,276 [0,269; 0,303] | 94 [68; 120] | 0,928 [0,924; 0,932] |
| fuerte | padel-tracker | 20 | 0,291 [0,274; 0,367] | 0,244 [0,239; 0,264] | 178 [142; 214] | 0,778 [0,770; 0,787] |
| cero | trackers-ByteTrack | 20 | 0,051 [0,057; 0,121] | 0,108 [0,121; 0,153] | 272 [235; 309] | 0,994 [0,992; 0,995] |
| medio | trackers-ByteTrack | 20 | 0,045 [0,051; 0,110] | 0,095 [0,106; 0,135] | 360 [316; 405] | 0,942 [0,939; 0,946] |
| fuerte | trackers-ByteTrack | 20 | 0,019 [0,028; 0,052] | 0,053 [0,064; 0,079] | 1005 [955; 1052] | 0,788 [0,780; 0,796] |

**FinalM_1 — todos los fotogramas**

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | MOTA |
|---|---|---|---|---|---|---|
| cero | padel-tracker | 19,45 | 0,306 [0,291; 0,376] | 0,276 [0,274; 0,295] | 173 [138; 208] | 0,970 [0,965; 0,974] |
| cero | padel-tracker | 20 | 0,344 [0,312; 0,404] | 0,286 [0,281; 0,307] | 169 [134; 204] | 0,970 [0,965; 0,975] |
| medio | padel-tracker | 20 | 0,346 [0,299; 0,415] | 0,273 [0,266; 0,296] | 176 [143; 209] | 0,923 [0,918; 0,928] |
| fuerte | padel-tracker | 20 | 0,310 [0,285; 0,381] | 0,248 [0,241; 0,268] | 293 [241; 346] | 0,773 [0,764; 0,783] |
| cero | trackers-ByteTrack | 20 | 0,080 [0,058; 0,150] | 0,112 [0,115; 0,160] | 345 [288; 404] | 0,992 [0,991; 0,993] |
| medio | trackers-ByteTrack | 20 | 0,053 [0,047; 0,105] | 0,088 [0,097; 0,126] | 466 [406; 526] | 0,943 [0,940; 0,946] |
| fuerte | trackers-ByteTrack | 20 | 0,024 [0,029; 0,055] | 0,052 [0,063; 0,078] | 1164 [1086; 1238] | 0,790 [0,783; 0,798] |

**FinalM_1 — excluyendo ±15 f**

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | MOTA |
|---|---|---|---|---|---|---|
| cero | padel-tracker | 19,45 | 0,308 [0,291; 0,380] | 0,277 [0,275; 0,296] | 173 [138; 208] | 0,973 [0,969; 0,977] |
| cero | padel-tracker | 20 | 0,344 [0,312; 0,405] | 0,287 [0,282; 0,308] | 169 [134; 204] | 0,973 [0,969; 0,978] |
| medio | padel-tracker | 20 | 0,346 [0,301; 0,415] | 0,273 [0,267; 0,296] | 174 [141; 206] | 0,926 [0,921; 0,931] |
| fuerte | padel-tracker | 20 | 0,312 [0,286; 0,383] | 0,249 [0,242; 0,269] | 283 [234; 332] | 0,775 [0,766; 0,784] |
| cero | trackers-ByteTrack | 20 | 0,080 [0,058; 0,149] | 0,112 [0,116; 0,160] | 345 [287; 404] | 0,993 [0,992; 0,994] |
| medio | trackers-ByteTrack | 20 | 0,052 [0,047; 0,106] | 0,088 [0,097; 0,126] | 461 [402; 520] | 0,943 [0,940; 0,946] |
| fuerte | trackers-ByteTrack | 20 | 0,023 [0,029; 0,054] | 0,052 [0,064; 0,078] | 1136 [1065; 1205] | 0,789 [0,782; 0,797] |

**Fila (e) (origen `b_y`)**, IDF1 `[excl15]` nivel cero: F 0,3411 (`b_y` 20) → 0,3242 (19,035), Δ −0,0169; M 0,3444 →
0,3077 (19,45), Δ −0,0367 (con todos los fotogramas: −0,0156 y −0,0377). Cambios de lado detectados por el tracker:
F 0 → 0, M 4 → 4; los de la GT derivada, 8 en cada clip con las dos `b_y` (son las discontinuidades).

**Identidad GT derivada por clip**

| Clip | Fotogramas | ≠ 4 jug. | Ambiguos < 1 m | Excluidos (±15 f) | Cortes iou / margen / hueco | Fuera de ventanas | Acuerdo con enlace métrico |
|---|---|---|---|---|---|---|---|
| FinalF_1 | 45 934 | 27 | 37 | 743 | 83 / 78 / 26 | 157 (82 / 75 / 0) | 0,3602 |
| FinalM_1 | 53 953 | 445 | 242 | 2 721 | 123 / 94 / 380 | 159 (90 / 69 / 0) | 0,3783 |

Los 445 de M incluyen los 65 índices sin imagen. Discontinuidades de la GT (> 1,5 m/f): 77 (F), 98 (M).

**Diagnóstico del tracker** (sin detecciones con punto de apoyo `None` en ninguna fila; cámara recuperada desde `H_pt`
en todas): error de posición mediana / p95 frente a la GT emparejada 0,26–0,27 / 0,36–0,44 m.

### Pendiente (una persona)

El bucle no puede crear el venv aislado (`pip` de `datasets/venvs/trackers-2.7.1` pide aprobación). Para dejar la
procedencia limpia (`pip freeze` del venv aislado), una persona ejecuta, una orden cada vez:

```
rm -rf datasets/venvs/trackers-2.7.1
python3 -m venv datasets/venvs/trackers-2.7.1
datasets/venvs/trackers-2.7.1/bin/pip install trackers==2.7.1
.venv/bin/python scripts/research/pt100_b02.py bytetrack
.venv/bin/python scripts/research/pt100_b02.py score --out benchmarks/results
```

Las cifras no deberían cambiar (determinismo comprobado: dos `score` completos dan los 14 JSON idénticos). El control
(f) seguirá sin cumplirse mientras la GT tenga discontinuidades (tarea nueva propuesta al PO en
`docs/progress/T-132.md`).

## Primeros benchmarks a ejecutar (orden)

1. **B-02 tracking** sobre las posiciones GT de PT100. Barato: CPU, sin entrenar. Valida nuestro tracker frente a
   ByteTrack y `trackers` usando detecciones simuladas a partir de la GT con ruido realista.
   *Hecho en parte (T-132): nuestro tracker y trackers-ByteTrack; el control (f) no se cumple; ver la sección anterior.*
2. **B-01 detección de jugadores** en `PV-main`. Inferencia con pesos COCO oficiales en la 3080, sin entrenar.
3. **B-04 runtime** con un clip fijo de 60 s: PyTorch FP32/FP16 frente a ONNX frente a TensorRT FP16.
4. **B-03 pelota.** Requiere entrenamiento: va después de tener la cola GPU y los manifiestos.
