# Resultados de baseline

Fecha: 2026-11-29 (sección B-02: 2026-12-10; sección B-03: 2026-12-23).

## Estado: **sin resultados de percepción medidos todavía, salvo B-02 (tracking sobre detecciones simuladas) y B-03 (pelota, parcial)**

B-02 se midió con T-132 y se rehízo con T-240 (identidad por tramos continuos de la GT): nuestro tracker y ByteTrack,
sobre PadelTracker100. Con la identidad por tramos el control (c) **se cumple** (IDF1 por tramos `[excl15]` 0,9887 F y
0,9866 M frente a ≥ 0,95); las cifras globales de T-132 (control (f)) no miden calidad de tracking y quedan sólo como
referencia. De detección de pelota sólo está B-03 en PT100 (T-289, parcial; sección más abajo); no hay benchmark de detección de jugadores ni de runtime. Lo que sigue describe el estado anterior a B-03:

- El entorno de auditoría no tiene GPU. La RTX 3080 aún no está conectada al harness (T-160, T-161).
- El harness `padel bench` (T-130) y la herramienta de manifiestos (T-131) ya existen; B-02 usa manifiestos
  congelados de PT100 (`benchmarks/manifests/`). Faltan los de PadelVic y los de los demás benchmarks.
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

## B-02 tracking sobre PadelTracker100 (T-132 y T-240, 2026-12-10): identidad por tramos continuos de la GT; control (c) cumplido

Todo lo de esta sección sale de los 14 JSON `padel-bench-result/v1` de `benchmarks/results/2026-12-10_B-02-PT100-*`
(SHA-256 en `docs/progress/T-240.md`) y se regenera con `.venv/bin/python scripts/research/pt100_b02.py table`. Se
generaron con el árbol limpio (`git.dirty: false`, `git.sha` `329271e09e48…`, el commit que retiró los JSON de T-132) y
dos `score` completos dieron los 14 JSON idénticos byte a byte. `src/padel/tracking/` no cambia respecto de `main`.

**Estado de los resultados: `incomplete`, `baseline_eligible: false`** (manifiesto sin control pHash: PT100 se usa sólo
con etiquetas, sin vídeo ni fotogramas; un manifiesto sin vídeo nunca da `valid`). Manifiestos
`PT100-z17020011-FM@v1` y `-MF@v1` (`verify` código 0 con el aviso de pHash).

### Método de los tramos (T-240, ADR-022)

La GT de PT100 no trae identidad de jugador y tiene saltos de > 1,5 m entre fotogramas con jugadores (cortes de
cámara, repeticiones o errores de etiquetado; sin vídeo no se distingue). Tras un salto cualquier identidad derivada es
arbitraria. Por eso la identidad se mide **dentro de cada tramo continuo**, no entre tramos.

- **Salto.** Para cada fotograma `b` con jugadores se empareja (húngaro rectangular por distancia, sin etiquetas) con el
  **último fotograma anterior con jugadores** `a` (no con `b − 1`: un corte escondido en un hueco también cuenta); hay
  salto si algún par queda a más de 1,5 m. El umbral es fijo (no se escala con `b − a`). Se informan aparte los saltos
  consecutivos (`b − a = 1`) y los saltos a través de huecos (`b − a > 1`): F 77 + 0 = 77, M 98 + 0 = 98 (las cifras de
  T-132, 77 y 98, se reproducen exactamente; los 66 fotogramas vacíos de M no esconden ningún salto).
- **Tramo.** Intervalo maximal de índices `[s, e]` de `[lo, hi]` sin ningún salto dentro: empieza en `lo` o en un `b`
  con salto y acaba en el fotograma anterior al siguiente `b` o en `hi`. Los fotogramas vacíos pertenecen al tramo en
  curso (no lo parten por sí mismos). F: 78 tramos (mínimo 107 f, mediana 474,5 f, 0 de < 30 f); M: 99 tramos (mínimo
  1 f, mediana 402 f, 3 de < 30 f).
- **Biyección por tramo = reetiquetado `(tramo, id)`.** Cada id, **en la GT y en la predicción**, se convierte en el par
  `(tramo, id)` (ids densos, orden lexicográfico) y se aplican las fórmulas de siempre de `padel.bench.tracking`. Con eso
  la matriz de coocurrencias del IDF1 queda diagonal por bloques de tramo, la biyección óptima global es exactamente
  una biyección independiente por tramo y IDTP, IDFN e IDFP se suman; el IDF1 por tramos pondera por detección (no por
  tramo) y es igual (1e-12) al IDF1 por tramos de T-132. HOTA asocia sólo dentro del tramo. En IDsw/MOTA la GT estrena
  ids en cada salto, así que el cambio de id del tracker en el corte no cuenta; un intercambio **dentro** de un tramo sí.
- **IC95.** El mismo bootstrap por bloques de 900 f de T-132 (2000 remuestreos, semilla 132, percentil BC) sobre los
  fotogramas reetiquetados. Los bloques se definen por índice de fotograma, independientes de los tramos. Biyección y
  alineamiento fijos (los de la secuencia completa): los IC de IDF1 y HOTA son **condicionales**, como en T-132.
- **Qué se excluye.** Dentro de `extent` y con la zona ignorada de T-132 (GT sin etiqueta o fuera de `extent`, y las
  predicciones emparejadas con ellas o sin pareja fuera de `extent`). `[tramos,excl15]` reetiqueta con todos los
  fotogramas y luego quita ±15 f de cada fotograma ambiguo (< 1 m) o con ≠ 4 jugadores; **no** se quitan ventanas
  alrededor de los saltos (así el control (c) es comparable con el diagnóstico de T-132).
- **Qué no ve la métrica por tramos.** (1) Un intercambio de identidad que coincida con un salto: cada tramo tiene su
  biyección, es el precio de no tener identidad GT entre tramos. (2) La identidad entre tramos. (3) Un tramo muy corto
  da IDF1 ≈ 1 casi gratis (peso por detección). (4) La identidad dentro de un tramo sigue siendo la **derivada** (enlace
  IoU + OKS de T-132), no una identidad GT.

### Declaraciones

- **Convención (T-234).** `location_m` de PT100 se traduce con `A = diag(1, −1)` y `b = (0, b_y)`: `(x, y) → (x, b_y − y)`.
  Fila principal con `b_y = 20` (la que da `extent`); fila de (e) con el `b_y` estimado por T-234 (19,035 en F;
  19,45 en M). `extent` está en coordenadas de PT100.
- **Fotogramas.** FinalF_1: 45 934 fotogramas de vídeo a 30 fps (T-234); JSON de pose 45 934 imágenes, JSON de
  homografía 45 933. FinalM_1: 53 953 fotogramas; pose 53 888 imágenes, homografía 53 887.
- **GT de posición sin error publicado.** Los autores de PT100 no dan el error de `location_m`; no se puede separar
  error del tracker de error de la GT.
- **Identidad derivada, no GT.** P1–P4 se derivan enlazando poses en espacio imagen (IoU de cajas + OKS, húngaro) con un
  método distinto de nuestro tracker. El acuerdo de ese enlace con un segundo, métrico, es IDF1 0,36 (F) y 0,38 (M): la
  identidad derivada es frágil fuera de los tramos auditados por (c).
- **Calibración oráculo.** Ambos trackers usan `T_b · H_pt` de la propia GT (`pt100.calibration(clip, b_y)`). Afecta
  a los valores absolutos de posición, TP y MOTA, no al contraste entre trackers.
- **Control (c): cordura, no rendimiento.** Con perturbación cero, `b_y` = 20 y nuestro tracker, el IDF1 por tramos
  `[tramos,excl15]` debe ser ≥ 0,95.
- **Detecciones simuladas con niveles declarados, no calibrados** (no hay detector real con el que calibrar). Sin
  apariencia (no hay píxeles), ruido independiente por fotograma, los falsos positivos no persisten entre fotogramas
  (un reflejo real sí; el nivel `fuerte` lo subestima). La confianza `DET_CONF` es constante (0,9) sólo en las
  detecciones reales; los FP simulados llevan conf ~ U(0,3; 0,6) y no llevan keypoints (`simdet.py`, `FP_CONF`).
  Nuestro tracker no filtra por la conf de la caja (sólo usa la de keypoints), pero ByteTrack con umbrales por defecto
  previsiblemente no abre pista con esos FP: sesgo a favor de ByteTrack en `medio` y `fuerte` (asociaciones e IDsw), en
  sentido contrario al de que nuestro tracker emite como mucho 4 posiciones por fotograma (sus FP quedan acotados por
  construcción); no se ha medido cuánto. Una sola semilla de simdet (132) por nivel: su variabilidad no está en el IC95
  (medida aparte en [T-245](#causas-de-los-fp-y-variación-por-semilla-t-245)).

  | Nivel | Ruido de caja (σ) | Ruido de keypoints | Fallos (Markov) | Falsos positivos |
  |---|---|---|---|---|
  | `cero` | 0 | 0 | 0 | 0 |
  | `medio` | 0,02·h px | 0,01·h px | 5 %, ráfaga media 5 f | Poisson 0,2 / f |
  | `fuerte` | 0,05·h px | 0,025·h px | 15 %, ráfaga media 15 f | Poisson 1,0 / f |
- **Falsos positivos dentro de pista (T-240, resuelve el HIGH declarado en T-132).** El tipo de cada FP se reparte con
  la misma variable aleatoria de T-132 (el flujo por fotograma no cambia: el nivel `cero` da los mismos bytes): ¼
  fuera de pista (pie en `x ∈ [−3; −0,5] ∪ [10,5; 13]`, `y ∈ [0; 20]`), ¼ reflejo en el cristal del fondo (`y_pt → −y_pt`
  de un jugador de la mitad lejana; sin lejanos cuenta como fuera) y **½ dentro de pista** (pie uniforme con 0,5 m de
  margen a las líneas, `x ∈ [0,5; 9,5]`, `y ∈ [0,5; 19,5]`). Los de fuera y de reflejo caen fuera de `extent` y se
  ignoran; los de dentro cuentan como FP (y bajan la MOTA). No persisten entre fotogramas (supuesto declarado). Conteos
  por tipo medidos en `extra.simdet.fp_counts` (tabla más abajo): `dentro` > 0 en los cuatro clip × nivel con λ > 0.
  λ total por nivel sin cambios (0 / 0,2 / 1,0 por fotograma).
- **IC95 por bootstrap por bloques de 900 f** (30 s; PT100 no marca rallies), 2000 remuestreos, semilla 132. IDsw, FP y
  MOTA por fotograma; **IDF1 y HOTA con IC condicionales** (ver «Método»); percentil con corrección de sesgo (BC) **sin
  recortar al punto**: el IC puede no contenerlo (`ci_diag.point_outside`, marcado con `*` en las tablas).
- **Reetiquetado a P1–P4 de trackers-ByteTrack (T-105): no medido, fuera del alcance de T-132 y T-240.** Con IDs crudos
  de ByteTrack, la biyección por tramo ya compensa que el id cambie de un tramo a otro, pero no que se fragmente dentro
  de un tramo (eso es IDsw, y cuenta).
- **trackers-ByteTrack: medido con `trackers==2.7.1` real, parámetros por defecto y `frame_rate` = 30**, en el venv
  aislado `datasets/venvs/trackers-2.7.1` (Python 3.13, 31 distribuciones sin el paquete del proyecto):
  `model.version` 2.7.1 y `model.pip_freeze_sha256` `e9073fd50a82…` (SHA-256 de la salida literal de `pip freeze` de ese
  venv, no del `.venv` del proyecto); `env.deps.sha256` `df22f662f0b2…` es el de las líneas `nombre-normalizado==versión`
  ordenadas del `.venv` que ejecuta `score`. Son dos entornos y dos serializaciones, no comparables entre sí. La salida
  no confirmada se omite (asignación por IoU ≥ 0,5).
- **Consecuencia para T-009.** Su segunda mitad («mejora de IDF1 en B-02») necesita fotogramas, y este B-02 no los tiene.

### Hallazgos que condicionan la lectura de las tablas

- **Control (c): se cumple.** IDF1 `[tramos,excl15]` con perturbación cero, `b_y` = 20 y nuestro tracker: **0,9887 (F) y
  0,9866 (M)** frente a ≥ 0,95 (`extra.control_c.value`, `met: true`); coinciden con el diagnóstico de T-132 (0,9887 y
  0,9866) y con la fila de `b_y` estimado (0,9886 y 0,9865). Con la identidad por tramos, las cifras miden la
  continuidad de identidad del tracker dentro de cada tramo, no la discontinuidad de la GT.
- **Control (f), histórico: no se cumple, y no debe cumplirse.** IDF1 `[excl15]` global, nivel cero, `b_y` = 20: 0,3411
  F y 0,3444 M. La causa es la GT: IDsw de nivel cero por causa con la biyección global (F; M): cambio de lado GT
  a ≤ 2 s 8; 9. Hueco o ≠ 4 a ≤ 1 s 0; 18. Par a < 1,5 m 0; 0. Discontinuidad GT a ≤ 1 s 83; 123. Otro 3; 19. Con la
  identidad por tramos (`idsw_causes_tramos`) el IDsw de nivel cero es: F 0 (0 en todas las causas); M 6 (hueco o ≠ 4
  a ≤ 1 s 1, otro 5): la clase «discontinuidad de la GT» baja de 83 / 123 a 0 / 0 y el cambio de lado de 8 / 9 a 0 / 0.
- **Nuestro tracker frente a ByteTrack, por tramos** (IDF1 `[tramos]` con IC95 condicionales, semilla 132 de
  simdet; las 5 semillas están en [T-245](#causas-de-los-fp-y-variación-por-semilla-t-245): ByteTrack queda por encima
  en `cero` y el nuestro en `medio` y `fuerte`, sin cambios con la semilla): nivel `cero` F 0,989 [0,987; 0,990] frente a 0,996 [0,992; 0,998], M 0,985 [0,982; 0,987] frente a 0,989
  [0,973; 0,996] (en M los IC se solapan); nivel `medio` F 0,950 [0,945; 0,955] frente a 0,892 [0,871; 0,910], M 0,935
  [0,912; 0,950] frente a 0,846 [0,812; 0,876]; nivel `fuerte` F 0,598 [0,560; 0,631] frente a 0,486 [0,445; 0,522], M
  0,589 [0,552; 0,624] frente a 0,504 [0,460; 0,542]. El IDsw por tramos de ByteTrack sube de 3 (F) / 8 (M) en `cero`
  a 96 / 140 en `medio` y 839 / 928 en `fuerte` (nuestro tracker: 0 / 6, 3 / 8, 282 / 351). La MOTA de ByteTrack es
  mayor en los tres niveles (p. ej. `fuerte` F 0,786 frente a 0,628) y el HOTA es similar (`fuerte` F 0,405 frente a
  0,407): no se ha investigado la causa y no se lee como «mejor tracker». **No es un ranking:** detecciones simuladas
  sin apariencia, FP sin persistencia que ByteTrack previsiblemente filtra por confianza, IC condicionales y sin
  reetiquetado a P1–P4 de ByteTrack.
- **Falsos positivos dentro de pista (d).** La columna FP de la tabla incluye ya los simulados dentro de pista. En
  `fuerte` el FP de nuestro tracker es 5 741 (F) y 6 929 (M) y el de ByteTrack 4 167 y 5 423 (no nulo: ByteTrack
  tampoco filtra todos). En `cero` no hay FP simulados y el FP no es 0 (nuestro tracker 210 F / 273 M, ByteTrack 308 /
  446): son predicciones sin pareja a ≤ 0,5 m de la GT. En los 4 casos, todas salen de una detección cuyo apoyo está a
  > 0,5 m de su GT con 0 o 1 tobillos visibles
  ([T-245](#causas-de-los-fp-y-variación-por-semilla-t-245)). Nuestro tracker emite como mucho 4
  posiciones por fotograma, así que su FP está acotado por construcción y no se compara con el de ByteTrack.
- **IC95 que no contienen el punto.** 14 de 280 entradas con `ci_diag`; las 14 son el HOTA de ByteTrack: 12 en las
  variantes globales (IC degenerados por alineamiento global fijo) y 2 por tramos (F `fuerte`: 0,405 [0,394; 0,405]\*).
  Ninguna de nuestro tracker. **Esos IC no se citan como evidencia** (marcados con `*`). Los IC de HOTA de nuestro
  tracker están igualmente condicionados y sesgados al alza (mismo mecanismo): que contengan el punto no los valida.
- **Offset −1 entre homografía y pose:** la entrada de homografía con `image_id = k` lleva las anotaciones de la imagen
  de pose `k − 1`. Se une por id de anotación (`H · tobillos` = `location_m` a 4 mm).
- **Sesgo de posición** del tracker frente a la GT: mediana 0,26–0,27 m (tobillo elevado 8 cm, ADR-005, frente a la
  proyección al suelo); no se corrige. Con umbral de 0,5 m afecta a TP, MOTA, DetA y LocA (no está medido cuánto
  a cada una); el p95 en nivel `fuerte` (0,435–0,436 m) ya roza el umbral.
- **IC95 y fila (e).** Los IC de IDF1/HOTA son condicionales (biyección y alineamiento fijos, percentil BC): no
  incorporan la incertidumbre de la propia asociación. Fila (e), `b_y` estimado frente a 20: ΔIDF1 por tramos
  `[tramos]` −0,0000 (F) y −0,0001 (M), es decir, sin diferencia medible; los ΔIDF1 globales (−0,0169 F, −0,0367 M) son
  artefactos de la GT discontinua. Cambios de lado detectados por el tracker: F 0 → 0, M 4 → 4; los de la GT derivada, 8 en cada clip.
- **Manifiestos.** F se puntúa con `PT100-z17020011-MF@v1` y M con `PT100-z17020011-FM@v1` (cada clip como `test`).

### Causas de los FP y variación por semilla (T-245)

Diagnóstico aparte (`benchmarks/b02/t245.json`, no es un `padel-bench-result/v1` y no decide ningún orden de
trackers), medido el 2026-12-30 con el código de T-240 (`329271e`): **describe el tracker del 2026-12-10, no el de
hoy**. Se regenera con `scripts/research/pt100_b02_fp.py` (`tree`, `fp`, `seeds`, `report`); dos ejecuciones desde
árbol limpio dan los mismos bytes. Detalle en `docs/progress/T-245.md`.

**FP `[tramos]` a nivel cero por causa** (exclusiva, gana la primera por la izquierda; `b_y` = 20):

| Clip | Tracker | FP | ≠ 4 en la GT | a ≤ 15 f de un salto | origen ignorado | apoyo a > 0,5 m con 1 tobillo | ídem con 0 tobillos | resto |
|---|---|---|---|---|---|---|---|---|
| F | padel-tracker | 210 | 0 | 7 | 2 | 186 | 15 | 0 |
| F | trackers-ByteTrack | 308 | 0 | 61 | 2 | 211 | 34 | 0 |
| M | padel-tracker | 273 | 5 | 16 | 2 | 247 | 3 | 0 |
| M | trackers-ByteTrack | 446 | 9 | 43 | 2 | 316 | 76 | 0 |

**El 100 % de los FP de los 4 casos (210, 308, 273 y 446) tiene el apoyo de su detección de origen a > 0,5 m de la GT
con 0 o 1 tobillos visibles**; las columnas de la izquierda (≠ 4, salto, origen ignorado) se llevan algunos de ellos
sólo por la precedencia. Las poses con menos de dos tobillos visibles son el 0,26 % (F) y el 0,40 % (M). Las dos columnas de apoyo son un
desacuerdo entre `ground_position` y `location_m` con pocos tobillos: sin vídeo no se sabe cuál acierta.

**IDF1 `[tramos]` con 5 semillas de `simdet` (132–136)**; el IC95 es el de bloques de la semilla 132:

| Clip | Nivel | Tracker | Media | Mín. | Máx. | IC95 (semilla 132) | Semillas fuera |
|---|---|---|---|---|---|---|---|
| F | medio | padel-tracker | 0,949 | 0,942 | 0,955 | [0,945; 0,955] | 2 |
| F | medio | trackers-ByteTrack | 0,874 | 0,845 | 0,892 | [0,871; 0,910] | 2 |
| F | fuerte | padel-tracker | 0,621 | 0,598 | 0,647 | [0,560; 0,631] | 1 |
| F | fuerte | trackers-ByteTrack | 0,503 | 0,486 | 0,529 | [0,445; 0,522] | 1 |
| M | medio | padel-tracker | 0,938 | 0,931 | 0,945 | [0,912; 0,950] | 0 |
| M | medio | trackers-ByteTrack | 0,844 | 0,831 | 0,854 | [0,812; 0,876] | 0 |
| M | fuerte | padel-tracker | 0,605 | 0,588 | 0,619 | [0,552; 0,624] | 0 |
| M | fuerte | trackers-ByteTrack | 0,494 | 0,484 | 0,510 | [0,460; 0,542] | 0 |

El orden de los dos trackers por IDF1 `[tramos]` no cambia con ninguna semilla en ninguna de las 4 celdas: el nuestro
queda por encima en `medio` y `fuerte` (en `cero`, sin semillas que variar aquí, queda por encima ByteTrack).

### Tablas (`pt100_b02.py table`)

Posiciones fuera de `extent`: F 1 018 / 183 740 (0,0055), M 2 621 / 215 169 (0,0122) (= T-234). Las tablas por tramos
son la principal; las globales quedan como referencia (aviso de T-132). Se calculan con la zona ignorada (GT fuera de
`extent` o sin etiqueta). Cada fila de nuestro tracker con `b_y` distinto de 20 es la de (e).

**FinalF_1 — por tramos continuos `[tramos]`, todos los fotogramas** (IDF1, HOTA, MOTA en [0, 1]; IDsw y FP en cuenta; IC95 por bloques de 900 f)

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | FP | MOTA |
|---|---|---|---|---|---|---|---|
| cero | padel-tracker | 19.035 | 0,989 [0,987; 0,990] | 0,723 [0,720; 0,725] | 0 [0; 0] | 210 [160; 267] | 0,978 [0,974; 0,980] |
| cero | padel-tracker | 20 | 0,989 [0,987; 0,990] | 0,723 [0,720; 0,725] | 0 [0; 0] | 210 [160; 267] | 0,978 [0,975; 0,980] |
| cero | trackers-ByteTrack | 20 | 0,996 [0,992; 0,998] | 0,735 [0,733; 0,736] | 3 [0; 9] | 308 [222; 419] | 0,995 [0,994; 0,996] |
| medio | padel-tracker | 20 | 0,950 [0,945; 0,955] | 0,664 [0,658; 0,668] | 3 [0; 7] | 390 [331; 464] | 0,906 [0,896; 0,914] |
| medio | trackers-ByteTrack | 20 | 0,892 [0,871; 0,910] | 0,653 [0,643; 0,655] | 96 [77; 119] | 348 [265; 458] | 0,944 [0,941; 0,946] |
| fuerte | padel-tracker | 20 | 0,598 [0,560; 0,631] | 0,407 [0,393; 0,411] | 282 [250; 314] | 5741 [5505; 5982] | 0,628 [0,614; 0,643] |
| fuerte | trackers-ByteTrack | 20 | 0,486 [0,445; 0,522] | 0,405 [0,394; 0,405]* | 839 [791; 884] | 4167 [3941; 4387] | 0,786 [0,778; 0,795] |

**FinalF_1 — por tramos continuos `[tramos,excl15]`, excluyendo ±15 f de cada fotograma ambiguo o con ≠ 4** (IDF1, HOTA, MOTA en [0, 1]; IDsw y FP en cuenta; IC95 por bloques de 900 f)

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | FP | MOTA |
|---|---|---|---|---|---|---|---|
| cero | padel-tracker | 19.035 | 0,989 [0,987; 0,990] | 0,723 [0,720; 0,725] | 0 [0; 0] | 206 [157; 265] | 0,977 [0,974; 0,980] |
| cero | padel-tracker | 20 | 0,989 [0,987; 0,990] | 0,723 [0,720; 0,725] | 0 [0; 0] | 206 [157; 265] | 0,978 [0,974; 0,980] |
| cero | trackers-ByteTrack | 20 | 0,996 [0,992; 0,998] | 0,735 [0,733; 0,737] | 3 [0; 9] | 303 [217; 416] | 0,995 [0,994; 0,996] |
| medio | padel-tracker | 20 | 0,950 [0,945; 0,955] | 0,664 [0,658; 0,669] | 3 [0; 7] | 382 [324; 455] | 0,906 [0,896; 0,914] |
| medio | trackers-ByteTrack | 20 | 0,892 [0,873; 0,910] | 0,653 [0,643; 0,655] | 94 [76; 116] | 341 [259; 450] | 0,944 [0,941; 0,947] |
| fuerte | padel-tracker | 20 | 0,598 [0,559; 0,631] | 0,408 [0,393; 0,412] | 282 [251; 314] | 5635 [5406; 5861] | 0,629 [0,614; 0,643] |
| fuerte | trackers-ByteTrack | 20 | 0,486 [0,447; 0,524] | 0,405 [0,394; 0,404]* | 832 [785; 876] | 4096 [3874; 4313] | 0,786 [0,778; 0,795] |

**FinalM_1 — por tramos continuos `[tramos]`, todos los fotogramas** (IDF1, HOTA, MOTA en [0, 1]; IDsw y FP en cuenta; IC95 por bloques de 900 f)

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | FP | MOTA |
|---|---|---|---|---|---|---|---|
| cero | padel-tracker | 19.45 | 0,985 [0,982; 0,987] | 0,719 [0,715; 0,722] | 6 [1; 14] | 273 [224; 321] | 0,971 [0,966; 0,975] |
| cero | padel-tracker | 20 | 0,985 [0,982; 0,987] | 0,719 [0,715; 0,722] | 6 [1; 14] | 273 [224; 321] | 0,971 [0,966; 0,975] |
| cero | trackers-ByteTrack | 20 | 0,989 [0,973; 0,996] | 0,732 [0,724; 0,736] | 8 [2; 19] | 446 [370; 529] | 0,994 [0,993; 0,995] |
| medio | padel-tracker | 20 | 0,935 [0,912; 0,950] | 0,657 [0,647; 0,662] | 8 [2; 17] | 511 [449; 578] | 0,905 [0,897; 0,913] |
| medio | trackers-ByteTrack | 20 | 0,846 [0,812; 0,876] | 0,631 [0,612; 0,639] | 140 [119; 159] | 513 [442; 596] | 0,944 [0,941; 0,947] |
| fuerte | padel-tracker | 20 | 0,589 [0,552; 0,624] | 0,400 [0,385; 0,403] | 351 [315; 390] | 6929 [6670; 7207] | 0,624 [0,610; 0,638] |
| fuerte | trackers-ByteTrack | 20 | 0,504 [0,460; 0,542] | 0,416 [0,395; 0,419] | 928 [877; 983] | 5423 [5154; 5721] | 0,788 [0,781; 0,796] |

**FinalM_1 — por tramos continuos `[tramos,excl15]`, excluyendo ±15 f de cada fotograma ambiguo o con ≠ 4** (IDF1, HOTA, MOTA en [0, 1]; IDsw y FP en cuenta; IC95 por bloques de 900 f)

| Nivel | Tracker | `b_y` | IDF1 | HOTA | IDsw | FP | MOTA |
|---|---|---|---|---|---|---|---|
| cero | padel-tracker | 19.45 | 0,986 [0,984; 0,989] | 0,721 [0,717; 0,724] | 6 [1; 14] | 251 [206; 300] | 0,974 [0,969; 0,978] |
| cero | padel-tracker | 20 | 0,987 [0,984; 0,989] | 0,721 [0,717; 0,724] | 6 [1; 14] | 251 [206; 300] | 0,974 [0,970; 0,978] |
| cero | trackers-ByteTrack | 20 | 0,991 [0,976; 0,997] | 0,733 [0,726; 0,737] | 8 [2; 19] | 406 [337; 493] | 0,995 [0,994; 0,995] |
| medio | padel-tracker | 20 | 0,936 [0,911; 0,951] | 0,658 [0,648; 0,664] | 8 [2; 17] | 465 [410; 532] | 0,908 [0,899; 0,916] |
| medio | trackers-ByteTrack | 20 | 0,848 [0,816; 0,877] | 0,632 [0,613; 0,640] | 134 [113; 153] | 469 [402; 553] | 0,945 [0,941; 0,948] |
| fuerte | padel-tracker | 20 | 0,596 [0,557; 0,630] | 0,402 [0,387; 0,406] | 337 [302; 375] | 6580 [6327; 6876] | 0,624 [0,611; 0,639] |
| fuerte | trackers-ByteTrack | 20 | 0,508 [0,464; 0,546] | 0,417 [0,397; 0,421] | 895 [844; 949] | 5121 [4855; 5412] | 0,788 [0,780; 0,796] |

**Referencia, biyección global (T-132)** — IDF1 e IDsw con una sola biyección para todo el clip. **No miden calidad de
tracking** (la GT es discontinua): se conservan para trazabilidad con T-132. HOTA, FP y MOTA globales están en los JSON
(`track_*` sin sufijo y `[excl15]`).

| Clip | Nivel | Tracker | `b_y` | IDF1 todos | IDsw todos | IDF1 `[excl15]` | IDsw `[excl15]` |
|---|---|---|---|---|---|---|---|
| FinalF_1 | cero | padel-tracker | 19.035 | 0,324 [0,263; 0,391] | 96 [72; 123] | 0,324 [0,264; 0,391] | 96 [72; 123] |
| FinalF_1 | cero | padel-tracker | 20 | 0,340 [0,271; 0,415] | 94 [70; 120] | 0,341 [0,271; 0,417] | 94 [70; 120] |
| FinalF_1 | cero | trackers-ByteTrack | 20 | 0,050 [0,016; 0,100] | 272 [236; 312] | 0,051 [0,016; 0,101] | 272 [236; 312] |
| FinalF_1 | medio | padel-tracker | 20 | 0,364 [0,300; 0,437] | 104 [80; 132] | 0,366 [0,302; 0,439] | 104 [80; 132] |
| FinalF_1 | medio | trackers-ByteTrack | 20 | 0,044 [0,013; 0,091] | 363 [320; 411] | 0,044 [0,013; 0,091] | 361 [318; 409] |
| FinalF_1 | fuerte | padel-tracker | 20 | 0,233 [0,194; 0,279] | 435 [394; 473] | 0,232 [0,194; 0,277] | 435 [395; 473] |
| FinalF_1 | fuerte | trackers-ByteTrack | 20 | 0,019 [0,008; 0,035] | 1108 [1052; 1162] | 0,019 [0,008; 0,035] | 1101 [1043; 1155] |
| FinalM_1 | cero | padel-tracker | 19.45 | 0,306 [0,249; 0,369] | 173 [139; 210] | 0,308 [0,250; 0,371] | 173 [139; 210] |
| FinalM_1 | cero | padel-tracker | 20 | 0,344 [0,285; 0,407] | 169 [135; 204] | 0,344 [0,285; 0,406] | 169 [135; 204] |
| FinalM_1 | cero | trackers-ByteTrack | 20 | 0,080 [0,027; 0,154] | 345 [289; 406] | 0,080 [0,026; 0,153] | 345 [288; 406] |
| FinalM_1 | medio | padel-tracker | 20 | 0,296 [0,234; 0,364] | 171 [140; 204] | 0,295 [0,232; 0,363] | 170 [138; 203] |
| FinalM_1 | medio | trackers-ByteTrack | 20 | 0,051 [0,022; 0,092] | 477 [421; 540] | 0,050 [0,021; 0,091] | 472 [415; 533] |
| FinalM_1 | fuerte | padel-tracker | 20 | 0,237 [0,204; 0,268] | 562 [513; 606] | 0,234 [0,202; 0,267] | 551 [505; 594] |
| FinalM_1 | fuerte | trackers-ByteTrack | 20 | 0,017 [0,007; 0,033] | 1272 [1195; 1353] | 0,018 [0,007; 0,034] | 1239 [1168; 1316] |

**Identidad GT derivada por clip** (método de imagen; acuerdo = IDF1 frente al enlace métrico)

| Clip | Fotogramas | ≠ 4 jug. | Ambiguos < 1 m | Excluidos (±15 f) | Cortes iou / margen / hueco / salto | Fuera de ventanas | Sin etiqueta | Discontinuidades GT (> 1,5 m/f): total (consecutivas / a través de huecos) | Tramos: n (mín. / mediana / < 30 f) | Semilla | Acuerdo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FinalF_1 | 45934 | 27 | 37 | 743 | 83 / 78 / 26 / 77 | 233 (82 / 75 / 0 / 76) | 17 | 77 (77 / 0) | 78 (107 / 474.5 / 0) | 0 | 0,3602 |
| FinalM_1 | 53953 | 445 | 242 | 2721 | 123 / 94 / 380 / 98 | 232 (90 / 69 / 0 / 73) | 4 | 98 (98 / 0) | 99 (1 / 402.0 / 3) | 0 | 0,3783 |

Los 445 de M incluyen los 65 índices sin imagen (66 fotogramas sin jugadores en total).

**Posiciones fuera de `extent`** (zona ignorada) y hechos del clip

| Clip | Posiciones GT | Fuera de `extent` | Fracción | Fotogramas de vídeo | Imágenes JSON pose | Imágenes JSON homografía |
|---|---|---|---|---|---|---|
| FinalF_1 | 183740 | 1018 | 0,0055 | 45934 | 45934 | 45933 |
| FinalM_1 | 215169 | 2621 | 0,0122 | 53953 | 53888 | 53887 |

**Nuestro tracker: diagnóstico** (cámara recuperada, detecciones con punto de apoyo `None`, error de posición frente a la GT emparejada, cambios de lado detectados)

| Clip | Nivel | `b_y` | Cámara | `None` / detecciones | Error mediana / p95 (m) | Cambios de lado tracker | Cambios de lado GT |
|---|---|---|---|---|---|---|---|
| FinalF_1 | cero | 19.035 | True | 0 / 183740 | 0,264 / 0,358 | 0 | 8 |
| FinalF_1 | cero | 20 | True | 0 / 183740 | 0,263 / 0,358 | 0 | 8 |
| FinalF_1 | medio | 20 | True | 0 / 183623 | 0,272 / 0,389 | 2 | 8 |
| FinalF_1 | fuerte | 20 | True | 0 / 200011 | 0,264 / 0,436 | 38 | 8 |
| FinalM_1 | cero | 19.45 | True | 0 / 215169 | 0,270 / 0,358 | 4 | 8 |
| FinalM_1 | cero | 20 | True | 0 / 215169 | 0,270 / 0,358 | 4 | 8 |
| FinalM_1 | medio | 20 | True | 0 / 215712 | 0,272 / 0,387 | 4 | 8 |
| FinalM_1 | fuerte | 20 | True | 0 / 235998 | 0,263 / 0,435 | 50 | 8 |

**Control (f), histórico (T-132), y origen (e)** (biyección global: no se cumple y no mide el tracker)

| Clip | IDF1 [excl15] `b_y` = 20 | IDF1 [excl15] `b_y` estimado | ΔIDF1 (todos) | ΔIDF1 [excl15] | IDF1 [excl15] por tramos (diagnóstico) | IDsw (nivel cero) por causa |
|---|---|---|---|---|---|---|
| FinalF_1 | 0,3411 | 0,3242 (`b_y` = 19.035) | -0,0156 | -0,0169 | 0,9887 (78 tramos) | cambio_de_lado_gt_2s: 8, hueco_o_no4_1s: 0, par_lt_1.5m: 0, discontinuidad_gt_1s: 83, otro: 3 |
| FinalM_1 | 0,3444 | 0,3077 (`b_y` = 19.45) | -0,0377 | -0,0367 | 0,9866 (99 tramos) | cambio_de_lado_gt_2s: 9, hueco_o_no4_1s: 18, par_lt_1.5m: 0, discontinuidad_gt_1s: 123, otro: 19 |

**Control (c) y origen (e)** (T-240: IDF1 por tramos `[tramos,excl15]`, umbral 0,95, sólo nivel cero con `b_y` = 20 y nuestro tracker; ΔIDF1 por tramos con el `b_y` estimado)

| Clip | Control (c): IDF1 `[tramos,excl15]` | Umbral | Cumplido | IDF1 `[tramos,excl15]` `b_y` estimado | ΔIDF1 `[tramos]` | ΔIDF1 `[tramos,excl15]` | IDsw nivel cero por causa (por tramos) |
|---|---|---|---|---|---|---|---|
| FinalF_1 | 0,9887 | 0,95 | sí | 0,9886 (`b_y` = 19.035) | -0,0000 | -0,0000 | cambio_de_lado_gt_2s: 0, hueco_o_no4_1s: 0, par_lt_1.5m: 0, discontinuidad_gt_1s: 0, otro: 0 |
| FinalM_1 | 0,9866 | 0,95 | sí | 0,9865 (`b_y` = 19.45) | -0,0001 | -0,0001 | cambio_de_lado_gt_2s: 0, hueco_o_no4_1s: 1, par_lt_1.5m: 0, discontinuidad_gt_1s: 0, otro: 5 |

**Falsos positivos simulados por tipo** (`extra.simdet.fp_counts`: fuera de pista / reflejo / dentro de pista)

| Clip | Nivel | Fuera | Reflejo | Dentro |
|---|---|---|---|---|
| FinalF_1 | cero | 0 | 0 | 0 |
| FinalF_1 | medio | 2280 | 2321 | 4530 |
| FinalF_1 | fuerte | 11395 | 11452 | 22945 |
| FinalM_1 | cero | 0 | 0 | 0 |
| FinalM_1 | medio | 2738 | 2742 | 5498 |
| FinalM_1 | fuerte | 13280 | 13474 | 27170 |

### Procedencia y reproducción

Los 14 JSON se generaron con el árbol limpio (`git.dirty: false`) y ByteTrack del venv aislado. Un `score` completo
(14 filas, 2000 remuestreos por variante) tarda unos 10 min en un equipo con otro `score` en paralelo. Para reproducir
desde cero (una orden cada vez, desde la raíz del repo; `trackers` sólo va en ese venv, nunca en el `.venv` del
proyecto):

```
.venv/bin/python scripts/research/pt100_fetch.py
.venv/bin/python scripts/research/pt100_b02.py prepare
python3.13 -m venv datasets/venvs/trackers-2.7.1
datasets/venvs/trackers-2.7.1/bin/pip install trackers==2.7.1
datasets/venvs/trackers-2.7.1/bin/pip freeze
.venv/bin/python scripts/research/pt100_b02.py detections
.venv/bin/python scripts/research/pt100_b02.py bytetrack --venv datasets/venvs/trackers-2.7.1
.venv/bin/python scripts/research/pt100_b02.py score --out <dir fuera de benchmarks/results>
.venv/bin/python scripts/research/pt100_b02.py table
```

`python3.13` es el intérprete con el que se creó el venv actual (cualquier Python ≥ 3.10 vale); `pip install` va sin
extras y sin el paquete del proyecto; `pip freeze` da las 31 distribuciones cuyo SHA-256 es `model.pip_freeze_sha256`.
`pt100_fetch.py` descarga y verifica `labels.zip` (necesita red; sin red la tarea queda `[~]` con `#data`).

`score` no sobrescribe (añade `-2`) y un árbol con JSON sin commit es `dirty`: para regenerar, se retiran los JSON
versionados en un commit y se genera con el árbol limpio a un directorio fuera de `benchmarks/results`; se copia después.
Determinismo comprobado: dos `score` completos dan los 14 JSON idénticos byte a byte (SHA-256 en
`docs/progress/T-240.md`).

## B-03 pelota sobre PadelTracker100, vuelta FM (T-289, 2026-12-23): parcial, sin ganador

**Lectura obligada de la tabla.** Las diez filas son `incomplete` (manifiesto sin control pHash y pesos no comprobados frente
a su ficha): el protocolo (§6) no permite decidir con ellas. Sólo semilla 0; **no hay ganador** y nada de esto elige detector.
Un solo partido de test, de retransmisión, no de nuestra cámara. La verdad de terreno es semiautomática (ruido de ≈ 2 px,
estimado, no medido; sesgo a favor de YOLO). La nota es la del rango etiquetado (`labeled-range/v1`, regla fijada después de
ver la primera nota de test); la del clip entero es más baja y está en el informe. Sin semilla 1 (SC-GPU2 no pasa), sin
PadelVic (sin GT de pelota, T-291) y sin filas MF. Informe completo (umbrales estricto y laxo, con y sin pelota, FP/1000,
clip entero, latencia y VRAM): `docs/progress/T-289.md`.

### Nota principal: rango etiquetado, umbral f1opt (`ball_f1@8px` principal, `@4px` secundaria)

| modelo | semilla | selección | estado | umbral | P@8 | R@8 | F1@8 | IC95 F1@8 | P@4 | R@4 | F1@4 | IC95 F1@4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wasb@288x512 | 0 | raw | incomplete | 0.4700 | 0.9350 | 0.8309 | 0.8799 | 0.8650–0.8953 | 0.8418 | 0.7480 | 0.7921 | 0.7737–0.8115 |
| wasb@288x512 | 0 | tracker | incomplete | 0.4100 | 0.9465 | 0.7932 | 0.8631 | 0.8479–0.8793 | 0.8528 | 0.7147 | 0.7777 | 0.7582–0.7981 |
| tracknetv2@288x512 | 0 | raw | incomplete | 0.5300 | 0.9404 | 0.8156 | 0.8736 | 0.8592–0.8889 | 0.8407 | 0.7291 | 0.7810 | 0.7616–0.8015 |
| tracknetv2@288x512 | 0 | tracker | incomplete | 0.5000 | 0.9491 | 0.7733 | 0.8522 | 0.8359–0.8696 | 0.8523 | 0.6944 | 0.7653 | 0.7440–0.7877 |
| yolo11s@1280 | 0 | raw | incomplete | 0.1800 | 0.7611 | 0.7977 | 0.7790 | 0.7513–0.8047 | 0.7427 | 0.7783 | 0.7601 | 0.7321–0.7862 |
| yolo11s@1280 | 0 | tracker | incomplete | 0.2800 | 0.6917 | 0.6104 | 0.6485 | 0.5427–0.7404 | 0.6744 | 0.5950 | 0.6322 | 0.5290–0.7225 |
| tracknetv2bg@288x512 | 0 | raw | incomplete | 0.5000 | 0.9393 | 0.8407 | 0.8873 | 0.8705–0.9040 | 0.8364 | 0.7486 | 0.7901 | 0.7690–0.8122 |
| tracknetv2bg@288x512 | 0 | tracker | incomplete | 0.5100 | 0.9541 | 0.7936 | 0.8665 | 0.8478–0.8854 | 0.8545 | 0.7108 | 0.7761 | 0.7524–0.8005 |
| wasb@576x1024 | 0 | raw | incomplete | 0.5100 | 0.9494 | 0.8429 | 0.8930 | 0.8794–0.9066 | 0.8446 | 0.7498 | 0.7944 | 0.7751–0.8143 |
| wasb@576x1024 | 0 | tracker | incomplete | 0.5300 | 0.9634 | 0.7938 | 0.8704 | 0.8559–0.8858 | 0.8636 | 0.7116 | 0.7803 | 0.7594–0.8019 |

- Fila de `yolo11s@1280`: repetición de T-286, sin EMA.
- `wasb@576x1024`: «RTX 4090 con tope de 26 h, ampliado de 12 h por decisión del usuario». Los demás, RTX 3080 y tope de 12 h
  (en los JSON sólo consta el de `yolo11s@1280`; los otros tres no lo registran).
- Los IC95 de F1@8 de los dos primeros (`wasb@576x1024` y `tracknetv2bg@288x512`, `raw`) se solapan: 0,57 puntos de
  diferencia no es una mejora demostrada. También se solapan con el IC95 del primero (0,8794–0,9066) los de `wasb@288x512`
  (0,8650–0,8953) y `tracknetv2@288x512` (0,8592–0,8889); el único que no se solapa es el de `yolo11s@1280` (0,7513–0,8047).
  Que dos IC95 se solapen no demuestra que los modelos sean iguales.
- IC95: bootstrap por bloques de 900 fotogramas contiguos (30 s a 30 fps). No es por fotograma, ni por rally como pide
  `BENCHMARK_PROTOCOL.md`, porque PT100 no marca rallies (ADR-021 y diseño de T-140).
- Los pesos son `research_only`.
- **Reanudaciones:** `wasb@288x512` y `wasb@576x1024` (éste, deducido de su duración) se entrenaron con reanudaciones; de
  los dos TrackNetV2 no consta. Que en GPU equivalgan a un entrenamiento seguido no está acreditado (SC-GPU4, diario de
  T-289).

### Ficheros

| fichero | SHA-256 |
|---|---|
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-288x512-raw_mac.json` | 1d97304997e9c59bfe25a2b72dbee81d779249621c36305c47644245138c289e |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-288x512-tracker_mac.json` | d9ff125fb42769496ef152c49fb7fcba42b76aeed0145abc90b01893875dae2a |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2-288x512-raw_mac.json` | 7712d9e311bcb002d2613256d34c92201822a2c33f4253ef7123f1df68db9d0c |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2-288x512-tracker_mac.json` | 13d1205b1f0e09df6189c631661e25b6442923b967c14fbc2853376587072dc5 |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_yolo11s-1280-raw_mac.json` | 44cb2afb1249d5bba86ddb518f238cad27d2aa5169fea45d3dde174adcbdfcc8 |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_yolo11s-1280-tracker_mac.json` | 60a745811dec8f79e7a2edc5156dded2d046db18bedc68a6c95945e1b8a3f9ce |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2bg-288x512-raw_mac.json` | 3c23af34ef6211511ff038412d5a42a9e2ec3af66cf25807d7a5bc20fce75d0d |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_tracknetv2bg-288x512-tracker_mac.json` | d5efb98012e1167a16b1f3ae7a189568ce11960a51ba5c5d1a2806f69a942c98 |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-576x1024-raw_mac.json` | 5cf07ea0223b034ce5d8d4899f92470d1d17f86924e24a6cf7c11b131637eaaf |
| `benchmarks/results/2026-12-23_B-03-PT100-M-FM_wasb-576x1024-tracker_mac.json` | e498b73b6d1f6c2e80ce3096c4b0e2e52deca89f25f31c5f46c5e00c9bd1cdd7 |

## Primeros benchmarks a ejecutar (orden)

1. **B-02 tracking** sobre las posiciones GT de PT100. Barato: CPU, sin entrenar. Valida nuestro tracker frente a
   ByteTrack y `trackers` usando detecciones simuladas a partir de la GT con ruido realista.
   *Hecho (T-132 y T-240): nuestro tracker y trackers-ByteTrack con identidad por tramos continuos; control (c) cumplido; ver la sección anterior.*
2. **B-01 detección de jugadores** en `PV-main`. Inferencia con pesos COCO oficiales en la 3080, sin entrenar.
3. **B-04 runtime** con un clip fijo de 60 s: PyTorch FP32/FP16 frente a ONNX frente a TensorRT FP16.
4. **B-03 pelota.** Requiere entrenamiento: va después de tener la cola GPU y los manifiestos.
   *Parcial (T-289): cinco candidatos entrenados y puntuados en PT100 FM con semilla 0; sin semilla 1, PadelVic ni ganador; ver la sección anterior.*
