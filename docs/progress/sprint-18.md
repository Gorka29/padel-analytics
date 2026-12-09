# Sprint 18 — cierre

## 2026-12-09 — Cierre (PO)

- **Fechas:** 2026-12-09 → 2026-12-16. Se cierra el 2026-12-09, antes de tiempo, porque no le queda ninguna tarea
  abierta: T-234 está `[x]` en `main` (PR #87, merge 1110ca0).
- **Objetivo:** que PadelTracker100 se pueda usar como referencia. Había que fijar la convención de `location_m` (con
  ≥ 95 % de las posiciones de jugador dentro de [0,10]×[0,20] m por clip), medir la cobertura de la homografía y
  reconciliar los conteos con el paper, para desbloquear T-132 y T-039.
  **Cumplido, con una incertidumbre declarada:** el sentido y la escala de los ejes quedan fijados. El origen en `y`
  no es canónico y tiene una incertidumbre de hasta ~1 m. T-132 queda desbloqueada y T-039 no (ver abajo).
- **Hecho:**
  - **T-234** `[x]` (PR #87). Usa `scripts/research/pt100_fetch.py` y `pt100_audit.py`, con los tests SC1–SC13 sobre
    `padel.sim`. Las cifras son de `docs/progress/T-234.md` (datos reales de Zenodo 17020011; el SHA-256 de
    `labels.zip` coincide con `datasets.json`; dos ejecuciones dan la salida con SHA-256 `5a2d60d4…5f00`):

    | Criterio | FinalF_1 | FinalM_1 | Umbral | Cumple |
    |---|---|---|---|---|
    | (a) `H` imagen → `location_m`; `A` | `[[1,0],[0,−1]]`, acuerdo 100 % | igual, 100 % | — | sí |
    | (a) `b_x` / `b_y` estimado | 0 / 19,04 m (no canónico) | 0 / 19,45 m (no canónico) | — | declarado [D] |
    | (a) dentro de [0,10]×[0,20] con `b_y` estimado | 99,08 % | 99,17 % | ≥ 95 % | sí |
    | (a) dentro con `b_y = 20` | 99,45 % | 98,78 % | ≥ 95 % | sí |
    | (b) fuera de `extent` | 0,55 % (1 018) | 1,22 % (2 621) | se informa | sí |
    | `H(location_px_raw)` frente a `location_m` | mediana 0,004 m, p95 0,006 m | ídem | — | — |
    | Tobillos COCO frente a `location_m` | mediana 0,040 m, p95 0,177 m | 0,041 m, 0,197 m | — | — |
    | (c) pelota: cifra del paper = fotogramas con pelota | 37 904 (37 905 cajas) | 19 320 (19 386 cajas) | causa | sí |
    | (c) fotogramas | 45 934, sin huecos | 53 888 de 53 953: 65 huecos sin jugadores | causa | sí |
    | (d) instantes de corte del vídeo | no están | no están | causa | «no reproducible» |
    | (e) 14653706 frente a 17020011 | distintas en contenido, las dos `cc-by-4.0` | | | sí |

    Hallazgos que corrigen el inventario: la `H` es **una sola por clip** (no una por fotograma), y cada `image_id`
    aparece dos veces en la homografía.
- **No hecho y por qué:**
  - **El origen en `y`** no se puede cerrar sin vídeo: la red que deducen las posiciones está a 0,5–1 m de los 10 m
    esperados, y `extent` apunta a `b_y = 20`. Quien use PT100 tiene que dar las cifras con los dos valores.
  - **La alineación etiqueta ↔ vídeo** (d) no se puede reproducir sin los instantes de corte. Afecta a T-235, que ya
    era `#human #data`.
- **¿Quedan desbloqueadas T-132 y T-039?**
  - **T-132, sí.** Sólo necesita etiquetas, y `pt100_fetch.py` las descarga y las verifica sin intervención. El PO le
    quita `#data` (la puso el PO el 2026-11-30 porque faltaba el dato). Al revisar los datos, el PO comprobó que
    **PT100 no trae identidad de jugador**: las claves de `location_m` son ids de anotación únicos (183 744 distintas en
    F) y la pose sólo tiene la categoría `person`. El criterio de T-132 se ha reescrito con una identidad GT derivada
    y declarada, detecciones simuladas a 3 niveles, la sensibilidad a `b_y` y un control (IDF1 ≥ 0,95 con
    perturbación cero).
  - **T-039, no.** Sigue con `#data`. La parte de PT100 queda resuelta, pero el ajuste con IC95 necesita el mocap de
    PadelVic, que no está descargado ni verificado. La parte de PT100 sola es circular, como ya decía la precisión
    del 2026-12-08.
  - **T-009** sigue esperando a T-132. Su «mejora de IDF1 en B-02» necesita fotogramas, y el B-02 de T-132 no los
    tiene: está anotado en la tarea.
- **CI:** `main` en verde en 1110ca0.
- **Lecciones:**
  - Antes de dar por medible un benchmark de tracking, hay que mirar si la GT trae identidad. Se descubrió al cerrar
    el sprint y no al planificar T-234, que tenía el esquema delante.
  - Una tarea de una sola pieza llenó el sprint en un día. Mientras las tareas que salen de T-229 y T-232 no tengan
    casilla, el sprint depende de lo poco que no lleva etiquetas.

## Sprint 19 — plan

- **Fechas:** 2026-12-09 → 2026-12-16.
- **Objetivo:** el primer benchmark de tracking con datos reales (B-02). Compara nuestro tracker con
  trackers-ByteTrack sobre las posiciones GT de PT100, con el manifiesto congelado, la identidad GT derivada y
  declarada, detecciones simuladas a 3 niveles e IDF1/HOTA/IDsw con IC95 dentro de `extent`. En CPU y sin vídeo.
- **Tareas:** 1. **T-132.** Es la única elegible después de quitarle `#data`. El resto del backlog:
  - **T-009:** depende de T-132.
  - **T-047:** depende de T-100 (`[~]`, `#human`).
  - **T-216 y T-224** (`[~]`): esperan vídeo real (T-120).
  - **T-229** (`[~]`): espera a T-236.
  - **T-233 y T-236 a T-239:** no tienen casilla porque les falta la clave de Jira (`test_real_map_matches_roadmap`).
  - **Todo lo demás** lleva `#human`, `#hold`, `#gpu` o `#data` de verdad.

  **Tareas nuevas:** no se crean. Una tarea nueva tampoco podría llevar casilla sin su clave de Jira, y el trabajo que
  falta ya está escrito en las cinco de arriba. No se ha permitido ninguna etiqueta con `--allow`.
- **Criterio:** el de la precisión del cierre del sprint 18 en T-132, apartados (a) a (f). Toca `benchmarks/` y un venv
  aislado con `trackers==2.7.1`, así que pasa por `license-auditor` y `benchmark-analyst`. Si no hay red, `[~]` con
  `#data`.
- **En cuanto tengan clave de Jira**, el PO las mete en este sprint en un groom, en el orden del sprint 18: T-239, T-236,
  T-238, T-237 y T-233. T-236 y T-237 van en serie (tocan `ball_events.py`). T-238 y T-239 van en otro carril (`gpuq`).
  T-132 no toca ninguno de esos ficheros.

## Para el usuario

- **Claves de Jira para T-233, T-236, T-237, T-238 y T-239** (`/sync-jira` o a mano, y luego en
  `docs/harness/jira_map.json`). Sigue siendo lo que más trabajo autónomo desbloquea: sin ellas, el sprint 19 tiene
  una sola tarea.
- **PadelVic:** descargar el mocap Xsens (BVH) o autorizar que lo descargue el equipo. Desbloquea T-039.
- Siguen abiertas las acciones de los sprints 16 y 17:
  - descongelar `#hold` o permitirlo con `--allow hold`;
  - T-227 y las evidencias de T-162;
  - grabar partidos (T-204 y T-120);
  - confirmar que SCRUM-123 es T-231.
