# Sprint 23 — cierre

Diario del sprint 23 (2026-12-11 → 2026-12-18). El cierre se añade al final, en su propia sección.

## 2026-12-11 — decisiones del usuario

- **Tolerancia de T-247 aceptada.** El usuario acepta la tolerancia que el PO propuso en `docs/progress/sprint-22.md`
  («Para el usuario»): en el criterio (b) de T-247, la media de `origen` de una celda puede subir frente a `main` como
  mucho 0,25 casos (2 de 160), siempre que la regla (b2) siga en «merece la pena» en 20–59 y en 60–99. La media de
  casos con error no sube en ninguna celda. No se pidió la regla estricta. El criterio de `docs/ROADMAP.md` dice ahora
  «propuesta por el PO y aceptada por el usuario (2026-12-11)» (PR #117). Las cifras no cambian.
- El TL y el revisor adversarial de T-247 diseñan y revisan contra esta tolerancia. Endurecerla o quitarla es una
  decisión del usuario, no del PO ni del TL.

## 2026-12-12 — Cierre (PO)

- **Fechas:** 2026-12-11 → 2026-12-18. Se cierra el 2026-12-12, antes de tiempo, porque sus tres tareas están en `main`:
  - T-247 `[x]`, por el PR #120 (merge 08aeade);
  - T-249 `[x]`, por el PR #119 (merge 7c54798);
  - T-248 `[x]`, por el PR #122 (merge 68b43db).

  `main` está en 68b43db y en verde. No queda ningún PR abierto.
- **Objetivo:** acercar el encendido de la apariencia. **Cumplido** en lo que se pidió: el modo de fallo que más
  pesaba (los casos con error en `coinciden`) está corregido y confirmado en dos reservas, la pareja vuelve a aprender
  cuando el compañero no vuelve, y el cambio de lado con el de detrás ocluido se detecta a tiempo. La apariencia sigue
  apagada por defecto, como se pedía: encenderla no era objetivo de este sprint.
- **Hecho** (cifras de `docs/progress/T-247.md`, `T-249.md`, `T-248.md` y de la pasada de QA del PR #120):
  - **T-247** `[x]` (PR #120), neutralidad entre compañeros parados juntos (`appearance_mate_neutral_m` = 0,5 m con la
    regla de dos detecciones admisibles solapadas).
    - Casos con error en `coinciden` 0 px, con apariencia frente a la geometría: 0–19 de 19,125 a **3,000** (geometría
      3); 20–59 **6,75** frente a 8; 60–99 **8,625** frente a 9. A 1 y 2 px, igual que la geometría (20 / 40 / 40).
    - Ninguna de las 12 celdas sube `origen` ni casos con error en ningún rango: la tolerancia de 0,25 que aceptó el
      usuario **no se ha usado**. `origen` en `coinciden` 0 px baja de 0,375 / 2,500 / 1,500 a 0,000 / 0,000 / 0,250
      (0–19 / 20–59 / 60–99).
    - Regla (b2): «merece la pena» en 20–59 y en 60–99 (en 60–99 `main` decía «no merece la pena»). Con T-247 en `main`
      también da «merece la pena» en 0–19, por primera vez (`docs/progress/T-249.md`).
    - F13 invertido (apariencia ≤ geometría = 2 en las semillas 0–7).
  - **T-249** `[x]` (PR #119), tope del episodio cuando el compañero no vuelve (`swap_lost_learn_s` = 4,5 s y copia de
    los prototipos al abrir el episodio).
    - La pareja vuelve a aprender a **4,533–4,633 s** de la última detección del compañero en las 20 semillas y con
      peso 0 y 2 (criterio ≤ 5 s). Antes no volvía a aprender nunca.
    - H1 no vuelve: `origin` con ausencias de 6 y 10 s idéntico a `main` en las 80 ejecuciones; F1 (3,5 y 4 s) en verde.
    - (SE): `diff` vacío en 0–19 y 20–59, con y sin apariencia.
    - Hallazgo de la revisión (M1): con el tope, `_weight_eff` cae a 0 en las semillas 6 y 7 y la apariencia queda
      apagada para todo el tracker mientras el compañero no vuelva. No se corrige ahí: es T-254.
  - **T-248** `[x]` (PR #122), ventana para ocluidos fuera de las líneas con exclusión de las personas libres (opción
    O1 del groom del 2026-12-12).
    - Retraso del cambio de lado de T1 en `_f3b_scenario()`, semillas 0–2: de 1,23–1,37 s a **0,133 s**; en 3–9, ≤ 0,2
      s (en `main` las semillas 4 y 5 no lo detectaban). T2: ≤ 0,2 s en las 10 semillas.
    - Detecciones de un rival tomadas como propias (`_rival_origin`): de 734 fotogramas (semillas 4 y 5) a 0 y 1.
    - `origen` entre compañeros con geometría: 0–2 de 800 a 813 (tope del retroceso aceptado: 830); 3–9 de 5612 a 3954.
    - (SE) re-medido sobre el código mergeado (con T-247 y T-249): `diff` vacío en 0–19 y 20–59 con apariencia y en
      0–19 con geometría.
- **No hecho y por qué:** ninguna tarea del sprint queda abierta. Lo que se sacó por el camino:
  - El (b) original de T-248 (`origen` entre compañeros en F3b ≤ 80) no cabía en un cambio acotado: los 800 fotogramas
    salen de dos cruces entre compañeros **sin** oclusión. Pasó a T-253 en el groom del 2026-12-12 (PR #121).
  - El `origen` de F3b con apariencia sube de Σ 825 a 1017 con T-247 (sólo la semilla 1, de 491 a 879). La semilla 1
    queda aun así muy por debajo de la geometría (783 por realización frente a 97–100). Es del criterio (a) de T-253.
- **Fuera del plan:** PR #117 (tolerancia de T-247 aceptada por el usuario), PR #118 (alta de T-252, SCRUM-144) y PR
  #121 (groom de T-248).
- **Altas en el sprint, todas sin clave de Jira y por tanto sin casilla:** T-253 (cruces entre compañeros sin
  oclusión, del groom), T-254 (calidad tras el tope de T-249, de la revisión del PR #119) y T-255 (persona fuera de
  las líneas a ≤ ~1,1 m de un ocluido, de la revisión del PR #122). Sus dependencias (T-248 y T-249) ya están `[x]`.
- **Notas no bloqueantes del revisor de T-248** (las deja «para el PO» en `docs/progress/T-248.md`):
  - el retroceso por semilla sólo acotado por la suma lo cubre T-253 (a) («sin que suba frente a `main` en ninguna
    semilla»);
  - el radio de exclusión grande, la marca de ocluido amplia y el caso de una detección sin asignar tocan el mismo
    mecanismo que T-255: pasan a su diseño como casos a medir (ver la nota bajo T-255 en el ROADMAP), sin tarea nueva;
  - que SC-a3 fije el fotograma 328 no cambia ninguna cifra: no se abre tarea.
- **Lecciones:**
  - **Tres tareas sobre el mismo fichero en paralelo cuestan rondas de merge y de re-medida.** T-247, T-249 y T-248
    tocaron `players.py` y `tests/test_tracking_appearance_failures.py`; T-249 y T-248 tuvieron que fusionar `main` y
    volver a medir (SE). Salió bien porque cada diario dejó la orden exacta. En el sprint 24, las tareas del tracker
    llevan orden explícito y quien entra segundo vuelve a medir (SE) contra el `main` nuevo.
  - **Medir «`main`» sin `git worktree`.** Los carriles no pueden crear un worktree sin aprobación, así que QA y los
    desarrolladores midieron «`main`» por equivalencia (X = 0, `swap_lost_learn_s = inf`) o con el `players.py` de
    `main` extraído con `git show`. Las dos formas quedaron declaradas en el diario y el revisor las aceptó. Ver
    «Para el usuario».
  - **Partir una tarea en el groom en vez de aflojar el criterio funcionó.** T-248 cumplió lo acotado en un día; lo
    incierto (T-253) tiene criterio propio.

## Sprint 24 — plan

- **Fechas:** 2026-12-12 → 2026-12-19.
- **Objetivo:** que el bucle no se atasque en la revisión de PR (T-252) y cerrar los tres huecos que dejaron T-248 y
  T-249 en el tracker, en este orden: la calidad tras el tope de T-249 (T-254, el único que apaga la apariencia), la
  persona junto a un ocluido (T-255) y los cruces entre compañeros sin oclusión (T-253, el más incierto). Todo en CPU;
  la apariencia sigue apagada por defecto.
- **Tareas, en orden:** T-252, T-254, T-255, T-253.
  - **T-252** es la única elegible hoy (SCRUM-144, `deps: T-246` `[x]`). Toca sólo el harness, así que puede ir en
    paralelo con las del tracker.
  - **T-254, T-255 y T-253 no tienen clave de Jira**, así que no tienen casilla y `backlog.py` no las ve. Sus
    criterios ya son medibles (escenario de `padel.sim`, cifra y umbral, en el ROADMAP bajo T-249 y T-248). Con las
    claves, el PO las pasa a su línea con casilla (`deps: T-249` / `deps: T-248`) en un PR de docs y el TL diseña.
  - Las tres del tracker tocan `players.py`: van en serie y en este orden. La que entra segunda hace merge de `main`
    y vuelve a medir (SE) y su criterio contra el `main` nuevo.
  - Si las claves no llegan, el sprint avanza sólo con T-252. Cuando T-252 se mergee, la foto volverá a pedir la fila
    22. El PO que llegue entonces no repite este cierre: termina con `blocked` y remite aquí.
- **Lo que no entra:**
  - T-250 y T-251, que no bloquean el encendido y tampoco tienen clave;
  - T-245 (B-02), sin clave desde el sprint 20 y de otro objetivo;
  - T-241 (depende de T-134 `#gpu`), T-039 (`#data`), T-047 (depende de T-100 `#human`), T-216 y T-224 (vídeo real);
  - el resto, que lleva `#human`, `#hold`, `#gpu` o `#data`.

  No se ha permitido ninguna etiqueta con `--allow`.

## Para el usuario

- **Claves de Jira para T-254, T-255 y T-253** (y, cuando quieras, T-250, T-251 y T-245). Sin ellas el sprint 24 sólo
  tiene T-252 y los carriles del tracker se quedan sin trabajo.
- **Encender la apariencia no tiene tarea todavía.** Tras este sprint, con descriptores simulados, la regla (b2) dice
  «merece la pena» en 0–19, 20–59 y 60–99. Pero un descriptor real (T-241) necesita T-134 (`#gpu`). Encenderla por
  defecto sólo con el simulador sería una decisión de producto: dime si la quieres como tarea y la doy de alta con su
  criterio.
- **`git worktree` en los carriles.** QA, el desarrollador y el revisor midieron «`main`» por equivalencia porque
  `git worktree add` pide aprobación. Si permites `git worktree add .harness/tmp/<…> origin/main` (y su `remove`),
  las medidas «antes» serán ejecuciones reales de `main` y no equivalencias. Es una guarda: la cambia una persona.
- **Ideas de Padlab (aparcadas el 2026-12-11).** No he dado de alta nada. Propuesta de tareas, si quieres pasarlas al
  backlog (cada una con su clave de Jira):
  - **juez de línea** con los botes (dentro/fuera con la homografía de una sola cámara). Va detrás de T-022, que está en
    `#hold`;
  - **resumen del rally en texto**, generado a partir de los eventos. Va detrás de T-015 y T-022, que están en `#hold`;
  - **simular una segunda cámara** en el fondo opuesto con `padel.sim` y medir la mejora en la mitad lejana, las
    oclusiones y la pelota, antes de comprar hardware. Es CPU y no depende de nada congelado, así que podría entrar en
    el sprint 25;
  - **medir el coste de GPU por partido** (palanca del piloto en 1 pista). Necesita GPU (T-162, `#human` `#gpu`).

  La clasificación de golpes, el mapa de calor, la distancia y el perfil por jugador ya están en el backlog (T-043,
  T-012, T-011, T-015), congelados en `#hold`.
- **Descongelar `#hold` o permitirlo con `--allow hold`.** La fase de estadísticas (T-010 a T-015, T-020 a T-027)
  sigue congelada. Es el trabajo grande que no espera a GPU ni a datos, y es donde encajan la mayoría de las ideas de
  Padlab.
- Siguen abiertas las acciones de sprints anteriores:
  - PadelVic (mocap) para T-039 y T-241;
  - T-227 y las evidencias de T-162 (GPU);
  - grabar partidos (T-204 y T-120);
  - confirmar que SCRUM-123 es T-231.
