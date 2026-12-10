# Sprint 20 — cierre

## 2026-12-10 — Cierre (PO)

- **Fechas:** 2026-12-10 → 2026-12-17. Se cierra el 2026-12-10, antes de tiempo, porque las dos tareas están en
  `main` con `[x]`: T-240 por el PR #104 (merge 0f39457) y T-233 por el PR #105 (merge ca3e4ce). `main` está en verde.
- **Objetivo:** cerrar el B-02 de tracking con datos reales y devolver los datos buenos que la limpieza de pelota anula
  en tramos cortos. **Cumplido.** Con T-240, T-132 pasa también a `[x]`.
- **Hecho** (cifras de `docs/progress/T-240.md` y `docs/progress/T-233.md`):
  - **T-240** `[x]` (PR #104). Es el B-02 sobre PT100 con identidad por tramos continuos de la GT, todo en CPU y sin
    tocar `src/padel/tracking/`.
    - Saltos de la GT: 77 en F y 98 en M. No hay ninguno escondido en huecos. Salen 78 y 99 tramos.
    - Control (c), IDF1 `[tramos,excl15]` a nivel cero con `b_y` = 20: **0,98865 (F) y 0,98656 (M)**, umbral ≥ 0,95,
      `met: true`. Con `b_y` estimado: 0,9886 y 0,9865.
    - IDF1 `[tramos]` con IC95:

      | Tracker | Nivel cero F | Nivel cero M | Nivel fuerte F |
      |---|---|---|---|
      | Nuestro tracker | 0,989 [0,987; 0,990], IDsw 0 | 0,985 [0,982; 0,987], IDsw 6 | 0,598 [0,560; 0,631], IDsw 282 |
      | trackers-ByteTrack | 0,996 [0,992; 0,998], IDsw 3 | — | 0,486 [0,445; 0,522], IDsw 839 |

    - Los FP simulados caen ahora también dentro de pista (la mitad del total; en F fuerte, 22 945 de 45 792).
    - Dos `score` dan los 14 JSON idénticos (14/14), con `git.dirty: false`.
    - Con esto **T-132 pasa a `[x]`**: su control (f) se cumple medido por tramos.
  - **T-233** `[x]` (PR #105). Regla de continuidad de la caja (`_box_on_trajectory`, variante V-I), encendida por
    defecto. «Antes» es `main` en 0f39457.

    | Medida | Antes | Después | Umbral |
    |---|---|---|---|
    | `burst_short` 3 outliers: buenas / perdidos / de más | 6 / 138 / 62 | **0** / 138 / 62 | < 6; ≤; ≤ |
    | `burst_short` 2 outliers (300 tiros) | 7 / 158 / 92 | **0** / 157 / 91 | < 7; ≤; ≤ |
    | `power` 100–103 / reserva 104–107 | 28/40/50 / 18/29/34 | igual | ≥ |
    | `burst_count` 8–23 `outliers=3`: falsas / buenas anuladas | 4 / 59 | 3 / 18 | ≤ 4 / ≤ 59 |
    | (f2) `trim`, 8 celdas | 79/80 | 79/80 | ≥ 79 |
    | `burst_eval`, 15 salidas: aciertos / de más | 4185 / 2457 | idénticas línea a línea | ≥ 0,99× / ≤ 1,01× |
    | CPU (`20 0 2 5 7` y `20 7 outliers=3`) | — | 1,00× y 1,00× | ≤ 1,05× |

    Los cuatro tramos de (d) (i=45, 300, 469 y 273) quedan resueltos. En el control ciego `power` 108–111 no cambia
    nada (26/30/40).
- **No hecho:** nada. Las dos tareas del sprint entraron.
- **Fuera del plan:** el PR #106 dio de alta T-243 (SCRUM-138, con `#hold`) y T-244 (SCRUM-139) con su casilla, después
  de que el usuario creara las claves. T-244 no entró en el sprint 20 porque ya se cerraba. Pasa al 21.
- **CI:** `main` en verde en ca3e4ce.
- **Lecciones:**
  - **Riesgo de sobreajuste en T-233.** La variante se eligió mirando (c), la reserva 104–107 y `burst_count`, así que
    esa reserva ya no es ciega. Sólo queda ciega la tanda 108–111. En la próxima tarea de eventos de pelota, el criterio
    tiene que nombrar una reserva nueva que nadie haya mirado.
  - **Fijar la regla antes de medir.** En T-009, (e) se cumplía con una realización de los descriptores engañosos y
    fallaba en 2 de 8. Por eso el criterio de T-244 pone por escrito la regla de decisión y el número de realizaciones
    antes de la primera medida.

## Sprint 21 — plan

- **Fechas:** 2026-12-10 → 2026-12-17.
- **Objetivo:** decidir con un descriptor simulado realista si la apariencia de T-009 merece la pena.
- **Tareas:**
  1. **T-244.** El criterio se ha afinado en el ROADMAP («Precisión (PO, cierre del sprint 20)») para que QA lo
     compruebe sin preguntar:
     - (a1) Control de identidad: con peso 0 y correlación 0, el modo da exactamente lo mismo que `ruidosos`.
     - (a2) El modo contamina de verdad: cerca de un vecino, el descriptor suelto acierta al menos 10 puntos menos.
     - (b1) Se miden 8 realizaciones.
     - (b2) La regla de decisión queda escrita antes de medir. Cualquiera de sus dos salidas cierra la tarea `[x]`.
     - (d1) QA repite la regla en la reserva 20–59.
     - (e1) `appearance` sigue `False` por defecto.
- **Por qué sólo una** (el mínimo habitual es tres): es la única elegible. `backlog.py summary` da hechas=73,
  pendientes=50, bloqueadas=5 y sólo T-244 elegible. Lo demás está parado:
  - **T-243:** lleva `#hold` hasta que T-244 dé su resultado.
  - **T-241:** depende de T-134 (`#gpu`).
  - **T-039:** lleva `#data`.
  - **T-047:** depende de T-100 (`#human`).
  - **T-216 y T-224:** esperan vídeo real.
  - **El resto:** lleva `#human`, `#hold`, `#gpu` o `#data`.

  No se ha permitido ninguna etiqueta con `--allow`. Para tener más trabajo sin humano, este PR propone **T-245** en
  las notas de T-240: de dónde salen los FP a nivel cero del B-02 y cuánto cambia el IC con la semilla de `simdet`. Es
  todo CPU, con los datos que ya hay en el carril. No lleva casilla porque le falta la clave de Jira
  (`test_real_map_matches_roadmap`). En cuanto el usuario cree la clave, el PO la mete en este sprint en un groom.
  Puede ir en paralelo con T-244, porque tocan ficheros distintos.

## Para el usuario

- **Clave de Jira para T-245** (`/sync-jira` o a mano, y luego en `docs/harness/jira_map.json`). Con ella entra en el
  sprint 21 una segunda tarea sin humano.
- **`#hold` de T-243:** cuando T-244 se cierre, el PO citará la salida de su regla (b2) y propondrá si quitarlo.
  Quitarlo lo decides tú.
- **Descongelar `#hold` o permitirlo con `--allow hold`.** Casi toda la fase de estadísticas (T-010 a T-015, T-020 a
  T-027) está congelada, y es lo único que daría al equipo trabajo sin humano para varios sprints.
- **PadelVic:** descargar el mocap Xsens (BVH) o autorizar que lo descargue el equipo. Desbloquea T-039, y con T-134
  (GPU) también T-241.
- Siguen abiertas las acciones de sprints anteriores:
  - T-227 y las evidencias de T-162 (GPU);
  - grabar partidos (T-204 y T-120);
  - confirmar que SCRUM-123 es T-231.
