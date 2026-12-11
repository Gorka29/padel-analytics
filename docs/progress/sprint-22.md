# Sprint 22 — cierre

## 2026-12-11 — Cierre (PO)

- **Fechas:** 2026-12-11 → 2026-12-18. Se cierra el 2026-12-11, antes de tiempo, porque sus dos tareas están en `main`:
  - T-246 `[x]`, por el PR #112 (merge c6e1028);
  - T-243 `[~]`, por el PR #113 (merge 794d291).

  `main` está en 831e0f3 (merge del PR #114) y en verde.
- **Objetivo:**
  - Que las tareas con mediciones largas lleguen a PR solas: **cumplido**, con T-246.
  - Cubrir los modos de fallo del tracker con apariencia antes de encenderla: **cumplido en parte**. Todos los puntos
    tienen escenario o medida. Tres quedan corregidos ((12), (9) y (7)); (2), (3), (5) y (8) se descartan, y el resto
    queda sin corrección y pasa a tareas nuevas. (1)/(10) se corrigió en la primera ronda y se revirtió por H1. La
    apariencia sigue apagada.
- **Hecho** (cifras de `docs/progress/T-246.md`):
  - **T-246** `[x]` (PR #112). En el repartidor, `ITER_TIMEOUT` pasa a ser el plazo **sin progreso**. Hay progreso
    cuando crece el log o cambia el estado git del carril. `STEP_MAX` (4 × `ITER_TIMEOUT`) es el tope absoluto. Un
    corte con commits nuevos en la rama `task/*` no cuenta como fallo; lleva su propia racha y se aparta con `MAX_CUTS`
    = 6.
    - Control negativo con el código de d1a073d (sin el arreglo) y los tests nuevos: fallan 7 de 8. SC1 no entrega.
      SC2 (el caso de T-233) aparta la tarea tras el 3.er paso. SC3 (T-244) no registra ningún corte con progreso
      comprometido (0 frente a 3), y el diario reconoce que ahí el control es débil. SC6 corta a 0,47 s en vez de
      esperar a `STEP_MAX`. SC7 llega a 6 pasos sin tope. El 8.º es el test del simulado.
    - Supuesto del stream: el intervalo máximo entre eventos en los 54 logs reales de las filas 20/21 es **601 s**.
      Está muy por debajo de `ITER_TIMEOUT / 2` = 1800 s.
    - Los prompts del desarrollador (`developer.md`, `dev.md`: reanudar una rama y mediciones de más de 10 min en
      segundo plano) los aplicó una persona en la ronda 4. La sesión del carril no tenía permiso para escribir en
      `.claude/`.
- **Hecho en parte** (cifras de `docs/progress/T-243.md`):
  - **T-243** `[~]` (PR #113). Así queda cada punto:

    | Punto | Estado | Cifra |
    |---|---|---|
    | (12) | corregido | antes NaN en el prototipo; ahora no aprende con norma ≤ 1e-12 |
    | (9) | corregido | `swap_min_obs_s` = 1/3 s: `min_obs` 5 / 8 / 10 a 15 / 25 / 30 fps; swaps y `origen` 0 a 15 y 25 fps |
    | (7) | corregido | `origen` sumado en 0–19 de 3950 / 4136 / 4433 a 3000 / 3262 / 3579 (0/1/2 px), ≤ geometría en cada semilla |
    | (1)/(10) | sin corrección | cerrar el episodio por ausencia subía `origen` de 362 a 2698 (H1); revertido |
    | (13) | sin corrección | con X = 0,5, casos con error de 19,1 a 3,0 en `coinciden` 0 px, pero `origen` de 1,750 a 2,000 en 2 px; revertido por el TL |
    | (4) | sin corrección | `origen` 78 → 0, pero rompía el control (d) de T-244 |
    | (6) | sin corrección | margen > 0 y `origen` 0 en 6/6, pero rompía T-B2 |
    | (11) | sin corrección | la variante deja `origen` en 73 |
    | (3), (5), (8) | descartados | 0 fotogramas entre rivales; contrato por trozos; ≤ geometría en las 6 combinaciones |
    | (2) | sin escenario | 0 intercambios decididos en 240 ejecuciones |

    - Barridos sin empeorar: con la apariencia apagada, `diff` vacío frente a `main` en 0–19. Con apariencia, `diff`
      vacío en 0–19, y QA midió 20–59 con el mismo resultado; la regla (b2) sigue en «merece la pena».
    - CPU con `contaminado`: cociente 1,30.
- **No hecho y por qué:** la corrección de (13), (1)/(10), (4), (6) y (11). Cada variante declarada en el diseño
  rompía algún control de «sin empeorar», y la regla era revertir sin probar otra. Está bien que se haya parado ahí,
  pero (13) es justo lo que impide encender la apariencia.
- **Decisiones del PO** (en el ROADMAP, bajo T-243):
  - (2) queda **descartado por medida**: no hay escenario que lo ejerza y la geometría también da 0.
  - (3), (5) y (8) quedan descartados como dice el diario.
  - Se dan de alta **T-247 a T-251**, sin casilla hasta que tengan clave de Jira (ver abajo).
  - Para T-247 fijo una tolerancia: `origen` puede subir como mucho 0,25 casos por celda frente a `main`, a cambio de
    exigir la regla (b2) en dos reservas (20–59 y 60–99). Con la regla estricta de T-243 se rechazó una variante que
    bajaba el error de 19,1 a 3,0 por 2 casos de 160. La tolerancia es una decisión de producto: el error de identidad
    pesa más que un origen puntual, siempre que la reserva lo confirme.
- **Fuera del plan:** PR #114 (infra), que sube el timeout del job `test` de la CI de 20 a 30 min.
- **Lecciones:**
  - **Revertir sin segunda variante deja trabajo a medias, pero limpio.** Los puntos sin corrección tienen ahora un
    test de limitación conocida con su cifra. Una tarea nueva puede arrancar invirtiendo ese test.
  - **Una regla «ninguna celda sube» sin tolerancia puede bloquear una mejora grande por un efecto pequeño.** En los
    criterios con varias celdas, el PO fija la tolerancia antes de medir y la ata a una reserva.
  - **Los permisos del carril frenaron a T-246.** Tres rondas esperaron a escribir en `.claude/` y a hacer un
    `git worktree`. El control negativo se resolvió con un montaje propio, y los prompts los aplicó una persona.

## Sprint 23 — plan

- **Fechas:** 2026-12-11 → 2026-12-18.
- **Objetivo:** acercar el encendido de la apariencia. Primero T-247, para quitar los casos con error de `coinciden`.
  Después, T-249 (que la pareja vuelva a aprender cuando el compañero no vuelve) y T-248 (cambio de lado con
  compañeros por el mismo carril). Todo en CPU, y la apariencia sigue apagada por defecto.
- **Tareas, en orden:** T-247, T-249, T-248. Los criterios, medibles y con reserva de QA, están bajo T-243 en el
  ROADMAP.
- **Aviso: hoy no hay ninguna tarea elegible.** `backlog.py next` sale con 1. Las tres tareas del sprint todavía no
  tienen casilla, porque `test_real_map_matches_roadmap` exige una clave de Jira para cada línea, y la clave la crea el
  usuario. Mientras falten, la foto volverá a pedir la fila 22 (un sprint sin tareas abiertas). Un PO que llegue en
  ese estado no repite el cierre: termina con `blocked` y remite aquí. Con las claves, el PO pasa las tres a su línea
  con casilla (`deps: T-002`) en un PR de docs, y el TL diseña.
- **Lo que no entra:**
  - T-250 y T-251, que no bloquean el encendido;
  - T-245 (B-02), que no tiene clave y es de otro objetivo;
  - T-241 (depende de T-134 `#gpu`), T-039 (`#data`), T-047 (depende de T-100 `#human`), T-216 y T-224 (vídeo real);
  - el resto, que lleva `#human`, `#hold`, `#gpu` o `#data`.

  No se ha permitido ninguna etiqueta con `--allow`.

## Para el usuario

- **Claves de Jira para T-247, T-248 y T-249** (y, cuando quieras, T-250, T-251 y T-245, que sigue pendiente desde el
  sprint 20). Sin ellas, el sprint 23 no puede empezar y los carriles se quedan sin trabajo.
- **Tolerancia de T-247:** se acepta que `origen` suba como mucho 0,25 casos por celda frente a `main`, si la regla
  (b2) se cumple en 20–59 y en 60–99. Si prefieres la regla estricta, dilo antes de que el TL diseñe.
- **Descongelar `#hold` o permitirlo con `--allow hold`.** La fase de estadísticas (T-010 a T-015, T-020 a T-027)
  sigue congelada. Es el único trabajo grande que no espera a GPU ni a datos.
- Siguen abiertas las acciones de sprints anteriores:
  - PadelVic (mocap) para T-039 y T-241;
  - T-227 y las evidencias de T-162 (GPU);
  - grabar partidos (T-204 y T-120);
  - confirmar que SCRUM-123 es T-231.
