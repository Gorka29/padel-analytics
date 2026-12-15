# Sprint 24 — cierre

## 2026-12-15 — Cierre (PO)

- **Fechas:** 2026-12-12 → 2026-12-19. Se cierra el 2026-12-15, antes de tiempo: no queda ninguna tarea abierta que
  el equipo pueda avanzar (14 de 15 en `[x]` y T-029 en `[~]`). `main` está en 7f467eb y en verde. No hay PR abiertos.
- **Objetivo:** que el bucle no se atasque en la revisión de PR (T-252) y cerrar los huecos que dejaron T-248 y T-249
  en el tracker (T-254, T-255, T-253). El usuario lo amplió tres veces: el 2026-12-13 (T-257, T-152), el 2026-12-14
  (T-260, T-029, T-010, T-020, T-034) y el 2026-12-14 por la tarde (T-011, T-012, T-013, T-258; HUMAN-DECISION en el
  PR #147). **Cumplido.** Están en `main` las cuatro tareas del objetivo original y 10 de las 11 de las ampliaciones.
  La apariencia y `swap_geo` siguen apagadas por defecto, como se pedía.
- **Hecho** (cifras de `docs/progress/T-XXX.md` y de los resultados que el ROADMAP copia de ellos):
  - **Bucle y harness.**
    - **T-252** `[x]` (PR #130): `pr_meta.py` cambia título y cuerpo, y la tabla de decisión vuelve a lanzar la revisión
      si el cuerpo cambió después del veredicto con la misma cabeza. El control negativo literal falla en 24bdf8d. Lo
      ejecutó una persona en una sesión interactiva, porque `git worktree add` pide aprobación.
    - **T-257** `[x]` (PR #136): `pytest-xdist` (`-n auto --dist worksteal`) y los tests largos se reparten primero.
      - Gate local: de 12 min 07 s en serie a 2 min 50 s – 3 min 16 s (tres `ship_pr.py --dry-run`; tope de 6 min).
      - CI antes: de 12 m 48 s a 27 m 05 s por paso. Con el mismo SHA el paso dio de 6 m 29 s a 14 m 27 s: es la
        varianza del runner. El peor paso medido con QA fue 15 m 53 s. El usuario enmendó (b): mediana ≤ 10 min,
        peor ≤ 16 min y `timeout-minutes: 40`.
      - La recogida de tests no pierde ninguno.
    - **T-152** `[x]` (PR #137): borrador de guarda contra ejecutar clones de investigación y cargar pickles de
      terceros.
      - 143 tests: SC1 28/28 denegadas, SC2 12/12, SC3 18/18 y SC4 19/19 pasan.
      - 0,12 ms por llamada.
      - **No está activa**: el borrador espera a que una persona lo promueva (`doctor.py --offline` da
        `WARN guard-draft-pending`).
    - **T-260** `[x]` (PR #141, ADR-026):
      - fila 22c (`po extend`), para que el repartidor no se aparque con el sprint bloqueado por personas;
      - la `HUMAN-DECISION` de la cuenta del dueño reinicia el tope de QA y el de rondas de revisión;
      - avisos en `BLOCKED.md` y un comentario del rol `sprint` en los PR en `needs-human`.

      El control negativo contra 399a768 no se pudo ejecutar como worktree separado (pide aprobación), así que se
      contrastó por dentro (SC6 reproduce el comportamiento anterior).
  - **Tracker** (en serie por `players.py`, en el orden previsto):
    - **T-254** `[x]` (PR #131): la medida confirmó el problema. `_weight_eff` daba 0 con el tope y > 0 con `inf` en las
      semillas 6 y 7. Arreglo: la puerta de separación usa la copia de apertura del episodio. Ahora `w` con el tope es
      igual a `w` con `inf` en toda la ventana (20 semillas). (SE): `diff` vacío.
    - **T-255** `[x]` (PR #132): con la persona a 0,6–1,3 m del ocluido, `main` fallaba 2–4 de 4 ejecuciones hasta
      1,1–1,2 m. Ahora falla 0 de 4 en las 8 separaciones. F3b: semilla 9 de 1493 a 794, el resto igual. (SE): `diff`
      vacío. 284 tests del tracker en verde.
    - **T-253** `[x]` (PR #140, ADR-025; opción B del groom del 2026-12-13): corrección geométrica `swap_geo`, apagada
      por defecto.
      - Con `swap_geo=True`, F3b 2 px, `origen` entre compañeros: semillas 0–2 de 813 a 0; semillas 3–9 de 3255 a
        720. Ninguna semilla sube.
      - Batería «límites conocidos»: Σ de 10433 a 8799. Hay celdas con semillas peor, con techo fijado en
        `GEO_KNOWN_LIMITS` (p. ej. adelantamiento a 0,15 m en el lado lejano, de 536 a 762).
    - **T-258** `[x]` (PR #149): B-02 mide `result()`. Con la configuración por defecto, las 8 filas son idénticas a
      `main` (0 claves distintas; `provisional_frames_changed` = 0). SC-b1 falla en `main` por aserción (fotograma 287).
      Los JSON salen `incomplete` (manifiesto sin pHash): sólo sirven como comparación pareada.
  - **F1 (analítica de jugadores):**
    - **T-010** `[x]` (PR #143): suavizado RTS e interpolación de huecos.
      - Error medio de 0,0996 a 0,0398 m (−60,1 %; umbral 40 %).
      - Parada y giro: −3,13 / −2,38 cm (no sube).
      - Huecos de 3 / 6 / 12 fotogramas: 5,23 / 6,68 / 9,19 cm (umbral 10 cm; margen de 0,8 cm en L = 12).
      - p99 del jugador parado: 0,033–0,044 m (umbral 0,1).
    - **T-011** `[x]` (PR #150, tras regroom): distancia como integral de la velocidad local con puerta de parada.
      - Rally sin ruido: −0,10 %.
      - Rally con 2 px: +2,47 % (umbral ±4 %); máx. +9,17 % y p95 +8,19 % (±12 %).
      - Jugador parado: 0,000 m.
      - Reserva (semillas 5–19): −3,01 %.
    - **T-012** `[x]` (PR #152, tras regroom): tiempo por zona con 2 px, peor 0,67 % (umbral 3 %). Parado en una
      celda: peor 98,8 % (umbral 95 %).
    - **T-013** `[x]` (PR #151, tras regroom): separación con 2 px, peor −2,62 % (umbral 5 %). Área del casco con
      2 px: T1 +3,85…+5,47 % y T2 +7,72…+12,18 % (cotas +9 % / +16 %, nunca por debajo); el sesgo se declara en la
      salida.
  - **F2 y herramientas:**
    - **T-020** `[x]` (PR #146): `simulate_rally`, 100 semillas en verde.
      - Causas de fin: direct_wall 32, out 29, double_bounce 23, net 16.
      - Peor rally en 0,08 s de CPU.
      - SC10 (dato, sin umbral): el detector de T-003 en rallies completos acierta botes 36/127, paredes 31/110 y
        golpes sin saque 47/134 (35,1 %; jugador correcto 47/47).
    - **T-034** `[x]` (PR #145): `padel calib frame|fit` sin GUI. Con 1 px, error medio en el suelo de 1,95 a 2,82 cm
      (umbral 5 cm); las cifras de la CLI son iguales a las de `from_points`.
- **No hecho y por qué:**
  - **T-029** `[~]` (PR #142 mergeado como `[~]`). Implementada y con tests:
    - `.jsonl` en 4,17 s;
    - memoria 326 MB (pico `tracemalloc`) frente a los 1919 MB del lector de filas.

    Falta una medida limpia del `.gz` (< 10 s). Con los carriles en marcha (load 20–60 en 10 núcleos), la pared dio
    de 6,1 a 25 s y la CPU 7,5–7,6 s de mediana. **Decisión del PO en este cierre:** el criterio de tiempo pasa a ser
    tiempo de CPU (mediana de 3 < 10 s, la pared se anota sin umbral). T-029 vuelve a `[ ]` y entra en el sprint 25
    para medirlo sobre `main` y cerrarla. Motivo y texto en el ROADMAP, bajo T-029.
- **Fuera del plan:** T-227 (PR #128, `#human #gpu`, pod en el Network Volume). PR de docs: #123–#127, #129, #133,
  #134, #135, #138, #139, #144, #147 y #148 (altas, ampliaciones, decisiones del usuario y regroom de T-011–T-013).
- **Lecciones:**
  - **Ampliar el sprint funcionó, pero tres veces a mano.** La fila 22c de T-260 lo hace sola desde ahora, y el
    usuario sólo interviene cuando quiere otras tareas.
  - **Criterios con ruido escritos antes de medir no se pudieron cumplir.** En T-011, T-012 y T-013, el regroom con
    las cifras del TL los dejó alcanzables y con margen. En el sprint 25 los criterios nuevos (T-014, T-021, T-026)
    llevan la cláusula «si el TL mide que no es alcanzable, lo dice con la medida y el PO decide».
  - **No medir el detector de pelota con criterios de analítica.** El recall de golpes del detector de T-003 en
    rallies (~35 %) haría imposible cualquier umbral extremo a extremo de T-021, T-022 o T-026. En el sprint 25 la
    lógica se mide con eventos de la verdad y eventos degradados, y el extremo a extremo se anota sin umbral.
  - **El tiempo de pared no es una vara estable con carriles en paralelo** (T-029, y también la duración de los tests
    en T-020 y T-257). Para criterios de coste, mejor CPU o pared en CI con varias tiradas.

## Sprint 25 — plan

- **Fechas:** 2026-12-15 → 2026-12-22.
- **Objetivo:** primeras estadísticas de partido sobre simulación con la lógica separada del detector de pelota, y
  cerrar tres cabos del sprint 24. Todo CPU, sin GPU ni datos propios.
- **Tareas, en orden** (todas elegibles: dependencias en `[x]`, con clave de Jira, sin `#human`/`#hold`/`#gpu`/`#data`):
  1. **T-029**: cerrar la lectura columnar con el criterio de tiempo aclarado (CPU). Es una medida sobre `main` y no
     cambia código. Va primera porque es la más corta y ya tiene diseño `listo`, salvo en el tiempo: el criterio de
     CPU del ROADMAP sustituye al SC6 de `docs/designs/T-029.md` (pared con `time.perf_counter`), que queda como
     medida informativa sin umbral. Manda el ROADMAP; no hace falta esperar a que el TL toque el diseño.
  2. **T-014**: posicionamiento de pareja y transiciones (criterio nuevo). Es la última pieza de F1: con ella T-015
     (el informe por partido, lo primero que verá el usuario) pasa a ser elegible. Reutiliza `zone_labels` de T-012.
  3. **T-026**: inicio y fin de rally por reglas de tiempo (criterio reescrito). Es la base de T-022 (puntos), que se
     queda fuera hasta que T-026 esté hecha.
  4. **T-021**: golpes por jugador, velocidad horizontal media estimada y zonas de impacto (criterio nuevo).
  5. **T-259**: decidir con B-02 si `swap_geo` se enciende por defecto. La regla está fijada desde el 2026-12-14; se
     añade la precisión de los JSON `incomplete`.
  6. **T-261**: borrador de guarda contra `gh api` como camino para fabricar una `HUMAN-DECISION`. Cierra el único
     hueco de seguridad que dejó T-260. El equipo la hace porque nada se aplica: va sobre `guard_drafts/` y la promueve
     una persona.
- **Paralelismo:** cada tarea va en ficheros distintos.
  - T-014, T-021 y T-026: módulos nuevos de analítica.
  - T-259: B-02 y, sólo si se enciende, `players.py`.
  - T-261: borrador de guarda y tests del harness.
  - T-029: diario y ROADMAP.

  T-021 y T-026 usan `simulate_rally` sin cambiar su verdad.
- **Lo que no entra y por qué:**
  - T-022: espera a T-026.
  - T-015 y T-025: esperan a T-014.
  - T-111 (refinado de calibración por líneas): útil cuando haya vídeo propio, y la grabación (T-204/T-120) espera
    al usuario.
  - T-136 (TrackEval): menos valor de producto e instalación desde GitHub con revisión de licencias.
  - T-027 (robustez de la pelota): antes conviene el grupo de control de SC10 propuesto en T-020; ver «Para el
    usuario».
  - T-256 (claves SSH de host del pod): sin GPU en marcha no corre prisa.
  - T-038: punto de apoyo realista.
  - El resto lleva `#human`, `#hold`, `#gpu` o `#data`, o depende de una que los lleva.

  No se ha permitido ninguna etiqueta con `--allow`.

## Para el usuario

- **T-029: cambio de criterio decidido por el PO** (tiempo de CPU en vez de pared). Si prefieres la pared, la tarea
  vuelve a esperar a una persona: habría que parar los carriles y ejecutar
  `.venv/bin/python scripts/experiments/detections_columns_perf.py --workdir <dir> --repeats 3` con la máquina libre.
  Dímelo y lo revierto.
- **Guardas pendientes de promover y aplicar** (sólo una persona; `doctor.py --offline` da
  `WARN guard-draft-pending`):
  - el borrador de T-152 en `scripts/harness/guard_drafts/guard_bash.py` (pasos en el ROADMAP, bajo T-152) y la línea
    de `.claude/agents/researcher.md` (texto en `docs/progress/T-152.md`);
  - T-261 escribirá su cambio sobre ese mismo borrador.

  Si lo promueves antes, mejor: T-261 partirá de `proposed/`.
- **Tareas propuestas en los diarios del sprint 24, sin alta porque no tienen clave de Jira.** En orden de prioridad:
  1. **Grupo de control de SC10** (de T-020, «prioritaria»): medir el detector con golpes sueltos y con rallies en
     las mismas semillas, y `ball_scenarios.evaluate` con `fps` como parámetro. Sin esto no se sabe si el ~35 % es por
     el rally o por el detector, y es lo que hay que saber antes de T-027 y del extremo a extremo de T-021, T-022 y
     T-026.
  2. **Test intermitente del harness** `test_sc3_t244_recalibration_cut_by_step_max_reaches_delivery` (de T-020):
     falló en un run de CI del PR #146 y pasó en el otro con el mismo SHA. Cuesta relanzar jobs.
  3. **Suavizado consciente de las paradas** en T-010 (del regroom de T-011–T-013): atacaría la deriva que obligó a
     aflojar los criterios con ruido.
  4. **Golpe en un instante continuo entre fotogramas** en `simulate_rally` (de T-020): hoy los golpes caen justo en
     un fotograma, y eso favorece el recall y el error temporal de T-021.
  5. Más modestas, de T-020 y T-011:
     - tipos de golpe (globo, remate) en el simulador;
     - causas de fin por 3, por 4 y por la puerta;
     - separación mínima entre golpes;
     - `from_meta` sin comprobar la versión;
     - guarda contra importar `sim_truth` en producción;
     - memoria de `_fit_windows` en tramos largos.

  Si me das las claves, las doy de alta con su criterio.
- **Siguen abiertas** las acciones de sprints anteriores:
  - grabar partidos (T-204 y T-120), que desbloquea T-111 y la validación real de F1;
  - PadelVic (mocap) para T-039 y T-241;
  - las evidencias de T-162 (GPU);
  - `git worktree add` en los carriles para medir «`main`» de verdad: los controles negativos de T-252 y T-260
    volvieron a necesitar una persona o un contraste interno.
