# Sprint 17 — cierre

## 2026-12-09 — Cierre (PO)

- **Fechas:** 2026-12-08 → 2026-12-15. Se cierra el 2026-12-09, antes de tiempo, porque no le queda ninguna tarea
  abierta: T-232 está `[x]` en `main` (PR #80, merge 7939766) y T-229 `[~]` en `main` (PR #85, merge 5cb8d8d).
- **Objetivo:** quitar las cajas de 3 f entre outliers aislados y devolver los datos buenos que T-228 anula en tramos
  cortos (T-229), sin perder (b), (c), (d) ni (f2) de T-228; y estabilizar `test_sc7b` de `gpuq` (T-232).
  **Cumplido a medias:** T-232 entera; T-229 deja la guarda implementada y testeada pero **apagada por defecto**, así
  que con los valores por defecto ni las cajas falsas ni las buenas anuladas de (a) y (g2) cambian. Todas las cifras
  son de `padel.sim` (y de la máquina de desarrollo, macOS); ninguna sale de vídeo real.
- **Hecho:**
  - **T-232** `[x]` (PR #80). La causa estaba en la fijación del test, no en `gpuq`: un tope de 0,2 s que incluía el
    lanzamiento, y con carga el trabajo duraba hasta 0,225 s. Cifras de `docs/progress/T-232.md`:

    | Criterio | Antes (7994af8) | Después | Umbral |
    |---|---|---|---|
    | (a) fallo reproducido con 10 procesos al 100 % | 198–199/200; `failed`/`budget`, `gpu_minutes` 2,159 | — | causa con evidencia |
    | (b) control negativo, test de latencia (`lanzamiento_lento`) | 0/5 (`failed`/`budget`) | pasa | falla antes, pasa después |
    | (d) `test_sc7b` en reposo / con 4 procesos / con 10 | — | 50/50 / 50/50 / 50/50 | 50/50 y 50/50 |
    | margen del tope (tope / duración máx. con carga) | 0,2 / 0,225 s (< 1×) | 10 / 0,093 s (107×) | — |
    | (e) CI `test (3.11)` y `test (3.13)` | — | verde | verde |

  - **T-229** `[~]` (PR #85; el #81 se cerró al llegar a 3 fallos de QA). Contiene la guarda de coherencia de la caja
    (`burst_coherence_guard`, `burst_side_gap=1`), **apagada por defecto** por decisión del usuario (opción (i),
    2026-12-08), y los tests SC7–SC9, que la encienden de forma explícita. Cifras de `docs/progress/T-229.md`, ronda QA y
    ronda de revisión 2:

    | Criterio | Por defecto (guarda apagada = bbba509) | Guarda encendida | Umbral | Cumple por defecto |
    |---|---|---|---|---|
    | (a) `--false 20 8-23 outliers=3`: cajas / falsas / buenas anuladas | 72 / 19 / 132 | 58 / 5 / 60 | falsas ≤ 10, buenas ≤ 114 | no → T-236 |
    | (b) `--false 20 0-15` / `16-99` | 0 / 1 ((92, 0)) | 0 / 1 | 0 / ≤ 1 | sí |
    | (c) potencia L=5/7/10 / reserva 104–107 | 28/42/50 / 19/29/33 | igual | ≥ 28/42/50 / ≥ 19/29/33 | sí, en el límite |
    | (d) 15 salidas de `burst_eval` frente a bbba509 | idénticas | 6 celdas L=3 peores (`neigh` A/B en 0–11 y 12–23, `neigh` A en 36–47, `mirror` B en 0–11) y 1 mejor | ninguna peor | sí |
    | (e) CPU por golpe, `20 0 2 5 7` / `20 7 outliers=3` | = bbba509 | 1,01–1,05× / 0,98–1,01× | ≤ 1,05× | sí |
    | (f2) `trim` 32/34 f | 79/79 | 79/79 | ≥ 79/79 | sí |
    | (g) 3 outliers: buenas anuladas / perdidos / de más | 7 / 139 / 64 | 7 / 139 / 64 | ≤ 7 / 139 / 64 | sí, en el límite |
    | (g2) 2 outliers, 300 tramos | 17 / 163 / 97 | 7 / 159 / 92 | ≤ 12 / 163 / 97 | no → T-236 |

    Con la guarda encendida, `neigh` 0–11 A pasa de 33/36 con 4 de más a 25/36 con 16, y `neigh` 36–47 A de 36/36 a
    19/36. Por eso se queda apagada.
- **No hecho y por qué:**
  - (a) y (g2) de T-229 con los valores por defecto. La guarda que los cumple rompe `neigh`/`mirror`, el usuario
    descartó aceptarlo (opción (ii)) y pasan a T-236.
  - i=45 e i=300 (3 outliers) e i=469 e i=273 (2 outliers) siguen anulados: pasan a T-233.
  - T-233, T-236 y T-237 (salen de T-229) y T-238 y T-239 (salen de T-232) no tienen casilla en el ROADMAP: falta su
    clave de Jira (`test_real_map_matches_roadmap`). Sus criterios ya están escritos.
- **Límites de la medida:**
  - (c), su reserva y (g) con 3 outliers están exactamente en el umbral y sólo se han medido en macOS. `_peaks`
    desempata con `np.argsort` no estable, y en Linux salen picos distintos. Va a T-237.
  - En T-232, el origen del `EPERM` de `stop_group` es una hipótesis sin traza (2 de 400 ejecuciones con carga). Va a
    T-239.
- **CI:** `main` en verde en 5cb8d8d.
- **Lecciones:**
  - Una precisión del PO que amplía (d) a «las 15 salidas» tiene que nombrarlas, o el desarrollador mide 9 y la
    regresión aparece en revisión. Las tareas nuevas citan los scripts y las semillas por nombre.
  - Si la mejora sólo se cumple con un interruptor que no está por defecto, hay que decirlo en cada tabla («por
    defecto» o «encendida»). Si no, QA lee un «sí» que no describe el producto. Así se gastaron dos de los tres
    fallos de QA del PR #81.
  - Una tarea que acaba `[~]` no puede ser dependencia de las que la terminan. Las de T-229 pasan a depender de T-228.

## Sprint 18 — plan

- **Fechas:** 2026-12-09 → 2026-12-16.
- **Objetivo:** que PadelTracker100 se pueda usar como referencia. T-234 fija la convención de `location_m` frente a
  la nuestra (≥ 95 % de las posiciones de jugador dentro de [0,10]×[0,20] m en cada clip), mide la cobertura de la
  homografía y reconcilia los conteos con el paper. Así se desbloquean T-132 y T-039. Sin GPU ni vídeo: sólo
  `labels.zip` y `scripts.zip` de Zenodo 17020011.
- **Tareas:** 1. **T-234.** Es la única elegible (`backlog.py next`). El resto del backlog lleva etiquetas
  bloqueantes (`#human`, `#hold`, `#data`, `#gpu`), depende de tareas que las llevan o, en el caso de T-233 y T-236 a
  T-239, no tiene clave de Jira. No se ha permitido ninguna etiqueta con `--allow`.
- **Criterio:** T-234 ya es medible y no cambia. Si el entorno no tiene red, o el SHA-256 de `labels.zip` no coincide
  con `research/inventory/datasets.json`, queda `[~]` con `#data`, como dice la tarea. Toca `research/inventory/**`,
  así que pasa por el especialista `license-auditor`.
- **En cuanto tengan clave de Jira** (ver abajo), el PO las añade a este sprint en un groom, en este orden:
  1. **T-239**, `stop_group` con `EPERM`. Es un camino de seguridad del presupuesto de GPU.
  2. **T-236**, quitar la regresión de `neigh`/`mirror` y encender la guarda. Cierra (a) y (g2) de T-229, que pasa a
     `[x]`.
  3. **T-238**, el tope de SC14.
  4. **T-237**, `_peaks` en Linux.
  5. **T-233**, después de T-236.

  T-236 y T-237 tocan `ball_events.py`, así que van en serie. T-238 y T-239 tocan `gpuq` y pueden ir en otro carril.

## Para el usuario

- **Claves de Jira para T-233, T-236, T-237, T-238 y T-239** (con `/sync-jira` o a mano, y después en
  `docs/harness/jira_map.json`). Sin ellas no llevan casilla y el sprint 18 se queda en una sola tarea. Es lo que más
  trabajo autónomo desbloquea.
- Siguen abiertas las acciones del cierre del sprint 16:
  - Descongelar `#hold` (T-010, T-020, T-027, T-029, T-034, T-038) o permitirlo con `--allow hold`.
  - T-227 (pod al Network Volume), las evidencias de T-162 y la prueba de T-221 pasadas 12 h.
  - Grabar partidos (T-204 y T-120; T-120 reabre T-224).
  - Confirmar que SCRUM-123 corresponde a T-231.
- T-234 necesita red hacia Zenodo. Si el carril no la tiene, se queda `[~]` y habría que ejecutarla en una sesión con
  red.
