# Sprint 9 — cierre

## 2026-12-03 — Cierre (PO)

- **Fechas:** 2026-12-02 → 2026-12-09 (cerrado antes de plazo, el 2026-12-03, a petición del usuario).
- **Objetivo:** sin GPU ni datos, dejar listo el código de `gpuq` remoto en RunPod (T-162) y cerrar los casos que
  T-211 dejó abiertos en los eventos de pelota. **Cumplido en parte:** 2 de 3 tareas; el código de `gpuq` se mergeó,
  pero la prueba de humo real halló que la parada por inactividad no funciona (T-220).
- **Hecho (2/3, mergeadas en `main` el 2026-12-02):**
  - T-214 (PR #44, `gpuq` remoto): transporte, worker en el pod, parada, retención e imagen. Cifras de
    `docs/progress/T-214.md`: gate 1029 → 1052 passed, 3 skipped (última cifra del diario, ronda 3 de revisión);
    parada a los 30:00 exactos y no a 29:59 con reloj falso; 0 llamadas a `stop_pod` con trabajo en curso; borrado a
    7 d y no a 7 d − 1 s. Todo simulado: nada se ejecutó con pod, SSH ni `rsync` reales.
  - T-215 (PR #45, cajas falsas y tope): base cúbica, longitud máxima y `burst_max_frac=0.25`. Cifras de
    `docs/progress/T-215.md`: cajas en nominal 0–15, **1 → 0** de 320 tiros; `ball_events_eval.py` idéntico en las
    25 semillas del criterio; ninguna celda A/B peor (B L=5 32 → 35, de más 10 → 3); CPU `20 0 2 5 7`
    0,138 → 0,137 s/golpe y `outliers=3` 0,940 → 0,967 (×1,029). El mismo diario mide lo que empeora **fuera** del
    criterio: nominal 16–99, cajas 2 → 3 y fotogramas buenos anulados 6 → 24; `outliers=3` 8–23, cajas falsas
    10 → 19; y el tope anula ráfagas reales en tramos cortos (`trim` N=40, L=12: 65 → 1 de 80).
- **No hecho, y por qué:**
  - **T-216** (bordes, pelota vecina, posición fija): `[~]`, fuera del sprint. Los pasos que la llevaban se cortaron a
    los 60,0 min. El usuario cuenta dos cortes; `.harness/dev_loop.log` (rc=124) y `ledger.csv` (`failed`, ≈ 3600 s,
    sin rc) muestran **tres**:
    2026-12-02 14:18→15:18 (implementación), 16:14→17:14 (fin de la implementación y revisión) y 2026-12-03
    00:15→01:15 (revisión y arreglo de HIGH). Dos de los tres pasos llevaban más de un rol; el
    primero, sólo la implementación, también agotó los 60 min. El diseño junta dos mecanismos con cuatro familias de
    escenarios. Causa probable, no comprobada: el tamaño de la tarea y los barridos de medida.
    - Cifras de su diario (**rama local, no verificado por QA**): eventos de más en borde L ≥ 5 136 → 56; aciertos con
      (u, v) fijo L ≥ 5 A+B 128 → 214 de 216; CPU ×1,01 y ×0,95; pero cajas con `outliers=3` 28 → 32.
    - Hallazgos de la revisión del paso 5 (`.harness/logs/20261203-001530-step5.jsonl`), no reproducidos por QA.
      HIGH-1, `outliers=3`: aciertos 99 → 86 de 109 y de más 21 → 33 en los 32 tramos que cambian, de 800 golpes.
      HIGH-2: fotogramas buenos anulados con ráfagas más largas que `burst_max_frames` cerca del borde (no medido
      por QA). El `[x]` de la rama no cuenta.
    - Se conserva: rama `task/T-216-bordes-estaticas` (484acdf..fd95113, sólo en este equipo) y `stash@{0}` (33
      líneas añadidas en `ball_events.py`, sin medir). `/private/tmp/t216-cv` (scripts del revisor) puede
      desaparecer al reiniciar.
    - El usuario aprobó el 2026-12-03 dividirla: T-222 (medir), T-223 (`burst_static` interior) y T-224
      (`burst_edge`), con fila en el ROADMAP. T-216 queda `[~]` hasta que se resuelvan.
- **Durante el sprint:** el usuario desplegó el pod (T-162, PR #46, `docs/progress/T-162.md`): todo bien salvo la
  parada (`rest.runpod.io` no resuelve desde el pod). De ahí T-220 y T-221; T-162 queda `[~]` hasta T-220.
- **Altas del 2026-12-03** (aprobadas por el usuario, con claves de Jira por `/sync-jira`): T-217 y T-218
  (propuestas en `docs/progress/T-214.md`), T-219 (`docs/progress/T-215.md`) y T-222 a T-224. T-217 y T-218 añaden la
  dependencia T-220 (tocan los mismos ficheros).
- **Propuestas sin alta** (no aprobadas aún): tests herméticos frente a `MLFLOW_TRACKING_URI` (el diario de la rama
  de T-216 los llama «T-222»; ese ID ya es de otra tarea) y `bench score` con los motivos de entorno (sprint 7).
- **Lecciones:** una tarea de algoritmo con varios mecanismos no cabe en un paso con su revisión; a partir de aquí, un
  mecanismo por tarea y la herramienta de medida en una tarea previa. El script «después» debe incluir desde el
  principio un control negativo (`outliers`), no sólo los escenarios que se quieren mejorar.

## Sprint 10 (2026-12-03 → 2026-12-10)

**Objetivo:** que el pod se pare solo y con la parada confirmada, para que el usuario cierre T-162 y se desbloqueen
T-134, T-135 y T-140.

Orden:
1. T-220 (API v2 de RunPod y arreglos del despliegue): camino crítico y primera por decisión del usuario. Criterio
   ya medible; no se cambia. Si un paso de desarrollo se acerca a 60 min, el orden de trabajo es parada → clave de
   despliegue → `rsync` → runbook y ADR-016, con commits por punto.

**Una sola tarea, no de 3 a 6:** decisión del usuario del 2026-12-03 («El sprint 10 se queda sólo con T-220»). T-219
y T-222 quedan elegibles en el backlog, pero fuera de este sprint.

Fuera, con motivo:
- T-216: `[~]`, dividida; T-217, T-218, T-219, T-222, T-223 y T-224 no entran (decisión del usuario).
- T-162 (`#human #gpu`, `[~]`): espera a T-220; después, despliegue y prueba real del usuario.
- T-134, T-135, T-140 (`#gpu`): dependen de T-162. T-221 (`#human`): consola de Tailscale.
- El resto de `#human`, `#data` y `#hold`: sin cambios respecto al sprint 9.
