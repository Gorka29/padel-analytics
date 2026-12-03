# Sprint 10 — cierre

## 2026-12-03 — Cierre (PO)

- **Fechas:** 2026-12-03 → 2026-12-10 (cerrado el mismo 2026-12-03: su única tarea está mergeada).
- **Objetivo:** que el pod de RunPod se pare solo y con la parada confirmada, sin GPU ni red, para que el usuario
  cierre T-162. **Código hecho; el efecto en un pod real sigue sin comprobar.** T-134, T-135 y T-140 siguen
  bloqueadas por T-162.
- **Hecho (1/1):** T-220 (PR #48, mergeado el 2026-12-03 10:29 UTC, cabeza 3c34e2c, merge f9f613e; CI de `main` en
  verde en f9f613e, run 47086515950). Parada por la API v2 con `POST` + `GET` de confirmación, clave de despliegue,
  detección de `openrsync`, runbook y enmiendas de ADR-016/ADR-020.
  - `docs/progress/T-220.md`: gate 1134 → 1147 passed, 3 skipped (1134 en e8187ce, antes de los 13 tests de SC12).
  - QA (PR #48, SHA 3c34e2c): `QA-PASS`; 1150 tests recogidos frente a 1065 en el `origin/main` que midió.
  - Revisor de PR: `APPROVED`, sin CRITICAL, HIGH ni MEDIUM. Probó `RSYNC_VERSION_RE` con binarios reales de este Mac:
    `/usr/bin/rsync` da versión 2 (se rechaza) y el de Homebrew, 3 (se acepta).
- **No hecho:** nada del sprint. **Sin verificar en un pod real** (todo lo de T-220 se probó con API, reloj, `ssh` y
  `rsync` simulados, salvo la comprobación local de versión de arriba; queda para T-162):
  - que la `RUNPOD_API_KEY` limitada al pod pueda hacer `GET` y `POST /action` (podría dar 403);
  - que `POST /action` funcione desde el pod, que pase a `EXITED`, cuánto tarda y que deje de facturar la GPU;
  - `setup_deploy_key` en el pod (sólo con `bash` local); `rename` y concurrencia en MooseFS; `REMOTE_GPUQ` absoluta y
    `queue/config.json` por SSH (evidencia indirecta); retención de 7 días.
- **Hallazgos menores del PR #48** (no bloquean): las redirecciones de `urllib` que reenvían `Authorization`, el orden
  de la copia de la clave en el runbook y los códigos de salida de SC16 pasan al criterio de T-218 (d) y (e). Los
  saltos de línea del docstring de `autostop.py` son estilo: sin criterio; T-217 toca ese fichero.
- **Lecciones:** con una sola tarea acotada, ningún paso llegó al límite de 60 min: `.harness/ledger.csv` registra cinco
  pasos `ok` entre las 10:41 y las 11:29, 52,5 min en total y 33,6 min el más largo. Se mantiene un mecanismo por tarea
  y medir antes.
- **Propuestas sin alta** (no aprobadas aún, del sprint 9): tests herméticos frente a `MLFLOW_TRACKING_URI` y
  `bench score` con los motivos de entorno. Sin altas nuevas.

## Para el usuario: cerrar T-162

Hay que **relanzar `gpu-image`**: la única imagen publicada (run 46903031349, 2026-12-02, ea68655) es anterior a T-220,
y T-220 cambia `src/padel/gpuq/` y `docker/runpod_start.sh`, que se copian en la imagen. Pasos según el runbook
(`GPU_EXECUTION.md`) y T-162; las órdenes de los pasos 3 y 4 no se han ejecutado en un pod:

1. GitHub → Actions → `gpu-image` → Run workflow sobre `main`; esperar a verde. Conviene usar en la plantilla la
   etiqueta `padel-gpu:<sha>` de ese run en vez de `:latest`, por si RunPod reutiliza una imagen ya descargada.
2. Actualizar el Mac (`~/padel-ops`: `main` al día y `pip install -e .`), Tailscale conectado, `rsync` de Homebrew, y
   Start del pod (no `locked`). Si RunPod avisa de que cambiar la imagen borra `/workspace`, parar y reportarlo.
3. En el pod, comprobar la imagen nueva: `grep BASE_URL /opt/padel/src/padel/gpuq/runpod.py` debe dar
   `https://api.runpod.io/v2`; `/root/.ssh/padel_deploy_key` debe tener modo 600, y `git fetch` en
   `/workspace/padel/repo` debe funcionar.
4. `GET` con la **clave del pod**, sin imprimirla (la sesión SSH no hereda el entorno). Debe dar 200:

   ```bash
   export $(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=')
   printf 'Authorization: Bearer %s' "$RUNPOD_API_KEY" | curl -s -o /dev/null -w '%{http_code}\n' -H @- \
     "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"
   ```

   Con 403: ir a «Si falla» del paso 6.
5. Desde el Mac, `gpuq remote submit` de un `nvidia-smi` y `gpuq remote fetch`, anotando el valor de `REMOTE_GPUQ`
   usado; leer `/workspace/padel/queue/config.json` por SSH.
6. No enviar nada durante `GPUQ_IDLE_STOP_MINUTES` (15) y mirar la consola de RunPod: `EXITED`, hora de la parada y que el
   coste baje al del disco. Anotar el retardo. Al volver a arrancar, `queue/autostop.json` puede traer `stopped_at`; si
   el contenedor murió antes de escribirlo, no lo tendrá y la prueba es la consola.
   **Si falla** (403 o pod encendido pasada media hora): leer `last_error` de `autostop.json` y
   `/var/log/gpuq-autostop.log`, **parar el pod a mano** y reportarlo. La clave personal no entra en el pod.
7. Subir un vídeo con `gpuq remote push` y, una semana después y con el pod arrancado, comprobar que se borró (hasta
   T-217, una subida de más de 15 min puede cortarse). T-162 la cierra el usuario.

## Sprint 11 (2026-12-03 → 2026-12-10)

**Objetivo:** que el pod sirva para trabajo real sin cortes ni fugas evitables, y medir los fallos de los eventos de
pelota antes de tocar el algoritmo. Sin GPU ni datos.

La limitación a una sola tarea era una decisión del usuario para el sprint 10; no consta otra para el 11.

Orden:
1. T-217 (subidas y `padel detect` como actividad): sin ella se cortan las subidas largas al pod (T-134, T-140). La
   prueba real de T-162 no la espera.
2. T-218 (endurecimiento, con (d) y (e) nuevos): después de T-217 y **sin solape** (pueden coincidir en `remote.py`,
   `runpod_start.sh` y `GPU_EXECUTION.md`): no se diseña hasta que T-217 esté mergeada.
3. T-222 (medir bordes, posición fija, pelota vecina y reflejos): sólo scripts; desbloquea T-223. Independiente de
   las otras dos: puede adelantarse si se bloquean.

Fuera, con motivo:
- T-219: elegible, pero junta dos mecanismos (grado del cúbico y tope) con seis condiciones; hay que dividirla antes, y
  conviene con el script de T-222 ya mergeado.
- T-216: `[~]` sin cambios. T-223 y T-224 esperan a T-222.
- T-162 y T-221 (`#human`), T-134, T-135, T-140 (dependen de T-162): sin cambios de etiquetas.
- El resto de `#human`, `#data` y `#hold`: sin cambios.
