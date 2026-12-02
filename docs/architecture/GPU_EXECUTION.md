# Ejecución remota en GPU (Mac mini → pod de RunPod con RTX 4090)

Estado: **código hecho (T-161, T-206, T-214); despliegue real pendiente (T-162)**. Nada instalado ni lanzado en
ninguna máquina ni pod. Las secciones del PC con la RTX 3080 en WSL2 son el plan aplazado (ADR-015).

> **Actualización 2026-12-02 (T-214, ADR-020):** el host de la cola es el **pod de RunPod** (RTX 4090,
> presupuesto inicial de 4 €/día, grabaciones propias autorizadas en el volumen del pod). Donde el diagrama
> dice «PC (WSL2)» léase «pod». El Mac opera la cola con `gpuq remote …` (SSH/rsync sin shell local); el pod
> ejecuta el worker, se para solo por inactividad y borra las grabaciones propias a los 7 días. El PC con la
> 3080 y las opciones de red A/B/C de abajo quedan **aplazados**.

## Objetivos

Desde el Mac mini, sin sentarse delante del PC:
- sincronizar el código;
- transferir datasets;
- lanzar inferencias y entrenamientos;
- monitorizar la GPU;
- recuperar resultados;
- registrar experimentos;
- cancelar y reanudar trabajos;
- tener una cola, con **un solo trabajo de GPU a la vez**.

## Principios

1. **Sin demonios ni servicios nuevos en el anfitrión** salvo los imprescindibles, y siempre en el espacio del
   usuario: venv, `systemd --user` o `tmux`. Nada en Windows sin autorización.
2. **Reproducible por commit.** Un trabajo referencia un SHA de git, no "lo que hay en la carpeta". Los cambios
   sin commit sólo se permiten en modo `dev` y quedan registrados como `dirty` con su diff.
3. **Scripts deterministas, no agentes, para la mecánica.** Los agentes deciden *qué* experimento lanzar; la cola
   lo ejecuta.

## Componentes

```
Mac mini                                         Pod de RunPod (REMOTE_DIR=/workspace/padel)
────────                                         ────────────────
gpuq remote submit job.json ──ssh──▶ $REMOTE_DIR/queue/pending/<id>/job.json
gpuq remote status / logs   ──ssh──▶ worker (1 proceso, flock $REMOTE_DIR/queue/gpu.lock)
gpuq remote cancel <id>     ──ssh──▶   └─ ejecuta en su propio process group, en worktrees/<sha>
gpuq remote fetch <id>      ◀─rsync─ queue/done/<id>/ y queue/runs/<id>/out/ (los ckpt/ no se traen)
gpuq remote push <vídeo>    ──rsync─▶ data/own/<upload-id>/ (retención 7 días)
                                       gpuq autostop: cola vacía N min → API de RunPod → pod parado
MLflow server (Mac)  ◀─HTTP── el trabajo registra parámetros, métricas y artefactos
                              nvidia-smi --query-gpu … -l 1 → gpu.csv (por trabajo)
```

### Cola `gpuq` (implementada en T-161, local; despliegue en T-162; diseño: `docs/designs/T-161.md`, ADR-016)

- **Estado en el sistema de ficheros:** `pending/ → running/ → done/ | failed/ | cancelled/`. Un directorio por
  trabajo con `job.json` (comando, commit, dataset, prioridad, `max_gpu_minutes`, `resume_from`; JSON y no YAML
  para no añadir dependencias).
- **Worker único** con `flock`: garantiza un trabajo de GPU a la vez. Lanza el trabajo con
  `setsid`, para poder cancelar el grupo de procesos completo.
- **Cancelación:** `SIGTERM` al grupo y, tras 60 s de gracia, `SIGKILL`. Estado `cancelled` con los logs
  conservados.
- **Reanudación:**
  - los entrenamientos guardan checkpoint por época en `~/padel/runs/<id>/ckpt/`;
  - `gpuq resume <id>` crea un trabajo nuevo con `resume_from`;
  - las inferencias largas se trocean por segmentos idempotentes, saltando los ya hechos.
- **Presupuesto (ADR-015/016):** cada trabajo declara `max_gpu_minutes` y el worker lo mata al superarlo. El gasto
  se anota en `ledger.csv` en € (minutos × tarifa del día) y el límite principal es **diario en €** (4 €/día);
  el semanal es opcional. Antes de reclamar un trabajo se reserva su coste máximo: si no cabe, queda en `pending`
  con `blocked.json` y el motivo. Tarifa y presupuesto no tienen valor por defecto: sin ellos el worker no
  ejecuta nada y sale con código 2 (falla cerrado).
- **Errores:**
  - código de salida + últimas 200 líneas en `result.json`;
  - un OOM de CUDA se clasifica como `oom` y sugiere reducir el batch;
  - no reintenta automáticamente más de una vez.
- **Monitorización:** `nvidia-smi` en CSV cada segundo durante el trabajo (VRAM, utilización, temperatura,
  potencia). `gpuq top` resume el último minuto.

### Sincronización

| Qué | Cómo |
|---|---|
| Código | `git fetch` + `git checkout <sha>` en un worktree por trabajo (`~/padel/worktrees/<sha>`), para no pisar trabajos en curso |
| Entornos | `uv` o `pip` con lockfile; venv por hash del lockfile y cacheado |
| Datasets | `rsync -a --partial --checksum` del Mac a `~/padel/data` **dentro del ext4 de WSL** (no `/mnt/c`, que es lento). Manifiesto con SHA-256 por fichero |
| Resultados | `rsync` de vuelta + registro en MLflow |
| Modelos | MLflow artifacts en el Mac. Los motores TensorRT se generan **en el PC** (no son portables) y se cachean por GPU + versión de TRT |

## Red: Tailscale + SSH hacia WSL2

WSL2 tiene su propia IP virtual. Hay tres opciones, todas **[requiere autorización]**:

| Opción | Ventajas | Inconvenientes |
|---|---|---|
| A. Tailscale **dentro de WSL2** + `sshd` en WSL | Acceso directo y nombre MagicDNS propio | Instalar paquetes en la distro WSL |
| B. Tailscale en Windows + OpenSSH Server de Windows → `wsl.exe` | No toca la distro | Tocar Windows; comandos a través de `wsl.exe` |
| C. Tailscale en Windows + `netsh portproxy` hacia WSL | — | Frágil: la IP de WSL cambia |

**Recomendación:** A, si el usuario lo autoriza. Hay que comprobar primero qué hay ya instalado (T-160: un
inventario de sólo lectura con `nvidia-smi`, `nvcc --version`, `tailscale status`, versión de WSL y
`.wslconfig`).

### Particularidades de WSL2 a tener en cuenta

- **CUDA en WSL:** usa el driver de **Windows**. No se instala un driver NVIDIA de Linux dentro de WSL.
- **Memoria:** WSL2 limita la RAM por defecto. Con 10–12 GB de VRAM y datasets en RAM puede hacer falta
  ajustar `.wslconfig` **[requiere autorización]**.
- **Suspensión de Windows:** si Windows entra en reposo, la cola se detiene. Política de energía
  **[requiere autorización]**.
- **Actualizaciones de Windows:** reinicios inesperados. La cola debe recuperar los trabajos `running`
  huérfanos al arrancar y marcarlos como `interrupted`, reanudables.

## RTX 3080: límites a respetar

- **VRAM de 10 GB (o 12 GB, por confirmar: Q5).**
  - TrackNet/WASB a 512×288–640×360 y RF-DETR-S/M caben con batch moderado.
  - RF-DETR-L o YOLO-x a 1280 px pueden requerir batch pequeño o acumulación de gradiente.
- **FP16:** Ampere tiene Tensor Cores FP16 y BF16. TensorRT FP16 es el objetivo de inferencia. **INT8** sólo con
  calibración y comprobando la caída de precisión en el benchmark, porque la pelota es muy sensible.
- **Un solo trabajo a la vez:** entrenamiento e inferencia no se solapan. La inferencia en directo tendrá
  prioridad sobre los entrenamientos cuando exista el modo RTSP (preempción con checkpoint).

## RunPod (host de la fase 0)

Los scripts (`scripts/pipeline/*`, `docker/runpod_start.sh`) apuntan a RunPod. **No se lanza ninguna instancia
sin autorización explícita** con presupuesto. El gasto es el de `ledger.csv` (minutos de GPU de trabajo × tarifa
en € declarada en `GPUQ_EUR_PER_GPU_HOUR`); el tiempo del pod sin trabajo (hasta `GPUQ_IDLE_STOP_MINUTES` por
sesión) no entra en el ledger y lo acota la parada por inactividad.

## Runbook de despliegue (T-162)

Lo hace una persona; el código está en T-214 (ADR-020).

1. **Imagen.** Disparar a mano el workflow `gpu-image` (GitHub Actions, `workflow_dispatch`): publica
   `ghcr.io/<owner>/padel-gpu:<sha>` y `:latest` (`docker/Dockerfile.gpu`, que instala `gpuq`). Sin secretos en la
   imagen.
2. **Plantilla del pod.** Imagen anterior; GPU RTX 4090; **volumen de pod (disco local) montado en `/workspace`**,
   no un *network volume* (ADR-016 exige `flock`/`rename` locales; `gpuq` avisa si lo detecta en NFS/FUSE);
   puertos: SSH sólo por Tailscale (no se expone ninguno), MLflow 5000 sólo dentro de la tailnet. Variables:

   | Variable | Valor |
   |---|---|
   | `TS_AUTHKEY` | `{{ RUNPOD_SECRET_tailscale_authkey }}` (secreto de RunPod) |
   | `SSH_PUBLIC_KEY` | clave pública del Mac |
   | `GPUQ_EUR_PER_GPU_HOUR` | tarifa real del pod en € (sin ella el worker no reclama nada) |
   | `GPUQ_DAILY_BUDGET_EUR` | `4` (ADR-015: sólo GPU; el almacenamiento del volumen no cuenta) |
   | `GPUQ_WEEKLY_BUDGET_EUR` | opcional |
   | `GPUQ_IDLE_STOP_MINUTES` | minutos con la cola vacía antes de parar (30 si falta o es inválido) |
   | `GPUQ_REPO` | `/workspace/padel/repo` (por defecto) |
   | `GPUQ_OWN_DATA_DIR` | `/workspace/padel/data/own` (por defecto) |
   | `RUNPOD_API_KEY` | sólo si el pod no trae la suya: `{{ RUNPOD_SECRET_runpod_api_key }}` (clave limitada al pod) |

   RunPod inyecta `RUNPOD_POD_ID` y una `RUNPOD_API_KEY` limitada al pod: **la API key personal no entra en el
   pod**. En el Mac, `configs/remote.env` (ignorado por git) lleva `RUNPOD_HOST`, `RUNPOD_USER`,
   `RUNPOD_SSH_KEY`, `REMOTE_DIR` y, si se usa, `REMOTE_GPUQ`; se parte de `configs/remote.env.example`.
   `REMOTE_GPUQ` debe ser una **ruta absoluta** (p. ej. `/opt/conda/bin/gpuq`): el `PATH` de una sesión SSH puede no
   incluir el de conda (pendiente de comprobar en T-162).

   Las sesiones SSH no heredan el entorno de la plantilla. Al arrancar, `gpuq config-sync` copia a
   `queue/config.json` las rutas, el presupuesto y la inactividad recibidos (sólo claves ausentes, sólo valores
   válidos, sin valores por defecto ni secretos). Precedencia: **el entorno de la plantilla manda** en el worker y en
   `autostop` (y gana sobre el fichero cuando existe); editar `config.json` sólo cambia lo que ven las sesiones SSH
   (`gpuq remote status`). Para bajar un tope (presupuesto, inactividad) cambia la plantilla **y** `queue/config.json`
   (o bórralo) y reinicia el pod; si sólo editas el fichero, `status` mostrará un tope que el worker no aplica.
3. **Repositorio en el pod.** `git clone <url> /workspace/padel/repo` una vez; los trabajos crean
   `worktrees/<sha>` a partir de él (`git fetch origin <sha>` si el commit no está). Un trabajo debe llevar el SHA
   completo (40 hex) y haberse publicado en `origin`.
4. **Prueba de humo (T-162).** (a) comprobar que el pod tiene `RUNPOD_POD_ID` y `RUNPOD_API_KEY` y que el
   endpoint REST de parada (`POST https://rest.runpod.io/v1/pods/{id}/stop`, constante `BASE_URL` en
   `runpod.py`) responde; (b) `gpuq remote status` muestra el presupuesto; (c) enviar un trabajo `nvidia-smi`
   (`gpuq remote submit`) → termina en `done/`; (d) `gpuq remote fetch <id>` trae `job/result.json` y `out/`;
   (e) hay una fila en `ledger.csv`; (f) el pod se para solo tras `GPUQ_IDLE_STOP_MINUTES` sin trabajo
   (`autostop.json` con `stopped_at`); (g) un vídeo subido con `gpuq remote push` se borra a los 7 días.

Supuestos que conviene conocer: un pendiente bloqueado por presupuesto (`blocked.json`) no mantiene el pod
encendido (el pod parado no cobra GPU y no puede ejecutarlo hasta otro día); con el pod parado nadie borra, así
que una grabación puede pasar de 7 días en el volumen si el pod no arranca (el barrido corre al arrancar).

**Límites conocidos (revisión de T-214).**
- La parada por inactividad sólo mira la cola: una subida larga con `gpuq remote push` (tope de 6 h) o un
  `padel detect` lanzado a mano o por `remote_detect.sh` **no cuentan como actividad** y el pod puede pararse a los
  `GPUQ_IDLE_STOP_MINUTES` en mitad. Para trabajo largo, envíalo como trabajo de la cola. Tarea propuesta T-217 (ver `docs/progress/T-214.md`).
- Si la API de parada responde 2xx pero el pod no se detiene, `autostop` queda `stopped` con `gpu.lock`
  retenido (el worker no reclama y el pod sigue cobrando): se comprueba en T-162.
- `RUNPOD_API_KEY` y `TS_AUTHKEY` pueden leerse en `/proc/<pid>/environ` por procesos del mismo usuario; `fetch`
  no usa `--safe-links`; las acciones de GitHub van por tag. Tarea propuesta T-218 (ver `docs/progress/T-214.md`).
- Un trabajo con `commit` importa el `padel` de `<worktree>/src` (se antepone a `PYTHONPATH`); si el commit no
  tiene `src/`, importa el instalado.
