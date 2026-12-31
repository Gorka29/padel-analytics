# Ejecución remota en GPU (Mac mini → pod de RunPod con RTX 4090)

Estado: **código hecho (T-161, T-206, T-214, T-220); despliegue real hecho a medias (T-162: falta repetir la
parada por inactividad con la API v2)**. Este documento no instala ni lanza nada. Las secciones del PC con la RTX 3080 en WSL2 son el plan aplazado (ADR-015).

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
gpuq remote push <vídeo>    ──rsync─▶ data/own/<upload-id>/ (retención 7 días); marcador queue/activity/<id>.json
                                       mientras sube (cuenta como actividad, T-217)
remote_detect.sh <job_dir>  ──push + submit──▶ `padel detect` como trabajo de la cola (T-217): un trabajo de GPU
                                       a la vez, presupuesto y actividad; sondea `status`, `fetch` del resultado
                                       gpuq autostop: cola vacía N min → API v2 de RunPod → pod parado (confirmado con un GET)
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
  el semanal es opcional. Desde T-285 hay además un **tope total obligatorio** (`GPUQ_TOTAL_BUDGET_EUR`,
  `total_budget_eur`): suma el `eur` de **todas** las filas de `ledger.csv`, sin reinicio por día ni semana, y se
  comprueba antes que el diario y el semanal (esperar no lo arregla). Antes de reclamar un trabajo se reserva su
  coste máximo: si no cabe, queda en `pending` con `blocked.json` y el motivo (`total_budget`,
  `exceeds_total_budget`, `daily_budget`…). Tarifa, tope diario y tope total no tienen valor por defecto: sin ellos
  el worker no ejecuta nada y sale con código 2 (falla cerrado). Un **ledger perdido** tampoco pone el gasto a cero:
  si `ledger.csv` falta o está vacío y en `done/`, `failed/` o `cancelled/` hay algún trabajo que pudo gastar
  (`gpu_minutes` > 0 o `result.json` ilegible), el worker no reclama nada, el error nombra `ledger.csv` y la CLI
  sale con 2; hay que restaurar el fichero (ADR-016). `gpuq status` (texto y JSON) muestra el gasto y el tope totales.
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

## PC con la RTX 3080: Windows nativo (ADR-032, 2026-12-17)

El PC del usuario se usa para B-01 y B-03 **sin WSL2 y sin `gpuq`**: OpenSSH de Windows con el puerto 22 abierto
sólo a Tailscale (`100.64.0.0/10`), acceso sólo con la clave del Mac (contraseña desactivada) y el PC sin suspensión
enchufado. Un trabajo a la vez lo lanza un script de `scripts/pipeline/` (T-272). Las opciones A/B/C siguientes
quedan como referencia si algún día se despliega `gpuq` en el PC.

Las medidas largas de **CPU** sí usan el WSL2 del PC, por `scripts/pipeline/pc3080_cpu.py` y con el mismo cerrojo (T-319, ADR-050).
Se pueden lanzar a cualquier hora, con duración máxima obligatoria. Esa decisión del usuario no se extiende a los trabajos de GPU.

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

**El ledger no cuenta el tiempo ocioso del pod, ni el arranque ni la preparación** (descargas, instalación,
compilación de TensorRT antes de que empiece un trabajo). Por eso los topes se configuran **por debajo** del máximo
real que se quiere autorizar. Para T-140 (WASB 576×1024 en RunPod): `GPUQ_DAILY_BUDGET_EUR=14` y
`GPUQ_TOTAL_BUDGET_EUR=35` frente a un máximo aprobado de 15 € al día y 40 € en total. El tope total incluye todo
el histórico del ledger del volumen (T-162, T-227…), no sólo lo nuevo.

## Runbook de despliegue (T-162)

Lo hace una persona; el código está en T-214 y T-220 (ADR-020).

**Requisitos del Mac:**
- App de **Tailscale conectada** a la misma tailnet que el pod (sin ella `ssh root@padel-gpu` no resuelve).
- **`rsync` de Homebrew** (`brew install rsync`): el de macOS (`openrsync`) no admite `-s` y `gpuq remote fetch`/`push`
  salen con código 4 y ese mensaje.
- Una **copia aparte del repo** (p. ej. `~/padel-ops`, en `main`) con su venv de **Python ≥ 3.11** y `pip install -e .`;
  desde ahí se ejecuta `gpuq remote …` con el fichero de configuración remota (no versionado).

1. **Imagen.** Disparar a mano el workflow `gpu-image` (GitHub Actions, `workflow_dispatch`): publica
   `ghcr.io/<owner>/padel-gpu:<sha>` y `:latest` (`docker/Dockerfile.gpu`, que instala `gpuq`). Sin secretos en la
   imagen.
2. **Plantilla del pod.** Imagen anterior (privada: en «Container Registry Auth» de RunPod, un token de GitHub de
   **sólo `read:packages`**); GPU RTX 4090 (reserva: RTX A5000); **disco de contenedor 30 GB**, el **Network Volume
   `padel-data` (50 GB, US-IL-1) en `/workspace`** y **sin «Volume disk»**; sin puertos expuestos (SSH sólo por
   Tailscale; MLflow 5000 sólo dentro de la tailnet). `/workspace` es MooseFS (`fuse`) y ADR-016 (enmiendas de T-220
   y T-227) lo acepta en la fase 0 **sólo con un pod y un worker**: nunca dos pods sobre la misma cola (antes de
   arrancar otro pod sobre `padel-data`, termina el que lo usaba; pararlo no basta). Detalle en «Pod sobre Network
   Volume (T-227)». `gpuq` seguirá avisando por el sistema de ficheros de red. El disco de contenedor se vacía al
   parar el pod; `/workspace` no.
   **No bloquees (`locked`) el pod en la consola:** la parada por la API fallaría y se reintentaría para siempre.
   Variables:

   | Variable | Valor |
   |---|---|
   | `TS_AUTHKEY` | `{{ RUNPOD_SECRET_tailscale_authkey }}` (secreto de RunPod) |
   | `SSH_PUBLIC_KEY` | clave pública del Mac |
   | `GPUQ_EUR_PER_GPU_HOUR` | tarifa real del pod en € (sin ella el worker no reclama nada) |
   | `GPUQ_DAILY_BUDGET_EUR` | `4` (ADR-015: sólo GPU; el almacenamiento del volumen no cuenta) |
   | `GPUQ_TOTAL_BUDGET_EUR` | obligatorio (T-285): tope en € sin reinicio, suma **todo** el `ledger.csv`; valor = gastado hasta hoy (`gpuq remote status`) + lo autorizado, por debajo del máximo real (el ledger no cuenta el pod ocioso); sin él el worker no reclama nada |
   | `GPUQ_WEEKLY_BUDGET_EUR` | opcional |
   | `GPUQ_IDLE_STOP_MINUTES` | minutos con la cola vacía antes de parar (30 si falta o es inválido) |
   | `GPUQ_ACTIVITY_TTL_MINUTES` | caducidad en minutos de un marcador de subida (entre 1 y 360; 120 si falta, con aviso si es inválido). 120 es un supuesto, no una medida: 10 GB a 20 Mbit/s son ~67 min; para una subida mayor, súbelo |
   | `GPUQ_REPO` | `/workspace/padel/repo` (por defecto) |
   | `GPUQ_OWN_DATA_DIR` | `/workspace/padel/data/own` (por defecto) |
   | `RUNPOD_API_KEY` | sólo si el pod no trae la suya: `{{ RUNPOD_SECRET_runpod_api_key }}` (clave limitada al pod) |

   RunPod inyecta `RUNPOD_POD_ID` y una `RUNPOD_API_KEY` limitada al pod: **la API key personal no entra en el
   pod**. En el Mac, `configs/remote.env` (ignorado por git) lleva `RUNPOD_HOST`, `RUNPOD_USER`,
   `RUNPOD_SSH_KEY`, `REMOTE_DIR` y, si se usa, `REMOTE_GPUQ`; se parte de `configs/remote.env.example`.
   `REMOTE_GPUQ` debe ser una **ruta absoluta**: `REMOTE_GPUQ=/opt/conda/bin/gpuq` (esa ruta existe en el pod, T-162); el
   `PATH` de una sesión SSH puede no incluir el de conda. De T-162 consta que existe y que `gpuq remote status`
   respondió; no consta el valor de `REMOTE_GPUQ` que se usó.

   Las sesiones SSH no heredan el entorno de la plantilla. Al arrancar, `gpuq config-sync` copia a
   `queue/config.json` las rutas, el presupuesto y la inactividad recibidos (sólo claves ausentes, sólo valores
   válidos, sin valores por defecto ni secretos). Precedencia: **el entorno de la plantilla manda** en el worker y en
   `autostop` (y gana sobre el fichero cuando existe); editar `config.json` sólo cambia lo que ven las sesiones SSH
   (`gpuq remote status`). Para bajar un tope (presupuesto, inactividad) cambia la plantilla **y** `queue/config.json`
   (o bórralo) y reinicia el pod; si sólo editas el fichero, `status` mostrará un tope que el worker no aplica.
3. **Repositorio en el pod.** El repo es privado: genera en el pod una **clave de despliegue de sólo lectura**
   (`ssh-keygen -t ed25519 -N '' -f /workspace/padel/deploy_key`), añade la pública en GitHub (Deploy keys, sin
   escritura), **copia la clave** con `install -d -m 700 /root/.ssh` e
   `install -m 600 /workspace/padel/deploy_key /root/.ssh/padel_deploy_key` y **después** clona con
   `git clone -c core.sshCommand="ssh -i /root/.ssh/padel_deploy_key -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=/workspace/padel/known_hosts -o StrictHostKeyChecking=accept-new" <url> /workspace/padel/repo`
   (el `UserKnownHostsFile` es el mismo del volumen que fija `setup_deploy_key`, así el primer clon y los `fetch` posteriores comparten `known_hosts`). `/workspace` es MooseFS e ignora `chmod`
   (la clave queda `0666` y SSH la rechaza): en cada arranque `docker/runpod_start.sh` copia
   `/workspace/padel/deploy_key` a `/root/.ssh/padel_deploy_key` con modo 600 y fija `core.sshCommand` del repo con esa
   copia (`known_hosts` se guarda en `/workspace/padel`, porque `/root/.ssh` se vacía al parar). Los trabajos crean
   `worktrees/<sha>` a partir del clon (`git fetch origin <sha>` si el commit no está). Un trabajo debe llevar
   `commit` con el SHA completo (40 hex, publicado en `origin`): `gpuq remote submit` lo exige, y `job.json` **no admite
   `name`**.
4. **Prueba de humo (T-162).** (a) comprobar que el pod tiene `RUNPOD_POD_ID` y `RUNPOD_API_KEY` y que la API v2
   (`GET https://api.runpod.io/v2/pods/{id}` y `POST https://api.runpod.io/v2/pods/{id}/action` con
   `{"action": "stop"}`, constante `BASE_URL` en `runpod.py`) responde **con la clave del pod**, no con la personal
   (constancia de T-162: el `GET` con la clave del pod desde el pod devolvió 200; el 2xx del `POST` **no se observó**,
   se infiere de la pausa del pod; si da 403, `autostop.json` trae `last_error` con «sin permisos»: para el pod a mano
   y repórtalo); (b) `gpuq remote status` muestra el presupuesto; (c) enviar un trabajo `nvidia-smi`
   (`gpuq remote submit`) → termina en `done/`; (d) `gpuq remote fetch <id>` trae `job/result.json` y `out/`;
   (e) hay una fila en `ledger.csv`; (f) el pod se para solo tras `GPUQ_IDLE_STOP_MINUTES` sin trabajo
   (la prueba es el pod en pausa en la consola de RunPod **más** `stop_requested_at` en `autostop.json`, que se
   escribe antes del `POST` y `gpuq status` muestra al rearrancar; `stopped_at` no se espera: el `POST` mata el
   contenedor antes del `GET` de confirmación); (g) un vídeo subido con `gpuq remote push` se borra a los 7 días.

Antes de cambiar `GPUQ_TOTAL_BUDGET_EUR` en la plantilla: el total suma **todo** el histórico del ledger, así que el
valor es «gastado hasta hoy (`gpuq remote status`, línea `total:`) + lo autorizado para el trabajo nuevo».

Supuestos que conviene conocer: un pendiente bloqueado por presupuesto (`blocked.json`) no mantiene el pod
encendido (el pod parado no cobra GPU y no puede ejecutarlo hasta otro día); con el pod parado nadie borra, así
que una grabación puede pasar de 7 días en el volumen si el pod no arranca (el barrido corre al arrancar).

**Límites conocidos (revisión de T-214).**
- **Subidas y detección como actividad (T-217).** `gpuq remote push` crea `queue/activity/<id>.json` antes del
  `rsync` y lo retira al acabar (también si falla). Mientras haya un marcador vigente, `autostop` no cuenta
  inactividad; al retirarse o caducar empieza a contar **otra** inactividad entera (`GPUQ_IDLE_STOP_MINUTES`). La
  caducidad (`GPUQ_ACTIVITY_TTL_MINUTES`, 120 por defecto) la pone el pod, no el cliente: un marcador ilegible, de
  más de 4 KiB, con hora futura o que no sea un fichero normal cuenta como ausente. `remote_detect.sh` sube con
  `push` y envía `padel detect` **como trabajo de la cola**, así que cuenta como trabajo (`running/`, `pending/`).
  Un `padel detect` tecleado **a mano** en el pod **sigue sin contar** (y el invariante «Un trabajo de GPU a la
  vez» lo prohíbe): envíalo siempre como trabajo.
- Residuales de T-217: (1) un cliente que muere deja el pod encendido como mucho caducidad + inactividad (150 min
  por defecto, más un tick) desde el inicio de la subida; ese tiempo **no entra en el ledger**. (2) Una subida más
  larga que la caducidad queda protegida caducidad + inactividad y después puede cortarse (falla con 3).
  (3) Un marcador creado después de la segunda comprobación de `autostop`, o con un `stop` ya aceptado y sin
  confirmar, no evita la parada. (4) Un salto del reloj del pod hacia delante caduca antes el marcador; hacia
  atrás lo deja en el futuro (ausente) hasta alcanzarlo. (5) El trabajo de detección usa el clon del pod: un
  commit sin publicar falla con el mensaje del worktree. (6) `padel detect` aún no existe (T-033): lo verificado
  aquí usa un `padel` falso, no el pod real. (7) Si el `submit` de `remote_detect.sh` lo acepta el pod y la conexión
  cae antes de guardar `gpuq_id` en `job.json` (o si lanzas dos ejecuciones a la vez sobre el mismo `job_dir`),
  relanzar vuelve a enviar y se cobra dos veces. Antes de relanzar tras un fallo de conexión mira
  `gpuq remote status` y cancela con `gpuq remote cancel <id>` el trabajo duplicado (el script lo avisa en sus mensajes de error de envío).
  (8) El sondeo de `remote_detect.sh` no tiene tope de duración: con el worker muerto (`pending` sin motivo) o
  `status --json` ilegible el bucle no acaba (`max_gpu_minutes` sólo cuenta en ejecución y la retención borra el
  vídeo, no el trabajo), y un `pending` reclamable cuenta como actividad, así que el pod sigue encendido. Si el
  sondeo no avanza, cancela el trabajo y repara el worker.
- Un 2xx de la API de parada no basta: `autostop` sólo queda `stopped` (con `gpu.lock` retenido) tras un `GET` que
  muestre `status = EXITED`; si no, **reintenta hasta confirmar** (60 s hasta 15 min, sin abandonar, con el lock
  suelto entre intentos). Residual: un trabajo enviado entre un `stop` aceptado y la parada real puede reclamarse y
  caer con el pod; se recupera al arrancar como huérfano y se cobra lo vivido. Cuánto tarda el pod en pasar a
  `EXITED` se mide en T-162.
- **Constancia de la parada (T-225).** `stop_requested_at`, `reason` e `idle_minutes` se escriben antes del `POST`
  y sobreviven al rearranque; «parada solicitada» no es una confirmación (el proceso pudo morir entre la escritura y
  el `POST`) y manda la consola de RunPod. Si el `GET` llegó a tiempo con `RUNNING` y el pod murió después, queda un
  `last_error` («el pod sigue en marcha») de una parada que sí ocurrió.
- Una clave del pod sin permiso (403) deja un reintento cada 15 min indefinido y el pod encendido: mira `last_error`
  en `autostop.json` y para el pod a mano.
- **Secretos fuera de todo `environ` (T-218).** `docker/runpod_start.sh` se re-ejecuta una vez sin `RUNPOD_API_KEY`
  ni `TS_AUTHKEY` y se los pasa a sí mismo por el descriptor 3 (variables de shell **no exportadas**); `autostop`
  recibe la clave por stdin en cada relanzado (`gpuq autostop --api-key-stdin`). Así ni el worker, ni `autostop`, ni
  `tailscaled`, ni `mlflow`, ni el bash raíz las tienen en `/proc/<pid>/environ` y un trabajo no las encuentra
  (`tests/test_start_secrets.py`; el barrido de `/proc` sólo corre en Linux, en CI). Residuales **descartados**, con
  quién puede leerlos: (1) la memoria de bash y de `autostop`: la leen `ptrace` o `/proc/<pid>/mem` del mismo
  usuario, es decir, **root** (los trabajos corren como root; evitarlo exigiría otro usuario); (2) procesos que no
  arranca el script (un init de RunPod como PID 1, la terminal web o `docker exec`): los lee cualquier trabajo, que es
  root; (3) el argv de `tailscale up --authkey=…` (unos segundos, antes de que exista el worker); (4) el `printf`
  del arranque que alimenta el descriptor 3 (instantes, antes del worker). Comprobación de una persona en T-162, sin
  imprimir valores: `tr '\0' '\n' </proc/1/environ | cut -d= -f1 | grep -xE 'RUNPOD_API_KEY|TS_AUTHKEY'` no debe
  imprimir nada; si imprime, el init es ajeno y el residual es real: los trabajos deben ser de confianza. Los valores
  de los dos secretos no pueden llevar saltos de línea. Tras desplegar, comprueba que `gpuq remote status` no avisa de
  parada por inactividad desactivada.
- **`fetch` con `--safe-links` (T-218).** Un enlace simbólico del resultado (`out/`, `job/`) que apunta fuera del árbol
  recibido no se crea en el Mac (sin error, código 0); un enlace relativo interno se conserva y uno absoluto, aunque
  apunte a algo interno, tampoco se crea. Medido con rsync 3.5.2 (Homebrew): ver `docs/progress/T-218.md`. No se
  aplica a la subida (`gpuq remote push`: omitiría sin error un vídeo dado como enlace). Los enlaces creados por un
  `fetch` anterior no se borran.
- **Redirecciones (T-218).** El cliente de RunPod no sigue ninguna redirección (3xx): da `RunPodError` y la parada no
  se da por confirmada; un 3xx legítimo de RunPod deja `last_error` en `autostop.json` y se reintenta. Las acciones de
  GitHub Actions de `.github/workflows/` van fijadas por SHA (`tests/test_workflow_pins.py`) y no reciben parches
  solas: actualizarlas es una tarea manual.
- Un trabajo con `commit` importa el `padel` de `<worktree>/src` (se antepone a `PYTHONPATH`); si el commit no
  tiene `src/`, importa el instalado.

## Pod sobre Network Volume (T-227)

Es la forma de desplegar desde el 2026-12-12: T-227 movió el pod a `padel-data` y ADR-016 (enmienda de T-227) lo
acepta con un pod y un worker. Origen: enmienda de ADR-015 del 2026-12-03. Evidencia completa en
`docs/progress/T-227.md`.

**Medido en T-227 (2026-12-12),** con la imagen `padel-gpu:68b43dbaedf7151b2b3b7bade60daf05c21c0d6d` en una RTX 4090:
- **Montaje:** `/workspace` es `mfs#us-il-1.runpod.net:9421` (`fuse`), el log de RunPod dice `Network volume …
  mounted at /workspace (read-write)`.
- **`fscheck`:** tres ejecuciones seguidas, con el worker y `autostop` en marcha y la cola vacía: `flock`, `rename` y
  `replace` en OK y código 0. Imprime el aviso de `fuse`; es esperado.
- **Prueba de humo de T-162 (b)–(f):** en verde. En (f) el pod quedó en pausa solo y `autostop.json` trae
  `stop_requested_at`; el `POST` 2xx se infiere y el `GET` con `EXITED` no se observa (el `POST` mata el
  contenedor). Con la enmienda del criterio (4)(f) de T-227 (2026-12-13) esto basta; el `GET` se mide en T-162. **Parado, la consola marca
  el pod a 0,00 $/h**: el Network Volume se factura aparte, como almacenamiento (~3,5 $/mes), no como GPU.
- **Stop/Start:** al dar Start, la GPU de esa máquina ya no estaba libre y RunPod ofreció **migrar**. No se acepta
  la migración automática (dejaría el pod parado enganchado a `padel-data`): **termina el pod y despliega otro desde
  la plantilla sobre `padel-data`**. Con eso se conservaron `/workspace` (repo, cola, `ledger.csv`, `autostop.json`,
  clave de despliegue, `known_hosts`, `ssh_host_keys/`), el nodo de Tailscale `padel-gpu` con la misma IP y la
  huella SSH: `ssh root@padel-gpu` entró sin aviso.
- **Observación:** con trabajos de segundos, la parada por inactividad puede llegar `GPUQ_IDLE_STOP_MINUTES` después
  de arrancar el pod y no de acabar el trabajo (un trabajo que cae entre dos ticks de `autostop` no reinicia la
  cuenta). Con trabajos de minutos no ocurre.

Cómo se opera:

- **Plantilla.** `padel-gpu` con el Network Volume `padel-data` (US-IL-1) montado en `/workspace` y
  **sin** «Volume disk». El centro de datos del volumen fija dónde puede arrancar el pod.
- **GPU.** RTX 4090; si no hay, la RTX A5000 de reserva (ADR-015). Si no hay ninguna libre en US-IL-1, no se mueve
  nada: se sigue en el pod actual y se reintenta más tarde (no se cambia de centro de datos ni de volumen).
- **Un solo pod por cola.** Termina el pod que use `padel-data` antes de arrancar otro sobre él (por ejemplo, al
  pasar de la 4090 a la A5000); pararlo no basta. Un `fscheck` OK **no** autoriza dos pods: ADR-016 sólo acepta un
  pod y un worker, y la prueba es entre dos procesos del mismo pod.
- **Si un Start ofrece migrar.** No aceptes la migración automática: termina el pod y despliega otro desde la
  plantilla sobre `padel-data` (sin trabajos en `running/` ni subidas en curso al terminarlo). `/workspace`, el nodo
  de Tailscale y la huella SSH se conservan porque viven en el volumen (medido en T-227).
- **Pasos para mover el pod, en este orden** (los que siguió T-227 desde el «Volume disk»; sirven para volver a
  mover la cola a otro almacenamiento; detalle y criterios en T-227 del `ROADMAP.md`):
  1. Salvar el pod anterior antes de pararlo: cola sin trabajos ni subidas, `queue/ledger.csv`, resultados y
     `/workspace/mlruns` copiados fuera. Después se para, se quita su nodo de Tailscale y no se vuelve a arrancar.
  2. Crear el pod nuevo desde la plantilla con `padel-data`, único sobre el volumen y sin enviar trabajos; copiar
     `ledger.csv` a su `queue/` antes del primero.
  3. Comprobar el montaje y ejecutar `fscheck` en el pod nuevo:
     `grep ' /workspace ' /proc/self/mounts` (debe ser el volumen de red, no el disco del contenedor) y
     `/opt/conda/bin/gpuq fscheck --root /workspace/padel/queue`. Cada prueba (`flock`, `rename`, `replace`) dice OK o
     FALLO; el código es 0 sólo con las tres en OK. No toca trabajos ni ledger y puede correr con el worker en
     marcha. Un `fscheck` matado con `SIGKILL` deja `.fscheck-XXXX` en la raíz: la cola no lo mira; bórralo a mano.
  4. Clave de despliegue y clon del repo en el volumen, prueba de humo de T-162 y un Stop/Start para ver si el
     `/workspace` se conserva y el Mac no se queja de la huella.
  5. Sólo con 1–4 en verde, terminar el pod anterior. Si 3 o 4 fallan, parar el pod nuevo, copiar su `ledger.csv` de
     vuelta y seguir en el anterior.
- **Huella SSH (T-226, T-256).** La imagen sale **sin** claves de host (se borran en el `RUN` del `apt-get`). El
  contenedor es nuevo en cada Start; `docker/runpod_start.sh` (`setup_host_keys`) reinstala en `/etc/ssh` (modo 600)
  las de `$REMOTE_DIR/ssh_host_keys/`. El primer arranque sobre un volumen sin ese directorio las **genera** (ed25519,
  ecdsa y rsa, comentario `padel-gpu-host`), las guarda y las instala. Si no hay claves guardadas ni se pueden
  guardar (volumen raro, disco lleno), el pod arranca con **claves temporales** en `/etc/ssh` y avisa: la huella
  cambia en el próximo arranque y el Mac lo dirá (falla `BatchMode`); se arregla con el runbook de abajo. Para el
  pod nuevo, quita la huella antigua en el Mac (`ssh-keygen -R padel-gpu`) y acepta la nueva a mano **una sola
  vez**, comparándola con `ssh-keygen -lf` en la consola del pod. Medido en T-227: tras terminar el pod y desplegar
  otro sobre `padel-data`, el Mac no se quejó (misma huella, guardada en el volumen).
- **Riesgo asumido.** Las claves privadas de host están en `$REMOTE_DIR/ssh_host_keys/` con modo 0666 (MooseFS ignora
  `chmod`): las lee cualquier proceso del pod (los trabajos ya son root) y quien monte el volumen. Para rotarlas,
  borra ese directorio y haz Stop/Start (con la imagen nueva: ver «Rotar las claves de la imagen antigua»). Hallazgo
  de T-227, **resuelto por T-256**: la clave ed25519 guardada llevaba el comentario `root@buildkitsandbox`, es decir, se generó
  al construir la imagen y todo pod creado con esa imagen compartía la misma clave privada de host. La imagen antigua
  la sigue teniendo en su capa y el volumen actual la conserva hasta rotarla. La visibilidad del paquete `padel-gpu`
  de GHCR no está medida aquí: compruébala en GitHub (Packages → `padel-gpu`), no la des por privada.
- **Rotar las claves de la imagen antigua** (T-256), en este orden:
  1. Publicar la imagen nueva (workflow `gpu-image`, a mano) y poner su tag en la plantilla `padel-gpu`. **Antes** de
     borrar nada: con la imagen antigua, borrar `ssh_host_keys/` volvería a guardar las claves de la imagen.
  2. Con la cola sin trabajos en `running/` ni subidas en curso, borrar `/workspace/padel/ssh_host_keys/` en el pod.
  3. Stop/Start (si ofrece migrar, la regla de «Si un Start ofrece migrar»: terminar y desplegar desde la plantilla
     sobre `padel-data`).
  4. En la consola web del pod: `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`; la huella es nueva y el
     comentario es `padel-gpu-host`, no `root@buildkitsandbox`.
  5. En el Mac: `ssh-keygen -R padel-gpu` (y la IP de Tailscale si se usó alguna vez), `ssh root@padel-gpu`, comparar
     la huella que ofrece con la del paso 4 y aceptarla **una sola vez**. Un segundo Stop/Start no debe volver a
     preguntar.
- **Qué bastaba para enmendar ADR-016 (cumplido en T-227, enmienda del 2026-12-12).** Todo esto, con la salida literal en
  `docs/progress/T-227.md`: `fscheck` en el pod de GPU nuevo, único sobre `padel-data`, con su worker en marcha y sin
  trabajos; `/workspace` sobre el volumen de red en `/proc/self/mounts` y el SHA de la imagen; tres ejecuciones
  seguidas con las tres pruebas en OK. Un solo FALLO o una salida parcial no basta. Alcance: el volumen `padel-data`
  de US-IL-1 con un pod y un worker. `fscheck` **no** prueba `flock` entre pods, un corte a mitad de escritura ni la
  concurrencia: es el riesgo que T-220 ya asume con el mismo MooseFS.
