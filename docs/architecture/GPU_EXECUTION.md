# Ejecución remota en GPU (Mac mini → RTX 3080 en WSL2)

Estado: **diseño**. Nada instalado ni configurado en ninguna máquina. Cada paso que toque el sistema anfitrión
está marcado **[requiere autorización]**.

> **Actualización 2026-11-30 (ADR-015, T-160):** en la fase 0 el host de la cola es **RunPod con una RTX 4090**
> (presupuesto inicial de 4 €/día; grabaciones propias autorizadas en el volumen del pod). El PC con la 3080 y
> las opciones de red A/B/C de abajo quedan **aplazados**; el diseño de la cola (`gpuq`) no cambia.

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
Mac mini                                         PC (WSL2 Ubuntu)
────────                                         ────────────────
gpuq submit job.json ──ssh──▶ ~/padel/queue/pending/<id>/job.json
gpuq status / logs   ──ssh──▶ worker (1 proceso, flock ~/padel/queue/gpu.lock)
gpuq cancel <id>     ──ssh──▶   └─ ejecuta en su propio process group
gpuq fetch <id>      ◀─rsync─ ~/padel/queue/done/<id>/{result.json, metrics.json, logs, artefactos}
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

## RunPod (opcional)

Los scripts actuales (`scripts/pipeline/*`, `docker/runpod_start.sh`) apuntan a RunPod. Se mantienen como
**destino alternativo de la misma cola**: mismo `job.json`, distinto host. **No se lanza ninguna instancia sin
autorización explícita** con presupuesto. Coste estimado = minutos de GPU × tarifa declarada en
`configs/remote.env`.
