# Padel Analytics

Análisis automático de partidos de pádel con visión artificial: una cámara fija → jugadores
P1–P4, pelota, golpes, botes, puntos y estadísticas. Se desarrolla y se opera con
**Claude Code usando tu suscripción Max** mediante un harness autónomo.

```
┌──────────── HARNESS DE DESARROLLO ────────────┐   ┌──────── HARNESS DE OPERACIÓN ────────┐
│ dev_loop.sh: un paso por sesión               │   │ orchestrate.sh / watch_inbox.sh       │
│  └─ claude -p "/sprint next"       (Max)      │   │  └─ claude -p "/run-match video.mp4"  │
│      ├─ snapshot.py → tabla de decisión       │   │      └─ subagente pipeline-operator   │
│      ├─ PO · TL · dev · QA · revisores · infra│   │          ├─ status.sh (Tailscale/GPU) │
│      ├─ TDD con padel.sim + revisión adversar.│   │          ├─ run_match.sh              │
│      ├─ ship_pr.py: gate → PR borrador        │   │          │   └─ RunPod: padel detect  │
│      ├─ QA-PASS / PR-REVIEW ligados al SHA    │   │          └─ local: padel analyze      │
│      └─ merge_pr.py: 12 gates → main          │   │      → runs/<job>/report.md           │
└───────────────────────────────────────────────┘   └───────────────────────────────────────┘
```

## 1. Puesta en marcha (una vez)

```bash
git clone <tu-repo> padel-analytics && cd padel-analytics
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
npm install -g @anthropic-ai/claude-code
claude            # → /login con tu cuenta Max (no uses ANTHROPIC_API_KEY)
unset ANTHROPIC_API_KEY
```

Para máquinas sin navegador (servidor, Docker, cron): `claude setup-token` genera un token
de larga duración ligado a tu suscripción. Expórtalo como `CLAUDE_CODE_OAUTH_TOKEN`.

> Si `ANTHROPIC_API_KEY` está definida, Claude Code factura por API en vez de usar Max.
> Los scripts se niegan a arrancar en ese caso.

## 2. Desarrollo autónomo

```bash
.venv/bin/python scripts/harness/doctor.py    # salud del harness (gh, checks, guardas pendientes)
.venv/bin/python scripts/harness/snapshot.py --json   # sprint, PR en vuelo y la fila que toca
MAX_ITERS=1 scripts/harness/dev_loop.sh       # primera vez: un solo paso y revisas
scripts/harness/dev_loop.sh                   # hasta 10 pasos o hasta que no haya nada accionable
touch .harness/STOP                           # parar tras el paso actual
```

- Trabaja como un **equipo de agentes** (ver `docs/harness/METHODOLOGY.md`): el PO planifica el sprint
  (`docs/harness/sprint.json`), el TL diseña cada tarea (`docs/designs/T-XXX.md`), el desarrollador la implementa
  en `task/T-XXX-…`, la revisión adversarial la ataca, QA la prueba en el SHA del PR y el revisor de PR decide.
- Cada tarea es un PR. **Con `merge.auto: true`, `merge_pr.py` lo mergea en `main` cuando pasan sus 12 gates**
  (CI, `QA-PASS` y `PR-REVIEW APPROVED` en el SHA de cabeza, sin etiquetas bloqueantes, `main` en verde…).
- Necesita `gh` autenticado con la cuenta del equipo en la máquina del bucle.
- Logs completos de cada paso en `.harness/logs/*.jsonl`; resumen en `.harness/dev_loop.log`.
- Si se agota la ventana de uso de Max, espera hasta el reinicio y repite el paso.
- Nunca borra trabajo: lo que quede sin confirmar va a un `git stash` con nombre. Tras 2 fallos seguidos, para.
- Las tareas `#gpu` / `#data` / `#human` no entran a trabajo. En un pod con GPU: `ALLOW_TAGS=gpu`.
- **Guardas pendientes**: `scripts/harness/apply_guard_update.sh` (lo ejecuta una persona) aplica el guard de git
  reforzado y las reglas de permisos de los scripts nuevos.

**Aislado en Docker** (permite `bypassPermissions` sin riesgo para tu máquina):

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...   # de `claude setup-token`
docker compose -f docker/docker-compose.yml run --rm harness
```

**Interactivo**: abre `claude` en el repo y usa `/sprint next` (un paso), `/sprint run` (varios), `/sprint status`,
`/status`, `/doctor`, o cada rol a mano (`/po`, `/tl`, `/dev`, `/qa`, `/pr-review`, `/infra`); además
`/run-match` y `/review-experiments`.

## 3. Operación del pipeline (RunPod + Tailscale)

1. Construye y publica la imagen GPU: `docker build -f docker/Dockerfile.gpu -t ghcr.io/<tú>/padel-gpu .`
2. Crea un pod en RunPod con esa imagen, un volumen en `/workspace` y los secretos
   `TS_AUTHKEY` (clave efímera de Tailscale) y `SSH_PUBLIC_KEY`. Al arrancar se une a tu
   tailnet como `padel-gpu` y levanta MLflow en el puerto 5000.
3. `cp configs/remote.env.example configs/remote.env` y ajústalo.
4. Comprueba la conexión: `scripts/pipeline/status.sh`.
5. Analiza un partido:

```bash
scripts/harness/orchestrate.sh partido.mp4 configs/calib/pista1.json   # Claude orquesta
scripts/pipeline/run_match.sh partido.mp4 configs/calib/pista1.json    # sin Claude
DRY_RUN=1 scripts/pipeline/run_match.sh …                              # ver comandos sin ejecutar
```

Bandeja automática: deja vídeos en `inbox/` y programa
`*/15 * * * * cd ~/padel-analytics && scripts/harness/watch_inbox.sh`.

## Seguridad del harness

| Mecanismo | Qué evita |
|---|---|
| `.claude/settings.json` (allow/ask/deny) | Órdenes fuera de lo necesario; leer `configs/remote.env`; editar los hooks |
| Hook `Stop` → `stop_gate.sh` | Terminar con tests o lint en rojo (máx. 3 reintentos) |
| Hook `PreToolUse` → `guard_bash.py` | `--no-verify`, push a main, borrar o deseleccionar tests, tocar la API key |
| `dev_loop.sh` | Trabajo sin commit, iteraciones colgadas (timeout), bucles sin progreso |

## Uso de la suscripción

El harness usa Claude Code con tu suscripción Max para **tu propio desarrollo y tus
partidos**. Cuando el producto sea un SaaS para clubes, cualquier llamada a Claude dentro
del servicio (informes, análisis para clientes) debe ir con clave de API / Agent SDK, no
con la suscripción personal (ver `docs/architecture/ARCHITECTURE.md`, ADR-004).

## Documentación

- `CLAUDE.md`: reglas para el agente (también te sirven a ti).
- `docs/ROADMAP.md`: backlog por fases con criterios de aceptación.
- `docs/architecture/ARCHITECTURE.md`: arquitectura y decisiones.
- `docs/progress/`: diario de cada tarea (`T-XXX.md`) y de cada sprint (`sprint-N.md`); `docs/PROGRESS.md` es el histórico anterior.
