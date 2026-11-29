# Padel Analytics

Análisis automático de partidos de pádel con visión artificial: una cámara fija → jugadores
P1–P4, pelota, golpes, botes, puntos y estadísticas. Se desarrolla y se opera con
**Claude Code usando tu suscripción Max** mediante un harness autónomo.

```
┌──────────── HARNESS DE DESARROLLO ────────────┐   ┌──────── HARNESS DE OPERACIÓN ────────┐
│ dev_loop.sh                                   │   │ orchestrate.sh / watch_inbox.sh       │
│  └─ claude -p "/next-task T-XXX"   (Max)      │   │  └─ claude -p "/run-match video.mp4"  │
│      ├─ lee CLAUDE.md + docs/ROADMAP.md       │   │      └─ subagente pipeline-operator   │
│      ├─ subagentes cv-engineer / reviewer     │   │          ├─ status.sh (Tailscale/GPU) │
│      ├─ implementa + tests con padel.sim      │   │          ├─ run_match.sh              │
│      ├─ hook Stop: pytest + ruff (gate)       │   │          │   └─ RunPod: padel detect  │
│      ├─ hook PreToolUse: guard_bash.py        │   │          └─ local: padel analyze      │
│      └─ marca [x] + PROGRESS.md + commit      │   │      → runs/<job>/report.md           │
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
scripts/harness/backlog.py summary            # qué hay hecho y qué es elegible
MAX_ITERS=1 scripts/harness/dev_loop.sh       # primera vez: una sola tarea y revisas
scripts/harness/dev_loop.sh                   # hasta 10 tareas seguidas
touch .harness/STOP                           # parar tras la iteración actual
```

- Trabaja en la rama `auto/dev`: un commit por tarea (`T-XXX: …`). Revisa y fusiona tú a `main`.
- Logs completos de cada iteración en `.harness/logs/*.jsonl`; resumen en `.harness/dev_loop.log`.
- Si se agota la ventana de uso de Max, espera hasta el reinicio y repite la tarea.
- Si una tarea falla 2 veces seguidas, revierte los cambios a medias y para para que la revises.
- Las tareas `#gpu` / `#data` / `#human` se saltan. En un pod con GPU: `ALLOW_TAGS=gpu`.

**Aislado en Docker** (permite `bypassPermissions` sin riesgo para tu máquina):

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...   # de `claude setup-token`
docker compose -f docker/docker-compose.yml run --rm harness
```

**Interactivo**: abre `claude` en el repo y usa `/next-task`, `/status`, `/run-match`,
`/review-experiments`, o `/loop /next-task` para que vaya encadenando tareas mientras miras.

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
- `docs/PROGRESS.md`: diario de cada iteración.
