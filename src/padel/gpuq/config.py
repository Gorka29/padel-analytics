"""Configuración de la cola: fichero `config.json` + entorno `GPUQ_*`. Falla cerrado (ADR-015/016).

Tarifa, tope diario y tope total NO tienen valor por defecto: si faltan o son inválidos, el worker no
reclama nada.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_BUDGET_KEYS = {
    "eur_per_gpu_hour": "GPUQ_EUR_PER_GPU_HOUR",
    "daily_budget_eur": "GPUQ_DAILY_BUDGET_EUR",
    "weekly_budget_eur": "GPUQ_WEEKLY_BUDGET_EUR",
    "total_budget_eur": "GPUQ_TOTAL_BUDGET_EUR",
}
_REQUIRED = ("eur_per_gpu_hour", "daily_budget_eur", "total_budget_eur")
IDLE_STOP_DEFAULT_MIN = 30.0  # parada por inactividad: el fallo va hacia el lado barato
ACTIVITY_TTL_DEFAULT_MIN = 120.0  # caducidad de un marcador de subida (T-217): supuesto, no medida
ACTIVITY_TTL_MAX_MIN = 360.0
_NET_FS = ("nfs", "cifs", "smb", "9p", "fuse")


class BudgetNotConfigured(Exception):
    """Falta o es inválida la tarifa/presupuesto (o el ledger está corrupto). La CLI sale con 2."""

    def __init__(self, missing: list[str], invalid: dict[str, str]):
        self.missing = missing
        self.invalid = invalid
        super().__init__(f"presupuesto no configurado: missing={missing} invalid={invalid}")


def _parse_activity_ttl(raw: Any, from_env: bool) -> float:
    """Minutos finitos entre 1 y 360; ValueError si no."""
    val = _parse_positive(raw, from_env)
    if not 1 <= val <= ACTIVITY_TTL_MAX_MIN:
        raise ValueError(f"debe estar entre 1 y {ACTIVITY_TTL_MAX_MIN:g}: {raw!r}")
    return val


def _parse_positive(raw: Any, from_env: bool) -> float:
    """Número finito > 0; ValueError si no lo es."""
    if from_env:
        val = float(raw)  # '' / 'abc' → ValueError
    else:
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ValueError(f"no es un número: {raw!r}")
        val = float(raw)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"debe ser finito y > 0: {raw!r}")
    return val


@dataclass(frozen=True)
class QueueConfig:
    root: Path
    runs_root: Path | None = None
    eur_per_gpu_hour: float | None = None
    daily_budget_eur: float | None = None
    weekly_budget_eur: float | None = None
    total_budget_eur: float | None = None  # obligatorio (T-285): tope sin reinicio sobre todo el ledger
    grace_s: float = 60.0
    minute_s: float = 60.0
    poll_s: float = 0.5
    nvidia_smi: str = "nvidia-smi"
    repo: Path | None = None  # clon git del proyecto (worktree por SHA, T-214)
    worktrees_root: Path | None = None
    own_data_dir: Path | None = None  # grabaciones propias (retención 7 días)
    idle_stop_minutes: float | None = None  # None = valor por defecto (IDLE_STOP_DEFAULT_MIN)
    idle_stop_warning: str | None = None
    activity_ttl_minutes: float | None = None  # None = ACTIVITY_TTL_DEFAULT_MIN
    activity_ttl_warning: str | None = None
    invalid: Mapping[str, str] = field(default_factory=dict)  # claves presentes pero inválidas

    @property
    def worktrees(self) -> Path | None:
        if self.worktrees_root is not None:
            return self.worktrees_root
        return self.repo.parent / "worktrees" if self.repo is not None else None

    @property
    def runs(self) -> Path:
        return self.runs_root if self.runs_root is not None else self.root / "runs"

    def budget_problems(self) -> tuple[list[str], dict[str, str]]:
        """(`missing`, `invalid`) de la configuración de presupuesto."""
        invalid = dict(self.invalid)
        missing = [k for k in _REQUIRED if getattr(self, k) is None and k not in invalid]
        return missing, invalid

    @classmethod
    def load(cls, root: Path, environ: Mapping[str, str] = os.environ) -> QueueConfig:
        """Fichero + entorno (el entorno manda: una sesión sin él, p. ej. SSH, sólo ve el fichero)."""
        root = Path(root)
        data: dict[str, Any] = {}
        invalid: dict[str, str] = {}
        cfg_file = root / "config.json"
        if cfg_file.exists():
            try:
                loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise TypeError("debe ser un objeto JSON")
                data = loaded
            except (ValueError, TypeError, OSError) as e:
                invalid["config.json"] = str(e)
        vals: dict[str, float | None] = {}
        for key, env_name in _BUDGET_KEYS.items():
            vals[key] = None
            try:
                if env_name in environ:
                    vals[key] = _parse_positive(environ[env_name], True)
                elif key in data:
                    vals[key] = _parse_positive(data[key], False)
            except (ValueError, TypeError) as e:
                invalid[key] = str(e)
        extra: dict[str, Any] = {}
        for key in ("grace_s", "minute_s", "poll_s"):
            if key in data:
                try:
                    extra[key] = _parse_positive(data[key], False)
                except ValueError as e:
                    invalid[key] = str(e)
        if isinstance(data.get("nvidia_smi"), str):
            extra["nvidia_smi"] = data["nvidia_smi"]
        runs = data.get("runs_root")
        paths: dict[str, Path] = {}
        for key, env_name in (("repo", "GPUQ_REPO"), ("worktrees_root", "GPUQ_WORKTREES_ROOT"),
                              ("own_data_dir", "GPUQ_OWN_DATA_DIR")):
            raw = environ.get(env_name) or data.get(key)
            if isinstance(raw, str) and raw:
                paths[key] = Path(raw)
        idle: float | None = None
        idle_warn: str | None = None
        raw_idle = environ.get("GPUQ_IDLE_STOP_MINUTES", data.get("idle_stop_minutes"))
        if raw_idle is not None and raw_idle != "":
            try:
                idle = _parse_positive(raw_idle, isinstance(raw_idle, str))
                if idle < 1:
                    raise ValueError(f"debe ser >= 1: {raw_idle!r}")
            except (ValueError, TypeError) as e:
                idle = None
                idle_warn = (f"idle_stop_minutes inválido ({e}): se usan "
                             f"{IDLE_STOP_DEFAULT_MIN:g} min")
        else:
            idle_warn = f"idle_stop_minutes sin configurar: se usan {IDLE_STOP_DEFAULT_MIN:g} min"
        ttl: float | None = None
        ttl_warn: str | None = None
        raw_ttl = environ.get("GPUQ_ACTIVITY_TTL_MINUTES", data.get("activity_ttl_minutes"))
        if raw_ttl is not None and raw_ttl != "":
            try:
                ttl = _parse_activity_ttl(raw_ttl, isinstance(raw_ttl, str))
            except (ValueError, TypeError) as e:
                ttl_warn = (f"activity_ttl_minutes inválido ({e}): se usan "
                            f"{ACTIVITY_TTL_DEFAULT_MIN:g} min")
        return cls(
            root=root,
            activity_ttl_minutes=ttl,
            activity_ttl_warning=ttl_warn,
            idle_stop_minutes=idle,
            idle_stop_warning=idle_warn,
            **paths,
            runs_root=Path(runs) if isinstance(runs, str) else None,
            eur_per_gpu_hour=vals["eur_per_gpu_hour"],
            daily_budget_eur=vals["daily_budget_eur"],
            weekly_budget_eur=vals["weekly_budget_eur"],
            total_budget_eur=vals["total_budget_eur"],
            invalid=invalid,
            **extra,
        )


def fs_warning(root: Path, mounts: str = "/proc/self/mounts") -> str | None:
    """Aviso si `root` está en un sistema de ficheros de red (flock poco fiable). Sólo Linux."""
    try:
        lines = Path(mounts).read_text().splitlines()
    except OSError:
        return None
    target = str(Path(root).resolve())
    best, fstype = "", ""
    for ln in lines:
        parts = ln.split()
        if len(parts) < 3:
            continue
        mp = parts[1]
        if (target == mp or target.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
            best, fstype = mp, parts[2]
    if fstype.startswith(_NET_FS):
        return f"{root} está en un sistema de ficheros '{fstype}': flock puede no ser fiable"
    return None


_SYNC_PATHS = {"repo": "GPUQ_REPO", "worktrees_root": "GPUQ_WORKTREES_ROOT",
               "own_data_dir": "GPUQ_OWN_DATA_DIR"}


def sync_env_to_file(root: Path, environ: Mapping[str, str] = os.environ) -> list[str]:
    """Persiste en `config.json` lo que el pod recibe por entorno (rutas, presupuesto, inactividad).

    Las sesiones SSH no heredan el entorno del arranque; así ven la misma configuración. Sólo escribe claves
    AUSENTES (no pisa lo ya escrito; pero el entorno de la plantilla sigue mandando en worker y autostop),
    sólo valores válidos, sin valores por defecto (si el entorno no trae presupuesto, no se escribe nada) y nunca secretos (lista cerrada de claves). Un `config.json` ilegible no
    se toca. Devuelve las claves escritas.
    """
    root = Path(root)
    cfg_file = root / "config.json"
    data: dict[str, Any] = {}
    if cfg_file.exists():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return []
        if not isinstance(loaded, dict):
            return []
        data = loaded
    new: dict[str, Any] = {}
    for key, env_name in _SYNC_PATHS.items():
        if key not in data and environ.get(env_name):
            new[key] = environ[env_name]
    for key, env_name in _BUDGET_KEYS.items():
        if key in data or env_name not in environ:
            continue
        try:
            new[key] = _parse_positive(environ[env_name], True)
        except ValueError:
            pass
    raw_idle = environ.get("GPUQ_IDLE_STOP_MINUTES", "")
    if "idle_stop_minutes" not in data and raw_idle != "":
        try:
            idle = _parse_positive(raw_idle, True)
            if idle >= 1:
                new["idle_stop_minutes"] = idle
        except ValueError:
            pass
    raw_ttl = environ.get("GPUQ_ACTIVITY_TTL_MINUTES", "")
    if "activity_ttl_minutes" not in data and raw_ttl != "":
        try:
            new["activity_ttl_minutes"] = _parse_activity_ttl(raw_ttl, True)
        except ValueError:
            pass
    if new:
        from .spec import write_json  # import local: spec no depende de config
        root.mkdir(parents=True, exist_ok=True)
        write_json(cfg_file, {**data, **new})
    return sorted(new)
