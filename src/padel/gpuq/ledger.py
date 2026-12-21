"""`ledger.csv`: gasto en € por día/semana UTC y admisión por coste máximo."""

from __future__ import annotations

import csv
import io
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import QueueConfig
from .spec import iso

FIELDS = [
    "job_id", "day", "week", "started_at", "ended_at", "gpu_minutes",
    "eur_per_gpu_hour", "eur", "status", "source",
]  # fmt: skip
EPS = 1e-9


class LedgerError(Exception):
    """Fila no parseable o cabecera distinta: nunca se ignora (subestimaría el gasto)."""


def day_of(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d")


def week_of(t: float) -> str:
    y, w, _ = datetime.fromtimestamp(t, UTC).isocalendar()
    return f"{y}-W{w:02d}"


def cost_eur(gpu_minutes: float, rate: float) -> float:
    return round(gpu_minutes / 60 * rate, 6)


def make_row(
    job_id: str, started: float, ended: float, gpu_minutes: float, rate: float,
    status: str, source: str, eur: float | None = None,
) -> dict[str, object]:  # fmt: skip
    return {
        "job_id": job_id, "day": day_of(started), "week": week_of(started),
        "started_at": iso(started), "ended_at": iso(ended), "gpu_minutes": gpu_minutes,
        "eur_per_gpu_hour": rate, "eur": cost_eur(gpu_minutes, rate) if eur is None else eur,
        "status": status, "source": source,
    }  # fmt: skip


def reserved_minutes(max_gpu_minutes: float, cfg: QueueConfig) -> float:
    """Peor caso de un trabajo para la admisión: su tope, un sondeo y la gracia de parada."""
    return max_gpu_minutes + (cfg.poll_s + cfg.grace_s) / cfg.minute_s


@dataclass(frozen=True)
class Spent:
    """Gasto acumulado en €. Los tres son obligatorios: un `total` olvidado no puede valer 0 en silencio."""

    day: float
    week: float
    total: float


def summarize(rows: list[dict[str, str]], now: float) -> Spent:
    """Gasto del día y la semana UTC de `now` y total sin reinicio (suma el `eur` de cada fila)."""
    d, w = day_of(now), week_of(now)
    return Spent(
        day=sum(float(r["eur"]) for r in rows if r["day"] == d),
        week=sum(float(r["eur"]) for r in rows if r["week"] == w),
        total=sum(float(r["eur"]) for r in rows),
    )


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if not lines:
            return []
        if lines[0].split(",") != FIELDS:
            raise LedgerError(f"cabecera inesperada: {lines[0]}")
        out = []
        for ln in lines[1:]:
            if not ln.strip():
                continue
            cells = next(csv.reader([ln]))
            try:
                if len(cells) != len(FIELDS):
                    raise ValueError("nº de columnas")
                row = dict(zip(FIELDS, cells, strict=True))
                for k in ("eur", "gpu_minutes", "eur_per_gpu_hour"):
                    v = float(row[k])
                    if not math.isfinite(v) or v < 0:
                        raise ValueError(f"{k} no finito o negativo")
                t = datetime.strptime(row["started_at"], "%Y-%m-%dT%H:%M:%SZ")
                t = t.replace(tzinfo=UTC).timestamp()
                if row["day"] != day_of(t) or row["week"] != week_of(t):
                    raise ValueError("day/week incoherentes con started_at")
            except ValueError as e:
                raise LedgerError(ln) from e
            out.append(row)
        return out

    def append(self, row: dict[str, object]) -> None:
        """Una sola escritura `O_APPEND` (cabecera incluida si el fichero es nuevo)."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        if not self.path.exists() or self.path.stat().st_size == 0:
            w.writerow(FIELDS)
        w.writerow([row[k] for k in FIELDS])
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, buf.getvalue().encode("utf-8"))
        finally:
            os.close(fd)

    def spent(self, now: float) -> Spent:
        return summarize(self.rows(), now)


def fits(max_eur: float, spent: Spent, cfg: QueueConfig) -> dict[str, object] | None:
    """None si cabe; si no, el contenido de `blocked.json`."""
    daily = cfg.daily_budget_eur
    assert daily is not None
    total = cfg.total_budget_eur
    assert total is not None
    if not (math.isfinite(spent.day) and math.isfinite(spent.week) and math.isfinite(spent.total)
            and math.isfinite(max_eur)):
        return {"reason": "ledger_invalid", "spent_eur": spent.day, "max_eur": max_eur,
                "budget_eur": daily, "period": "day"}  # fmt: skip
    # El total va primero: es el único tope que esperar no arregla (mañana tampoco cabría).
    if max_eur > total + EPS:
        return {"reason": "exceeds_total_budget", "spent_eur": spent.total, "max_eur": max_eur,
                "budget_eur": total, "period": "total"}  # fmt: skip
    if spent.total + max_eur > total + EPS:
        return {"reason": "total_budget", "spent_eur": spent.total, "max_eur": max_eur,
                "budget_eur": total, "period": "total"}  # fmt: skip
    if max_eur > daily + EPS:
        return {"reason": "exceeds_daily_budget", "spent_eur": spent.day, "max_eur": max_eur,
                "budget_eur": daily, "period": "day"}  # fmt: skip
    if spent.day + max_eur > daily + EPS:
        return {"reason": "daily_budget", "spent_eur": spent.day, "max_eur": max_eur,
                "budget_eur": daily, "period": "day"}  # fmt: skip
    weekly = cfg.weekly_budget_eur
    if weekly is not None:
        if max_eur > weekly + EPS:
            reason = "exceeds_weekly_budget"
        elif spent.week + max_eur > weekly + EPS:
            reason = "weekly_budget"
        else:
            return None
        return {"reason": reason, "spent_eur": spent.week, "max_eur": max_eur,
                "budget_eur": weekly, "period": "week"}  # fmt: skip
    return None
