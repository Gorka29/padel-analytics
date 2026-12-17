"""Perfil acumulado por jugador a partir de varios informes de partido (T-265).

Agregación pura (sólo `json`, `math`, `hashlib`) de informes ya escritos por T-015. El perfil **sólo lee el JSON del
informe** (validado con `validate_report`): nunca llama a los módulos de estadística ni recalcula una cifra de
partido. Copia el valor de cada informe tal cual a la evolución y sólo deriva totales (métricas aditivas, suma exacta
con `math.fsum` de los partidos con dato), medias por partido (`total / n_matches_with`) y recuentos.

Un `null` del informe sigue siendo `null` con el `reason` del informe: no cuenta en totales ni medias y se declara en
`n_matches_with`; sin ningún dato, total y media son `null`, nunca 0. La correspondencia P1–P4 → nombre es completa por
partido y los nombres no se normalizan. Salida sin rutas, hora ni host: misma entrada, mismos bytes.
Formato: docs/architecture/player_profile.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from padel.analytics.report import REPORT_KIND, SUPPORTED_SCHEMA_VERSIONS, validate_report
from padel.types import PLAYER_IDS, partner_of

PROFILE_KIND = "padel.player_profile"
PROFILE_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class Metric:
    """Métrica del perfil: `path` es el puntero de origen (con `{pid}`); `length` = se cuenta la lista de ese nodo."""

    source: str
    path: str
    aggregate: str  # "sum" (con total) o "mean" (sólo media por partido)
    unit: str
    kind: str  # "number" | "integer"
    description: str
    length: bool = False


METRICS: dict[str, Metric] = {
    "distance_m": Metric("/players/{pid}/movement/distance_m", "/players/{pid}/movement/distance_m", "sum", "m",
                         "number", "Distancia recorrida en el suelo del partido."),
    "time_s": Metric("/players/{pid}/movement/time_s", "/players/{pid}/movement/time_s", "sum", "s", "number",
                     "Tiempo con posición del jugador en el partido."),
    "mean_speed": Metric("/players/{pid}/movement/mean_speed", "/players/{pid}/movement/mean_speed", "mean",
                         "m/s (en el suelo)", "number", "Velocidad media en el suelo del partido."),
    "max_speed": Metric("/players/{pid}/movement/max_speed", "/players/{pid}/movement/max_speed", "mean",
                        "m/s (en el suelo)", "number", "Velocidad máxima en el suelo del partido."),
    "zone_pct_net": Metric("/players/{pid}/zone_pct/net", "/players/{pid}/zone_pct/net", "mean", "%", "number",
                           "Porcentaje del tiempo en la zona de red."),
    "zone_pct_transition": Metric("/players/{pid}/zone_pct/transition", "/players/{pid}/zone_pct/transition", "mean",
                                  "%", "number", "Porcentaje del tiempo en la zona de transición."),
    "zone_pct_defense": Metric("/players/{pid}/zone_pct/defense", "/players/{pid}/zone_pct/defense", "mean", "%",
                               "number", "Porcentaje del tiempo en la zona de fondo."),
    "n_shots": Metric("/players/{pid}/shots/n_shots", "/players/{pid}/shots/n_shots", "sum", "golpes", "integer",
                      "Golpes asignados al jugador."),
    "points_played": Metric("len(/ball/rallies/rallies)", "/ball/rallies/rallies", "sum", "puntos", "integer",
                            "Puntos jugados (rallies segmentados; misma cifra para los cuatro jugadores).",
                            length=True),
}  # fmt: skip


@dataclass(frozen=True)
class MatchInput:
    """Un partido: etiqueta única, bytes del informe tal como se leyeron y correspondencia P-id → nombre."""

    label: str
    report_bytes: bytes
    players: Mapping[str, str]


def _bad_constant(name: str):
    raise ValueError(f"constante no válida {name} en el JSON")


def _parse(m: MatchInput) -> dict:
    where = f"partido {m.label!r}"
    try:
        report = json.loads(m.report_bytes.decode("utf-8"), parse_constant=_bad_constant)
    except ValueError as e:  # incluye JSONDecodeError y UnicodeDecodeError
        raise ValueError(f"{where}: informe ilegible: {e}") from e
    try:
        validate_report(report)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        raise ValueError(f"{where}: informe no válido: {e}") from e
    if report.get("kind") != REPORT_KIND:
        raise ValueError(f"{where}: kind {report.get('kind')!r} distinto de {REPORT_KIND!r}")
    if report.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"{where}: schema_version {report.get('schema_version')!r} no soportada {SUPPORTED_SCHEMA_VERSIONS!r}"
        )
    return report


def _unsafe_text(s: str) -> bool:
    """`|` o carácter de control: rompería la tabla o crearía secciones falsas en el Markdown."""
    return "|" in s or any(unicodedata.category(c) == "Cc" for c in s)


def _check_players(label: str, players: Mapping[str, str]) -> dict[str, str]:
    where = f"partido {label!r}"
    if not isinstance(players, Mapping):
        raise ValueError(f"{where}: la correspondencia debe ser un objeto P-id -> nombre")  # noqa: TRY004
    for pid in PLAYER_IDS:
        if pid not in players:
            raise ValueError(f"{where}: {pid} sin correspondencia")
    for pid in players:
        if pid not in PLAYER_IDS:
            raise ValueError(f"{where}: id {pid!r} desconocido (sólo {', '.join(PLAYER_IDS)})")
    seen: dict[str, str] = {}
    for pid in PLAYER_IDS:
        name = players[pid]
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: nombre de {pid} vacío o no es texto ({name!r})")
        if name != name.strip():
            raise ValueError(f"{where}: nombre de {pid} con espacios al principio o al final ({name!r})")
        if _unsafe_text(name):
            raise ValueError(f"{where}: nombre de {pid} con '|' o caracteres de control ({name!r})")
        if name in seen:
            raise ValueError(f"{where}: nombre {name!r} repetido ({seen[name]} y {pid})")
        seen[name] = pid
    return {pid: players[pid] for pid in PLAYER_IDS}


def _reason(report: dict, ptr: str) -> str:
    """Motivo del informe para el `null` en `ptr`: el `missing` cuyo `path` es el prefijo más largo (límite `/`)."""
    best = None
    for e in report["missing"]:
        p = e["path"]
        if (ptr == p or ptr.startswith(p + "/")) and (best is None or len(p) > len(best["path"])):
            best = e
    if best is None:
        raise ValueError(f"null en {ptr} sin entrada en missing")
    return best["reason"]


def _value(report: dict, metric: Metric, pid: str, label: str) -> tuple[Any, str | None]:
    ptr = metric.path.replace("{pid}", pid)
    node: Any = report
    for part in ptr.strip("/").split("/"):
        if node is None:
            break
        node = node[part]
    if node is None:
        try:
            return None, _reason(report, ptr)
        except ValueError as e:
            raise ValueError(f"partido {label!r}: {e}") from e
    return (len(node) if metric.length else node), None


def _aggregate(metric: Metric, by_match: list[dict]) -> dict:
    vals = [b["value"] for b in by_match if b["value"] is not None]
    n = len(vals)
    out: dict[str, Any] = {"n_matches_with": n, "by_match": by_match}
    total: Any = None
    if n:
        total = sum(vals) if metric.kind == "integer" else math.fsum(vals)
    out["mean_per_match"] = None if n == 0 else total / n
    if metric.aggregate == "sum":
        out["total"] = total
    return out


def player_profiles(matches: Sequence[MatchInput]) -> dict:
    """Perfil acumulado por jugador; `ValueError` (con la etiqueta del partido y el id o nombre) ante entrada mala."""
    if not matches:
        raise ValueError("no hay partidos: hace falta al menos uno")
    labels: set[str] = set()
    for m in matches:
        if not isinstance(m.label, str) or not m.label:
            raise ValueError(f"etiqueta de partido vacía o no es texto ({m.label!r})")
        if _unsafe_text(m.label):
            raise ValueError(f"etiqueta {m.label!r} con '|' o caracteres de control")
        if m.label in labels:
            raise ValueError(f"etiqueta {m.label!r} repetida")
        labels.add(m.label)
    parsed: list[tuple[MatchInput, dict, dict[str, str], str]] = []
    shas: dict[str, str] = {}
    for m in matches:
        sha = hashlib.sha256(m.report_bytes).hexdigest()
        if sha in shas:
            raise ValueError(f"partido {m.label!r}: mismo informe que {shas[sha]!r} (SHA-256 repetido)")
        shas[sha] = m.label
        report = _parse(m)
        parsed.append((m, report, _check_players(m.label, m.players), sha))

    players: dict[str, dict] = {}
    for m, report, names, _ in parsed:
        for pid in PLAYER_IDS:
            entry = players.setdefault(names[pid], {"matches": [], "_by": {k: [] for k in METRICS}})
            entry["matches"].append({"match": m.label, "pid": pid, "team": report["players"][pid]["team"],
                                     "partner": names[partner_of(pid)]})
            for key, metric in METRICS.items():
                value, reason = _value(report, metric, pid, m.label)
                entry["_by"][key].append({"match": m.label, "value": value, "reason": reason})
    out_players = {}
    for name, entry in players.items():
        out_players[name] = {
            "n_matches": len(entry["matches"]),
            "matches": entry["matches"],
            "metrics": {k: _aggregate(METRICS[k], entry["_by"][k]) for k in METRICS},
        }
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "kind": PROFILE_KIND,
        "matches": [{"label": m.label, "report_sha256": sha, "report_schema_version": report["schema_version"],
                     "players": names} for m, report, names, sha in parsed],
        "metrics": {k: {"source": x.source, "aggregate": x.aggregate, "unit": x.unit, "description": x.description}
                    for k, x in METRICS.items()},
        "players": out_players,
    }


def profile_json(profile: dict) -> str:
    """JSON canónico del perfil: claves ordenadas, sin NaN, UTF-8 sin escapar, `\\n` final."""
    return json.dumps(profile, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


_MANIFEST_KEYS = {"matches"}
_ENTRY_KEYS = {"label", "report", "players"}


def load_manifest(path: str | Path) -> list[MatchInput]:
    """Lee el manifiesto del usuario (JSON); las rutas de informe son relativas al directorio del manifiesto.

    `{"matches": [{"label": "...", "report": "<ruta>", "players": {"P1": "...", ...}}]}`. Claves desconocidas o que
    faltan -> `ValueError`. Las rutas se usan sólo para leer: nunca pasan a la salida. `OSError` si no se puede leer."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_bad_constant)
    except ValueError as e:
        raise ValueError(f"manifiesto ilegible: {e}") from e
    if not isinstance(data, dict) or set(data) != _MANIFEST_KEYS:
        raise ValueError(f"manifiesto: se esperaba un objeto con la clave {sorted(_MANIFEST_KEYS)}")
    if not isinstance(data["matches"], list):
        raise ValueError("manifiesto: 'matches' debe ser una lista")  # noqa: TRY004
    out: list[MatchInput] = []
    for i, e in enumerate(data["matches"]):
        if not isinstance(e, dict) or set(e) != _ENTRY_KEYS:
            raise ValueError(f"manifiesto: partido {i}: se esperaban exactamente las claves {sorted(_ENTRY_KEYS)}")
        if not isinstance(e["label"], str) or not isinstance(e["report"], str):
            raise ValueError(f"manifiesto: partido {i}: 'label' y 'report' deben ser texto")  # noqa: TRY004
        out.append(MatchInput(e["label"], (p.parent / e["report"]).read_bytes(), e["players"]))
    return out
