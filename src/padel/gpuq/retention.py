"""Retención de grabaciones propias (`LicenseRef-padel-own`): se borran a los 7 días de subirlas.

El plazo se cuenta desde `upload.json` (hora del pod), nunca desde el `mtime` (`rsync -a` conserva el de la
grabación). Sólo se borra dentro de `own_dir`, sin seguir enlaces; los resultados derivados (`runs/`) no se
tocan. ADR-015, ADR-020. Sólo stdlib.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

from .spec import is_number, new_id, read_json, write_json

OWN_RETENTION_DAYS = 7  # ADR-015: constante, no configurable
OWN_LICENSE = "LicenseRef-padel-own"
UPLOAD_ID_RE = re.compile(r"^\d{8}T\d{6}-[0-9a-f]{8}$")
_RETENTION_S = OWN_RETENTION_DAYS * 86400


class RetentionError(Exception):
    """`own_dir` peligroso o inválido: no se borra nada (la CLI sale con 2)."""


def _real(p: Path) -> Path:
    return Path(os.path.realpath(p))


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def check_own_dir(own_dir: Path, protected: Iterable[Path] = (), remote_dir: Path | None = None) -> Path:
    """Devuelve `realpath(own_dir)` o lanza `RetentionError`. `protected` = raíz de la cola, `runs/`,
    `repo`, `worktrees`: `own_dir` no puede contener a ninguno ni estar dentro de ninguno."""
    own = _real(own_dir)
    if own == Path(own.anchor):
        raise RetentionError(f"own_dir no puede ser la raíz del sistema: {own}")
    if remote_dir is not None:
        rd = _real(remote_dir)
        if _inside(rd, own):  # own == REMOTE_DIR o un padre suyo
            raise RetentionError(f"own_dir ({own}) no puede ser REMOTE_DIR ({rd}) ni contenerlo")
    for p in protected:
        rp = _real(p)
        if _inside(own, rp) or _inside(rp, own):
            raise RetentionError(f"own_dir ({own}) se solapa con {rp} (cola, runs, repo o worktrees)")
    return own


def _valid_meta(path: Path) -> dict | None:
    try:
        meta = read_json(path / "upload.json")
    except (OSError, ValueError, RecursionError):  # JSON corrupto o hostil = sin meta válido
        return None
    if isinstance(meta, dict) and is_number(meta.get("uploaded_at")) and isinstance(
            meta.get("license"), str):
        return meta
    return None


def _files(d: Path) -> list[str]:
    return sorted(str(p.relative_to(d)) for p in d.rglob("*")
                  if p.is_file() and not p.is_symlink() and p.name != "upload.json")


def _write_meta(d: Path, now: float) -> None:
    write_json(d / "upload.json", {"uploaded_at": now, "license": OWN_LICENSE, "files": _files(d)})


def register(own_dir: Path, upload_id: str, now: float) -> Path:
    """Registra una subida: escribe `upload.json` con la hora del pod. Devuelve el directorio."""
    if not UPLOAD_ID_RE.match(upload_id):
        raise RetentionError(f"upload-id inválido: {upload_id!r}")
    d = Path(own_dir) / upload_id
    if d.is_symlink() or not d.is_dir():
        raise RetentionError(f"{d}: no es un directorio de subida")
    _write_meta(d, now)
    return d


def sweep(own_dir: Path, now: float, dry_run: bool = False,
          protected: Iterable[Path] = (), remote_dir: Path | None = None,
          errors: list[str] | None = None) -> list[str]:
    """Un barrido. Devuelve los nombres de las entradas borradas (o que se borrarían con `dry_run`).

    Un fallo en una entrada (cualquier `Exception`) no corta el barrido: se anota y se sigue con las demás.
    Con `errors` se rellena esa lista; sin ella, al final se lanza `RetentionError` con todos los fallos.
    """
    own = check_own_dir(own_dir, protected, remote_dir)
    if not own.is_dir():
        return []
    deleted: list[str] = []
    failed: list[str] = []
    for entry in sorted(Path(own_dir).iterdir(), key=lambda p: p.name):
        try:
            _sweep_entry(entry, own, now, dry_run, deleted)
        except Exception as e:  # noqa: BLE001  ninguna entrada impide las demás; siempre queda registrada
            failed.append(f"{entry.name}: {e}")
    if errors is not None:
        errors.extend(failed)
    elif failed:
        raise RetentionError("barrido incompleto: " + "; ".join(failed))
    return deleted


def _remove_entry(entry: Path) -> None:
    """Borra el contenido y deja `upload.json` para el final: si algo falla, la fecha original se conserva.

    No sigue enlaces: un enlace interno se desenlaza sin tocar su destino.
    """
    first: OSError | None = None
    for child in sorted(entry.iterdir(), key=lambda p: p.name):
        if child.name == "upload.json" and not child.is_symlink():
            continue
        try:
            if child.is_symlink() or not child.is_dir():
                os.unlink(child)
            else:
                shutil.rmtree(child)
        except OSError as e:
            first = first or e
    if first is not None:
        raise first
    meta = entry / "upload.json"
    if meta.exists() or meta.is_symlink():
        os.unlink(meta)
    os.rmdir(entry)


def _sweep_entry(entry: Path, own: Path, now: float, dry_run: bool, deleted: list[str]) -> None:
    """Una entrada del barrido; conserva todas las guardas de borrado."""
    if entry.is_symlink():
        if not dry_run:
            os.unlink(entry)  # sólo el enlace, nunca su destino
        deleted.append(entry.name)
        return
    if entry.is_file():
        if dry_run:
            return
        d = own / new_id(now)
        d.mkdir()
        os.replace(entry, d / entry.name)
        _write_meta(d, now)
        return
    if not entry.is_dir():
        return
    meta = _valid_meta(entry)
    if meta is None:
        if not dry_run:  # «visto por primera vez»: nunca se borra antes de 7 días
            _write_meta(entry, now)
        return
    if meta["license"] != OWN_LICENSE or now - meta["uploaded_at"] < _RETENTION_S:
        return
    if not _inside(_real(entry), own) or _real(entry) == own:
        return
    if not dry_run:
        _remove_entry(entry)
    deleted.append(entry.name)


def guards(cfg) -> dict:
    """`protected` y `remote_dir` de una `QueueConfig`: raíz de la cola, runs, repo y worktrees."""
    prot = [cfg.root, cfg.runs] + [p for p in (cfg.repo, cfg.worktrees) if p is not None]
    return {"protected": prot, "remote_dir": Path(cfg.root).parent}


def sweep_config(cfg, now: float, dry_run: bool = False, errors: list[str] | None = None) -> list[str]:
    """Barrido con la configuración de la cola; `RetentionError` si falta `own_data_dir`."""
    if cfg.own_data_dir is None:
        raise RetentionError("own_data_dir sin configurar (GPUQ_OWN_DATA_DIR): no se barre nada")
    return sweep(cfg.own_data_dir, now, dry_run, errors=errors, **guards(cfg))
