"""El harness depende de que el backlog sea parseable: si alguien rompe el formato, falla aquí."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("backlog", ROOT / "scripts/harness/backlog.py")
backlog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backlog)


def test_roadmap_is_parseable_and_consistent():
    tasks = backlog.parse()
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "IDs de tarea duplicados"
    known = set(ids)
    for t in tasks:
        assert t["status"] in {" ", "x", "~"}
        for d in t["deps"]:
            assert d in known, f"{t['id']} depende de {d}, que no existe"
        assert len(t["body"]) >= 1


def test_blocking_tags_are_skipped_unless_allowed():
    tasks = backlog.parse()
    plain = {t["id"] for t in backlog.eligible(tasks, set())}
    for t in tasks:
        if t["id"] in plain:
            assert not (t["tags"] & backlog.BLOCKING_TAGS)
