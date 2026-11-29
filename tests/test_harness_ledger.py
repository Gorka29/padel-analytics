"""Unitarios de `scripts/harness/ledger.py` (LG1-LG4 de T-170)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/harness"))
import ledger

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/harness/ledger.py"


def _write_log(path: Path, events: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return path


def test_lg1_parse_result_sums_every_result_event(tmp_path):
    """Corregido el 2026-11-30: con subagentes en segundo plano, `claude -p` emite un `result` por tramo
    (visto en el paso 29 de la primera noche: 17, 1, 0 y 3 turnos). Contar sólo el último infravaloraba."""
    log = _write_log(tmp_path / "l.jsonl", [
        {"type": "result", "num_turns": 1, "duration_ms": 10, "usage": {"input_tokens": 1}},
        {"type": "assistant"},
        {"type": "result", "num_turns": 9, "duration_ms": 90,
         "usage": {"input_tokens": 5, "output_tokens": 6, "cache_creation_input_tokens": 7,
                   "cache_read_input_tokens": None}},
    ])
    got = ledger.parse_result(log)
    assert got == {"num_turns": 10, "duration_ms": 100, "input_tokens": 6, "output_tokens": 6,
                   "cache_creation_input_tokens": 7, "cache_read_input_tokens": None}


def test_lg2_turns_since_boundary_and_unreadable_rows(tmp_path, capsys):
    now = datetime.now().astimezone().replace(microsecond=0)
    f = tmp_path / "ledger.csv"
    rows = [
        [(now - timedelta(days=7) + timedelta(seconds=60)).isoformat(), "1", "ok", "5"],
        [(now - timedelta(days=7) - timedelta(seconds=60)).isoformat(), "2", "ok", "100"],
        ["no-es-fecha", "3", "ok", "1000"],
        [now.isoformat(), "4", "ok", ""],
    ]
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(ledger.HEADER)
        for r in rows:
            w.writerow(r + [""] * (len(ledger.HEADER) - len(r)))
    r = subprocess.run([sys.executable, str(SCRIPT), "turns", "--file", str(f), "--days", "7",
                        "--now", now.isoformat()], capture_output=True, text=True, check=False)
    assert r.returncode == 0
    assert r.stdout.strip() == "5"
    assert "2 filas ignoradas" in r.stderr
    assert ledger.turns_since(f, now - timedelta(days=7)) == (5, 2)
    assert ledger.turns_since(tmp_path / "nada.csv", now) == (0, 0)


def test_lg3_append_rotates_file_with_other_header(tmp_path):
    f = tmp_path / "ledger.csv"
    old = "fecha,otra\n2026-01-01,1\n"
    f.write_text(old)
    ledger.append_row(f, 1, "ok", None)
    rotated = [p for p in tmp_path.glob("ledger-*.csv")]
    assert len(rotated) == 1 and rotated[0].read_text() == old
    rows = list(csv.reader(f.open()))
    assert rows[0] == ledger.HEADER and len(rows) == 2


def test_lg4_append_with_missing_log_writes_empty_cells(tmp_path):
    f = tmp_path / ".harness/ledger.csv"
    r = subprocess.run([sys.executable, str(SCRIPT), "append", "--file", str(f), "--step", "2",
                        "--verdict", "failed", "--log", str(tmp_path / "no-existe.jsonl")], check=False)
    assert r.returncode == 0
    (row,) = list(csv.DictReader(f.open()))
    assert row["step"] == "2" and row["verdict"] == "failed"
    assert all(row[k] == "" for k in ledger.NUMERIC)
    datetime.fromisoformat(row["timestamp"])
