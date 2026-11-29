#!/usr/bin/env python3
"""Tabla Markdown factual a partir de research/inventory/repos.json (sin juicio humano)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "research/inventory/repos.json").read_text())
print("| Repo | Prior. | SHA analizado | Último commit | Commits vistos | Autores | Licencia (fichero) "
      "| .py / LOC | Notebooks | Ficheros test | CI | Pesos en repo |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in d["repos"]:
    if r["status"] != "audited":
        print(f"| {r['id']} | {r['priority']} | — | — | — | — | {r['status']} | — | — | — | — | — |")
        continue
    w = ", ".join(f"{Path(x['path']).name} ({x['bytes'] / 1e6:.1f} MB)" for x in r["weights"]) or "—"
    lic = r["license"]["spdx_guess"]
    print(f"| [{r['id']}]({r['url']}) | {r['priority']} | `{r['sha'][:10]}` | {r['last_commit'][:10]} "
          f"| {r['commits_seen']}{'+' if r['history_truncated'] else ''} | {r['authors_seen']} | {lic} "
          f"| {r['python_files']} / {r['python_loc']} | {r['notebooks']} | {r['test_files']} "
          f"| {'sí' if r['ci'] else 'no'} | {w} |")
