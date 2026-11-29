#!/usr/bin/env bash
# Reproduce toda la auditoría factual. Los clones van FUERA del repo (código no confiable).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${1:-${TMPDIR:-/tmp}/padel-research-clones}"
"$ROOT/scripts/research/fetch_repos.sh" "$DEST"
python3 -I "$ROOT/scripts/research/audit_repos.py" "$DEST" > "$ROOT/research/inventory/repos.json"
python3 -I "$ROOT/scripts/research/capability_signals.py" "$DEST" > "$ROOT/research/inventory/capability_signals.json"
python3 -I "$ROOT/scripts/research/audit_table.py" > "$ROOT/docs/research/_generated_repo_table.md"
echo "OK: research/inventory/*.json y docs/research/_generated_repo_table.md actualizados"
