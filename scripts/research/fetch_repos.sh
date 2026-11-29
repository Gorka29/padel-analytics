#!/usr/bin/env bash
# Clona los candidatos SIN descargar blobs grandes (pesos, vídeos) y SIN ejecutar nada.
# Uso: scripts/research/fetch_repos.sh <dir_destino>   (fuera del repo: código no confiable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${1:?destino}"; mkdir -p "$DEST"
MAX_BLOB="${MAX_BLOB:-2m}"
python3 -c 'import json,sys;[print(r["id"],r["url"]) for r in json.load(open(sys.argv[1]))["repos"] if r["url"]]' \
  "$ROOT/research/inventory/candidates.json" | while read -r id url; do
  d="$DEST/$id"
  if [ -d "$d/.git" ]; then echo "= $id (ya existe)"; continue; fi
  if timeout 300 git clone -q --depth 300 --filter=blob:limit=$MAX_BLOB --no-checkout "$url" "$d" 2>"$DEST/$id.err"; then
    # checkout sólo de ficheros pequeños: los grandes quedan listados pero no descargados
    git -C "$d" ls-tree -r -l HEAD | awk -v m=2097152 '$4!="-" && $4<m {sub(/^[^\t]*\t/,""); print}' > "$d.small"
    if [ -s "$d.small" ]; then
      git -C "$d" -c core.hooksPath=/dev/null checkout -q HEAD --pathspec-from-file="$d.small" 2>>"$DEST/$id.err"
    fi
    rm -f "$d.small"; echo "+ $id $(git -C "$d" rev-parse --short HEAD)"
  else
    echo "! $id: $(tail -1 "$DEST/$id.err")"
  fi
done
