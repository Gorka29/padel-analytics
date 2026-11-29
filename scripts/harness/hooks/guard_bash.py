#!/usr/bin/env python3
"""Hook PreToolUse(Bash): bloquea atajos que romperían el harness.

Exit 2 => la orden no se ejecuta y el motivo vuelve a Claude.
"""
import json
import os
import re
import sys

cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")

RULES = [
    (r"--no-verify", "No se permite saltarse hooks de git (--no-verify)."),
    # Sólo cuando main/master es el destino del push (no si aparece en otro comando encadenado).
    (r"\bgit\s+push\b[^;&|\n]*\s(\S*:)?(refs/heads/)?(main|master)(?=\s|$|[;&|])",
     "No se hace push directo a main: usa la rama del harness."),
    # Push forzado en cualquier posición: --force, --force-with-lease, -f (también -uf...), +refspec.
    (r"\bgit\s+push\b[^;&|\n]*\s(--force|-[a-zA-Z]*f\b|\+\S)",
     "No se permite push forzado."),
    (r"\bpytest\b.*(--deselect|-p\s+no:|--co\b)", "No deselecciones tests para pasar el gate."),
    (r"\b(rm|mv)\b.*\btests/", "No borres ni muevas tests; si uno es incorrecto, corrígelo y explícalo."),
    (r"\bANTHROPIC_API_KEY\b", "El harness usa la suscripción Max: no toques ANTHROPIC_API_KEY."),
    (r"configs/remote\.env\b(?!\.example)", "configs/remote.env contiene secretos: no lo leas ni lo modifiques."),
]
if os.environ.get("HARNESS_ALLOW_PUSH") != "1":
    RULES.append((r"\bgit\s+push\b", "Push desactivado (HARNESS_ALLOW_PUSH!=1)."))

for pattern, reason in RULES:
    if re.search(pattern, cmd):
        print(f"Bloqueado por guard_bash: {reason}", file=sys.stderr)
        sys.exit(2)
sys.exit(0)
