"""`gh` simulado para probar `pr_meta.py` y `post_pr_comment.py` como cajas negras.

Lee `FAKE_GH_DIR`. Cada llamada se anota como una línea JSON `{"argv": [...], "stdin": "..."}` en
`$FAKE_GH_DIR/gh.log`. `pr view N ...` imprime `$FAKE_GH_DIR/pr-N.json` (si no existe: `no pull requests
found` en stderr y sale 1); `pr edit` y `pr comment` salen 0; cualquier otra orden sale 97.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    d = Path(os.environ["FAKE_GH_DIR"])
    argv = sys.argv[1:]
    stdin = ""
    if argv[:2] == ["pr", "comment"] and "-" in argv:
        stdin = sys.stdin.read()
    with (d / "gh.log").open("a") as fh:
        fh.write(json.dumps({"argv": argv, "stdin": stdin}) + "\n")
    if argv[:2] == ["pr", "view"] and len(argv) > 2:
        f = d / f"pr-{argv[2]}.json"
        if not f.exists():
            print("no pull requests found", file=sys.stderr)
            return 1
        sys.stdout.write(f.read_text())
        return 0
    if argv[:2] in (["pr", "edit"], ["pr", "comment"]):
        return 0
    return 97


if __name__ == "__main__":
    raise SystemExit(main())
