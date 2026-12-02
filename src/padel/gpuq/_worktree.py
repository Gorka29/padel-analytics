"""Prepara el worktree de un commit y ejecuta el comando dentro (T-214). Sólo `os`/`subprocess`/`sys`:
no importa `padel` (como `_launch.py`).

`argv = [repo, worktrees_root, sha, "--", *comando]`. Corre DENTRO del grupo de procesos del trabajo (tras la
compuerta de `proc.json`): la preparación se cobra en `ledger.csv`, la para `cancel` y cuenta para
`max_gpu_minutes`. Si falla: `[gpuq] checkout <sha> falló: …` y código 3.
"""

import os
import subprocess
import sys

EXIT_CHECKOUT = 3


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, env=env,
                          check=False)


def prepare(repo: str, root: str, sha: str) -> str:
    """Devuelve la ruta del worktree de `sha` (lo crea si no existe). Lanza `RuntimeError`."""
    wt = os.path.join(root, sha)
    if os.path.exists(os.path.join(wt, ".git")):
        return wt
    if _git(repo, "cat-file", "-e", f"{sha}^{{commit}}").returncode != 0:
        r = _git(repo, "fetch", "--quiet", "origin", sha)
        if r.returncode != 0:
            raise RuntimeError(f"el commit no está en el repo ni en origin: {r.stderr.strip()[-300:]}")
    os.makedirs(root, exist_ok=True)
    r = _git(repo, "worktree", "add", "--detach", wt, sha)
    if r.returncode != 0:
        raise RuntimeError(f"git worktree add: {r.stderr.strip()[-300:]}")
    return wt


def main(argv: list[str]) -> None:
    repo, root, sha = argv[0], argv[1], argv[2]
    command = argv[argv.index("--") + 1:]
    try:
        wt = prepare(repo, root, sha)
        os.chdir(wt)
    except (RuntimeError, OSError) as e:
        print(f"[gpuq] checkout {sha} falló: {e}", flush=True)
        os._exit(EXIT_CHECKOUT)
    try:
        os.execvp(command[0], command)
    except OSError as e:
        print(f"[gpuq] no se pudo lanzar {command[0]!r} en {wt}: {e}", flush=True)
        os._exit(127)


if __name__ == "__main__":
    main(sys.argv[1:])
