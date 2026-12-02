"""Prepara el worktree de un commit y ejecuta el comando dentro (T-214). Sólo `os`/`subprocess`/`sys`:
no importa `padel` (como `_launch.py`).

`argv = [repo, worktrees_root, sha, "--", *comando]`. Corre DENTRO del grupo de procesos del trabajo (tras la
compuerta de `proc.json`): la preparación se cobra en `ledger.csv`, la para `cancel` y cuenta para
`max_gpu_minutes`. Si falla: `[gpuq] checkout <sha> falló: …` y código 3.
"""

import os
import shutil
import subprocess
import sys

EXIT_CHECKOUT = 3


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, env=env,
                          check=False)


def _marker(root: str, sha: str) -> str:
    """Marcador de worktree completo, FUERA del árbol (el árbol lo gestiona git)."""
    return os.path.join(root, f".complete-{sha}")


def _discard(repo: str, wt: str) -> None:
    """Retira un worktree incompleto o sin `.git` para poder recrearlo."""
    # Doble --force: un `worktree add` matado con SIGKILL deja el metadato `locked` («initializing»).
    _git(repo, "worktree", "remove", "--force", "--force", wt)
    shutil.rmtree(wt, ignore_errors=True)
    _git(repo, "worktree", "prune")


def prepare(repo: str, root: str, sha: str) -> str:
    """Devuelve la ruta del worktree de `sha` (lo crea si no existe). Lanza `RuntimeError`.

    Sólo se reutiliza si el marcador de completado existe: un `worktree add` interrumpido (cancel, tope de
    minutos) deja un árbol a medias que se retira y se recrea.
    """
    wt = os.path.join(root, sha)
    marker = _marker(root, sha)
    if os.path.exists(marker) and os.path.exists(os.path.join(wt, ".git")):
        return wt
    if _git(repo, "cat-file", "-e", f"{sha}^{{commit}}").returncode != 0:
        r = _git(repo, "fetch", "--quiet", "origin", sha)
        if r.returncode != 0:
            raise RuntimeError(f"el commit no está en el repo ni en origin: {r.stderr.strip()[-300:]}")
    os.makedirs(root, exist_ok=True)
    if os.path.exists(marker):
        os.unlink(marker)
    _discard(repo, wt)  # también cubre metadato bloqueado sin árbol (`lexists` no lo vería)
    r = _git(repo, "worktree", "add", "--force", "--force", "--detach", wt, sha)
    if r.returncode != 0:
        raise RuntimeError(f"git worktree add: {r.stderr.strip()[-300:]}")
    with open(marker, "w") as f:
        f.write(sha + "\n")
    return wt


def with_source_on_path(wt: str) -> None:
    """`<worktree>/src` delante en `PYTHONPATH`: el trabajo importa el `padel` del commit, no el instalado."""
    src = os.path.join(wt, "src")
    if os.path.isdir(src):
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = src + (os.pathsep + old if old else "")


def main(argv: list[str]) -> None:
    repo, root, sha = argv[0], argv[1], argv[2]
    command = argv[argv.index("--") + 1:]
    try:
        wt = prepare(repo, root, sha)
        os.chdir(wt)
        with_source_on_path(wt)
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
