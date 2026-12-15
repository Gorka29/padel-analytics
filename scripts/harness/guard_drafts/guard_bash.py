#!/usr/bin/env python3
"""Hook PreToolUse(Bash): bloquea atajos que romperían el harness. BORRADOR (T-152 + T-261).

Esto es un BORRADOR en `scripts/harness/guard_drafts/`: el agente no puede escribir en `proposed/` ni en `hooks/`.
Ningún script lo aplica. Una persona lo revisa (`git diff --no-index scripts/harness/proposed/guard_bash.py
scripts/harness/guard_drafts/guard_bash.py`), lo mueve a `scripts/harness/proposed/guard_bash.py` y ejecuta
`scripts/harness/apply_guard_update.sh`. `doctor.py` avisa (`guard-draft-pending`) mientras exista y difiera.
Es `proposed/guard_bash.py` más `check_research`, `default_roots`, `REPO` y `check_gh_write` (T-261); `check()` no
cambia.

Regla de escritura en GitHub (T-261), `check_gh_write`: deniega toda escritura REST con `gh api` (método distinto de
GET/HEAD, o `-f/-F/--field/--raw-field/--input`, que implican POST), toda mutación GraphQL (o consulta no en línea),
`gh issue comment` y `gh alias set|import`, y cualquier orden con `gh` que no se pueda analizar (`$` fuera de comillas
simples, `$(`, `bash -c`, `xargs`...). Los comentarios sólo con `post_pr_comment.py`; la `HUMAN-DECISION` la escribe una
persona desde la web de GitHub o una terminal fuera de Claude. Límite: no cierra los caminos por código (un script
propio, `curl` con el token): sólo la orden directa de la shell.

Exit 2 => la orden no se ejecuta y el motivo vuelve a Claude.

Qué añade a la versión anterior (que sólo reconocía `git push` literal):
- analiza cada segmento de la orden con shlex: `git -C x push`, `git -c a=b push`, `cd x && git push`,
  `env X=1 git push` y similares ya no se cuelan;
- falla cerrado ante lo que no puede analizar con seguridad: comillas sin cerrar, `$(...)`, backticks,
  `eval`, `bash -c`/`sh -c` o `xargs` que contengan un push, asignaciones de entorno delante de git,
  y alias o configuración de push/remote;
- el único camino de push es `scripts/harness/ship_pr.py`; `git push` en crudo sólo con
  HARNESS_ALLOW_PUSH=1 (sesiones en la nube), y aun así nunca forzado, nunca a main/master ni borrando ramas;
- bloquea `gh pr merge|comment|review` y la API de merge: merges sólo por `merge_pr.py` y comentarios sólo
  por `post_pr_comment.py` (que validan gates y marcadores);
- bloquea escribir en las guardas por la shell (redirecciones, cp, mv, sed -i, tee… sobre
  `scripts/harness/hooks/` o `.claude/settings.json`) y ejecutar `apply_guard_update.sh`.

Regla de investigación (T-152, ADR-007, `researcher.md`), `check_research`: deniega ejecutar código de un clon de
investigación (intérpretes, pip/make/npm/pytest, scripts, git con ganchos) y cargar pickles o pesos de terceros desde
él. Un clon es cualquier ruta que, tras `realpath`, cae bajo una raíz no confiable (`/tmp`, `$TMPDIR`,
`HARNESS_RESEARCH_DIRS`, ...) y fuera del repo. Leer (`cat`, `grep`, `git log`) pasa. Modela `cd`, `pushd`/`popd`,
`cd -`/`~-`, subshells `( ... )` (su `cd` no sale), `env -C`/`--chdir` y `sudo -D`. Falla cerrado: `mktemp` o
`git clone` hacia una variable cuentan como "la orden toca un clon", y entonces `$(`, variables sin resolver (también
dentro de código en línea y de valores de `PYTHONPATH`/`PATH`...), formas de pila no modeladas (`popd +N`, `pushd -N`)
y envoltorios que reciben la orden en una cadena (`tmux`, `su -c`, `flock -c`, `watch`, `script -c`) se deniegan.
Copiar o enlazar un script o directorio del clon (`cp`, `ln`, `mv`, `rsync`, `tar`...) y ejecutar algo después en la
misma orden se deniega. Límites conocidos: copiar pesos del clon al repo (`cp`) pasa (luego frena `load_weights`,
ADR-007); `ssh` queda fuera; una variable desconocida sólo se deniega si la orden ya toca un clon; sin analizar
`${TMPDIR%/}`, `~usuario/..`, rutas armadas por trozos (`D=/tm; ${D}p/...`) ni `os.environ[...]` en código en línea;
una pipeline `cd x | ...` se trata como `cd` real (conservador). si importara código editable por el agente, la guarda dejaría de ser de una persona.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

TEXT_RULES = [
    (r"--no-verify", "No se permite saltarse hooks de git (--no-verify)."),
    (r"\bpytest\b.*(--deselect|-p\s+no:|--co\b)", "No deselecciones tests para pasar el gate."),
    (r"\b(rm|mv)\b.*\btests/", "No borres ni muevas tests; si uno es incorrecto, corrígelo y explícalo."),
    (r"\bANTHROPIC_API_KEY\b", "El harness usa la suscripción Max: no toques ANTHROPIC_API_KEY."),
    (r"configs/remote\.env\b(?!\.example)", "configs/remote.env contiene secretos: no lo leas ni lo modifiques."),
    (r"\bgh\b[^;&|\n]*\bpr\s+(merge|comment|review)\b",
     "Merges sólo con scripts/harness/merge_pr.py y comentarios sólo con scripts/harness/post_pr_comment.py."),
    (r"\bgh\b[^;&|\n]*\bapi\b[^;&|\n]*/merge\b", "Merges sólo con scripts/harness/merge_pr.py."),
    (r"apply_guard_update", "Las guardas las actualiza un humano, no el agente."),
]
GUARDED_PATHS = re.compile(r"scripts/harness/hooks\b|\.claude/settings(\.local)?\.json")
WRITE_HINTS = re.compile(r">\s*['\"]?\S*(scripts/harness/hooks|\.claude/settings)|\btee\b|\bcp\b|\bmv\b|\bsed\b[^|;&]*\s-i|\brm\b|\bchmod\b|\bln\b|\binstall\b|"
                         r"\btruncate\b|\bdd\b|\bperl\b[^|;&]*\s-i|\bpython3?\b[^|;&]*\s-c\b|\bgit\s+(checkout|restore)\b")

GIT_GLOBAL_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path",
                         "--super-prefix", "--config-env"}
SHELLS = {"bash", "sh", "zsh", "dash", "eval", "exec", "xargs", "env", "command", "nohup", "time",
          "timeout", "nice", "sudo", "doas", "watch"}
FORCE_FLAGS = {"-f", "--force", "--force-with-lease", "--force-if-includes", "--mirror", "--delete",
               "-d", "--prune", "--all", "--no-verify"}
PROTECTED = {"main", "master"}
OPERATORS = {";", "&&", "||", "|", "&", "(", ")", "\n", ";;", "|&"}


def segments(cmd: str) -> list[list[str]]:
    """Trocea en segmentos por operadores de la shell. ValueError si no se puede analizar."""
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    out, cur = [], []
    for tok in lex:
        if tok in OPERATORS or set(tok) <= set(";&|()"):
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


def base(tok: str) -> str:
    return tok.rsplit("/", 1)[-1]


def check_push_args(args: list[str]) -> str | None:
    for a in args:
        if a in FORCE_FLAGS or a.startswith(("--force", "--mirror", "--delete")):
            return f"push no permitido con {a}."
        if re.fullmatch(r"-[a-zA-Z]+", a) and set(a[1:]) & {"f", "d"}:
            return f"push no permitido con {a} (forzado o borrado)."
        if a.startswith("+"):
            return "No se permite push forzado (+refspec)."
        if a.startswith(":"):
            return "No se permite borrar ramas remotas."
        dst = a.split(":", 1)[-1]
        if base(dst.replace("refs/heads/", "")) in PROTECTED and not a.startswith("-"):
            return "No se hace push a main/master: el camino es una rama de tarea y un PR."
    return None


def check_git(tokens: list[str], allow_push: bool) -> str | None:
    i = 1
    while i < len(tokens) and tokens[i].startswith("-"):
        opt = tokens[i].split("=", 1)[0]
        if opt == "-c" and i + 1 < len(tokens) and re.search(r"alias|push|remote|hook", tokens[i + 1], re.IGNORECASE):
            return "No se permite configurar alias, push, remotes ni hooks al vuelo (git -c)."
        if "=" in tokens[i] and re.search(r"alias|push|remote|hook", tokens[i], re.IGNORECASE):
            return "No se permite configurar alias, push, remotes ni hooks al vuelo."
        i += 2 if opt in GIT_GLOBAL_WITH_VALUE and "=" not in tokens[i] else 1
    if i >= len(tokens):
        return None
    sub, rest = tokens[i], tokens[i + 1:]
    if sub == "config" and any(re.match(r"(alias|remote|push|core\.hooksPath)", t, re.IGNORECASE) for t in rest):
        return "No se permite tocar alias, remotes, push ni hooksPath con git config."
    if sub in ("remote",) and rest[:1] and rest[0] in ("add", "set-url", "rename", "remove", "rm"):
        return "No se permite cambiar remotes."
    if sub == "push":
        if not allow_push:
            return ("El único camino de push es scripts/harness/ship_pr.py "
                    "(git push en crudo sólo con HARNESS_ALLOW_PUSH=1).")
        return check_push_args(rest)
    return None


def check(cmd: str, allow_push: bool) -> str | None:
    """Devuelve el motivo del bloqueo o None si la orden puede ejecutarse."""
    for pattern, reason in TEXT_RULES:
        if re.search(pattern, cmd):
            return reason
    if GUARDED_PATHS.search(cmd) and WRITE_HINTS.search(cmd):
        return "Las guardas (hooks y .claude/settings.json) sólo las cambia un humano."
    mentions_push = re.search(r"\bpush\b", cmd) is not None
    if mentions_push and re.search(r"\$\(|`|<\(", cmd) and re.search(r"\bgit\b", cmd):
        return "No se permite git push dentro de sustituciones de órdenes."
    try:
        segs = segments(cmd)
    except ValueError:
        return "Orden con git push que no se puede analizar." if mentions_push else None
    for toks in segs:
        j = 0
        while j < len(toks) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", toks[j]):
            j += 1
        toks_after_env = toks[j:]
        if not toks_after_env:
            continue
        head = base(toks_after_env[0])
        if head in SHELLS and any(re.search(r"\b(push|merge)\b", t) for t in toks_after_env[1:]):
            return f"No se permite envolver push o merge en {head}."
        if head == "git":
            if j > 0:
                return "No se permiten variables de entorno delante de git."
            reason = check_git(toks_after_env, allow_push)
            if reason:
                return reason
    return None


# ----------------------------------------------------------------------------- regla de investigación (T-152)

REPO = str(Path(__file__).resolve().parents[3])  # scripts/harness/<dir>/guard_bash.py -> raíz del repo
UNTRUSTED_ROOTS = ("/tmp", "/private/tmp", "/var/tmp", "/var/folders", "/private/var/folders")

INTERP_NAMES = {"node", "deno", "bun", "ruby", "perl", "php", "Rscript", "julia", "lua", "java", "bash", "sh",
                "zsh", "dash", "ksh", "fish", "pwsh", "source", ".", "pypy", "pypy3", "tcsh", "csh", "awk", "gawk",
                "mawk", "nawk", "osascript", "expect", "tclsh", "wish", "groovy", "kotlin", "scala", "swift",
                "elixir", "escript", "runghc", "racket", "guile", "xonsh", "nu", "sbcl", "clojure", "clj"}
CLI_LOADERS = {"padel", "yolo"}
PICKLE_EXTS = (".pt", ".pth", ".pkl", ".pickle", ".joblib", ".ckpt", ".bin", ".h5", ".keras", ".pth.tar",
               ".pt.tar", ".pkl.gz", ".pickle.gz", ".pkl.bz2", ".pkl.xz", ".npz", ".dill", ".mar")
BUILD_TOOLS = {"pip", "pip3", "uv", "uvx", "pipx", "pdm", "hatch", "rye", "poetry", "pipenv", "conda", "mamba",
               "make", "gmake", "cmake", "ninja", "meson", "npm", "npx", "pnpx", "bunx", "yarn", "pnpm", "cargo",
               "go", "mvn", "gradle", "bazel", "tox", "nox", "pre-commit", "pytest", "unittest", "mypy", "pylint",
               "jupyter", "docker", "gem", "bundle", "composer", "easy_install"}
# módulos de `python -m` que ejecutan el script que reciben como primer argumento
RUNNER_MODULES = {"runpy", "cProfile", "profile", "trace", "pdb", "code", "idlelib", "timeit"}
# opciones que sólo dicen dónde escribir: su valor no es un fichero que se cargue
OUTPUT_OPTS = {"--out", "--output", "--log", "--logfile", "--log-file", "--junitxml", "--basetemp", "--out-dir",
               "--output-dir", "--outdir", "--save", "--save-dir", "--dump", "--report", "-o"}
DANGEROUS_ENV = {"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "PATH", "NODE_PATH",
                 "NODE_OPTIONS", "BASH_ENV", "ENV", "GIT_EXEC_PATH", "PERL5LIB", "PERL5OPT", "RUBYLIB", "RUBYOPT",
                 "CLASSPATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
                 "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS"}
SHELL_KEYWORDS = {"then", "do", "else", "elif", "!", "{", "if", "while", "until"}
SCRIPT_EXTS = (".py", ".pyw", ".sh", ".bash", ".zsh", ".ksh", ".fish", ".csh", ".js", ".mjs", ".cjs", ".ts", ".rb",
               ".pl", ".pm", ".php", ".awk", ".lua", ".r", ".jl", ".tcl", ".exp", ".scpt", ".command", ".ps1",
               ".bat", ".cmd", ".jar", ".so", ".dylib", ".groovy", ".kts", ".swift")
# órdenes que leen, listan, copian o comprimen ficheros sin ejecutarlos: pueden recibir scripts del clon
READERS = {"cat", "head", "tail", "less", "more", "bat", "nl", "tac", "grep", "egrep", "fgrep", "rg", "ag", "ack",
           "wc", "file", "strings", "hexdump", "xxd", "od", "sha256sum", "sha1sum", "shasum", "md5sum", "md5",
           "cksum", "b2sum", "ls", "ll", "tree", "find", "fd", "stat", "du", "df", "diff", "cmp", "comm", "sort",
           "uniq", "cut", "tr", "cp", "mv", "rm", "ln", "mkdir", "rmdir", "touch", "chmod", "chown", "rsync", "unzip",
           "zip", "tar", "gzip", "gunzip", "zcat", "bzip2", "xz", "7z", "ffprobe", "ffmpeg", "echo", "printf",
           "test", "[", "basename", "dirname", "realpath", "readlink", "pwd", "open", "jq", "yq", "curl", "wget",
           "ssh", "scp", "true", "false", "which", "type", "whereis", "mktemp", "sed", "tee", "xdg-open", "pbcopy"}
WRAPPERS = {  # nombre -> (opciones que llevan valor, argumentos posicionales a saltar)
    "nohup": (set(), 0), "time": (set(), 0), "command": (set(), 0), "exec": (set(), 0), "builtin": (set(), 0),
    "caffeinate": ({"-t", "-w"}, 0), "stdbuf": ({"-i", "-o", "-e"}, 0), "setsid": (set(), 0),
    "sudo": ({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U", "-D", "-R", "-T"}, 0), "doas": ({"-u", "-C"}, 0),
    "arch": ({"-arch"}, 0), "xcrun": ({"-sdk", "--sdk", "-toolchain", "--toolchain"}, 0),
    "ionice": ({"-c", "-n", "-p", "-t"}, 0), "flock": ({"-w", "-E"}, 1), "taskset": (set(), 1),
    "unbuffer": (set(), 0), "busybox": (set(), 0), "nice": ({"-n"}, 0), "timeout": ({"-s", "-k"}, 1),
}
LOADERS = re.compile(r"\b(c?[Pp]ickle|dill|cloudpickle|joblib|torch|pd|pandas)\s*\.\s*"
                     r"(load|loads|read_pickle|Unpickler)\b|allow_pickle\s*=\s*True|\bYOLO\s*\(|load_model\s*\(")
TMP_HINT = re.compile(r"TMPDIR|gettempdir|/tmp|scratchpad")
ASSIGN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
PATH_IN_TEXT = re.compile(r"(?<![\w:.\-/])((?:~|\$\{[A-Za-z_]\w*:?-[^}]*\}|\$\{?(?:TMPDIR|HOME|PWD)\}?|/)"
                          r"[^\s'\"`;|&<>()]*)")
FILE_URL = re.compile(r"file://(/[^\s'\"`;|&<>()]*)")
VAR_DEFAULT = re.compile(r"\$\{([A-Za-z_]\w*):?-([^}]*)\}")
VAR_REF = re.compile(r"\$(?:\{(TMPDIR|HOME|PWD)\}|(TMPDIR|HOME|PWD)(?![A-Za-z0-9_]))")
GLOB_CHARS = re.compile(r"[*?\[]")
BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")
CODE_FLAGS = {"-c", "-e", "-E", "-p", "--eval", "--print", "--command"}
CREATES = re.compile(r"\bgit\b[^;&|\n]*\bclone\b[^;&|\n]*\$")  # `git clone ... $var`
MKTEMP = re.compile(r"\$\(\s*mktemp\b([^)]*)\)|`\s*mktemp\b([^`]*)`")
MKTEMP_ANY = re.compile(r"\bmktemp\b")
LAUNDER = {"cp", "mv", "ln", "rsync", "install", "ditto", "tar", "unzip", "7z"}
WHOLE_ARGS = {"tar", "unzip", "7z"}  # fuente y destino se mezclan: se miran todos los argumentos
# envoltorios que reciben la orden a ejecutar como una única cadena
STRING_WRAPPERS = {"tmux", "su", "flock", "watch", "script", "screen", "runuser", "sg", "parallel", "dtach",
                   "abduco", "at", "batch", "newgrp"}
MARKERS = [
    ("$(", re.compile(r"\$\(")), ("comillas invertidas", re.compile("`")), ("<(", re.compile(r"<\(")),
    ("eval", re.compile(r"\beval\b")),
    ("bash -c", re.compile(r"\b(?:ba|z|da|k)?sh\s+(?:-\S+\s+)*-\w*c\b")),
    ("xargs", re.compile(r"\bxargs\b")),
    ("find -exec", re.compile(r"\bfind\b.*\s-(?:exec|execdir|ok|okdir)\b")),
]
HEREDOC = re.compile(r"\b(?:i?python[\d.]*w?|node|deno|bun|ruby|perl|php|julia|Rscript|lua|bash|zsh|sh|dash|ksh)\b"
                     r"[^\n]*<<")

HOW = ("Léelo con cat/grep/git log, inspecciona pickles con python -m pickletools o unzip -l, y ejecuta o carga "
       "sólo en un sandbox (ADR-007, researcher.md).")


def _exec(what: str) -> str:
    return f"ejecutar código de un clon de investigación ({what}). {HOW} Los scripts del repo se lanzan desde la raíz."


def _install(what: str) -> str:
    return f"instalar o construir desde un clon ({what}). {HOW}"


def _pickle(what: str) -> str:
    return f"cargar pickles o pesos de terceros ejecuta código ({what}). {HOW}"


def _unparsable(marker: str, what: str) -> str:
    return (f"orden que mezcla un clon con {marker} ({what}): no se puede analizar. "
            f"Divídela en órdenes simples (cat/grep/git log) o usa un sandbox (ADR-007).")


def default_roots(env: Mapping[str, str]) -> list[str]:
    """Raíces no confiables: temporales del sistema, `$TMPDIR` y `HARNESS_RESEARCH_DIRS` (separadas por os.pathsep)."""
    roots = list(UNTRUSTED_ROOTS)
    if env.get("TMPDIR"):
        roots.append(env["TMPDIR"])
    roots += [p for p in env.get("HARNESS_RESEARCH_DIRS", "").split(os.pathsep) if p]
    return roots


def _under(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


class _Ctx:
    """Resolución de rutas: `realpath` en las dos partes y comparación por componentes."""

    def __init__(self, roots: Sequence[str], repo: str, env: Mapping[str, str] | None):
        env = env or {}
        self.vars = {"TMPDIR": env.get("TMPDIR") or (roots[0] if roots else "/tmp"),
                     "HOME": env.get("HOME") or "/home/user"}
        self.repo = os.path.realpath(repo)
        self.roots = [r for r in (os.path.realpath(x) for x in roots if x) if r != "/"]
        self._cache: dict[str, str | None] = {}

    def expand(self, tok: str, cwd: str = "/") -> str:
        """Expande `~`, `$TMPDIR`, `$HOME`, `$PWD` y `${VAR:-valor}` (variable desconocida: su valor por defecto)."""
        if tok == "~" or tok.startswith("~/"):
            tok = self.vars["HOME"] + tok[1:]

        def known(m):
            name = m.group(1) or m.group(2)
            return cwd if name == "PWD" else self.vars[name]

        def default(m):
            name = m.group(1)
            if name == "PWD":
                return cwd
            return self.vars.get(name) or m.group(2)

        return VAR_REF.sub(known, VAR_DEFAULT.sub(default, tok))

    def reals(self, tok: str, cwd: str) -> tuple[list[str], bool]:
        """Rutas reales a las que puede apuntar `tok` (globs y llaves incluidos) y si hay un glob sin
        coincidencias. Lista vacía si quedan variables sin resolver."""
        t = self.expand(tok, cwd)
        if "$" in t or "\x00" in t:
            return [], False
        out: list[str] = []
        unmatched = False
        for cand in _braces(t):
            if cand.startswith("/"):
                p = cand
            else:
                p = os.path.join(glob.escape(cwd) if GLOB_CHARS.search(cand) else cwd, cand)
            if GLOB_CHARS.search(cand):
                found = sorted(glob.glob(p))[:64]
                unmatched = unmatched or not found
                out += [os.path.realpath(m) for m in found] or [os.path.realpath(p)]
                continue
            if p not in self._cache:
                self._cache[p] = os.path.realpath(p)
            out.append(self._cache[p])
        return out, unmatched

    def path(self, tok: str, cwd: str) -> str | None:
        """Primera ruta real de `tok` (relativa a `cwd`), o None si tiene variables sin resolver."""
        reals, _ = self.reals(tok, cwd)
        return reals[0] if reals else None

    def is_clone(self, real: str) -> bool:
        if _under(real, self.repo):
            return False
        return any(_under(real, r) for r in self.roots)

    def clone_of(self, tok: str, cwd: str) -> str | None:
        for real in self.reals(tok, cwd)[0]:
            if self.is_clone(real):
                return real
        return None

    def untrusted(self, cwd: str) -> bool:
        return self.is_clone(os.path.realpath(cwd))

    def mention(self, text: str, cwd: str = "/") -> str | None:
        """Primera ruta absoluta (o con ~ / $TMPDIR / file://) del texto que cae en un clon."""
        for m in PATH_IN_TEXT.finditer(text):
            found = self.clone_of(m.group(1), cwd)
            if found:
                return found
        for m in FILE_URL.finditer(text):
            found = self.clone_of(m.group(1), cwd)
            if found:
                return found
        return None

    def arg_clone(self, arg: str, cwd: str) -> str | None:
        """Clon al que apunta un argumento: la ruta, la parte de valor de `--opt=valor` y `clave=valor`, el valor
        pegado a una opción corta (`-C/ruta`) y las URL `file://`."""
        for m in FILE_URL.finditer(arg):
            found = self.clone_of(m.group(1), cwd)
            if found:
                return found
        cands = []
        if not arg.startswith("-"):
            cands.append(arg)
        elif not arg.startswith("--") and len(arg) > 2 and "=" not in arg:
            cands.append(arg[2:])
        if "=" in arg:
            cands.append(arg.split("=", 1)[1])
        for c in cands:
            if c:
                found = self.clone_of(c, cwd)
                if found:
                    return found
        return None


def _braces(t: str) -> list[str]:
    """Expansión de llaves `{a,b}` de la shell (acotada)."""
    out = [t]
    for _ in range(3):
        nxt, changed = [], False
        for s in out:
            m = BRACES.search(s)
            if m:
                changed = True
                nxt += [s[:m.start()] + alt + s[m.end():] for alt in m.group(1).split(",")]
            else:
                nxt.append(s)
        out = nxt[:32]
        if not changed:
            break
    return out


def _is_pickle(path: str) -> bool:
    return path.lower().endswith(PICKLE_EXTS)


def _clone_arg(args: Sequence[str], eff: str, ctx: _Ctx, pickle_only: bool = False,
               tainted: bool = False) -> str | None:
    """Primer argumento que apunta a un clon (o a un pickle de un clon). Los valores de las opciones de salida
    (`--out`, `--junitxml`, `--basetemp`...) no cuentan: sólo dicen dónde escribir. Si la orden ya toca un clon
    (`tainted`), un argumento con variable sin resolver cuenta como clon (falla cerrado)."""
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a.split("=", 1)[0] in OUTPUT_OPTS:
            skip = "=" not in a
            continue
        if tainted and "$" in ctx.expand(a, eff) and not ctx.arg_clone(a, eff):
            return f"{a} (variable sin resolver)"
        found = ctx.arg_clone(a, eff)
        if found and (not pickle_only or _is_pickle(found)):
            return found
    return None


def _target(tok: str, eff: str, ctx: _Ctx, tainted: bool, what: str) -> str | None:
    """Programa o script que se va a ejecutar: denegado si está en un clon, o si no se puede resolver con seguridad
    (variable desconocida o glob absoluto sin coincidencias) y la orden ya toca un clon."""
    if "$" in ctx.expand(tok, eff):
        return _unparsable("una variable sin resolver", f"{what} {tok}") if tainted else None
    reals, unmatched = ctx.reals(tok, eff)
    for r in reals:
        if ctx.is_clone(r):
            return _exec(f"{what} {r}")
    if unmatched and (tainted or ctx.expand(tok, eff).startswith("/")):
        return _unparsable("un patrón glob sin resolver", f"{what} {tok}")
    return None


def _is_interp(b: str) -> bool:
    return b in INTERP_NAMES or re.fullmatch(r"i?python[\d.]*w?", b) is not None


def _clean(toks: list[str]) -> tuple[list[str], list[str]]:
    """Quita redirecciones y sus destinos; devuelve (tokens, ficheros leídos con `<`)."""
    out, ins, i = [], [], 0
    while i < len(toks):
        t = toks[i]
        if t and set(t) <= set("<>&"):
            if t == "<" and i + 1 < len(toks):
                ins.append(toks[i + 1])
            i += 2
            continue
        out.append(t)
        i += 1
    return out, ins


def _unwrap(toks: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Quita palabras clave de la shell (`then`, `do`, `!`, `{`...), asignaciones `VAR=` y envoltorios (env, sudo,
    time, timeout, nice, stdbuf, flock...). Devuelve (orden real, asignaciones, directorios de `env -C`/`--chdir`/
    `sudo -D`). `env -S` se reparte con shlex (ValueError si no se puede)."""
    i, n, assigns, chdirs = 0, len(toks), [], []
    while i < n:
        t, b = toks[i], base(toks[i])
        if ASSIGN.fullmatch(t):
            assigns.append(t)
            i += 1
        elif t in SHELL_KEYWORDS:
            i += 1
        elif b in ("export", "declare", "typeset", "readonly", "local"):
            return [], assigns + [a for a in toks[i + 1:] if ASSIGN.fullmatch(a)], chdirs
        elif b == "env":
            i += 1
            while i < n:
                a = toks[i]
                if ASSIGN.fullmatch(a):
                    assigns.append(a)
                    i += 1
                elif a in ("-S", "--split-string") and i + 1 < n:
                    toks = toks[:i] + shlex.split(toks[i + 1]) + toks[i + 2:]
                    n = len(toks)
                    break
                elif a.startswith("--split-string=") or (a.startswith("-S") and len(a) > 2):
                    toks = toks[:i] + shlex.split(a.split("=", 1)[1] if a.startswith("--") else a[2:]) + toks[i + 1:]
                    n = len(toks)
                    break
                elif a in ("-C", "--chdir") and i + 1 < n:
                    chdirs.append(toks[i + 1])
                    i += 2
                elif a.startswith("--chdir="):
                    chdirs.append(a.split("=", 1)[1])
                    i += 1
                elif a.startswith("-C") and len(a) > 2 and not a.startswith("--"):
                    chdirs.append(a[2:])
                    i += 1
                elif a.startswith("-"):
                    i += 2 if a in ("-u", "--unset") else 1
                else:
                    break
        elif b in WRAPPERS:
            optvals, positional = WRAPPERS[b]
            i += 1
            while i < n and toks[i].startswith("-"):
                if b == "sudo" and toks[i] in ("-D", "--chdir") and i + 1 < n:
                    chdirs.append(toks[i + 1])
                elif b == "sudo" and toks[i].startswith(("--chdir=", "-D")) and len(toks[i]) > 2:
                    chdirs.append(toks[i].split("=", 1)[1] if toks[i].startswith("--") else toks[i][2:])
                i += 2 if toks[i] in optvals else 1
            i += positional
        else:
            break
    return toks[i:], assigns, chdirs


def _env_rules(assigns: list[str], eff: str, ctx: _Ctx, tainted: bool = False) -> str | None:
    """Asignaciones de variables que cargan código (PYTHONPATH, LD_PRELOAD, PATH...) apuntando a un clon. Si la
    orden ya toca un clon (`tainted`), un valor con variable sin resolver falla cerrado."""
    for a in assigns:
        name, _, val = a.partition("=")
        if name in DANGEROUS_ENV:
            for piece in val.split(":"):
                found = piece and ctx.clone_of(piece, eff)
                if found:
                    return _exec(f"{name}={found}")
                if tainted and "$" in ctx.expand(piece, eff):
                    return _unparsable("una variable sin resolver", f"{name}={val}")
    return None


def _generic_rules(hb: str, args: list[str], eff: str, ctx: _Ctx) -> str | None:
    """Regla 8: cualquier otra orden (que no sea un lector conocido) con un script del clon como argumento."""
    if hb in READERS:
        return None
    for a in args:
        if a.startswith("-") and "=" not in a:
            continue
        cand = a.split("=", 1)[1] if a.startswith("-") else a
        found = cand and ctx.clone_of(cand, eff)
        if found and (found.lower().endswith(SCRIPT_EXTS) or (os.path.isfile(found) and os.access(found, os.X_OK))):
            return _exec(f"{hb} {found}")
    return None


def _parse_interp(hb: str, args: list[str]) -> tuple[str | None, str | None, str | None, list[str]]:
    """(script, módulo, código en línea, resto de argumentos) de un intérprete."""
    is_py = hb.startswith(("python", "ipython", "pythonw"))
    i = 0
    while i < len(args):
        a = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else None
        if a == "--":
            return (nxt, None, None, args[i + 2:]) if nxt is not None else (None, None, None, [])
        if a == "-":
            return "-", None, None, args[i + 1:]
        if is_py and re.fullmatch(r"-[A-Za-z]*m", a):
            return None, nxt, None, args[i + 2:]
        if a in CODE_FLAGS or re.fullmatch(r"-[A-Za-z]*[ce]", a):
            return None, None, nxt if nxt is not None else "", args[i + 2:]
        if a in ("-W", "-X", "-Q"):
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            return a, None, None, args[i + 1:]
    return None, None, None, []


def _inline_code(code: str, ctx: _Ctx, cwd: str = "/", tainted: bool = False) -> str | None:
    """Regla 4: código en línea (o de stdin) que toca un clon o carga pickles desde una ruta tmp. Si la orden ya
    toca un clon (`tainted`), una variable sin resolver dentro del código falla cerrado (`D=<clon>; python -c
    "...'$D/x'"`)."""
    found = ctx.mention(code, cwd)
    if found:
        return _pickle(found) if LOADERS.search(code) else _exec(f"código en línea que usa {found}")
    if LOADERS.search(code) and TMP_HINT.search(code):
        return _pickle("código en línea que carga pickles o pesos desde una ruta temporal")
    if tainted and "$" in code:
        return _unparsable("una variable sin resolver", "código en línea")
    return None


def _interp_rules(hb: str, args: list[str], ins: list[str], eff: str, ctx: _Ctx, tainted: bool,
                  cmd: str) -> str | None:
    script, module, code, rest = _parse_interp(hb, args)
    for a in args:  # opciones del propio intérprete con ruta pegada: `perl -I/clon`, `ruby -I/clon`
        if not a.startswith("-"):
            break
        if re.fullmatch(r"-[A-Za-z][^=\s]+", a) and ctx.arg_clone(a, eff):
            return _exec(f"{hb} {a}")
    for f in ins:
        found = ctx.clone_of(f, eff)
        if found:
            return _exec(f"{hb} lee {found} por stdin")
    # regla 3
    if ctx.untrusted(eff):
        return _exec(f"{hb} con directorio actual en el clon {eff}; sys.path y -m se resuelven desde ahí")
    if script not in (None, "-"):
        reason = _target(script, eff, ctx, tainted, hb)
        if reason:
            return reason
    if module in RUNNER_MODULES:  # `python -m runpy x.py` ejecuta el script que recibe
        runs = next((a for a in rest if not a.startswith("-")), None)
        reason = _target(runs, eff, ctx, tainted, f"{hb} -m {module}") if runs else None
        if reason:
            return reason
    # regla 4
    if code is not None:
        reason = _inline_code(code, ctx, eff, tainted)
        if reason:
            return reason
    elif script == "-" or (script is None and module is None):
        reason = _inline_code(cmd, ctx, eff, tainted)
        if reason:
            return reason
    # regla 5 (los args de `-c` ya los vio la regla 4)
    safe = module == "pickletools" or (module == "zipfile" and "-l" in rest)
    if not safe:
        found = _clone_arg(([script] if script not in (None, "-") else []) + rest, eff, ctx, pickle_only=True,
                           tainted=tainted)
        if found:
            return _pickle(found)
    # regla 6 con `python -m <herramienta>`
    if module and module in BUILD_TOOLS:
        return _build_rules(module, rest, eff, ctx, tainted)
    return None


def _build_rules(tool: str, args: list[str], eff: str, ctx: _Ctx, tainted: bool = False) -> str | None:
    """Regla 6: instalar o construir desde un clon."""
    if ctx.untrusted(eff):
        return _install(f"{tool} con directorio actual en el clon {eff}")
    found = _clone_arg(args, eff, ctx, tainted=tainted)
    return _install(f"{tool} sobre {found}") if found else None


GIT_WITH_VALUE = {"--git-dir", "--work-tree", "--namespace", "--exec-path", "--super-prefix", "--config-env"}


def _git_rules(toks: list[str], eff: str, ctx: _Ctx) -> str | None:
    """Regla 7: git en un clon no puede ejecutar ganchos ni órdenes externas."""
    i, cdirs, cfg, execp = 1, [], False, []
    while i < len(toks) and toks[i].startswith("-"):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if t == "-C":
            cdirs.append(nxt)
            i += 2
        elif t == "-c" or t == "--config-env":
            cfg = True
            i += 2
        elif t.startswith(("-c", "--config-env=")) and not t.startswith("--"):
            cfg = True
            i += 1
        elif t.split("=", 1)[0] in GIT_WITH_VALUE and "=" not in t:
            cdirs.append(nxt)
            if t == "--exec-path":
                execp.append(nxt)
            i += 2
        elif t.split("=", 1)[0] in GIT_WITH_VALUE and not t.startswith("--config-env="):
            cdirs.append(t.split("=", 1)[1])
            if t.startswith("--exec-path="):
                execp.append(t.split("=", 1)[1])
            i += 1
        else:
            cfg = cfg or t.startswith("--config-env=")
            i += 1
    sub = toks[i] if i < len(toks) else ""
    rest = toks[i + 1:]
    where = None
    if ctx.untrusted(eff):
        where = eff
    for d in cdirs:
        where = where or ctx.clone_of(d, eff)
    for a in rest:
        where = where or ctx.arg_clone(a, eff)
    if not where:
        return None
    bad = None
    if any(ctx.clone_of(e, eff) for e in execp):
        bad = "git --exec-path"
    elif cfg:
        bad = "git -c"
    elif any(a == "--config" or a.startswith("--config=") or (sub == "clone" and a == "-c") for a in rest):
        bad = f"git {sub} --config"
    elif sub in ("clone", "fetch", "pull", "ls-remote") and any(
            a.startswith("--upload-pack") or (a == "-u" and sub == "clone") for a in rest):
        bad = f"git {sub} --upload-pack"
    elif sub == "submodule" and "foreach" in rest:
        bad = "git submodule foreach"
    elif sub == "bisect" and "run" in rest:
        bad = "git bisect run"
    elif sub == "rebase" and any(a == "-x" or a.startswith("--exec") for a in rest):
        bad = "git rebase --exec"
    elif sub in ("filter-branch", "difftool", "mergetool"):
        bad = f"git {sub}"
    return _exec(f"{bad} en {where}") if bad else None


def check_research(cmd: str, cwd: str, roots: Sequence[str], repo: str,
                   env: Mapping[str, str] | None = None) -> str | None:
    """Motivo del bloqueo si la orden ejecuta código de un clon de investigación o carga pickles o pesos de
    terceros desde él; None si puede ejecutarse. Pura: no lee el entorno (`env` sólo expande `$TMPDIR`/`$HOME`)."""
    if not isinstance(cmd, str):
        return "orden no textual: no se puede analizar."
    ctx = _Ctx(roots, repo, env)
    cwd = cwd or os.getcwd()
    mention = ctx.mention(cmd, cwd)
    # `git clone` hacia una variable, o un `mktemp` cuyo resultado acaba clonado, en un `cd` seguido de ejecución,
    # ejecutado o en código en línea: la orden crea un clon
    creates = CREATES.search(cmd) is not None or _mktemp_creates(cmd, ctx, cwd)
    forced = bool(mention) or creates
    cwd_bad = ctx.untrusted(cwd)
    tainted0 = forced or cwd_bad
    where0 = mention or ("un directorio creado en la propia orden" if creates else cwd)
    if tainted0:
        for name, rx in MARKERS:
            if rx.search(cmd):
                return _unparsable(name, where0)
    if "<<" in cmd and HEREDOC.search(cmd):
        reason = _inline_code(cmd, ctx, cwd, tainted0)
        if reason:
            return reason
    try:
        segs = _scoped(cmd)
    except ValueError:
        return _unparsable("comillas sin cerrar", where0) if tainted0 else None
    eff = prev = cwd
    stack: list[str] = []  # pila de pushd/popd
    scopes: list[tuple[str, str, list[str]]] = []  # estado al abrir un subshell `( ... )`
    seen = cwd_bad  # el directorio efectivo ya fue un clon en algún momento
    laundered = False  # se copió o enlazó un script o directorio de un clon al árbol de confianza
    for raw in segs:
        if raw == "(":
            scopes.append((eff, prev, list(stack)))
            continue
        if raw == ")":
            if scopes:
                eff, prev, stack = scopes.pop()
            continue
        toks, ins = _clean(raw)
        names = {base(t) for t in toks}
        try:
            toks, assigns, chdirs = _unwrap(toks)
        except ValueError:
            if tainted0:
                return _unparsable("comillas sin cerrar", where0)
            continue
        wd = eff
        for d in chdirs:  # `env -C dir`, `sudo -D dir`: sólo cambian el directorio de esta orden
            reals = ctx.reals(d, wd)[0]
            if reals:
                wd = next((r for r in reals if ctx.is_clone(r)), reals[0])
            elif forced or seen or ctx.untrusted(wd):
                return _unparsable("una variable sin resolver", f"env -C {d}")
        tainted = forced or seen or ctx.untrusted(wd)
        reason = _env_rules(assigns, wd, ctx, tainted)
        if reason:
            return reason
        if not toks:
            continue
        head, args = toks[0], toks[1:]
        hb = base(head)
        if hb in ("cd", "pushd", "popd"):
            positional = [a for a in args if a != "--" and not (a.startswith("-") and a != "-")]
            odd = (any(re.fullmatch(r"[+-]\d+", a) for a in args) or (hb == "popd" and bool(args))
                   or (hb == "pushd" and not positional))
            touching = forced or seen or ctx.untrusted(eff) or any(ctx.is_clone(x) for x in stack)
            if odd:  # `popd +N`, `cd +N`, `pushd -N`, `pushd` sin argumentos: la pila no se modela
                if touching:
                    return _unparsable("una forma de pila de directorios no modelada", f"{hb} {' '.join(args)}")
                continue
            if hb == "popd":
                if stack:
                    prev, eff = eff, stack.pop()
                    seen = seen or ctx.untrusted(eff)
                continue
            target = positional[0] if positional else "~"
            if target == "-":  # `cd -` vuelve al directorio anterior (puede ser el clon)
                reals = [prev]
            elif target in ("~-", "~+"):
                reals = [prev if target == "~-" else eff]
            else:
                reals = ctx.reals(target, eff)[0]
            if hb == "pushd":
                stack.append(eff)
            if reals:
                prev, eff = eff, next((r for r in reals if ctx.is_clone(r)), reals[0])
                seen = seen or ctx.untrusted(eff)
            elif touching:  # destino con variable sin resolver: falla cerrado
                return _unparsable("una variable sin resolver", f"{hb} {target}")
            continue
        if names & STRING_WRAPPERS:  # tmux/su -c/flock -c/watch...: la orden viaja en una única cadena
            for a in toks:
                if re.search(r"\s", a) and (ctx.mention(a, wd) or ctx.untrusted(wd) or (tainted and "$" in a)):
                    return _unparsable("un envoltorio que recibe la orden como cadena", a)
        if hb in LAUNDER:  # copiar o enlazar un script o un directorio del clon: lo ejecutado ya no está en el clon
            srcs = args if hb in WHOLE_ARGS else args[:-1]
            for a in srcs:
                if a.startswith("-") and "=" not in a:
                    continue
                f = ctx.arg_clone(a, wd)
                if f and (os.path.isdir(f) or f.lower().endswith(SCRIPT_EXTS) or os.path.splitext(f)[1] == ""
                          or (os.path.isfile(f) and os.access(f, os.X_OK))):
                    laundered = True
        elif laundered and (_is_interp(hb) or hb in BUILD_TOOLS or hb in CLI_LOADERS or "/" in head):
            return _exec(f"{hb} tras copiar o enlazar código desde un clon en la misma orden")
        if "$" in ctx.expand(head, wd):
            if tainted:
                return _unparsable("una variable sin resolver", head)
            continue
        if "/" in head or GLOB_CHARS.search(head):
            reason = _target(head, wd, ctx, tainted, "programa")
            if reason:
                return reason
        if _is_interp(hb):
            reason = _interp_rules(hb, args, ins, wd, ctx, tainted, cmd)
        elif hb in CLI_LOADERS:
            found = _clone_arg(args, wd, ctx, pickle_only=True, tainted=tainted)
            reason = _pickle(found) if found else None
        elif hb in BUILD_TOOLS:
            reason = _build_rules(hb, args, wd, ctx, tainted)
        elif hb == "git":
            reason = _git_rules(toks, wd, ctx)
        else:
            reason = _generic_rules(hb, args, wd, ctx)
        if reason:
            return reason
    return None


def _mktemp_creates(cmd: str, ctx: _Ctx, cwd: str) -> bool:
    """`mktemp` (fuera del repo) cuyo resultado, directo o por variable, acaba en `git clone`, en un `cd` seguido de
    ejecución, en una ejecución `$var/...` (programa, script, herramienta de construcción) o en código en línea.
    Leer, listar o escribir en él pasa. Un `mktemp` con plantilla bajo el repo nunca cuenta. Falla cerrado si no se
    puede analizar."""
    if not MKTEMP_ANY.search(cmd):
        return False
    count = 0

    def sub(m: re.Match) -> str:
        nonlocal count
        text = m.group(1) if m.group(1) is not None else m.group(2)
        try:
            targs = shlex.split(text)
        except ValueError:
            targs = None
        if targs is not None:
            cands, i = [], 0
            while i < len(targs):
                a = targs[i]
                if a in ("-p", "--tmpdir") and i + 1 < len(targs):
                    cands.append(targs[i + 1])
                    i += 2
                    continue
                if a.startswith("--tmpdir="):
                    cands.append(a.split("=", 1)[1])
                elif not a.startswith("-"):
                    cands.append(a)
                i += 1
            reals = [ctx.path(c, cwd) for c in cands]
            if cands and all(r and _under(r, ctx.repo) for r in reals):
                return "__SAFE__"
        count += 1
        return f"__MK{count - 1}__"

    cmd2 = MKTEMP.sub(sub, cmd)
    if MKTEMP_ANY.search(cmd2):  # mktemp fuera de una sustitución: sólo imprime una ruta
        cmd2 = MKTEMP_ANY.sub("true", cmd2)
    if not count:
        return False
    try:
        segs = _scoped(cmd2)
    except ValueError:
        return True
    names: dict[int, set[str]] = {n: set() for n in range(count)}

    def has(n: int, text: str) -> bool:
        if f"__MK{n}__" in text:
            return True
        return any(re.search(r"\$\{?" + re.escape(v) + r"(?![A-Za-z0-9_])", text) for v in names[n])

    cdd: set[int] = set()
    for raw in segs:
        if isinstance(raw, str):
            continue
        toks, _ = _clean(raw)
        try:
            toks, assigns, _ = _unwrap(toks)
        except ValueError:
            return True
        for a in assigns:
            name, _, val = a.partition("=")
            for n, vars_ in names.items():
                if has(n, val):
                    vars_.add(name)
        if not toks:
            continue
        hb, args = base(toks[0]), toks[1:]
        if hb in ("cd", "pushd"):
            cdd |= {n for n in names if any(has(n, a) for a in args)}
            continue
        if cdd and hb not in READERS and hb not in ("popd", "set", "unset"):
            return True
        for n in names:
            if hb == "git" and "clone" in args and any(has(n, a) for a in toks):
                return True
            if has(n, toks[0]):
                return True
            if _is_interp(hb):
                script, _module, code, _rest = _parse_interp(hb, args)
                if (script and has(n, script)) or (code and has(n, code)):
                    return True
            elif hb in BUILD_TOOLS and any(has(n, a) for a in args):
                return True
    return False


def _scoped(cmd: str) -> list[list[str] | str]:
    """Como `segments`, pero conserva `(` y `)` como entradas propias para modelar subshells."""
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    out: list[list[str] | str] = []
    cur: list[str] = []
    for tok in lex:
        if tok in OPERATORS or set(tok) <= set(";&|()"):
            if cur:
                out.append(cur)
            cur = []
            out += [ch for ch in tok if ch in "()"]
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------------- escritura con gh (T-261)

GH_WORD = re.compile(r"\bgh\b")
API_WORD = re.compile(r"\bapi\b")
GH_SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
GH_AWKS = {"awk", "gawk", "mawk", "nawk"}
GH_COMMENT_FLAG = re.compile(r"-c.*|--comment(?:=.*)?")
GH_UNPARSABLE = [
    ("$(", re.compile(r"\$\(")), ("comillas invertidas", re.compile("`")), ("<(", re.compile(r"<\(")),
    ("eval", re.compile(r"\beval\b")),
    ("sh -c", re.compile(r"\b(?:ba|z|da|k)?sh\s+(?:-\S+\s+)*-\w*c\b")),
    ("código en línea de un intérprete",
     re.compile(r"\b(?:i?python[\d.]*w?|node|deno|bun|ruby|perl|php)\b[^\n]*(?:\s-[A-Za-z]*[ce]\b|--eval)")),
    ("xargs", re.compile(r"\bxargs\b")),
    ("find -exec", re.compile(r"\bfind\b.*\s-(?:exec|execdir|ok|okdir)\b")),
    ("heredoc", re.compile(r"<<")),
]
# opciones de `gh api` que llevan valor; el resto son booleanas (--paginate, -i, --silent, --slurp, --verbose...)
GH_API_VALUE_LONG = {"--method", "--header", "--raw-field", "--field", "--input", "--preview", "--hostname",
                     "--jq", "--template", "--cache"}
GH_API_VALUE_SHORT = {"-X", "-H", "-f", "-F", "-p", "-q", "-t"}
GH_FIELD_OPTS = {"-f", "-F", "--field", "--raw-field", "--input"}
GH_READ_METHODS = {"GET", "HEAD"}
GH_HOW = ("Los comentarios sólo con scripts/harness/post_pr_comment.py (etiquetas, título y merge con sus scripts); "
          "una HUMAN-DECISION la escribe sólo una persona desde la web de GitHub o una terminal fuera de Claude (T-261).")
GH_URL_PREFIX = re.compile(r"^[a-z][a-z0-9+.-]*://[^/]*/?")


def _gh_deny(category: str, detail: str) -> str:
    return f"{category}: {detail}. {GH_HOW}"


def _shell_expands(text: str) -> bool:
    """True si la shell expandiría algo: `$` o comilla invertida fuera de comillas simples (`\\` escapa)."""
    state, i, n = "", 0, len(text)
    while i < n:
        c = text[i]
        if state == "'":
            if c == "'":
                state = ""
        elif c == "\\":
            i += 1
        elif c == "$" or c == "`":
            return True
        elif c == "'" and state == "":
            state = "'"
        elif c == '"':
            state = "" if state == '"' else '"'
        i += 1
    return False


def _gh_endpoint(tok: str) -> str:
    """Endpoint en minúsculas, sin `scheme://host/`, barra inicial, `?...` ni barra final."""
    t = GH_URL_PREFIX.sub("", tok.lower().split("?", 1)[0])
    return t.strip("/")


def _gh_api_opts(args: list[str]) -> tuple[str | None, list[str], list[tuple[str, str]], list[str]]:
    """(endpoint, métodos, (opción, valor) de campos, cabeceras) de los argumentos de `gh api`."""
    endpoint, methods, fields, headers = None, [], [], []

    def record(opt: str, val: str) -> None:
        if opt in ("-X", "--method"):
            methods.append(val.upper())
        elif opt in GH_FIELD_OPTS:
            fields.append((opt, val))
        elif opt in ("-H", "--header"):
            headers.append(val)

    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--") and len(a) > 2:
            name, eq, val = a.partition("=")
            if name in GH_API_VALUE_LONG:
                if not eq:
                    val = args[i + 1] if i + 1 < len(args) else ""
                    i += 1
                record(name, val)
        elif a.startswith("-") and len(a) > 1:
            for k in range(1, len(a)):  # grupo de cortas: `-XPOST`, `-fbody=x`, `-iX POST`
                opt = "-" + a[k]
                if opt in GH_API_VALUE_SHORT:
                    val = a[k + 1:]
                    if not val:
                        val = args[i + 1] if i + 1 < len(args) else ""
                        i += 1
                    record(opt, val)
                    break
        elif endpoint is None:
            endpoint = a
        i += 1
    return endpoint, methods, fields, headers


def _gh_api_rules(args: list[str], cmd: str) -> str | None:
    """Reglas de `gh api` (los argumentos van tras el token `api`)."""
    if _shell_expands(cmd):
        return _gh_deny("escribir en GitHub con gh api",
                        "la orden usa $ o comillas invertidas fuera de comillas simples y no se puede analizar; "
                        "escribe la orden literal")
    endpoint, methods, fields, headers = _gh_api_opts(args)
    if endpoint is not None and _gh_endpoint(endpoint).rsplit("/", 1)[-1] == "graphql":
        if any(opt == "--input" or (val.startswith("query=@")) for opt, val in fields):
            return _gh_deny("escribir en GitHub con gh api", "la consulta GraphQL no está en línea (@fichero o --input)")
        if not any(val.startswith("query=") for _, val in fields):
            return _gh_deny("escribir en GitHub con gh api", "GraphQL sin consulta en línea (query=...)")
        if any(re.search(r"\bmutation\b", t, re.IGNORECASE) for t in args):
            return _gh_deny("escribir en GitHub con gh api", "mutación GraphQL")
        return None
    if any("method-override" in h.lower() for h in headers):
        return _gh_deny("escribir en GitHub con gh api", "cabecera method-override")
    if methods:
        bad = next((m for m in methods if m not in GH_READ_METHODS), None)
        method = bad or methods[-1]
    else:
        bad = "POST" if fields else None
        method = bad or "GET"
    if bad:
        return _gh_deny("escribir en GitHub con gh api", f"método {method}" + ("" if methods else " (implícito por -f/-F/--input)"))
    return None


GH_COMMANDS = {"pr", "issue", "run", "repo", "release", "workflow", "label", "gist", "auth", "browse", "cache",
               "codespace", "completion", "config", "extension", "gpg-key", "project", "search", "secret", "ssh-key",
               "status", "variable", "ruleset", "alias", "attestation", "org", "help", "version", "preview"}
# intérpretes y shells que no están en INTERP_NAMES y pueden leer el programa de la entrada estándar
GH_STDIN_EXTRA = {"ksh93", "mksh", "ash", "nodejs", "luajit", "ed", "ex", "elvish", "powershell", "R", "rc", "es"}
GH_STDIN_SHELLS = {"fish", "csh", "tcsh", "ksh93", "mksh", "ash", "xonsh", "pwsh", "powershell", "nu", "elvish",
                   "rc", "es", "source", "."}
GH_STDIN_FILES = {"/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"}
GH_SED_EXEC = re.compile(r"(?:^|[;{}\s])e(?:\s|;|$|\})|/[0-9gpiImM]*e[0-9gpiImM]*(?:\s|;|$|\})")
GH_AWK_EXEC = re.compile(r"system\s*\(|\|\s*getline")
GH_STDIN_CAT = "ejecutar código leído de la entrada estándar"
GH_STDIN_HOW = "recibe su programa por tubería o redirección (puede ser un gh api de escritura)"


def _piped_segments(cmd: str) -> list[tuple[list[str], bool]]:
    """Como `segments`, pero indica si el segmento recibe la salida de otro por una tubería (`|`, `|&`)."""
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    out: list[tuple[list[str], bool]] = []
    cur: list[str] = []
    piped = False
    for tok in lex:
        if tok in OPERATORS or set(tok) <= set(";&|()"):
            if cur:
                out.append((cur, piped))
                cur = []
            if tok in ("|", "|&"):
                piped = True
            elif not (tok == "(" and piped):
                piped = False
        else:
            cur.append(tok)
    if cur:
        out.append((cur, piped))
    return out


def _gh_shell_script(args: list[str]) -> str | None:
    """Primer argumento posicional de una shell (salta opciones y el valor de `-o`/`-O`)."""
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            return args[i + 1] if i + 1 < len(args) else None
        if a in ("-o", "+o", "-O", "+O"):
            i += 2
        elif a != "-" and a.startswith(("-", "+")):
            i += 1
        else:
            return a
    return None


def _gh_reads_stdin(hb: str, args: list[str]) -> bool:
    """True si el intérprete o la shell `hb` ejecutaría el programa que le llega por stdin (sin fichero, sin `-c`/`-e`
    ni módulo). `awk` y `sed` se tratan aparte."""
    if hb in GH_AWKS or hb == "sed":
        return False
    shell = hb in GH_SHELLS or hb in GH_STDIN_SHELLS
    if not (shell or _is_interp(hb) or hb in GH_STDIN_EXTRA):
        return False
    a = list(args)
    if hb in ("deno", "bun") and a[:1] == ["run"]:
        a = a[1:]
    if shell:
        lead = []
        for x in a:
            if not x.startswith(("-", "+")):
                break
            lead.append(x)
        if any(re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", x) for x in lead):
            return False
        if "-s" in lead:
            return True
        script = _gh_shell_script(a)
        return script in (None, "-") or script in GH_STDIN_FILES
    script, module, code, _rest = _parse_interp(hb, a)
    if code is not None or module is not None:
        return False
    return script in (None, "-") or script in GH_STDIN_FILES


def check_gh_write(cmd: str) -> str | None:
    """Motivo del bloqueo si la orden escribe en GitHub con `gh api` (REST no GET/HEAD, mutación GraphQL), publica con
    `gh issue comment`, crea alias de `gh` o mezcla `gh` con algo que no se puede analizar; None si puede ejecutarse.
    Pura. Más estricta que el criterio de T-261: ninguna escritura con `gh api` es legítima desde Bash."""
    mentions_gh = GH_WORD.search(cmd) is not None
    if not mentions_gh and API_WORD.search(cmd) is None and not re.search(r"[|<]", cmd):
        return None
    cat = "orden con gh que no se puede analizar"
    if mentions_gh:
        for name, rx in GH_UNPARSABLE:
            if rx.search(cmd):
                return _gh_deny(cat, f"mezcla gh con {name}; divídela en órdenes simples y literales")
    try:
        segs = _piped_segments(cmd)
    except ValueError:
        return _gh_deny(cat, "comillas sin cerrar") if mentions_gh else None
    for raw, piped in segs:
        cleaned, ins = _clean(raw)
        if mentions_gh and cleaned and len(_braces(cleaned[0])) > 1:
            return _gh_deny(cat, "la orden empieza por una expansión de llaves que puede esconder gh")
        cleaned = [alt for t in cleaned for alt in _braces(t)]  # `gh {api,repos/x} -f b=x`: la shell las separa
        try:
            toks, _assigns, _chdirs = _unwrap(cleaned)
        except ValueError:
            return _gh_deny(cat, "env -S no analizable")
        if not toks:
            continue
        head, args = toks[0], toks[1:]
        if "$" in head or "`" in head:
            if mentions_gh or "api" in args:
                return _gh_deny(cat, "la orden se arma con una variable (p. ej. $G api)")
            continue
        if head not in ("[", "[[") and GLOB_CHARS.search(head):
            return _gh_deny(cat, "la orden empieza por un patrón glob (p. ej. g[h]) que puede esconder gh")
        hb = base(head)
        if (piped or ins) and _gh_reads_stdin(hb, args):
            return _gh_deny(GH_STDIN_CAT, f"{hb} {GH_STDIN_HOW}")
        if hb == "sed" and (piped or ins) and any(GH_SED_EXEC.search(a) for a in args if not a.startswith("-")):
            return _gh_deny(GH_STDIN_CAT, "sed con el comando o la opción e ejecuta líneas")
        if hb in GH_AWKS and any(GH_AWK_EXEC.search(a) for a in args):
            return _gh_deny(GH_STDIN_CAT, f"{hb} ejecuta órdenes (system o | getline)")
        if hb in GH_AWKS and mentions_gh and any("|" in a for a in args if not a.startswith("-")):
            return _gh_deny(cat, f"{hb} puede ejecutar órdenes con | en su programa")
        if hb in STRING_WRAPPERS and mentions_gh:
            return _gh_deny(cat, f"{hb} recibe la orden como cadena")
        if hb in GH_SHELLS and mentions_gh and not any(not a.startswith("-") for a in args):
            return _gh_deny(cat, f"{hb} lee la orden de una tubería o de la entrada estándar")
        if hb in GH_AWKS and GH_WORD.search(" ".join(args)):
            return _gh_deny(cat, f"{hb} puede ejecutar gh con system()")
        if hb != "gh":
            # envoltorio con opciones que `_unwrap` no conoce (--signal KILL, --adjustment 5, -a nombre): la orden real
            # queda desplazada, así que si `gh` aparece como palabra de orden no se puede garantizar qué se ejecuta
            if (any(base(t) in WRAPPERS or base(t) == "env" for t in cleaned[:4])
                    and any(base(t) == "gh" for t in args)):
                return _gh_deny(cat, "envoltorio con opciones que no se pueden analizar antes de gh")
            continue
        words, widx, i = [], [], 0
        while i < len(args):
            a = args[i]
            if a in ("-R", "--repo"):
                i += 2
                continue
            if not a.startswith("-"):
                words.append(a)
                widx.append(i)
            i += 1
        api_i = None  # `api` sólo cuenta como subcomando (primera palabra), no como valor de otra opción
        if words[:1] == ["api"]:
            api_i = widx[0]
        elif "api" in args and words[:1] and words[0] not in GH_COMMANDS:
            api_i = args.index("api")  # subcomando desconocido antes de `api`: falla cerrado
        if api_i is not None:
            reason = _gh_api_rules(args[api_i + 1:], cmd)
            if reason:
                return reason
        elif words[:2] == ["issue", "comment"]:
            return _gh_deny("publicar comentarios con gh issue comment", "publica en un PR igual que gh pr comment")
        elif words[:2] in (["pr", "comment"], ["pr", "review"]):
            return _gh_deny("publicar comentarios con gh issue comment", f"gh pr {words[1]} publica en el PR")
        elif words[:2] in (["pr", "close"], ["pr", "reopen"], ["issue", "close"], ["issue", "reopen"]) and any(
                GH_COMMENT_FLAG.fullmatch(a) for a in args):
            return _gh_deny("publicar comentarios con gh issue comment",
                            f"gh {words[0]} {words[1]} con --comment publica un comentario")
        elif words[:1] == ["alias"] and words[1:2] in (["set"], ["import"]):
            return _gh_deny("crear alias de gh", "un alias puede esconder un gh api de escritura")
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
        cmd = data.get("tool_input", {}).get("command", "")
        cwd = data.get("cwd")
    except (ValueError, AttributeError):
        print("Bloqueado por guard_bash: entrada del hook ilegible.", file=sys.stderr)
        return 2
    if not isinstance(cmd, str):
        print("Bloqueado por guard_bash: la orden del hook no es texto.", file=sys.stderr)
        return 2
    reason = check(cmd, os.environ.get("HARNESS_ALLOW_PUSH") == "1")
    if not reason:
        try:
            reason = check_gh_write(cmd)
            if not reason:
                reason = check_research(cmd, cwd if isinstance(cwd, str) and cwd else os.getcwd(),
                                        default_roots(os.environ), REPO, os.environ)
        except Exception as exc:  # noqa: BLE001 - falla cerrado: un fallo del hook no debe dejar pasar la orden
            reason = f"error interno al analizar la orden ({type(exc).__name__}: {exc})."
    if reason:
        print(f"Bloqueado por guard_bash: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
