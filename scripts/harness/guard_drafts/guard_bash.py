#!/usr/bin/env python3
"""Hook PreToolUse(Bash): bloquea atajos que romperían el harness. BORRADOR (T-152).

Esto es un BORRADOR en `scripts/harness/guard_drafts/`: el agente no puede escribir en `proposed/` ni en `hooks/`.
Ningún script lo aplica. Una persona lo revisa (`git diff --no-index scripts/harness/proposed/guard_bash.py
scripts/harness/guard_drafts/guard_bash.py`), lo mueve a `scripts/harness/proposed/guard_bash.py` y ejecuta
`scripts/harness/apply_guard_update.sh`. `doctor.py` avisa (`guard-draft-pending`) mientras exista y difiera.
Es `proposed/guard_bash.py` más `check_research`, `default_roots` y `REPO`; `check()` no cambia.

Esta copia vive en `scripts/harness/proposed/` porque los hooks están protegidos contra el agente: la aplica
un humano con `scripts/harness/apply_guard_update.sh` (tarea #human). `doctor.py` avisa mientras difiera de
`scripts/harness/hooks/guard_bash.py`.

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
`HARNESS_RESEARCH_DIRS`, ...) y fuera del repo. Leer (`cat`, `grep`, `git log`) pasa. Límites conocidos: copiar pesos
del clon al repo (`cp`) pasa (luego frena `load_weights`, ADR-007); `ssh` queda fuera; los subshells `( ... )` no se
modelan (conservador); una variable desconocida sólo se deniega si la orden ya toca un clon. Sólo biblioteca estándar:
si importara código editable por el agente, la guarda dejaría de ser de una persona.
"""

from __future__ import annotations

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
                "zsh", "dash", "ksh", "fish", "pwsh", "source", "."}
CLI_LOADERS = {"padel", "yolo"}
PICKLE_EXTS = {".pt", ".pth", ".pkl", ".pickle", ".joblib", ".ckpt", ".bin", ".h5", ".keras"}
BUILD_TOOLS = {"pip", "pip3", "uv", "poetry", "pipenv", "conda", "mamba", "make", "gmake", "cmake", "ninja",
               "meson", "npm", "npx", "yarn", "pnpm", "cargo", "go", "mvn", "gradle", "bazel", "tox", "nox",
               "pre-commit", "pytest", "mypy", "pylint", "jupyter", "docker"}
LOADERS = re.compile(r"\b(c?[Pp]ickle|dill|cloudpickle|joblib|torch|pd|pandas)\s*\.\s*"
                     r"(load|loads|read_pickle|Unpickler)\b|allow_pickle\s*=\s*True|\bYOLO\s*\(|load_model\s*\(")
TMP_HINT = re.compile(r"TMPDIR|gettempdir|/tmp|scratchpad")
ASSIGN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
PATH_IN_TEXT = re.compile(r"(?<![\w:.\-/])((?:~|\$\{?(?:TMPDIR|HOME)\}?|/)[^\s'\"`;|&<>()]*)")
VAR_REF = re.compile(r"\$(?:\{(TMPDIR|HOME)\}|(TMPDIR|HOME)(?![A-Za-z0-9_]))")
CODE_FLAGS = {"-c", "-e", "-E", "-p", "--eval", "--print", "--command"}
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

    def expand(self, tok: str) -> str:
        if tok == "~" or tok.startswith("~/"):
            tok = self.vars["HOME"] + tok[1:]
        return VAR_REF.sub(lambda m: self.vars[m.group(1) or m.group(2)], tok)

    def path(self, tok: str, cwd: str) -> str | None:
        """Ruta real de `tok` (relativa a `cwd`), o None si tiene variables sin resolver."""
        t = self.expand(tok)
        if "$" in t or "\x00" in t:
            return None
        p = t if t.startswith("/") else os.path.join(cwd, t)
        if p not in self._cache:
            self._cache[p] = os.path.realpath(p)
        return self._cache[p]

    def is_clone(self, real: str) -> bool:
        if _under(real, self.repo):
            return False
        return any(_under(real, r) for r in self.roots)

    def clone_of(self, tok: str, cwd: str) -> str | None:
        real = self.path(tok, cwd)
        return real if real is not None and self.is_clone(real) else None

    def untrusted(self, cwd: str) -> bool:
        return self.is_clone(os.path.realpath(cwd))

    def mention(self, text: str) -> str | None:
        """Primera ruta absoluta (o con ~ / $TMPDIR) del texto que cae en un clon."""
        for m in PATH_IN_TEXT.finditer(text):
            found = self.clone_of(m.group(1), "/")
            if found:
                return found
        return None

    def arg_clone(self, arg: str, cwd: str) -> str | None:
        """Clon al que apunta un argumento (también la parte de valor de `--opt=valor` y `clave=valor`)."""
        if arg.startswith("-") and "=" not in arg:
            return None
        cands = [arg] if not arg.startswith("-") else []
        if "=" in arg:
            cands.append(arg.split("=", 1)[1])
        for c in cands:
            if c:
                found = self.clone_of(c, cwd)
                if found:
                    return found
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


def _unwrap(toks: list[str]) -> list[str]:
    """Quita asignaciones `VAR=` y envoltorios (env, nohup, time, timeout, nice, command, exec, stdbuf...)."""
    i, n = 0, len(toks)
    while i < n:
        t, b = toks[i], base(toks[i])
        if ASSIGN.fullmatch(t):
            i += 1
        elif b == "env":
            i += 1
            while i < n and (toks[i].startswith("-") or ASSIGN.fullmatch(toks[i])):
                i += 2 if toks[i] in ("-u", "-C", "-S") else 1
        elif b in ("nohup", "time", "command", "exec", "builtin", "caffeinate", "stdbuf"):
            i += 1
            while i < n and toks[i].startswith("-"):
                i += 1
        elif b == "timeout":
            i += 1
            while i < n and toks[i].startswith("-"):
                i += 2 if toks[i] in ("-s", "-k", "--signal", "--kill-after") else 1
            i += 1
        elif b == "nice":
            i += 1
            if i < n and toks[i] == "-n":
                i += 2
            elif i < n and toks[i].startswith("-"):
                i += 1
        else:
            break
    return toks[i:]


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


def _inline_code(code: str, ctx: _Ctx) -> str | None:
    """Regla 4: código en línea (o de stdin) que toca un clon o carga pickles desde una ruta tmp."""
    found = ctx.mention(code)
    if found:
        return _pickle(found) if LOADERS.search(code) else _exec(f"código en línea que usa {found}")
    if LOADERS.search(code) and TMP_HINT.search(code):
        return _pickle("código en línea que carga pickles o pesos desde una ruta temporal")
    return None


def _interp_rules(hb: str, args: list[str], ins: list[str], eff: str, ctx: _Ctx, tainted: bool,
                  cmd: str) -> str | None:
    script, module, code, rest = _parse_interp(hb, args)
    for f in ins:
        found = ctx.clone_of(f, eff)
        if found:
            return _exec(f"{hb} lee {found} por stdin")
    # regla 3
    if ctx.untrusted(eff):
        return _exec(f"{hb} con directorio actual en el clon {eff}; sys.path y -m se resuelven desde ahí")
    if script not in (None, "-"):
        found = ctx.clone_of(script, eff)
        if found:
            return _exec(f"{hb} {found}")
        if "$" in ctx.expand(script) and tainted:
            return _unparsable("una variable sin resolver", f"{hb} {script}")
    # regla 4
    if code is not None:
        reason = _inline_code(code, ctx)
        if reason:
            return reason
    elif script == "-" or (script is None and module is None):
        reason = _inline_code(cmd, ctx)
        if reason:
            return reason
    # regla 5 (los args de `-c` ya los vio la regla 4)
    safe = module == "pickletools" or (module == "zipfile" and "-l" in rest)
    if not safe:
        for a in [script, *rest] if script not in (None, "-") else rest:
            found = ctx.arg_clone(a, eff)
            if found and os.path.splitext(found)[1].lower() in PICKLE_EXTS:
                return _pickle(found)
    # regla 6 con `python -m <herramienta>`
    if module and module in BUILD_TOOLS:
        return _build_rules(module, rest, eff, ctx)
    return None


def _build_rules(tool: str, args: list[str], eff: str, ctx: _Ctx) -> str | None:
    """Regla 6: instalar o construir desde un clon."""
    if ctx.untrusted(eff):
        return _install(f"{tool} con directorio actual en el clon {eff}")
    for a in args:
        found = ctx.arg_clone(a, eff)
        if found:
            return _install(f"{tool} sobre {found}")
    return None


GIT_WITH_VALUE = {"--git-dir", "--work-tree", "--namespace", "--exec-path", "--super-prefix", "--config-env"}


def _git_rules(toks: list[str], eff: str, ctx: _Ctx) -> str | None:
    """Regla 7: git en un clon no puede ejecutar ganchos ni órdenes externas."""
    i, cdirs, cfg = 1, [], False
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
            i += 2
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
    if cfg:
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
    ctx = _Ctx(roots, repo, env)
    cwd = cwd or os.getcwd()
    mention = ctx.mention(cmd)
    cwd_bad = ctx.untrusted(cwd)
    tainted0 = bool(mention) or cwd_bad
    where0 = mention or cwd
    if tainted0:
        for name, rx in MARKERS:
            if rx.search(cmd):
                return _unparsable(name, where0)
    if "<<" in cmd and HEREDOC.search(cmd):
        reason = _inline_code(cmd, ctx)
        if reason:
            return reason
    try:
        segs = segments(cmd)
    except ValueError:
        return _unparsable("comillas sin cerrar", where0) if tainted0 else None
    eff = cwd
    for raw in segs:
        toks, ins = _clean(raw)
        toks = _unwrap(toks)
        if not toks:
            continue
        head, args = toks[0], toks[1:]
        hb = base(head)
        if hb in ("cd", "pushd"):
            target = next((a for a in args if not a.startswith("-")), "~")
            real = ctx.path(target, eff)
            if real is not None:
                eff = real
            continue
        tainted = bool(mention) or ctx.untrusted(eff)
        if "$" in ctx.expand(head):
            if tainted:
                return _unparsable("una variable sin resolver", head)
            continue
        if "/" in head:
            found = ctx.clone_of(head, eff)
            if found:
                return _exec(found)
        if _is_interp(hb):
            reason = _interp_rules(hb, args, ins, eff, ctx, tainted, cmd)
        elif hb in CLI_LOADERS:
            reason = None
            for a in args:
                found = ctx.arg_clone(a, eff)
                if found and os.path.splitext(found)[1].lower() in PICKLE_EXTS:
                    reason = _pickle(found)
                    break
        elif hb in BUILD_TOOLS:
            reason = _build_rules(hb, args, eff, ctx)
        elif hb == "git":
            reason = _git_rules(toks, eff, ctx)
        else:
            reason = None
        if reason:
            return reason
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
        cmd = data.get("tool_input", {}).get("command", "")
        cwd = data.get("cwd")
    except (ValueError, AttributeError):
        print("Bloqueado por guard_bash: entrada del hook ilegible.", file=sys.stderr)
        return 2
    reason = check(cmd, os.environ.get("HARNESS_ALLOW_PUSH") == "1")
    if not reason:
        try:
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
