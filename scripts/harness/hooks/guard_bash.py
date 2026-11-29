#!/usr/bin/env python3
"""Hook PreToolUse(Bash): bloquea atajos que romperían el harness. VERSIÓN PROPUESTA.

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
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys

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


def main() -> int:
    try:
        cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    except ValueError:
        print("Bloqueado por guard_bash: entrada del hook ilegible.", file=sys.stderr)
        return 2
    reason = check(cmd, os.environ.get("HARNESS_ALLOW_PUSH") == "1")
    if reason:
        print(f"Bloqueado por guard_bash: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
