#!/usr/bin/env python3
"""Gate de licencias (T-151): falla si entra AGPL/GPL/NC/PML/sin licencia en dependencias de producción.

Producción = cierre transitivo de `[project.dependencies]` de padel-analytics. Los extras (gpu, mlops, dev, e2e, bench) se
listan con AVISO pero no hacen fallar el gate. Sin red. Reglas: docs/research/LICENSE_AUDIT.md.

Códigos de salida: 0 correcto; 1 hay un paquete de producción prohibido sin excepción válida;
2 falla la propia herramienta (no se puede ejecutar pip-licenses, JSON inválido, política inválida,
falta `packaging`, dependencia de producción no instalada). Falla cerrado.

Uso: license_gate.py [--input pip.json] [--graph graph.json] [--policy ruta.json] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = ROOT / "research/inventory/license_exceptions.json"
PROJECT = "padel-analytics"
EXTRAS = ("gpu", "mlops", "dev", "e2e", "bench")

# Menor = más favorable. Prohibidos en producción: todo lo que no sea "permissive".
RANK = {"permissive": 0, "unrecognized": 1, "gpl": 2, "unknown": 3, "pml": 4, "nc": 5, "agpl": 6}


class ToolError(Exception):
    """Fallo de la herramienta (no de una licencia): sale con código 2."""


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ---------------------------------------------------------------- clasificación

_PERMISSIVE = re.compile(
    r"\bMIT\b|BSD|Apache|\bISC\b|\bPSF\b|Python Software Foundation|zlib|CC0|unlicense|"
    r"\bMPL\b|Mozilla Public|LGPL|Lesser General|Library General|LLVM-exception|\bHPND\b",
    re.IGNORECASE,
)
_TOKEN = re.compile(r"\(|\)|(?<![-\w])(?:AND|OR|WITH)(?![-\w])|/|;")


def classify_term(term: str) -> str:
    t = term.strip()
    if re.search(r"AGPL|Affero", t, re.IGNORECASE):
        return "agpl"
    if re.search(r"non[-\s]?commercial", t, re.IGNORECASE) or re.search(r"(?<![A-Za-z])NC(?![A-Za-z])", t):
        return "nc"
    if re.search(r"\bPML\b|Platform Model License", t, re.IGNORECASE):
        return "pml"
    # restricción comercial pegada a una licencia permisiva («Apache-2.0 with Commons Clause»)
    if re.search(
        r"Commons[-\s]?Clause|SSPL|Server[-\s]Side[-\s]Public|BUSL|Business[-\s]Source|"
        r"Elastic[-\s]License",
        t,
        re.IGNORECASE,
    ):
        return "nc"
    if not t or re.fullmatch(r"unknown|none", t, re.IGNORECASE) or re.search(
        r"proprietary|research only", t, re.IGNORECASE
    ):
        return "unknown"
    # GPL que no forme parte de LGPL / «Lesser|Library General Public License»
    if re.search(
        r"(?<!L)GPL|(?<!Lesser )(?<!Library )General Public License", t, re.IGNORECASE
    ):
        return "gpl"
    if _PERMISSIVE.search(t):
        return "permissive"
    return "unrecognized"


def _tokens(text: str) -> list[str]:
    out, pos = [], 0
    for m in _TOKEN.finditer(text):
        if text[pos : m.start()].strip():
            out.append(text[pos : m.start()].strip())
        out.append(m.group(0))
        pos = m.end()
    if text[pos:].strip():
        out.append(text[pos:].strip())
    return out


def classify_license(text: str) -> tuple[str, str]:
    """(categoría, término decisivo). OR: el más favorable; AND/WITH: el peor."""
    toks = _tokens(text or "")
    if not toks:
        return "unknown", text or ""
    pos = 0
    bad = False  # sintaxis rota (operador sin operando, paréntesis desparejado): falla cerrado

    def worse(a, b):
        return a if RANK[a[0]] >= RANK[b[0]] else b

    def better(a, b):
        return a if RANK[a[0]] <= RANK[b[0]] else b

    def atom():
        nonlocal pos, bad
        if pos < len(toks) and toks[pos] == "(":
            pos += 1
            r = or_expr()
            if r is None or pos >= len(toks) or toks[pos] != ")":
                bad = True
            else:
                pos += 1
            return r
        if pos < len(toks) and toks[pos] not in {")", "AND", "OR", "WITH", "/", ";"}:
            term = toks[pos]
            pos += 1
            return (classify_term(term), term)
        return None

    def with_expr():
        nonlocal pos, bad
        r = atom()
        while pos < len(toks) and toks[pos] == "WITH":
            pos += 1
            nxt = atom()
            bad = bad or nxt is None
            r = nxt if r is None else (r if nxt is None else worse(r, nxt))
        return r

    def and_expr():
        nonlocal pos, bad
        r = with_expr()
        if r is None and pos < len(toks) and toks[pos] != ")":
            bad = True  # operador al principio, sin operando
        while pos < len(toks) and toks[pos] not in {"OR", ")"}:
            explicit = toks[pos] in {"AND", ";", "/"}
            if explicit:
                pos += 1
            nxt = with_expr()
            if nxt is None:
                bad = bad or explicit
                break
            r = nxt if r is None else worse(r, nxt)
        return r

    def or_expr():
        nonlocal pos, bad
        r = and_expr()
        while pos < len(toks) and toks[pos] == "OR":
            pos += 1
            nxt = and_expr()
            bad = bad or nxt is None
            if nxt is not None:
                r = nxt if r is None else better(r, nxt)
        return r

    result = or_expr()
    if bad or pos < len(toks) or result is None:  # sobran tokens: no se sabe leer
        return "unrecognized", text
    return result


# ---------------------------------------------------------------- grafo / alcance


def _requirement():
    try:
        from packaging.requirements import Requirement
    except ImportError as e:  # falla cerrado
        raise ToolError("falta el paquete `packaging` (viene con pytest en el extra dev)") from e
    return Requirement


def _parse_req(r):
    """Requisito PEP 508; uno inválido es fallo de herramienta (código 2), no una traza."""
    Requirement = _requirement()
    if not isinstance(r, str):
        raise ToolError(f"requisito con tipo inválido en el grafo: {r!r}")
    try:
        return Requirement(r)
    except Exception as e:
        raise ToolError(f"requisito inválido en el grafo: {r!r}: {e}") from e


def validate_graph(graph) -> dict:
    if not isinstance(graph, dict):
        raise ToolError("grafo con formato inesperado (se esperaba un objeto JSON)")
    prod, extras, requires = graph.get("production", []), graph.get("extras", {}), graph.get("requires", {})
    if not isinstance(prod, list) or not isinstance(extras, dict) or not isinstance(requires, dict):
        raise ToolError("grafo con formato inesperado (production: lista, extras/requires: objetos)")
    for lst in [prod, *extras.values(), *requires.values()]:
        if not isinstance(lst, list):
            raise ToolError("grafo con formato inesperado (se esperaban listas de requisitos)")
        for r in lst:
            _parse_req(r)
    return graph


def _dep_names(reqs: list[str]) -> list[str]:
    """Nombres de los requisitos cuyo marcador (sin extra) se cumple."""
    names = []
    for r in reqs:
        req = _parse_req(r)
        if req.marker is None or req.marker.evaluate({"extra": ""}):
            names.append(norm(req.name))
    return names


def _closure(roots: list[str], requires: dict[str, list[str]]) -> set[str]:
    seen, stack = set(), [norm(r) for r in roots]
    while stack:
        n = stack.pop()
        if n in seen or n == PROJECT:
            continue
        seen.add(n)
        stack.extend(_dep_names(requires.get(n, [])))
    return seen


def production_closure(graph: dict) -> set[str]:
    requires = {norm(k): v for k, v in graph.get("requires", {}).items()}
    return _closure(_dep_names(graph.get("production", [])), requires)


def extras_closure(graph: dict, production: set[str]) -> dict[str, set[str]]:
    requires = {norm(k): v for k, v in graph.get("requires", {}).items()}
    out = {}
    for extra, roots in graph.get("extras", {}).items():
        out[extra] = _closure([_parse_req(r).name for r in roots], requires) - production
    return out


def graph_from_metadata() -> dict:
    """Grafo a partir de los metadatos instalados (sin red)."""
    from importlib import metadata

    Requirement = _requirement()
    try:
        reqs = metadata.requires(PROJECT) or []
    except metadata.PackageNotFoundError as e:
        raise ToolError(f"{PROJECT} no está instalado (pip install -e '.[dev]')") from e
    graph = {"production": [], "extras": {x: [] for x in EXTRAS}, "requires": {}}
    for r in reqs:
        req = Requirement(r)
        if req.marker is None or req.marker.evaluate({"extra": ""}):
            graph["production"].append(r)
            continue
        for x in EXTRAS:
            if req.marker.evaluate({"extra": x}):
                graph["extras"][x].append(req.name)
    todo = [_parse_req(r).name for r in graph["production"]]
    todo += [n for v in graph["extras"].values() for n in v]
    while todo:
        n = norm(todo.pop())
        if n in graph["requires"]:
            continue
        try:
            graph["requires"][n] = list(metadata.requires(n) or [])
        except metadata.PackageNotFoundError:
            graph["requires"][n] = []
            continue
        todo.extend(_dep_names(graph["requires"][n]))
    return graph


# ---------------------------------------------------------------- entrada

def run_piplicenses() -> list[dict]:
    cmd = [sys.executable, "-m", "piplicenses", "--format=json", "--from=mixed", "--with-system"]
    try:
        r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ToolError(f"no se pudo ejecutar pip-licenses: {e}") from e
    if r.returncode != 0:
        raise ToolError(f"pip-licenses falló ({r.returncode}): {r.stderr.strip()[:300]}")
    return parse_packages(r.stdout)


def parse_packages(text: str) -> list[dict]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ToolError(f"JSON de pip-licenses inválido: {e}") from e
    if not isinstance(data, list) or not all(
        isinstance(p, dict)
        and isinstance(p.get("Name"), str)
        and isinstance(p.get("License") or "", str)
        and isinstance(p.get("Version") or "", str)
        for p in data
    ):
        raise ToolError("JSON de pip-licenses con formato inesperado (Name/License/Version deben ser texto)")
    return data


def _alt_license(entry: dict) -> tuple[str, str] | None:
    """Licencia alternativa: License-Expression y luego clasificadores (en la entrada o instalados)."""
    expr = entry.get("License-Expression")
    classifiers = entry.get("Classifiers")
    if expr is None and classifiers is None:
        try:
            from importlib import metadata

            md = metadata.metadata(entry["Name"])
            expr = md.get("License-Expression")
            classifiers = md.get_all("Classifier") or []
        except Exception:  # noqa: BLE001 - paquete no instalado o metadatos ilegibles
            return None
    if expr and expr.strip():
        return expr.strip(), "License-Expression"
    parts = []
    for c in classifiers or []:
        if c.startswith("License ::"):
            last = c.split("::")[-1].strip()
            if last and last != "OSI Approved":
                parts.append(last)
    if parts:
        return " AND ".join(parts), "classifier"
    return None


def resolve_license(entry: dict) -> tuple[str, str]:
    raw = (entry.get("License") or "").strip()
    unusable = raw.upper() in {"", "UNKNOWN", "NONE"} or "\n" in raw or len(raw) > 80
    if not unusable:
        return raw, "pip-licenses"
    alt = _alt_license(entry)
    if alt:
        return alt
    return "UNKNOWN", "pip-licenses"


# ---------------------------------------------------------------- política


def load_policy(path: Path) -> dict:
    try:
        policy = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ToolError(f"fichero de excepciones ilegible: {e}") from e
    if not isinstance(policy, dict) or not isinstance(policy.get("exceptions", []), list):
        raise ToolError("fichero de excepciones con formato inesperado")
    for ex in policy.get("exceptions", []):
        if not isinstance(ex, dict) or not all(
            isinstance(ex.get(k), str) and ex[k].strip() for k in ("package", "license", "reason", "decided_by")
        ):
            raise ToolError(f"excepción inválida (faltan package/license/reason/decided_by): {ex}")
    pending = policy.get("pending", {})
    if not isinstance(pending, dict) or not all(isinstance(v, str) for v in pending.values()):
        raise ToolError("fichero de excepciones: `pending` debe ser un objeto nombre -> nota")
    return {
        "exceptions": policy.get("exceptions", []),
        "pending": {norm(k): v for k, v in pending.items()},
    }


# ---------------------------------------------------------------- evaluación


def evaluate(packages: list[dict], graph: dict, policy: dict) -> dict:
    by_name: dict[str, dict] = {}
    for p in packages:  # nombres duplicados tras normalizar: se queda la licencia peor
        n = norm(p["Name"])
        old = by_name.get(n)
        if old is None or RANK[classify_license(resolve_license(p)[0])[0]] > RANK[
            classify_license(resolve_license(old)[0])[0]
        ]:
            by_name[n] = p
    validate_graph(graph)
    prod = production_closure(graph)
    missing = sorted(n for n in prod if n not in by_name)
    if missing:
        raise ToolError(f"dependencia(s) de producción no instalada(s): {', '.join(missing)}")
    extras = extras_closure(graph, prod)
    excs = {(norm(e["package"]), e["license"].strip()) for e in policy["exceptions"]}

    rows = []

    def add(name, scope, is_prod):
        entry = by_name.get(name)
        if entry is None:
            row = {"name": name, "version": "-", "license": "-", "source": "-", "scope": scope,
                   "category": "-", "verdict": "no instalado"}
        else:
            lic, src = resolve_license(entry)
            cat, _ = classify_license(lic)
            if cat == "permissive":
                verdict = "OK"
            elif is_prod:
                verdict = "EXCEPCION" if (name, lic) in excs else "FAIL"
            else:
                verdict = "AVISO"
            row = {"name": name, "version": entry.get("Version", ""), "license": lic, "source": src,
                   "scope": scope, "category": cat, "verdict": verdict}
        note = policy["pending"].get(name)
        if note and not is_prod:
            row["note"] = note
        rows.append(row)

    for n in sorted(prod):
        add(n, "producción", True)
    seen = set(prod)
    for x, names in extras.items():
        for n in sorted(names - seen):
            add(n, f"extra:{x}", False)
            seen.add(n)
    return {"rows": rows, "exit": 1 if any(r["verdict"] == "FAIL" for r in rows) else 0}


def render(report: dict) -> str:
    cols = ("name", "version", "license", "source", "scope", "verdict")
    lines = ["paquete | versión | licencia | fuente | alcance | veredicto"]
    for r in report["rows"]:
        lines.append(" | ".join(str(r[c]) for c in cols))
    for r in report["rows"]:
        if r["verdict"] == "AVISO" or (r["verdict"] == "no instalado" and r.get("note")):
            extra = f" {r['note']}" if r.get("note") else ""
            lines.append(f"AVISO {r['name']} {r['license']} ({r['category']}){extra}")
    for r in report["rows"]:
        if r["verdict"] == "FAIL":
            lines.append(f"FAIL {r['name']} {r['license']} ({r['category']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", help="salida JSON de pip-licenses (por defecto se ejecuta)")
    ap.add_argument("--graph", help="grafo JSON inyectado (por defecto, metadatos instalados)")
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("--json", action="store_true", help="salida legible por máquina")
    args = ap.parse_args(argv)
    try:
        if args.input:
            try:
                packages = parse_packages(Path(args.input).read_text())
            except OSError as e:
                raise ToolError(f"no se pudo leer {args.input}: {e}") from e
        else:
            packages = run_piplicenses()
        if args.graph:
            try:
                graph = json.loads(Path(args.graph).read_text())
            except (OSError, json.JSONDecodeError) as e:
                raise ToolError(f"grafo ilegible: {e}") from e
        else:
            graph = graph_from_metadata()
        report = evaluate(packages, graph, load_policy(Path(args.policy)))
    except ToolError as e:
        print(f"ERROR license_gate: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else render(report))
    return report["exit"]


if __name__ == "__main__":
    sys.exit(main())
