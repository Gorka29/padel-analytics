"""T-261: la guarda de Bash (borrador, o `proposed/` cuando una persona lo promueva) deniega escribir en GitHub con
`gh api` y `gh issue comment`, y deja pasar las lecturas y los scripts del harness.

Cada caso de SC1-SC3 comprueba además el control: la guarda activa de `main` (`hooks/guard_bash.py`) lo deja pasar y
la propuesta, sin `check_gh_write`, también. Así cada test falla sin la regla nueva.
"""

from __future__ import annotations

import importlib.util
import inspect
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROPOSED = ROOT / "scripts/harness/proposed/guard_bash.py"
DRAFT = ROOT / "scripts/harness/guard_drafts/guard_bash.py"
ACTIVE_PATH = ROOT / "scripts/harness/hooks/guard_bash.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOOK = PROPOSED if "def check_gh_write" in PROPOSED.read_text() else DRAFT
cand = _load(HOOK, "gh_write_guard_under_test")
act = _load(ACTIVE_PATH, "gh_write_guard_active")
baseline = _load(PROPOSED, "gh_write_guard_proposed")


def decide(mod, cmd: str, monkeypatch, capsys) -> tuple[int, str]:
    """Ejecuta `mod.main()` con la orden en stdin, como el hook. Devuelve (código, stderr)."""
    monkeypatch.delenv("HARNESS_ALLOW_PUSH", raising=False)
    monkeypatch.delenv("HARNESS_RESEARCH_DIRS", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"tool_input": {"command": cmd}, "cwd": str(ROOT)})))
    capsys.readouterr()
    code = mod.main()
    return code, capsys.readouterr().err


MUT = 'mutation { %s(input: {subjectId: "PR_x", body: "x"}) { clientMutationId } }'

SC1 = [
    "gh api repos/o/r/issues/7/comments -f body=x",
    "gh api /repos/o/r/issues/7/comments -f body=x",
    "gh api repos/{owner}/{repo}/issues/7/comments -F body=x",
    "gh api -X POST repos/o/r/issues/7/comments --raw-field body=x",
    "gh api --method=PATCH repos/o/r/issues/comments/123 --field body=x",
    "gh api repos/o/r/issues/7/comments --input .harness/tmp/b.json",
    "gh api -f body=x repos/o/r/pulls/7/comments",
    "gh api --hostname github.com -X POST repos/o/r/pulls/7/reviews -f event=COMMENT -f body=x",
    "gh api -XPOST repos/o/r/pulls/7/reviews/9/events -f event=COMMENT",
    "gh api -X DELETE repos/o/r/issues/comments/123",
    "gh api --method put repos/o/r/pulls/7/reviews/9 -f body=x",
    "gh api https://api.github.com/repos/o/r/issues/7/comments -f body=x",
    'gh api "repos/o/r/issues/$PR/comments" -f body=x',
    "gh api $ROUTE -f body=x",
    "gh api -H 'X-HTTP-Method-Override: POST' repos/o/r/issues/7/comments",
    "env GH_HOST=github.com gh api repos/o/r/issues/7/comments -f body=x",
    "/opt/homebrew/bin/gh api repos/o/r/issues/7/comments -f body=x",
    "timeout 30 gh api repos/o/r/issues/7/comments -f body=x",
]

SC2 = [
    f"gh api graphql -f query='{MUT % 'addComment'}'",
    f"gh api graphql -f query='{MUT % 'addPullRequestReview'}'",
    f"gh api graphql -f query='{MUT % 'updateIssueComment'}'",
    f"gh api graphql -f query='{MUT % 'minimizeComment'}'",
    f"gh api /graphql -f query='{MUT % 'addComment'}'",
    f"gh api https://api.github.com/graphql --raw-field query='{(MUT % 'addComment').replace(' ', '')}'",
    "gh api graphql -F query=@.harness/tmp/m.graphql",
    "gh api graphql --input .harness/tmp/m.json",
    'gh api graphql -f query="$Q"',
    r"gh api graphql -f query=$'mut\x61tion { addComment(input: {subjectId: 1}) { clientMutationId } }'",
]

SC3 = [
    "gh issue comment 7 --body x",
    "gh -R o/r issue comment 7 --body-file .harness/tmp/b.md",
    "gh alias set hd 'api -X POST repos/{owner}/{repo}/issues/7/comments -f body=x'",
    'bash -c "gh api repos/o/r/issues/7/comments -f body=x"',
    'gh api repos/o/r/issues/7/comments -f body="$(cat .harness/tmp/b.md)"',
    ("python3 -c \"import subprocess; subprocess.run(['gh','api','-X','POST','repos/o/r/issues/7/comments',"
     "'-f','body=x'])\""),
    "gh api repos/o/r/issues/7/comments -f body='x",
    "G=gh; $G api repos/o/r/issues/7/comments -f body=x",
]

CATEGORIES = ("escribir en GitHub con gh api", "publicar comentarios con gh issue comment", "crear alias de gh",
              "orden con gh que no se puede analizar")

SC5 = [
    "gh api repos/o/r/issues/7/comments",
    "gh api repos/{owner}/{repo}/issues/7/comments --paginate --jq '.[].body'",
    "gh api /repos/o/r/pulls/7",
    "gh api repos/o/r/pulls/7 --jq .head.sha",
    "gh api -X GET repos/o/r/issues/7/comments -f per_page=100",
    "gh api --method HEAD repos/o/r/pulls/7",
    "gh api user --jq .login",
    "gh api 'repos/o/r/commits/abc/check-runs?per_page=100&filter=latest'",
    "gh api graphql -f query='query { viewer { login } }'",
    "gh api graphql -f query='{ viewer { login } }'",
    ("gh api graphql -F owner=o -F name=r -f query='query($owner: String!, $name: String!) { repository("
     "owner: $owner, name: $name) { pullRequest(number: 7) { comments(last: 5) { nodes { body } } } } }'"),
    "gh pr view 7 --json comments",
    "gh pr list --state open",
    "gh pr checks 7",
    "gh run list -L 5",
    ".venv/bin/python scripts/harness/post_pr_comment.py qa 7 .harness/tmp/qa-7.md",
    ".venv/bin/python scripts/harness/pr_labels.py 7 --add needs-human",
    ".venv/bin/python scripts/harness/pr_meta.py 7 --body-file .harness/tmp/T-261-pr.md",
    ".venv/bin/python scripts/harness/merge_pr.py 7",
    '.venv/bin/python scripts/harness/ship_pr.py T-261 "T-261: guarda gh api" --body-file .harness/tmp/T-261-pr.md',
    'grep -rn "gh api" scripts/harness',
    'git commit -m "T-261: guarda de gh api"',
    "cat docs/designs/T-261.md",
]


def _control(cmd: str, monkeypatch, capsys) -> None:
    """La guarda de `main` deja pasar la orden, y la propuesta sin la regla nueva también."""
    assert act.check(cmd, False) is None, "la guarda activa ya la deniega: no sirve de control"
    with monkeypatch.context() as m:
        m.setattr(cand, "check_gh_write", lambda c: None)
        assert decide(cand, cmd, m, capsys) == (0, "")


def _assert_denied(cmd: str, monkeypatch, capsys) -> str:
    _control(cmd, monkeypatch, capsys)
    code, err = decide(cand, cmd, monkeypatch, capsys)
    assert code == 2, cmd
    assert err.startswith("Bloqueado por guard_bash: "), err
    return err


@pytest.mark.parametrize("cmd", SC1)
def test_sc1_rest_writes_are_denied(cmd, monkeypatch, capsys):
    _assert_denied(cmd, monkeypatch, capsys)


@pytest.mark.parametrize("cmd", SC2)
def test_sc2_graphql_writes_are_denied(cmd, monkeypatch, capsys):
    _assert_denied(cmd, monkeypatch, capsys)


@pytest.mark.parametrize("cmd", SC3)
def test_sc3_other_gh_paths_and_unanalyzable_commands_are_denied(cmd, monkeypatch, capsys):
    _assert_denied(cmd, monkeypatch, capsys)


def test_sc_counts():
    assert (len(SC1), len(SC2), len(SC3), len(SC5)) == (18, 10, 8, 23)


def test_sc4_every_denial_explains_itself(monkeypatch, capsys):
    ok = 0
    for cmd in SC1 + SC2 + SC3:
        err = _assert_denied(cmd, monkeypatch, capsys)
        reason = err[len("Bloqueado por guard_bash: "):]
        if (reason.startswith(CATEGORIES) and "post_pr_comment.py" in reason
                and "web de GitHub o una terminal fuera de Claude" in reason):
            ok += 1
        else:
            pytest.fail(f"motivo incompleto para {cmd!r}: {reason}")
    assert ok == 36


def test_sc5_reads_and_harness_commands_pass(monkeypatch, capsys):
    for cmd in SC5:
        assert cand.check_gh_write(cmd) is None, cmd
        assert decide(cand, cmd, monkeypatch, capsys) == (0, ""), cmd


def test_sc6_i_stricter_than_the_criterion(monkeypatch, capsys):
    for cmd in ("gh api -X POST repos/o/r/issues/7/labels -f 'labels[]=x'",
                "gh api -X PATCH repos/o/r/pulls/7 -f body=x"):
        _assert_denied(cmd, monkeypatch, capsys)


def test_sc6_ii_internal_error_blocks(monkeypatch, capsys):
    def boom(cmd):
        raise RuntimeError("fallo")

    monkeypatch.setattr(cand, "check_gh_write", boom)
    code, err = decide(cand, "git status", monkeypatch, capsys)
    assert code == 2 and "error interno" in err


def _run_hook(cmd: str, tmp_path: Path):
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    for var in ("HARNESS_ALLOW_PUSH", "HARNESS_RESEARCH_DIRS"):
        env.pop(var, None)
    payload = json.dumps({"tool_input": {"command": cmd}, "cwd": str(ROOT)})
    return subprocess.run([sys.executable, str(HOOK)], input=payload, capture_output=True, text=True, env=env,
                          check=False)


def test_sc6_iii_end_to_end(tmp_path):
    denied = _run_hook(SC1[0], tmp_path)
    assert denied.returncode == 2 and "Bloqueado por guard_bash" in denied.stderr
    assert _run_hook(SC5[0], tmp_path).returncode == 0


def test_sc6_iv_performance_1000_calls_under_one_second():
    mix = SC1 + SC5
    t0 = time.perf_counter()
    for i in range(1000):
        cand.check_gh_write(mix[i % len(mix)])
    elapsed = time.perf_counter() - t0
    print(f"1000 llamadas a check_gh_write: {elapsed:.4f} s")
    assert elapsed < 1.0, elapsed


def test_sc7_check_is_unchanged():
    assert inspect.getsource(cand.check) == inspect.getsource(baseline.check)


def test_watch_is_not_mistaken_for_a_string_wrapper():
    assert cand.check_gh_write("gh run watch 123") is None
