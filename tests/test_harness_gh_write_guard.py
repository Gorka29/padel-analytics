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


# ----------------------------------------------------------------------------- ronda de revisión adversarial

# HIGH-1: opción o comillas entre `pr` y el subcomando; y subcomandos que publican comentario (MEDIUM-2)
R1_PR = [
    "gh pr --repo o/r comment 7 -b x",
    "gh pr -R o/r comment 7 -b x",
    "gh pr -R o/r review 7 -b x",
    "gh 'pr' comment 7 -b x",
    'gh "pr" comment 7 -b x',
    "gh pr close 7 -c x",
    "gh pr close 7 --comment x",
    "gh issue close 7 --comment x",
    "gh -R o/r issue close 7 -c x",
    "gh pr reopen 7 --comment=x",
]
# HIGH-2: `gh` escondido
R1_HIDDEN = [
    "/opt/homebrew/bin/g[h] api repos/o/r/issues/7/comments -f body=x",
    "/opt/homebrew/bin/g? api repos/o/r/issues/7/comments -f body=x",
    "echo 'gh api repos/o/r/issues/7/comments -f body=x' | sh",
    "echo 'gh api repos/o/r/issues/7/comments -f body=x' | bash",
    "printf 'gh api repos/o/r/issues/7/comments -f body=x' | zsh -s",
    """awk 'BEGIN{system("gh api repos/o/r/issues/7/comments -f body=x")}'""",
]
# HIGH-3: envoltorios con opciones largas que `_unwrap` no conoce
R1_WRAP = [
    "timeout --signal KILL 30 gh api repos/o/r/issues/7/comments -f body=x",
    "timeout --kill-after 5 30 gh api repos/o/r/issues/7/comments -f body=x",
    "nice --adjustment 5 gh api repos/o/r/issues/7/comments -f body=x",
    "exec -a foo gh api repos/o/r/issues/7/comments -f body=x",
]
R1_DENIED = R1_PR + R1_HIDDEN + R1_WRAP

R1_PASS = [
    "gh pr list",
    "gh pr checks 7",
    "gh pr view 7 --json comments",
    "gh run view 123 --log-failed | tail -50",
    "gh run rerun 123 --failed",
    "gh run watch 123",
    "gh api repos/o/r/pulls/7/comments --paginate --jq '.[].body'",
    "gh api -X GET repos/o/r/issues/7/comments --jq length",
    "timeout 30 gh pr checks 7",
    "timeout --signal KILL 30 git status",
    "nice -n 5 gh pr list",
    "gh run list | awk '{print $1}'",
    "git log --oneline | sh scripts/x.sh",
    "gh pr list | grep 'g[h]'",
    "ls /opt/homebrew/bin/g*",
]


@pytest.mark.parametrize("cmd", R1_DENIED)
def test_review_round_denied(cmd, monkeypatch, capsys):
    assert cand.check_gh_write(cmd), cmd
    code, err = decide(cand, cmd, monkeypatch, capsys)
    assert code == 2 and err.startswith("Bloqueado por guard_bash: "), (cmd, err)
    reason = err[len("Bloqueado por guard_bash: "):]
    assert "post_pr_comment.py" in reason and "web de GitHub o una terminal fuera de Claude" in reason


@pytest.mark.parametrize("cmd", R1_PASS)
def test_review_round_reads_still_pass(cmd, monkeypatch, capsys):
    assert cand.check_gh_write(cmd) is None, cmd
    assert decide(cand, cmd, monkeypatch, capsys) == (0, ""), cmd


@pytest.mark.parametrize("cmd", R1_PR + R1_HIDDEN + R1_WRAP)
def test_review_round_forms_bypass_active_guard(cmd):
    """Control: la guarda de `main` no las ve (si alguna la denegara ya, no probaría nada nuevo)."""
    assert act.check(cmd, False) is None, cmd


def test_review_round_counts():
    assert (len(R1_PR), len(R1_HIDDEN), len(R1_WRAP), len(R1_PASS)) == (10, 6, 4, 15)


def test_known_false_positive_commit_message_with_substitution():
    """Límite aceptado (MEDIUM-1): `gh` junto a `$(` se deniega aunque esté en un mensaje de commit."""
    assert cand.check_gh_write('git commit -m "$(cat <<EOF\nusa gh\nEOF\n)"')
    assert cand.check_gh_write("git commit -F .harness/tmp/msg.txt") is None


# ----------------------------------------------------------------------------- ronda QA (HUMAN-DECISION: A, B y C)

BODY = "gh api repos/o/r/issues/7/comments -f body=x"
# F1 (A): las llaves de la shell esconden el subcomando
QA_A = [
    "gh {api,repos/o/r/issues/1/comments} -f body=x",
    "gh {issue,comment} 1 -b x",
    "gh {pr,comment} 1 -b x",
    "gh api {repos/o/r/issues/1/comments,x} -X POST",
    "g{h,} api repos/o/r/issues/1/comments -f body=x",
    "{gh,x} api repos/o/r/issues/1/comments -f body=x",
]
# F2 (B): un argumento que vale `api` desvía el análisis
QA_B = [
    "gh issue comment 1 -b api",
    "gh pr close api -c hi",
    "gh issue comment api -b x",
    "gh -R o/r issue comment 1 --body api",
    "gh issue close api --comment x",
]
# F3 (C): tuberías o redirecciones hacia un intérprete o shell que ejecuta su stdin
QA_C = [f"echo '{BODY}' | {tail}" for tail in (
    "python -", "python3 -", "python3", "python", "perl", "node", "ruby", "php", "lua -", "source /dev/stdin",
    ". /dev/stdin", "fish", "csh", "tcsh", "ksh93", "xonsh", "pwsh", "tclsh", "nu", "deno run -", "bun run -",
    "Rscript -", "env python -", "/usr/bin/python3 -", ".venv/bin/python -", "nice python -",
    "tee /dev/null | python -", "bash -s", "zsh", "busybox sh", "stdbuf -o0 sh", "sh", "bash", "dash", "bash -e",
    "bash /dev/stdin", "sed 'e'", "sed 's/x/y/e'", "awk '{system($0)}'", "awk '{ \"cat\" | getline x; print x }'")]
QA_C += [
    f"echo '{BODY}' |& python -",
    "cat f.sh | sh",
    "cat f.sh | bash",
    "python3 < f.py",
    "sh < f.sh",
    "echo x | sed 'e gh api repos/o/r/issues/7/comments -f body=x'",
    "echo x | awk '{system($0)}'",
]
# controles: siguen pasando
QA_PASS = [
    "gh pr view 7 --json comments",
    "gh api repos/o/r/pulls/7",
    "gh api repos/o/r/issues/7/comments",
    "gh pr list",
    "gh run list",
    "gh pr checks 7 | grep fail",
    "git log | head",
    "gh api repos/{owner}/{repo}/pulls/7 --jq '{a: .number, b: .title}'",
    "gh pr view 7 --json title --jq .title | head -1",
    "gh pr view 7 --json number | python scripts/harness/x.py",
    "gh pr view 7 | sh scripts/x.sh",
    "git log --oneline | python -m json.tool",
    "gh pr list | sed -n '1,5p'",
    "gh pr list | sed 's/open/closed/g'",
    "gh pr list | sed 's/a/e/'",
    "gh run list | awk '{print $1}'",
    "git log | python3 -c 'import sys; print(sys.stdin.read())'",
    "python3 scripts/harness/doctor.py",
    "gh issue view 7 --comments api",
    "gh pr view api",
    "python - <<'EOF'\nprint(1)\nEOF",
    "gh api --paginate repos/o/r/pulls/7/comments",
]


@pytest.mark.parametrize("cmd", QA_A + QA_B + QA_C)
def test_qa_round_forms_are_denied(cmd, monkeypatch, capsys):
    """Cada forma hallada por QA: la guarda de `main` la deja pasar y la propuesta sin `check_gh_write` también."""
    _assert_denied(cmd, monkeypatch, capsys)


@pytest.mark.parametrize("cmd", QA_A + QA_B + QA_C)
def test_qa_round_denial_explains_itself(cmd):
    reason = cand.check_gh_write(cmd)
    assert reason and "post_pr_comment.py" in reason and "web de GitHub o una terminal fuera de Claude" in reason


@pytest.mark.parametrize("cmd", QA_PASS)
def test_qa_round_controls_pass(cmd, monkeypatch, capsys):
    assert cand.check_gh_write(cmd) is None, cmd
    assert decide(cand, cmd, monkeypatch, capsys) == (0, ""), cmd


def test_qa_round_counts():
    assert (len(QA_A), len(QA_B), len(QA_C), len(QA_PASS)) == (6, 5, 47, 22)


def test_qa_round_residual_d_documented_and_still_passes():
    """D se acepta como residual por decisión humana: estas formas pasan y así queda anotado."""
    for cmd in ("uv run gh api repos/o/r/issues/7/comments -f body=x",
                "pipx run gh api repos/o/r/issues/7/comments -f body=x",
                "chroot / gh api repos/o/r/issues/7/comments -f body=x",
                "osascript -e 'do shell script \"gh api repos/o/r/issues/7/comments -f body=x\"'"):
        assert cand.check_gh_write(cmd) is None, cmd
    text = (ROOT / "docs/designs/T-261.md").read_text()
    for needle in ("uv run gh api", "pipx run gh api", "chroot / gh api", "osascript"):
        assert needle in text, needle
