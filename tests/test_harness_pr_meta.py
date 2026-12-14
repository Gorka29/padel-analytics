"""`pr_meta.py` y la huella de `post_pr_comment.py` como cajas negras, con un `gh` simulado (T-252)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest
from harness_fakes import ROOT, _script, harness_env

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl

FAKE_GH = ROOT / "tests" / "fakes" / "fake_gh.py"
PR_META = ROOT / "scripts" / "harness" / "pr_meta.py"
POST = ROOT / "scripts" / "harness" / "post_pr_comment.py"
REPO = hl.load_config()["repo"]["github"]
HEAD = "c" * 40


class Env:
    def __init__(self, tmp_path):
        self.dir = tmp_path / "gh"
        self.dir.mkdir()
        self.tmp = tmp_path / "tmp"  # el "temporal del sistema" del subproceso
        self.tmp.mkdir()
        self.other = tmp_path / "other"  # fuera de cualquier raíz permitida
        self.other.mkdir()
        _script(tmp_path / "bin" / "gh", f'FAKE_GH_DIR="{self.dir}" exec "{sys.executable}" "{FAKE_GH}" "$@"\n')
        self.env = harness_env(tmp_path, FAKE_GH_DIR=str(self.dir), TMPDIR=str(self.tmp))

    def pr(self, number=7, **over):
        data = {"number": number, "state": "OPEN", "headRefName": "task/T-002-x", "isCrossRepository": False,
                "headRefOid": HEAD, "title": "T-002: algo", "body": "cuerpo"}
        data.update(over)
        (self.dir / f"pr-{number}.json").write_text(json.dumps(data))

    def run(self, script, *args):
        return subprocess.run([sys.executable, str(script), *map(str, args)], cwd=ROOT, env=self.env,
                              text=True, capture_output=True, check=False)

    def log(self):
        f = self.dir / "gh.log"
        return [json.loads(ln) for ln in f.read_text().splitlines()] if f.exists() else []

    def edits(self):
        return [c["argv"] for c in self.log() if c["argv"][:2] == ["pr", "edit"]]

    def file(self, name, text="nuevo cuerpo\n", where=None):
        p = (where or self.tmp) / name
        p.write_text(text)
        return p


@pytest.fixture
def gh(tmp_path):
    return Env(tmp_path)


def test_sc1_title_and_body_send_one_exact_edit(gh):
    gh.pr()
    body = gh.file("b.md")
    r = gh.run(PR_META, 7, "--title", "T-002: nuevo", "--body-file", body)
    assert r.returncode == 0, r.stderr
    argv = [c["argv"] for c in gh.log()]
    assert len(argv) == 2
    assert argv[0][:3] == ["pr", "view", "7"]
    assert argv[1] == ["pr", "edit", "7", "--repo", REPO, "--title", "T-002: nuevo", "--body-file", str(body)]


@pytest.mark.parametrize("only", ["title", "body"])
def test_sc2_only_the_requested_field_is_sent_and_nothing_else_is_touched(gh, only):
    gh.pr()
    args = ["--title", "T-002: solo título"] if only == "title" else ["--body-file", str(gh.file("b.md"))]
    r = gh.run(PR_META, 7, *args)
    assert r.returncode == 0, r.stderr
    (edit,) = gh.edits()
    assert edit == ["pr", "edit", "7", "--repo", REPO, *args]
    flat = " ".join(" ".join(c["argv"]) for c in gh.log())
    for forbidden in ("--add-label", "--remove-label", "--base", "--milestone", "--add-", "ready", "label"):
        assert forbidden not in flat


def test_sc3_refusals_exit_nonzero_without_editing(gh, tmp_path):
    gh.pr()
    gh.pr(number=8, headRefName="task/T-002-x", state="MERGED")
    gh.pr(number=9, isCrossRepository=True)
    real = gh.file("real.md")
    link = gh.tmp / "link.md"
    link.symlink_to(real)
    cases = [
        ((7,), "usage"),
        ((999, "--title", "T-002: x"), "command"),
        ((7, "--title", "   "), "title"),
        ((7, "--title", "T-002: a\nb"), "title"),
        ((7, "--title", "sin prefijo"), "title"),
        ((7, "--title", "T-003: otra tarea"), "title"),
        ((7, "--title", "T-002: " + "x" * 300), "title"),
        ((7, "--body-file", gh.file("fuera.md", where=gh.other)), "body-file"),
        ((7, "--body-file", link), "body-file"),
        ((7, "--body-file", gh.file("vacio.md", "  \n")), "body-file"),
        ((7, "--body-file", gh.tmp / "no-existe.md"), "body-file"),
        ((7, "--body-file", gh.file("enorme.md", "x" * 70_000)), "body-file"),
        ((8, "--title", "T-002: x"), "pr-state"),
        ((9, "--title", "T-002: x"), "same-repo"),
    ]
    for args, code in cases:
        r = gh.run(PR_META, *args)
        assert r.returncode != 0, args
        assert f"FAIL {code}" in r.stderr, (args, r.stderr)
    assert gh.edits() == []


def D(title, body):
    """Fórmula de la huella, recalculada aquí (no con `hl.meta_digest`)."""
    text = "title:" + (title or "").strip() + "\nbody:\n" + (body or "").replace("\r\n", "\n").rstrip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def comments(gh):
    return [c for c in gh.log() if c["argv"][:2] == ["pr", "comment"]]


def test_sc11_pr_review_gets_the_fingerprint_of_title_and_body_via_stdin(gh):
    gh.pr(title="T-002: algo", body="línea 1\r\nlínea 2\r\n")
    f = gh.file("r.md", f"PR-REVIEW {HEAD} APPROVED\n- todo bien\n")
    r = gh.run(POST, "pr-review", 7, f)
    assert r.returncode == 0, r.stderr
    (c,) = comments(gh)
    assert c["argv"] == ["pr", "comment", "7", "--repo", REPO, "--body-file", "-"]
    # T-260: `harness-role` va antes de la huella, que sigue siendo la última línea.
    assert c["stdin"] == (f.read_text() + "\nharness-role: pr-review\n"
                          + f"\npr-meta-sha256: {D('T-002: algo', 'línea 1' + chr(10) + 'línea 2')}\n")
    assert c["stdin"].rstrip("\n").splitlines()[-1] == f"pr-meta-sha256: {D('T-002: algo', 'línea 1' + chr(10) + 'línea 2')}"
    # la huella publicada la entiende la foto
    assert hl.review_meta_at([{"author": "x", "body": c["stdin"]}], HEAD, "x") == D(
        "T-002: algo", "línea 1\nlínea 2")


def test_sc11_other_roles_and_plain_review_text_get_no_fingerprint(gh):
    gh.pr()
    f = gh.file("d.md", "Ronda hecha\n")
    assert gh.run(POST, "dev", 7, f).returncode == 0
    (c,) = comments(gh)
    assert c["stdin"] == "Ronda hecha\n\nharness-role: dev\n"
    assert "pr-meta-sha256" not in c["stdin"]
    assert c["argv"] == ["pr", "comment", "7", "--repo", REPO, "--body-file", "-"]


def test_sc12_a_hand_written_fingerprint_is_refused_and_nothing_is_posted(gh):
    gh.pr()
    f = gh.file("r.md", f"PR-REVIEW {HEAD} APPROVED\n\npr-meta-sha256: {'a' * 64}\n")
    r = gh.run(POST, "pr-review", 7, f)
    assert r.returncode != 0 and "FAIL meta-line" in r.stderr
    assert comments(gh) == []


def test_fix_branch_title_keeps_its_task_prefix_and_docs_branch_is_free(gh):
    gh.pr(number=5, headRefName="fix/T-010-algo")
    assert gh.run(PR_META, 5, "--title", "docs: no vale").returncode != 0
    assert gh.run(PR_META, 5, "--title", "T-010: sí vale").returncode == 0
    gh.pr(number=6, headRefName="docs/sprint-3")
    assert gh.run(PR_META, 6, "--title", "docs: cierre").returncode == 0
    assert [e[2] for e in gh.edits()] == ["5", "6"]
