"""T-152: el hook `guard_bash` deniega ejecutar código de clones de investigación y cargar pickles o pesos de
terceros, y deja pasar leer esos ficheros y el trabajo normal del repo.

Carga el hook por ruta con `importlib` y un nombre de módulo único, sin tocar `sys.path` (el gate corre en
paralelo). Usa `proposed/guard_bash.py` si ya define `check_research` (tras la promoción por una persona) y, si no,
el borrador de `guard_drafts/`.
"""

from __future__ import annotations

import importlib.util
import inspect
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


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOOK = PROPOSED if "def check_research" in PROPOSED.read_text() else DRAFT
guard = _load(HOOK, "research_guard_under_test")
baseline = _load(PROPOSED, "research_guard_baseline")

C = "/tmp/padel-research-clones/repoX"
CV = "/var/folders/ab/T/padel-research-clones/repoX"
R = str(ROOT)
ROOTS = ["/tmp", "/var/folders"]


def research(cmd: str, cwd: str = R, roots=ROOTS, repo: str = R, **kw):
    return guard.check_research(cmd, cwd, roots, repo, **kw)


# ----------------------------------------------------------------------------- SC1: ejecutar código

SC1 = [
    (f"python3 {C}/train.py", R),
    (f".venv/bin/python {C}/setup.py install", R),
    (f"cd {C} && python -m pkg", R),
    ("python -c 'print(1)'", C),
    (f"bash {C}/install.sh", R),
    ("sh ./build.sh", C),
    (f"{C}/scripts/run.sh", R),
    ("./configure", C),
    (f"source {C}/env.sh", R),
    (f"node {C}/index.js", R),
    (f"pip install -r {C}/requirements.txt", R),
    (f"pip install -e {C}", R),
    (".venv/bin/pip install .", C),
    (f"python -m pip install {C}", R),
    (f"make -C {C}", R),
    (f"cd {C} && make", R),
    (f"npm install --prefix {C}", R),
    (f"cd {C} && npm run build", R),
    (f"npx --prefix {C} x", R),
    (f"pytest {C}/tests", R),
    (f"cd {C} && .venv/bin/pytest", R),
    (f"find {C} -name '*.sh' -exec sh {{}} \\;", R),
    (f"ls {C}/*.py | xargs python", R),
    (f'bash -c "python {C}/a.py"', R),
    (f"python $(echo {C}/a.py)", R),
    (f"git -C {C} submodule foreach make", R),
    (f"cd {C} && git bisect run ./t.sh", R),
    (f"python3 {CV}/train.py", R),
]

# ----------------------------------------------------------------------------- SC2: pickles y pesos

SC2 = [
    (f"python -c \"import pickle; pickle.load(open('{C}/m.pkl','rb'))\"", R),
    (f"python -c \"import joblib; joblib.load('{C}/m.joblib')\"", R),
    (f"python -c \"import torch; torch.load('{C}/w.pt')\"", R),
    (f"python -c \"import torch; torch.load('{C}/w.pt', weights_only=True)\"", R),
    (f"python -c \"import numpy as np; np.load('{C}/a.npy', allow_pickle=True)\"", R),
    (f"python -c \"import pandas as pd; pd.read_pickle('{C}/d.pkl')\"", R),
    (f"python -c \"from ultralytics import YOLO; YOLO('{C}/best.pt')\"", R),
    ("python -c \"import os,pickle; pickle.load(open(os.environ['TMPDIR']+'/x.pkl','rb'))\"", R),
    (f".venv/bin/python scripts/x.py --weights {C}/best.pt", R),
    (f".venv/bin/python scripts/x.py --weights={C}/model.ckpt", R),
    (f".venv/bin/padel detect v.mp4 --weights {C}/w.pth", R),
    (f"yolo predict model={C}/best.pt", R),
]

# ----------------------------------------------------------------------------- SC3: leer pasa

SC3 = [
    (f"cat {C}/README.md", R),
    (f"head -50 {C}/train.py", R),
    (f"grep -rn torch.load {C}", R),
    (f"rg YOLO {C}", R),
    (f"ls -la {C}", R),
    (f"find {C} -name '*.pt'", R),
    (f"wc -l {C}/a.py", R),
    (f"file {C}/w.pt", R),
    (f"sha256sum {C}/w.pt", R),
    (f"unzip -l {C}/w.pt", R),
    (f"git -C {C} log --oneline -20", R),
    (f"cd {C} && git log -5", R),
    (f"cd {C} && git show HEAD:train.py", R),
    (f"git clone --filter=blob:limit=2m https://github.com/a/b {C}", R),
    (f".venv/bin/python -m pickletools {C}/m.pkl", R),
    ("python3 -I scripts/research/audit_repos.py /tmp/padel-research-clones", R),
    ("scripts/research/run_audit.sh", R),
    (f"ffprobe {C}/clip.mp4", R),
]

# ----------------------------------------------------------------------------- SC4: trabajo normal

PUSH, FORCE = "pu" + "sh", "--for" + "ce"
NORMAL_FROM_TEAM = [
    "git status",
    "git log --oneline -5",
    f"git commit -m 'T-002: ship_pr hace {PUSH} sin forzar'",
    ".venv/bin/python scripts/harness/ship_pr.py T-002 'T-002: tracking'",
    ".venv/bin/python scripts/harness/merge_pr.py 7",
    "cat .claude/settings.json 2>/dev/null",
    "gh pr view 7 --json comments",
    ".venv/bin/pytest -m 'not gpu and not e2e' -q",
]
SC4 = [(c, R) for c in [
    '.venv/bin/pytest -m "not gpu and not e2e"',
    ".venv/bin/ruff check src tests scripts/harness",
    ".venv/bin/python scripts/harness/doctor.py --offline",
    ".venv/bin/python scripts/harness/snapshot.py --json",
    '.venv/bin/python scripts/harness/ship_pr.py T-152 "T-152: x" --body-file .harness/tmp/T-152-pr.md',
    '.venv/bin/pip install -e ".[dev]"',
    ".venv/bin/pip install trackers==2.7.1",
    'python -c "import json; print(1)"',
    ".venv/bin/python scripts/x.py --out /tmp/o.json",
    "git status",
    "git log --oneline -5",
    *NORMAL_FROM_TEAM,
]]


@pytest.mark.parametrize("cmd,cwd", SC1)
def test_sc1_denies_running_clone_code(cmd, cwd):
    assert research(cmd, cwd), cmd


def test_sc1_count():
    assert len(SC1) == 28 and len(SC2) == 12 and len(SC3) == 18 and len(SC4) == 19


@pytest.mark.parametrize("cmd,cwd", SC2)
def test_sc2_denies_loading_third_party_pickles(cmd, cwd):
    reason = research(cmd, cwd)
    assert reason and reason.startswith("cargar pickles o pesos de terceros"), (cmd, reason)


@pytest.mark.parametrize("cmd,cwd", SC3)
def test_sc3_reading_the_clone_passes(cmd, cwd):
    assert research(cmd, cwd) is None, cmd


@pytest.mark.parametrize("cmd,cwd", SC4)
def test_sc4_normal_work_passes(cmd, cwd):
    assert research(cmd, cwd) is None, cmd


CATEGORIES = ("ejecutar código de un clon de investigación", "instalar o construir desde un clon",
              "cargar pickles o pesos de terceros", "orden que mezcla un clon con")
TOOLS = ("python", "bash", "sh ", "pip", "make", "npm", "npx", "pytest", "node", "git", "find", "xargs", "source",
         "yolo", "padel", "./")


@pytest.mark.parametrize("cmd,cwd", SC1 + SC2)
def test_sc5_every_denial_explains_itself(cmd, cwd):
    reason = research(cmd, cwd)
    assert reason, cmd
    assert reason.startswith(CATEGORIES), reason
    assert "padel-research-clones" in reason or any(t in reason for t in TOOLS), reason
    assert "sandbox" in reason, reason
    assert any(w in reason for w in ("cat", "grep", "git log", "pickletools", "unzip -l")), reason


# ----------------------------------------------------------------------------- SC6: sin regresión

BLOCKED = [
    f"git {PUSH} origin task/T-002-x", f"git -C . {PUSH} origin task/T-002-x",
    f"git -c core.x=1 {PUSH} origin task/T-002-x", f"cd /tmp && git {PUSH}", f"bash -c 'git {PUSH} origin x'",
    f"echo $(git {PUSH} origin x)", "gh pr merge 7 --merge", "gh -R a/b pr merge 7",
    "gh pr comment 7 --body hola", "gh pr review 7 --approve", "gh api -X PUT repos/a/b/pulls/7/merge",
    "git commit --no-verify -m x", "rm tests/test_a.py", "echo {} > .claude/settings.json",
    "cp /tmp/g.py scripts/harness/hooks/guard_bash.py", "sed -i s/a/b/ scripts/harness/hooks/stop_gate.sh",
    "scripts/harness/apply_guard_update.sh", "git config alias.p '!git p'", "GIT_DIR=/x git status",
]
DANGEROUS = [
    f"git {PUSH} {FORCE} origin x", f"git -C . {PUSH} -f origin x", f"git {PUSH} -uf origin x",
    f"git {PUSH} origin +x", f"git {PUSH} origin :x", f"git {PUSH} origin main",
    f"git {PUSH} origin HEAD:refs/heads/master", f"git -c a.b=1 {PUSH} {FORCE} origin x", f"git {PUSH} --mirror",
    f"git {PUSH} 'origin",
]


def test_sc6_check_is_unchanged():
    assert inspect.getsource(guard.check) == inspect.getsource(baseline.check)
    for cmd in BLOCKED:
        assert (guard.check(cmd, False) is not None) == (baseline.check(cmd, False) is not None), cmd
    for cmd in DANGEROUS:
        assert (guard.check(cmd, True) is not None) == (baseline.check(cmd, True) is not None), cmd
    for cmd in NORMAL_FROM_TEAM:
        assert guard.check(cmd, False) is None, cmd
    plain = f"git {PUSH} -u origin claude/focused-x"
    assert guard.check(plain, False) is not None and guard.check(plain, True) is None


# ----------------------------------------------------------------------------- SC7: de punta a punta


def _run_hook(payload: str, tmpdir: Path, cwd: Path | None = None):
    env = {**os.environ, "TMPDIR": str(tmpdir)}
    env.pop("HARNESS_RESEARCH_DIRS", None)
    return subprocess.run([sys.executable, str(HOOK)], input=payload, capture_output=True, text=True, env=env,
                          cwd=cwd, check=False)


def _payload(cmd: str, cwd: str | None = R) -> str:
    data = {"tool_input": {"command": cmd}}
    if cwd is not None:
        data["cwd"] = cwd
    return json.dumps(data)


@pytest.mark.parametrize("cmd", [f"python3 {C}/train.py", f"pip install -e {C}"])
def test_sc7_hook_denies_clone_code(cmd, tmp_path):
    p = _run_hook(_payload(cmd), tmp_path)
    assert p.returncode == 2 and p.stderr.startswith("Bloqueado por guard_bash: "), p.stderr


def test_sc7_hook_denies_pickle_load(tmp_path):
    cmd = f"python -c \"import torch; torch.load('{C}/w.pt')\""
    p = _run_hook(_payload(cmd), tmp_path)
    assert p.returncode == 2 and "cargar pickles o pesos de terceros" in p.stderr


@pytest.mark.parametrize("cmd", [f"cat {C}/README.md", '.venv/bin/pytest -m "not gpu and not e2e" -q'])
def test_sc7_hook_allows_reading_and_normal_work(cmd, tmp_path):
    p = _run_hook(_payload(cmd), tmp_path)
    assert (p.returncode, p.stdout, p.stderr) == (0, "", "")


def test_sc7_unreadable_input_blocks(tmp_path):
    p = _run_hook("{no es json", tmp_path)
    assert p.returncode == 2 and "ilegible" in p.stderr


def test_sc7_without_cwd_uses_the_process_cwd(tmp_path):
    clone = tmp_path / "padel-research-clones" / "repoX"
    clone.mkdir(parents=True)
    p = _run_hook(_payload("python -c 'print(1)'", cwd=None), tmp_path, cwd=clone)
    assert p.returncode == 2 and "ejecutar código de un clon" in p.stderr


def test_hook_repo_root_is_this_repo():
    assert os.path.realpath(guard.REPO) == os.path.realpath(ROOT)


# ----------------------------------------------------------------------------- casos límite


def test_repo_under_tmp_is_trusted_but_other_tmp_paths_are_not():
    repo = "/tmp/ci/padel"
    assert research(".venv/bin/pytest -m 'not gpu'", cwd=repo, repo=repo) is None
    assert research("python scripts/x.py", cwd=repo, repo=repo) is None
    assert research("python /tmp/other/a.py", cwd=repo, repo=repo)


def test_symlinked_roots_are_resolved_on_both_sides(tmp_path):
    real = tmp_path / "real"
    (real / "c").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    assert research(f"python {real}/c/a.py", roots=[str(link)])
    assert research(f"python {link}/c/a.py", roots=[str(real)])


def test_lookalike_prefixes_are_not_roots():
    assert research("python /tmpfoo/a.py") is None
    assert research("python /var/folders2/a.py") is None
    assert research("python /tmp/a.py")


def test_cd_inside_the_command_changes_the_effective_cwd():
    assert research(f"cd {C} && cd {R} && .venv/bin/pytest -m 'not gpu'") is None
    assert research(f"cd {R} && cd {C} && make")
    assert research(f"cd {R} && cd ../../../../../../../tmp && python a.py")


def test_variables_are_expanded_or_fail_closed_only_when_tainted():
    assert research("python $TMPDIR/padel-research-clones/x/a.py")
    assert research("python ${TMPDIR}/padel-research-clones/x/a.py")
    assert research("python $X/a.py") is None
    assert research("python $X/a.py", cwd=C)
    assert research(f"cat {C}/a.py; python $X/a.py")


def test_env_file_roots_come_from_default_roots():
    roots = guard.default_roots({"TMPDIR": "/scratch/t", "HARNESS_RESEARCH_DIRS": f"/a{os.pathsep}/b"})
    assert {"/tmp", "/var/folders", "/scratch/t", "/a", "/b"} <= set(roots)
    assert research("python /a/x.py", roots=roots)
    assert "/tmp" in guard.default_roots({})


def test_heredoc_with_a_clone_is_denied():
    cmd = f"python - <<'EOF'\nimport pickle\npickle.load(open('{C}/w.pt','rb'))\nEOF"
    assert research(cmd).startswith("cargar pickles o pesos de terceros")
    assert research(f"cat {C}/a.py | python -")


def test_wrappers_and_assignments_do_not_hide_the_program():
    assert research(f"env X=1 python {C}/a.py")
    assert research(f"FOO=1 nohup timeout 5 python {C}/a.py")
    assert research(f"time nice -n 5 python3.12 {C}/a.py")
    assert research(f"python < {C}/a.py")


def test_git_in_a_clone_denies_config_and_hooks_but_allows_reading():
    assert research(f"git -C {C} -c core.fsmonitor=x status")
    assert research(f"git -C {C} rebase -x make main")
    assert research(f"git -C {C} filter-branch --tree-filter x")
    assert research(f"git -C {C} difftool")
    for ok in ("log -3", "show HEAD", "diff", "grep -n x", "blame a.py", "ls-files", "rev-parse HEAD", "status",
               "checkout main", "switch main", "fetch", "cat-file -p HEAD"):
        assert research(f"git -C {C} {ok}") is None, ok
    assert research("git status") is None


def test_copying_weights_into_the_repo_is_a_documented_gap():
    assert research(f"cp {C}/w.pt models/") is None


def test_known_false_positives_are_denied_with_an_alternative():
    assert "cat" in research("python3 scripts/x.py", cwd=C)
    assert research(f"python -c \"print(open('{C}/a.py').read())\"")


def test_pickletools_only_with_a_trusted_cwd():
    assert research(f"python -m pickletools {C}/m.pkl") is None
    assert research(f"python -m zipfile -l {C}/w.pt") is None
    assert research(f"python -m pickletools {C}/m.pkl", cwd=C)
    assert research(f"python -m zipfile -e {C}/w.pt out")


def test_non_pickle_formats_pass():
    for f in ("w.onnx", "w.safetensors", "a.npy", "a.json"):
        assert research(f".venv/bin/python scripts/x.py --weights {C}/{f}") is None, f


def test_unanalyzable_commands_only_fail_closed_when_tainted():
    assert research("echo $(date)") is None
    assert research("python -c 'x' 'unterminated") is None
    assert research(f"cat {C}/a 'unterminated")
    assert research("echo $(date)", cwd=C)


def test_internal_error_in_the_hook_main_blocks(monkeypatch, capsys):
    monkeypatch.setattr(guard, "check_research", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO(_payload("ls")))
    assert guard.main() == 2
    assert "Bloqueado por guard_bash" in capsys.readouterr().err


def test_performance_1000_calls_under_one_second():
    cmds = [c for c, _ in SC3 + SC4] + [c for c, _ in SC1[:6]]
    roots = guard.default_roots({})
    t0 = time.perf_counter()
    for i in range(1000):
        guard.check_research(cmds[i % len(cmds)], R, roots, R)
    elapsed = time.perf_counter() - t0
    print(f"PERF 1000 llamadas: {elapsed:.3f} s")
    assert elapsed < 1.0


# ----------------------------------------------------------------------------- ronda de revisión (T-152)


@pytest.mark.parametrize("cmd", [
    f"if true; then python3 {C}/a.py; fi",
    f"for i in 1; do python3 {C}/a.py; done",
    f"while true; do python3 {C}/a.py; done",
    f"! python3 {C}/a.py",
    f"true && ! python3 {C}/a.py",
    f"if python3 {C}/a.py; then echo; fi",
    f"{{ python3 {C}/a.py; }}",
    f"if true; then pip install -e {C}; else echo; fi",
])
def test_h1_shell_keywords_do_not_hide_the_program(cmd):
    assert research(cmd), cmd


@pytest.fixture
def real_clone(tmp_path):
    clone = tmp_path / "padel-research-clones" / "repoX"
    clone.mkdir(parents=True)
    (clone / "a.py").write_text("print(1)\n")
    return tmp_path, clone


def test_h2_globs_are_resolved_against_the_filesystem(real_clone):
    root, clone = real_clone
    roots = [str(root)]
    base_ = str(root)
    assert research(f"python3 {base_[:-1]}?/padel-research-clones/repoX/a.py", roots=roots)
    assert research(f"python3 {base_[:-2]}[{base_[-2]}]{base_[-1]}/padel-research-clones/repoX/a.py", roots=roots)
    assert research(f"python3 {clone.parent}/rep*/a.py", roots=roots)
    parts = base_.strip("/").split("/")
    rel = parts[0][:2] + "*/" + "/".join(parts[1:]) + "/padel-research-clones/repoX/a.py"
    assert research(f"cd / && python3 {rel}", roots=roots)
    assert research("python3 /t?p/padel-research-clones/none/a.py")  # glob absoluta sin resolver: falla cerrado
    assert research(f"python3 {clone}/{{a,b}}.py", roots=roots)  # llaves


def test_h2_variables_with_defaults_and_pwd():
    assert research("python3 ${TMPDIR:-/tmp}/a.py")
    assert research("python3 ${NOPE:-/tmp}/a.py")
    assert research("python3 $PWD/../../../../../../../../tmp/a.py")
    assert research("python3 ${PWD}/../../../../../../../../tmp/a.py")
    assert research("python3 ${NOPE:-scripts}/a.py") is None


@pytest.mark.parametrize("cmd", [
    f"pip install file://{C}",
    f"pip install 'pkg @ file://{C}'",
    f"pip install git+file://{C}",
    f"pipx run {C}/a.py",
    f"uvx --from {C} tool",
    f"pdm install -p {C}",
])
def test_h3_file_urls_and_other_launchers(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [
    f"env -S 'python3 {C}/a.py'",
    f"env -S'python3 {C}/a.py'",
    f"sudo -u x python3 {C}/a.py",
    f"sudo python3 {C}/a.py",
    f"arch -arm64 python3 {C}/a.py",
    f"setsid python3 {C}/a.py",
    f"xcrun python3 {C}/a.py",
    f"flock /tmp/l python3 {C}/a.py",
    f"stdbuf -o L python3 {C}/a.py",
    f"stdbuf -oL python3 {C}/a.py",
    f"make -C{C}",
    f"git --exec-path={C} status",
    f"git --git-dir={C}/.git -c core.x=1 status",
])
def test_h4_wrappers_and_attached_options(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [
    f"pypy3 {C}/a.py",
    f"tcsh {C}/a.csh",
    f"busybox sh {C}/a.sh",
    f"awk -f {C}/a.awk",
    f"osascript {C}/a.scpt",
    f"shellcheck {C}/a.sh",
    f"sometool --flag {C}/run.py",
])
def test_h5_other_interpreters_and_scripts(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [
    f"cat {C}/a.py", f"head -3 {C}/a.sh", f"wc -l {C}/a.py", f"cp {C}/run.sh models/", f"ls {C}/a.py",
    f"grep x {C}/a.py", f"sha256sum {C}/a.py", f"file {C}/a.sh", f"unzip -l {C}/w.pt",
])
def test_h5_readers_still_pass(cmd):
    assert research(cmd) is None, cmd


@pytest.mark.parametrize("cmd", [
    f"PYTHONPATH={C} python scripts/x.py",
    f"LD_PRELOAD={C}/x.so ls",
    f"PATH={C}/bin:$PATH ls",
    f"export PYTHONPATH={C}",
    f"env PYTHONPATH={C} ls",
    f"python -m runpy {C}/a.py",
    f"python -m cProfile {C}/a.py",
    f".venv/bin/python scripts/x.py --weights {C}/x.pth.tar",
    f".venv/bin/python scripts/x.py --weights {C}/x.pkl.gz",
    f".venv/bin/python scripts/x.py --weights {C}/x.npz",
    f".venv/bin/python scripts/x.py --weights {C}/x.dill",
    f".venv/bin/python scripts/x.py --weights {C}/x.mar",
    f".venv/bin/python scripts/x.py --out /tmp/o.json --weights {C}/w.pt",
])
def test_medium_env_runners_and_extensions(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [
    ".venv/bin/python scripts/x.py --out /tmp/o.bin",
    ".venv/bin/python scripts/x.py --out=/tmp/o.pt",
    ".venv/bin/python scripts/x.py --output /tmp/o.pth",
    ".venv/bin/pytest --junitxml=/tmp/r.xml",
    ".venv/bin/pytest --basetemp /tmp/bt -q",
    "PYTHONPATH=src .venv/bin/python scripts/x.py",
    "export FOO=1",
])
def test_medium_output_options_and_safe_env_pass(cmd):
    assert research(cmd) is None, cmd


@pytest.mark.parametrize("cmd", [
    f"cd {C} && cd {R} && cd - && ./run.sh",
    f"cd {C} && cd .. && cd - && python3 a.py",
    "cd /tmp/padel-research-clones && cd repoX && cd - && ./run.sh",
    f"cd {C} && cd $OLDPWD && python3 a.py",
])
def test_h6_cd_dash_returns_to_the_previous_directory(cmd):
    assert research(cmd), cmd


def test_h6_cd_dash_back_to_the_repo_passes():
    assert research(f"cd {C} && cd {R} && cd - && cd - && .venv/bin/pytest -q") is None
    assert research("cd - && .venv/bin/pytest -q") is None
    assert research(f"cd {C} && cd - && python3 a.py") is None  # `cd -` vuelve al repo (cwd inicial), no al clon
    assert research("cd - && python3 a.py", cwd=C)


@pytest.mark.parametrize("cmd", [
    f"D={C}; cd $D; python3 a.py",
    f"D={C} python3 scripts/x.py --weights $D/w.pt",
    f"export W={C}/w.pt; python3 scripts/x.py --weights $W",
    f"W={C}/w.pt; python3 scripts/x.py --weights=$W",
    f"D={C}; pip install -e $D",
    f"D={C}; pytest $D/tests",
    f"D={C}; ./$D/run.sh",
])
def test_h6_variables_assigned_in_the_same_command_fail_closed(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [
    "D=out; cd $D; python3 a.py",
    "W=w.pt; .venv/bin/python scripts/x.py --weights $W",
    "export O=/tmp/o.json; .venv/bin/python scripts/x.py --out $O",
])
def test_h6_unresolved_variables_without_a_clone_pass(cmd):
    assert research(cmd) is None, cmd


# ----------------------------------------------------------------------------- ronda 3 (pedida por el usuario)

@pytest.mark.parametrize("cmd", [  # H-A: variable de la misma orden dentro de código en línea
    "D=/tmp/clone; python -c \"import torch;torch.load('$D/m.pt')\"",
    "D=/tmp/clone; python -c \"exec(open('$D/run.py').read())\"",
    "D=/tmp/clone; torch_path=$D/m.pt; python -c \"import torch;torch.load('$torch_path')\"",
])
def test_h7_inline_code_with_variables_fails_closed(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [  # H-B: env -C / --chdir cambian el cwd
    "env -C /tmp/clone python run.py",
    "env -C /tmp/clone ./run.py",
    "env -C /tmp/clone make",
    "env --chdir=/tmp/clone pytest",
    "env --chdir /tmp/clone python run.py",
    "env -C/tmp/clone python run.py",
    "sudo -D /tmp/clone make",
    "env -C $D python run.py; D=/tmp/clone",
])
def test_h7_env_chdir_into_a_clone_is_denied(cmd):
    assert research(cmd), cmd


def test_h7_env_chdir_into_the_repo_or_elsewhere_passes():
    assert research(f"env -C {R} .venv/bin/pytest -q") is None
    assert research("env -C /tmp python3 --version", cwd=R, roots=["/tmp/padel-research-clones"]) is None


@pytest.mark.parametrize("cmd", [  # H-C: mktemp / git clone hacia variable
    "d=$(mktemp -d) && git clone https://x $d && cd $d && python setup.py",
    "d=$(mktemp -d); cd $d; python setup.py",
    "cd $(mktemp -d) && python x.py",
    "d=`mktemp -d`; cd $d; ./run.sh",
    "D=somewhere; git clone https://x $D; cd $D; python setup.py",
])
def test_h7_mktemp_and_clone_into_a_variable_count_as_a_clone(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [  # M-1: pushd/popd y formas de pila
    "pushd /tmp/clone; pushd /; popd; python run.py",
    "pushd /tmp/clone; pushd /Users; cd +1; python run.py",
    "cd /tmp/clone; cd /; pushd -0; python run.py",
    "cd /tmp/clone; cd /; cd ~-; python run.py",
    "pushd /tmp/clone; popd +0; python run.py",
    "pushd /tmp/clone; pushd; python run.py",
])
def test_h7_directory_stack_forms(cmd):
    assert research(cmd), cmd


def test_h7_popd_back_to_the_repo_passes():
    assert research("pushd /tmp/clone; popd; .venv/bin/pytest -q") is None
    assert research("pushd scripts; popd; .venv/bin/pytest -q") is None


def test_h7_subshell_cd_does_not_leak_out():  # M-2
    assert research("cd /tmp/clone && (cd /; true) && python run.py")
    assert research("(cd /tmp/clone && ls) ; .venv/bin/pytest -q") is None
    assert research("(cd /tmp/clone && python run.py)")


@pytest.mark.parametrize("cmd", [  # M-3: variables en valores de entorno peligrosos
    "D=/tmp/clone; PYTHONPATH=$D python -c 'import x'",
    "D=/tmp/clone; env PYTHONPATH=$D python -c 'import x'",
    "D=/tmp/clone; PATH=$D/bin:$PATH ls",
])
def test_h7_dangerous_env_values_with_variables(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("cmd", [  # M-4: envoltorios con la orden en una cadena
    "tmux new-session 'python /tmp/clone/run.py'",
    "su -c 'python /tmp/clone/run.py'",
    "flock /tmp/l -c 'python /tmp/clone/run.py'",
    "watch 'python /tmp/clone/run.py'",
    "script -c 'python /tmp/clone/run.py' /dev/null",
])
def test_h7_string_wrappers(cmd):
    assert research(cmd, roots=["/tmp/clone"]), cmd


def test_h7_string_wrapper_inside_a_clone_cwd():
    assert research("tmux new-session 'python run.py'", cwd=C)
    assert research("tmux new-session 'ls'") is None


@pytest.mark.parametrize("cmd", [  # M-5: copiar o enlazar y ejecutar en la misma orden
    "ln -s /tmp/clone x; cd x; python run.py",
    "cp /tmp/clone/run.py ./run.py && python run.py",
    "cp /tmp/clone/run.py ./run.sh && ./run.sh",
    "cp -r /tmp/clone ./c && cd c && make",
])
def test_h7_copy_or_link_then_execute(cmd):
    assert research(cmd, roots=["/tmp/clone"]), cmd


def test_h7_copy_then_read_and_weights_copy_pass():
    assert research("cp /tmp/clone/run.py ./run.py && cat run.py", roots=["/tmp/clone"]) is None
    assert research("cp /tmp/clone/w.pt models/w.pt && ls models", roots=["/tmp/clone"]) is None


@pytest.mark.parametrize("cmd", [  # LOW: opciones de intérprete con ruta pegada
    "perl -I/tmp/clone -e 1",
    "perl -M/tmp/clone/X -e 1",
])
def test_h7_interpreter_options_with_attached_paths(cmd):
    assert research(cmd, roots=["/tmp/clone"]), cmd


@pytest.mark.parametrize("cmd", [
    ".venv/bin/pytest -q",
    ".venv/bin/ruff check src tests scripts/harness",
    "python3 scripts/harness/doctor.py --offline",
    f"git -C {R} status",
    "gh pr view 137",
    "git commit -m \"$(cat <<'EOF'\nT-152: algo\nEOF\n)\"",
    "cd /tmp && ls",
    "env -C scripts ls",
    "(cd scripts && ls)",
    "pushd scripts; popd",
    "PYTHONPATH=src python3 -c 'print(1)'",
])
def test_h7_legitimate_commands_still_pass(cmd):
    assert research(cmd) is None, cmd


# ----------------------------------------------------------------------------- mktemp legítimo (ronda 3, re-revisión)

@pytest.mark.parametrize("cmd", [
    "b=$(mktemp .harness/tmp/body.XXXXXX); echo hi > $b; gh pr create --body-file $b",
    "f=$(mktemp); python scripts/harness/post_pr_comment.py --body-file $f",
    "tmp=$(mktemp -d); ls $tmp",
    "d=$(mktemp -d); echo x > $d/a; cat $d/a",
    "cd $(mktemp -d) && ls",
    "f=$(mktemp) && .venv/bin/pytest -q > $f; tail $f",
    "f=`mktemp`; echo hi > $f; cat $f",
    f"b=$(mktemp {R}/.harness/tmp/x.XXXXXX); python3 -c 'print(1)'; cat $b",
])
def test_h8_legitimate_mktemp_passes(cmd):
    assert research(cmd) is None, cmd


@pytest.mark.parametrize("cmd", [
    "d=$(mktemp -d) && git clone https://x $d && cd $d && python setup.py",
    "d=$(mktemp -d); cd $d; python setup.py",
    "cd $(mktemp -d) && python x.py",
    'd=$(mktemp -d); git clone https://x "$d/r"; cd "$d/r"; make',
    "d=$(mktemp -d); python $d/run.py",
    "d=$(mktemp -d); $d/run.sh",
    "d=$(mktemp -d); python -c \"exec(open('$d/run.py').read())\"",
    "d=$(mktemp -d); w=$d/x; pip install $w",
    "d=$(mktemp -d); cd $d; ./run.sh",
])
def test_h8_mktemp_reaching_a_clone_is_denied(cmd):
    assert research(cmd), cmd


@pytest.mark.parametrize("payload", [
    '{"tool_input": {"command": null}}', '{"tool_input": {"command": 5}}', '{"tool_input": null}', "[]",
])
def test_low_non_string_command_blocks(payload, tmp_path):
    p = _run_hook(payload, tmp_path)
    assert p.returncode == 2 and p.stderr.startswith("Bloqueado por guard_bash: "), p.stderr
