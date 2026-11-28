#!/usr/bin/env python3
"""The review an AI agent's work must pass before it becomes a commit, a push or a merge.

Claude Code runs this before every tool call that can run a shell command (.claude/settings.json, PreToolUse).
Anything that is not git or gh passes straight through. What it gates:

- ``git commit`` (and ``merge``/``cherry-pick``/``revert --continue``, which commit): the staged tree is exported to
  a temporary directory, exactly as it will be committed (unstaged and untracked files are not in it), and must pass

  1. the CI test workflow's own ``uv`` steps (on an OS CI does not run, a test that also fails at the base commit
     is reported and does not block: see check_tree), read from .github/workflows in that tree and run in order, in an
     environment kept only for this gate and synced the way the workflow syncs it, so what passes here is what CI
     runs, and changing the workflow changes the gate with it;
  2. ``uv lock --check``: the lock matches pyproject.toml, so CI installs what was tested;
  3. ruff's error-class rules (E9, F63, F7, F82: syntax errors, undefined names, broken comparisons) on every
     Python file and notebook the commit changes.

  When all of that passes, a change that could make a check easier is shown to the person for approval
  ("ask") instead of being allowed: tests or test files removed, fewer asserts, new skip/xfail/slow markers, or
  edits to the workflows, pytest.ini, this gate or its hook.
- ``git push``: every pushed tip must be a tree this gate passed, or pass it now.
- ``gh pr merge``: every check on the pull request must have finished and passed.
- Ways around the review are refused: ``--no-verify``, committing paths or ``-a`` that bypass the staged tree, a
  merge or cherry-pick that commits by itself, rebase/am/commit-tree/filter-branch, and ``git pull`` that merges.

Run the checks by hand (this is what the hook runs):

    python3 scripts/agent_gate.py check          # the staged tree
    python3 scripts/agent_gate.py check <rev>    # a commit's tree
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# ruff's error-class rules: the set flake8 and GitHub's Python CI template treat as "the build is broken".
LINT_RULES = "E9,F63,F7,F82"
# A diff that adds one of these makes a test run less, so a person approves it.
WEAKENING_MARKERS = re.compile(
    r"pytest\.mark\.(skip|skipif|xfail|slow)\b|pytest\.(skip|xfail|importorskip)\(|unittest\.skip|@skip\b|"
    r"--deselect|-k\s+['\"]?not\b|continue-on-error"
)
TEST_FUNCTION = re.compile(r"^\s*(async\s+)?def\s+test_\w*\s*\(", re.M)
ASSERTION = re.compile(r"^\s*(assert\b|self\.assert\w*\(|pytest\.raises\(|pytest\.approx\()", re.M)
# Files that define what the checks are. A change to one is shown to a person.
CHECK_DEFINITIONS = re.compile(r"^(\.github/workflows/.*|pytest\.ini|setup\.cfg|tox\.ini|\.claude/settings\.json|scripts/agent_gate\.py|\.pre-commit-config\.yaml)$")
GIT_GLOBAL_OPTIONS_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--config-env"}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
OUTPUT_TAIL = 6000
# GitHub does not run any workflow for a push whose commit message says one of these.
SKIP_CI = re.compile(r"\[(skip ci|ci skip|no ci|skip actions|actions skip)\]|skip-checks:\s*true", re.I)
# Editing these switches the gate off or changes it, so a person approves the edit.
GATE_FILES = (".claude/settings.json", ".claude/settings.local.json", "scripts/agent_gate.py")  # characters of a failing step's output given back to the agent


class Refused(Exception):
    """The tool call must not run; the message says why and what to do instead."""


class NeedsPerson(Exception):
    """The checks passed but the change could weaken them; a person decides."""


# --------------------------------------------------------------------------------------------------------- git


def git(repo: Path, *args: str, check: bool = True, input: str | None = None) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, input=input)
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def repo_root(path: Path) -> Path | None:
    done = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return Path(done.stdout.strip()) if done.returncode == 0 else None


def common_dir(repo: Path) -> Path:
    return Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"))


def gate_home(repo: Path) -> Path:
    home = common_dir(repo) / "agent-gate"
    (home / "passed").mkdir(parents=True, exist_ok=True)
    return home


@contextmanager
def checkout(repo: Path, tree: str, parent: str | None) -> Iterator[Path]:
    """A detached git worktree of ``tree``: a real checkout, as CI's is (tests may call git), holding exactly that
    tree, so nothing unstaged or untracked is in it. The commit it needs is a dangling object on no branch."""
    ident = {"GIT_AUTHOR_NAME": "agent gate", "GIT_AUTHOR_EMAIL": "agent-gate@localhost",
             "GIT_COMMITTER_NAME": "agent gate", "GIT_COMMITTER_EMAIL": "agent-gate@localhost"}
    made = subprocess.run(["git", "-C", str(repo), "commit-tree", tree, "-m", "agent gate", *(["-p", parent] if parent else [])],
                          capture_output=True, text=True, env={**os.environ, **ident})
    if made.returncode != 0:
        raise RuntimeError(f"git commit-tree failed: {made.stderr.strip()}")
    path = Path(tempfile.mkdtemp(prefix="agent-gate-")) / "tree"
    git(repo, "worktree", "add", "--detach", "--force", str(path), made.stdout.strip())
    try:
        yield path
    finally:
        git(repo, "worktree", "remove", "--force", str(path), check=False)
        shutil.rmtree(path.parent, ignore_errors=True)
        git(repo, "worktree", "prune", check=False)


def changed_files(repo: Path, base: str | None, tree: str) -> list[tuple[str, str]]:
    """(status, path) for every file that differs between ``base`` and ``tree``; everything is added without a base."""
    if base is None:
        return [("A", p) for p in git(repo, "ls-tree", "-r", "--name-only", tree).splitlines() if p]
    out = git(repo, "diff", "--name-status", "--no-renames", base, tree)
    return [(line.split("\t", 1)[0][0], line.split("\t", 1)[1]) for line in out.splitlines() if "\t" in line]


def blob(repo: Path, rev: str | None, path: str) -> str:
    if rev is None:
        return ""
    done = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True, text=True, errors="replace")
    return done.stdout if done.returncode == 0 else ""


# ------------------------------------------------------------------------------------------ the CI workflow steps


@dataclass
class Step:
    workflow: str
    job: str
    name: str
    run: str
    env: dict[str, str] = field(default_factory=dict)
    ci_os: set[str] = field(default_factory=set)  # the runner OS families CI runs this job on


def runner_os() -> str:
    return {"darwin": "macOS", "win32": "Windows"}.get(sys.platform, "Linux")


def os_family(label: object) -> str | None:
    text = str(label).lower()
    for prefix, family in (("ubuntu", "Linux"), ("linux", "Linux"), ("windows", "Windows"), ("macos", "macOS")):
        if text.startswith(prefix):
            return family
    return None


def applies_here(condition: object) -> bool:
    """A step's ``if:`` for this machine. Only runner.os comparisons are understood; any other condition is kept,
    so a step is never dropped from the gate because its condition could not be read."""
    if condition is None or condition is True:
        return True
    text = str(condition).strip()
    text = text[3:-2].strip() if text.startswith("${{") and text.endswith("}}") else text
    match = re.fullmatch(r"runner\.os\s*(==|!=)\s*'(\w+)'", text)
    if not match:
        return True
    same = runner_os() == match.group(2)
    return same if match.group(1) == "==" else not same


def ci_steps(tree_dir: Path) -> tuple[list[Step], list[str]]:
    """The ``uv`` steps of every workflow that runs on push or pull_request, in order, and the steps left out (with why).

    Only ``uv`` commands are taken: they are the project's own build and test commands. The rest of a workflow
    (checking out, installing system packages, deploying) provisions a runner and is not something to run here.
    """
    reader = (
        "import json,sys,yaml\n"
        "out=[]\n"
        "for p in sys.argv[1:]:\n"
        "    d=yaml.safe_load(open(p,encoding='utf-8')) or {}\n"
        "    on=d.get('on', d.get(True, {}))\n"
        "    out.append({'path':p,'on':on if isinstance(on,(dict,list)) else [on],'env':d.get('env') or {},'jobs':d.get('jobs') or {}})\n"
        "print(json.dumps(out, default=str))\n"
    )
    paths = sorted(str(p) for p in (tree_dir / ".github" / "workflows").glob("*.y*ml"))
    if not paths:
        return [], ["no .github/workflows in this tree"]
    done = subprocess.run(["uv", "run", "--no-project", "--quiet", "--with", "pyyaml", "python", "-c", reader, *paths],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused(f"the gate could not read the CI workflows:\n{done.stderr[-2000:]}")
    steps, skipped = [], []
    for workflow in json.loads(done.stdout):
        triggers = workflow["on"] if isinstance(workflow["on"], list) else list(workflow["on"])
        name = Path(workflow["path"]).name
        if not {"push", "pull_request"} & {str(t) for t in triggers}:
            continue
        for job_id, job in workflow["jobs"].items():
            env = {**workflow["env"], **(job.get("env") or {})}
            runs_on = job.get("runs-on")
            labels = runs_on if isinstance(runs_on, list) else [runs_on]
            if any("matrix.os" in str(label) for label in labels):
                labels = ((job.get("strategy") or {}).get("matrix") or {}).get("os") or []
            ci_os = {family for family in map(os_family, labels) if family}
            for index, step in enumerate(job.get("steps") or []):
                run = step.get("run")
                label = step.get("name") or run or step.get("uses") or f"step {index + 1}"
                if not run:
                    continue
                if not applies_here(step.get("if")):
                    skipped.append(f"{name}/{job_id}: {label} (if: {step.get('if')})")
                    continue
                commands = [line.strip() for line in str(run).splitlines() if line.strip() and not line.strip().startswith("#")]
                if not commands or not all(c.split()[0] == "uv" for c in commands):
                    skipped.append(f"{name}/{job_id}: {label} (not a uv command)")
                    continue
                if "${{" in run:
                    skipped.append(f"{name}/{job_id}: {label} (uses a workflow expression)")
                    continue
                step_env = {**env, **(step.get("env") or {})}
                if any("${{" in str(v) for v in step_env.values()):
                    skipped.append(f"{name}/{job_id}: {label} (its env uses a workflow expression)")
                    continue
                steps.append(Step(name, job_id, str(label), str(run), {k: str(v) for k, v in step_env.items()}, ci_os))
    return steps, skipped


# ------------------------------------------------------------------------------------------------- the checks

HEADLINE = re.compile(r"^(FAILED|ERROR) |^=+ .*\b(passed|failed|error)|Fatal Python error|Windows fatal exception|^E\s+\w+(Error|Exception)\b")
# A pytest plugin the gate loads into the workflow's own pytest command (PYTEST_ADDOPTS adds it; it changes nothing
# about which tests run or how). It writes the node id of every failed test or collection to AGENT_GATE_REPORT when
# the session ends, so the gate knows exactly what failed whatever -r options the workflow passes. A crash writes
# nothing, and then nothing is excused.
REPORT_PLUGIN = """
import json, os
_failed = set()
def pytest_runtest_logreport(report):
    if report.failed:
        _failed.add(report.nodeid)
def pytest_collectreport(report):
    if report.failed:
        _failed.add(report.nodeid or "<collection>")
def pytest_sessionfinish(session, exitstatus):
    with open(os.environ["AGENT_GATE_REPORT"], "w", encoding="utf-8") as handle:
        json.dump(sorted(_failed), handle)
"""


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log: list[str], title: str) -> tuple[bool, str]:
    """Run ``command``; on failure log the lines that name what failed, then the end of the output."""
    started = time.monotonic()
    done = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    log.append(f"$ {title}  ({time.monotonic() - started:.0f} s, exit {done.returncode})")
    if done.returncode != 0:
        headlines = [line for line in done.stdout.splitlines() if HEADLINE.search(line)]
        if headlines:
            log.append("\n".join(headlines[:80]))
        log.append("--- end of output ---\n" + done.stdout[-OUTPUT_TAIL:])
    return done.returncode == 0, done.stdout


@contextmanager
def failure_report(env: dict[str, str]) -> Iterator[tuple[dict[str, str], Path]]:
    """``env`` with the report plugin loaded into any pytest it starts, and the file the plugin writes."""
    folder = Path(tempfile.mkdtemp(prefix="agent-gate-report-"))
    (folder / "agent_gate_report.py").write_text(REPORT_PLUGIN, encoding="utf-8")
    report = folder / "failed.json"
    path = os.pathsep.join(p for p in (str(folder), env.get("PYTHONPATH", "")) if p)
    addopts = (env.get("PYTEST_ADDOPTS", "") + " -p agent_gate_report").strip()
    try:
        yield {**env, "PYTHONPATH": path, "PYTEST_ADDOPTS": addopts, "AGENT_GATE_REPORT": str(report)}, report
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def pytest_failures(report: Path) -> set[str] | None:
    """The node ids the plugin recorded as failed, or None when it recorded nothing (pytest crashed or never ran)."""
    try:
        ids = set(json.loads(report.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    return ids or None


def failing_at_base_too(repo: Path, base: str, ids: set[str], env: dict[str, str], log: list[str]) -> set[str]:
    """Which of ``ids`` also fail on the base commit, run the same way in the same environment."""
    with checkout(repo, git(repo, "rev-parse", f"{base}^{{tree}}"), None) as base_dir, failure_report(env) as (base_env, report):
        run_logged(["uv", "run", "--no-sync", "pytest", "-p", "no:cacheprovider", "-q", *sorted(ids)],
                   base_dir, base_env, log, f"the same {len(ids)} test(s) on the base commit {base[:9]}")
        return ids & (pytest_failures(report) or set())


def weakening(repo: Path, base: str | None, tree: str, changes: list[tuple[str, str]]) -> list[str]:
    """What in this change could make a check easier to pass."""
    found = []
    for status, path in changes:
        if CHECK_DEFINITIONS.match(path):
            found.append(f"{path}: {'removed' if status == 'D' else 'changed'} (it defines what the checks are)")
        is_test = path.startswith("tests/") or Path(path).name.startswith("test_") or Path(path).name == "conftest.py"
        if not is_test or not path.endswith((".py", ".ipynb")):
            continue
        before, after = blob(repo, base, path), ("" if status == "D" else blob(repo, tree, path))
        if status == "D" and TEST_FUNCTION.search(before):
            found.append(f"{path}: test file removed ({len(TEST_FUNCTION.findall(before))} tests)")
            continue
        lost_tests = len(TEST_FUNCTION.findall(before)) - len(TEST_FUNCTION.findall(after))
        if lost_tests > 0:
            found.append(f"{path}: {lost_tests} fewer test function(s)")
        lost_asserts = len(ASSERTION.findall(before)) - len(ASSERTION.findall(after))
        if lost_asserts > 0:
            found.append(f"{path}: {lost_asserts} fewer assertion(s)")
        added_markers = len(WEAKENING_MARKERS.findall(after)) - len(WEAKENING_MARKERS.findall(before))
        if added_markers > 0:
            found.append(f"{path}: {added_markers} new skip/xfail/slow marker(s)")
    return found


def check_tree(repo: Path, tree: str, base: str | None) -> list[str]:
    """Run every check on ``tree``. Returns the log; raises Refused when a check fails and NeedsPerson when the
    checks pass but the change could weaken them.

    Tests must pass. The one allowance is for a machine whose OS the CI job never runs on (a Mac, for a job that
    runs on Ubuntu and Windows): a test that fails here and also fails on the base commit, with the same uv.lock,
    is reported and does not block, because the change did not cause it and CI, which this machine cannot stand in
    for, still decides it. A test the change breaks blocks the commit on every OS.
    """
    home = gate_home(repo)
    log: list[str] = []
    changes = changed_files(repo, base, tree)
    same_lock = base is not None and all(blob(repo, base, f) == blob(repo, tree, f) for f in ("uv.lock", "pyproject.toml"))
    failed, steps, skipped = None, [], []
    with (home / "lock").open("w") as handle:
        try:  # one gate at a time on this machine: two full test runs at once starve each other's servers
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        except ImportError:
            pass
        with checkout(repo, tree, base) as work:
            steps, skipped = ci_steps(work)
            if not steps:
                raise Refused("the CI workflows in this tree have no uv steps for the gate to run, so it cannot "
                              "check this commit like CI does:\n  " + "\n  ".join(skipped))
            env = dict(os.environ)
            for step in steps:
                # One environment per workflow job, kept between runs, synced by the workflow's own commands.
                key = hashlib.sha256(f"{step.workflow}/{step.job}".encode()).hexdigest()[:12]
                env = {**os.environ, **step.env, "CI": "true", "UV_PROJECT_ENVIRONMENT": str(home / f"venv-{key}")}
                env.pop("VIRTUAL_ENV", None)
                title = f"{step.workflow}/{step.job}: {step.name}"
                with failure_report(env) as (step_env, report):
                    ok, _ = run_logged(["bash", "-e", "-o", "pipefail", "-c", step.run], work, step_env, log, title)
                    ids = pytest_failures(report)
                if ok:
                    continue
                if ids:
                    log.append("failed:\n  " + "\n  ".join(sorted(ids)))
                elsewhere = step.ci_os and runner_os() not in step.ci_os
                if ids and elsewhere and same_lock:
                    old = failing_at_base_too(repo, base, ids, env, log)
                    if old == ids:
                        log.append(f"NOT BLOCKING: {len(ids)} test(s) fail on {runner_os()} at the base commit too, and CI runs this "
                                   f"job only on {', '.join(sorted(step.ci_os))}, where it decides them:\n  " + "\n  ".join(sorted(ids)))
                        continue
                    log.append("these fail here but pass on the base commit, so this change broke them:\n  " + "\n  ".join(sorted(ids - old)))
                failed = title
                break
            if failed is None and (work / "uv.lock").exists():
                ok, _ = run_logged(["uv", "lock", "--check"], work, {**os.environ, "UV_PROJECT_ENVIRONMENT": str(home / "venv-lock")}, log, "uv lock --check")
                if not ok:
                    failed = "uv.lock does not match pyproject.toml (run `uv lock` and stage uv.lock)"
            if failed is None and (work / "pyproject.toml").exists() and not (work / "uv.lock").exists():
                failed = "uv.lock is not in the commit, so CI would resolve dependencies afresh (run `uv lock` and stage it)"
            lint = [p for status, p in changes if status != "D" and p.endswith((".py", ".ipynb"))]
            if failed is None and lint:
                bin_dir = Path(env.get("UV_PROJECT_ENVIRONMENT", "")) / ("Scripts" if os.name == "nt" else "bin")
                locked = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
                ruff = [str(locked)] if locked.exists() else ["uvx", "ruff"]  # the lock's ruff, as CI would run it
                ok, _ = run_logged([*ruff, "check", "--no-fix", "--isolated", "--select", LINT_RULES, *lint], work, dict(os.environ), log,
                                   f"ruff check --select {LINT_RULES} (changed files)")
                if not ok:
                    failed = f"ruff {LINT_RULES} on the changed files"
    if skipped:
        log.append("CI steps not run here: " + "; ".join(skipped))
    if failed:
        raise Refused(f"check failed: {failed}\n\n" + "\n".join(log))
    (home / "passed" / tree).write_text(json.dumps({"at": time.time(), "steps": [s.name for s in steps]}))
    concerns = weakening(repo, base, tree, changes)
    if concerns:
        raise NeedsPerson("The commit passes every check, but it changes what the checks are or how much they test:\n  - "
                          + "\n  - ".join(concerns) + "\nApprove only if that is intended.\n\n" + "\n".join(log))
    return log


def passed(repo: Path, tree: str) -> bool:
    return (gate_home(repo) / "passed" / tree).exists()


# --------------------------------------------------------------------------------------- reading the tool call


@dataclass
class GitCall:
    cwd: Path
    sub: str
    args: list[str]


HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?\n)?[ \t]*\2[ \t]*(?=\n|$)", re.S)
SUBSTITUTION = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")


def segments(command: str) -> list[list[str]]:
    """The simple commands in a shell line, split at ; && || | and newlines, with ``bash -c``/``eval`` bodies and
    ``$(...)``/backtick substitutions opened. Heredoc bodies are data (a commit message), not commands."""
    command = HEREDOC.sub("\n", command)
    inner = [segment for m in SUBSTITUTION.finditer(command) for segment in segments(m.group(1) or m.group(2) or "")]
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()<>\n")
    lexer.whitespace = " \t\r"
    lexer.wordchars += "~-./=:@%+,{}[]^$*?!#"
    try:
        tokens = list(lexer)
    except ValueError as exc:  # unbalanced quotes: the shell would refuse it too
        raise Refused(f"the gate could not read this command ({exc}); write it as plain shell") from None
    out, current, target = [], [], False
    for token in tokens:
        if token and set(token) <= set(";&|()<>\n") and set(token) & set("<>"):
            if current and current[-1].isdigit():  # the 2 of 2>&1
                current.pop()
            target = True  # what follows is the file or descriptor, not an argument
            continue
        if target:
            target = False
            continue
        if token and set(token) <= set(";&|()\n"):
            if current:
                out.append(current)
            current = []
        else:
            current.append(token)
    if current:
        out.append(current)
    opened = []
    for words in out:
        while words and (re.fullmatch(r"\w+=.*", words[0]) or words[0] in {"env", "exec", "command", "time", "nohup", "sudo", "xargs"}):
            words = words[1:]
        if words and Path(words[0]).name in SHELLS and "-c" in words[1:]:
            body = words[words.index("-c") + 1:]
            opened.extend(segments(body[0]) if body else [])
        elif words and words[0] == "eval":
            opened.extend(segments(" ".join(words[1:])))
        elif words:
            opened.append(words)
    return opened + inner


def git_calls(command: str, cwd: Path) -> list[GitCall]:
    calls = []
    for words in segments(command):
        if words[0] == "cd" and len(words) > 1:
            cwd = (cwd / os.path.expanduser(words[1])).resolve()
            continue
        if words[0] == "gh":
            calls.append(GitCall(cwd, "gh " + " ".join(words[1:3]), words[3:]))
            continue
        if Path(words[0]).name != "git":
            continue
        where, i = cwd, 1
        while i < len(words) and words[i].startswith("-"):
            option = words[i].split("=", 1)[0]
            if option in GIT_GLOBAL_OPTIONS_WITH_VALUE and "=" not in words[i]:
                if option == "-C" and i + 1 < len(words):
                    where = (where / os.path.expanduser(words[i + 1])).resolve()
                if option == "-c" and i + 1 < len(words) and words[i + 1].lower().startswith("core.hookspath"):
                    raise Refused("setting core.hooksPath on the command line is a way around commit checks")
                i += 2
            else:
                i += 1
        if i >= len(words):
            continue
        sub, args = words[i], words[i + 1:]
        alias = subprocess.run(["git", "-C", str(where), "config", "--get", f"alias.{sub}"], capture_output=True, text=True).stdout.strip()
        if alias:
            if alias.startswith("!"):
                calls.extend(git_calls(alias[1:] + " " + " ".join(shlex.quote(a) for a in args), where))
                continue
            expanded = shlex.split(alias)
            sub, args = expanded[0], expanded[1:] + args
        calls.append(GitCall(where, sub, args))
    return calls


# The commit options that take a value, so what follows them is not a pathspec.
COMMIT_VALUE_OPTIONS = {"-m", "--message", "-F", "--file", "-C", "--reuse-message", "-c", "--reedit-message", "--author",
                        "--date", "--fixup", "--squash", "-t", "--template", "--cleanup", "--trailer", "-u", "--untracked-files",
                        "-S", "--gpg-sign", "--pathspec-from-file"}


def review(call: GitCall, project: Path) -> str | None:
    """What to check for one git/gh call: "index" (the staged tree), "push", "pr-merge", or None (nothing to check).
    Raises Refused for a call that would get around the review."""
    root = repo_root(call.cwd)
    if root is None or common_dir(root) != common_dir(project):
        return None  # another repository: its own checks govern it
    sub, args = call.sub, call.args
    flags = {a.split("=", 1)[0] for a in args if a.startswith("-")}
    if sub in {"commit", "merge", "cherry-pick", "revert"} and any(SKIP_CI.search(a) for a in args):
        raise Refused("the commit message asks GitHub to skip CI; leave that out so CI checks the commit too")
    if sub == "commit":
        if "--no-verify" in flags or "-n" in flags or any(re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*", a) and not a.startswith("--") for a in args if a not in COMMIT_VALUE_OPTIONS):
            raise Refused("`git commit --no-verify`/`-n` skips commit checks; commit without it")
        if flags & {"-a", "--all", "-i", "--include", "-o", "--only", "--interactive", "-p", "--patch", "--pathspec-from-file"} \
                or any(re.fullmatch(r"-[a-zA-Z]*a[a-zA-Z]*", a) for a in args if not a.startswith("--") and a not in COMMIT_VALUE_OPTIONS):
            raise Refused("this commit would take files that are not staged, which the gate checks; `git add` them, then `git commit`")
        positional, skip = [], False
        for a in args:
            if skip:
                skip = False
            elif a == "--":
                positional.append(a)
            elif a.split("=", 1)[0] in COMMIT_VALUE_OPTIONS and "=" not in a and not re.fullmatch(r"-[mFCct][^-].*", a):
                skip = True
            elif not a.startswith("-"):
                positional.append(a)
        if positional:
            raise Refused("committing named paths bypasses the staged tree the gate checks; `git add` them, then plain `git commit`")
        return "index"
    if sub in {"merge", "cherry-pick", "revert"}:
        if flags & {"--abort", "--quit", "--skip"}:
            return None
        if "--continue" in flags:
            return "index"
        if sub == "merge" and "--ff-only" in flags:
            return None  # no new commit; the push check covers the tip
        if flags & {"--no-commit"} or (sub != "merge" and "-n" in flags):
            if sub == "merge" and "--no-ff" not in flags:
                raise Refused("use `git merge --no-commit --no-ff <branch>` so the merge stops before committing, then `git commit` (which the gate checks)")
            return None
        raise Refused(f"`git {sub}` commits by itself before the gate can check the result; run `git {sub} --no-commit"
                      f"{' --no-ff' if sub == 'merge' else ''} ...`, then `git commit`")
    if sub == "pull":
        if "--ff-only" in flags:
            return None
        raise Refused("`git pull` can merge or rebase without the gate; use `git pull --ff-only`, or `git fetch` then `git merge --no-commit --no-ff`")
    if sub in {"rebase", "am"}:
        if flags & {"--abort", "--quit"}:
            return None
        raise Refused(f"`git {sub}` writes commits the gate never sees; merge with `git merge --no-commit --no-ff` and commit instead")
    if sub in {"commit-tree", "filter-branch", "filter-repo", "replace"}:
        raise Refused(f"`git {sub}` makes commits outside the review; use `git commit`")
    if sub == "push":
        return "push"
    if sub == "gh pr merge":
        return "pr-merge"
    return None


def pushed_tips(call: GitCall) -> list[str]:
    """The commits a push would put on the remote (deletions excluded)."""
    args = [a for a in call.args if not a.startswith("-")]
    if {"--delete", "-d"} & set(call.args):
        return []
    root = repo_root(call.cwd)
    if "--all" in call.args or "--mirror" in call.args:
        return git(root, "for-each-ref", "--format=%(objectname)", "refs/heads").split()
    refspecs = args[1:] if args else []
    if not refspecs:
        return [git(root, "rev-parse", "HEAD")]
    tips = []
    for spec in refspecs:
        source = spec.lstrip("+").split(":", 1)[0]
        if source:
            tips.append(git(root, "rev-parse", f"{source}^{{commit}}"))
    return tips


def check_push(call: GitCall) -> list[str]:
    root = repo_root(call.cwd)
    log = []
    tips = pushed_tips(call)
    if tips:
        messages = git(root, "log", "--format=%H %B%x00", *tips, "--not", "--remotes")
        skipping = [m.strip().split(" ", 1)[0][:9] for m in messages.split("\0") if SKIP_CI.search(m)]
        if skipping:
            raise Refused(f"commit(s) {', '.join(skipping)} ask GitHub to skip CI in their message; reword them before pushing")
    for tip in tips:
        tree = git(root, "rev-parse", f"{tip}^{{tree}}")
        if passed(root, tree):
            log.append(f"{tip[:9]}: its tree passed the gate")
            continue
        parent = git(root, "rev-parse", f"{tip}^", check=False) or None
        log += check_tree(root, tree, parent)
    return log


def check_pr_merge(call: GitCall) -> None:
    selector = [a for a in call.args if not a.startswith("-")][:1]
    done = subprocess.run(["gh", "pr", "view", *selector, "--json", "number,statusCheckRollup"], cwd=call.cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused(f"could not read the pull request's checks: {done.stderr.strip()}")
    pr = json.loads(done.stdout)
    checks = pr.get("statusCheckRollup") or []
    if not checks:
        raise Refused(f"pull request #{pr.get('number')} has no checks yet; wait for CI before merging")
    bad = []
    for c in checks:
        result = (c.get("conclusion") or c.get("state") or "").upper()
        if result not in {"SUCCESS", "NEUTRAL", "SKIPPED"}:
            bad.append(f"{c.get('name') or c.get('context')}: {result or c.get('status')}")
    if bad:
        raise Refused(f"pull request #{pr.get('number')} has checks that did not pass:\n  " + "\n  ".join(bad))


def commands_in(tool_input: dict) -> list[str]:
    """Shell text a tool will run: the Bash command, or the command-like fields of a terminal or process tool."""
    out = []
    for key in ("command", "cmd", "input", "script", "args"):
        value = tool_input.get(key)
        if isinstance(value, list):
            value = " ".join(shlex.quote(str(v)) for v in value)
        if isinstance(value, str) and value.strip():
            out.append(value)
    return out


def decide(decision: str, reason: str) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision, "permissionDecisionReason": reason}}))


def gate_file_edited(payload: dict, project: Path) -> str | None:
    """The gate file a file-editing tool call would change, if any."""
    path = (payload.get("tool_input") or {}).get("file_path") or (payload.get("tool_input") or {}).get("notebook_path")
    if not path:
        return None
    target = Path(path).expanduser()
    target = (Path(payload.get("cwd") or os.getcwd()) / target).resolve() if not target.is_absolute() else target.resolve()
    root = repo_root(target.parent if target.parent.exists() else project)
    for name in GATE_FILES:
        if root and target == (root / name).resolve():
            return name
    return None


def hook() -> int:
    payload = json.load(sys.stdin)
    if payload.get("tool_name") in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
        project = repo_root(Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd()))
        name = gate_file_edited(payload, project or Path.cwd())
        if name:
            decide("ask", f"Agent gate: {name} configures the review every agent commit must pass; approve only if you intend to change it")
        return 0
    texts = commands_in(payload.get("tool_input") or {})
    if not any(re.search(r"\b(git|gh)\b", t) for t in texts):
        return 0
    cwd = Path(payload.get("cwd") or os.getcwd())
    project = repo_root(Path(os.environ.get("CLAUDE_PROJECT_DIR") or cwd)) or cwd
    try:
        for text in texts:
            for call in git_calls(text, cwd):
                if call.sub in {"commit", "merge", "cherry-pick", "revert"} and SKIP_CI.search(text):
                    raise Refused("the commit message asks GitHub to skip CI; leave that out so CI checks the commit too")
                what = review(call, project)
                root = repo_root(call.cwd)
                if what == "index":
                    head = git(root, "rev-parse", "--verify", "-q", "HEAD", check=False) or None
                    check_tree(root, git(root, "write-tree"), head)
                elif what == "push":
                    check_push(call)
                elif what == "pr-merge":
                    check_pr_merge(call)
    except Refused as exc:
        decide("deny", f"Agent gate: {exc}")
    except NeedsPerson as exc:
        decide("ask", f"Agent gate: {exc}")
    except Exception as exc:  # a gate that breaks must stop the commit, not wave it through
        decide("deny", f"Agent gate could not run ({type(exc).__name__}: {exc}); fix the gate or ask the person to commit")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "check":
        root = repo_root(Path.cwd())
        if root is None:
            print("not in a git repository", file=sys.stderr)
            return 2
        if len(argv) > 2:
            tree = git(root, "rev-parse", f"{argv[2]}^{{tree}}")
            base = git(root, "rev-parse", f"{argv[2]}^", check=False) or None
        else:
            tree, base = git(root, "write-tree"), git(root, "rev-parse", "--verify", "-q", "HEAD", check=False) or None
        try:
            print("\n".join(check_tree(root, tree, base)))
            print(f"PASSED: tree {tree[:12]}")
            return 0
        except NeedsPerson as exc:
            print(str(exc))
            print(f"PASSED, with changes a person should approve: tree {tree[:12]}")
            return 0
        except Refused as exc:
            print(str(exc), file=sys.stderr)
            print(f"FAILED: tree {tree[:12]}", file=sys.stderr)
            return 1
    return hook()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
