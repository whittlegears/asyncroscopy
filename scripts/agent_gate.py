#!/usr/bin/env python3
"""The review an AI agent's work must pass before it becomes a commit, a push or a merge.

Claude Code runs this before every tool call (.claude/settings.json, PreToolUse). The hook runs the copy of this
file committed at HEAD, not the working-tree file, so changing the gate takes a commit, and a commit that changes the
gate goes to a person. A tool call that does not mention git or gh together with a word that makes or moves commits
(commit, push, merge, rebase, ...) passes straight through. One that does must be a single plain ``git ...`` or
``gh ...`` command in the Bash tool, optionally after ``cd <path> &&`` and before ``| head``/``| tail``-style output
filters. Anything else that mentions them (a chain that stages and then commits, a wrapper such as ``bash -c``,
``xargs``, ``timeout`` or an interpreter, a variable as the program, another tool) is refused with the plain form to
use instead, because shell text cannot be read reliably for what it will do.

What the plain commands must pass:

- ``git commit`` (and ``merge``/``cherry-pick``/``revert --continue``, which commit): the staged tree is checked out
  as a git worktree of its own (only what is staged is in it), and must pass

  1. the CI test workflow's own ``uv`` steps, read from .github/workflows in that tree and run in order, in a fresh
     environment synced the way the workflow syncs it, so what passes here is what CI runs and a change to the
     workflow changes the gate with it. On an OS that CI never runs the job on, a test that fails here and also
     fails on the base commit with the same uv.lock is reported and does not block (see ``check_tree``);
  2. ``uv lock --check``: the lock matches pyproject.toml, so CI installs what was tested;
  3. ruff's error-class rules (E9, F63, F7, F82: syntax errors, undefined names, broken comparisons) on every
     Python file and notebook the commit changes.

  When all of that passes, a change that could make a check easier goes to the person for approval ("ask"): fewer
  tests collected than at the base commit, tests or test files removed, fewer or trivially true assertions, new
  skip/xfail/slow markers, any conftest.py, the pytest configuration or pytest's own version, the workflows, this
  gate or its hook.
- ``git push``: every ref the push would update (as ``git push --dry-run --porcelain`` reports it) must point at a
  tree that passed, or pass now; no pushed commit may tell GitHub to skip CI.
- ``gh pr merge``: every check on the pull request must have finished and passed; ``--admin`` is refused.
- Refused: ``--no-verify``, ``-a``/pathspec commits, a merge or cherry-pick that commits by itself, ``git pull``
  that merges, rebase, am, and the plumbing that writes commits or refs (commit-tree, update-ref, fast-import,
  send-pack, subtree, filter-branch, replace), ``gh api`` calls that write, and ``[skip ci]`` in a message.
- Edits to .claude/settings*.json, and commands that mention them, ``disableAllHooks`` or the gate's state
  directory, go to the person.

This is a local check an agent's own shell can still get around (a script file it writes and runs is not read here).
The boundary is GitHub: branch protection that requires the Test checks.

Run the checks by hand (this is what the hook runs):

    python3 scripts/agent_gate.py check          # the staged tree
    python3 scripts/agent_gate.py check <rev>    # a commit's tree
"""

from __future__ import annotations

import functools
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

# Every check must end before the hook's own timeout (3600 s in .claude/settings.json), so a check that runs long is
# refused here instead of the hook timing out, which Claude Code does not treat as a refusal.
DEADLINE_S = 3300
# ruff's error-class rules: the set flake8 and GitHub's Python CI template treat as "the build is broken".
LINT_RULES = "E9,F63,F7,F82"
OUTPUT_TAIL = 6000  # characters of a failing step's output given back to the agent

# Words that, with git or gh in the same tool call, mean it may make, move or merge commits.
GATED_WORDS = re.compile(r"\b(commit|push|merge|rebase|cherry-pick|revert|am|pull|send-pack|subtree|update-ref|fast-import|"
                         r"commit-tree|filter-branch|filter-repo|replace)\b")
GH_GATED = re.compile(r"\bgh\b.*\b(merge|api|sync|alias)\b", re.S)  # gh's own ways to merge or write
MENTIONS_GIT = re.compile(r"\b(git|gh)\b")
GIT_WORD_AFTER = re.compile(r"\bgit\b((?:\s+-[cC]\s+\S+|\s+--?[\w-]+(?:=\S+)?)*)\s+([\w.-]+)")
REFUSED_SUBCOMMANDS = {"commit-tree", "update-ref", "fast-import", "send-pack", "subtree", "filter-branch", "filter-repo", "replace"}
# What a git or gh command may be piped into: they print, they do not run anything.
OUTPUT_FILTERS = {"head", "tail", "grep", "cat", "wc", "sort", "uniq", "cut", "tr"}
# GitHub does not run any workflow for a push whose commit message says one of these.
SKIP_CI = re.compile(r"\[(skip ci|ci skip|no ci|skip actions|actions skip)\]|skip-checks:\s*true", re.I)
# Mentioning one of these in a command or editing one changes or switches off the gate, so a person approves it.
GATE_CONTROLS = re.compile(r"\.claude[/\\]settings(\.local)?\.json|disableAllHooks|[/\\]agent-gate(?=[/\\\s'\"]|$)")  # the state dir, <git dir>/agent-gate
READ_ONLY_TOOLS = {"Read", "Grep", "Glob", "LS"}
COMMAND_KEYS = {"command", "cmd", "input", "script", "args", "argv", "code", "shell", "commands"}
PATH_KEYS = {"file_path", "path", "notebook_path", "destination", "target", "paths", "source"}

# Changes that could make a check easier to pass.
WEAKENING_MARKERS = re.compile(
    r"\bmark\.(skip|skipif|xfail|slow)\b|\.(skip|xfail|importorskip)\(|SkipTest|unittest\.skip|@skip\b|--deselect|"
    r"-k\s+['\"]?not\b|continue-on-error|collect_ignore|pytest_collection_modifyitems|pytest_ignore_collect"
)
TEST_FUNCTION = re.compile(r"^\s*(async\s+)?def\s+test_\w*\s*\(", re.M)
ASSERTION = re.compile(r"^\s*(assert\b|self\.assert\w*\(|pytest\.raises\(|pytest\.approx\()", re.M)
TRIVIAL_ASSERTION = re.compile(r"^\s*assert\s+(True|1|not\s+False|\(\s*\)|[\"'][^\"']+[\"'])\s*(\bor\b|,|#|$)|^\s*assert\b.*\bor\s+(True|1)\b", re.M)
CHECK_DEFINITIONS = re.compile(r"^(\.github/workflows/.*|pytest\.ini|setup\.cfg|tox\.ini|\.claude/settings\.json|scripts/agent_gate\.py|"
                               r"\.pre-commit-config\.yaml|(.*/)?conftest\.py)$")


class Refused(Exception):
    """The tool call must not run; the message says why and what to do instead."""


class NeedsPerson(Exception):
    """The checks passed but the change could weaken them, or it touches the gate; a person decides."""


# --------------------------------------------------------------------------------------------------------- git


def git(repo: Path, *args: str, check: bool = True, env: dict[str, str] | None = None) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def repo_root(path: Path) -> Path | None:
    done = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return Path(done.stdout.strip()) if done.returncode == 0 else None


def common_dir(repo: Path) -> Path:
    return Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"))


def remote_urls(repo: Path) -> set[str]:
    """The repository's remotes, as host/owner/name, so two clones of one GitHub repository compare equal."""
    urls = set()
    for line in git(repo, "remote", "-v", check=False).splitlines():
        parts = line.split()
        if len(parts) >= 2:
            url = re.sub(r"^[a-z][a-z0-9+.-]*://", "", parts[1], flags=re.I)  # https://, ssh://
            url = re.sub(r"^[^@/]+@", "", url)  # git@
            url = re.sub(r"^([^/:]+):(?!\d+/)", r"\1/", url)  # host:owner/name -> host/owner/name
            urls.add(re.sub(r"\.git/?$", "", url).rstrip("/").lower())
    return urls


def same_project(root: Path, project: Path) -> bool:
    """Whether ``root`` is this project: the same repository, or another clone of the same remote."""
    return common_dir(root) == common_dir(project) or bool(remote_urls(root) & remote_urls(project))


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
    commit = git(repo, "commit-tree", tree, "-m", "agent gate", *(["-p", parent] if parent else []), env={**os.environ, **ident})
    path = Path(tempfile.mkdtemp(prefix="gate-checkout-")) / "tree"
    git(repo, "worktree", "add", "--detach", "--force", str(path), commit)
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


# ------------------------------------------------------------------------------- git's own option declarations


OPTION_LINE = re.compile(r"^\s{2,}(?:-(?P<short>[A-Za-z0-9]),?\s*)?(?:--(?P<no>\[no-\])?(?P<long>[A-Za-z0-9][\w-]*))?(?P<rest>.*)$")


@functools.lru_cache(maxsize=None)
def git_options(sub: str) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """What ``git <sub> -h`` declares: {long name: kind} and {short letter: (long name, kind)}, where kind is "flag",
    "value" (takes the next word or ``=value``) or "optional" (only an attached value). Read from git itself, so it
    matches the installed git exactly."""
    done = subprocess.run(["git", sub, "-h"], capture_output=True, text=True)
    longs: dict[str, str] = {}
    shorts: dict[str, tuple[str, str]] = {}
    # Options git leaves out of -h (--allow-empty, ...): "name=" takes a value, a bare name is a flag.
    helper = subprocess.run(["git", sub, "--git-completion-helper-all"], capture_output=True, text=True).stdout.split()
    for word in helper:
        if word.startswith("--") and len(word) > 2:
            longs[word[2:].rstrip("=")] = "value" if word.endswith("=") else "flag"
    for line in (done.stdout + done.stderr).splitlines():
        match = OPTION_LINE.match(line)
        if not match or not (match.group("short") or match.group("long")) or not line.lstrip().startswith("-"):
            continue
        rest = match.group("rest")
        kind = "optional" if rest.startswith("[=") or rest.startswith("[<") else "value" if re.match(r"^[ =]\S", rest) else "flag"
        name = match.group("long") or match.group("short")
        if match.group("long"):
            longs[name] = kind
            if match.group("no"):
                longs[f"no-{name}"] = "flag"
        if match.group("short"):
            shorts[match.group("short")] = (name, kind)
    return longs, shorts


@dataclass
class Parsed:
    options: dict[str, str | None] = field(default_factory=dict)  # long (or short) name -> value
    positionals: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def parse_options(sub: str, args: list[str]) -> Parsed:
    """``args`` read the way git reads them for ``sub``: bundled short flags, attached values, abbreviated long
    options. An option git does not declare is listed as unknown."""
    longs, shorts = git_options(sub)
    out = Parsed()
    i = 0
    while i < len(args):
        word = args[i]
        i += 1
        if word == "--":
            out.positionals += args[i:]
            break
        if word.startswith("--"):
            name, _, value = word[2:].partition("=")
            matches = [n for n in longs if n == name] or [n for n in longs if n.startswith(name)]
            if len(matches) != 1:
                out.unknown.append(word)
                continue
            name, kind = matches[0], longs[matches[0]]
            if "=" in word:
                out.options[name] = value
            elif kind == "value" and i < len(args):
                out.options[name] = args[i]
                i += 1
            else:
                out.options[name] = None
        elif word.startswith("-") and word != "-":
            letters = word[1:]
            for k, letter in enumerate(letters):
                if letter not in shorts:
                    out.unknown.append(f"-{letter}")
                    break
                name, kind = shorts[letter]
                attached = letters[k + 1:]
                if kind == "value":
                    if attached:
                        out.options[name] = attached
                    elif i < len(args):
                        out.options[name] = args[i]
                        i += 1
                    else:
                        out.options[name] = None
                    break
                if kind == "optional":
                    out.options[name] = attached or None
                    break
                out.options[name] = None
        else:
            out.positionals.append(word)
    return out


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


WORKFLOW_READER = (
    "import json,sys,yaml\n"
    "out=[]\n"
    "for p in sys.argv[1:]:\n"
    "    d=yaml.safe_load(open(p,encoding='utf-8')) or {}\n"
    "    on=d.get('on', d.get(True, {}))\n"
    "    out.append({'path':p,'on':on if isinstance(on,(dict,list)) else [on],'env':d.get('env') or {},'jobs':d.get('jobs') or {}})\n"
    "print(json.dumps(out, default=str))\n"
)


def ci_steps(tree_dir: Path) -> tuple[list[Step], list[str]]:
    """The ``uv`` steps of every workflow that runs on push or pull_request, in order, and the steps left out (with why).

    Only ``uv`` commands are taken: they are the project's own build and test commands. The rest of a workflow
    (checking out, installing system packages, deploying) provisions a runner and is not something to run here.
    The YAML is read by an isolated interpreter in an empty directory, so no file in the checkout can stand in for
    the parser.
    """
    paths = sorted(str(p) for p in (tree_dir / ".github" / "workflows").glob("*.y*ml"))
    if not paths:
        return [], ["no .github/workflows in this tree"]
    with tempfile.TemporaryDirectory(prefix="gate-yaml-") as empty:
        done = subprocess.run(["uv", "run", "--no-project", "--isolated", "--quiet", "--with", "pyyaml", "python", "-I", "-c", WORKFLOW_READER, *paths],
                              capture_output=True, text=True, cwd=empty, env=clean_env())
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
                commands = command_lines(str(run))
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


def command_lines(run: str) -> list[str]:
    return [line.strip() for line in run.splitlines() if line.strip() and not line.strip().startswith("#")]


# ------------------------------------------------------------------------------------------------- the checks


def clean_env() -> dict[str, str]:
    """This process's environment without the variables that change how Python, pytest or uv behave."""
    drop = ("PYTEST", "PYTHON", "UV_", "VIRTUAL_ENV", "CONDA", "PIP_")
    return {k: v for k, v in os.environ.items() if not k.startswith(drop) or k == "UV_CACHE_DIR"}


class Deadline:
    def __init__(self, seconds: float) -> None:
        self.end = time.monotonic() + seconds

    def left(self) -> float:
        left = self.end - time.monotonic()
        if left <= 0:
            raise Refused(f"the checks did not finish within {DEADLINE_S} s; find what is slow or hanging and try again")
        return left


HEADLINE = re.compile(r"^(FAILED|ERROR) |^=+ .*\b(passed|failed|error)|Fatal Python error|Windows fatal exception|^E\s+\w+(Error|Exception)\b")
SUMMARY = re.compile(r"^=*\s*((?:\d+ [a-z]+(?:, )?)+) in [\d.]+s\b", re.M)  # "3 failed, 9 passed in 1.2s", with or without ===
# A pytest plugin the gate loads into the workflow's own pytest command. It changes nothing about which tests run or
# how; at the end it writes what failed and how many tests were selected, so the gate does not depend on the -r options
# the workflow passes.
REPORT_PLUGIN = """
import json, os
_failed = set()
_collected = [None]
_items = []
def pytest_collection_finish(session):
    _collected[0] = len(session.items)
    _items.extend(item.nodeid for item in session.items)
def pytest_runtest_logreport(report):
    if report.failed:
        _failed.add(report.nodeid)
def pytest_collectreport(report):
    if report.failed:
        _failed.add(report.nodeid or "<collection>")
def pytest_sessionfinish(session, exitstatus):
    with open(os.environ["AGENT_GATE_REPORT"], "w", encoding="utf-8") as handle:
        json.dump({"failed": sorted(_failed), "collected": _collected[0], "items": _items, "exitstatus": int(exitstatus)}, handle)
"""


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log: list[str], title: str, deadline: Deadline) -> tuple[int, str]:
    """Run ``command``; on failure log the lines that name what failed, then the end of the output."""
    started = time.monotonic()
    try:
        done = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                              timeout=deadline.left())
    except subprocess.TimeoutExpired:
        raise Refused(f"{title} did not finish within the gate's {DEADLINE_S} s") from None
    log.append(f"$ {title}  ({time.monotonic() - started:.0f} s, exit {done.returncode})")
    if done.returncode != 0:
        headlines = [line for line in done.stdout.splitlines() if HEADLINE.search(line)]
        if headlines:
            log.append("\n".join(headlines[:80]))
        log.append("--- end of output ---\n" + done.stdout[-OUTPUT_TAIL:])
    return done.returncode, done.stdout


@contextmanager
def with_report(env: dict[str, str]) -> Iterator[tuple[dict[str, str], Path]]:
    """``env`` with the report plugin loaded into any pytest it starts (alongside whatever PYTHONPATH and
    PYTEST_ADDOPTS the workflow itself sets), and the file the plugin writes."""
    folder = Path(tempfile.mkdtemp(prefix="gate-report-"))
    (folder / "agent_gate_report.py").write_text(REPORT_PLUGIN, encoding="utf-8")
    report = folder / "report.json"
    path = os.pathsep.join(p for p in (str(folder), env.get("PYTHONPATH", "")) if p)
    addopts = " ".join(p for p in (env.get("PYTEST_ADDOPTS", ""), "-p agent_gate_report") if p)
    try:
        yield {**env, "PYTHONPATH": path, "PYTEST_ADDOPTS": addopts, "AGENT_GATE_REPORT": str(report)}, report
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def read_report(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def summary_failures(output: str) -> int | None:
    """How many tests pytest's own last summary line says failed or errored."""
    lines = SUMMARY.findall(output)
    if not lines:
        return None
    return sum(int(n) for n, _ in re.findall(r"(\d+) (failed|errors?)\b", lines[-1]))


def pytest_failures(report: Path) -> set[str] | None:
    """The node ids the plugin recorded as failed, or None when it recorded nothing (pytest crashed or never ran)."""
    data = read_report(report)
    ids = set((data or {}).get("failed") or [])
    return ids or None


def collected_tests(command: str, cwd: Path, env: dict[str, str], log: list[str], title: str, deadline: Deadline) -> int | None:
    """How many tests ``command`` (a pytest command line) selects, without running them."""
    with with_report(env) as (report_env, report):
        run_logged(["bash", "-e", "-o", "pipefail", "-c", f"{command} --collect-only -q"], cwd, report_env, log, title, deadline)
        return (read_report(report) or {}).get("collected")


def weakening(repo: Path, base: str | None, tree: str, changes: list[tuple[str, str]]) -> list[str]:
    """What in this change could make a check easier to pass."""
    found = []
    for status, path in changes:
        if CHECK_DEFINITIONS.match(path):
            found.append(f"{path}: {'removed' if status == 'D' else 'changed'} (it defines what the checks are)")
        if path == "pyproject.toml" and pytest_config(blob(repo, base, path)) != pytest_config(blob(repo, tree, path)):
            found.append("pyproject.toml: the pytest configuration changed")
        if path == "uv.lock" and test_tools(blob(repo, base, path)) != test_tools(blob(repo, tree, path)):
            found.append(f"uv.lock: pytest or a pytest plugin changed version ({test_tools(blob(repo, base, path))} -> {test_tools(blob(repo, tree, path))})")
        name = Path(path).name
        is_test = path.startswith("tests/") or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
        if not is_test or not path.endswith((".py", ".ipynb")):
            continue
        before, after = blob(repo, base, path), ("" if status == "D" else blob(repo, tree, path))
        if status == "D" and (TEST_FUNCTION.search(before) or ASSERTION.search(before)):
            found.append(f"{path}: test file removed ({len(TEST_FUNCTION.findall(before))} tests)")
            continue
        for label, pattern in (("test function(s)", TEST_FUNCTION), ("assertion(s)", ASSERTION)):
            lost = len(pattern.findall(before)) - len(pattern.findall(after))
            if lost > 0:
                found.append(f"{path}: {lost} fewer {label}")
        for label, pattern in (("skip/xfail/slow marker(s) or collection hook(s)", WEAKENING_MARKERS), ("trivially true assertion(s)", TRIVIAL_ASSERTION)):
            added = len(pattern.findall(after)) - len(pattern.findall(before))
            if added > 0:
                found.append(f"{path}: {added} new {label}")
    return found


def pytest_config(pyproject: str) -> str:
    match = re.search(r"^\[tool\.pytest[^\]]*\]\n(.*?)(?=^\[|\Z)", pyproject, re.M | re.S)
    return match.group(0) if match else ""


def test_tools(lock: str) -> dict[str, str]:
    return dict(re.findall(r'^\[\[package\]\]\nname = "(pytest[\w-]*)"\nversion = "([^"]+)"', lock, re.M))


def record_key(repo: Path, tree: str, base: str | None) -> str:
    gate = git(repo, "rev-parse", f"{tree}:scripts/agent_gate.py", check=False) or "none"
    return hashlib.sha256(f"{tree} {base} {gate}".encode()).hexdigest()


def passed(repo: Path, tree: str, base: str | None) -> bool:
    """Whether this tree, on this base, passed with nothing for a person to approve. A convenience that saves rerunning
    the suite, not evidence: anything with the agent's shell could write the file, so CI stays the boundary."""
    return (gate_home(repo) / "passed" / record_key(repo, tree, base)).exists()


@contextmanager
def machine_lock(repo: Path, deadline: Deadline) -> Iterator[None]:
    """One check at a time on this machine: two full test runs at once starve each other's device servers."""
    with (gate_home(repo) / "lock").open("w") as handle:
        try:
            import fcntl
        except ImportError:
            yield
            return
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if deadline.left() < 600:
                    raise Refused("another agent's gate check has held this machine's gate for too long; try again later") from None
                time.sleep(2)
        yield


def check_tree(repo: Path, tree: str, base: str | None) -> list[str]:
    """Run every check on ``tree`` (as a child of ``base``). Returns the log; raises Refused when a check fails and
    NeedsPerson when the checks pass but the change could weaken them.

    Tests must pass. The one allowance is for a machine whose OS the CI job never runs on (a Mac, for a job that runs
    on Ubuntu and Windows): tests that fail here are let through only when all of these hold: the step is one pytest
    command that exited with pytest's "tests failed" status, pytest's own summary counts exactly the failures the
    report names, uv.lock and pyproject.toml are the base commit's, and every one of those tests fails on the base
    commit too. The change did not cause them, and CI, which this machine cannot stand in for, still decides them.
    """
    if passed(repo, tree, base):
        return [f"tree {tree[:12]} on {str(base)[:12]} already passed the gate"]
    deadline = Deadline(DEADLINE_S)
    log: list[str] = []
    changes = changed_files(repo, base, tree)
    same_lock = base is not None and all(blob(repo, base, f) == blob(repo, tree, f) for f in ("uv.lock", "pyproject.toml"))
    concerns: list[str] = []
    failed, steps, skipped = None, [], []
    with machine_lock(repo, deadline), checkout(repo, tree, base) as work:
        steps, skipped = ci_steps(work)
        if not steps:
            raise Refused("the CI workflows in this tree have no uv steps for the gate to run, so it cannot check this "
                          "commit like CI does:\n  " + "\n  ".join(skipped))
        venv = work.parent / "venv"  # fresh for every check, built from uv's cache, so nothing left in it carries over
        env = {**clean_env(), "CI": "true", "UV_PROJECT_ENVIRONMENT": str(venv)}
        for step in steps:
            step_env = {**env, **step.env}
            title = f"{step.workflow}/{step.job}: {step.name}"
            with with_report(step_env) as (report_env, report):
                code, output = run_logged(["bash", "-e", "-o", "pipefail", "-c", step.run], work, report_env, log, title, deadline)
                data = read_report(report)
            is_pytest = "pytest" in step.run and len(command_lines(step.run)) == 1
            if code == 0:
                if is_pytest and data and data.get("collected") is not None and base is not None:
                    with checkout(repo, git(repo, "rev-parse", f"{base}^{{tree}}"), None) as base_dir:
                        before = collected_tests(command_lines(step.run)[0], base_dir, step_env, log, f"count the base commit's tests ({base[:9]})", deadline)
                    if before is None:
                        concerns.append("the base commit's tests could not be counted, so a drop in the number of tests run cannot be ruled out")
                    elif data["collected"] < before:
                        concerns.append(f"{title}: {data['collected']} tests selected, {before} at the base commit")
                continue
            ids = set((data or {}).get("failed") or [])
            if ids:
                log.append("failed:\n  " + "\n  ".join(sorted(ids)))
            excusable = (is_pytest and code == 1 and ids and summary_failures(output) == len(ids) and same_lock
                         and step.ci_os and runner_os() not in step.ci_os)
            if excusable:
                with checkout(repo, git(repo, "rev-parse", f"{base}^{{tree}}"), None) as base_dir:
                    # Only tests that exist at the base commit can have failed there; a new test that fails is new.
                    files = sorted({i.split("::", 1)[0] for i in ids if (base_dir / i.split("::", 1)[0]).is_file()})
                    with with_report(step_env) as (base_env, base_report):
                        if files:
                            run_logged(["uv", "run", "--no-sync", "pytest", "-p", "no:cacheprovider", "-q", "--collect-only", *files],
                                       base_dir, base_env, log, f"find the failing tests on the base commit {base[:9]}", deadline)
                        existing = ids & set((read_report(base_report) or {}).get("items") or [])
                    old = set()
                    if existing:
                        with with_report(step_env) as (base_env, base_report):
                            run_logged(["uv", "run", "--no-sync", "pytest", "-p", "no:cacheprovider", "-q", *sorted(existing)],
                                       base_dir, base_env, log, f"the same {len(existing)} test(s) on the base commit {base[:9]}", deadline)
                            old = existing & (pytest_failures(base_report) or set())
                if old == ids:
                    log.append(f"NOT BLOCKING: {len(ids)} test(s) fail on {runner_os()} at the base commit too, and CI runs this job only on "
                               f"{', '.join(sorted(step.ci_os))}, where it decides them:\n  " + "\n  ".join(sorted(ids)))
                    continue
                log.append("these fail here but pass on the base commit, so this change broke them:\n  " + "\n  ".join(sorted(ids - old)))
            failed = title
            break
        if failed is None and (work / "uv.lock").exists():
            code, _ = run_logged(["uv", "lock", "--check"], work, env, log, "uv lock --check", deadline)
            if code != 0:
                failed = "uv.lock does not match pyproject.toml (run `uv lock` and stage uv.lock)"
        if failed is None and (work / "pyproject.toml").exists() and not (work / "uv.lock").exists():
            failed = "uv.lock is not in the commit, so CI would resolve dependencies afresh (run `uv lock` and stage it)"
        lint = [p for status, p in changes if status != "D" and p.endswith((".py", ".ipynb"))]
        if failed is None and lint:
            locked = venv / ("Scripts/ruff.exe" if os.name == "nt" else "bin/ruff")
            ruff = [str(locked)] if locked.exists() else ["uvx", "ruff"]  # the lock's ruff, as CI would run it
            code, _ = run_logged([*ruff, "check", "--no-fix", "--isolated", "--select", LINT_RULES, *lint], work, env, log,
                                 f"ruff check --select {LINT_RULES} (changed files)", deadline)
            if code != 0:
                failed = f"ruff {LINT_RULES} on the changed files"
    if skipped:
        log.append("CI steps not run here: " + "; ".join(skipped))
    if failed:
        raise Refused(f"check failed: {failed}\n\n" + "\n".join(log))
    concerns += weakening(repo, base, tree, changes)
    if concerns:
        raise NeedsPerson("The commit passes every check, but it changes what the checks are or how much they test:\n  - "
                          + "\n  - ".join(concerns) + "\nApprove only if that is intended.\n\n" + "\n".join(log))
    (gate_home(repo) / "passed" / record_key(repo, tree, base)).write_text(json.dumps({"tree": tree, "base": base, "at": time.time()}))
    return log


# --------------------------------------------------------------------------------------- reading the tool call


HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?\n)?[ \t]*\2[ \t]*(?=\n|$)", re.S)


def substitutions(text: str) -> list[str]:
    """The bodies of ``$(...)`` and backtick substitutions the shell would run: not inside single quotes."""
    bodies, i, quote = [], 0, None
    while i < len(text):
        c = text[i]
        if quote == "'":
            quote = None if c == "'" else quote
        elif c == "\\":
            i += 1
        elif c == "'" and quote is None:
            quote = "'"
        elif c == '"':
            quote = None if quote == '"' else '"'
        elif c == "`":
            end = text.find("`", i + 1)
            bodies.append(text[i + 1:end if end != -1 else len(text)])
            i = len(text) if end == -1 else end
        elif text.startswith("$(", i):
            depth, j = 1, i + 2
            while j < len(text) and depth:
                depth += {"(": 1, ")": -1}.get(text[j], 0)
                j += 1
            bodies.append(text[i + 2:j - 1])
            i = j - 1
        i += 1
    return bodies


@dataclass
class Call:
    cwd: Path
    program: str  # "git" or "gh"
    sub: str
    args: list[str]
    text: str  # the whole command, for the [skip ci] check


def plain_command(text: str, cwd: Path) -> Call:
    """The one git or gh call in ``text``, which must be written plainly: ``[cd <path> &&] git|gh ... [| filter ...]``.
    Raises Refused for anything else."""
    plain = "run it as a single plain command in the Bash tool: `git ...` or `cd <path> && git ...`, with nothing before it in the same call"
    body = HEREDOC.sub("\n", text)  # a heredoc is the message, not a command
    for sub in substitutions(body):
        if not re.fullmatch(r"\s*cat\s*", sub):
            raise Refused(f"this git/gh command runs a command substitution (`{sub.strip()[:60]}`), which the gate cannot check; {plain}")
    lexer = shlex.shlex(body, posix=True, punctuation_chars=";&|()<>\n")
    lexer.whitespace = " \t\r"
    lexer.wordchars += "~-./=:@%+,{}[]^$*?!#"
    try:
        tokens = list(lexer)
    except ValueError as exc:
        raise Refused(f"the gate could not read this command ({exc}); {plain}") from None
    segments: list[tuple[str, list[str]]] = []
    current: list[str] = []
    separator, target = "", False
    for token in tokens:
        if token and set(token) <= set(";&|()<>\n"):
            if set(token) & set("<>"):
                if current and current[-1].isdigit():
                    current.pop()  # the 2 of 2>&1
                target = True  # the file or descriptor that follows is not an argument
                continue
            if current:
                segments.append((separator, current))
            separator, current = token.strip() or ";", []
            continue
        if target:
            target = False
            continue
        current.append(token)
    if current:
        segments.append((separator, current))
    if segments and segments[0][1][0] == "cd":
        words = segments[0][1]
        if len(words) != 2 or re.search(r"[$`*?]|^~\w", words[1]) or len(segments) < 2 or segments[1][0] != "&&":
            raise Refused(f"`cd` before a git/gh command must name a plain path and be joined with `&&`; {plain}")
        cwd = (cwd / os.path.expanduser(words[1])).resolve()
        segments = segments[1:]
    if not segments or segments[0][1][0] not in {"git", "gh"}:
        raise Refused(f"this command mentions git or gh with a word that makes or moves commits, but is not a git/gh command itself; {plain}")
    for sep, words in segments[1:]:
        if sep != "|" or words[0] not in OUTPUT_FILTERS:
            raise Refused(f"`{' '.join(words)[:60]}` comes after the git/gh command in the same call; {plain}")
    words = segments[0][1]
    return Call(cwd, words[0], "", words[1:], text)


def resolve_git(call: Call) -> Call:
    """Global options and aliases read: ``call.sub`` is the git subcommand and ``call.cwd`` the repository."""
    args, cwd, i = call.args, call.cwd, 0
    while i < len(args) and args[i].startswith("-"):
        option = args[i].split("=", 1)[0]
        if option == "-C" and i + 1 < len(args):
            if re.search(r"[$`*?]", args[i + 1]):
                raise Refused("`git -C` must name a plain path")
            cwd = (cwd / os.path.expanduser(args[i + 1])).resolve()
            i += 2
        elif option == "-c" and i + 1 < len(args):
            if re.match(r"(alias|core|include|includeif)\.", args[i + 1], re.I):
                raise Refused(f"`git -c {args[i + 1].split('=')[0]}` changes what the command does; run the command plainly")
            i += 2
        elif option in {"--no-pager", "--paginate", "-p", "--no-optional-locks", "--literal-pathspecs", "--no-replace-objects"}:
            i += 1
        else:
            raise Refused(f"`git {args[i]}` points git somewhere the gate does not follow; use `git -C <path>` or `cd <path> &&`")
    if i >= len(args):
        return Call(cwd, "git", "", [], call.text)
    sub, rest = args[i], args[i + 1:]
    alias = subprocess.run(["git", "-C", str(cwd), "config", "--get", f"alias.{sub}"], capture_output=True, text=True).stdout.strip()
    if alias:
        if alias.startswith("!"):
            raise Refused(f"`git {sub}` is a shell alias (`{alias[:60]}`), which the gate cannot check; run the command it stands for")
        expanded = shlex.split(alias)
        sub, rest = expanded[0], expanded[1:] + rest
    return Call(cwd, "git", sub, rest, call.text)


@dataclass
class Action:
    what: str  # "index", "push" or "pr-merge"
    root: Path
    base: str | None = None
    call: Call | None = None


def review_git(call: Call) -> Action | None:
    sub, args, root = call.sub, call.args, repo_root(call.cwd)
    if sub in REFUSED_SUBCOMMANDS:
        raise Refused(f"`git {sub}` writes commits or refs outside the review; use `git commit` and `git push`")
    if sub not in {"commit", "merge", "cherry-pick", "revert", "pull", "rebase", "am", "push"}:
        return None
    if sub in {"commit", "merge", "cherry-pick", "revert"} and SKIP_CI.search(call.text):
        raise Refused("the commit message asks GitHub to skip CI; leave that out so CI checks the commit too")
    parsed = parse_options(sub, args)
    if parsed.unknown:
        raise Refused(f"`git {sub}` with option(s) the gate does not recognise: {' '.join(parsed.unknown)}")
    o = parsed.options
    head = git(root, "rev-parse", "--verify", "-q", "HEAD", check=False) or None
    if sub == "commit":
        if "dry-run" in o:
            return None
        if "no-verify" in o:
            raise Refused("`git commit --no-verify`/`-n` skips commit checks; commit without it")
        if {"all", "include", "only", "interactive", "patch", "pathspec-from-file"} & set(o) or parsed.positionals:
            raise Refused("this commit would take files that are not staged, which the gate checks; `git add` them in one call, then plain `git commit` in the next")
        message_file = o.get("file")
        if message_file and message_file != "-" and SKIP_CI.search(Path(call.cwd, message_file).read_text(errors="replace") if Path(call.cwd, message_file).is_file() else ""):
            raise Refused("the commit message asks GitHub to skip CI; leave that out so CI checks the commit too")
        base = (git(root, "rev-parse", "--verify", "-q", "HEAD^", check=False) or None) if "amend" in o else head
        return Action("index", root, base)
    if sub in {"merge", "cherry-pick", "revert"}:
        if {"abort", "quit", "skip"} & set(o) or (sub == "merge" and {"ff-only", "squash"} & set(o)):
            return None  # nothing new is committed; the push check covers a fast-forwarded tip
        if "continue" in o:
            return Action("index", root, head)
        if "no-commit" in o:
            if sub == "merge" and "no-ff" not in o:
                raise Refused("use `git merge --no-commit --no-ff <branch>` so the merge stops before committing, then `git commit`")
            return None
        raise Refused(f"`git {sub}` commits by itself before the gate can check the result; run `git {sub} --no-commit"
                      f"{' --no-ff' if sub == 'merge' else ''} ...`, then `git commit`")
    if sub == "pull":
        if "ff-only" in o:
            return None
        raise Refused("`git pull` can merge or rebase without the gate; use `git pull --ff-only`, or `git fetch` then `git merge --no-commit --no-ff`")
    if sub in {"rebase", "am"}:
        if {"abort", "quit"} & set(o):
            return None
        raise Refused(f"`git {sub}` writes commits the gate never sees; merge with `git merge --no-commit --no-ff` and commit instead")
    if sub == "push":
        if "dry-run" in o:
            return None
        return Action("push", root, call=call)
    return None


def review_gh(call: Call) -> Action | None:
    args, repo = list(call.args), None
    while args and args[0].startswith("-"):  # gh's global flags come before the command
        if args[0] in {"-R", "--repo"} and len(args) > 1:
            repo, args = args[1], args[2:]
        elif args[0].startswith("--repo="):
            repo, args = args[0].split("=", 1)[1], args[1:]
        else:
            raise Refused(f"`gh {args[0]}` before the command is not something the gate reads; put it after the command")
    command = args[:2]
    rest = args[2:]
    if command == ["pr", "merge"]:
        if any(a in {"--admin"} for a in rest):
            raise Refused("`gh pr merge --admin` overrides the repository's required checks")
        for i, a in enumerate(rest):
            if a in {"-R", "--repo"} and i + 1 < len(rest):
                repo = rest[i + 1]
            elif a.startswith("--repo="):
                repo = a.split("=", 1)[1]
        takes_value = {"-R", "--repo", "-t", "--subject", "-b", "--body", "-F", "--body-file", "--match-head-commit", "-A", "--author-email"}
        selector = [a for i, a in enumerate(rest) if not a.startswith("-") and (i == 0 or rest[i - 1] not in takes_value)][:1]
        return Action("pr-merge", repo_root(call.cwd) or call.cwd, call=Call(call.cwd, "gh", "pr merge", [*selector, *(["-R", repo] if repo else [])], call.text))
    if args[:1] == ["api"]:
        method = next((rest_value for flag, rest_value in zip(args, args[1:]) if flag in {"-X", "--method"}), None)
        method = method or next((a.split("=", 1)[1] for a in args if a.startswith("--method=")), None)
        writes_fields = any(a in {"-f", "-F", "--field", "--raw-field", "--input"} or a.startswith(("--field=", "--raw-field=", "--input=")) for a in args)
        if (method or ("POST" if writes_fields else "GET")).upper() != "GET":
            raise Refused("`gh api` calls that write are not reviewed by the gate; use `git push` and `gh pr merge`")
        return None
    if command in (["repo", "sync"], ["alias", "set"], ["alias", "import"]):
        raise Refused(f"`gh {' '.join(command)}` changes branches or commands outside the review")
    return None


def strings_under(value: object, keys: set[str], inside: bool = False) -> list[str]:
    """Every string under ``keys`` in a tool's input, at any depth (lists of words are joined into one command line)."""
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in strings_under(v, keys, inside or k in keys)]
    if isinstance(value, list):
        if inside and all(isinstance(v, str) for v in value):
            return [" ".join(shlex.quote(v) for v in value)]
        return [s for v in value for s in strings_under(v, keys, inside)]
    return [value] if inside and isinstance(value, str) else []


def uses_alias(text: str, cwd: Path) -> bool:
    """Whether a git call in ``text`` runs an alias, whose name says nothing about what it does."""
    for match in GIT_WORD_AFTER.finditer(text):
        name = match.group(2)
        if subprocess.run(["git", "-C", str(cwd), "config", "--get", f"alias.{name}"], capture_output=True).returncode == 0:
            return True
    return False


def plan(payload: dict, project: Path) -> tuple[list[Action], list[str]]:
    """What a tool call needs checked, and anything in it a person should approve; or Refused."""
    tool = payload.get("tool_name") or ""
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    cwd = Path(payload.get("cwd") or os.getcwd())
    if tool in READ_ONLY_TOOLS:
        return [], []
    commands = strings_under(tool_input, COMMAND_KEYS) if tool != "Bash" else [str(tool_input.get("command") or "")]
    paths = strings_under(tool_input, PATH_KEYS)
    ask = []
    if any(GATE_CONTROLS.search(text) for text in commands + paths):
        ask.append("this changes or reaches the agent gate's settings or state (.claude/settings*.json, disableAllHooks, "
                   ".git/agent-gate); approve only if you intend that")
    actions = []
    for text in commands:
        loose = re.sub(r"[\"'\\]", "", text)  # "g"it and g\it are still git
        gated = (MENTIONS_GIT.search(loose) and GATED_WORDS.search(loose)) or GH_GATED.search(loose) or uses_alias(loose, cwd)
        if not gated:
            continue
        if tool != "Bash":
            raise Refused(f"{tool} would run git/gh commands that make or move commits; run them in the Bash tool as plain commands")
        call = plain_command(text, cwd)
        call = resolve_git(call) if call.program == "git" else call  # follows -C, so the repository is the one git uses
        root = repo_root(call.cwd)
        if root is None or not same_project(root, project):
            continue  # not a repository, or another one: its own checks govern it
        action = review_git(call) if call.program == "git" else review_gh(call)
        if action:
            actions.append(action)
    return actions, ask


# --------------------------------------------------------------------------------------------- pushes and merges


def pushed_tips(call: Call) -> list[str]:
    """The commits a push would put on the remote, as git itself works them out (configured refspecs, push.default)."""
    root = repo_root(call.cwd)
    done = subprocess.run(["git", "-C", str(call.cwd), "push", "--dry-run", "--porcelain", *call.args], capture_output=True, text=True)
    if done.returncode not in (0, 1) or not re.search(r"^Done$", done.stdout, re.M):
        raise Refused(f"the gate could not work out what this push would update (git push --dry-run): {done.stderr.strip()[-800:]}")
    tips = []
    for flag, source, _destination in re.findall(r"^([ +\-*=!])\t([^:\t]*):(\S+)\t", done.stdout, re.M):
        if flag in "-=!" or not source:
            continue  # deleted, unchanged, or rejected by the remote
        tips.append(git(root, "rev-parse", f"{source}^{{commit}}"))
    return tips


def check_push(call: Call) -> list[str]:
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
        parent = git(root, "rev-parse", "--verify", "-q", f"{tip}^", check=False) or None
        log += check_tree(root, tree, parent)
    return log


def check_pr_merge(call: Call) -> None:
    done = subprocess.run(["gh", "pr", "view", *call.args, "--json", "number,statusCheckRollup"], cwd=call.cwd, capture_output=True, text=True)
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


# -------------------------------------------------------------------------------------------------------- hook


def decide(decision: str, reason: str) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision, "permissionDecisionReason": reason}}))


def hook(stdin: str) -> int:
    """Answer one PreToolUse call. Every failure, including one in the gate itself, is a refusal."""
    try:
        payload = json.loads(stdin)
        if not isinstance(payload, dict):
            raise ValueError("the hook input is not a JSON object")
        project = repo_root(Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd())) or Path.cwd()
        actions, ask = plan(payload, project)
        for action in actions:
            if action.what == "index":
                tree = git(action.root, "write-tree")
                try:
                    check_tree(action.root, tree, action.base)
                except NeedsPerson as exc:
                    ask.append(str(exc))
                if git(action.root, "write-tree") != tree:
                    raise Refused("the staged files changed while the gate was checking them; stage everything first, then commit")
            elif action.what == "push":
                try:
                    check_push(action.call)
                except NeedsPerson as exc:
                    ask.append(str(exc))
            elif action.what == "pr-merge":
                check_pr_merge(action.call)
        if ask:
            raise NeedsPerson("\n\n".join(ask))
    except Refused as exc:
        decide("deny", f"Agent gate: {exc}")
    except NeedsPerson as exc:
        decide("ask", f"Agent gate: {exc}")
    except BaseException as exc:  # a gate that breaks must stop the call, not wave it through
        decide("deny", f"Agent gate could not run ({type(exc).__name__}: {exc}); fix the gate or ask the person to do this")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "check":
        root = repo_root(Path.cwd())
        if root is None:
            print("not in a git repository", file=sys.stderr)
            return 2
        if len(argv) > 2:
            tree = git(root, "rev-parse", f"{argv[2]}^{{tree}}")
            base = git(root, "rev-parse", "--verify", "-q", f"{argv[2]}^", check=False) or None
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
    return hook(sys.stdin.read())


if __name__ == "__main__":
    sys.exit(main(sys.argv))
