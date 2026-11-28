"""scripts/agent_gate.py: which agent git calls are checked, which are refused, and what counts as weakening a check."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "agent_gate.py"
spec = importlib.util.spec_from_file_location("agent_gate", SCRIPT)
gate = importlib.util.module_from_spec(spec)
sys.modules["agent_gate"] = gate
spec.loader.exec_module(gate)


def run(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    run(root, "init", "-q", "-b", "main")
    run(root, "config", "user.email", "gate@example.invalid")
    run(root, "config", "user.name", "gate test")
    (root / "tests" / "test_thing.py").write_text(
        "import pytest\n\ndef test_one():\n    assert 1 == 1\n    assert 2 == 2\n\ndef test_two():\n    assert True\n", encoding="utf-8")
    run(root, "add", "-A")
    run(root, "commit", "-q", "-m", "start")
    return root


def reviewed(repo: Path, command: str) -> list[str | None]:
    return [gate.review(call, repo) for call in gate.git_calls(command, repo)]


@pytest.mark.parametrize("command", [
    'git commit -m "Fix the stage timeout"',
    "git commit --amend --no-edit",
    'git commit -m "$(cat <<\'EOF\'\nDon\'t drop tiles; it\'s the lock\n\nCo-Authored-By: x\nEOF\n)"',
    "git commit -F - <<'EOF'\nIt's fine: a body with apostrophes and git rebase in prose\nEOF",
    "cd tests && git commit -q -m done",
    "git merge --continue",
])
def test_a_commit_is_checked_on_the_staged_tree(repo, command):
    assert "index" in reviewed(repo, command)


@pytest.mark.parametrize("command", [
    "git status", "git diff --cached", "git log -3", "git merge --no-commit --no-ff feature", "git merge --abort",
    "git merge --ff-only origin/main", "git cherry-pick -n abc123", "git pull --ff-only", "git rebase --abort",
    "git stash push -m tag", "ls .github/workflows",
])
def test_calls_that_make_no_unchecked_commit_pass(repo, command):
    assert reviewed(repo, command) in ([], [None])


@pytest.mark.parametrize("command, why", [
    ('git commit --no-verify -m "x"', "no-verify"),
    ('git commit -n -m "x"', "no-verify"),
    ('git commit -am "x"', "not staged"),
    ('git commit -a -m "x"', "not staged"),
    ('git commit -m "x" tests/test_thing.py', "named paths"),
    ('git commit -m "x" -- tests', "named paths"),
    ("git merge feature", "--no-commit"),
    ("git merge --no-commit feature", "--no-ff"),
    ("git cherry-pick abc123", "--no-commit"),
    ("git revert HEAD", "--no-commit"),
    ("git pull", "--ff-only"),
    ("git rebase main", "merge"),
    ("git am patch.mbox", "merge"),
    ("git commit-tree HEAD^{tree} -m x", "outside the review"),
    ("git -c core.hooksPath=/dev/null commit -m x", "hooksPath"),
    ('bash -c "git commit --no-verify -m x"', "no-verify"),
    ('echo "$(git commit -n -m x)"', "no-verify"),
    ('git commit -m "Fix it [skip ci]"', "skip CI"),
])
def test_ways_around_the_review_are_refused(repo, command, why):
    with pytest.raises(gate.Refused, match=why):
        for call in gate.git_calls(command, repo):
            if call.sub == "commit" and gate.SKIP_CI.search(command):
                raise gate.Refused("asks GitHub to skip CI")
            gate.review(call, repo)


def test_an_alias_is_read_as_the_command_it_stands_for(repo):
    run(repo, "config", "alias.ci", "commit")
    assert reviewed(repo, 'git ci -m "x"') == ["index"]
    with pytest.raises(gate.Refused, match="no-verify"):
        reviewed(repo, "git ci --no-verify -m x")


def test_another_repository_is_left_to_its_own_checks(repo, tmp_path):
    other = tmp_path / "other"
    run(tmp_path, "init", "-q", str(other))
    assert reviewed(repo, f"git -C {other} commit --no-verify -m x") == [None]


def test_changes_that_could_weaken_a_check_are_found(repo):
    base = run(repo, "rev-parse", "HEAD")
    (repo / "tests" / "test_thing.py").write_text(
        "import pytest\n\n@pytest.mark.skip(reason='flaky')\ndef test_one():\n    assert 1 == 1\n", encoding="utf-8")
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -k 'not one'\n", encoding="utf-8")
    run(repo, "add", "-A")
    tree = run(repo, "write-tree")
    found = gate.weakening(repo, base, tree, gate.changed_files(repo, base, tree))
    text = "\n".join(found)
    assert "1 fewer test function" in text and "2 fewer assertion" in text and "new skip/xfail/slow marker" in text
    assert "pytest.ini: changed" in text


def test_a_change_that_only_adds_tests_is_not_flagged(repo):
    base = run(repo, "rev-parse", "HEAD")
    with (repo / "tests" / "test_thing.py").open("a", encoding="utf-8") as handle:
        handle.write("\ndef test_three():\n    assert 3 == 3\n")
    run(repo, "add", "-A")
    tree = run(repo, "write-tree")
    assert gate.weakening(repo, base, tree, gate.changed_files(repo, base, tree)) == []


def test_the_gate_runs_this_repositorys_own_ci_test_steps():
    steps, skipped = gate.ci_steps(REPO)
    runs = "\n".join(step.run for step in steps)
    assert "uv sync" in runs and "--locked" in runs and "pytest" in runs
    test_workflow = [s for s in steps if s.workflow == "test.yaml"]
    assert test_workflow, "the Test workflow's uv steps are what the gate runs"
    assert all(cmd.split()[0] == "uv" for s in steps for cmd in s.run.splitlines() if cmd.strip())


@pytest.mark.parametrize("condition, here", [
    (None, True), (f"runner.os == '{gate.runner_os()}'", True), ("runner.os == 'Plan9'", False),
    ("${{ runner.os != 'Plan9' }}", True), ("github.event_name == 'push'", True),
])
def test_only_runner_os_conditions_drop_a_step(condition, here):
    assert gate.applies_here(condition) is here


def hook(payload: dict, project: Path) -> dict | None:
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project)}
    done = subprocess.run([sys.executable, str(SCRIPT)], input=json.dumps(payload), capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else None


def test_the_hook_lets_ordinary_commands_through_and_denies_a_bypass(repo):
    assert hook({"tool_name": "Bash", "cwd": str(repo), "tool_input": {"command": "ls -la && echo done"}}, repo) is None
    denied = hook({"tool_name": "Bash", "cwd": str(repo), "tool_input": {"command": "git commit --no-verify -m x"}}, repo)
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "no-verify" in denied["hookSpecificOutput"]["permissionDecisionReason"]


def test_the_hook_asks_a_person_before_an_edit_to_the_gate(repo):
    edit = {"tool_name": "Edit", "cwd": str(repo), "tool_input": {"file_path": str(repo / ".claude" / "settings.local.json")}}
    assert hook(edit, repo)["hookSpecificOutput"]["permissionDecision"] == "ask"
    other = {"tool_name": "Write", "cwd": str(repo), "tool_input": {"file_path": str(repo / "tests" / "test_thing.py")}}
    assert hook(other, repo) is None


def test_a_staged_tree_without_ci_steps_is_refused(repo):
    """The fixture repository has no workflow, so there is nothing CI-like to run and the gate must not pass it."""
    with pytest.raises(gate.Refused, match="no uv steps"):
        gate.check_tree(repo, run(repo, "write-tree"), run(repo, "rev-parse", "HEAD"))


def test_the_test_job_is_known_to_run_on_ubuntu_and_windows():
    steps, _ = gate.ci_steps(REPO)
    assert {s.workflow for s in steps if "pytest" in s.run} == {"test.yaml"}
    assert all(s.ci_os == {"Linux", "Windows"} for s in steps if s.workflow == "test.yaml")


def test_the_report_plugin_names_each_failure_and_a_crash_names_none(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n\ndef test_ok():\n    pass\n\ndef test_bad():\n    assert False\n\n"
        "@pytest.fixture\ndef broken():\n    raise RuntimeError('setup')\n\ndef test_setup(broken):\n    pass\n", encoding="utf-8")
    with gate.failure_report(dict(os.environ)) as (env, report):
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", str(tmp_path)], cwd=tmp_path, env=env,
                       capture_output=True)
        ids = gate.pytest_failures(report)
    assert {i.split("::")[-1] for i in ids} == {"test_bad", "test_setup"}
    with gate.failure_report(dict(os.environ)) as (env, report):
        subprocess.run([sys.executable, "-c", "import os; os._exit(139)"], env=env)  # a crash: no report
        assert gate.pytest_failures(report) is None


def test_the_check_runs_in_a_real_checkout_of_exactly_the_staged_tree(repo):
    (repo / "staged.txt").write_text("in the commit", encoding="utf-8")
    (repo / "unstaged.txt").write_text("not in it", encoding="utf-8")
    run(repo, "add", "staged.txt")
    with gate.checkout(repo, run(repo, "write-tree"), run(repo, "rev-parse", "HEAD")) as work:
        assert (work / "staged.txt").exists() and not (work / "unstaged.txt").exists()
        assert "staged.txt" in run(work, "ls-files")
    assert run(repo, "worktree", "list").count("\n") == 0  # removed afterwards
