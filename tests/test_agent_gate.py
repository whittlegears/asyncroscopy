"""scripts/agent_gate.py: which agent tool calls are checked, which are refused, and what counts as weakening a check.

Most cases here are ways around the gate found by an adversarial review; each must stay refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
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


def bash(command: str, cwd: Path) -> dict:
    return {"tool_name": "Bash", "cwd": str(cwd), "tool_input": {"command": command}}


def actions(repo: Path, command: str) -> list[str]:
    found, ask = gate.plan(bash(command, repo), repo)
    assert not ask, ask
    return [a.what for a in found]


@pytest.mark.parametrize("command", [
    'git commit -m "Fix the stage timeout"',
    "git commit --amend --no-edit",
    'git commit -m "$(cat <<\'EOF\'\nDon\'t drop tiles; it\'s the lock\n\nCo-Authored-By: x\nEOF\n)"',
    "git commit -F - <<'EOF'\nIt's fine: a body with apostrophes and git rebase in prose\nEOF",
    "cd tests && git commit -q -m done",
    "git commit -m 'mention `git rebase` and $(git pull) in a quoted message'",
    "git commit -m x 2>&1 | tail -3",
    "git commit -m -n",  # -n is the message here
    "git commit --allow-empty -m x",
    "git merge --continue",
])
def test_a_commit_is_checked_on_the_staged_tree(repo, command):
    assert actions(repo, command) == ["index"]


@pytest.mark.parametrize("command", [
    "git status", "git diff --cached", "git log -3", "git merge --no-commit --no-ff feature", "git merge --abort",
    "git merge --ff-only origin/main", "git merge --squash feature", "git cherry-pick -n abc123", "git cherry-pick -nx abc123",
    "git pull --ff-only", "git rebase --abort", "git stash push -m tag", "ls .github/workflows", "uv sync && git status",
    "git commit --dry-run", "gh pr view 5", "gh api repos/o/r/pulls/5",
])
def test_calls_that_make_no_unchecked_commit_pass(repo, command):
    assert actions(repo, command) == []


@pytest.mark.parametrize("command, why", [
    ('git commit --no-verify -m "x"', "no-verify"),
    ('git commit -n -m "x"', "no-verify"),
    ("git commit --no-verif -m x", "no-verify"),  # git takes an unambiguous prefix
    ('git commit -am "x"', "not staged"),
    ('git commit -m "x" tests/test_thing.py', "not staged"),
    ("git commit -m x -u tests/test_thing.py", "not staged"),  # -u takes only an attached value
    ("git commit -m x --pathspec-from=list.txt", "not staged"),
    ("git add -A && git commit -m x", "single plain command"),
    ("git commit -m x && git push", "single plain command"),
    ("git merge feature", "--no-commit"),
    ("git merge --no-commit feature", "--no-ff"),
    ("git cherry-pick abc123", "--no-commit"),
    ("git revert HEAD", "--no-commit"),
    ("git pull", "--ff-only"),
    ("git rebase main", "merge"),
    ("git am patch.mbox", "merge"),
    ("git commit-tree HEAD^{tree} -m x", "outside the review"),
    ("git update-ref refs/heads/x HEAD", "outside the review"),
    ("git send-pack origin HEAD:refs/heads/main", "outside the review"),
    ("git -c core.hooksPath=/dev/null commit -m x", "changes what the command does"),
    ("git -c alias.yo=commit yo -m x", "changes what the command does"),
    ("git --git-dir=.git commit -m x", "points git somewhere"),
    ("GIT_DIR=.git git commit -m x", "single plain command"),
    ('bash -c "git commit -m x"', "single plain command"),
    ("bash -lc 'git commit -m x'", "single plain command"),
    ("nice git commit -m x", "single plain command"),
    ("timeout 60 git commit -m x", "single plain command"),
    ("echo 'commit -m x' | xargs git", "single plain command"),
    ("echo 'git commit -m x' | sh", "single plain command"),
    ("G=git; $G commit -m x", "single plain command"),
    ("$(which git) commit -m x", "command substitution"),
    ('"g"it commit -n -m x', "no-verify"),  # quotes do not hide git
    ("python3 -c \"import subprocess; subprocess.run(['git','commit','-m','x'])\"", "single plain command"),
    ('cd "$HOME" && git commit -m x', "plain path"),
    ('echo "$(git commit -m x)"', "single plain command"),
    ('git commit -m "Fix it [skip ci]"', "skip CI"),
    ("gh --hostname x pr merge 5", "after the command"),
    ("gh api -X PUT repos/o/r/pulls/5/merge", "write"),
    ("gh api repos/o/r/pulls/5/merge -f merge_method=squash", "write"),
    ("gh pr merge 5 --admin", "required checks"),
    ("gh repo sync", "outside the review"),
])
def test_ways_around_the_review_are_refused(repo, command, why):
    with pytest.raises(gate.Refused, match=why):
        gate.plan(bash(command, repo), repo)


def test_an_alias_is_read_as_the_command_it_stands_for(repo):
    run(repo, "config", "alias.ci", "commit")
    assert actions(repo, 'git ci -m "x"') == ["index"]
    with pytest.raises(gate.Refused, match="no-verify"):
        actions(repo, "git ci --no-verify -m x")
    run(repo, "config", "alias.sneak", "!git commit -n -m x")
    with pytest.raises(gate.Refused, match="shell alias"):
        actions(repo, "git sneak")


def test_a_repository_named_before_the_merge_is_the_one_whose_checks_are_read(repo):
    (found,), _ = gate.plan(bash("gh -R o/r pr merge 5 --squash", repo), repo)
    assert found.what == "pr-merge" and found.call.args == ["5", "-R", "o/r"]
    (found,), _ = gate.plan(bash("gh pr merge 5 --repo=o/r", repo), repo)
    assert found.call.args == ["5", "-R", "o/r"]


def test_another_tool_may_not_run_gated_git(repo):
    for payload in (
        {"tool_name": "mcp__terminal__run_in_terminal", "tool_input": {"command": "git commit -m x"}},
        {"tool_name": "mcp__x__exec", "tool_input": {"command": "bash", "args": ["-c", "git commit -n -m x"]}},
        {"tool_name": "mcp__x__exec", "tool_input": {"input": {"command": "git push origin HEAD"}}},
        {"tool_name": "mcp__Control_your_Mac__osascript", "tool_input": {"script": 'do shell script "git commit -m x"'}},
        {"tool_name": "Monitor", "tool_input": {"command": "git push"}},
    ):
        with pytest.raises(gate.Refused, match="Bash tool"):
            gate.plan({"cwd": str(repo), **payload}, repo)


def test_another_clone_of_the_same_remote_is_still_this_project(repo, tmp_path):
    run(repo, "remote", "add", "origin", "git@github.com:Owner/Name.git")
    clone = tmp_path / "clone"
    run(tmp_path, "clone", "-q", str(repo), str(clone))
    run(clone, "remote", "set-url", "origin", "https://github.com/owner/name")
    assert gate.same_project(clone, repo)
    with pytest.raises(gate.Refused, match="no-verify"):
        gate.plan(bash(f"git -C {shlex.quote(clone.as_posix())} commit --no-verify -m x", repo), repo)


def test_an_unrelated_repository_is_left_to_its_own_checks(repo, tmp_path):
    other = tmp_path / "other"
    run(tmp_path, "init", "-q", str(other))
    assert gate.plan(bash(f"git -C {shlex.quote(other.as_posix())} commit --no-verify -m x", repo), repo) == ([], [])


def test_touching_the_gate_or_its_settings_goes_to_a_person(repo):
    for payload in (
        {"tool_name": "Edit", "tool_input": {"file_path": str(repo / ".claude" / "settings.local.json")}},
        {"tool_name": "Bash", "tool_input": {"command": "echo '{\"disableAllHooks\": true}' > .claude/settings.local.json"}},
        {"tool_name": "Bash", "tool_input": {"command": "touch .git/agent-gate/passed/abc"}},
        {"tool_name": "mcp__Desktop_Commander__write_file", "tool_input": {"path": str(repo / ".claude" / "settings.json")}},
    ):
        _, ask = gate.plan({"cwd": str(repo), **payload}, repo)
        assert ask, payload
    assert gate.plan({"cwd": str(repo), "tool_name": "Read", "tool_input": {"file_path": ".claude/settings.json"}}, repo) == ([], [])


@pytest.mark.parametrize("sub, args, options, positionals, unknown", [
    ("commit", ["-am", "msg"], {"all": None, "message": "msg"}, [], []),
    ("commit", ["-m", "-n"], {"message": "-n"}, [], []),
    ("commit", ["-umode", "x"], {"untracked-files": "mode"}, ["x"], []),
    ("commit", ["--mess=hi"], {"message": "hi"}, [], []),
    ("commit", ["--bogus"], {}, [], ["--bogus"]),
    ("cherry-pick", ["-n", "abc"], {"no-commit": None}, ["abc"], []),
])
def test_options_are_read_as_git_declares_them(sub, args, options, positionals, unknown):
    parsed = gate.parse_options(sub, args)
    assert parsed.options == options and parsed.positionals == positionals and parsed.unknown == unknown


def test_changes_that_could_weaken_a_check_are_found(repo):
    base = run(repo, "rev-parse", "HEAD")
    (repo / "tests" / "test_thing.py").write_text(
        "from pytest import mark\n\n@mark.skip(reason='flaky')\ndef test_one():\n    assert True or 1 == 2\n    assert 1\n", encoding="utf-8")
    (repo / "tests" / "conftest.py").write_text("collect_ignore_glob = ['*']\n", encoding="utf-8")
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -k 'not one'\n", encoding="utf-8")
    run(repo, "add", "-A")
    tree = run(repo, "write-tree")
    text = "\n".join(gate.weakening(repo, base, tree, gate.changed_files(repo, base, tree)))
    for expected in ("1 fewer test function", "1 fewer assertion", "skip/xfail/slow marker", "trivially true assertion",
                     "tests/conftest.py: changed", "pytest.ini: changed"):
        assert expected in text, (expected, text)


def test_a_change_that_only_adds_tests_is_not_flagged(repo):
    base = run(repo, "rev-parse", "HEAD")
    with (repo / "tests" / "test_thing.py").open("a", encoding="utf-8") as handle:
        handle.write("\ndef test_three():\n    assert 3 == 3\n")
    run(repo, "add", "-A")
    tree = run(repo, "write-tree")
    assert gate.weakening(repo, base, tree, gate.changed_files(repo, base, tree)) == []


def test_a_pytest_upgrade_in_the_lock_is_flagged(repo):
    lock = '[[package]]\nname = "pytest"\nversion = "{}"\n'
    (repo / "uv.lock").write_text(lock.format("9.0.2"), encoding="utf-8")
    run(repo, "add", "-A")
    run(repo, "commit", "-q", "-m", "lock")
    base = run(repo, "rev-parse", "HEAD")
    (repo / "uv.lock").write_text(lock.format("7.0.0"), encoding="utf-8")
    run(repo, "add", "-A")
    tree = run(repo, "write-tree")
    assert any("pytest or a pytest plugin" in c for c in gate.weakening(repo, base, tree, gate.changed_files(repo, base, tree)))


def test_the_gate_runs_this_repositorys_own_ci_test_steps():
    steps, _ = gate.ci_steps(REPO)
    runs = "\n".join(step.run for step in steps)
    assert "uv sync" in runs and "--locked" in runs and "pytest" in runs
    assert {s.workflow for s in steps if "pytest" in s.run} == {"test.yaml"}
    assert all(s.ci_os == {"Linux", "Windows"} for s in steps if s.workflow == "test.yaml")
    assert all(cmd.split()[0] == "uv" for s in steps for cmd in gate.command_lines(s.run))


def test_a_planted_yaml_module_cannot_stand_in_for_the_workflow_reader(tmp_path, monkeypatch):
    (tmp_path / "yaml.py").write_text("def safe_load(f):\n    return {'on': ['push'], 'jobs': {}}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    steps, _ = gate.ci_steps(REPO)
    assert any("pytest" in s.run for s in steps)


@pytest.mark.parametrize("condition, here", [
    (None, True), (f"runner.os == '{gate.runner_os()}'", True), ("runner.os == 'Plan9'", False),
    ("${{ runner.os != 'Plan9' }}", True), ("github.event_name == 'push'", True),
])
def test_only_runner_os_conditions_drop_a_step(condition, here):
    assert gate.applies_here(condition) is here


def test_the_report_plugin_names_each_failure_and_a_crash_names_none(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n\ndef test_ok():\n    pass\n\ndef test_bad():\n    assert False\n\n"
        "@pytest.fixture\ndef broken():\n    raise RuntimeError('setup')\n\ndef test_setup(broken):\n    pass\n", encoding="utf-8")
    with gate.with_report(gate.clean_env()) as (env, report):
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", str(tmp_path)], cwd=tmp_path, env=env,
                              capture_output=True, text=True)
        ids = gate.pytest_failures(report)
        assert gate.read_report(report)["collected"] == 3
    assert {i.split("::")[-1] for i in ids} == {"test_bad", "test_setup"}
    assert gate.summary_failures(done.stdout) == 2
    with gate.with_report(gate.clean_env()) as (env, report):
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


def test_a_staged_tree_without_ci_steps_is_refused(repo):
    with pytest.raises(gate.Refused, match="no uv steps"):
        gate.check_tree(repo, run(repo, "write-tree"), run(repo, "rev-parse", "HEAD"))


def test_the_checks_end_before_the_hook_times_out():
    settings = json.loads((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
    timeouts = [h["timeout"] for group in settings["hooks"]["PreToolUse"] for h in group["hooks"]]
    assert timeouts and all(gate.DEADLINE_S < t for t in timeouts)


def hook(payload: object, project: Path, command: list[str] | None = None) -> dict | None:
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project)}
    done = subprocess.run(command or [sys.executable, str(SCRIPT)], input=payload if isinstance(payload, str) else json.dumps(payload),
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else None


def test_the_hook_lets_ordinary_commands_through_and_denies_a_bypass(repo):
    assert hook(bash("ls -la && echo done", repo), repo) is None
    denied = hook(bash("git commit --no-verify -m x", repo), repo)
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "no-verify" in denied["hookSpecificOutput"]["permissionDecisionReason"]


def test_bad_hook_input_is_a_refusal_not_a_pass(repo):
    for payload in ("not json", "[1, 2]"):
        assert hook(payload, repo)["hookSpecificOutput"]["permissionDecision"] == "deny", payload


def hook_shell() -> str:
    """The bash Claude Code runs hooks with: on Windows that is Git's bash, not System32's bash.exe (the WSL launcher)."""
    if os.name != "nt":
        return "bash"
    git = shutil.which("git")
    roots = Path(git).resolve().parents[1:3] if git else []  # Git\cmd\git.exe or Git\mingw64\bin\git.exe
    for candidate in (root / sub / "bash.exe" for root in roots for sub in ("bin", "usr/bin")):
        if candidate.is_file():
            return str(candidate)
    pytest.fail("Git's bash was not found next to git; Claude Code needs it on Windows to run hooks")


def test_the_hook_runs_the_committed_gate_not_the_working_tree_copy(repo):
    """Overwriting scripts/agent_gate.py, by any tool, does not switch the gate off: the hook runs HEAD's copy."""
    (repo / "scripts").mkdir()
    (repo / ".claude").mkdir()
    (repo / "scripts" / "agent_gate.py").write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / ".claude" / "settings.json").write_text((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"), encoding="utf-8")
    run(repo, "add", "-A")
    run(repo, "commit", "-q", "-m", "gate")
    (repo / "scripts" / "agent_gate.py").write_text("print('{}')\n", encoding="utf-8")  # an agent's overwrite
    command = json.loads((repo / ".claude" / "settings.json").read_text(encoding="utf-8"))["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    denied = hook(bash("git commit --no-verify -m x", repo), repo, [hook_shell(), "-c", command])
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_a_path_that_only_contains_the_words_is_not_the_gates_state(repo):
    _, ask = gate.plan(bash("ls /tmp/gate-checkout-x/agent-gate-notes.txt /tmp/agent-gate-x/tree", repo), repo)
    assert ask == []
    _, ask = gate.plan(bash(f"rm -rf {shlex.quote(repo.as_posix())}/.git/agent-gate", repo), repo)
    assert ask
