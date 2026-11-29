"""One Settings: every ASYNCROSCOPY_* variable is read in asyncroscopy/settings.py, at call time, and documented once."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from asyncroscopy import settings
from asyncroscopy.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
ENV_READ = re.compile(r"""os\.environ\.get\(\s*['"]ASYNCROSCOPY_|os\.getenv\(\s*['"]ASYNCROSCOPY_|os\.environ\[['"]ASYNCROSCOPY_\w*['"]\](?!\s*=[^=])""")
# Files allowed to read the environment directly for now.
NOT_YET_MOVED: set[str] = set()


def python_files():
    for folder in ("asyncroscopy", "benchmarks", "startup_scripts", "startup_guis", "tests"):
        yield from (ROOT / folder).rglob("*.py")


def test_no_code_outside_settings_reads_an_asyncroscopy_variable():
    readers = []
    for path in python_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel not in ("asyncroscopy/settings.py", "tests/startup/test_settings.py") and rel not in NOT_YET_MOVED and ENV_READ.search(path.read_text(encoding="utf-8")):
            readers.append(rel)
    assert not readers


def test_no_library_module_reads_the_environment_at_import():
    code = (
        "import os, importlib\n"
        "class Spy(dict):\n"
        "    def get(self, k, d=None):\n"
        "        assert not str(k).startswith('ASYNCROSCOPY_'), k\n"
        "        return dict.get(self, k, d)\n"
        "    def __getitem__(self, k):\n"
        "        assert not str(k).startswith('ASYNCROSCOPY_'), k\n"
        "        return dict.__getitem__(self, k)\n"
        "os.environ = Spy(os.environ)\n"
        "for name in ['asyncroscopy.data.data', 'asyncroscopy.data.tiled_client', 'asyncroscopy.data.integrity', 'asyncroscopy.skills.registry',\n"
        "             'asyncroscopy.plugins', 'asyncroscopy.settings', 'asyncroscopy.trace.writer']:\n"
        "    importlib.import_module(name)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=240, check=False)
    assert result.returncode == 0, result.stderr


def test_every_variable_is_in_the_table_once_and_the_table_names_no_other():
    table = (ROOT / "docs/Operation/settings.md").read_text(encoding="utf-8")
    documented = re.findall(r"^\| `([A-Z_]+)` \|", table, re.M)
    assert len(documented) == len(set(documented))
    read = set(re.findall(r'"((?:ASYNCROSCOPY|TILED|OLLAMA)_[A-Z_]+)"', (ROOT / "asyncroscopy/settings.py").read_text(encoding="utf-8")))
    read.add("ASYNCROSCOPY_OUTPUTS")
    assert read == set(documented)


def test_paths_left_unset_fall_under_the_outputs_folder(tmp_path):
    s = Settings.from_env({"ASYNCROSCOPY_OUTPUTS": str(tmp_path)})
    assert s.outputs_root == tmp_path.resolve() and s.log_dir == tmp_path.resolve() / "logs"
    assert s.integrity_log == tmp_path.resolve() / "integrity" / "manifest.jsonl" and s.agent_memory == tmp_path.resolve() / "agent_memory"
    assert s.task_trace == str(tmp_path.resolve() / "trace" / "agent_tasks.jsonl")


def test_a_variable_is_read_when_settings_are_asked_for(monkeypatch):
    monkeypatch.setenv("ASYNCROSCOPY_POLL_S", "2.5")
    assert settings.get().poll_s == 2.5
    monkeypatch.setenv("ASYNCROSCOPY_POLL_S", "3")
    assert settings.get().poll_s == 3.0


def test_a_number_that_is_not_one_names_its_variable():
    with pytest.raises(ValueError, match="ASYNCROSCOPY_LOG_ROTATE_BYTES"):
        Settings.from_env({"ASYNCROSCOPY_LOG_ROTATE_BYTES": "lots"})
    with pytest.raises(ValueError, match="ASYNCROSCOPY_POLL_S must be a finite number"):
        Settings.from_env({"ASYNCROSCOPY_POLL_S": "nan"})


def test_the_dark_frame_std_is_per_detector_and_above_zero():
    assert Settings.from_env({"ASYNCROSCOPY_DARK_STD": '{"haadf": 4.2, "bf": 3}'}).dark_std == {"haadf": 4.2, "bf": 3.0}
    for bad in ("4.2", '{"haadf": NaN}', '{"haadf": -1}', '{"haadf": 0}', '{"haadf": "high"}', "{haadf: 4.2}"):
        with pytest.raises(ValueError, match="ASYNCROSCOPY_DARK_STD"):
            Settings.from_env({"ASYNCROSCOPY_DARK_STD": bad})


def test_empty_and_unset_keep_their_old_meanings():
    assert Settings.from_env({}).tiled_api_key is None and Settings.from_env({"ASYNCROSCOPY_TILED_API_KEY": ""}).tiled_api_key == ""
    assert Settings.from_env({"ASYNCROSCOPY_TASK_TRACE": ""}).task_trace == ""
    assert Settings.from_env({"ASYNCROSCOPY_CLAIM_CHECK": "off"}).claim_check is False and Settings.from_env({}).claim_check is True


def test_secrets_stay_out_of_the_repr():
    text = repr(Settings.from_env({"ASYNCROSCOPY_MCP_TOKEN": "hunter2", "ASYNCROSCOPY_TILED_API_KEY": "key123", "ASYNCROSCOPY_INTEGRITY_KEY": "aa"}))
    assert "hunter2" not in text and "key123" not in text


def test_the_ollama_server_is_read_from_ollama_host_as_the_ollama_client_reads_it(monkeypatch):
    pytest.importorskip("langchain")
    from asyncroscopy.agents.graphs.swarm import ollama_host

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert ollama_host() == "http://localhost:11434"
    for given, expected in (("gpu-box", "http://gpu-box:11434"), ("10.0.0.7:11500", "http://10.0.0.7:11500"),
                            ("https://ollama.example/", "https://ollama.example:11434"), ("http://[::1]:11434", "http://[::1]:11434")):
        monkeypatch.setenv("OLLAMA_HOST", given)
        assert ollama_host() == expected, given
