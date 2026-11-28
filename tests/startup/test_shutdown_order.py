"""A stack stops in dependency order: a job device first, given time to make the instrument safe, then what it drives.
On Windows a server is asked to stop (Ctrl+Break) before it is killed."""

from __future__ import annotations

import os
import sys
import time

import pytest
import yaml

from asyncroscopy.core.names import WORKER_STOP_S
from asyncroscopy.utils import process_manager
from asyncroscopy.utils.process_manager import ManagedProcess, ProcessManager
from startup_scripts import run_servers

CHILD = """
import signal, sys, time
log, key, linger = sys.argv[1], sys.argv[2], float(sys.argv[3])
def stop(signum, frame):
    open(log, "a").write(f"{key} asked {time.monotonic()}\\n")
    time.sleep(linger)
    open(log, "a").write(f"{key} done {time.monotonic()}\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
open(log, "a").write(f"{key} up\\n")
while True:
    time.sleep(0.05)
"""


def _managed(key: str, depends_on=()) -> ManagedProcess:
    return ManagedProcess(key, key, process=SimpleProcess(), depends_on=tuple(depends_on))


class SimpleProcess:
    pid = 1

    def poll(self):
        return None


def test_stop_waves_put_what_drives_others_first():
    database, instrument, scan = _managed("database"), _managed("instrument", ["database"]), _managed("scan", ["database"])
    mapper = _managed("mapper", ["instrument", "scan", "database"])
    waves = ProcessManager.stop_waves([database, scan, instrument, mapper])
    assert [[mp.key for mp in wave] for wave in waves] == [["mapper"], ["scan", "instrument"], ["database"]]
    a, b = _managed("a", ["b"]), _managed("b", ["a"])
    assert [[mp.key for mp in w] for w in ProcessManager.stop_waves([a, b])] == [["a", "b"]]  # a cycle stops together


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_job_device_finishes_its_stop_before_the_instrument_is_asked(tmp_path):
    log = tmp_path / "order.log"
    manager = ProcessManager(name="order", state_dir=tmp_path, timeout=3.0)
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    manager.start_process("instrument", "instrument", [sys.executable, str(script), str(log), "instrument", "0"], cwd=tmp_path)
    manager.start_process("mapper", "mapper", [sys.executable, str(script), str(log), "mapper", "1.0"], cwd=tmp_path,
                          depends_on=["instrument"], stop_timeout=5.0)
    deadline = time.monotonic() + 10
    while not (log.exists() and log.read_text(encoding="utf-8").count("up") == 2):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    manager.shutdown_all()
    events = [line.split()[:2] for line in log.read_text(encoding="utf-8").splitlines() if "up" not in line]
    assert events == [["mapper", "asked"], ["mapper", "done"], ["instrument", "asked"], ["instrument", "done"]], events


def test_on_windows_a_server_is_asked_before_it_is_killed(tmp_path, monkeypatch):
    manager = ProcessManager(name="nt", state_dir=tmp_path, timeout=0.1)
    monkeypatch.setattr(process_manager.os, "name", "nt")
    sent, ran = [], []
    monkeypatch.setattr(process_manager.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(process_manager.signal, "CTRL_BREAK_EVENT", 1, raising=False)
    monkeypatch.setattr(process_manager.subprocess, "run", lambda cmd, **kw: ran.append(cmd))
    proc = SimpleProcess()
    proc.pid = 4321
    manager._send_kill_request(proc)
    assert sent == [(4321, 1)] and ran == []
    manager._force_kill(proc)
    assert ran == [["taskkill", "/F", "/T", "/PID", "4321"]]


def test_run_servers_stops_a_device_before_the_devices_it_names(tmp_path):
    config = run_servers.load_config(run_servers.PROJECT_DIR / "configs" / "Spectra300.yaml")
    devices = run_servers.build_devices(config)
    needs = run_servers.stop_dependencies(devices, database=True)
    assert {"instrument", "scan", "stage", "data"} <= set(needs["mapper"]) and "database" in needs["mapper"]
    assert needs["instrument"] == ("database",)
    given = run_servers.stop_dependencies(devices, database=True, given={"instrument": run_servers.instrument_properties(config)})
    assert {"scan", "stage", "data"} <= set(given["instrument"]) and "mapper" not in given["instrument"]  # the Mapper drives it
    assert "instrument" in given["mapper"]
    mapper = next(d for d in devices if d.key == "mapper")
    scan = next(d for d in devices if d.key == "scan")
    assert run_servers.stop_timeout(mapper, needs, 5.0) == pytest.approx(WORKER_STOP_S + 5.0)
    assert run_servers.stop_timeout(scan, needs, 5.0) is None


def test_every_config_keeps_tiled_on_loopback():
    """Tiled runs with --public: no stack serves it beyond this machine unless its config is changed on purpose."""
    for path in sorted((run_servers.PROJECT_DIR / "configs").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw.get("tiled"), dict):
            assert str(raw["tiled"].get("host", "127.0.0.1")) in ("127.0.0.1", "localhost"), path.name


def test_run_llm_passes_allow_remote_bind_only_when_the_config_says_so(monkeypatch):
    from startup_scripts import run_llm

    monkeypatch.setattr(run_llm, "agent_extras_installed", lambda: True)
    monkeypatch.setattr(process_manager, "find_uv", lambda: "uv")

    def command(**extra):
        agent = run_llm.AgentConfig(name="A", transport="streamable-http", http_host="0.0.0.0", http_port=8124, **extra)
        return run_llm.build_command(run_llm.Config(path=run_llm.PROJECT_DIR / "configs" / "gemma-llm.yaml", agent=agent))

    assert "--allow-remote-bind" not in command()
    assert "--allow-remote-bind" in command(allow_remote_bind=True)
    assert run_llm.load_config(run_llm.PROJECT_DIR / "configs" / "gemma-llm.yaml").agent.allow_remote_bind is False
