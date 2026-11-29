"""Every agent endpoint configuration hides at least what the twin's agent endpoint hides, holds every high-risk
command of each class it names in needs_approval, and keeps a trace.

The twin's agent configuration (configs/mcp_dt.yaml) is the one that is exercised every day, so its block
lists are the reference. A configuration for another instrument may block more, never less: the Spectra 300's
used to offer agents the data server's configuration commands and kept no trace. What a configuration holds is
worked out from what each device class declares, the way the agent endpoint does, so a command a class gains
later is checked too: a list written by name held the corrector's old commands and missed its typed correct.
"""

import importlib
import pkgutil
from functools import cache
from pathlib import Path

import pytest
from tango.server import Device

from asyncroscopy.mcp.descriptors import DeviceInfo, describe_command
from asyncroscopy.safety.policy import check_command_entries, hard_blocked, names_command
from asyncroscopy.utils.commands import declared_hints
from startup_scripts.config_schema import read_config

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "configs" / "mcp_dt.yaml"


def _mcp(path: Path) -> dict:
    """The ``mcp`` section of a configuration run_mcp.py starts (one with an ``instrument`` section is a device stack)."""
    raw = read_config(path)  # with its extends: chain merged in, as run_mcp.py reads it
    return {} if "instrument" in raw else raw.get("mcp") or {}


def _agent_configs() -> list[Path]:
    found = []
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        mcp = _mcp(path)
        if mcp and str(mcp.get("endpoint_role", "agent")) == "agent":
            found.append(path)
    return found


def test_the_reference_is_an_agent_configuration():
    assert REFERENCE in _agent_configs()


@cache
def _device_classes() -> dict[str, type]:
    """Every Tango device class asyncroscopy ships (its instruments, data and job devices), by class name."""
    for package in ("instruments", "data", "jobs"):
        root = importlib.import_module(f"asyncroscopy.{package}")
        for module in pkgutil.walk_packages(root.__path__, f"{root.__name__}."):
            if module.name.endswith("__main__"):
                continue
            try:
                importlib.import_module(module.name)
            except (Exception, SystemExit):
                continue
    found, todo = {}, [Device]
    while todo:
        for sub in todo.pop().__subclasses__():
            found.setdefault(sub.__name__, sub)
            todo.append(sub)
    return found


def _held(rules: dict, dev_class: str) -> tuple[set[str], set[str]]:
    """(the commands of ``dev_class`` the rules hold, its high-risk commands that change something), as the agent
    endpoint decides them from the class's declarations."""
    cls = _device_classes().get(dev_class)
    assert cls is not None, f"needs_approval names {dev_class}, which is no device class asyncroscopy ships"
    hints = declared_hints(cls)
    device = DeviceInfo(prefix=dev_class, dev_class=dev_class, hints=hints)
    tools = [describe_command(device, command, overrides={}, routine=None, warnings=[]) for command in hints]
    held = {t.command for t in tools if names_command(rules, dev_class, t.command, t.acts, t.held_risk)}
    high = {t.command for t in tools if t.held_risk == "high" and t.acts and not hard_blocked(dev_class, t.command)}
    return held, high


@pytest.mark.parametrize("path", _agent_configs(), ids=lambda p: p.name)
def test_agent_configuration_holds_at_least_what_the_twin_holds(path):
    reference, mcp = _mcp(REFERENCE), _mcp(path)
    missing_classes = set(reference.get("blocked_classes") or []) - set(mcp.get("blocked_classes") or [])
    assert not missing_classes, f"{path.name} offers agents the classes {sorted(missing_classes)}"
    held, wanted = check_command_entries(mcp.get("needs_approval") or {}), check_command_entries(reference.get("needs_approval") or {})
    for device_class in (c for c in wanted if not c.startswith("@")):  # device-kind keys: tests/endpoints/test_old_servers.py
        missing = _held(wanted, device_class)[0] - _held(held, device_class)[0]
        assert not missing, f"{path.name} runs {device_class} commands {sorted(missing)} without a person's approval"


@pytest.mark.parametrize("path", _agent_configs(), ids=lambda p: p.name)
def test_agent_configuration_holds_every_high_risk_command_of_each_class_it_names(path):
    rules = check_command_entries(_mcp(path).get("needs_approval") or {})
    for device_class in (c for c in rules if c != "*" and not c.startswith("@")):
        held, high = _held(rules, device_class)
        assert high <= held, f"{path.name} holds some {device_class} commands but runs {sorted(high - held)} at once"


def test_a_list_by_name_that_misses_a_command_the_class_gained_is_caught():
    old = {"DigitalTwinCorrector": ["correct_aberration", "measure_c1a1", "acquire_tableau"]}
    held, high = _held(old, "DigitalTwinCorrector")
    assert {"correct", "measure_aberrations"} <= high - held


@pytest.mark.parametrize("path", _agent_configs(), ids=lambda p: p.name)
def test_agent_configuration_keeps_a_trace(path):
    mcp = _mcp(path)
    assert str(mcp.get("trace") or "").strip(), f"{path.name} writes no trace of agent tool calls"
    assert str(mcp.get("endpoint_role", "")) == "agent", f"{path.name} should state endpoint_role: agent"
