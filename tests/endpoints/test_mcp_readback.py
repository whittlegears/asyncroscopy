"""The MCP bridge reads a setting back after the command that set it (asyncroscopy.mcp.readback).

The fake device is an old-style server: no action_hints, a valve command that accepts only lower-case "open" and
"close", prints an error for anything else and still returns success, and a get_parameters JSON state reading.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import tango
from fastmcp.tools import ToolResult

from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.mcp.readback import matches

V, S, D = tango.CmdArgType.DevVoid, tango.CmdArgType.DevString, tango.CmdArgType.DevDouble


class OldScope:
    """Commands as an old upstream server offers them: (in type, out type)."""

    commands = {"set_shutters": (S, V), "get_parameters": (V, S), "set_fov": (D, V), "get_fov": (V, D), "set_lamp": (S, V)}

    def __init__(self, name: str) -> None:
        self.shutters, self.fov, self.lamp = "Closed", 1e-6, "off"

    def set_timeout_millis(self, _ms): pass
    def info(self): return SimpleNamespace(dev_class="OldScope")
    def get_attribute_list(self): return []  # no action_hints
    def command_list_query(self):
        return [SimpleNamespace(cmd_name=n, in_type=i, out_type=o, in_type_desc="", out_type_desc="", disp_level=tango.DispLevel.OPERATOR)
                for n, (i, o) in self.commands.items()]

    def set_shutters(self, state):
        if state == "open":
            self.shutters = "Opened"
        elif state == "close":
            self.shutters = "Closed"
        else:
            print(f"Invalid shutter state '{state}'. Use 'open' or 'close'.")  # swallowed: the call still succeeds

    def get_parameters(self): return json.dumps({"vacuum": "Ready", "shutters": self.shutters})
    def set_fov(self, fov): self.fov = fov
    def get_fov(self): return self.fov
    def set_lamp(self, state): self.lamp = state


@pytest.fixture
def scope(monkeypatch):
    db = SimpleNamespace(get_device_exported=lambda pattern: SimpleNamespace(value_string=["lab/oldscope/1"]))
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: db)
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", OldScope)
    server = MCPServer("t", "localhost", 1, needs_approval={}, blocked_classes=[], data_device_address="x/data/1", verbose=False)
    server.setup(print_summary=False)
    return server.tools["OldScope"], server.devices["OldScope"].proxy


def body(result: ToolResult) -> dict:
    return json.loads(result.content[0].text)


def test_swallowed_bad_value_fails_the_call(scope) -> None:
    tools, device = scope
    with pytest.raises(Exception) as raised:  # the trace turns it into the tool error the model reads
        tools["set_shutters"]("Open")
    error = json.loads(str(raised.value)[str(raised.value).index("{"):])
    assert error["error"]["code"] == "setting_not_applied"
    assert error["read_back"]["value"] == "Closed" and error["read_back"]["key"] == "shutters"
    assert device.shutters == "Closed"


def test_good_value_reports_what_it_reads(scope) -> None:
    tools, _ = scope
    report = body(tools["set_shutters"]("open"))["read_back"]
    assert report == {"command": "get_parameters", "value": "Opened", "key": "shutters", "before": "Closed", "requested": "open", "verified": True}


def test_paired_getter_reads_a_number(scope) -> None:
    tools, _ = scope
    report = body(tools["set_fov"](2e-6))["read_back"]
    assert report["command"] == "get_fov" and report["verified"] is True and report["value"] == 2e-6


def test_no_read_back_is_said(scope) -> None:
    tools, _ = scope
    report = body(tools["set_lamp"]("on"))["read_back"]
    assert report["verified"] is False and "get_parameters has no entry for lamp" in report["note"]


@pytest.mark.parametrize("asked, read, expected", [
    ("close", "Closed", True), ("Open", "Closed", False), (1.0, 1.004, True), (1.0, 2.0, False),
    ([1.0, 2.0], [1.0, 2.0, 0.0], True), ("on", True, None), ({"a": 1}, "x", None),
])
def test_matches(asked, read, expected) -> None:
    assert matches(asked, read) is expected
