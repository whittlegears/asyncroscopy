"""The MCP bridge reads a setting back after the command that set it (asyncroscopy.mcp.readback).

The fake device is an old-style server: no action_hints, a valve command that accepts only lower-case "open" and
"close", prints an error for anything else and still returns success, a get_parameters JSON state reading, and
getters that copy the old upstream server's ways: a shift getter that reads [0, 0] outside one optical mode, a
current getter that measures, a shift that reads back float dust, an unblank that does nothing.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import tango
from fastmcp import Client
from fastmcp.tools import ToolResult

from asyncroscopy.agents.mcp_tools import result_text
from asyncroscopy.mcp import action_space, readback
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.mcp.readback import find_key, matches

V, S, D, A = tango.CmdArgType.DevVoid, tango.CmdArgType.DevString, tango.CmdArgType.DevDouble, tango.CmdArgType.DevVarDoubleArray


class OldScope:
    """Commands as an old upstream server offers them: (in type, out type)."""

    commands = {"set_shutters": (S, V), "get_parameters": (V, S), "set_fov": (D, V), "get_fov": (V, D), "set_lamp": (S, V),
                "set_door": (S, V), "set_tilt_shift": (A, V), "get_tilt_shift": (V, A), "set_offset_shift": (A, V), "get_offset_shift": (V, A),
                "set_probe_current": (D, V), "get_probe_current": (V, D), "unblank_beam": (V, V), "auto_focus": (V, V)}

    def __init__(self, name: str) -> None:
        self.shutters, self.fov, self.lamp, self.door, self.pending = "Closed", 1e-6, "off", "Closed", None
        self.tilt_shift, self.offset_shift, self.blanked, self.reads = [0.0, 0.0], [0.0, 0.0], True, 0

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

    def get_parameters(self):
        self.reads += 1
        if self.pending is not None and self.reads >= 3:  # the door opens after the call returns: seen from the third read
            self.door, self.pending = self.pending, None
        return json.dumps({"vacuum": "Ready", "shutters": self.shutters, "door": self.door, "beam_blanker": self.blanked})

    def set_fov(self, fov): self.fov = fov
    def get_fov(self): return self.fov
    def set_lamp(self, state): self.lamp = state
    def set_door(self, state): self.pending = "Opened"
    def set_tilt_shift(self, value): self.tilt_shift = list(value)
    def get_tilt_shift(self): return [0.0, 0.0]  # like get_diffraction_shift outside the Diffraction optical mode
    def set_offset_shift(self, value): self.offset_shift = list(value)
    def get_offset_shift(self): return [v + 1.2e-17 for v in self.offset_shift]  # float dust
    def set_probe_current(self, value): pass
    def get_probe_current(self): return 0.0  # a measurement, with the screen out
    def unblank_beam(self): pass  # swallowed
    def auto_focus(self): pass


@pytest.fixture
def server(monkeypatch):
    db = SimpleNamespace(get_device_exported=lambda pattern: SimpleNamespace(value_string=["lab/oldscope/1"]))
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: db)
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", OldScope)
    monkeypatch.setattr(readback, "SETTLE_S", 0.0)
    server = MCPServer("t", "localhost", 1, needs_approval={}, blocked_classes=[], data_device_address="x/data/1", verbose=False)
    server.setup(print_summary=False)
    return server


@pytest.fixture
def scope(server):
    return server.tools["OldScope"], server.devices["OldScope"].proxy


def body(result: ToolResult) -> dict:
    return json.loads(result.content[0].text)


def error_of(raised) -> dict:
    return json.loads(str(raised.value)[str(raised.value).index("{"):])


def test_swallowed_bad_value_fails_the_call(scope) -> None:
    tools, device = scope
    with pytest.raises(Exception) as raised:  # the trace turns it into the tool error the model reads
        tools["set_shutters"]("Open")
    error = error_of(raised)
    assert error["error"]["code"] == "setting_not_applied"
    assert error["read_back"]["value"] == "Closed" and error["read_back"]["key"] == "shutters"
    assert "another spelling or case" in error["error"]["message"] and "tool description" not in error["error"]["message"]
    assert device.shutters == "Closed"


def test_good_value_reports_what_it_reads(scope) -> None:
    tools, _ = scope
    report = body(tools["set_shutters"]("open"))["read_back"]
    assert report == {"command": "get_parameters", "value": "Opened", "key": "shutters", "before": "Closed", "requested": "open", "verified": True}


def test_setting_applied_after_the_call_returns_is_read_again(scope) -> None:
    tools, _ = scope
    report = body(tools["set_door"]("open"))["read_back"]
    assert report["verified"] is True and report["value"] == "Opened"


def test_paired_getter_reads_a_number(scope) -> None:
    tools, _ = scope
    report = body(tools["set_fov"](2e-6))["read_back"]
    assert report["command"] == "get_fov" and report["verified"] is True and report["value"] == 2e-6


def test_paired_getter_that_cannot_see_the_setting_does_not_fail(scope) -> None:
    tools, device = scope
    report = body(tools["set_tilt_shift"]([1e-9, 0.0]))["read_back"]
    assert device.tilt_shift == [1e-9, 0.0]
    assert report["verified"] is False and "may not show this setting" in report["note"]


def test_measuring_getter_does_not_fail(scope) -> None:
    tools, _ = scope
    report = body(tools["set_probe_current"](50.0))["read_back"]
    assert report["verified"] is False and "measure" in report["note"]


def test_reset_to_zero_with_float_dust_does_not_fail(scope) -> None:
    tools, _ = scope
    report = body(tools["set_offset_shift"]([0.0, 0.0]))["read_back"]
    assert report["verified"] is False and "could not be compared" in report["note"]


def test_no_read_back_is_said(scope) -> None:
    tools, _ = scope
    report = body(tools["set_lamp"]("on"))["read_back"]
    assert report["verified"] is False and "get_parameters has no entry for lamp" in report["note"]


def test_state_change_without_a_value_says_it_is_not_verified(scope) -> None:
    tools, device = scope
    reads = device.reads
    report = body(tools["unblank_beam"]())["read_back"]
    assert report["verified"] is False and "not show the setting was applied" in report["note"] and device.reads == reads


def test_routine_without_a_value_is_not_read_back(scope) -> None:
    tools, device = scope
    reads = device.reads
    result = tools["auto_focus"]()
    assert not isinstance(result, ToolResult) and device.reads == reads


def test_reads_are_in_the_trace(server) -> None:
    events = []
    server.trace = SimpleNamespace(record=lambda *a, **k: events.append(k))
    server.tools["OldScope"]["set_shutters"]("open")
    assert [r["command"] for r in events[-1]["read_back"]] == ["get_parameters", "get_parameters"]


def test_through_fastmcp_the_result_and_the_read_back_reach_their_readers(server) -> None:
    name = next(t.name for t in server.descriptors.values() if t.command == "set_fov")

    async def call():
        async with Client(server.mcp) as client:
            schema = next(t.input_schema for t in await client.list_tools() if t.name == name)
            return await client.call_tool(name, {next(iter(schema["properties"])): 3e-6})

    result = asyncio.run(call())
    assert action_space.structured(result) is None  # a DevVoid setter gives None, as without read-back
    assert json.loads(result_text(result))["read_back"]["verified"] is True


@pytest.mark.parametrize("asked, read, expected", [
    ("close", "Closed", True), ("Open", "Closed", False), (1.0, 1.004, True), (1.0, 2.0, False),
    ([1.0, 2.0], [1.0, 2.0, 0.0], True), ("on", True, None), ({"a": 1}, "x", None),
    ("in", "Invalid", False), ("c", "Closed", False), ("image", "Imaging", True),
    ([0.0, 0.0], [1e-12, -3e-13], None), (0.0, 1e-15, None), ([1e-9, 0.0], [1e-9, 1e-15], True), (0.0, 0.0, True),
])
def test_matches(asked, read, expected) -> None:
    assert matches(asked, read) is expected


def test_declared_values_match_another_word() -> None:
    assert matches("out", "Retracted", {"out": "Retracted"}) is True and matches("out", "Retracted") is False


def test_find_key_takes_only_the_exact_subject() -> None:
    assert find_key({"image_shift": 1, "diffraction_shift": 2}, ["shift"]) == (None, ["image_shift", "diffraction_shift"])
    assert find_key({"image_shift": 1, "shift": 2}, ["shift"]) == ("shift", [])


class ShiftScope(OldScope):
    """An old server with an image shift: a setter and its getter, and an aim command that takes a stage position."""

    commands = {**OldScope.commands, "set_image_shift": (A, V), "get_image_shift": (V, A), "aim_image_shift": (A, A)}

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.image_shift = [0.0, 0.0]

    def set_image_shift(self, value): self.image_shift = list(value)
    def get_image_shift(self): return list(self.image_shift)
    def aim_image_shift(self, position):
        self.image_shift = [position[0] - 1e-6, position[1]]  # the shift that centres the image there, not the position
        return list(self.image_shift)


@pytest.fixture
def shifts(monkeypatch):
    db = SimpleNamespace(get_device_exported=lambda pattern: SimpleNamespace(value_string=["lab/oldscope/1"]))
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: db)
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", ShiftScope)
    monkeypatch.setattr(readback, "SETTLE_S", 0.0)
    server = MCPServer("t", "localhost", 1, needs_approval={}, blocked_classes=[], data_device_address="x/data/1", verbose=False)
    server.setup(print_summary=False)
    return server


def test_an_image_shift_is_read_back_and_an_aim_is_said_to_be_not_verified(shifts) -> None:
    tools, roles = shifts.tools["OldScope"], {t.command: t.action_role for t in shifts.descriptors.values()}
    assert roles["set_image_shift"] == roles["aim_image_shift"] == "optics.shift" and roles["get_image_shift"] == "optics.read"
    report = body(tools["set_image_shift"]([2e-9, -1e-9]))["read_back"]
    assert report["command"] == "get_image_shift" and report["verified"] is True and report["value"] == [2e-9, -1e-9]
    aimed = body(tools["aim_image_shift"]([3e-6, 0.0]))["read_back"]  # its argument is no image shift: never compared
    assert aimed["verified"] is False and "does not set image shift to the value it is given" in aimed["note"]
