"""Checks the bridge makes before a device call, for device servers too old to make them (asyncroscopy.mcp.components.preconditions).

The fake devices act like the upstream servers of 2026-11-28 (pycroscopy/asyncroscopy 06937bd): no action_hints, a
valve command that prints "Invalid valve state" for any word but "open" or "close" and still returns, and
acquisitions that save detector noise when the column valves are closed. The class names are made up on purpose.
"""

import json
from types import SimpleNamespace

import pytest
import tango
from fastmcp.exceptions import ToolError

from asyncroscopy.mcp.descriptors import argument_problem, with_config_args
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.routines.beam import beam_path_blocked

T = tango.CmdArgType
OLD_COMMANDS = {  # name: (in type, out type)
    "set_column_valves": (T.DevString, T.DevVoid),
    "get_parameters": (T.DevVoid, T.DevString),
    "acquire_scanned_image": (T.DevVarStringArray, T.DevString),
}
VALVE_HINTS = {"OldScope.set_column_valves": {"args": [{"name": "state", "enum": ["open", "close"]}]}}


class OldScope:
    """Like upstream AutoScriptMicroscope: valve state is case-sensitive, and a wrong word is only printed."""

    def __init__(self, valves: str = "Closed") -> None:
        self.valves, self.calls, self.printed = valves, [], []

    def set_column_valves(self, state):
        self.calls.append(("set_column_valves", state))
        if state == "open":
            self.valves = "Opened"
        elif state == "close":
            self.valves = "Closed"
        else:
            self.printed.append(f"Invalid valve state '{state}'. Use 'open' or 'close'.")

    def get_parameters(self):
        return json.dumps({"column_valves": self.valves, "beam_stopper": "Retracted", "projector_mode": "Diffraction"})

    def acquire_scanned_image(self, detectors):
        self.calls.append(("acquire_scanned_image", list(detectors)))
        return "scan_old.h5"


class OldDetector:
    """A detector device with its own acquisition and no state reading of its own."""

    def __init__(self) -> None:
        self.calls = []

    def acquire_spectrum(self):
        self.calls.append("acquire_spectrum")
        return "spectrum_old.h5"


class Proxy:
    """A DeviceProxy in front of one fake device, with no action_hints attribute."""

    def __init__(self, cls: str, device, commands: dict) -> None:
        self.cls, self.device, self.commands = cls, device, commands

    def set_timeout_millis(self, millis):
        pass

    def info(self):
        return SimpleNamespace(dev_class=self.cls)

    def get_attribute_list(self):
        return ["State", "Status"]

    def command_list_query(self):
        return [SimpleNamespace(cmd_name=n, in_type=i, out_type=o, in_type_desc="", out_type_desc="", disp_level=tango.DispLevel.OPERATOR)
                for n, (i, o) in self.commands.items()]

    def __getattr__(self, name):
        return getattr(self.device, name)


def serve(monkeypatch, tmp_path, proxies: dict, role: str = "agent", **kwargs) -> MCPServer:
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: SimpleNamespace(
        get_device_exported=lambda pattern: SimpleNamespace(value_string=list(proxies))))
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda name: proxies[name])
    server = MCPServer("t", "localhost", 1, needs_approval={}, blocked_classes=[], data_device_address="", endpoint_role=role,
                       verbose=False, permissions_file=str(tmp_path / "permissions.json"), **kwargs)
    server.setup(print_summary=False)
    monkeypatch.setattr(server.data, "tiled_node", lambda key, hints=True: None)  # no Tiled here: the key comes back as it is
    return server


def test_a_wrong_valve_word_is_refused_before_an_old_server_can_print_invalid_and_report_success(monkeypatch, tmp_path):
    scope = OldScope()
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)}, argument_hints=VALVE_HINTS)
    set_valves = server.tools["OldScope"]["set_column_valves"]
    with pytest.raises(ToolError, match=r"'Open' is not one of 'open', 'close'.*argument_hints.*nothing was sent"):
        set_valves("Open")
    assert scope.calls == [] and scope.printed == []  # the device never saw it
    set_valves("open")
    assert scope.valves == "Opened"
    schema = server.registered["OldScope_set_column_valves"].parameters
    assert schema["properties"]["arg"]["enum"] == ["open", "close"]  # the model sees the words before it calls


def test_without_the_hints_the_old_failure_comes_back(monkeypatch, tmp_path):
    scope = OldScope()
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)})
    server.tools["OldScope"]["set_column_valves"]("Open")
    assert scope.printed and scope.valves == "Closed"  # what happened on 2026-11-28: printed, "success", still closed


def test_an_acquisition_with_closed_valves_is_refused_and_acquires_nothing(monkeypatch, tmp_path):
    scope = OldScope(valves="Closed")
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)})
    with pytest.raises(ToolError, match=r"column valves Closed: no beam reaches the sample.*nothing acquired"):
        server.tools["OldScope"]["acquire_scanned_image"](["haadf"])
    assert scope.calls == []
    scope.valves = "Opened"
    assert server.tools["OldScope"]["acquire_scanned_image"](["haadf"]).structured_content == {"result": "scan_old.h5"}


def test_a_detector_without_a_state_reading_is_checked_against_the_instrument_that_has_one(monkeypatch, tmp_path):
    scope, detector = OldScope(valves="Closed"), OldDetector()
    server = serve(monkeypatch, tmp_path, {
        "lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS),
        "lab/spec/1": Proxy("OldDetector", detector, {"acquire_spectrum": (T.DevVoid, T.DevString)}),
    })
    with pytest.raises(ToolError, match="OldScope_get_parameters"):
        server.tools["OldDetector"]["acquire_spectrum"]()
    assert detector.calls == []


def test_the_blocking_keys_and_the_state_command_come_from_the_config(monkeypatch, tmp_path):
    class Diffractometer:
        calls = []

        def read_status(self):
            return json.dumps({"shutter": "Shut"})

        def acquire_pattern(self):
            self.calls.append("acquire_pattern")
            return "pattern.h5"

    device = Diffractometer()
    commands = {"read_status": (T.DevVoid, T.DevString), "acquire_pattern": (T.DevVoid, T.DevString)}
    server = serve(monkeypatch, tmp_path, {"lab/xrd/1": Proxy("Xrd", device, commands)},
                   beam_path={"state_command": "read_status", "blocked_when": {"shutter": ["shut"]}})
    with pytest.raises(ToolError, match="shutter Shut"):
        server.tools["Xrd"]["acquire_pattern"]()
    assert device.calls == []
    with pytest.raises(ValueError, match="mcp.beam_path takes"):
        MCPServer("t", "localhost", 1, needs_approval={}, blocked_classes=[], data_device_address="", verbose=False,
                  database=SimpleNamespace(get_device_exported=lambda p: SimpleNamespace(value_string=[])), beam_path={"state": "x"})


def test_an_unreadable_state_does_not_stop_an_acquisition_and_the_operator_is_not_checked(monkeypatch, tmp_path):
    scope = OldScope(valves="Closed")
    operator = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)}, role="operator")
    assert operator.tools["OldScope"]["acquire_scanned_image"](["haadf"]).structured_content == {"result": "scan_old.h5"}  # a dark frame on purpose
    agent = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)})
    monkeypatch.setattr(scope, "get_parameters", lambda: (_ for _ in ()).throw(TimeoutError("busy")))
    assert agent.tools["OldScope"]["acquire_scanned_image"](["haadf"]).structured_content == {"result": "scan_old.h5"}


def test_config_args_never_replace_what_a_device_declares_and_ranges_are_checked_per_element():
    declared = {"set_column_valves": {"args": [{"name": "state", "enum": ["opened"]}]}}
    merged = with_config_args(declared, "OldScope", "OldScope", ["set_column_valves", "set_fov"],
                              {"OldScope.*": {"args": [{"name": "x", "min": 0}]}})
    assert merged["set_column_valves"] == declared["set_column_valves"] and merged["set_fov"]["args_source"] == "config"
    position = {"args": [{"name": "position", "min": [-1, -30], "max": [1, 30]}]}
    assert argument_problem({"position": [0.5, 40]}, position) == "position (element 1) 40 is outside -30..30"
    assert argument_problem({"arg": [0.5, 10]}, position) is None
    assert beam_path_blocked({"beam_stopper": "Inserted"}) and beam_path_blocked({"beam_stopper": "Retracted"}) is None


def test_the_spectra_config_reaches_the_server_and_refuses_the_word_of_2026_11_28(monkeypatch, tmp_path):
    """configs/mcp.yaml through the launcher's command line, as the hardware bridge starts (no server is started)."""
    import importlib.util
    import sys
    from pathlib import Path

    from asyncroscopy.mcp import mcp_server

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("launcher_run_mcp_preconditions", root / "startup_scripts" / "run_mcp.py")
    run_mcp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run_mcp
    spec.loader.exec_module(run_mcp)
    command = run_mcp.build_command(run_mcp.load_config(root / "configs" / "mcp.yaml"))
    args = mcp_server.parse_args(command[command.index("asyncroscopy.mcp.mcp_server") + 1:])
    hints, beam_path = json.loads(args.argument_hints_json), json.loads(args.beam_path_json)
    assert beam_path["blocked_when"]["column_valves"] == ["Closed"]
    scope = OldScope()
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("AutoScriptMicroscope", scope, OLD_COMMANDS)},
                   argument_hints=hints, beam_path=beam_path)
    with pytest.raises(ToolError, match="'Open' is not one of"):
        server.tools["AutoScriptMicroscope"]["set_column_valves"]("Open")
    with pytest.raises(ToolError, match="column valves Closed"):
        server.tools["AutoScriptMicroscope"]["acquire_scanned_image"](["haadf"])
    assert scope.calls == []
