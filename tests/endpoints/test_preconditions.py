"""Checks the bridge makes before a device call, for device servers too old to make them (asyncroscopy.mcp.components.preconditions).

The fake devices act like the upstream servers of 2026-11-28 (pycroscopy/asyncroscopy 06937bd): no action_hints, a
valve command that prints "Invalid valve state" for any word but "open" or "close" and still returns, and
acquisitions that save detector noise when the column valves are closed. The class names are made up on purpose,
except where a shipped config is read.
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import tango
from fastmcp import Client
from fastmcp.exceptions import ToolError

from asyncroscopy.mcp.components.preconditions import check_acquisition_time, check_beam_path
from asyncroscopy.mcp.descriptors import argument_problem, with_config_args
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.routines.beam import beam_path_blocked

ROOT = Path(__file__).resolve().parents[2]
T = tango.CmdArgType
OLD_COMMANDS = {  # name: (in type, out type)
    "set_column_valves": (T.DevString, T.DevVoid),
    "get_parameters": (T.DevVoid, T.DevString),
    "acquire_scanned_image": (T.DevVarStringArray, T.DevString),
    "acquire_camera_image": (T.DevVoid, T.DevString),
}
VALVE_HINTS = {"OldScope.set_column_valves": {"args": [{"name": "state", "enum": ["open", "close"]}]}}


class OldScope:
    """Like upstream AutoScriptMicroscope: valve state is case-sensitive, and a wrong word is only printed."""

    def __init__(self, valves: str = "Closed", **state) -> None:
        self.valves, self.calls, self.printed = valves, [], []
        self.state = {"beam_stopper": "Retracted", "projector_mode": "Diffraction", **state}

    def set_column_valves(self, state):
        self.calls.append(("set_column_valves", state))
        if state == "open":
            self.valves = "Opened"
        elif state == "close":
            self.valves = "Closed"
        else:
            self.printed.append(f"Invalid valve state '{state}'. Use 'open' or 'close'.")

    def get_parameters(self):
        return json.dumps({"column_valves": self.valves, **self.state})

    def acquire_scanned_image(self, detectors):
        self.calls.append(("acquire_scanned_image", list(detectors)))
        return "scan_old.h5"

    def acquire_camera_image(self):
        self.calls.append(("acquire_camera_image",))
        return "camera_old.h5"


class OldDetector:
    """A device with its own acquisition and, unless given one, no state reading of its own."""

    def __init__(self, state: dict | None = None) -> None:
        self.calls, self.state = [], state

    def acquire_spectrum(self):
        self.calls.append("acquire_spectrum")
        return "spectrum_old.h5"

    def get_parameters(self):
        return json.dumps(self.state)


DETECTOR_COMMANDS = {"acquire_spectrum": (T.DevVoid, T.DevString)}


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
    kwargs.setdefault("needs_approval", {})
    server = MCPServer("t", "localhost", 1, blocked_classes=[], data_device_address="", endpoint_role=role,
                       verbose=False, permissions_file=str(tmp_path / "permissions.json"), **kwargs)
    server.setup(print_summary=False)
    monkeypatch.setattr(server.data, "tiled_node", lambda key, hints=True: None)  # no Tiled here: the key comes back as it is
    return server


def shipped(name: str) -> tuple[dict, dict | None, str]:
    """(argument_hints, beam_path, endpoint_role) of a shipped endpoint config, through the launcher's command line."""
    from asyncroscopy.mcp import mcp_server

    spec = importlib.util.spec_from_file_location("launcher_run_mcp_preconditions", ROOT / "startup_scripts" / "run_mcp.py")
    run_mcp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run_mcp
    spec.loader.exec_module(run_mcp)
    command = run_mcp.build_command(run_mcp.load_config(ROOT / "configs" / name))
    args = mcp_server.parse_args(command[command.index("asyncroscopy.mcp.mcp_server") + 1:])
    return json.loads(args.argument_hints_json), json.loads(args.beam_path_json) if args.beam_path_json else None, args.endpoint_role


def text(result) -> str:
    return " ".join(getattr(c, "text", "") for c in result.content)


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


def test_without_the_hints_the_device_sees_the_bad_word_and_the_read_back_catches_it(monkeypatch, tmp_path):
    scope = OldScope()
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)})
    with pytest.raises((ToolError, RuntimeError), match=r"setting_not_applied.*still reads 'Closed'"):
        server.tools["OldScope"]["set_column_valves"]("Open")
    assert scope.printed and scope.valves == "Closed"  # 2026-11-28: printed, "success", still closed; now not hidden


@pytest.mark.parametrize("role", ["agent", "operator"])
def test_an_acquisition_with_closed_valves_is_refused_on_every_endpoint_and_says_how_to_clear_it(monkeypatch, tmp_path, role):
    scope = OldScope(valves="Closed")
    remedy = {"blocked_when": {"column_valves": {"values": ["closed"], "reason": "valves shut", "remedy": "open them first"}}}
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)}, role=role, beam_path=remedy)
    with pytest.raises(ToolError, match=r"column valves Closed: valves shut; open them first \(OldScope_get_parameters\); nothing acquired"):
        server.tools["OldScope"]["acquire_scanned_image"](["haadf"])
    assert scope.calls == []
    scope.valves = "Opened"
    assert server.tools["OldScope"]["acquire_scanned_image"](["haadf"]).structured_content == {"result": "scan_old.h5"}


def test_only_a_related_device_is_read_for_an_acquisition(monkeypatch, tmp_path):
    scope, spm, spectrometer = OldScope(valves="Closed"), OldDetector(), OldDetector(state={"gain": 1})
    commands = {**DETECTOR_COMMANDS, "get_parameters": (T.DevVoid, T.DevString)}
    server = serve(monkeypatch, tmp_path, {
        "lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS),
        "lab/spm/1": Proxy("Spm", spm, DETECTOR_COMMANDS),
        "lab/spec/1": Proxy("Spectrometer", spectrometer, commands),
    }, beam_path={"state_from": {"Spectrometer.*": "OldScope"}})
    # An instrument on no beam line of the microscope: not refused by its valves, and told it was not checked.
    result = server.tools["Spm"]["acquire_spectrum"]()
    assert spm.calls == ["acquire_spectrum"] and "beam path not checked" in text(result) and "state_from" in text(result)
    # A detector with a state reading of its own that has no valve key: the related microscope is read too.
    with pytest.raises(ToolError, match=r"column valves Closed.*OldScope_get_parameters"):
        server.tools["Spectrometer"]["acquire_spectrum"]()
    assert spectrometer.calls == []


def test_a_rule_limited_to_some_tools_does_not_refuse_the_others(monkeypatch, tmp_path):
    scope = OldScope(valves="Opened", beam_stopper="Inserted")
    stopper = {"blocked_when": {"beam_stopper": {"values": ["inserted"], "tools": ["*.acquire_scanned_image"]}}}
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)}, beam_path=stopper)
    assert server.tools["OldScope"]["acquire_camera_image"]().structured_content == {"result": "camera_old.h5"}  # diffraction with the stopper
    with pytest.raises(ToolError, match="beam stopper Inserted"):
        server.tools["OldScope"]["acquire_scanned_image"](["haadf"])
    assert beam_path_blocked({"beam_stopper": "Inserted", "screen": "Inserted"}) is None  # the packaged default is closed valves only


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


def test_a_state_that_cannot_be_judged_lets_the_acquisition_run_and_the_reply_says_so(monkeypatch, tmp_path):
    scope = OldScope(valves="Closed")
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)})
    for reading, said in ((lambda: (_ for _ in ()).throw(TimeoutError("busy")), "busy"), (lambda: json.dumps(["Closed"]), "not a JSON object")):
        monkeypatch.setattr(scope, "get_parameters", reading)
        result = server.tools["OldScope"]["acquire_scanned_image"](["haadf"])
        assert result.structured_content == {"result": "scan_old.h5"} and said in text(result) and "beam path not checked" in text(result)


def test_config_args_never_replace_what_a_device_declares_and_ranges_are_checked_per_element():
    declared = {"set_column_valves": {"args": [{"name": "state", "enum": ["opened"]}]}}
    merged = with_config_args(declared, "OldScope", "OldScope", ["set_column_valves", "set_fov"],
                              {"OldScope.*": {"args": [{"name": "x", "min": 0}]}})
    assert merged["set_column_valves"] == declared["set_column_valves"] and merged["set_fov"]["args_source"] == "config"
    position = {"args": [{"name": "position", "min": [-1, -30], "max": [1, 30]}]}
    assert argument_problem({"position": [0.5, 40]}, position) == "position (element 1) 40 is outside -30..30"
    assert argument_problem({"arg": [0.5, 10]}, position) is None
    words = {"args": [{"name": "position", "enum": ["in", "out"]}]}
    assert argument_problem({"position": "In"}, words) and argument_problem({"position": "In"}, {"args": [{**words["args"][0], "ignore_case": True}]}) is None


def test_a_refused_word_is_refused_before_a_person_is_asked_to_approve_it(monkeypatch, tmp_path):
    scope = OldScope()
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("OldScope", scope, OLD_COMMANDS)}, argument_hints=VALVE_HINTS,
                   needs_approval={"OldScope": ["set_column_valves"]})

    async def call(arg):
        async with Client(server.mcp) as client:
            return await client.call_tool("OldScope_set_column_valves", {"arg": arg}, raise_on_error=False)

    refused = asyncio.run(call("Open"))
    assert "'Open' is not one of" in text(refused) and refused.structured_content["status"] == "refused"
    assert server.permissions.store.pending() == []  # nobody is asked to approve a call that would be refused
    asyncio.run(call("open"))
    assert len(server.permissions.store.pending()) == 1 and scope.calls == []  # a good word waits for the person


@pytest.mark.parametrize("config", ["mcp.yaml", "mcp_operator.yaml"])
def test_every_spectra_endpoint_refuses_the_word_of_2026_11_28_and_a_closed_column(monkeypatch, tmp_path, config):
    """Each shipped endpoint config of the stack through the launcher's command line (no server is started)."""
    hints, beam_path, role = shipped(config)
    scope = OldScope(is_accelerator_on=True)
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("AutoScriptMicroscope", scope, OLD_COMMANDS)},
                   role=role, argument_hints=hints, beam_path=beam_path)
    with pytest.raises(ToolError, match="'Open' is not one of"):
        server.tools["AutoScriptMicroscope"]["set_column_valves"]("Open")
    with pytest.raises(ToolError, match="column valves Closed.*set_column_valves 'open'"):
        server.tools["AutoScriptMicroscope"]["acquire_scanned_image"](["haadf"])
    scope.valves, scope.state["is_accelerator_on"] = "Opened", False
    with pytest.raises(ToolError, match="is accelerator on False"):
        server.tools["AutoScriptMicroscope"]["acquire_scanned_image"](["haadf"])
    assert scope.calls == []
    scope.state.update(is_accelerator_on=True, beam_stopper="Inserted")  # diffraction with the stopper is not refused
    assert server.tools["AutoScriptMicroscope"]["acquire_camera_image"]().structured_content == {"result": "camera_old.h5"}


@pytest.mark.parametrize("valves", ["NotAllowed", "Moving"])  # AutoScript's interlocked closed state, and a word nobody listed
def test_valves_that_are_not_opened_are_refused_by_the_shipped_rule_and_the_packaged_default(monkeypatch, tmp_path, valves):
    assert beam_path_blocked({"column_valves": valves}) and beam_path_blocked({"column_valves": "Opened"}) is None
    hints, beam_path, role = shipped("mcp.yaml")
    scope = OldScope(valves=valves, is_accelerator_on=True)
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("AutoScriptMicroscope", scope, OLD_COMMANDS)},
                   role=role, argument_hints=hints, beam_path=beam_path)
    with pytest.raises(ToolError, match=f"column valves {valves}: column valves that are not opened"):
        server.tools["AutoScriptMicroscope"]["acquire_scanned_image"](["haadf"])
    assert scope.calls == []
    with pytest.raises(ValueError, match="one of values and open_when"):
        check_beam_path({"blocked_when": {"column_valves": {"values": ["closed"], "open_when": ["opened"]}}})


def test_a_corrector_is_related_to_the_microscope_by_its_kind_whatever_its_class(monkeypatch, tmp_path):
    class OldCorrector:
        calls = []

        def correct_aberration(self, which):
            return "ok"

        def acquire_ronchigram(self):
            self.calls.append("acquire_ronchigram")
            return "ronchigram.h5"

    hints, beam_path, role = shipped("mcp.yaml")
    scope, corrector = OldScope(valves="Closed", is_accelerator_on=True), OldCorrector()
    commands = {"correct_aberration": (T.DevString, T.DevString), "acquire_ronchigram": (T.DevVoid, T.DevString)}
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("AutoScriptMicroscope", scope, OLD_COMMANDS),
                                           "lab/corrector/1": Proxy("CORRECTOR", corrector, commands)},
                   role="operator", argument_hints=hints, beam_path=beam_path)
    assert server.devices["CORRECTOR"].corrector
    with pytest.raises(ToolError, match=r"column valves Closed.*AutoScriptMicroscope_get_parameters"):
        server.tools["CORRECTOR"]["acquire_ronchigram"]()
    assert corrector.calls == []


class ScreenScope(OldScope):
    """An old microscope with a screen it reads as Inserted or Retracted, and valves the vacuum may hold shut."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.state["screen"] = "Inserted"

    def set_screen(self, position):
        self.state["screen"] = "Inserted" if position.lower().startswith("in") else "Retracted"

    def set_column_valves(self, state):
        if self.valves != "NotAllowed":
            super().set_column_valves(state)


def test_the_config_gives_the_words_a_state_reads_back_as_and_why_valves_stay_shut(monkeypatch, tmp_path):
    from asyncroscopy.mcp import readback

    monkeypatch.setattr(readback, "SETTLE_S", 0.0)
    hints, beam_path, role = shipped("mcp.yaml")
    scope = ScreenScope(valves="NotAllowed")
    server = serve(monkeypatch, tmp_path, {"lab/scope/1": Proxy("AutoScriptMicroscope", scope, {**OLD_COMMANDS, "set_screen": (T.DevString, T.DevVoid)})},
                   role="operator", argument_hints=hints, beam_path=beam_path)
    reply = json.loads(text(server.tools["AutoScriptMicroscope"]["set_screen"]("out")))
    assert reply["read_back"]["verified"] is True and reply["read_back"]["value"] == "Retracted"  # 'out' reads back as Retracted
    with pytest.raises((ToolError, RuntimeError), match="vacuum interlock may forbid opening") as refused:
        server.tools["AutoScriptMicroscope"]["set_column_valves"]("open")
    assert "another spelling" not in str(refused.value)


def test_config_args_only_narrow_what_a_device_or_attribute_declares():
    declared = {"set_exposure_time": {"args": [{"name": "value", "units": "s", "min": 1e-6, "max": 5.0}], "role": "setting.set"}}
    wider = with_config_args(declared, "Gatan", "EELS", ["set_exposure_time"], {"Gatan.set_*": {"args": [{"name": "value", "min": 0.0, "max": 10.0}]}})
    assert wider == declared  # a wider range changes nothing
    narrow = with_config_args(declared, "Gatan", "EELS", ["set_exposure_time"], {"EELS_set_exposure_time": {"args": [{"name": "value", "min": 0.0, "max": 2.0}]}})
    assert narrow["set_exposure_time"]["args"] == [{"name": "value", "units": "s", "min": 1e-6, "max": 2.0}]
    assert narrow["set_exposure_time"]["args_source"] == "config" and narrow["set_exposure_time"]["role"] == "setting.set"
    words = {"set_mode": {"args": [{"name": "mode", "enum": ["a", "b", "c"]}]}}
    assert with_config_args(words, "X", "X", ["set_mode"], {"X.*": {"args": [{"name": "mode", "enum": ["b", "z"]}]}})["set_mode"]["args"][0]["enum"] == ["b"]
    readback_only = with_config_args({}, "X", "X", ["set_screen"], {"X.set_screen": {"readback": {"values": {"out": "Retracted"}}}})
    assert readback_only["set_screen"] == {"readback": {"values": {"out": "Retracted"}}}


def test_config_enum_words_compare_without_case_and_none_in_common_keeps_the_declared_enum():
    words = {"set_mode": {"args": [{"name": "mode", "enum": ["Open", "Closed"]}]}}
    assert with_config_args(words, "X", "X", ["set_mode"], {"X.*": {"args": [{"name": "mode", "enum": ["open"]}]}})["set_mode"]["args"][0]["enum"] == ["Open"]
    warnings: list[str] = []
    kept = with_config_args(words, "X", "X", ["set_mode"], {"X.set_*": {"args": [{"name": "mode", "enum": ["ajar"]}]}}, warnings)
    assert kept["set_mode"]["args"][0]["enum"] == ["Open", "Closed"]  # an empty enum would read as any word
    assert len(warnings) == 1 and "X.set_*" in warnings[0] and "shares no word" in warnings[0]


def test_every_matching_config_pattern_counts_and_the_more_specific_wins_a_field():
    warnings: list[str] = []
    hints = with_config_args({}, "X", "X", ["set_screen"], {
        "X.*": {"readback": {"values": {"out": "Retracted"}}, "args": [{"name": "position", "enum": ["in", "out", "half"]}]},
        "X.set_screen": {"args": [{"name": "position", "enum": ["in", "out"]}]},  # no readback: the broad one's is kept
    }, warnings)
    assert hints["set_screen"]["args"] == [{"name": "position", "enum": ["in", "out"]}]
    assert hints["set_screen"]["readback"] == {"values": {"out": "Retracted"}} and warnings == []
    declared = {"set_fov": {"args": [{"name": "fov", "min": 1e-9}]}}
    with_config_args(declared, "X", "X", ["set_fov"], {"X.set_fov": {"args": [{"name": "field", "max": 1e-6}]}}, warnings)
    assert len(warnings) == 1 and "'field' matches no declared arg (fov)" in warnings[0]


def test_an_empty_reading_blocks_an_open_when_rule_and_a_missing_one_is_not_judged():
    rules = {"column_valves": {"open_when": ["opened"], "reason": "column valves that are not opened"}}
    assert "empty (null)" in beam_path_blocked({"column_valves": None}, rules)
    assert beam_path_blocked({}, rules) is None
    assert beam_path_blocked({"column_valves": None}, {"column_valves": {"values": ["closed"]}}) is None


def test_the_checks_are_read_from_one_shared_file_not_from_an_endpoint_config(tmp_path):
    spec = importlib.util.spec_from_file_location("launcher_run_mcp_preconditions2", ROOT / "startup_scripts" / "run_mcp.py")
    run_mcp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run_mcp
    spec.loader.exec_module(run_mcp)
    inline = tmp_path / "inline.yaml"
    inline.write_text((ROOT / "configs" / "mcp_operator.yaml").read_text(encoding="utf-8").replace("  preconditions:", "  beam_path: {}\n  preconditions:"), encoding="utf-8")
    with pytest.raises(run_mcp.ConfigError, match="go in the file mcp.preconditions names"):
        run_mcp.load_config(inline)
    with pytest.raises(ValueError, match="beam_path takes"):
        MCPServer("t", "localhost", 1, needs_approval={}, blocked_classes=[], data_device_address="", verbose=False,
                  database=SimpleNamespace(get_device_exported=lambda p: SimpleNamespace(value_string=[])), beam_path={"state": "x"})


def test_finite_false_lets_a_nan_through_a_range_and_finite_true_refuses_it():
    nan = float("nan")
    hint = {"args": [{"name": "p", "min": [None, -35], "max": [None, 35], "finite": [True, False]}]}
    assert argument_problem({"p": [1.0, nan]}, hint) is None  # NaN: the device leaves that axis where it is
    assert "not a finite number" in argument_problem({"p": [nan, 0.0]}, hint)
    assert "outside" in argument_problem({"p": [0.0, 40.0]}, hint) and "outside" in argument_problem({"p": [0.0, float("inf")]}, hint)
    assert "outside" in argument_problem({"p": [0.0, nan]}, {"args": [{"name": "p", "min": [None, -35], "max": [None, 35]}]})
    with pytest.raises(ValueError, match="acquisition_time takes"):
        check_acquisition_time({"limit": 3})
    with pytest.raises(ValueError, match="numbers and Class.attribute"):
        check_acquisition_time({"estimates": {"Scope.go": {"product": ["imsize"]}}})
