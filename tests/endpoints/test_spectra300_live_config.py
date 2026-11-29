"""configs/mcp_spectra300_live.yaml: the live GUI's agent endpoint of the Spectra 300 in this bridge's keys.

The launcher reads it (no connection is made), and a bridge built from what the launcher passes on serves fake devices
shaped like the microscope's older servers (initial-testing edf0d7e): settings only as attributes with their Tango
limits, no action_hints, no command descriptions. Class names are the real ones, since the shipped config names them.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastmcp.exceptions import ToolError
from tango import AttrDataFormat, AttrWriteType

from asyncroscopy.mcp import mcp_server
from tests.endpoints.test_preconditions import T, Proxy, serve

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "configs" / "mcp_spectra300_live.yaml"


def launcher():
    spec = importlib.util.spec_from_file_location("launcher_run_mcp_live", ROOT / "startup_scripts" / "run_mcp.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def launched(path: Path = LIVE):
    """(the launcher's config, the bridge's parsed command line) for a config file."""
    run_mcp = launcher()
    config = run_mcp.load_config(path)
    command = run_mcp.build_command(config)
    return config, mcp_server.parse_args(command[command.index("asyncroscopy.mcp.mcp_server") + 1:])


def attr(name, data_type, unit="", lo="Not specified", hi="Not specified"):
    return SimpleNamespace(name=name, writable=AttrWriteType.READ_WRITE, data_type=data_type, data_format=AttrDataFormat.SCALAR,
                           unit=unit, min_value=lo, max_value=hi, description="No description", label=name, memorized=None)


class Commands:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args: self.calls.append((name, args)) or "{}"


class Settings(Commands):
    """A device of the older servers that keeps its settings as attributes (and may have commands too)."""

    def __init__(self, **values):
        super().__init__()
        self.values = values

    def read_attribute(self, name):
        return SimpleNamespace(value=self.values[name])

    def write_attribute(self, name, value):
        self.values[name] = value


class SettingsProxy(Proxy):
    def __init__(self, cls, device, commands, attributes):
        super().__init__(cls, device, commands)
        self.attributes = attributes

    def attribute_list_query_ex(self):
        return self.attributes

    def read_attribute(self, name):
        return self.device.read_attribute(name)

    def write_attribute(self, name, value):
        self.device.write_attribute(name, value)


class Scope(Commands):
    """The old AutoScriptMicroscope: an open column, and every other command recorded."""

    def get_parameters(self):
        self.calls.append(("get_parameters", ()))
        return json.dumps({"column_valves": "Opened", "is_accelerator_on": True})


SCOPE = {"auto_focus": (T.DevVoid, T.DevVoid), "acquire_spectrum": (T.DevString, T.DevString), "get_parameters": (T.DevVoid, T.DevString),
         "acquire_scanned_image": (T.DevVarStringArray, T.DevString), "move_stage": (T.DevVarFloatArray, T.DevVoid),
         "place_beam": (T.DevVarFloatArray, T.DevVoid), "set_screen_current": (T.DevFloat, T.DevVoid),
         "calibrate_screen_current": (T.DevVoid, T.DevVoid), "blank_beam": (T.DevVoid, T.DevVoid),
         "acquire_scanned_data_advanced": (T.DevVoid, T.DevString), "acquire_camera_image": (T.DevVoid, T.DevString)}
# The Tango limits each attribute has in the device code (edf0d7e detectors/eds.py, detectors/camera.py,
# hardware/scan.py, detectors/eels.py); imsize has none.
DEVICES = {
    "asyncroscopy/eds/default": ("EDS", {}, [attr("exposure_time", T.DevDouble, "s", "1e-06", "100.0")], {"exposure_time": 1.0}),
    "asyncroscopy/camera/default": ("CAMERA", {}, [attr("exposure_time", T.DevDouble, "s", "1e-07", "10.0"), attr("imsize", T.DevLong, "px"),
                                                   attr("readout_area", T.DevString), attr("frame_combining", T.DevLong, "", "1")],
                                  {"exposure_time": 1e-3, "imsize": 1024, "frame_combining": 1}),
    "asyncroscopy/scan/default": ("SCAN", {}, [attr("dwell_time", T.DevDouble, "s", "1e-09", "10.0"), attr("imsize", T.DevLong, "px")],
                                  {"dwell_time": 1e-6, "imsize": 1024}),
    "asyncroscopy/eels/default": ("EELS", {"acquire_eels_spectrum": (T.DevVoid, T.DevString), "initialize_eels": (T.DevVoid, T.DevBoolean)},
                                  [attr("exposure_time", T.DevDouble, "s", "1e-06", "5.0"), attr("number_of_frames", T.DevLong, "", "1", "5")],
                                  {"exposure_time": 1e-4, "number_of_frames": 1}),
    "asyncroscopy/instrument/default": ("AutoScriptMicroscope", SCOPE, [], None),
    "asyncroscopy/corrector/default": ("CORRECTOR", {"get_info": (T.DevVoid, T.DevString), "measure_c1a1": (T.DevVoid, T.DevString),
                                                     "correct_aberration": (T.DevString, T.DevString)}, [], {}),
    # A made-up spectrometer that no acquisition_time estimate names.
    "lab/spectro9/1": ("Spectro9", {"acquire_counts": (T.DevVoid, T.DevString)}, [], {}),
}


@pytest.fixture
def live_bridge(monkeypatch, tmp_path):
    _config, args = launched()
    proxies = {name: SettingsProxy(cls, Scope() if values is None else Settings(**values) if attributes else Commands(), commands, attributes)
               for name, (cls, commands, attributes, values) in DEVICES.items()}
    server = serve(monkeypatch, tmp_path, proxies, role=args.endpoint_role, needs_approval=json.loads(args.needs_approval_json),
                   attribute_tools=json.loads(args.attribute_tools_json), descriptions=json.loads(args.descriptions_json),
                   argument_hints=json.loads(args.argument_hints_json), beam_path=json.loads(args.beam_path_json),
                   acquisition_time=json.loads(args.acquisition_time_json), command_timeout_s=args.command_timeout_s,
                   never=json.loads(args.never_json), instrument_notes=args.instrument_notes or None)
    return server, proxies


def settings_of(proxies, name):
    return proxies[f"asyncroscopy/{name}/default"].device.values


def scope_calls(proxies):
    """The commands the microscope ran, without the reads the bridge makes itself (State, Status, the beam-path state)."""
    return [c for c, _ in proxies["asyncroscopy/instrument/default"].device.calls if c in SCOPE and c != "get_parameters"]


def test_the_live_config_is_mcp_yaml_with_the_live_files_database_port_and_endpoints():
    live, args = launched()
    hardware = launched(ROOT / "configs" / "mcp.yaml")[0]
    assert (live.tango_host, live.mcp.http_port) == ("192.0.2.10", 8001)  # ASYNCROSCOPY_MICROSCOPE_HOST in tests/conftest.py
    assert {k: v for k, v in live.mcp.urls.items() if v} == {"analysis": "http://127.0.0.1:8003/mcp"}
    differ = {f.name for f in fields(live.mcp) if getattr(live.mcp, f.name) != getattr(hardware.mcp, f.name)}
    assert differ == {"http_port", "urls"}, differ
    assert live.mcp.endpoint_role == "agent" and args.command_timeout_s == 120
    assert live.mcp.agent_never == {} and json.loads(args.never_json) == {}  # no blocked_functions: nothing is hidden
    assert json.loads(args.needs_approval_json)["@corrector"] == ["@high"]
    assert {"EDS.exposure_time", "SCAN.dwell_time", "EELS.number_of_frames"} <= set(json.loads(args.attribute_tools_json))
    assert "C1A1" in json.loads(args.descriptions_json)["AutoScriptMicroscope.auto_focus"]
    assert Path(args.instrument_notes).is_file() and "AutoScriptMicroscope.acquire_scanned_image" in json.loads(args.acquisition_time_json)["estimates"]


def test_attribute_tools_and_descriptions_come_from_one_file_and_not_from_two_places(tmp_path):
    both = tmp_path / "both.yaml"
    both.write_text("tango: {host: localhost, port: 9094}\nmcp: {name: X, transport: streamable-http, http_host: 127.0.0.1, http_port: 8000,"
                    " data_device_address: a/b/c, needs_approval: {}, device_tools: configs/device_tools/spectra300.yaml, attribute_tools: [A.b]}\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="go in the file mcp.device_tools names"):
        launcher().load_config(both)
    operator = launched(ROOT / "configs" / "mcp_operator.yaml")[0].mcp
    assert operator.descriptions == launched()[0].mcp.descriptions and operator.endpoint_role == "operator"


def test_the_old_live_file_hid_the_corrector_only_by_a_class_the_older_server_does_not_have(tmp_path):
    old = tmp_path / "run_mcp_gui.yaml"
    old.write_text("tango: {host: localhost, port: 9094}\nmcp: {name: X, transport: streamable-http, http_host: 127.0.0.1, http_port: 8001,"
                   " data_device_address: a/b/c, needs_approval: {}, blocked_functions: {CEOSCorrector: [measure_c1a1]}}\n", encoding="utf-8")
    assert json.loads(launched(old)[1].never_json) == {"CEOSCorrector": ["measure_c1a1"]}


def test_the_agent_endpoint_offers_the_exposure_settings_of_devices_shaped_like_the_real_ones(live_bridge):
    server, proxies = live_bridge
    names = set(server.registered)
    assert {"EDS_set_exposure_time", "EDS_get_exposure_time", "EELS_set_exposure_time", "EELS_set_number_of_frames", "CAMERA_set_exposure_time",
            "CAMERA_set_imsize", "SCAN_set_dwell_time", "SCAN_set_imsize"} <= names
    assert "CAMERA_set_readout_area" not in names  # not named in attribute_tools
    found = {t["name"] for t in server.discovery.find_tools("exposure", limit=20)["tools"]}
    assert {"EDS_set_exposure_time", "EELS_set_exposure_time", "CAMERA_set_exposure_time"} <= found
    schema = server.registered["EDS_set_exposure_time"].parameters["properties"]["value"]
    assert schema["minimum"] == 1e-6 and schema["maximum"] == 100
    assert "live time" in server.registered["EDS_set_exposure_time"].description
    assert server.tools["EDS"]["set_exposure_time"](30.0).structured_content == {"result": 30.0}
    assert settings_of(proxies, "eds")["exposure_time"] == 30.0
    with pytest.raises(ToolError, match="not one of"):
        server.tools["SCAN"]["set_imsize"](500)  # not an AutoScript image size: refused before the device
    assert settings_of(proxies, "scan")["imsize"] == 1024


def test_a_scan_estimated_over_the_limit_is_refused_and_a_normal_one_runs(live_bridge):
    server, proxies = live_bridge
    scan = server.tools["AutoScriptMicroscope"]["acquire_scanned_image"]
    scan(["haadf"])  # 1024 x 1024 x 1 us: about 1 s
    assert scope_calls(proxies) == ["acquire_scanned_image"]
    server.tools["SCAN"]["set_imsize"](4096)
    server.tools["SCAN"]["set_dwell_time"](1e-3)  # each setting is within its Tango limits
    with pytest.raises(ToolError, match=r"about 1\.678e\+04 s.*SCAN\.imsize 4096.*over the limit of 96 s \(0\.8 of the bridge's 120 s"):
        scan(["haadf"])
    assert scope_calls(proxies) == ["acquire_scanned_image"]  # the device never saw the long scan
    server.tools["SCAN"]["set_dwell_time"](1e-6)
    scan(["haadf"])  # read again at call time: 4096 x 4096 x 1 us is about 17 s
    assert scope_calls(proxies) == ["acquire_scanned_image"] * 2


def test_an_eds_spectrum_is_judged_by_its_assumed_real_time(live_bridge):
    server, proxies = live_bridge
    spectrum = server.tools["AutoScriptMicroscope"]["acquire_spectrum"]
    server.tools["EDS"]["set_exposure_time"](40.0)
    spectrum("eds")  # 80 s at most 50 % dead time
    server.tools["EDS"]["set_exposure_time"](60.0)
    with pytest.raises(ToolError, match="about 120 s .*EDS live time"):
        spectrum("eds")
    assert scope_calls(proxies) == ["acquire_spectrum"]


def test_a_scan_whose_settings_cannot_be_read_is_refused(live_bridge, monkeypatch):
    server, proxies = live_bridge
    monkeypatch.setattr(proxies["asyncroscopy/scan/default"], "read_attribute", lambda name: (_ for _ in ()).throw(RuntimeError("no answer")))
    with pytest.raises(ToolError, match="cannot be estimated.*no answer"):
        server.tools["AutoScriptMicroscope"]["acquire_scanned_image"](["haadf"])
    assert scope_calls(proxies) == []


def test_the_stage_tilts_and_the_beam_position_are_limited_and_a_nan_tilt_is_refused(live_bridge):
    server, proxies = live_bridge
    tools = server.tools["AutoScriptMicroscope"]
    with pytest.raises(ToolError, match=r"element 3.*outside -35\.\.35"):
        tools["move_stage"]([0.0, 0.0, 0.0, 40.0, 0.0])
    with pytest.raises(ToolError, match=r"element 4.*outside -20\.\.20"):
        tools["move_stage"]([0.0, 0.0, 0.0, 0.0, -25.0])
    with pytest.raises(ToolError, match=r"element 3.*not a finite number"):
        tools["move_stage"]([1e-6, 0.0, 0.0, float("nan"), 0.0])  # Tango refuses NaN in the old STAGE.position write
    tools["move_stage"]([1e-6, 0.0, 0.0, 2.0, 0.0])
    with pytest.raises(ToolError, match="outside 0..1"):
        tools["place_beam"]([0.5, 1.5])
    assert scope_calls(proxies) == ["move_stage"]
    description = server.registered["AutoScriptMicroscope_move_stage"].description
    assert "beta is not used" in description and "send the current tilt from get_stage" in description


def test_a_4d_data_set_is_refused_until_a_camera_frame_time_is_configured(live_bridge):
    server, proxies = live_bridge
    with pytest.raises(ToolError, match="time is not bounded here: one camera frame is recorded at each pixel"):
        server.tools["AutoScriptMicroscope"]["acquire_scanned_data_advanced"]()
    assert scope_calls(proxies) == []


def test_a_camera_image_is_judged_by_exposure_times_frame_combining(live_bridge):
    server, proxies = live_bridge
    camera = server.tools["AutoScriptMicroscope"]["acquire_camera_image"]
    server.tools["CAMERA"]["set_exposure_time"](10.0)
    settings_of(proxies, "camera")["frame_combining"] = 9  # 90 s
    camera()
    settings_of(proxies, "camera")["frame_combining"] = 10  # 100 s
    with pytest.raises(ToolError, match=r"about 100 s .*CAMERA\.frame_combining 10"):
        camera()
    assert scope_calls(proxies) == ["acquire_camera_image"]


def test_an_acquisition_no_estimate_names_runs_and_says_its_time_was_not_checked(live_bridge):
    server, _proxies = live_bridge
    assert any("acquisition time not checked for Spectro9_acquire_counts" in w for w in server.risk_warnings)
    assert not any("AutoScriptMicroscope_acquire_scanned_image" in w and "not checked" in w for w in server.risk_warnings)
    reply = server.tools["Spectro9"]["acquire_counts"]()
    assert any("acquisition time not checked" in getattr(c, "text", "") for c in reply.content)


def test_auto_focus_says_c1a1_and_the_corrector_and_screen_current_are_held(live_bridge):
    server, _proxies = live_bridge
    assert "C1A1" in server.registered["AutoScriptMicroscope_auto_focus"].description
    held = lambda name: server.permissions.entry(name)["needs_approval"]  # noqa: E731
    assert held("CORRECTOR_measure_c1a1") and held("CORRECTOR_correct_aberration") and not held("CORRECTOR_get_info")
    assert held("AutoScriptMicroscope_set_screen_current") and held("AutoScriptMicroscope_calibrate_screen_current")  # "@stem"
    assert not held("AutoScriptMicroscope_blank_beam") and not held("AutoScriptMicroscope_acquire_scanned_image")
    assert "screen must be inserted" in server.registered["AutoScriptMicroscope_calibrate_screen_current"].description


def test_the_endpoint_serves_the_configs_notes_as_text_and_notes_for_reads_them_not_a_twins(live_bridge, monkeypatch, tmp_path):
    server, _proxies = live_bridge
    memory = tmp_path / "memory"
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(memory))
    memory.mkdir()
    (memory / "INSTRUMENT.md").write_text("# Instrument\n\n## Devices\n\n- DigitalTwinCorrector: measure_c1a1 and C1A1\n", encoding="utf-8")
    served = server.discovery.endpoint_info()["instrument_notes"]
    assert served["source"] == "spectra300.md" and "OptiSTEM C1A1" in served["text"] and set(served) == {"source", "text"}
    found = server.memory.notes_for("measure C1A1 and focus")
    assert found["notes"] and all(n["source"] == "spectra300.md" for n in found["notes"] if "C1A1" in n["text"])
    assert "DigitalTwinCorrector" not in found["text"]


def test_notes_the_config_names_that_cannot_be_read_are_said_in_notes_for_and_not_seeded_over(live_bridge, monkeypatch, tmp_path):
    server, _proxies = live_bridge
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(tmp_path / "memory"))
    empty = tmp_path / "empty.md"
    empty.write_text("  \n", encoding="utf-8")
    monkeypatch.setattr(server.config, "instrument_notes", str(empty))
    found = server.memory.notes_for("focus C1A1")
    assert "empty.md" in found["problem"] and "the file is empty" in found["problem"]
    monkeypatch.setattr(server.config, "instrument_notes", str(tmp_path / "gone.md"))
    found = server.memory.notes_for("focus C1A1")
    assert "gone.md" in found["problem"] and "FileNotFoundError" in found["problem"]
    assert not list((tmp_path / "memory").rglob("INSTRUMENT.md"))  # nothing seeded in their place


def test_a_mixed_stack_keeps_its_memory_with_the_simulated_ones(live_bridge, monkeypatch):
    server, proxies = live_bridge
    assert server.discovery.endpoint_info()["memory_simulated"] is False  # no device says simulated
    twin = proxies["lab/spectro9/1"]
    monkeypatch.setattr(twin, "get_property", lambda names: {"simulated": ["true"]}, raising=False)
    server._memory_simulated = None
    info = server.discovery.endpoint_info()
    assert info["simulated"] is False and info["memory_simulated"] is True  # binding still counts it as hardware
