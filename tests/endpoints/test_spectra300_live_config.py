"""configs/mcp_spectra300_live.yaml: the live GUI's agent endpoint of the Spectra 300 in this bridge's keys.

The launcher reads it (no connection is made), and a bridge built from what the launcher passes on serves fake devices
shaped like the microscope's older servers (initial-testing edf0d7e): settings only as attributes with their Tango
limits, no action_hints, no command descriptions. Class names are the real ones, since the shipped config names them.
"""

from __future__ import annotations

import importlib.util
import json
import sys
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


# The Tango limits each attribute has in the device code (edf0d7e detectors/eds.py, detectors/camera.py,
# hardware/scan.py, detectors/eels.py); imsize has none.
DEVICES = {
    "asyncroscopy/eds/default": ("EDS", {}, [attr("exposure_time", T.DevDouble, "s", "1e-06", "100.0")], {"exposure_time": 1.0}),
    "asyncroscopy/camera/default": ("CAMERA", {}, [attr("exposure_time", T.DevDouble, "s", "1e-07", "10.0"), attr("imsize", T.DevLong, "px"),
                                                   attr("readout_area", T.DevString)], {"exposure_time": 1e-3, "imsize": 1024}),
    "asyncroscopy/scan/default": ("SCAN", {}, [attr("dwell_time", T.DevDouble, "s", "1e-09", "10.0"), attr("imsize", T.DevLong, "px")],
                                  {"dwell_time": 1e-6, "imsize": 512}),
    "asyncroscopy/eels/default": ("EELS", {"acquire_eels_spectrum": (T.DevVoid, T.DevString), "initialize_eels": (T.DevVoid, T.DevBoolean)},
                                  [attr("exposure_time", T.DevDouble, "s", "1e-06", "5.0"), attr("number_of_frames", T.DevLong, "", "1", "5")],
                                  {"exposure_time": 1e-4, "number_of_frames": 1}),
    "asyncroscopy/instrument/default": ("AutoScriptMicroscope", {"auto_focus": (T.DevVoid, T.DevVoid), "acquire_spectrum": (T.DevString, T.DevString),
                                                                 "get_parameters": (T.DevVoid, T.DevString)}, [], {}),
    "asyncroscopy/corrector/default": ("CORRECTOR", {"get_info": (T.DevVoid, T.DevString), "measure_c1a1": (T.DevVoid, T.DevString),
                                                     "correct_aberration": (T.DevString, T.DevString)}, [], {}),
}


@pytest.fixture
def live_bridge(monkeypatch, tmp_path):
    _config, args = launched()
    proxies = {name: SettingsProxy(cls, Settings(**values) if attributes else Commands(), commands, attributes)
               for name, (cls, commands, attributes, values) in DEVICES.items()}
    server = serve(monkeypatch, tmp_path, proxies, role=args.endpoint_role, needs_approval=json.loads(args.needs_approval_json),
                   attribute_tools=json.loads(args.attribute_tools_json), descriptions=json.loads(args.descriptions_json),
                   argument_hints=json.loads(args.argument_hints_json), command_timeout_s=args.command_timeout_s,
                   never=json.loads(args.never_json), instrument_notes=args.instrument_notes or None)
    return server, proxies


def test_the_live_config_loads_with_the_launcher_in_this_bridges_keys():
    config, args = launched()
    mcp = config.mcp
    assert mcp.endpoint_role == "agent" and mcp.command_timeout_s == 120 and args.command_timeout_s == 120
    assert mcp.urls["analysis"] == "http://127.0.0.1:8003/mcp"
    assert mcp.agent_never == {} and json.loads(args.never_json) == {}  # no blocked_functions: nothing is hidden
    assert json.loads(args.needs_approval_json)["@corrector"] == ["@high"]
    assert {"EDS.exposure_time", "EELS.exposure_time", "EELS.number_of_frames"} <= set(json.loads(args.attribute_tools_json))
    assert "C1A1" in json.loads(args.descriptions_json)["AutoScriptMicroscope.auto_focus"]
    assert Path(args.instrument_notes).is_file() and "SCAN.set_imsize" in json.loads(args.argument_hints_json)


def test_the_live_and_hardware_configs_name_the_same_settings_descriptions_and_notes():
    live, hardware, operator = (launched(ROOT / "configs" / name)[0].mcp for name in ("mcp_spectra300_live.yaml", "mcp.yaml", "mcp_operator.yaml"))
    for other in (hardware, operator):
        assert (live.attribute_tools, live.descriptions, live.instrument_notes, live.argument_hints) == \
               (other.attribute_tools, other.descriptions, other.instrument_notes, other.argument_hints)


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
    assert "120 s" in server.registered["EDS_set_exposure_time"].description and "live time" in server.registered["EDS_set_exposure_time"].description
    assert server.tools["EDS"]["set_exposure_time"](30.0).structured_content == {"result": 30.0}
    assert proxies["asyncroscopy/eds/default"].device.values["exposure_time"] == 30.0
    with pytest.raises(ToolError, match="not one of"):
        server.tools["SCAN"]["set_imsize"](500)  # not an AutoScript image size: refused before the device
    assert proxies["asyncroscopy/scan/default"].device.values["imsize"] == 512


def test_auto_focus_says_c1a1_and_the_corrector_measurement_is_offered_and_held(live_bridge):
    server, _proxies = live_bridge
    assert "C1A1" in server.registered["AutoScriptMicroscope_auto_focus"].description
    assert "CORRECTOR_measure_c1a1" in server.registered
    assert server.permissions.entry("CORRECTOR_measure_c1a1")["needs_approval"] is True
    assert server.permissions.entry("CORRECTOR_correct_aberration")["needs_approval"] is True
    assert server.permissions.entry("CORRECTOR_get_info")["needs_approval"] is False


def test_notes_for_on_the_live_endpoint_reads_the_configs_notes_not_a_twins(live_bridge, monkeypatch, tmp_path):
    server, _proxies = live_bridge
    memory = tmp_path / "memory"
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(memory))
    memory.mkdir()
    (memory / "INSTRUMENT.md").write_text("# Instrument\n\n## Devices\n\n- DigitalTwinCorrector: measure_c1a1 and C1A1\n", encoding="utf-8")
    found = server.memory.notes_for("measure C1A1 and focus")
    assert found["notes"] and all(n["source"] == "spectra300.md" for n in found["notes"] if "C1A1" in n["text"])
    assert "DigitalTwinCorrector" not in found["text"]
    assert server.discovery.endpoint_info()["instrument_notes"].endswith("spectra300.md")
