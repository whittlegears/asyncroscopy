"""Writable attributes as tools (asyncroscopy.mcp.attribute_tools), and the whole EELS path of the Spectra 300 through
the bridge: exposure set as an attribute, spectrum from the stand-in Gatan server, view_data on an eV axis.
The EELS device is the 06937bd interface the microscope still runs (tests/fake_gatan.py)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import tango
import yaml
from fastmcp import Client
from tango import AttrDataFormat, AttrWriteType, CmdArgType
from tiled.client import from_uri

from asyncroscopy.mcp.attribute_tools import attribute_tools, unmatched_warnings
from asyncroscopy.mcp.mcp_server import MCPServer

EELS_DEVICE = "lab/spectrometer/legacy"
STORE = "lab/store/legacy"
SETTINGS = ["EELS.exposure_time", "EELS.number_of_frames"]


def info(name, writable=AttrWriteType.READ_WRITE, data_type=CmdArgType.DevDouble, data_format=AttrDataFormat.SCALAR, unit="", lo="Not specified", hi="Not specified"):
    return SimpleNamespace(name=name, writable=writable, data_type=data_type, data_format=data_format, unit=unit, min_value=lo, max_value=hi,
                           description="No description", label=name)


class Spectro9:
    """A made-up device: one setting, one read-only value, one array, one that already has a set command."""

    def attribute_list_query_ex(self):
        return [info("dwell_s", unit="s", lo="0.001", hi="10"), info("counts", writable=AttrWriteType.READ),
                info("window", data_format=AttrDataFormat.SPECTRUM), info("mode", data_type=CmdArgType.DevString)]


def test_only_the_named_writable_scalar_attributes_become_tools_and_a_device_command_wins():
    assert attribute_tools(Spectro9(), "Spectro9", [], set()).tools == []
    result = attribute_tools(Spectro9(), "Spectro9", ["Spectro9.*", "Spectro9_set_dwell_s"], {"set_mode"})
    found = {name: (cmd, hint) for name, _f, cmd, hint in result.tools}
    assert set(found) == {"set_dwell_s", "get_dwell_s", "get_mode"}
    cmd, hint = found["set_dwell_s"]
    assert cmd.in_type == CmdArgType.DevDouble and hint == {"role": "setting.set", "args": [{"name": "value", "units": "s", "min": 0.001, "max": 10.0}]}
    assert found["get_dwell_s"][1]["role"] == "setting.read" and "Not kept across a device restart." in cmd.out_type_desc
    assert {n for n, *_ in attribute_tools(Spectro9(), "Spectro9", ["dwell_s"], set()).tools} == {"set_dwell_s", "get_dwell_s"}
    assert attribute_tools(Spectro9(), "Other", ["Spectro9.*"], set()).tools == []
    # A tool name in place of Class.attribute is a typo the server says in words.
    assert result.matched == {"Spectro9.*"} and result.writable == ["Spectro9.dwell_s", "Spectro9.mode"]
    assert unmatched_warnings(["Spectro9.*", "Spectro9_set_dwell_s"], result.matched, result.writable) == [
        "attribute_tools 'Spectro9_set_dwell_s' names no writable scalar attribute; write it as Class.attribute, such as Spectro9.dwell_s"]


def test_a_device_whose_attributes_cannot_be_read_is_reported():
    class Broken:
        def attribute_list_query_ex(self):
            raise RuntimeError("no answer")

    assert attribute_tools(Broken(), "Spectro9", ["*"], set()).problem == "its attributes could not be read for attribute_tools (RuntimeError: no answer)"


def test_a_timed_out_acting_call_says_the_device_may_still_be_working():
    from asyncroscopy.mcp.interceptors import Call, TimedOut

    late = tango.DevFailed(tango.DevError())
    late.args[0].reason, late.args[0].desc = "API_DeviceTimedOut", "Timeout (30000 mS) exceeded on device lab/spectro9/1"
    tool = SimpleNamespace(name="Spectro9_acquire_counts", acts=True)
    said = str(TimedOut(30.0).on_error(Call(tool=tool, arguments={}, call_args=()), late))
    assert "did not answer within the bridge's 30 s" in said and "may still be" in said and "list_data" in said
    assert TimedOut(30.0).on_error(Call(tool=tool, arguments={}, call_args=()), ValueError("bad")) is None
    assert not TimedOut(30.0).applies(SimpleNamespace(acts=False))


@pytest.fixture
def bridge(monkeypatch, tango_ctx):
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda name: tango.DeviceProxy(tango_ctx.get_device_access(name)))

    def make(role="agent", attributes=SETTINGS, descriptions=None):
        database = type("Db", (), {"get_device_exported": lambda self, p: type("E", (), {"value_string": [EELS_DEVICE]})()})()
        server = MCPServer("eels-test", "localhost", 1, blocked_classes=[], needs_approval={}, data_device_address=STORE, verbose=False,
                           endpoint_role=role, database=database, attribute_tools=attributes,
                           descriptions=descriptions)
        server.setup(print_summary=False)
        return server

    return make


async def tools_of(server):
    async with Client(server.mcp) as client:
        return {t.name: t for t in await client.list_tools()}


async def call(server, name, arguments=None):
    async with Client(server.mcp) as client:
        return await client.call_tool(name, arguments or {}, raise_on_error=False)


def test_the_eels_exposure_and_frames_are_setting_tools_with_the_attribute_limits(bridge):
    server = bridge()
    tools = asyncio.run(tools_of(server))
    assert {"EELS_set_exposure_time", "EELS_get_exposure_time", "EELS_set_number_of_frames", "EELS_acquire_eels_spectrum"} <= set(tools)
    assert "EELS_set_offset" not in tools  # not named in attribute_tools
    value = tools["EELS_set_exposure_time"].input_schema["properties"]["value"]
    assert value["minimum"] == 1e-6 and value["maximum"] == 5 and "Units: s." in value["description"]
    setting, reading = server.descriptors["EELS_set_exposure_time"], server.descriptors["EELS_get_exposure_time"]
    assert (setting.action_role, setting.risk, setting.acts) == ("setting.set", "high", True)
    assert (reading.action_role, reading.risk, reading.acts) == ("setting.read", "low", False)
    assert "EELS_set_exposure_time" not in asyncio.run(tools_of(bridge(attributes=[])))
    monitor = asyncio.run(tools_of(bridge("monitor")))
    assert "EELS_get_exposure_time" in monitor and "EELS_set_exposure_time" not in monitor


def test_a_spectrum_taken_at_the_exposure_set_through_the_bridge_reads_back_on_an_ev_axis(bridge, fake_gatan, monkeypatch, tango_ctx):
    gatan, _port = fake_gatan
    server = bridge()
    assert asyncio.run(call(server, "EELS_set_exposure_time", {"value": 0.5})).structured_content["result"] == 0.5
    refused = asyncio.run(call(server, "EELS_set_exposure_time", {"value": 10.0}))
    assert refused.is_error and asyncio.run(call(server, "EELS_get_exposure_time")).structured_content["result"] == 0.5
    assert asyncio.run(call(server, "EELS_set_number_of_frames", {"value": 3})).structured_content["result"] == 3
    assert not asyncio.run(call(server, "EELS_initialize_eels")).is_error and gatan.spectroscopy_mode
    taken = asyncio.run(call(server, "EELS_acquire_eels_spectrum"))
    assert not taken.is_error, taken.content
    key = taken.structured_content["result"]
    assert gatan.calls[-1] == ("get_eels_spectrum", 0.5, 3)

    store_uri = tango.DeviceProxy(tango_ctx.get_device_access(STORE)).tiled_uri
    monkeypatch.setattr(server.data, "tiled_node", lambda k, hints=True: from_uri(store_uri)[k])
    viewed = asyncio.run(call(server, "view_data", {"key": key, "format": "text"}))
    text = viewed.content[0].text
    assert not viewed.is_error and "detector: eels" in text, text
    # 256 channels from the offset the Gatan server gave (-20 eV) at its dispersion (0.25 eV), the zero-loss peak at 0 eV.
    assert "256 channels; energy -20 to 43.75 eV" in text and "\n0," in text.split("peaks", 1)[1], text


def test_the_config_describes_what_the_old_device_does_not_and_warns_of_a_key_for_no_tool(bridge, monkeypatch):
    monkeypatch.setattr("asyncroscopy.mcp.local_docs.describe", lambda dev_class, command: ("", ""))  # as for an old device
    server = bridge(descriptions={"EELS.acquire_eels_spectrum": "Takes one spectrum.", "EELS.set_exposure_time": "Within {command_timeout_s} s.",
                                  "EELS.acquire_spectrum": "No such tool."})
    tools = asyncio.run(tools_of(server))
    assert tools["EELS_acquire_eels_spectrum"].description == "Takes one spectrum."
    assert tools["EELS_set_exposure_time"].description.endswith("Not kept across a device restart.\nWithin 30 s.")
    assert any("'eels.acquire_spectrum' matches no tool" in w for w in server.risk_warnings)
    assert any("'EELS_set_offset' names no writable scalar attribute" in w for w in bridge(attributes=["EELS_set_offset"]).discovery_warnings)


def test_the_spectrum_tool_says_what_it_takes_and_that_initialize_eels_sets_spectroscopy_mode(bridge):
    # The 06937bd device serves no action_hints, so the bridge adds no local docs: the stack's mcp.descriptions say it.
    from startup_scripts import run_mcp

    shipped = run_mcp.load_config(Path(__file__).parents[2] / "configs" / "mcp.yaml").mcp.descriptions  # from its mcp.device_tools file
    description = asyncio.run(tools_of(bridge(descriptions=shipped)))["EELS_acquire_eels_spectrum"].description
    assert "exposure_time and number_of_frames" in description and "initialize_eels" in description
    assert "stop" not in description  # the 06937bd device has no stop hold


def test_the_config_names_the_attributes_and_the_launcher_passes_them_on(tmp_path):
    from asyncroscopy.mcp import mcp_server
    from startup_scripts import run_mcp

    mcp_yaml = tmp_path / "mcp.yaml"
    mcp_yaml.write_text("tango: {host: localhost, port: 9094}\nmcp: {name: X, transport: streamable-http, http_host: 127.0.0.1, http_port: 8000,"
                        " data_device_address: a/b/c, attribute_tools: [Spectro9.dwell_s], descriptions: {Spectro9.go: Goes.}}\n", encoding="utf-8")
    command = run_mcp.build_command(run_mcp.load_config(mcp_yaml))
    assert command[command.index("--descriptions-json") + 1] == '{"Spectro9.go": "Goes."}'
    given = command[command.index("--attribute-tools-json") + 1]
    assert mcp_server.parse_args(command[command.index("--name"):]).attribute_tools_json == given == '["Spectro9.dwell_s"]'
    with pytest.raises(ValueError, match="not selectors"):
        MCPServer("x", "localhost", 1, blocked_classes=[], needs_approval={}, data_device_address="", attribute_tools=["@high"], database=object())


def test_an_agent_told_of_a_timed_out_acquisition_is_told_not_to_take_it_again(bridge, monkeypatch, tango_ctx):
    class Late:
        """The EELS device, whose acquisition outlasts the bridge's wait."""

        def __init__(self, name):
            self._proxy = tango.DeviceProxy(tango_ctx.get_device_access(name))

        def __getattr__(self, name):
            if name != "acquire_eels_spectrum":
                return getattr(self._proxy, name)

            def late():
                error = tango.DevError()
                error.reason, error.desc = "API_DeviceTimedOut", "Timeout (30000 mS) exceeded on device lab/spectrometer/legacy"
                raise tango.DevFailed(error)
            return late

    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", Late)
    server = bridge()
    reply = asyncio.run(call(server, "EELS_acquire_eels_spectrum"))
    assert reply.is_error and "may still be working on it" in reply.content[0].text and "list_data" in reply.content[0].text, reply.content
