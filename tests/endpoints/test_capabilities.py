"""Tools by role on the server side (asyncroscopy.mcp.components.capabilities): a wrong-tool refusal names the other
tools with its role, a guard's refusal names none, and capabilities://<role> resources list them. Made-up devices, no Tango."""

from __future__ import annotations

import asyncio
import json

import pytest
import tango
from fastmcp import Client

from asyncroscopy.core.names import PYTHON_ERROR_REASON
from asyncroscopy.mcp.components import capabilities
from asyncroscopy.mcp.mcp_server import MCPServer

STRING, VOID = tango.CmdArgType.DevString, tango.CmdArgType.DevVoid


def info(in_type):
    return type("CommandInfo", (), {"in_type": in_type, "out_type": STRING, "in_type_desc": "", "out_type_desc": ""})()


def failed(*errors: tuple[str, str]) -> tango.DevFailed:
    found = []
    for reason, desc in errors:
        error = tango.DevError()
        error.reason, error.desc, error.origin = reason, desc, "test"
        found.append(error)
    return tango.DevFailed(*found)


def raises(exc):
    def command(*_args):
        raise exc
    return command


# Like an older server (no action_hints): the scope's acquire_spectrum fails with a Python error for a detector it has
# no device for, and EELS is its own device. Their roles come from the rules alone.
OLD_SERVER = failed((PYTHON_ERROR_REASON, "AttributeError: 'NoneType' object has no attribute 'exposure_time'\n"),
                    ("PyDs_UnexpectedFailure", "Cannot execute command"), ("API_CommandFailed", "Failed to execute command_inout"))


def devices(server):
    """prefix -> (class, hints, {command: (func, info)}): one old-style pair and one declared pair, all made up."""
    return {
        "OldScope": ("OldScope", {}, {"acquire_spectrum": (raises(OLD_SERVER), info(STRING)),
                                      "set_fov": (raises(failed((PYTHON_ERROR_REASON, "ValueError: fov above the maximum"))), info(STRING)),
                                      "move_stage": (raises(failed(("InstrumentHeld", "another run holds the stage"))), info(STRING))}),
        "Loss": ("LossSpectrometer", {}, {"acquire_loss_spectrum": (lambda: "loss.h5", info(VOID))}),
        "Lumen": ("Lumen", {"capture_trace": {"role": "acquire.spectrum", "risk": "high"}},
                  {"capture_trace": (raises(failed(("UnknownDetector", "no detector 'uv' here"))), info(STRING))}),
        "Optic": ("Optic", {}, {"set_fov": (lambda arg: "ok", info(STRING)), "move_stage": (lambda arg: "ok", info(STRING))}),
    }


@pytest.fixture
def serve(monkeypatch, tmp_path):
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

    def make(needs_approval=None):
        server = MCPServer("cap-test", "localhost", 1, blocked_classes=[], needs_approval=needs_approval or {}, data_device_address="",
                           verbose=False, endpoint_role="agent", permissions_file=str(tmp_path / "permissions.json"))

        def find():
            tools = {}
            for prefix, (dev_class, hints, commands) in devices(server).items():
                server.add_device(prefix, None, dev_class, hints=hints)
                tools[prefix] = commands
            return tools

        monkeypatch.setattr(server, "_find_tools", find)
        server.setup(print_summary=False)
        return server

    return make


async def _call(server, name, arguments):
    async with Client(server.mcp) as client:
        return await client.call_tool(name, arguments, raise_on_error=False)


def text(result) -> str:
    return "".join(getattr(b, "text", "") for b in result.content)


def call(server, name, arguments=None):
    return asyncio.run(_call(server, name, arguments or {}))


def test_the_old_servers_refusal_names_the_eels_tool_and_the_declared_one(serve):
    server = serve()
    roles = {n: server.descriptors[n].action_role for n in ("OldScope_acquire_spectrum", "Loss_acquire_loss_spectrum", "Lumen_capture_trace")}
    assert set(roles.values()) == {"acquire.spectrum"}
    assert server.descriptors["Lumen_capture_trace"].role_source == "annotation"
    assert server.descriptors["OldScope_acquire_spectrum"].role_source == "rule"
    arg = next(iter(server.registered["OldScope_acquire_spectrum"].parameters["properties"]))
    result = call(server, "OldScope_acquire_spectrum", {arg: "eels"})
    assert result.is_error
    message = text(result)
    assert "AttributeError" in message  # the device's own error stays first
    assert message.endswith("Other acquire.spectrum tools here: Loss_acquire_loss_spectrum (Loss), Lumen_capture_trace (Lumen)")
    # A declared reason qualifies too, and the failed tool is never in its own list.
    declared = text(call(server, "Lumen_capture_trace", {next(iter(server.registered["Lumen_capture_trace"].parameters["properties"])): "uv"}))
    assert declared.endswith("Other acquire.spectrum tools here: Loss_acquire_loss_spectrum (Loss), OldScope_acquire_spectrum (OldScope)")


def test_the_list_is_cut_at_the_limit(serve, monkeypatch):
    monkeypatch.setattr(capabilities, "MAX_ALTERNATIVES", 1)
    server = serve()
    arg = next(iter(server.registered["OldScope_acquire_spectrum"].parameters["properties"]))
    assert text(call(server, "OldScope_acquire_spectrum", {arg: "eels"})).endswith(
        "Other acquire.spectrum tools here: Loss_acquire_loss_spectrum (Loss); 1 more in capabilities://acquire.spectrum")


def test_a_guard_or_a_range_check_names_no_other_tool(serve):
    server = serve()
    for name in ("OldScope_move_stage", "OldScope_set_fov"):  # a lock, and a ValueError range check; Optic offers both roles
        arg = next(iter(server.registered[name].parameters["properties"]))
        result = call(server, name, {arg: "x"})
        assert result.is_error and "tools here" not in text(result) and "Optic" not in text(result)


def test_a_held_call_names_no_other_tool(serve):
    server = serve(needs_approval={"OldScope": ["acquire_spectrum"]})
    arg = next(iter(server.registered["OldScope_acquire_spectrum"].parameters["properties"]))
    result = call(server, "OldScope_acquire_spectrum", {arg: "eels"})
    assert result.structured_content["status"] == "approval_required" and "tools here" not in text(result)


async def _resources(server, *uris):
    async with Client(server.mcp) as client:
        listed = [str(r.uri) for r in await client.list_resources()]
        templates = [t.uri_template for t in await client.list_resource_templates()]
        read = [json.loads((await client.read_resource(uri))[0].text) for uri in uris]
        return listed, templates, read


def test_one_resource_per_role_from_the_action_space_catalog(serve):
    server = serve()
    listed, templates, (roles, spectrum, retract) = asyncio.run(
        _resources(server, capabilities.LISTING_URI, "capabilities://acquire.spectrum", "capabilities://probe.retract"))
    assert capabilities.LISTING_URI in listed and "capabilities://acquire.spectrum" in listed and "capabilities://stage.move" in listed
    assert "capabilities://probe.retract" not in listed and "capabilities://{role}" in templates
    by_role = {r["role"]: r for r in roles["roles"]}
    assert by_role["acquire.spectrum"]["tools"] == 3 and by_role["acquire.spectrum"]["uri"] == "capabilities://acquire.spectrum"
    tools = {t["tool"]: t for t in spectrum["tools"]}
    assert set(tools) == {"OldScope_acquire_spectrum", "Loss_acquire_loss_spectrum", "Lumen_capture_trace"}
    assert tools["Loss_acquire_loss_spectrum"]["device"] == "Loss" and tools["Loss_acquire_loss_spectrum"]["args"] == []
    assert tools["OldScope_acquire_spectrum"]["effect"] == "act" and len(tools["OldScope_acquire_spectrum"]["args"]) == 1
    assert retract == {"role": "probe.retract", "description": retract["description"], "tools": []}


def test_an_unknown_role_is_refused_in_words(serve):
    server = serve()

    async def read():
        async with Client(server.mcp) as client:
            await client.read_resource("capabilities://teleport")

    with pytest.raises(Exception, match="not a role"):
        asyncio.run(read())
