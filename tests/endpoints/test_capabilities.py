"""Tools by role on the server side (asyncroscopy.mcp.components.capabilities): a wrong-tool refusal names the other
tools with its role, a guard's refusal names none, and capabilities://<role> resources relay what each device publishes
in its action_hints (asyncroscopy.utils.commands.capabilities), or what the bridge infers for a device that publishes
none. Made-up devices; the bridge runs without a Tango database."""

from __future__ import annotations

import asyncio
import json

import pytest
import tango
from fastmcp import Client

from tango.server import Device
from tango.server import command as tango_command

from asyncroscopy.core.names import PYTHON_ERROR_REASON
from asyncroscopy.mcp.action_roles import role_for
from asyncroscopy.mcp.components import capabilities
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.utils.commands import action_hints_attribute, command, published_hints

STRING, VOID = tango.CmdArgType.DevString, tango.CmdArgType.DevVoid


def info(in_type, in_desc=""):
    return type("CommandInfo", (), {"in_type": in_type, "out_type": STRING, "in_type_desc": in_desc, "out_type_desc": ""})()


class Lumen(Device):
    """A made-up device of this repo's kind: it publishes its capabilities in action_hints."""

    action_hints = action_hints_attribute()

    @command(dtype_in=str, dtype_out=str, doc_in="Grating name.", risk="high", role="acquire.spectrum")
    def capture_trace(self, grating: str) -> str:
        """Record one emission trace and return its data key."""

    @command(dtype_out=str, risk="low", role="setting.read")
    def read_grating(self) -> str:
        """Return the grating in the beam."""

    @command(dtype_out=float, risk="high", role="setting.read")
    def read_lamp_hours(self) -> float:
        """Return the lamp's hours (it switches the lamp on to read them)."""

    @tango_command(dtype_in=float)
    def tune(self, value: float) -> None:
        pass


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


# Like the older device servers on the microscope PC (no action_hints): the scope refuses a detector it has no device
# for, and the loss spectrometer is its own device. Their roles come from the rules alone.
OLD_SERVER = failed(("UnknownDetector", "No spectrum detector named 'eels'. Configured detector devices: ['eds', 'scan']."),
                    ("API_CommandFailed", "Failed to execute command_inout"))
# An even older server has no reason for it: Python's error for the missing detector proxy (as PyTango reports it).
OLDEST_SERVER = failed((PYTHON_ERROR_REASON, "AttributeError: 'NoneType' object has no attribute 'exposure_time'\n"),
                       ("PyDs_UnexpectedFailure", "Cannot execute command"), ("API_CommandFailed", "Failed to execute command_inout"))


def devices(server):
    """prefix -> (class, hints, {command: (func, info)}[, kinds]): one old-style pair and one declared pair, all made up."""
    return {
        "OldScope": ("OldScope", {}, {"acquire_spectrum": (raises(OLD_SERVER), info(STRING)),
                                      "set_fov": (raises(failed((PYTHON_ERROR_REASON, "ValueError: fov above the maximum"))), info(STRING)),
                                      "move_stage": (raises(failed(("InstrumentHeld", "another run holds the stage"))), info(STRING))}),
        "Loss": ("LossSpectrometer", {}, {"acquire_loss_spectrum": (lambda: "loss.h5", info(VOID))}),
        "Lumen": ("Lumen", published_hints(Lumen), {"capture_trace": (raises(failed(("UnknownDetector", "no grating 'uv' here"))),
                                                                       info(STRING, Lumen.capture_trace.__tango_command__[1][0][1])),
                                                    "read_lamp_hours": (lambda: 1.0, info(VOID))}),
        "Optic": ("Optic", {}, {"set_fov": (lambda arg: "ok", info(STRING)), "move_stage": (lambda arg: "ok", info(STRING))}),
    }


@pytest.fixture
def serve(monkeypatch, tmp_path):
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

    def make(needs_approval=None, extra=None):
        server = MCPServer("cap-test", "localhost", 1, blocked_classes=[], needs_approval=needs_approval or {}, data_device_address="",
                           verbose=False, endpoint_role="agent", permissions_file=str(tmp_path / "permissions.json"))

        def find():
            tools = {}
            for prefix, (dev_class, hints, commands, *kinds) in {**devices(server), **(extra or {})}.items():
                server.add_device(prefix, None, dev_class, hints=hints, **(kinds[0] if kinds else {}))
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
    assert "Configured detector devices" in message  # the device's own error stays first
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


def test_the_oldest_servers_python_error_qualifies_and_a_range_check_does_not():
    assert capabilities.wrong_tool(OLDEST_SERVER) and capabilities.wrong_tool(OLD_SERVER)
    assert not capabilities.wrong_tool(failed((PYTHON_ERROR_REASON, "ValueError: fov above the maximum")))
    assert not capabilities.wrong_tool(RuntimeError("UnknownDetector"))


def test_a_device_publishes_its_capabilities_in_its_action_hints():
    hints = published_hints(Lumen)
    assert hints["capture_trace"] == {"doc": "Record one emission trace and return its data key.", "risk": "high", "role": "acquire.spectrum",
                                      "effect": "act", "args": [{"name": "grating", "type": "string", "doc": "Grating name."}]}
    assert hints["read_grating"]["effect"] == "observe" and "args" not in hints["read_grating"]
    # A plain Tango command declares nothing: its argument is published (PyTango's placeholder docs are not), its role
    # and effect are left to the bridge.
    assert hints["tune"] == {"args": [{"name": "value", "type": "number"}]}


def test_the_declared_role_wins_and_inferred_entries_say_so(serve):
    server = serve()
    assert role_for("Lumen", "capture_trace") == "other"  # the rules alone would not place it
    tool = server.descriptors["Lumen_capture_trace"]
    assert (tool.action_role, tool.role_source) == ("acquire.spectrum", "annotation")
    (_listed, _templates, (spectrum,)) = asyncio.run(_resources(server, "capabilities://acquire.spectrum"))
    tools = {t["tool"]: t for t in spectrum["tools"]}
    assert tools["Lumen_capture_trace"]["source"] == capabilities.PUBLISHED
    assert tools["Lumen_capture_trace"]["purpose"] == "Record one emission trace and return its data key."
    assert [a["name"] for a in tools["Lumen_capture_trace"]["args"]] == ["grating"]
    for name in ("OldScope_acquire_spectrum", "Loss_acquire_loss_spectrum"):
        assert tools[name]["source"] == capabilities.INFERRED == "inferred by the bridge, not published by the device"


def test_a_declared_or_overridden_high_risk_read_acts(serve):
    assert published_hints(Lumen)["read_lamp_hours"]["effect"] == "act"
    tool = serve().descriptors["Lumen_read_lamp_hours"]
    assert tool.action_role == "setting.read" and tool.acts


# Two instruments on one endpoint: a TEM column and an AFM head (both main instruments), and the TEM's stage device.
UNSUPPORTED = failed(("UnsupportedCommand", "this backend cannot move the stage"))
TWO_INSTRUMENTS = {
    "Tem": ("TemColumn", {}, {"move_stage": (raises(UNSUPPORTED), info(STRING)), "get_stage": (raises(UNSUPPORTED), info(VOID))}, {"stem": True}),
    "TemStage": ("TemStage", {}, {"move_stage": (lambda arg: "ok", info(STRING))}),
    "Afm": ("AfmHead", {}, {"move_stage": (lambda arg: "ok", info(STRING)), "get_stage": (lambda: "[0, 0]", info(VOID))}, {"probe": True}),
}


def test_an_acting_refusal_names_only_its_own_instrument_and_a_read_names_any(serve):
    server = serve(extra=TWO_INSTRUMENTS)
    arg = next(iter(server.registered["Tem_move_stage"].parameters["properties"]))
    moved = text(call(server, "Tem_move_stage", {arg: "[0, 0]"}))
    assert "TemStage_move_stage (TemStage)" in moved and "Afm_" not in moved
    assert "Afm_get_stage (Afm)" in text(call(server, "Tem_get_stage"))


def test_job_roles_and_the_catch_all_get_no_names(serve):
    import dataclasses

    server = serve()
    tool = server.descriptors["OldScope_acquire_spectrum"]
    for role in [capabilities.UNPLACED_ROLE] + [r for r in capabilities.NO_ALTERNATIVES if r.startswith("job.")]:
        assert capabilities.Capabilities.alternatives_text(server.capabilities, dataclasses.replace(tool, action_role=role)) == ""


def test_an_older_servers_python_error_names_them_only_as_a_maybe(serve):
    oldest = {"Ancient": ("Ancient", {}, {"acquire_spectrum": (raises(OLDEST_SERVER), info(STRING))})}
    server = serve(extra=oldest)
    arg = next(iter(server.registered["Ancient_acquire_spectrum"].parameters["properties"]))
    assert "\nIf this is not the tool you meant: other acquire.spectrum tools here: Loss_acquire_loss_spectrum (Loss)" in text(
        call(server, "Ancient_acquire_spectrum", {arg: "eels"}))


def test_the_names_come_before_the_repeat_warning(serve):
    server = serve()
    arg = next(iter(server.registered["OldScope_acquire_spectrum"].parameters["properties"]))
    call(server, "OldScope_acquire_spectrum", {arg: "eels"})
    message = text(call(server, "OldScope_acquire_spectrum", {arg: "eels"}))
    assert "Configured detector devices" in message
    assert message.index("Other acquire.spectrum tools here") < message.index("This call has failed 2 times in a row")
