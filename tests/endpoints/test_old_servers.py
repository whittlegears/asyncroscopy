"""The bridge in front of device servers that run older code than this repository.

The fake devices are shaped like the microscope's servers (upstream 06937bd and the initial-testing branch, edf0d7e):
no action_hints attribute, commands without doc_in, a stage that sends a NaN x, y or z on to the hardware, a field of
view that takes any number, and get_image_data_cached that returns a whole image. Only the shipped-config tests use
the real class name, since that config names it.
"""

import asyncio
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from asyncroscopy.mcp.interceptors import Call
from tests.endpoints.test_preconditions import T, Proxy, serve, shipped

OLD = {  # name: (in type, out type)
    "place_beam": (T.DevVarFloatArray, T.DevVoid),
    "move_stage": (T.DevVarFloatArray, T.DevVoid),
    "set_fov": (T.DevFloat, T.DevVoid),
    "get_fov": (T.DevVoid, T.DevFloat),
    "get_image_data_cached": (T.DevLong, T.DevEncoded),
}


class OldMicroscope:
    """Like the old AutoScriptMicroscope: it writes what it is given."""

    def __init__(self) -> None:
        self.fov, self.moves, self.beam = 2e-8, [], None
        self.image = np.zeros((256, 256), dtype=np.float32)

    def place_beam(self, position):
        self.beam = list(position)

    def move_stage(self, position):
        self.moves.append(list(position))  # the old stage sends a NaN x, y or z to absolute_move

    def set_fov(self, fov):
        self.fov = fov

    def get_fov(self):
        return self.fov

    def get_image_data_cached(self, index):
        return json.dumps({"shape": list(self.image.shape), "dtype": str(self.image.dtype)}), self.image.tobytes()


class TimedProxy(Proxy):
    def set_timeout_millis(self, millis):
        self.timeout_millis = millis


class NewProxy(TimedProxy):
    """The same device with an action_hints attribute: what this repository's device code serves."""

    def get_attribute_list(self):
        return ["State", "Status", "action_hints"]

    def read_attribute(self, name):
        return SimpleNamespace(value="{}")


def old(monkeypatch, tmp_path, cls="Scope", proxy=TimedProxy, **kwargs):
    device = OldMicroscope()
    return serve(monkeypatch, tmp_path, {"lab/scope/1": proxy(cls, device, OLD)}, **kwargs), device


def description(server, name):
    tool = server.registered[name]
    return " ".join([tool.description or ""] + [json.dumps(tool.parameters)])


def test_an_old_device_gets_no_text_from_this_repositorys_source(monkeypatch, tmp_path):
    # AutoScriptMicroscope is a class this repository describes in its source (place_beam: fractions of the image).
    server, _ = old(monkeypatch, tmp_path, cls="AutoScriptMicroscope")
    for command in OLD:
        text = description(server, f"AutoScriptMicroscope_{command}")
        assert "fractions of the image" not in text and "NaN" not in text and "leave" not in text.lower(), (command, text)
    assert server.registered["AutoScriptMicroscope_place_beam"].description == "place beam"  # its own Tango doc: none
    new, _ = old(monkeypatch, tmp_path, cls="AutoScriptMicroscope", proxy=NewProxy)
    assert "fractions of the image" in description(new, "AutoScriptMicroscope_place_beam")  # this repository's code: filled in


def test_endpoint_info_lists_the_devices_that_declare_nothing(monkeypatch, tmp_path):
    server, _ = old(monkeypatch, tmp_path)
    info = server.discovery.endpoint_info()
    assert info["devices_without_hints"] == ["Scope"] and info["devices_hints_unreadable"] == []
    new, _ = old(monkeypatch, tmp_path, proxy=NewProxy)
    assert new.discovery.endpoint_info()["devices_without_hints"] == []


@pytest.mark.parametrize("name", ["call_tool", "stop_all", "take_turn", "give_turn"])
def test_the_native_tools_that_act_are_not_marked_read_only(monkeypatch, tmp_path, name):
    server, _ = old(monkeypatch, tmp_path)
    assert server.descriptors[name].acts
    assert server.registered[name].annotations.read_only_hint is False
    assert server.descriptors["turn_status"].acts is False and server.descriptors["endpoint_info"].acts is False


def test_every_native_tool_has_its_flags_from_the_table_or_only_reads(monkeypatch, tmp_path):
    from asyncroscopy.mcp.descriptors import NATIVE

    for role in ("agent", "operator", "monitor"):
        server, _ = old(monkeypatch, tmp_path, role=role)
        for name in server.native_names:
            t, tool = server.descriptors[name], server.registered[name]
            assert tool.annotations.read_only_hint is (not t.acts), (role, name)
            if name in NATIVE and name != "call_tool":
                assert (t.action_role, t.risk, t.acts) == NATIVE[name][:3], (role, name)
            if role == "monitor":
                assert not t.acts, name


def test_on_the_monitor_endpoint_call_tool_reaches_only_reads_and_stays_read_only(monkeypatch, tmp_path):
    server, _ = old(monkeypatch, tmp_path, role="monitor")
    assert "call_tool" in server.native_names and not server.descriptors["call_tool"].acts


def test_a_client_without_a_run_header_holds_the_turn_by_its_session(monkeypatch, tmp_path):
    server, device = old(monkeypatch, tmp_path)

    async def scenario():
        async with Client(server.mcp) as client:
            held = (await client.call_tool("take_turn", {"what": "gui"})).structured_content
            await client.call_tool("Scope_set_fov", {"arg": 3e-8})  # its own call still runs
            return held

    held = asyncio.run(scenario())
    assert held["state"] == "held" and held["run"].startswith("session:") and device.fov == 3e-8
    guard = next(i for i in server.interceptors if type(i).__name__ == "TurnGuard")
    move = server.descriptors["Scope_move_stage"]
    with pytest.raises(ToolError, match="instrument_busy"):  # another client is refused
        guard.before_call(Call(tool=move, arguments={}, call_args=(), run="another-run", scope="another-run"))


def test_a_client_that_nothing_identifies_gets_no_turn(monkeypatch, tmp_path):
    server, _ = old(monkeypatch, tmp_path)
    monkeypatch.setattr(server, "client_scope", lambda: "")
    with pytest.raises(ToolError, match="know the client"):
        server.turns.take_turn()


def test_the_failure_count_is_kept_per_client(monkeypatch, tmp_path):
    server, _ = old(monkeypatch, tmp_path)
    recorder = server.traces.recorder
    assert recorder.note_failure("Scope_set_fov", {"arg": 1}, "boom", "run-a") == 1
    assert recorder.note_failure("Scope_set_fov", {"arg": 1}, "boom", "run-a") == 2
    assert recorder.note_failure("Scope_set_fov", {"arg": 1}, "boom", "run-b") == 1  # a new client starts at one


def test_the_command_timeout_comes_from_the_config_and_has_one_default(monkeypatch, tmp_path):
    from asyncroscopy.mcp.mcp_server import COMMAND_TIMEOUT_MILLIS

    server, _ = old(monkeypatch, tmp_path, command_timeout_s=120)
    assert server.devices["Scope"].proxy.timeout_millis == 120_000 and server.discovery.endpoint_info()["command_timeout_s"] == 120
    plain, _ = old(monkeypatch, tmp_path)
    assert plain.devices["Scope"].proxy.timeout_millis == COMMAND_TIMEOUT_MILLIS


def test_the_microscope_config_gives_its_command_timeout(monkeypatch):
    import importlib.util
    import sys

    from tests.endpoints.test_preconditions import ROOT
    from asyncroscopy.mcp import mcp_server

    spec = importlib.util.spec_from_file_location("launcher_run_mcp_timeout", ROOT / "startup_scripts" / "run_mcp.py")
    run_mcp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run_mcp
    spec.loader.exec_module(run_mcp)
    command = run_mcp.build_command(run_mcp.load_config(ROOT / "configs" / "mcp.yaml"))
    assert mcp_server.parse_args(command[command.index("asyncroscopy.mcp.mcp_server") + 1:]).command_timeout_s == 120.0


def test_the_microscope_config_refuses_a_bad_field_of_view_and_a_nan_position(monkeypatch, tmp_path):
    hints, beam_path, _role = shipped("mcp.yaml")
    server, device = old(monkeypatch, tmp_path, cls="AutoScriptMicroscope", argument_hints=hints, beam_path=beam_path)
    tools = server.tools["AutoScriptMicroscope"]
    for bad in (-1.0, 0.0, 1.0):
        with pytest.raises(ToolError, match="outside"):
            tools["set_fov"](bad)
    with pytest.raises(ToolError, match=r"element 0.*not a finite number"):
        tools["move_stage"]([math.nan, 0.0, 0.0, math.nan, math.nan])
    # Tango refuses a NaN in the old server's STAGE.position write, so a NaN tilt is refused here too.
    with pytest.raises(ToolError, match=r"element 3.*not a finite number"):
        tools["move_stage"]([1e-6, 0.0, 0.0, math.nan, math.nan])
    with pytest.raises(ToolError, match=r"element 3.*outside -35\.\.35"):
        tools["move_stage"]([1e-6, 0.0, 0.0, 40.0, 0.0])  # the STAGE alpha attribute's limits
    assert device.fov == 2e-8 and device.moves == []  # none reached the device
    tools["set_fov"](5e-8)
    tools["move_stage"]([1e-6, 0.0, 0.0, 2.0, 0.0])  # the current tilt sent back keeps it
    assert device.fov == 5e-8 and len(device.moves) == 1


def test_an_agent_gets_the_size_of_a_whole_image_not_the_image(monkeypatch, tmp_path):
    server, _ = old(monkeypatch, tmp_path)
    reply = server.tools["Scope"]["get_image_data_cached"](0)
    assert "payload" not in reply and reply["payload_bytes"] == 256 * 256 * 4 and reply["metadata"]["shape"] == [256, 256]
    operator, _ = old(monkeypatch, tmp_path, role="operator")
    assert len(operator.tools["Scope"]["get_image_data_cached"](0)["payload"]) > 256 * 256 * 4


class OldCorrector:
    """Like the old CORRECTOR (initial-testing hardware/corrector.py): no action_hints, a class name no config lists."""

    def get_info(self):
        return "{}"

    def measure_c1a1(self):
        return "{}"

    def correct_aberration(self, args):
        return "{}"

    def set_aberrations_coeff_sim(self, text):
        pass


CORRECTOR = {"get_info": (T.DevVoid, T.DevString), "measure_c1a1": (T.DevVoid, T.DevString),
             "correct_aberration": (T.DevString, T.DevString), "set_aberrations_coeff_sim": (T.DevString, T.DevVoid)}


def test_a_corrector_is_held_by_what_it_does_not_by_its_class_name(monkeypatch, tmp_path):
    import yaml

    from tests.endpoints.test_preconditions import ROOT

    rules = yaml.safe_load((ROOT / "configs" / "mcp.yaml").read_text(encoding="utf-8"))["mcp"]["needs_approval"]
    proxies = {"lab/corr/1": Proxy("SomeCorrector", OldCorrector(), CORRECTOR), "lab/scope/1": Proxy("Scope", OldMicroscope(), OLD)}
    server = serve(monkeypatch, tmp_path, proxies, needs_approval=rules)
    assert server.devices["SomeCorrector"].corrector and not server.devices["Scope"].corrector
    held = {name for name in server.registered if not server.descriptors[name].native and server.permissions.entry(name)["needs_approval"]}
    assert {"SomeCorrector_measure_c1a1", "SomeCorrector_correct_aberration", "SomeCorrector_set_aberrations_coeff_sim"} <= held
    assert "SomeCorrector_get_info" not in held and not any(n.startswith("Scope_") for n in held)
    with pytest.raises(ValueError, match="unknown device kind"):
        serve(monkeypatch, tmp_path, proxies, needs_approval={"@correctors": ["@high"]})


def _launcher():
    import importlib.util
    import sys

    from tests.endpoints.test_preconditions import ROOT

    spec = importlib.util.spec_from_file_location("launcher_run_mcp_old_keys", ROOT / "startup_scripts" / "run_mcp.py")
    run_mcp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run_mcp
    spec.loader.exec_module(run_mcp)
    return run_mcp


# The keys of the GUI's live config of 2026-11-28 that the launcher refused (a copy of its mcp section, abridged).
OLD_GUI_YAML = """
tango: {host: tango.example.test, port: 9094}
mcp:
  name: Old_MCP
  transport: streamable-http
  http_host: 127.0.0.1
  http_port: 8001
  data_device_address: asyncroscopy/data/default
  quiet: true
  blocked_classes: [DataBase, DServer]
  blocked_functions:
    '*': [Init, Kill, RestartServer]
    DATA: [configure, start_tiled_server]
    CEOSCorrector: [correct_aberration, measure_c1a1]
  include_only_functions: []
  tool_log: ''
  analysis_url: http://analysis.example.test/mcp
  endpoint_role: agent
  trace: outputs/trace/mcp_agent.jsonl
"""


def test_an_old_config_starts_with_its_blocked_functions_kept_from_agents_and_its_analysis_url_in_urls(tmp_path, capsys):
    import yaml

    from asyncroscopy.mcp import mcp_server

    path = tmp_path / "run_mcp_gui.yaml"
    path.write_text(OLD_GUI_YAML, encoding="utf-8")
    run_mcp = _launcher()
    config = run_mcp.load_config(path)
    warned = capsys.readouterr().err
    assert "the agent endpoint does not run those commands" in warned and "analysis_url is read as mcp.urls.analysis" in warned
    assert config.mcp.agent_never["CEOSCorrector"] == ["correct_aberration", "measure_c1a1"] and not config.mcp.never

    def never_of(cfg):
        command = run_mcp.build_command(cfg)
        return json.loads(mcp_server.parse_args(command[command.index("asyncroscopy.mcp.mcp_server") + 1:]).never_json)

    assert never_of(config)["DATA"] == ["configure", "start_tiled_server"]
    assert never_of(run_mcp.operator_config(replace(config, mcp=replace(config.mcp, operator_port=8002)))) == {}  # as before: agents only
    command = run_mcp.build_command(config)
    args = mcp_server.parse_args(command[command.index("asyncroscopy.mcp.mcp_server") + 1:])
    assert json.loads(args.urls_json)["analysis"] == "http://analysis.example.test/mcp"
    # It gives no needs_approval: the packaged config's holds, read from that file, and the warning names them.
    packaged = yaml.safe_load(run_mcp.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))["mcp"]["needs_approval"]
    assert config.mcp.needs_approval == packaged and packaged.get("@corrector") and "WARNING" in warned and "needs_approval is not given" in warned
    assert json.loads(args.needs_approval_json) == packaged
    path.write_text(OLD_GUI_YAML + "  needs_approval: {}\n", encoding="utf-8")  # an explicit choice of no holds is kept
    assert run_mcp.load_config(path).mcp.needs_approval == {}
    path.write_text(OLD_GUI_YAML + "  urls: {analysis: http://other.example.test/mcp}\n", encoding="utf-8")
    with pytest.raises(Exception, match="disagree"):
        run_mcp.load_config(path)


def test_a_never_command_is_refused_on_the_agent_endpoint_and_not_served_elsewhere(monkeypatch, tmp_path):
    server, device = old(monkeypatch, tmp_path, never={"Scope": ["set_fov"]})
    assert server.permissions.entry("Scope_set_fov")["never"] and not server.permissions.entry("Scope_get_fov")["never"]

    async def call():
        async with Client(server.mcp) as client:
            return await client.call_tool("Scope_set_fov", {"arg": 3e-8}, raise_on_error=False)

    assert asyncio.run(call()).is_error and device.fov == 2e-8
    operator, _ = old(monkeypatch, tmp_path, role="operator", never={"Scope": ["set_fov"]})
    assert "Scope_set_fov" not in operator.registered and "Scope_get_fov" in operator.registered
    with pytest.raises(ValueError, match="not @high"):
        old(monkeypatch, tmp_path, never={"Scope": ["@high"]})


class StageCtx:
    """A block context whose get_stage reads ``stage``; it records each call."""

    def __init__(self, stage):
        self.stage, self.calls = stage, []

    async def call(self, pattern, arguments=None):
        self.calls.append((pattern, arguments))
        return list(self.stage) if pattern == "*_get_stage" else None


def test_a_workflow_never_sends_nan_and_keeps_an_unknown_tilt_as_null():
    from asyncroscopy.workflows.blocks import BlockFailed
    from asyncroscopy.workflows.measure_blocks import _move_to
    from asyncroscopy.workflows.shipped_blocks import _move_rest, _stage_reading

    nan = float("nan")
    assert _stage_reading([1e-6, 2e-6, 0.0, nan, 0.0]) == [1e-6, 2e-6, 0.0, None, 0.0]
    with pytest.raises(BlockFailed, match="x, y or z"):
        _stage_reading([nan, 0.0, 0.0, 0.0, 0.0])
    ctx = StageCtx([0.0, 0.0, 1e-7, 12.5, 0.0])  # the stage reads alpha now: that value is used
    assert asyncio.run(_move_rest(ctx, [1e-7, None, 0.0])) == [1e-7, 12.5, 0.0]
    ctx = StageCtx([0.0, 0.0, 1e-7, nan, 0.0])  # alpha unknown now too: refused, nothing moved
    with pytest.raises(BlockFailed, match="alpha, so it was not moved"):
        asyncio.run(_move_to(ctx, {"x_m": 1e-6, "y_m": 0.0}, None))
    assert not any(pattern == "*_move_stage" for pattern, _ in ctx.calls)
    ctx = StageCtx([0.0, 0.0, 1e-7, 3.0, 0.0])
    out = asyncio.run(_move_to(ctx, {"x_m": 1e-6, "y_m": 0.0}, None))
    moved = [a for p, a in ctx.calls if p == "*_move_stage"]
    assert moved == [{"position": [1e-6, 0.0, 1e-7, 3.0, 0.0]}] and json.dumps(out, allow_nan=False)
