"""A profile selects a model's device tools by canonical role, not by tool name, on every device of the endpoint."""

import asyncio
import fnmatch
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from asyncroscopy.agents.config import AgentConfig
from asyncroscopy.agents.graphs import general
from asyncroscopy.core.names import READ_ROLES
from asyncroscopy.mcp.action_roles import role_for
from asyncroscopy.mcp.agent_tools import for_model, select_agent_tools, tool_lists
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.safety.policy import is_envelope_device, is_probe_device, is_stem_device

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catalogs import catalog, info_of  # noqa: E402

NATIVE = ["list_data", "view_data", "list_devices", "load_skill", "endpoint_info", "find_tools", "call_tool", "run_job", "wait_for_job"]
# A made-up microscope that declares nothing, and a separate spectrometer whose acquisition has no "spectrum" in its name.
SCOPE = {"Scope": ["acquire_scanned_image", "blank_beam", "unblank_beam", "move_stage", "get_stage", "set_fov", "State", "Status"]}
RULED = {**SCOPE, "LossMeter": ["acquire_loss_curve", "set_gain", "State"]}  # "curve" gives acquire.spectrum by rule
DECLARED = {**SCOPE, "Counter": ["collect", "State"]}
COUNTER_HINTS = {"collect": {"role": "acquire.spectrum", "risk": "high"}}
# A device whose command is named like an acquisition but declares a role the profile does not list.
ODD = {**SCOPE, "Gizmo": ["acquire_spectrum", "State"]}
GIZMO_HINTS = {"acquire_spectrum": {"role": "calibration", "risk": "high"}}


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

    def make(devices, hints=None):
        server = MCPServer("t", "localhost", 1, blocked_classes=[], needs_approval={}, data_device_address="d",
                           verbose=False, urls={"analysis": "http://example.invalid/mcp"})
        server.tools = {prefix: dict.fromkeys(commands) for prefix, commands in devices.items()}
        for prefix, commands in devices.items():
            server.add_device(prefix, None, prefix, stem=is_stem_device(commands), probe=is_probe_device(commands),
                              envelope=is_envelope_device(commands), hints=(hints or {}).get(prefix, {}))
            for command in commands:
                server._describe(prefix, prefix, command, None)
        server.native_names = set(NATIVE)
        return server

    return make


class EndpointConfig(AgentConfig):
    def __init__(self, own, info):
        super().__init__(analysis_url=info["urls"]["analysis"] or "")
        self.own, self.endpoint = sorted(own), info

    async def info(self):
        return self.endpoint

    async def tools(self, include_analysis=True, allow=None):
        return [SimpleNamespace(name=n) for n in self.own if any(fnmatch.fnmatch(n, p) for p in allow or ["*"])]

    def chat_model(self):
        return "model"


def agent_tools(server, monkeypatch, tmp_path):
    """The tools the general agent gives its model on ``server``."""
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(tmp_path / "memory"))
    monkeypatch.delenv("ASYNCROSCOPY_AGENT_TOOLS", raising=False)
    given = {}
    monkeypatch.setattr(general, "create_agent", lambda model, tools, **_: given.setdefault("tools", tools))
    config = EndpointConfig(server.tool_names(), server.discovery.endpoint_info())
    asyncio.run(general.make_graph({"configurable": {"agent_config": config, "claim_check": False}}))
    return sorted(t.name for t in given["tools"])


@pytest.mark.parametrize("devices,hints,spectrometer", [
    (RULED, {}, "LossMeter_acquire_loss_curve"),
    (DECLARED, {"Counter": COUNTER_HINTS}, "Counter_collect"),
])
def test_a_separate_spectrometers_acquisition_is_selected_by_its_role(endpoint, monkeypatch, tmp_path, devices, hints, spectrometer):
    server = endpoint(devices, hints)
    info = server.discovery.endpoint_info()
    assert info["tools"][spectrometer]["role"] == "acquire.spectrum"
    assert spectrometer in info["agent_tools"]  # by exact name, which SciAgentGUI matches as a glob
    picked = agent_tools(server, monkeypatch, tmp_path)
    assert spectrometer in picked and "Scope_acquire_scanned_image" in picked and "Scope_get_stage" in picked
    assert picked == sorted(n for n in server.tool_names() if for_model(n, info["agent_tools"]))  # the graph and the bridge agree
    assert not any(n.endswith(("_State", "_Status", "_set_gain")) for n in picked)


def test_a_declared_role_outside_the_list_is_not_selected_whatever_the_name(endpoint, monkeypatch, tmp_path):
    server = endpoint(ODD, {"Gizmo": GIZMO_HINTS})
    info = server.discovery.endpoint_info()
    assert info["tools"]["Gizmo_acquire_spectrum"]["role"] == "calibration"
    assert not for_model("Gizmo_acquire_spectrum", info["agent_tools"])
    assert "Gizmo_acquire_spectrum" not in agent_tools(server, monkeypatch, tmp_path)


def test_the_cap_leaves_tools_out_with_a_warning_and_call_tool_still_reaches_them(endpoint, tmp_path):
    profile = tmp_path / "small.yaml"
    profile.write_text("extends: default\ntools:\n  max_role_tools: 3\n", encoding="utf-8")
    server = endpoint(RULED)
    server.discovery.agent_profile = profile
    info = server.discovery.endpoint_info()
    roles = tool_lists(profile).roles
    by_role = [p for p in info["agent_tools"] if p in info["tools"] and info["tools"][p]["device"]]
    assert len(by_role) == 3
    # Most needed first: the cut keeps the tools of the earliest roles in the list.
    assert [roles.index(info["tools"][p]["role"]) for p in by_role] == sorted(roles.index(info["tools"][p]["role"]) for p in by_role)
    (warning,) = info["agent_tools_warnings"]
    left_out = [n for n in server.tool_names() if info["tools"].get(n, {}).get("role") in roles and n not in by_role
                and not n.endswith(("_State", "_Status"))]
    assert left_out and all(n in warning and not for_model(n, info["agent_tools"]) for n in left_out)
    # find_tools and call_tool hide only themselves and not_for_models (this fake server registers no tools to run).
    assert "find_tools" in warning and not set(left_out) & server.discovery.hidden_from_models()


def test_an_uncut_selection_has_no_warning(endpoint):
    assert endpoint(RULED).discovery.endpoint_info()["agent_tools_warnings"] == []


def test_a_profile_role_must_be_a_role(tmp_path):
    profile = tmp_path / "bad.yaml"
    profile.write_text("extends: default\ntools:\n  roles: [acquire.spectra]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="acquire.spectra"):
        tool_lists(profile)


def test_the_digital_twin_keeps_every_tool_of_the_old_curated_set():
    from asyncroscopy.instruments.common.sample import SAMPLE
    from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin
    from asyncroscopy.jobs.mapping.mapper import Mapper

    tools = info_of(catalog({"DigitalTwin": DigitalTwin, "Mapper": Mapper, "SAMPLE": SAMPLE}))["tools"]
    selection = select_agent_tools(set(tools), True, stem=True, maps=True, tools=tools)
    old = ["DigitalTwin_get_stage", "DigitalTwin_get_fov", "DigitalTwin_move_stage", "DigitalTwin_acquire_scanned_image",
           "DigitalTwin_acquire_spectrum", "DigitalTwin_place_beam", "DigitalTwin_place_beam_at", "DigitalTwin_blank_beam",
           "DigitalTwin_unblank_beam", "DigitalTwin_set_fov", "DigitalTwin_set_defocus", "DigitalTwin_set_image_shift",
           "DigitalTwin_get_image_shift", "DigitalTwin_aim_image_shift", "DigitalTwin_get_parameters", "SAMPLE_get_sample", "Mapper_abort"]
    assert [n for n in old if not for_model(n, selection.patterns)] == [] and selection.left_out == ()
    # Operator work stays off the model's list.
    for name in ("DigitalTwin_Connect", "DigitalTwin_calibrate_screen_current", "DigitalTwin_clear_stop", "Mapper_reserve", "Mapper_revise"):
        assert not for_model(name, selection.patterns), name


def test_no_declared_device_command_of_the_twin_stack_is_other_and_new_roles_keep_acting():
    from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin
    from asyncroscopy.jobs.mapping.mapper import Mapper
    from asyncroscopy.jobs.tuning.tuner import Tuner

    tools = catalog({"DigitalTwin": DigitalTwin, "Mapper": Mapper, "Tuner": Tuner}).tools.values()
    assert [t.name for t in tools if t.device and t.role == "other"] == []
    # A command is a read only when its role is one; Connect, revise, renew_lease and the rest still act.
    assert all(t.acts for t in tools if t.device and t.role not in READ_ROLES)
    assert not any(t.acts for t in tools if t.name == "DigitalTwin_get_fov")


@pytest.mark.parametrize("command,role,envelope", [
    ("initialize_eels", "detector.setup", False), ("Connect", "connection", False), ("reconnect", "connection", False),
    ("stop_tiled_server", "connection", False), ("refresh_params", "connection", False), ("register_stage", "connection", False),
    ("clear_stop", "stop.clear", False), ("calibrate_screen_current", "calibration", False), ("register_path", "data.write", False),
    ("segment", "data.write", False), ("move_probe", "beam.place", False), ("feedback_on", "probe.feedback", False),
    ("pick_up_tip", "sample.handle", False), ("measure_c1a1", "optics.aberration", False), ("correct_aberration", "optics.aberration", False),
    ("set_aberrations_coeff_sim", "setting.set", False), ("aim_image_shift", "optics.shift", False), ("set_image_shift", "optics.shift", False),
    ("get_fov", "optics.read", False), ("get_image_shift", "optics.read", False), ("get_diffraction_shift", "setting.read", False),
    ("set_diffraction_shift", "setting.set", False), ("insert", "setting.set", False), ("configure", "setting.set", False),
    ("indent", "acquire.other", False), ("acquire_eels_spectrum", "acquire.spectrum", False),
    ("revise", "job.revise", True), ("renew_lease", "job.hold", True), ("abort", "job.abort", True),
    # A read-like name gets a read role; a setter word wins over a server word; register goes by what it registers.
    ("read_image_shift_limit_m", "optics.read", False), ("read_feedback_on_bool", "setting.read", False),
    ("read_tiled_server", "setting.read", False), ("check_server", "setting.read", False),
    ("set_skills_service", "setting.set", False), ("set_refresh_rate", "setting.set", False),
    ("register_save_path", "data.write", False), ("register_detector", "connection", False),
])
def test_the_rules_place_commands_that_declare_nothing(command, role, envelope):
    assert role_for("AnyDevice", command, envelope=envelope) == role


def test_a_rule_read_role_does_not_make_a_command_the_policy_does_not_know_observe():
    from asyncroscopy.mcp.descriptors import DeviceInfo, describe_command

    tool = describe_command(DeviceInfo("Box", "Box"), "check_server", overrides={}, routine=None, warnings=[])
    assert tool.action_role == "setting.read" and tool.acts  # the safety policy, not the role rule, says it acts


def test_exact_names_are_globs_that_match_only_themselves():
    from asyncroscopy.mcp.agent_tools import exact_glob

    for name in ("Scope_get_stage", "Odd[1]_read?", "star*_x"):
        glob = exact_glob(name)
        assert fnmatch.fnmatchcase(name, glob) and not fnmatch.fnmatchcase(name + "x", glob)
    assert not fnmatch.fnmatchcase("Odd1_reads", exact_glob("Odd[1]_read?"))


def test_categories_follow_what_a_role_does():
    from asyncroscopy.agents.catalog import ToolCatalog, ToolInfo

    tools = ToolCatalog([ToolInfo("D_aim", "D", "aim", "optics.shift", "high", True), ToolInfo("D_fix", "D", "fix", "optics.aberration", "high", True),
                         ToolInfo("D_init", "D", "init", "detector.setup", "high", True)])
    assert [tools.category(n) for n in ("D_aim", "D_fix", "D_init")] == ["move", "aberration", "settings"]
