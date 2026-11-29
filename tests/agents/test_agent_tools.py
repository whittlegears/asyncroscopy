"""endpoint_info.agent_tools is exactly the tool set the general agent gives its model."""

import asyncio
import fnmatch
from types import SimpleNamespace

import pytest

from asyncroscopy.agents.config import AgentConfig
from asyncroscopy.agents.graphs import general
from asyncroscopy.core.names import devices_of_kind
from asyncroscopy.mcp.agent_tools import for_model
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.safety.policy import is_envelope_device, is_probe_device, is_stem_device

NATIVE = ["list_data", "view_data", "list_devices", "list_skills", "load_skill", "skills_for", "endpoint_info", "action_space", "run_job", "wait_for_job"]
TWIN = {
    "DigitalTwin": ["get_stage", "move_stage", "get_parameters", "acquire_scanned_image", "acquire_spectrum", "set_fov", "get_fov",
                    "set_defocus", "place_beam", "blank_beam", "unblank_beam", "set_beam_current", "get_detectors", "State", "Status"],
    "Mapper": ["reserve", "start", "job_status", "results", "release", "abort", "State"],
}
RAMAN = {"Raman": ["acquire", "set_laser_power", "get_laser_power", "move_stage", "State", "Status"]}
ANALYSIS = ["assemble_map", "score_map", "map_info", "get_region", "list_pois", "add_poi", "list_scorers",
            "analysis_job_status", "analysis_job_results", "calculate_probe_size"]


class EndpointConfig(AgentConfig):
    """An AgentConfig whose endpoint and analysis server offer fixed tool names."""

    def __init__(self, own, info):
        super().__init__(analysis_url=info["urls"]["analysis"] or "")
        self.own, self.endpoint = sorted(own), info

    async def info(self):
        return self.endpoint

    async def tools(self, include_analysis=True, allow=None):
        names = self.own + (ANALYSIS if include_analysis else [])
        return [SimpleNamespace(name=n) for n in names if any(fnmatch.fnmatch(n, p) for p in allow or ["*"])]

    def chat_model(self):
        return "model"


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

    def make(devices, analysis_url):
        server = MCPServer("t", "localhost", 1, blocked_classes=[], needs_approval={}, data_device_address="d",
                           verbose=False, urls={"analysis": analysis_url})
        server.tools = {prefix: dict.fromkeys(commands) for prefix, commands in devices.items()}
        for prefix, commands in devices.items():  # this mirrors what discovery finds for each device
            server.add_device(prefix, None, prefix, stem=is_stem_device(commands), probe=is_probe_device(commands), envelope=is_envelope_device(commands))
            for command in commands:
                server._describe(prefix, prefix, command, None)
        server.native_names = set(NATIVE)
        return server

    return make


def general_agent_tools(server, monkeypatch, tmp_path):
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(tmp_path / "memory"))
    monkeypatch.delenv("ASYNCROSCOPY_AGENT_TOOLS", raising=False)
    given = {}
    monkeypatch.setattr(general, "create_agent", lambda model, tools, **_: given.setdefault("tools", tools))
    config = EndpointConfig(server.tool_names(), server.discovery.endpoint_info())
    asyncio.run(general.make_graph({"configurable": {"agent_config": config, "claim_check": False}}))
    return sorted(t.name for t in given["tools"]), config


@pytest.mark.parametrize("devices,analysis_url", [
    (TWIN, "http://127.0.0.1:8003/mcp"),
    (TWIN, ""),
    (RAMAN, ""),
])
def test_endpoint_info_agent_tools_are_the_general_agents_tools(endpoint, monkeypatch, tmp_path, devices, analysis_url):
    server = endpoint(devices, analysis_url)
    picked, config = general_agent_tools(server, monkeypatch, tmp_path)
    patterns = server.discovery.endpoint_info()["agent_tools"]
    offered = config.own + ANALYSIS
    assert picked == sorted(n for n in offered if for_model(n, patterns))
    assert "endpoint_info" not in picked and "list_skills" not in picked and "skills_for" not in picked and "load_skill" in picked


def test_a_stem_gets_its_role_selection_and_the_analysis_waits_only_without_an_analysis_server(endpoint, monkeypatch, tmp_path):
    with_analysis, _ = general_agent_tools(endpoint(TWIN, "http://127.0.0.1:8003/mcp"), monkeypatch, tmp_path)
    assert "DigitalTwin_get_parameters" in with_analysis and "assemble_map" in with_analysis
    assert "DigitalTwin_get_stage" in with_analysis and "DigitalTwin_get_fov" in with_analysis and "add_poi" not in with_analysis
    assert "DigitalTwin_set_beam_current" not in with_analysis and "DigitalTwin_get_detectors" not in with_analysis
    assert "Mapper_reserve" not in with_analysis and "Mapper_abort" in with_analysis
    assert "analysis_job_status" not in with_analysis and "calculate_probe_size" not in with_analysis
    without, _ = general_agent_tools(endpoint(TWIN, ""), monkeypatch, tmp_path)
    assert set(without) - set(with_analysis) == {"analysis_job_status", "analysis_job_results"}


def test_another_instrument_gets_its_own_tools_but_not_state_or_analysis(endpoint, monkeypatch, tmp_path):
    picked, _ = general_agent_tools(endpoint(RAMAN, ""), monkeypatch, tmp_path)
    assert "Raman_set_laser_power" in picked and "Raman_State" not in picked and "assemble_map" not in picked


# An AFM twin mapped through the yaml profile. The Mapper must not make it look like a STEM.
AFM_MAPPED = {
    "AFMTwin": ["approach_tip", "retract_tip", "move_xy", "get_status", "acquire_topography", "acquire_force_curve",
                "get_setpoint_v", "set_setpoint_v", "get_map_profile", "State", "Status"],
    "AFMTwinJob": ["reserve", "start", "abort", "job_status", "results", "release", "State"],
    "Mapper": ["reserve", "start", "job_status", "results", "release", "abort", "get_reservation", "State"],
}


def test_a_mapper_on_another_instrument_keeps_its_own_tools_and_gets_the_map_tools(endpoint, monkeypatch, tmp_path):
    server = endpoint(AFM_MAPPED, "http://127.0.0.1:8003/mcp")
    info = server.discovery.endpoint_info()
    assert devices_of_kind(info, "stem") == [] and devices_of_kind(info, "map") == ["Mapper"]
    picked, _ = general_agent_tools(server, monkeypatch, tmp_path)
    for tool in ("AFMTwin_retract_tip", "AFMTwin_approach_tip", "AFMTwin_move_xy", "AFMTwinJob_abort", "Mapper_abort"):
        assert tool in picked, tool
    assert "assemble_map" in picked and "score_map" in picked  # its maps are stitched and scored too
    assert "AFMTwin_State" not in picked and "analysis_job_status" not in picked
    without, _ = general_agent_tools(endpoint(AFM_MAPPED, ""), monkeypatch, tmp_path)
    assert set(without) - set(picked) == {"analysis_job_status", "analysis_job_results"}


def test_the_stem_twins_selection_is_its_role_tools_then_the_profiles_globs(endpoint):
    from asyncroscopy.agents.profile import load_profile

    server = endpoint(TWIN, "http://127.0.0.1:8003/mcp")
    info = server.discovery.endpoint_info()
    assert devices_of_kind(info, "stem") == ["DigitalTwin"]
    tools = load_profile("default").tools  # the role list and the globs are the default agent profile's data
    by_role = [p for p in info["agent_tools"] if p in info["tools"] and info["tools"][p]["device"]]
    assert by_role and all(info["tools"][p]["role"] in tools.roles for p in by_role)
    assert info["agent_tools"] == [*by_role, *tools.stem, *tools.generic, "load_skill"]
    assert "stage.move" in tools.roles and "run_job" in tools.generic and info["agent_tools_warnings"] == []


def test_the_team_operator_on_a_mapped_afm_gets_the_afms_own_tools(endpoint, tmp_path, monkeypatch):
    from asyncroscopy.agents.graphs.team import TeamGraph

    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(tmp_path / "memory"))
    names = [f"{prefix}_{c}" for prefix, cs in AFM_MAPPED.items() for c in cs] + NATIVE
    config = EndpointConfig(names, endpoint(AFM_MAPPED, "http://127.0.0.1:8003/mcp").discovery.endpoint_info())
    roles = asyncio.run(TeamGraph(config).tools_by_role())
    operator = {t.name for t in roles["operator"]}
    assert {"AFMTwin_retract_tip", "AFMTwin_approach_tip", "AFMTwin_move_xy", "AFMTwinJob_abort", "Mapper_abort"} <= operator


def test_tools_for_agent_programs_are_never_given_to_a_model_under_any_shipped_profile():
    from asyncroscopy.agents.profile import PROFILES
    from asyncroscopy.mcp.agent_tools import tool_lists

    for path in sorted(PROFILES.glob("*.yaml")):
        lists = tool_lists(path)
        for name in ("notes_for", "skills_for", "list_skills", "endpoint_info"):
            assert not for_model(name, ["*"], lists), (path.name, name)
