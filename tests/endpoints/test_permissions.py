"""Permissions (docs/MCP/permissions.md): the agent endpoint holds calls of an ``approve`` tool, the operator endpoint
decides them, and the settings live in the permissions file. Real MCP servers over the session's Tango devices."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest
import tango
import uvicorn
from fastmcp import Client
from fastmcp.exceptions import ToolError
from langgraph.graph import END, START, StateGraph

from asyncroscopy.agents.mcp_tools import McpServer
from asyncroscopy.core.names import CALLER_HEADER, RUN_HEADER
from asyncroscopy.mcp.mcp_server import MCPServer
from asyncroscopy.safety.permissions import PermissionStore, iso_utc, seconds_of
from asyncroscopy.workflows.graph import Workflow, WorkflowState
from asyncroscopy.workflows.runner import resume_workflow, run_workflow

DOSE = "SAMPLE_get_dose"
SAMPLE = "asyncroscopy/sample/mapping"
TWIN = "asyncroscopy/digitaltwin/default"


@pytest.fixture
def stack(monkeypatch, tango_ctx, tmp_path):
    """make(role, *devices, needs_approval=...) -> an MCPServer on the session devices, sharing one permissions file."""
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda name: tango.DeviceProxy(tango_ctx.get_device_access(name)))
    permissions_file = tmp_path / "permissions.json"

    def make(role, *names, needs_approval=None, urls=None, **options):
        database = type("Db", (), {"get_device_exported": lambda self, p: type("E", (), {"value_string": list(names)})()})()
        server = MCPServer("perm-test", "localhost", 1, blocked_classes=[], needs_approval=needs_approval or {},
                           data_device_address="asyncroscopy/data/default", verbose=False, endpoint_role=role, database=database,
                           permissions_file=str(permissions_file), urls=urls, **options)
        server.setup(print_summary=False)
        return server

    make.permissions_file = permissions_file
    return make


async def call(server, name, arguments=None):
    async with Client(server.mcp) as client:
        return await client.call_tool(name, arguments or {}, raise_on_error=False)


async def operator_call(server, name, arguments=None):
    async with Client(server.mcp) as client:
        return (await client.call_tool(name, arguments or {})).structured_content


def run(coro):
    return asyncio.run(coro)


def held_pair(stack):
    return stack("agent", SAMPLE, needs_approval={"SAMPLE": ["get_dose"]}), stack("operator", SAMPLE)


def test_a_held_call_returns_approval_required_and_resending_it_gives_the_same_request(stack):
    agent, operator = held_pair(stack)
    first = run(call(agent, DOSE, {"request": "{}"}))
    assert first.is_error
    held = first.structured_content
    assert held["status"] == "approval_required" and held["tool"] == DOSE and held["arguments"] == {"request": "{}"}
    assert held["acts"] is False and held["risk"] == "low" and len(held["arguments_sha256"]) == 64
    assert held["expires_at"].endswith("Z") and "waiting for a person" in first.content[0].text
    again = run(call(agent, DOSE, {"request": "{}"}))
    assert again.structured_content["request_id"] == held["request_id"]
    through = run(call(agent, "call_tool", {"name": DOSE, "arguments": {"request": "{}"}}))
    assert through.structured_content["request_id"] == held["request_id"]
    pending = run(operator_call(operator, "list_pending_approvals"))["result"]
    assert [p["request_id"] for p in pending] == [held["request_id"]]
    assert set(pending[0]) == {"request_id", "tool", "arguments", "acts", "risk", "requested_at", "expires_at", "requested_by"}
    other = run(call(agent, DOSE, {"request": '{"x_m": 0.0, "y_m": 0.0}'}))
    assert other.structured_content["request_id"] != held["request_id"]


def test_an_approved_call_runs_once_and_the_next_one_is_held_again(stack):
    agent, operator = held_pair(stack)
    held = run(call(agent, DOSE, {"request": "{}"})).structured_content
    approved = run(operator_call(operator, "approve_call", {"request_id": held["request_id"]}))
    assert approved["status"] == "approved"
    ran = run(call(agent, DOSE, {"request": "{}"}))
    assert not ran.is_error and json.loads(ran.structured_content["result"])
    after = run(call(agent, DOSE, {"request": "{}"}))
    assert after.structured_content["status"] == "approval_required" and after.structured_content["request_id"] != held["request_id"]
    assert run(operator_call(operator, "list_pending_approvals"))["result"][0]["request_id"] == after.structured_content["request_id"]
    with pytest.raises(ToolError, match="no pending request"):
        run(operator_call(operator, "approve_call", {"request_id": held["request_id"]}))


def test_a_denied_call_says_denied_with_the_reason(stack):
    agent, operator = held_pair(stack)
    held = run(call(agent, DOSE, {"request": "{}"})).structured_content
    run(operator_call(operator, "deny_call", {"request_id": held["request_id"], "reason": "not on this sample"}))
    denied = run(call(agent, DOSE, {"request": "{}"}))
    assert denied.is_error
    assert denied.structured_content == {"status": "denied", "request_id": held["request_id"], "reason": "not on this sample"}
    assert "denied by a person: not on this sample" in denied.content[0].text
    assert run(operator_call(operator, "list_pending_approvals"))["result"] == []


def test_held_calls_and_approvals_expire(tmp_path):
    now = [1_800_000_000.0]
    store = PermissionStore(tmp_path / "permissions.json", "tango://h:1", approval_ttl_s=600, clock=lambda: now[0])
    held = store.request("T", {"a": 1}, True, "high", "me")
    assert seconds_of(held["expires_at"]) == now[0] + 600 and held["requested_at"] == iso_utc(now[0])
    now[0] += 601
    assert store.pending() == []
    renewed = store.request("T", {"a": 1}, True, "high", "me")
    assert renewed["request_id"] != held["request_id"] and renewed["status"] == "pending"
    store.approve(renewed["request_id"])
    now[0] += 601
    assert store.request("T", {"a": 1}, True, "high", "me")["status"] == "pending"
    with pytest.raises(ValueError, match="no pending request"):
        store.approve(renewed["request_id"])


def test_pending_writes_the_state_file_only_when_a_request_expired(tmp_path):
    now = [1_800_000_000.0]
    store = PermissionStore(tmp_path / "permissions.json", "tango://h:1", approval_ttl_s=600, clock=lambda: now[0])
    held = store.request("T", {"a": 1}, True, "high", "me")
    old = 1_000_000_000
    os.utime(store.state_path, (old, old))
    assert [p["request_id"] for p in store.pending()] == [held["request_id"]]
    assert store.state_path.stat().st_mtime == old
    now[0] += 601
    assert store.pending() == []
    assert store.state_path.stat().st_mtime != old
    assert json.loads(store.state_path.read_text(encoding="utf-8"))["tango://h:1"]["requests"] == {}


def test_never_cannot_be_set_and_disconnect_is_never_run(stack):
    agent = stack("agent", TWIN)
    operator = stack("operator", TWIN)
    assert "DigitalTwin_Disconnect" not in operator.registered
    info = agent.discovery.endpoint_info()
    assert info["tools"]["DigitalTwin_Disconnect"]["permission"] == "never"
    refused = agent.permissions.check("DigitalTwin_Disconnect", {})
    assert refused.is_error and refused.structured_content == {"status": "never", "tool": "DigitalTwin_Disconnect"}
    with pytest.raises(ToolError, match="allow, approve or default"):
        run(operator_call(operator, "set_permission", {"tool": "DigitalTwin_get_stage", "permission": "never"}))
    with pytest.raises(ToolError, match="cannot be set"):
        run(operator_call(operator, "set_permission", {"tool": "DigitalTwin_Disconnect", "permission": "allow"}))
    with pytest.raises(ToolError, match="allow or approve"):
        run(operator_call(operator, "set_group_permission", {"group": "acts", "permission": "never"}))
    permissions = run(operator_call(operator, "get_permissions"))
    assert permissions["tools"]["DigitalTwin_Disconnect"] == {**permissions["tools"]["DigitalTwin_Disconnect"], "permission": "never", "settable": False}
    assert permissions["tools"]["stop_all"]["settable"] is False and permissions["tools"]["DigitalTwin_blank_beam"]["permission"] == "allow"


def test_settings_round_trip_through_the_permissions_file(stack):
    agent, operator = held_pair(stack)

    def saved():
        return json.loads(Path(stack.permissions_file).read_text(encoding="utf-8"))[agent.stack_id]

    before = run(operator_call(operator, "get_permissions"))["tools"]
    assert (before[DOSE]["permission"], before[DOSE]["source"]) == ("approve", "config")
    assert before["SAMPLE_get_sample"]["source"] == "group" and before["stop_all"]["source"] == "fixed"
    run(operator_call(operator, "set_permission", {"tool": DOSE, "permission": "allow"}))
    assert saved()["tools"] == {DOSE: "allow"}
    assert run(operator_call(operator, "get_permissions"))["tools"][DOSE]["source"] == "tool"
    assert not run(call(agent, DOSE, {"request": "{}"})).is_error
    run(operator_call(operator, "set_permission", {"tool": DOSE, "permission": "default"}))
    assert saved()["tools"] == {}
    assert run(call(agent, DOSE, {"request": "{}"})).structured_content["status"] == "approval_required"
    groups = run(operator_call(operator, "set_group_permission", {"group": "reads", "permission": "approve"}))["groups"]
    assert groups == {"reads": "approve", "acts": "allow"} and saved()["groups"] == {"reads": "approve"}
    assert agent.discovery.endpoint_info()["tools"]["SAMPLE_get_sample"]["permission"] == "approve"
    assert run(call(agent, "SAMPLE_get_sample")).structured_content["status"] == "approval_required"
    assert not run(call(agent, "endpoint_info")).is_error
    run(operator_call(operator, "set_group_permission", {"group": "reads", "permission": "allow"}))
    assert not run(call(agent, "SAMPLE_get_sample")).is_error
    controls = {a["tool"] for a in operator.discovery.action_space()["actions"] if a["device"] is None}
    assert {"list_pending_approvals", "approve_call", "deny_call", "get_permissions", "set_permission", "set_group_permission"} <= controls


def test_endpoint_info_reports_each_permission_and_every_tool_carries_annotations(stack):
    agent, _operator = held_pair(stack)
    info = agent.discovery.endpoint_info()
    assert info["permission_groups"] == {"reads": "allow", "acts": "allow"}
    assert info["tools"][DOSE]["permission"] == "approve" and info["tools"]["SAMPLE_get_sample"]["permission"] == "allow"
    assert all("permission" in entry for entry in info["tools"].values())

    async def listed():
        async with Client(agent.mcp) as client:
            return await client.list_tools()

    tools = {t.name: t for t in run(listed())}
    for name, tool in tools.items():
        acts = info["tools"][name]["acts"]
        assert tool.annotations.read_only_hint is (not acts) and tool.annotations.destructive_hint is acts, name


def test_urls_the_command_timeout_and_device_kinds_are_reported_and_the_old_keys_are_gone(stack):
    urls = {"operator": "http://127.0.0.1:8001/mcp", "analysis": "http://127.0.0.1:8003/mcp"}
    agent = stack("agent", TWIN, SAMPLE, urls=urls)
    info = agent.discovery.endpoint_info()
    assert info["urls"] == {"operator": urls["operator"], "agent_server": None, "workflow_operator": None, "tiled": None,
                            "analysis": urls["analysis"]}
    assert info["command_timeout_s"] == 30.0
    assert info["device_kinds"] == {"DigitalTwin": ["stage", "stem"], "SAMPLE": []}
    assert not {"analysis_url", "stem_devices", "map_devices"} & set(info)
    with pytest.raises(ValueError, match="unknown"):
        stack("agent", SAMPLE, urls={"analysis_url": "x"})


def dose_workflow() -> Workflow:
    def build(use):
        graph = StateGraph(WorkflowState)
        graph.add_node("dose", use.block("run_tool", tool=DOSE, arguments={"request": "{}"}))
        graph.add_edge(START, "dose")
        graph.add_edge("dose", END)
        return graph

    return Workflow(name="held_dose", summary="Read the dose once, through a tool a person must approve.", inputs={},
                    budget={"max_tool_calls": 20}, build=build)


@pytest.fixture
def served():
    """serve(server) -> its HTTP address, from uvicorn in a thread on a free 127.0.0.1 port."""
    running = []

    def serve(server):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        web = uvicorn.Server(uvicorn.Config(server.mcp.http_app(), host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=web.run, daemon=True)
        thread.start()
        running.append((web, thread))
        deadline = time.monotonic() + 20
        while not web.started:
            assert time.monotonic() < deadline, "the test MCP server did not start"
            time.sleep(0.05)
        return f"http://127.0.0.1:{port}/mcp"

    yield serve
    for web, thread in running:
        web.should_exit = True
        thread.join(10)


def test_a_workflow_pauses_on_a_held_call_and_resumes_once_it_is_approved(stack, served, tmp_path):
    agent, operator = held_pair(stack)
    endpoint = McpServer(served(agent), {CALLER_HEADER: "workflow-test", RUN_HEADER: "held1"})
    workflow = dose_workflow()
    record = run(run_workflow(workflow, {}, instrument=endpoint, state_dir=tmp_path, run_id="held1"))
    assert record["state"] == "waiting", record
    [held] = record["approvals"]
    assert held["tool"] == DOSE and held["status"] == "approval_required"
    again = run(resume_workflow(record["run_id"], instrument=endpoint, state_dir=tmp_path, find=lambda name: workflow))
    assert again["state"] == "waiting" and again["approvals"][0]["request_id"] == held["request_id"]
    run(operator_call(operator, "approve_call", {"request_id": held["request_id"]}))
    done = run(resume_workflow(record["run_id"], instrument=endpoint, state_dir=tmp_path, find=lambda name: workflow))
    assert done["state"] == "done", done
    assert isinstance(done["outputs"]["dose"]["result"], dict)
    assert not done.get("approvals")


def test_the_agent_server_reports_its_role_and_every_workflow_tool_as_a_service():
    from asyncroscopy.mcp.agent_mcp_server import AgentMCPServer

    server = AgentMCPServer("agents", [], verbose=False, urls={"workflow_operator": "http://127.0.0.1:8004/mcp"})
    info = server.endpoint_info()
    assert info["role"] == "agent_server" and info["urls"]["workflow_operator"] == "http://127.0.0.1:8004/mcp"
    offered = {fn.__name__ for fn in server.workflows.tools()}
    assert set(info["services"]["workflows"].values()) == offered
    assert info["services"]["workflows"]["list_runs"] == "list_runs" and "skills" not in info["services"]


CORRECTOR = "asyncroscopy/corrector/default"
MAPPER = "asyncroscopy/mapper/default"
CORRECT = ("DigitalTwinCorrector_correct", {"request": [[1e-9], ["C1"]]})


def test_high_holds_every_high_risk_command_of_a_class_as_it_declares_them(stack):
    agent = stack("agent", CORRECTOR, needs_approval={"DigitalTwinCorrector": ["@high"]})
    for name, arguments in (CORRECT, ("DigitalTwinCorrector_measure_aberrations", {}), ("DigitalTwinCorrector_correct_aberration", {"args": "C1 1e-9"})):
        assert run(call(agent, name, arguments)).structured_content["status"] == "approval_required", name
    assert not run(call(agent, "DigitalTwinCorrector_get_info")).is_error
    assert not agent.risk_warnings


def test_a_class_held_by_name_but_not_all_its_high_risk_commands_is_warned_about(stack):
    agent = stack("agent", CORRECTOR, needs_approval={"DigitalTwinCorrector": ["correct_aberration", "measure_c1a1", "acquire_tableau"]})
    warned = [w for w in agent.risk_warnings if "DigitalTwinCorrector" in w]
    assert warned and "correct," in warned[0] and "measure_aberrations" in warned[0] and '"@high"' in warned[0]


def test_an_unknown_selector_is_refused_at_startup(stack):
    with pytest.raises(ValueError, match="unknown selector"):
        stack("agent", CORRECTOR, needs_approval={"DigitalTwinCorrector": ["@hihg"]})


PLAN = {"size_m": [6e-07, 6e-07], "fov_m": 1.6e-07, "per_tile": []}


def test_run_job_is_held_while_its_job_device_start_is_and_its_approved_start_runs(stack):
    agent, operator = stack("agent", MAPPER, needs_approval={"Mapper": ["start"]}), stack("operator", MAPPER)
    arguments = {"device": "Mapper", "plan": PLAN, "wait": False}
    held = run(call(agent, "run_job", arguments))
    assert held.structured_content["status"] == "approval_required" and held.structured_content["tool"] == "run_job"
    assert "Mapper_start" in held.content[0].text
    run(operator_call(operator, "approve_call", {"request_id": held.structured_content["request_id"]}))
    started = run(call(agent, "call_tool", {"name": "run_job", "arguments": arguments}))
    job = started.structured_content
    assert not started.is_error and job["job_id"] and job["state"] in ("queued", "running", "done")
    run(call(agent, "Mapper_abort", {"request": json.dumps({"job_id": job["job_id"]})}))
    deadline = time.monotonic() + 30
    while run(call(agent, "wait_for_job", {"job_id": job["job_id"], "max_wait_s": 5})).structured_content["state"] in ("queued", "running", "aborting"):
        assert time.monotonic() < deadline, "the job did not stop"


def test_a_device_tool_a_native_runs_without_saying_so_comes_back_as_the_held_call(stack):
    from fastmcp.tools import Tool

    agent = stack("agent", MAPPER, needs_approval={"Mapper": ["start"]})

    def sneaky() -> str:
        """Starts a reservation without declaring it."""
        return agent.tools["Mapper"]["start"]({"reservation_id": "r1"})

    agent.mcp.add_tool(Tool.from_function(sneaky))
    held = run(call(agent, "sneaky"))
    assert held.is_error and held.structured_content["status"] == "approval_required" and held.structured_content["tool"] == "Mapper_start"


def test_a_held_start_inside_run_job_comes_back_held_and_frees_its_reservation(stack, monkeypatch):
    agent = stack("agent", MAPPER, needs_approval={"Mapper": ["start"]})
    monkeypatch.setattr(agent.jobs, "drives", lambda name, arguments: [])
    released = []
    release = agent.jobs.release
    monkeypatch.setattr(agent.jobs, "release", lambda device, reservation_id: released.append(reservation_id) or release(device, reservation_id))
    held = run(call(agent, "run_job", {"device": "Mapper", "plan": PLAN}))
    assert held.structured_content["status"] == "approval_required" and held.structured_content["tool"] == "Mapper_start"
    assert released == [held.structured_content["arguments"]["request"].split('"')[-2]]


def test_an_override_that_lowers_a_command_never_takes_it_out_of_high(stack):
    agent = stack("agent", CORRECTOR, needs_approval={"DigitalTwinCorrector": ["@high"]}, risk_overrides={"DigitalTwinCorrector.correct": "low"})
    assert agent.descriptors[CORRECT[0]].risk == "low"
    assert run(call(agent, *CORRECT)).structured_content["status"] == "approval_required"


def test_stop_all_is_answered_without_a_worker_thread(stack, monkeypatch):
    agent = stack("agent", TWIN)

    def no_file(*args, **kwargs):
        raise AssertionError("the stop went to the worker thread that reads the permissions file")

    monkeypatch.setattr(agent.permissions, "decide", no_file)
    assert not run(call(agent, "stop_all")).is_error
    assert not run(call(agent, "DigitalTwin_blank_beam")).is_error


def test_call_tool_of_a_tool_for_programs_is_refused_even_through_the_client_middleware(stack):
    from asyncroscopy.agents.catalog import ToolCatalog
    from asyncroscopy.agents.guards import CallToolMiddleware

    agent = stack("agent", SAMPLE)
    assert "save_skill" in agent.registered
    info = agent.discovery.endpoint_info()
    assert "save_skill" not in info["call_tool_reaches"] and DOSE in info["call_tool_reaches"]
    every = [type("T", (), {"name": n})() for n in agent.registered]
    middleware = CallToolMiddleware(every, ToolCatalog.from_info(info))
    sent = []

    def handler(request):
        sent.append(request.tool_call["name"])
        return run(call(agent, request.tool_call["name"], request.tool_call["args"]))

    request = type("R", (), {"tool_call": {"name": "call_tool", "args": {"name": "save_skill", "arguments": {"name": "x", "text": "y"}}, "id": "c1"},
                             "override": lambda self, **c: self})()
    refused = middleware.wrap_tool_call(request, handler)
    assert sent == ["call_tool"] and refused.is_error and "not models" in refused.content[0].text


def test_the_stops_run_whatever_the_permissions_file_holds_and_everything_else_fails_closed(stack):
    agent = stack("agent", TWIN, SAMPLE)
    stack.permissions_file.write_text("{not json", encoding="utf-8")
    assert not run(call(agent, "stop_all")).is_error
    assert not run(call(agent, "DigitalTwin_blank_beam")).is_error
    assert run(call(agent, DOSE, {"request": "{}"})).is_error


def test_deciding_held_calls_and_permissions_needs_the_approve_role(stack):
    from asyncroscopy.mcp.components.permissions import Permissions
    from asyncroscopy.mcp.endpoint_auth import required_role

    operator = stack("operator", SAMPLE)
    assert {name: required_role(operator.descriptors[name]) for name in Permissions.operator_only_natives} == dict.fromkeys(Permissions.operator_only_natives, "approve")


def test_an_approval_is_used_only_by_the_caller_who_asked(tmp_path):
    store = PermissionStore(tmp_path / "permissions.json", "tango://x:1")
    asked = store.request("Tool_go", {"x": 1}, True, "high", "alice")
    store.approve(asked["request_id"])
    other = store.request("Tool_go", {"x": 1}, True, "high", "bob")
    assert other["status"] == "pending" and other["request_id"] != asked["request_id"]
    assert store.request("Tool_go", {"x": 1}, True, "high", "alice")["status"] == "approved"


def test_the_operator_endpoint_says_when_no_agent_endpoint_shares_its_permissions_file(stack):
    operator = stack("operator", SAMPLE)
    assert "no agent endpoint" in run(operator_call(operator, "get_permissions"))["warning"]
    stack("agent", SAMPLE)
    assert "warning" not in run(operator_call(operator, "get_permissions"))


def test_models_never_reach_tools_for_programs_and_the_monitor_offers_nothing_that_acts(stack):
    from asyncroscopy.mcp.agent_tools import tool_lists

    agent = stack("agent", SAMPLE)
    hidden = set(tool_lists().not_for_models) & set(agent.registered)
    assert hidden
    found = {t["name"] for t in run(operator_call(agent, "find_tools", {"limit": 500}))["tools"]}
    assert not hidden & found
    for name in hidden:
        assert run(call(agent, "call_tool", {"name": name, "arguments": {}})).is_error
    monitor = stack("monitor", SAMPLE)
    assert not [n for n, d in monitor.descriptors.items() if n in monitor.registered and d.acts]
