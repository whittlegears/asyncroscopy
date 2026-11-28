"""Context guard, repeat guard and in-tool job waits (no model, no stack)."""

import asyncio
import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from asyncroscopy.agents.guards import looping, JobWaitMiddleware, context_chars, fit_messages, repeats
from asyncroscopy.agents.skill_middleware import SkillMiddleware

TOOLS = {"run_job", "wait_for_job", "view_data", "list_data", "Mapper_reserve", "Mapper_abort", "load_skill"}
REQUEST = "Map a 600 nm square around the current position and take an EDS spectrum with each image."


def round_(i, name="wait_for_job", args=None, reply=None):
    call_id = f"c{i}"
    return [AIMessage("", tool_calls=[{"name": name, "args": args if args is not None else {"job_id": "j1"}, "id": call_id}]),
            ToolMessage(reply if reply is not None else json.dumps({"state": "running", "i": i}), tool_call_id=call_id, name=name)]


def big_done(i):
    spectra = [{"index": k, "key": f"spectrum_eds_{i}_{k:05d}.h5", "stage_xy_m": [k * 1e-8, k * 2e-8]} for k in range(120)]
    return json.dumps({"job_id": "j1", "state": "done", "result_keys": {"run": f"map_r{i}.h5", "map": f"map_r{i}_map"}, "summary": {"spectra": spectra}})


def chars(messages):
    return sum(len(m.content if isinstance(m.content, str) else json.dumps(m.content)) + sum(len(json.dumps(c["args"])) for c in getattr(m, "tool_calls", None) or []) + 20 for m in messages)


def test_long_runs_with_big_replies_stay_inside_the_budget_and_keep_the_request():
    messages = [HumanMessage(REQUEST)]
    for i in range(40):
        messages += round_(i, reply=big_done(i))
    budget = 12_000
    fitted = fit_messages(messages, budget)
    assert chars(fitted) <= budget
    assert fitted[0].content == REQUEST
    latest = fitted[-1].content
    assert latest.startswith(messages[-1].content[:2000]) and latest.endswith("(cut; ask again with less)")
    assert "map_r0_map" not in json.dumps([m.content for m in fitted]) or "earlier reply" in json.dumps([m.content for m in fitted])
    ids = {c["id"] for m in fitted for c in getattr(m, "tool_calls", None) or []}
    assert all(m.tool_call_id in ids for m in fitted if m.type == "tool")


def test_older_replies_become_digests_that_keep_their_keys():
    messages = [HumanMessage(REQUEST), *round_(1, reply=big_done(1)), *round_(2, reply=big_done(2)), HumanMessage("and the map key?")]
    fitted = fit_messages(messages, 100_000)
    older = fitted[2].content
    assert older.startswith("[earlier reply, shortened") and "map_r1_map" in older
    assert fitted[-1].content == "and the map key?"


def test_the_whole_model_call_fits_the_context():
    middleware = SkillMiddleware("BASE " * 50, TOOLS, TOOLS, memory=lambda r: "notes " * 300, num_ctx=8192)
    messages = [HumanMessage(REQUEST)]
    for i in range(30):
        messages += round_(i, reply=big_done(i))
    state = {"messages": messages}
    update = middleware.before_model(state, None)
    tools = [SimpleNamespace(name=n, description="x" * 200, args_schema={"type": "object", "properties": {"a": {"type": "string"}}}) for n in sorted(TOOLS)]
    request = SimpleNamespace(state={**state, **(update or {})}, messages=messages, tools=tools, override=lambda **c: SimpleNamespace(**c))
    out = middleware._prompted(request)
    total = len(out.system_message.content) + chars(out.messages) + sum(len(t.description) + 80 for t in out.tools)
    assert total <= context_chars(8192)
    assert out.messages[0].content == REQUEST


def test_cycling_over_the_same_calls_is_a_loop_but_going_back_once_is_not():
    a, b = {"key": "one.h5"}, {"key": "two.h5"}
    back_once = [HumanMessage(REQUEST), *round_(1, args=a, reply="image one"), *round_(2, args=b, reply="image two"), *round_(3, args=a, reply="image one")]
    assert looping(back_once) == 0
    third = back_once + round_(4, args=b, reply="image two") + round_(5, args=a, reply="image one")
    assert looping(third) == 1
    assert looping(third + round_(6, args=b, reply="image two") + round_(7, args=a, reply="image one")) == 2
    assert looping(back_once + round_(4, args=a, reply="image one, changed")) == 0


def test_protocol_steps_and_earlier_requests_are_not_loops():
    blank = [HumanMessage(REQUEST)]
    for i in range(6):
        blank += round_(2 * i, name="DigitalTwin_blank_beam", args={}, reply="null") + round_(2 * i + 1, name="DigitalTwin_acquire_scanned_image", args={"detector_list": ["haadf"]}, reply=f"image_{i}.h5")
    blank += round_(99, name="DigitalTwin_blank_beam", args={}, reply="null")
    assert looping(blank) == 0
    a = {"key": "one.h5"}
    earlier = [HumanMessage(REQUEST), *round_(1, args=a, reply="image one"), *round_(2, args=a, reply="image one"), HumanMessage("look again")]
    assert looping(earlier + round_(3, args=a, reply="image one")) == 0


def test_a_repeated_call_is_pointed_out_then_the_run_stops_honestly():
    same = {"job_id": "j1"}
    once = [HumanMessage(REQUEST), *round_(1, args=same, reply="state running"), *round_(2, args=same, reply="state running")]
    twice = once + round_(3, args=same, reply="state running")
    assert repeats(once) == 1 and repeats(twice) == 2
    middleware = SkillMiddleware("BASE", TOOLS, TOOLS)
    called = []

    async def handler(request):
        called.append(request)
        return "model reply"

    def request_for(messages):
        return SimpleNamespace(state={"messages": messages}, messages=messages, tools=[], override=lambda **c: SimpleNamespace(**c))

    asyncio.run(middleware.awrap_model_call(request_for(once), handler))
    assert "Do not call it again" in called[-1].system_message.content
    stopped = asyncio.run(middleware.awrap_model_call(request_for(twice), handler))
    assert len(called) == 1 and "I stopped" in stopped.result[0].content and not stopped.result[0].tool_calls


class FakeToolRequest:
    def __init__(self, name, args):
        self.tool_call = {"name": name, "args": args, "id": "call-1", "type": "tool_call"}
        self.tool = SimpleNamespace(name=name)
        self.state, self.runtime = {}, None

    def override(self, **changes):
        copy = FakeToolRequest(changes.get("tool_call", self.tool_call)["name"], changes.get("tool_call", self.tool_call)["args"])
        copy.tool_call = changes.get("tool_call", self.tool_call)
        return copy


def test_a_long_job_costs_one_tool_round(monkeypatch):
    monkeypatch.setattr("asyncroscopy.agents.guards.asyncio.sleep", lambda s: asyncio.sleep(0))
    states = iter(["running"] * 40 + ["done"])
    seen = []

    async def handler(request):
        seen.append(request.tool_call["name"])
        if request.tool_call["name"] == "run_job":
            return ToolMessage(json.dumps({"job_id": "j1", "state": "running", "estimate": {"duration_s": 3600.0}}), tool_call_id="call-1", name="run_job")
        state = next(states)
        reply = {"job_id": "j1", "state": state, "progress": {"done": 3, "total": 9}}
        if state == "done":
            reply["result_keys"] = {"map": "map_r1_map"}
        else:
            reply["note"] = "Still working"
        return ToolMessage(json.dumps(reply), tool_call_id="call-1", name="wait_for_job")

    progress = []
    middleware = JobWaitMiddleware([SimpleNamespace(name="wait_for_job")], on_progress=lambda j, s, t: progress.append(s["state"]))
    final = asyncio.run(middleware.awrap_tool_call(FakeToolRequest("run_job", {"device": "Mapper", "plan": {}}), handler))
    body = json.loads(final.content)
    assert body["state"] == "done" and body["result_keys"] == {"map": "map_r1_map"} and body["estimate"] == {"duration_s": 3600.0}
    assert final.tool_call_id == "call-1" and seen.count("wait_for_job") == 41 and progress[-1] == "done"


def test_run_job_with_wait_false_returns_while_the_job_runs():
    seen = []

    async def handler(request):
        seen.append(request.tool_call["name"])
        return ToolMessage(json.dumps({"job_id": "j1", "state": "running"}), tool_call_id="call-1", name="run_job")

    middleware = JobWaitMiddleware([SimpleNamespace(name="wait_for_job")], on_progress=None)
    for wait in (False, "false", "False", 0):
        seen.clear()
        final = asyncio.run(middleware.awrap_tool_call(FakeToolRequest("run_job", {"device": "Mapper", "plan": {}, "wait": wait}), handler))
        assert json.loads(final.content)["state"] == "running" and seen == ["run_job"]


def test_waiting_stops_at_its_cap_and_says_the_job_goes_on(monkeypatch):
    monkeypatch.setattr("asyncroscopy.agents.guards.asyncio.sleep", lambda s: asyncio.sleep(0))

    async def handler(request):
        return ToolMessage(json.dumps({"job_id": "j1", "state": "running", "note": "Still working"}), tool_call_id="call-1", name="wait_for_job")

    import time

    middleware = JobWaitMiddleware([SimpleNamespace(name="wait_for_job")], deadline=time.monotonic() + 0.05, on_progress=None)
    final = asyncio.run(middleware.awrap_tool_call(FakeToolRequest("wait_for_job", {"job_id": "j1"}), handler))
    body = json.loads(final.content)
    assert body["state"] == "running" and "the job goes on" in body["note"]


def test_a_wait_that_fails_says_the_job_may_still_run():
    replies = iter([
        ToolMessage(json.dumps({"job_id": "j1", "state": "running"}), tool_call_id="call-1", name="wait_for_job"),
        ToolMessage("Error: the device did not answer", tool_call_id="call-1", name="wait_for_job", status="error"),
    ])

    async def handler(request):
        return next(replies)

    final = asyncio.run(JobWaitMiddleware([SimpleNamespace(name="wait_for_job")], on_progress=None).awrap_tool_call(FakeToolRequest("wait_for_job", {"job_id": "j1"}), handler))
    assert "may still be running" in json.loads(final.content)["note"]


class _Request:
    def __init__(self, messages):
        self.messages = messages

    def override(self, **changes):
        new = _Request(self.messages)
        new.__dict__.update(changes)
        return new


def test_an_empty_reply_is_asked_for_again_once_then_answered_honestly():
    from langchain.agents.middleware.types import ModelResponse

    from asyncroscopy.agents.guards import EMPTY_REPLY, EmptyReplyMiddleware, is_request

    history = [HumanMessage(REQUEST), *round_(1, name="to_pixel", reply='{"row": 12, "col": 30}')]
    seen = []

    def model(*replies):
        replies = list(replies)

        def handler(request):
            seen.append(request.messages)
            return ModelResponse(result=[replies.pop(0)])
        return handler

    guard = EmptyReplyMiddleware()
    fine = guard.wrap_model_call(_Request(history), model(AIMessage("The point is at row 12.")))
    assert [m.content for m in fine.result] == ["The point is at row 12."] and len(seen) == 1

    seen.clear()
    answered = guard.wrap_model_call(_Request(history), model(AIMessage(""), AIMessage("Done: row 12, col 30.")))
    ask, final = answered.result
    assert ask.name == EMPTY_REPLY and "to_pixel" in ask.content and not is_request(ask)
    assert final.content == "Done: row 12, col 30." and seen[1][-1] is ask

    stopped = asyncio.run(guard.awrap_model_call(_Request(history), _async(model(AIMessage(""), AIMessage("")))))
    assert "no reply twice after to_pixel" in stopped.result[-1].content and '"row": 12' in stopped.result[-1].content

    calls = guard.wrap_model_call(_Request(history), model(AIMessage("", tool_calls=[{"name": "view_data", "args": {}, "id": "v"}])))
    assert calls.result[0].tool_calls  # a tool call with no text is not an empty reply


def _async(handler):
    async def run(request):
        return handler(request)
    return run


def test_a_plan_that_already_finished_in_this_request_is_not_run_again():
    plan = {"size_m": [6e-7, 6e-7], "fov_m": 2e-7, "per_tile": ["eds_point"]}
    done = {"job_id": "j1", "state": "done", "result_keys": {"map": "map_r1_map"}, "summary": {"tiles": 16}}
    history = [HumanMessage("Map a 600 nm square with EDS."),
               AIMessage("", tool_calls=[{"name": "run_job", "args": {"device": "Mapper", "plan": plan}, "id": "c0"}]),
               ToolMessage(json.dumps(done), tool_call_id="c0", name="run_job")]
    calls = []

    async def handler(request):
        calls.append(request.tool_call["args"])
        return ToolMessage(json.dumps({"job_id": "j2", "state": "done"}), tool_call_id="call-1", name="run_job")

    middleware = JobWaitMiddleware([SimpleNamespace(name="wait_for_job")], on_progress=None)
    again = FakeToolRequest("run_job", {"plan": dict(reversed(list(plan.items()))), "device": "Mapper"})
    again.state = {"messages": history}
    reply = asyncio.run(middleware.awrap_tool_call(again, handler))
    assert calls == [] and reply.status == "error" and "already ran" in reply.content and "map_r1_map" in reply.content
    other = FakeToolRequest("run_job", {"device": "Mapper", "plan": {**plan, "size_m": [1e-6, 1e-6]}})
    other.state = {"messages": history}
    assert json.loads(asyncio.run(middleware.awrap_tool_call(other, handler)).content)["job_id"] == "j2"
    later = FakeToolRequest("run_job", {"device": "Mapper", "plan": plan})
    later.state = {"messages": [*history, HumanMessage("Do the same map again.")]}  # a new request may ask for a second map
    assert json.loads(asyncio.run(middleware.awrap_tool_call(later, handler)).content)["job_id"] == "j2"


def test_a_dose_limit_the_user_never_stated_is_taken_out_only_where_the_endpoint_limits_dose_itself():
    from asyncroscopy.agents.guards import UserWordsMiddleware

    sent = []

    def handler(request):
        sent.append(request.tool_call["args"])
        return ToolMessage(json.dumps({"job_id": "j1", "state": "done"}), tool_call_id="call-1", name="run_job")

    def call(words, plan, job_limits=("max_dose_e_per_a2",)):
        request = FakeToolRequest("run_job", {"device": "Mapper", "plan": plan})
        request.state = {"messages": [HumanMessage(words)]}
        return json.loads(UserWordsMiddleware(job_limits=job_limits).wrap_tool_call(request, handler).content)

    invented = call("map a 600 nm square down to the angstrom", {"fov_m": 5.12e-8, "dose_budget_e_per_a2": 100})
    assert sent[-1]["plan"] == {"fov_m": 5.12e-8}
    assert "dose_budget_e_per_a2 100" in invented["note"] and invented["state"] == "done"

    as_text = call("map it", json.dumps({"dose_budget_e_per_a2": 100.0, "size_m": [6e-7, 6e-7]}))
    assert json.loads(sent[-1]["plan"]) == {"size_m": [6e-7, 6e-7]} and "note" in as_text

    unguarded = call("map a 600 nm square", {"fov_m": 5.12e-8, "dose_budget_e_per_a2": 100}, job_limits=())
    assert sent[-1]["plan"] == {"fov_m": 5.12e-8, "dose_budget_e_per_a2": 100} and "note" not in unguarded

    stated = call("map it, at most 50 e/Å² anywhere", {"fov_m": 1.6e-7, "dose_budget_e_per_a2": 50})
    assert sent[-1]["plan"] == {"fov_m": 1.6e-7, "dose_budget_e_per_a2": 50} and "note" not in stated

    words = "map a 400 nm square at the centre of the stage with 51.2 nm tiles and tell me how good the stitched map is"
    held = call(words, {"fov_m": 5.12e-8, "per_tile": ["eds_point"], "size_m": [4e-7, 4e-7]})
    assert sent[-1]["plan"] == {"fov_m": 5.12e-8, "size_m": [4e-7, 4e-7], "centre_m": [0.0, 0.0]}
    assert 'per_tile "eds_point" left out' in held["note"] and '"centre_m": [0, 0] added' in held["note"]

    asked = call("map a 400 nm square with an EDS spectrum at each tile", {"per_tile": ["eds_point"], "size_m": [4e-7, 4e-7]})
    assert sent[-1]["plan"] == {"per_tile": ["eds_point"], "size_m": [4e-7, 4e-7]} and "note" not in asked


def test_a_whole_sample_request_gets_the_sample_bounds_to_copy_and_only_they_pass():
    from asyncroscopy.agents.guards import UserWordsMiddleware

    bounds = {"x_min": -30000.0, "x_max": 30000.0, "y_min": -20000.0, "y_max": 20000.0}
    sent = []

    def handler(request):
        name = request.tool_call["name"]
        if name == "DigitalTwin_get_parameters":
            return ToolMessage(json.dumps({"world_bounds_angstrom": bounds}), tool_call_id="b", name=name)
        sent.append(request.tool_call["args"]["plan"])
        return ToolMessage(json.dumps({"job_id": "j1", "state": "done"}), tool_call_id="call-1", name="run_job")

    guard = UserWordsMiddleware([SimpleNamespace(name="DigitalTwin_get_parameters")])

    def call(words, plan):
        request = FakeToolRequest("run_job", {"device": "Mapper", "plan": plan})
        request.state = {"messages": [HumanMessage(words)]}
        return guard.wrap_tool_call(request, handler)

    words = "map a sample completely down to the angstrom"
    for plan in ({"fov_m": 5.12e-8, "size_m": [6e-8, 6e-8]}, {"fov_m": 5.12e-8, "box_m": [0, 1e-6, 0, 1e-6]}):
        refused = call(words, plan)
        assert refused.status == "error" and "[-3e-06, 3e-06, -2e-06, 2e-06]" in json.loads(refused.content)["error"]["message"]
    assert not sent
    whole = {"fov_m": 5.12e-8, "box_m": [-3e-6, 3e-6, -2e-6, 2e-6]}
    assert call(words, whole).status != "error" and sent == [whole]
    assert call("map a 500 nm square around here", {"size_m": [5e-7, 5e-7]}).status != "error"
    blind = UserWordsMiddleware()
    request = FakeToolRequest("run_job", {"plan": {"size_m": [6e-8, 6e-8]}})
    request.state = {"messages": [HumanMessage(words)]}
    assert "get_parameters" in json.loads(blind.wrap_tool_call(request, handler).content)["error"]["message"]


def test_a_call_tool_call_runs_as_the_tool_it_names_for_every_check_after_it():
    from asyncroscopy.agents.guards import CallToolMiddleware, finished_job, tool_rounds
    from asyncroscopy.agents.middleware import build_middleware

    seen = []

    def handler(request):
        seen.append((request.tool_call["name"], request.tool_call["args"]))
        return ToolMessage(json.dumps({"job_id": "j1", "state": "done"}), tool_call_id="call-1", name=request.tool_call["name"])

    plan = {"device": "Mapper", "plan": {"size_m": [6e-7, 6e-7]}}
    from asyncroscopy.agents.catalog import ToolCatalog

    middleware = CallToolMiddleware([SimpleNamespace(name="run_job"), SimpleNamespace(name="save_skill")], ToolCatalog(call_tool_reaches=["run_job"]))
    middleware.wrap_tool_call(FakeToolRequest("call_tool", {"name": "run_job", "arguments": plan}), handler)
    middleware.wrap_tool_call(FakeToolRequest("call_tool", {"name": "Unknown_tool", "arguments": {}}), handler)
    middleware.wrap_tool_call(FakeToolRequest("call_tool", {"name": "save_skill", "arguments": {}}), handler)
    assert seen == [("run_job", plan), ("call_tool", {"name": "Unknown_tool", "arguments": {}}), ("call_tool", {"name": "save_skill", "arguments": {}})]
    history = [HumanMessage("map it"), AIMessage("", tool_calls=[{"name": "call_tool", "args": {"name": "run_job", "arguments": plan}, "id": "c1"}]),
               ToolMessage(json.dumps({"job_id": "j1", "state": "done"}), tool_call_id="c1")]
    assert finished_job(history, plan)["job_id"] == "j1" and tool_rounds(history)[0][0] == "run_job"
    built = build_middleware(["job_wait"], prompt="p", tool_names={"call_tool"}, offered={"call_tool"}, tools=[])
    assert isinstance(built[0], CallToolMiddleware)


def test_the_run_ledger_records_the_tool_call_tool_ran():
    from asyncroscopy.agents.goals import trace_from_messages
    from asyncroscopy.agents.mcp_tools import McpServer

    ledger = []
    server = McpServer("http://unused/mcp", ledger=ledger)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def call_tool(self, name, arguments, raise_on_error=False):
            return SimpleNamespace(content=[SimpleNamespace(text="{}")], is_error=False, structured_content={})

    server._client = Client
    asyncio.run(server.call("call_tool", {"name": "DigitalTwin_correct", "arguments": {"request": [[1e-9], ["C1"]]}}))
    assert ledger[0]["name"] == "DigitalTwin_correct" and ledger[0]["args"] == {"request": [[1e-9], ["C1"]]}
    calls = trace_from_messages([AIMessage("", tool_calls=[{"name": "call_tool", "args": {"name": "run_job", "arguments": {"device": "M"}}, "id": "c1"}])])
    assert [(c.name, c.args) for c in calls] == [("run_job", {"device": "M"})]
