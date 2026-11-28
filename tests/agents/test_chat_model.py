"""One way to make the chat model (AgentConfig.chat_model), for the swarm and the named graphs, under any provider.

The models are only constructed here, never called: no network. Each hosted provider's key is a dummy set in the
environment variable its LangChain package reads.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

import asyncroscopy.agents.run as agent_run
from asyncroscopy.agents.config import AgentConfig
from asyncroscopy.agents.goals import content_text
from asyncroscopy.agents.profile import load_profile
from asyncroscopy.agents.graphs.swarm import AgentSwarm, _StreamState, _on_model_end, _on_model_stream
from asyncroscopy.mcp.agent_mcp_server import AgentMCPServer

OLLAMA_ONLY = ("num_ctx", "reasoning")


@pytest.fixture(autouse=True)
def dummy_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "not-a-real-key")
    for name in ("ASYNCROSCOPY_MODEL", "ASYNCROSCOPY_MODEL_PROVIDER", "ASYNCROSCOPY_NUM_CTX"):
        monkeypatch.delenv(name, raising=False)


def assert_no_ollama_options(model):
    extra = getattr(model, "model_kwargs", None) or {}
    assert not set(OLLAMA_ONLY) & set(extra)
    assert getattr(model, "num_ctx", None) is None
    assert not getattr(model, "reasoning", None)


def test_ollama_gets_its_context_length_and_no_reasoning():
    from langchain_ollama import ChatOllama

    model = AgentConfig(model="gemma4:31b", model_provider="ollama", num_ctx=4096, base_url="http://127.0.0.1:11500").chat_model()
    assert type(model) is ChatOllama
    assert (model.model, model.num_ctx, model.reasoning, model.base_url) == ("gemma4:31b", 4096, False, "http://127.0.0.1:11500")


def test_openai_gets_no_ollama_options():
    from langchain_openai import ChatOpenAI

    model = AgentConfig(model="gpt-x", model_provider="openai", num_ctx=4096, base_url="http://127.0.0.1:9000/v1").chat_model()
    assert type(model) is ChatOpenAI
    assert (model.model_name, model.openai_api_base) == ("gpt-x", "http://127.0.0.1:9000/v1")
    assert_no_ollama_options(model)


def test_anthropic_gets_no_ollama_options():
    from langchain_anthropic import ChatAnthropic

    model = AgentConfig(model="claude-x", model_provider="anthropic", num_ctx=4096).chat_model()
    assert type(model) is ChatAnthropic
    assert model.model == "claude-x"
    assert_no_ollama_options(model)


def test_gemini_gets_no_ollama_options():
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = AgentConfig(model="gemini-x", model_provider="google_genai", num_ctx=4096).chat_model()
    assert type(model) is ChatGoogleGenerativeAI
    assert model.model.endswith("gemini-x")
    assert_no_ollama_options(model)


def test_content_text_keeps_only_the_text_blocks():
    assert content_text("plain answer") == "plain answer"
    blocks = [
        {"type": "thinking", "thinking": "the user wants a map", "signature": "abc"},
        {"type": "text", "text": "Mapping now."},
        {"type": "tool_use", "id": "toolu_1", "name": "start_map", "input": {"size_nm": 600}},
        {"type": "text", "text": "Started."},
    ]
    assert content_text(blocks) == "Mapping now.\nStarted."
    assert content_text(["Gemini ", "parts"]) == "Gemini \nparts"
    assert content_text([{"type": "tool_use", "id": "t", "name": "x", "input": {}}]) == ""


def test_the_swarm_streams_and_answers_with_text_from_block_content(capsys):
    state = _StreamState(prefix="", transcript=[], start_time=0.0)
    _on_model_stream(state, {"data": {"chunk": AIMessageChunk(content=[{"type": "thinking", "thinking": "hmm", "index": 0}])}})
    _on_model_stream(state, {"data": {"chunk": AIMessageChunk(content=[{"type": "text", "text": "Done.", "index": 1}])}})
    _on_model_end(state, {"data": {"output": AIMessage(content=[{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": " Done. "}])}})
    assert state.generated == "Done."
    assert state.final_content == "Done."
    assert AgentSwarm._langchain_message_to_openai(AIMessage(content=[{"type": "text", "text": "hi"}]))["content"] == "hi"


def test_the_swarm_makes_its_model_under_the_configured_provider(monkeypatch):
    """Not ChatOllama whatever the provider: the swarm's model comes from AgentConfig.chat_model, and an Ollama
    check is only made for Ollama."""
    from langchain_openai import ChatOpenAI

    swarm = AgentSwarm(model="gpt-x", model_provider="openai", base_url="http://127.0.0.1:9000/v1", num_ctx=4096, verbose=False)
    ollama_checked = AsyncMock()
    monkeypatch.setattr(swarm, "ensure_ollama_running", ollama_checked)
    monkeypatch.setattr(swarm, "connect_mcp", AsyncMock(return_value=True))
    warmed = AsyncMock()
    monkeypatch.setattr(ChatOpenAI, "ainvoke", warmed)

    assert asyncio.run(swarm.start(["http://127.0.0.1:1/mcp"]))
    assert type(swarm._model) is ChatOpenAI and swarm._model.openai_api_base == "http://127.0.0.1:9000/v1"
    assert_no_ollama_options(swarm._model)
    ollama_checked.assert_not_awaited()
    warmed.assert_awaited_once()

    swarm.use_model("gpt-y")
    assert type(swarm._model) is ChatOpenAI and swarm._model.model_name == "gpt-y"
    assert (swarm.model, swarm.config.model_provider) == ("gpt-y", "openai")


def test_the_named_graphs_run_on_the_swarms_provider_with_the_clients_model(monkeypatch):
    server = AgentMCPServer(name="t", mcp_urls=[], model="claude-x", model_provider="anthropic", verbose=False, workflows=False)
    graphs = AsyncMock(return_value="graph")
    monkeypatch.setattr(agent_run, "run_named_graph", graphs)

    assert asyncio.run(server.query_agent("map it", graph="team", model="claude-y")) == "graph"
    config = graphs.await_args.kwargs["config"]
    assert (config.model, config.model_provider) == ("claude-y", "anthropic")
    assert type(config.chat_model()).__name__ == "ChatAnthropic"


def test_the_default_config_still_makes_chat_ollama_with_the_profiles_context(monkeypatch):
    from langchain_ollama import ChatOllama

    monkeypatch.delenv("ASYNCROSCOPY_AGENT_PROFILE", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    swarm = AgentSwarm(verbose=False)
    model = swarm._make_model(swarm.model)
    assert type(model) is ChatOllama
    assert (swarm.config.model_provider, model.model, model.num_ctx, model.reasoning) == ("ollama", "gemma4:31b", 32768, False)


def test_endpoint_info_reports_the_agent_servers_provider_and_model_and_never_its_server():
    server = AgentMCPServer(name="t", mcp_urls=[], model="gpt-x", model_provider="openai", base_url="http://127.0.0.1:9000/v1",
                            verbose=False, workflows=False)
    info = server.endpoint_info()
    assert info["agent"] == {"model_provider": "openai", "model": "gpt-x"}
    assert "127.0.0.1:9000" not in str(info) and "not-a-real-key" not in str(info)


def test_endpoint_info_reports_ollama_and_the_profiles_model_by_default(monkeypatch):
    monkeypatch.delenv("ASYNCROSCOPY_AGENT_PROFILE", raising=False)
    server = AgentMCPServer(name="t", mcp_urls=[], verbose=False, workflows=False)
    assert server.endpoint_info()["agent"] == {"model_provider": "ollama", "model": load_profile().model}


def test_endpoint_info_reports_the_model_a_client_last_named(monkeypatch):
    server = AgentMCPServer(name="t", mcp_urls=[], model="claude-x", model_provider="anthropic", verbose=False, workflows=False)
    monkeypatch.setattr(agent_run, "run_named_graph", AsyncMock(return_value="graph"))
    asyncio.run(server.query_agent("map it", graph="team", model="claude-y"))
    assert server.endpoint_info()["agent"] == {"model_provider": "anthropic", "model": "claude-y"}
