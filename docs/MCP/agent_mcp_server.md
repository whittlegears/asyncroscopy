# Asyncroscopy Agent MCP Server

The agent MCP server exposes the LLM agent swarm as MCP tools. It is how clients drive the LLM.

`asyncroscopy/agents/graphs/swarm.py` holds the swarm, beside the other agent graphs, and
`asyncroscopy/mcp/agent_mcp_server.py` wraps it in FastMCP. The server imports the agent layer only
when it starts, so the `mcp` package itself never depends on `agents`.
The default model comes from the agent profile (`asyncroscopy/agents/profiles/capable.yaml`, gemma4:31b).
`query_agent`'s `graph` argument is an enum of the graphs (`""` for the swarm, `mapping`, `general`,
`team`), so clients can list them from the tool's input schema.

## Start It

Start the device stack and the instrument MCP server first:

```bash
uv run startup_scripts/run_servers.py --yaml configs/Spectra300.yaml
uv run startup_scripts/run_mcp.py --yaml configs/mcp.yaml
```

Then start the agent in another terminal or on the agent computer:

```bash
uv run startup_scripts/run_llm.py --yaml configs/gemma-llm.yaml
```

The default endpoint is:

```text
http://127.0.0.1:8002/mcp
```

To prompt the swarm from a terminal instead of serving it over MCP:

```bash
uv run startup_scripts/run_llm.py --yaml configs/gemma-llm.yaml --interactive
```

If the agent runs on another computer, set `agent.mcp_urls` to the instrument MCP machine and `agent.http_host` to the agent machine's bind address. Use `0.0.0.0` when clients on other machines need to connect.

## YAML Contract

```yaml
agent:
  name: Asyncroscopy_Agent_MCP
  transport: streamable-http
  http_host: 0.0.0.0
  http_port: 8002
  model: "gemma4:31b"
  model_provider: "ollama"
  # base_url: "http://127.0.0.1:11434"   # optional: the model server
  # num_ctx: 32768                       # optional, Ollama only: the context length
  max_steps: 10
  mcp_urls:
    - "http://127.0.0.1:8000/mcp"
  startup_agents:
    - name: "base"
      system_prompt: "You are a helpful assistant."
      tools: ["list_devices"]
```

Workflows (`asyncroscopy/workflows`, for example the `map_grid` map) run in the agent's own process, and only there; `workflows: false` (under `agent:`, or `--no-workflows`) switches them off: `list_workflows`, `run_workflow`, `workflow_status`, `stop_workflow` and the rest are offered by this server and to the swarm's agents (give an agent `tools: ["*workflow*"]`). A map then needs three processes: the instrument's MCP endpoint, this agent server, and the pyTEMlib MCP server that stitches (`startup_scripts/run_pytemlib.py`). Workflows drive the first of `mcp_urls`, or another instrument endpoint listed in `workflow_instruments` (under `agent:`, or `--workflow-instruments-json`) when `run_workflow` names it as `instrument_url`; no other URL is accepted ([Twin to instrument](twin_to_instrument.md)). `workflows_hardware: true` also runs them on a stack that is not simulated; it needs `http_host: 127.0.0.1`, because this server has no login.

A person reviews, approves and rejects workflows through a second, separate endpoint of this module, the workflow
operator endpoint (`agent.endpoint_role: operator`, `configs/workflow_operator.yaml`, port 8004). It has no swarm and
no model, and the agent server above never offers its tools; [Workflow approval](workflow_approval.md) is its contract.

`mcp_urls` is the only link to the instrument stack.

## Choosing the Model Provider

`model_provider` picks who runs `model`. The swarm (`query_agent` with no graph) and the named graphs (`mapping`,
`general`, `team`, and goals) make their model in one place, `AgentConfig.chat_model()`
(`asyncroscopy/agents/config.py`), from the same settings, so they always use the same provider, server and model.
A `model` sent with `query_agent` replaces the model name only; the provider and server stay the configured ones.
`endpoint_info.agent` reports `{"model_provider", "model"}`: the provider and the model a query that names none runs on
(never `base_url` or a key), so a client knows whether its model is one this provider runs.

| `model_provider` | LangChain class | Extra to install | What it needs |
| --- | --- | --- | --- |
| `ollama` (default) | `ChatOllama` | `ollama` | A running Ollama with the model pulled. The server is `OLLAMA_HOST` (default `http://localhost:11434`) unless `base_url` is set. |
| `openai` | `ChatOpenAI` | none (in `agent`) | `OPENAI_API_KEY`. Any OpenAI-compatible server (vLLM, llama.cpp, LM Studio) works with `base_url` set to its `/v1` address, or with `OPENAI_BASE_URL`; such a server still needs some value in `OPENAI_API_KEY`. |
| `anthropic` | `ChatAnthropic` | `anthropic` | `ANTHROPIC_API_KEY`. The server is `base_url`, else `ANTHROPIC_API_URL` or `ANTHROPIC_BASE_URL`, else Anthropic's API. |
| `google_genai` | `ChatGoogleGenerativeAI` | `google-genai` | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) for the Gemini Developer API; `GOOGLE_GENAI_USE_VERTEXAI=true` with Google Cloud credentials for Vertex AI. |

Any other provider name LangChain's `init_chat_model` knows also works once its package is installed by hand. The
key variables above are the ones each LangChain package reads; asyncroscopy reads none of them, so keep keys out of
the YAML.

`run_llm.py` starts the server with the `agent` extra and the provider's own extra from the table, so with `uv` the
package is installed on first start. To install it beforehand, name every extra you want in one command, for example:

```bash
uv sync --extra agent --extra ollama --extra anthropic --extra google-genai
```

`num_ctx` (and `reasoning=False`) go to Ollama only; the hosted providers take no such options. The named graphs'
skill middleware still uses `num_ctx` (the agent profile's unless set) to cap how much of the prompt and conversation
is sent (`guards.context_chars`), whatever the provider, so a hosted model with a larger window is capped at it.

Anthropic and Gemini reply with a list of content blocks (text, thinking, tool use) when a reply carries a tool call
or thinking. The agents keep only the text blocks wherever they read a reply as text
(`asyncroscopy.agents.goals.content_text`).

## Tools

| Tool | Signature | Purpose |
| --- | --- | --- |
| `query_agent` | `(prompt: str, include_transcript: bool, graph: str, goal: bool, model: str) -> str` | Run the swarm (or the named graph) and return its response. `model` runs it on that model, a name under the server's provider (Ollama by default), instead of the server's own; SciAgentGUI sends the model chosen there when its provider is the one `endpoint_info.agent.model_provider` reports. The swarm and the named graphs use the same provider and model. |
| `spawn_agent` | `(config: str) -> str` | Add a worker; returns its name, or `""` on failure. |
| `list_agents` | `() -> list[str]` | Names of the agents in the swarm. |
| `list_agent_tools` | `() -> str` | JSON list of the inherited MCP tool names. |
| `complete` | `(request_json: str) -> str` | OpenAI-compatible single step. |
| `set_max_steps` | `(max_steps: int) -> int` | LangGraph recursion limit per query. |

`spawn_agent` takes `name`, `system_prompt`, and optionally `tools` (glob patterns matched against inherited tool names, e.g. `["*spectrum"]`), `model`, and `description`.

`query_agent` returns the whole run by default: supervisor routing, each tool call and its result, and the generated text, followed by `FINAL ANSWER:`. Pass `include_transcript=False` to get just the answer. A server whose own model failed to load at startup still connects its tools, so a request that names a model runs.