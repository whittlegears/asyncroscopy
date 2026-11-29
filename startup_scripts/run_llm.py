#!/usr/bin/env python
"""Start the asyncroscopy workflow server (the agent MCP server module, which keeps its name for now) from an explicit YAML config."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from asyncroscopy.utils.process_manager import ManagedProcess, ProcessManager, python_command, stop_on_termination  # noqa: E402
from asyncroscopy.core.names import endpoint_urls  # noqa: E402
from asyncroscopy.core.net import is_loopback_host  # noqa: E402
from startup_scripts.config_schema import ConfigError, Setting, fill_placeholders, read_settings  # noqa: E402
from startup_scripts.lifecycle import add_lifecycle_args, install_shutdown_handlers  # noqa: E402

DEFAULT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'gemma-llm.yaml'

# The agent server needs the `agent` and `ollama` extras.
AGENT_EXTRAS = ('agent', 'ollama')
AGENT_EXTRA_MODULES = ('langgraph', 'langchain_mcp_adapters', 'langchain_ollama')


def agent_extras_installed() -> bool:
    """True when the agent extras are importable here, so the child need not sync."""
    return all(importlib.util.find_spec(name) is not None for name in AGENT_EXTRA_MODULES)


TITLE = 'Asyncroscopy Workflow Server Startup'
LAUNCHER = 'startup_scripts/run_llm.py'
SETTINGS = [
    Setting('agent.name', required=True, section='Workflow server', label='Name'),
    Setting('agent.transport', required=True, section='Workflow server', choices=('streamable-http',)),
    Setting('agent.http_host', required=True, section='Workflow server', label='HTTP host'),
    Setting('agent.http_port', 'int', required=True, section='Workflow server', label='HTTP port'),
    Setting('agent.mcp_urls', 'list', [], section='Workflow server', label='Tool MCP URLs'),
    Setting('agent.urls', 'yaml', {}, section='Workflow server', label='Endpoint URLs'),
    Setting('agent.allow_remote_bind', 'bool', False, section='Workflow server', label='Allow a non-loopback HTTP host',
            help='The workflow server has no login, so it refuses an HTTP host other than 127.0.0.1 unless this is on (--allow-remote-bind).'),
    Setting('agent.allowed_hosts', 'list', [], section='Workflow server', label='Allowed hosts',
            help='Names besides the HTTP host and localhost that requests may give as Host or Origin, such as a proxy\'s.'),
    Setting('agent.model', default='gemma4:31b', section='Model'),
    Setting('agent.model_provider', default='ollama', section='Model', label='Provider'),
    Setting('agent.max_steps', 'int', 10, section='Model', label='Max steps'),
    Setting('agent.use_init_chat_model', 'bool', False, section='Model', label='Use init_chat_model'),
    Setting('agent.startup_agents', 'yaml', [], section='Agents', label='Startup agents'),
    Setting('agent.workflows', 'bool', True, section='Workflows', label='Run workflows here',
            help='Workflow tools (list_workflows, run_workflow, ...) in the agent process, the one place workflows run. '
                 'On a simulated stack only, unless the next setting is on.'),
    Setting('agent.workflows_hardware', 'bool', False, section='Workflows', label='Also on the real instrument',
            help='Run workflows on a stack that is not simulated. Needs HTTP host 127.0.0.1.'),
    Setting('agent.endpoint_role', default='agent', section='Workflow server', label='Endpoint role', choices=('agent', 'operator'),
            help='operator: only the workflow review, approve and reject tools, for a person (no swarm, no model). Needs HTTP host 127.0.0.1.'),
    Setting('agent.workflow_operator_port', 'int', 0, section='Workflows', label='Workflow approvals port',
            help='The workflow server starts the workflow approvals endpoint (for apps, not models) on this loopback port; '
                 '0: a free one. Not started when agent.urls.workflow_operator names one already running.'),
]


def is_config(raw) -> bool:
    return isinstance(raw, dict) and isinstance(raw.get('agent'), dict)


@dataclass(frozen=True)
class AgentConfig:
    name: str
    transport: str
    http_host: str
    http_port: int
    mcp_urls: list[str] = field(default_factory=list)
    model: str = "gemma4:31b"
    model_provider: str = "ollama"
    max_steps: int = 10
    use_init_chat_model: bool = False
    # Kept as plain dicts so this module never imports the agent extras, which
    # keeps --help and config errors working without them installed.
    startup_agents: list[dict] = field(default_factory=list)
    workflows: bool = True
    workflows_hardware: bool = False
    endpoint_role: str = "agent"
    workflow_operator_port: int = 0
    allowed_hosts: list[str] = field(default_factory=list)
    allow_remote_bind: bool = False
    urls: dict[str, str | None] = field(default_factory=endpoint_urls)


@dataclass(frozen=True)
class Config:
    path: Path
    agent: AgentConfig


def load_config(path: Path) -> Config:
    if not path.exists():
        raise FileNotFoundError(f'Config file not found: {path}')
    try:
        raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    except yaml.YAMLError as exc:
        raise ConfigError([f'{path.name} is not valid YAML: {exc}']) from exc
    raw = fill_placeholders(raw)
    values = read_settings(raw, SETTINGS)
    problems = []
    # Every key lives under agent, so a typo there would otherwise be silently ignored.
    known = {setting.path.split('.', 1)[1] for setting in SETTINGS}
    unknown = sorted(set(raw.get('agent') or {}) - known) + sorted(f'(top level) {k}' for k in set(raw) - {'agent'})
    if unknown:
        problems.append(f"unknown key(s) {', '.join(unknown)}; expected agent: with {', '.join(sorted(known))}")
    if values['agent.max_steps'] is not None and values['agent.max_steps'] < 1:
        problems.append('agent.max_steps must be at least 1')
    if values['agent.workflows_hardware'] and not is_loopback_host(str(values['agent.http_host'] or '')):
        problems.append('agent.workflows_hardware needs agent.http_host 127.0.0.1: the workflow server has no login, so on another '
                        'address anyone who reaches the port would run workflows on the real instrument')
    if values['agent.endpoint_role'] not in ('agent', 'operator'):
        problems.append(f"agent.endpoint_role must be agent or operator, not {values['agent.endpoint_role']!r}")
    elif values['agent.endpoint_role'] == 'operator' and not is_loopback_host(str(values['agent.http_host'] or '')):
        problems.append('agent.endpoint_role operator needs agent.http_host 127.0.0.1: it approves workflows for the real instrument '
                        'and has no login')
    operator_port = values['agent.workflow_operator_port'] or 0
    if not 0 <= operator_port <= 65535 or operator_port == values['agent.http_port']:
        problems.append(f'agent.workflow_operator_port must be 0 (a free port) or a port up to 65535 other than agent.http_port, not {operator_port!r}')
    elif operator_port and values['agent.endpoint_role'] == 'operator':
        print(f'Warning: {path.name}: agent.workflow_operator_port is ignored with agent.endpoint_role operator; '
              'this endpoint serves the approvals on agent.http_port.', file=sys.stderr)
    try:
        urls = endpoint_urls(values['agent.urls'], 'agent.urls')
    except ValueError as exc:
        problems.append(str(exc))
    startup_agents = values['agent.startup_agents'] or []
    if not isinstance(startup_agents, list) or not all(isinstance(e, dict) and e.get('name') for e in startup_agents):
        problems.append('agent.startup_agents must be a list of agents, each with a name')
    if problems:
        raise ConfigError(problems)
    return Config(
        path=path,
        agent=AgentConfig(
            name=values['agent.name'],
            transport=values['agent.transport'],
            http_host=values['agent.http_host'],
            http_port=values['agent.http_port'],
            mcp_urls=[str(url) for url in values['agent.mcp_urls']],
            model=values['agent.model'],
            model_provider=values['agent.model_provider'],
            max_steps=values['agent.max_steps'],
            use_init_chat_model=values['agent.use_init_chat_model'],
            startup_agents=[dict(entry) for entry in startup_agents],
            workflows=bool(values['agent.workflows']) or bool(values['agent.workflows_hardware']),
            workflows_hardware=bool(values['agent.workflows_hardware']),
            endpoint_role=str(values['agent.endpoint_role']),
            workflow_operator_port=int(operator_port),
            allowed_hosts=[str(host) for host in values['agent.allowed_hosts'] or []],
            allow_remote_bind=bool(values['agent.allow_remote_bind']),
            urls=urls,
        ),
    )


def build_command(config: Config) -> list[str]:
    agent = config.agent
    command = python_command(
        '-m',
        'asyncroscopy.mcp.agent_mcp_server',
        '--name',
        agent.name,
        '--transport',
        agent.transport,
        '--http-host',
        agent.http_host,
        '--http-port',
        str(agent.http_port),
        '--mcp-urls-json',
        json.dumps(agent.mcp_urls),
        '--model',
        agent.model,
        '--model-provider',
        agent.model_provider,
        '--max-steps',
        str(agent.max_steps),
        '--startup-agents-json',
        json.dumps(agent.startup_agents),
        extras=AGENT_EXTRAS,
        # Install the extras only if they are missing. Otherwise skip uv's sync
        # so this child cannot race other launchers re-syncing the same venv.
        sync=not agent_extras_installed(),
    )
    if agent.endpoint_role != 'agent':
        command += ['--endpoint-role', agent.endpoint_role]
    elif agent.workflow_operator_port:
        command += ['--workflow-operator-port', str(agent.workflow_operator_port)]
    if agent.use_init_chat_model:
        command.append('--use-init-chat-model')
    if agent.allowed_hosts:
        command += ['--allowed-hosts-json', json.dumps(agent.allowed_hosts)]
    if agent.allow_remote_bind:
        command.append('--allow-remote-bind')
    if any(agent.urls.values()):
        command += ['--urls-json', json.dumps(agent.urls)]
    if agent.workflows_hardware:
        command.append('--workflows-hardware')
    elif not agent.workflows:
        command.append('--no-workflows')
    return command


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yaml', type=Path, default=DEFAULT_CONFIG_PATH, metavar='PATH', help='Agent YAML config to start from.')
    parser.add_argument(
        '--interactive',
        action='store_true',
        default=False,
        help='Query the swarm in this terminal instead of serving it over MCP.',
    )
    add_lifecycle_args(parser)
    return parser.parse_args(argv)


def run_interactive(config: Config) -> int:
    """Run the swarm in this process and prompt it from stdin, without serving MCP."""
    from asyncroscopy.agents.graphs.swarm import Agent, AgentSwarm

    swarm = AgentSwarm(
        model=config.agent.model,
        model_provider=config.agent.model_provider,
        max_steps=config.agent.max_steps,
        startup_agents=[Agent(**entry) for entry in config.agent.startup_agents],
        use_init_chat_model=config.agent.use_init_chat_model,
    )
    asyncio.run(swarm.start(config.agent.mcp_urls))

    print("Entering interactive mode. Type 'exit' to quit.")
    while True:
        prompt = input("Agent Prompt (or 'exit'): ")
        if prompt.lower() == 'exit':
            break
        print(f"Response: {asyncio.run(swarm.query(prompt))}")
    return 0


def main(argv: list[str] | None = None) -> int:
    stop_on_termination()  # `kill <launcher>` must also stop the server it started
    args = parse_args(argv)
    install_shutdown_handlers(args.parent_pid)
    try:
        config = load_config(args.yaml)
    except (FileNotFoundError, KeyError, ValueError, TypeError) as exc:
        print(f'Config error: {exc}', file=sys.stderr)
        return 1
    # Its own state file, so a cleanup never touches the server stack or another agent.
    state_name = f"run_llm_{config.agent.name}_{config.agent.http_port}"
    if args.cleanup:
        with ProcessManager(name=state_name) as manager:
            state_dir = manager.state_dir
        # Also a run on this port recorded under another agent.name (the name was changed since, as in the
        # Asyncroscopy_Agent_MCP to Asyncroscopy_Workflow_MCP rename).
        for other in sorted(state_dir.glob(f'run_llm_*_{config.agent.http_port}.json')):
            with ProcessManager(name=other.stem):
                pass
        print('Stopped processes left by an earlier run.')
        return 0

    if args.interactive:
        return run_interactive(config)

    command = build_command(config)

    print(f'Starting workflow server {config.agent.name}')
    print(f'  config:  {config.path}')
    print(f'  http:    http://{config.agent.http_host}:{config.agent.http_port}/mcp')
    print(f'  tools:   {", ".join(config.agent.mcp_urls) or "(none)"}')
    print(f'  command: {" ".join(command)}')

    env = {**os.environ, 'PYTHONUNBUFFERED': '1'}

    try:
        with ProcessManager(name=state_name) as manager:
            managed: ManagedProcess = manager.start_process(
                key="agent_mcp",
                label=f"Workflow Server ({config.agent.name})",
                command=command,
                env=env,
                stdout=None,
                stderr=None,
            )
            print("Workflow server started. Press Ctrl+C to terminate.")

            # Loop with a timeout so Python catches SIGINT (Ctrl+C) on Windows
            while managed.running:
                try:
                    managed.process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            # The server stopped on its own. Fail so a supervisor sees it, as run_mcp.py does.
            code = managed.process.returncode
            print(f"Workflow server exited with code {code}", file=sys.stderr)
            return code or 1

    except KeyboardInterrupt:
        print("\nShutting down workflow server...")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())