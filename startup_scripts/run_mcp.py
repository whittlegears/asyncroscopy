#!/usr/bin/env python
"""Start the asyncroscopy MCP server from an explicit YAML config."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable
import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from asyncroscopy.core.names import endpoint_urls  # noqa: E402
from asyncroscopy.mcp.endpoint_auth import AuthSettings, is_loopback, remote_without_auth  # noqa: E402
from asyncroscopy.safety.permissions import default_approval_ttl_s  # noqa: E402
from asyncroscopy.utils.process_manager import ManagedProcess, ProcessManager, listening_pids, python_command, stop_on_termination  # noqa: E402
from startup_scripts.config_schema import ConfigError, Setting, fill_placeholders, read_config, read_settings  # noqa: E402
from startup_scripts.lifecycle import add_lifecycle_args, install_shutdown_handlers  # noqa: E402

# The config the GUI opens first. The launcher itself needs --yaml: it never picks an instrument for you.
DEFAULT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'mcp.yaml'
YAML_REQUIRED = ('--yaml is required: name the MCP config of the stack to serve, e.g. configs/mcp_dt.yaml for the '
                 'digital twin or configs/mcp.yaml for the Spectra 300.')


def host_presets() -> dict[str, str]:
    """Tango hosts this project points at day to day. The GUI opens on the first, the digital twin, so a fresh launch
    never talks to the real instrument. The Spectra 300's address is read from its stack YAML, the one place it is
    written; without that file there is no such preset."""
    presets = {'Digital twin': 'localhost'}
    try:
        raw = yaml.safe_load((PROJECT_DIR / 'configs' / 'Spectra300.yaml').read_text(encoding='utf-8')) or {}
        host = fill_placeholders(raw)['tango']['host']
    except (OSError, yaml.YAMLError, KeyError, TypeError, ConfigError):  # ConfigError: no site value for the address
        return presets
    if host:
        presets['Spectra300'] = str(host)
    return presets


HOST_PRESETS = host_presets()

TITLE = 'Asyncroscopy MCP Startup'
LAUNCHER = 'startup_scripts/run_mcp.py'
SETTINGS = [
    Setting('tango.host', required=True, section='Database', label='Tango host', presets=HOST_PRESETS),
    Setting('tango.port', 'int', required=True, section='Database', label='Tango port'),
    Setting('mcp.name', required=True, section='MCP server', label='Name'),
    Setting('mcp.transport', required=True, section='MCP server', choices=('streamable-http',)),
    Setting('mcp.http_host', required=True, section='MCP server', label='HTTP host'),
    Setting('mcp.http_port', 'int', required=True, section='MCP server', label='HTTP port'),
    Setting('mcp.quiet', 'bool', True, section='MCP server', label='Quiet mode'),
    Setting('mcp.tool_log', section='MCP server', label='Tool call log (JSONL)', help='Blank disables it.'),
    Setting('mcp.data_device_address', required=True, section='Data access', label='DATA device'),
    Setting('mcp.blocked_classes', 'list', [], section='Access control'),
    Setting('mcp.include_only_functions', 'list', [], section='Access control', help='Blank: every non-blocked command.'),
    Setting('mcp.attribute_tools', 'list', [], section='Access control', help='Class.attribute globs offered as set_/get_ tools. Blank: none.'),
    Setting('mcp.needs_approval', 'yaml', {}, section='Access control', label='Needs approval'),
]
# Lines mcp_server.py prints once tools are registered, or when it cannot start.
OPERATOR_HOST = '127.0.0.1'
STATUS_PATTERNS = [
    (re.compile(r'MCP ready: (\d+) tool'), '{0} tools', False),
    (re.compile(r'MCP ERROR: .*in use'), 'port in use', True),
    (re.compile(r'MCP ERROR: '), 'server error', True),
]


def is_config(raw) -> bool:
    # A server config may carry an mcp stub. It is listed with the server configs.
    return isinstance(raw, dict) and isinstance(raw.get('mcp'), dict) and 'instrument' not in raw


@dataclass(frozen=True)
class MCPConfig:
    name: str
    transport: str
    http_host: str
    http_port: int
    data_device_address: str
    quiet: bool
    blocked_classes: list[str]
    needs_approval: dict[str, list[str]]
    include_only_functions: list[str] = field(default_factory=list)
    attribute_tools: list[str] = field(default_factory=list)  # writable attributes offered as tools (asyncroscopy.mcp.attribute_tools)
    descriptions: dict[str, str] = field(default_factory=dict)  # tool descriptions where a device gives none
    tool_log: str = ''
    endpoint_role: str = 'agent'
    risk: dict[str, str] = field(default_factory=dict)
    # mcp.safety.auto_routine is what auto mode runs without a person. None means what the devices declare.
    auto_routine: dict[str, list[str]] | None = None
    agent_profile: str = ''  # agent profile YAML whose tool selection endpoint_info reports. Empty means the default.
    trace: str = ''
    clock_device: str = ''  # instrument whose clock_s stamps trace events. Empty means this computer's time.
    trace_follow: list[str] = field(default_factory=list)  # what the operator endpoint's trace_since reads. Empty means trace's directory.
    data_views: list[str] = field(default_factory=list)
    urls: dict[str, str | None] = field(default_factory=endpoint_urls)
    permissions_file: str = ''
    approval_ttl_s: float = default_approval_ttl_s
    job_limits: dict[str, float] = field(default_factory=dict)
    # From the stack's preconditions file (mcp.preconditions), which every endpoint of the stack names:
    # argument_hints {"Class.command" or tool-name glob: {"args": [...]}} for commands whose device declares no args, and
    # beam_path {"state_command", "state_from", "blocked_when"}, checked before each acquisition (None: the packaged defaults).
    argument_hints: dict[str, dict] = field(default_factory=dict)
    beam_path: dict | None = None
    # acquisition_time {"limit_s", "estimates"}: acquisitions estimated to take longer are refused (None: no estimates).
    acquisition_time: dict | None = None
    # mcp.command_timeout_s: how long one device command may take. None means the server's default (COMMAND_TIMEOUT_MILLIS).
    command_timeout_s: float | None = None
    # mcp.instrument_notes: the stack's instrument notes file, which notes_for reads and endpoint_info reports. '' means
    # the notes seeded for the stack (asyncroscopy.agents.memory).
    instrument_notes: str = ''
    # mcp.never: {class or "*": [command names or globs]} that no endpoint runs.
    never: dict[str, list[str]] = field(default_factory=dict)
    # An older config's mcp.blocked_functions: as before, kept from the agent endpoint only (build_command adds it to
    # never there); the operator endpoint beside it still serves them.
    agent_never: dict[str, list[str]] = field(default_factory=dict)
    # http_host 0.0.0.0 on a stack that is not simulated binds 127.0.0.1 unless this is true. The devices' simulated property says which it is.
    allow_remote_bind: bool = False
    # Bearer-token verification by the facility's token service. None means no token check. See docs/Operation/remote_access.md.
    auth: AuthSettings | None = None
    # Port of the operator endpoint started beside this agent endpoint. None starts no operator endpoint.
    operator_port: int | None = None
    # Names (besides the bind host, localhost and, on 0.0.0.0, this computer) that a request's Host and Origin may give,
    # such as the name a proxy or another machine reaches the endpoint by. Anything else is refused (asyncroscopy.mcp.host_guard).
    allowed_hosts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Config:
    path: Path
    tango_host: str
    tango_port: int
    mcp: MCPConfig


def _auto_routine(mcp: dict, path) -> dict[str, list[str]] | None:
    """mcp.safety.auto_routine, checked; None when the config leaves it out (what the devices declare applies)."""
    raw = (mcp.get('safety') or {}).get('auto_routine')
    if raw is None:
        return None
    from asyncroscopy.safety.policy import check_auto_routine

    return check_auto_routine(raw, f"{path}: mcp.safety")


def _module_list(value, where: str) -> list[str]:
    """One module name or a list of them."""
    if value is None or value == '':
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise ValueError(f"{where} must be a module name or a list of module names, not {value!r}")


def _host_list(value, path) -> list[str]:
    if value in (None, ''):
        return []
    if isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value):
        return [item.strip() for item in value]
    raise ValueError(f"{path}: mcp.allowed_hosts must be a list of host names or addresses, not {value!r}")


def _operator_port(mcp: dict, path) -> int | None:
    port = mcp.get('operator_port')
    if port in (None, ''):
        return None
    if str(mcp.get('endpoint_role', 'agent')) != 'agent':
        raise ValueError(f"{path}: mcp.operator_port belongs on an agent endpoint, not on a {mcp.get('endpoint_role')} endpoint")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535 or port == mcp.get('http_port'):
        raise ValueError(f"{path}: mcp.operator_port must be a port from 1 to 65535 other than mcp.http_port, not {port!r}")
    return port


def _command_timeout(mcp: dict, path) -> float | None:
    """mcp.command_timeout_s as a number of seconds over 0; None when the config does not give it."""
    value = mcp.get('command_timeout_s')
    if value in (None, ''):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = 0.0
    if not seconds > 0:
        raise ConfigError([f'{path}: mcp.command_timeout_s must be a number of seconds over 0, got {value!r}'])
    return seconds


def _instrument_notes(mcp: dict, path) -> str:
    """mcp.instrument_notes, the stack's notes file (relative paths from the project directory), which must exist;
    '' when the config names none (notes_for then reads the notes seeded for the stack)."""
    name = mcp.get('instrument_notes')
    if not name:
        return ''
    file = _project_file(name)
    if not file.is_file():
        raise ConfigError([f'{path}: mcp.instrument_notes {name}: no such file (looked for {file})'])
    return str(file)


def _project_file(name: str) -> Path:
    return Path(name) if Path(name).is_absolute() else PROJECT_DIR / name


def _device_tools(mcp: dict, attribute_tools: list[str], path) -> dict:
    """attribute_tools and descriptions: from the file mcp.device_tools names (relative paths from the project
    directory), which every endpoint of one stack names, or from this config itself; not both."""
    name = mcp.get('device_tools')
    if not name:
        return {'attribute_tools': attribute_tools, 'descriptions': {str(k): str(v) for k, v in (mcp.get('descriptions') or {}).items()}}
    if attribute_tools or mcp.get('descriptions'):
        raise ConfigError([f'{path}: attribute_tools and descriptions go in the file mcp.device_tools names ({name}), not in this config too'])
    try:
        raw = yaml.safe_load(_project_file(name).read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError([f'{path}: mcp.device_tools {name}: {exc}']) from exc
    if not isinstance(raw, dict) or set(raw) - {'attribute_tools', 'descriptions'}:
        raise ConfigError([f'{path}: mcp.device_tools {name} takes attribute_tools and descriptions, got {sorted(raw) if isinstance(raw, dict) else raw!r}'])
    tools, texts = raw.get('attribute_tools') or [], raw.get('descriptions') or {}
    if not isinstance(tools, list) or not isinstance(texts, dict):
        raise ConfigError([f'{path}: mcp.device_tools {name}: attribute_tools is a list and descriptions a mapping'])
    return {'attribute_tools': [str(t) for t in tools], 'descriptions': {str(k): str(v) for k, v in texts.items()}}


def _preconditions(mcp: dict, path) -> dict:
    """argument_hints and beam_path from the file mcp.preconditions names (relative paths from the project directory),
    so every endpoint of one stack reads the same ones; none named: no hints and the packaged beam-path defaults."""
    if {'argument_hints', 'beam_path', 'acquisition_time'} & set(mcp):
        raise ConfigError([f'{path}: argument_hints, beam_path and acquisition_time go in the file mcp.preconditions names, shared by every endpoint of the stack'])
    name = mcp.get('preconditions')
    if not name:
        return {'argument_hints': {}, 'beam_path': None, 'acquisition_time': None}
    file = _project_file(name)
    try:
        raw = yaml.safe_load(file.read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError([f'{path}: mcp.preconditions {name}: {exc}']) from exc
    if not isinstance(raw, dict) or set(raw) - {'argument_hints', 'beam_path', 'acquisition_time'}:
        raise ConfigError([f'{path}: mcp.preconditions {name} takes argument_hints, beam_path and acquisition_time, got {sorted(raw) if isinstance(raw, dict) else raw!r}'])
    return {'argument_hints': dict(raw.get('argument_hints') or {}), 'beam_path': raw.get('beam_path'), 'acquisition_time': raw.get('acquisition_time')}


def _packaged_approvals(path) -> dict[str, list[str]]:
    """The needs_approval of the packaged config (DEFAULT_CONFIG_PATH), for an agent config that gives none: without
    it the DATA device's high-risk writes and any aberration corrector run unheld. Read from that file, so the two
    cannot differ. Printed loudly; a config that wants no holds says needs_approval: {}."""
    try:
        packaged = (yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding='utf-8')) or {})['mcp']['needs_approval']
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise ConfigError([f'{path}: mcp.needs_approval is not given, and the packaged one in {DEFAULT_CONFIG_PATH} cannot be read '
                           f'({type(exc).__name__}: {exc}); give needs_approval in this config']) from exc
    if not isinstance(packaged, dict) or not all(isinstance(v, list) for v in packaged.values()):
        raise ConfigError([f'{path}: mcp.needs_approval is not given, and the packaged one in {DEFAULT_CONFIG_PATH} is not '
                           '{class or selector: [commands]}; give needs_approval in this config'])
    print(f'[config] WARNING {path}: mcp.needs_approval is not given, so the packaged one from {DEFAULT_CONFIG_PATH} holds '
          f'these calls for a person: {json.dumps(packaged)}. Give needs_approval in this config to choose your own '
          '(needs_approval: {} holds none).', file=sys.stderr, flush=True)
    return {str(k): [str(c) for c in v] for k, v in packaged.items()}


def _translate_old_keys(mcp: dict, path) -> None:
    """Read the keys of an older MCP config in their new places, with a warning, so its YAML still starts:
    mcp.blocked_functions (kept from the agent endpoint, as before) goes into agent_never, mcp.analysis_url into
    mcp.urls.analysis, and a config with no needs_approval gets the packaged one (``_packaged_approvals``)."""
    blocked = mcp.pop('blocked_functions', None)
    if blocked:
        if not isinstance(blocked, dict) or not all(isinstance(v, list) for v in blocked.values()):
            raise ConfigError([f'{path}: mcp.blocked_functions must map a class (or "*") to a list of command names'])
        mcp['agent_never'] = {str(k): [str(c) for c in v] for k, v in blocked.items()}
        print(f'[config] {path}: mcp.blocked_functions is read as before: the agent endpoint does not run those commands, and '
              'the operator endpoint still does. Move them to mcp.never to keep them from every endpoint', file=sys.stderr, flush=True)
    if mcp.get('needs_approval') is None and str(mcp.get('endpoint_role', 'agent')) == 'agent':
        mcp['needs_approval'] = _packaged_approvals(path)
    url = mcp.pop('analysis_url', None)
    if url:
        urls = dict(mcp.get('urls') or {})
        if urls.get('analysis') not in (None, '', url):
            raise ConfigError([f'{path}: mcp.analysis_url {url!r} and mcp.urls.analysis {urls["analysis"]!r} disagree; keep only urls.analysis'])
        urls['analysis'] = url
        mcp['urls'] = urls
        print(f'[config] {path}: mcp.analysis_url is read as mcp.urls.analysis; move it there', file=sys.stderr, flush=True)


def load_config(path: Path) -> Config:
    raw = fill_placeholders(read_config(path))  # with its extends: chain merged in, as run_servers reads a stack config
    values = read_settings(raw, SETTINGS)
    _translate_old_keys(raw['mcp'], path)
    needs_approval = values['mcp.needs_approval'] or raw['mcp'].get('needs_approval') or {}  # the packaged one when none is given
    if not all(isinstance(names, list) for names in needs_approval.values()):
        raise ConfigError(['mcp.needs_approval must map a class (or "*") to a list of command names'])
    # Settings the GUI has no widget for, such as safety, trace and auth, are read straight from the YAML.
    mcp = raw['mcp']
    return Config(
        path=path,
        tango_host=values['tango.host'],
        tango_port=values['tango.port'],
        mcp=MCPConfig(
            name=values['mcp.name'],
            transport=values['mcp.transport'],
            http_host=values['mcp.http_host'],
            http_port=values['mcp.http_port'],
            data_device_address=values['mcp.data_device_address'],
            quiet=values['mcp.quiet'],
            blocked_classes=values['mcp.blocked_classes'],
            needs_approval={key: [str(name) for name in names] for key, names in needs_approval.items()},
            include_only_functions=values['mcp.include_only_functions'],
            **_device_tools(mcp, values['mcp.attribute_tools'], path),
            tool_log=values['mcp.tool_log'] or '',
            endpoint_role=str(mcp.get('endpoint_role', 'agent')),
            risk={str(k): str(v) for k, v in ((mcp.get('safety') or {}).get('risk') or {}).items()},
            auto_routine=_auto_routine(mcp, path),
            agent_profile=str(mcp.get('agent_profile') or ''),
            trace=str(mcp.get('trace') or ''),
            clock_device=str(mcp.get('clock_device') or ''),
            trace_follow=_module_list(mcp.get('trace_follow'), 'mcp.trace_follow'),
            data_views=_module_list(mcp.get('data_views'), 'mcp.data_views'),
            urls=endpoint_urls(mcp.get('urls'), f'{path}: mcp.urls'),
            permissions_file=str(mcp.get('permissions_file') or ''),
            approval_ttl_s=float(mcp.get('approval_ttl_s') or default_approval_ttl_s),
            job_limits={str(k): float(v) for k, v in (mcp.get('job_limits') or {}).items() if v not in (None, '')},
            **_preconditions(mcp, path),
            command_timeout_s=_command_timeout(mcp, path),
            instrument_notes=_instrument_notes(mcp, path),
            never={str(k): [str(c) for c in v] for k, v in (mcp.get('never') or {}).items()},
            agent_never=dict(mcp.get('agent_never') or {}),
            allow_remote_bind=mcp.get('allow_remote_bind') is True,
            # A relative public_key_file is read from the project directory. Dev tokens live under outputs/dev_tokens.
            auth=AuthSettings.from_config(mcp.get('auth'), base_dir=PROJECT_DIR),
            operator_port=_operator_port(mcp, path),
            allowed_hosts=_host_list(mcp.get('allowed_hosts'), path),
        ),
    )


def remote_auth_problem(config: Config, simulated: Callable[[str, int, str | None], bool] | None = None) -> str | None:
    """Why this endpoint must not start: a stack that is not simulated, reachable from other machines,
    with no mcp.auth. ``simulated``: a callable (tango_host, tango_port, unused) -> bool; by
    default the stack's devices are asked, as the server itself does."""
    mcp = config.mcp
    if mcp.auth is not None or mcp.transport != 'streamable-http' or is_loopback(mcp.http_host):
        return None
    if simulated is None:
        from asyncroscopy.mcp.mcp_server import stack_simulated as simulated
    is_simulated = bool(simulated(config.tango_host, config.tango_port, None))
    from asyncroscopy.core.net import bind_host

    bound, _note = bind_host(mcp.http_host, mcp.allow_remote_bind, is_simulated)
    return remote_without_auth(bound, is_simulated, mcp.auth)


def operator_config(config: Config) -> Config | None:
    """The operator endpoint that starts beside an agent endpoint, or None when mcp.operator_port is not set.

    It serves the same stack on 127.0.0.1 only and has no login. It offers what a person needs and an agent must
    not have, such as ground-truth exports.
    """
    mcp = config.mcp
    if mcp.operator_port is None:
        return None
    trace_dir = Path(mcp.trace).parent if mcp.trace else None
    return replace(config, mcp=replace(
        mcp,
        name=f'{mcp.name}_Operator',
        http_host=OPERATOR_HOST,
        http_port=mcp.operator_port,
        endpoint_role='operator',
        needs_approval={},
        include_only_functions=[],
        tool_log='',
        agent_profile='',
        trace=(trace_dir / 'mcp_operator.jsonl').as_posix() if trace_dir else '',
        trace_follow=[trace_dir.as_posix()] if trace_dir else [],
        allow_remote_bind=False,
        auth=None,
        operator_port=None,
        allowed_hosts=[],
    ))


def build_command(config: Config) -> list[str]:
    command = python_command(
        '-m',
        'asyncroscopy.mcp.mcp_server',
        '--name',
        config.mcp.name,
        '--tango-host',
        config.tango_host,
        '--tango-port',
        str(config.tango_port),
        '--transport',
        config.mcp.transport,
        '--http-host',
        config.mcp.http_host,
        '--http-port',
        str(config.mcp.http_port),
        '--data-device-address',
        config.mcp.data_device_address,
        '--blocked-classes-json',
        json.dumps(config.mcp.blocked_classes),
        '--needs-approval-json',
        json.dumps(config.mcp.needs_approval),
        '--include-only-functions-json',
        json.dumps(config.mcp.include_only_functions),
    )
    if config.mcp.quiet:
        command.append('--quiet')
    if config.mcp.tool_log:
        command.extend(['--tool-log', config.mcp.tool_log])
    command.extend(['--endpoint-role', config.mcp.endpoint_role])
    if config.mcp.risk:
        command.extend(['--risk-json', json.dumps(config.mcp.risk)])
    if config.mcp.auto_routine is not None:
        command.extend(['--auto-routine-json', json.dumps(config.mcp.auto_routine)])
    if config.mcp.agent_profile:
        command.extend(['--agent-profile', config.mcp.agent_profile])
    if config.mcp.trace:
        command.extend(['--trace', config.mcp.trace])
    if config.mcp.clock_device:
        command.extend(['--clock-device', config.mcp.clock_device])
    if config.mcp.trace_follow:
        command.extend(['--trace-follow-json', json.dumps(config.mcp.trace_follow)])
    if config.mcp.data_views:
        command.extend(['--data-views-json', json.dumps(config.mcp.data_views)])
    if any(config.mcp.urls.values()):
        command.extend(['--urls-json', json.dumps(config.mcp.urls)])
    if config.mcp.permissions_file:
        command.extend(['--permissions-file', config.mcp.permissions_file])
    if config.mcp.approval_ttl_s != default_approval_ttl_s:
        command.extend(['--approval-ttl-s', str(config.mcp.approval_ttl_s)])
    if config.mcp.job_limits:
        command.extend(['--job-limits-json', json.dumps(config.mcp.job_limits)])
    if config.mcp.argument_hints:
        command.extend(['--argument-hints-json', json.dumps(config.mcp.argument_hints)])
    if config.mcp.beam_path is not None:
        command.extend(['--beam-path-json', json.dumps(config.mcp.beam_path)])
    if config.mcp.acquisition_time is not None:
        command.extend(['--acquisition-time-json', json.dumps(config.mcp.acquisition_time)])
    never = {k: list(v) for k, v in config.mcp.never.items()}
    if config.mcp.endpoint_role == 'agent':  # an older config's blocked_functions hide commands from agents only
        for dev_class, commands in config.mcp.agent_never.items():
            never[dev_class] = list(dict.fromkeys(never.get(dev_class, []) + commands))
    if never:
        command.extend(['--never-json', json.dumps(never)])
    if config.mcp.command_timeout_s is not None:
        command.extend(['--command-timeout-s', str(config.mcp.command_timeout_s)])
    if config.mcp.instrument_notes:
        command.extend(['--instrument-notes', config.mcp.instrument_notes])
    if config.mcp.allow_remote_bind:
        command.append('--allow-remote-bind')
    if config.mcp.auth is not None:
        command.extend(['--auth-json', config.mcp.auth.to_json()])
    if config.mcp.allowed_hosts:
        command.extend(['--allowed-hosts-json', json.dumps(config.mcp.allowed_hosts)])
    if config.mcp.descriptions:
        command.extend(['--descriptions-json', json.dumps(config.mcp.descriptions)])
    if config.mcp.attribute_tools:
        command.extend(['--attribute-tools-json', json.dumps(config.mcp.attribute_tools)])
    return command


def start_operator(manager: ProcessManager, operator: Config | None, env: dict[str, str]) -> None:
    if operator is None:
        return
    port = operator.mcp.http_port
    if listening_pids(port):
        print(f'  operator endpoint: port {port} is already in use, so none is started here')
        return
    manager.start_process(key=operator.mcp.name, label=f'MCP Server ({operator.mcp.name})', command=build_command(operator),
                          env=env, stdout=None, stderr=None)
    print(f'  operator endpoint for the GUI: http://{operator.mcp.http_host}:{port}/mcp')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yaml', type=Path, default=None, metavar='PATH', help='MCP YAML config to start from (required).')
    add_lifecycle_args(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    stop_on_termination()  # `kill <launcher>` must also stop the server it started
    args = parse_args(argv)
    install_shutdown_handlers(args.parent_pid)
    if args.yaml is None:
        print(f'Config error: {YAML_REQUIRED}', file=sys.stderr)
        return 1
    try:
        config = load_config(args.yaml)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f'Config error: {exc}', file=sys.stderr)
        return 1
    state_name = f"run_mcp_{config.mcp.name}_{config.mcp.http_port}"
    if args.cleanup:
        with ProcessManager(name=state_name):
            pass
        print('Stopped processes left by an earlier run.')
        return 0
    refused = remote_auth_problem(config)
    if refused:
        print(f'Config error: {config.path}: {refused}', file=sys.stderr)
        return 1

    env = {**os.environ, 'TANGO_HOST': f'{config.tango_host}:{config.tango_port}', 'PYTHONUNBUFFERED': '1'}
    command = build_command(config)
    
    print(f'Starting MCP server {config.mcp.name}')
    print(f'  config: {config.path}')
    print(f'  tango:  {env["TANGO_HOST"]}')
    print(f'  http:   http://{config.mcp.http_host}:{config.mcp.http_port}/mcp')
    print(f'  command: {" ".join(command)}')

    try:
        # One state file per name and port so bridges on other ports survive.
        with ProcessManager(name=state_name) as manager:
            managed: ManagedProcess = manager.start_process(
                key=config.mcp.name,
                label=f"MCP Server ({config.mcp.name})",
                command=command,
                env=env,
                stdout=None,
                stderr=None,
            )
            start_operator(manager, operator_config(config), env)
            print("MCP server started. Press Ctrl+C to terminate.")
            
            # Loop with a timeout so Python catches SIGINT (Ctrl+C) on Windows
            while managed.running:
                try:
                    managed.process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            # The server stopped on its own, from a taken port, unreachable Tango or a crash. Fail so a
            # supervisor such as systemd or Kubernetes sees it. Its own output went straight to this stdout/stderr.
            code = managed.process.returncode
            print(f'MCP server {config.mcp.name} exited with code {code}', file=sys.stderr)
            return code or 1

    except KeyboardInterrupt:
        print("\nShutting down MCP server...")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())