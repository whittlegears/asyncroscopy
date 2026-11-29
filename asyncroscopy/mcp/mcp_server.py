"""FastMCP bridge for asyncroscopy Tango devices.

The server discovers the devices in the Tango database, decides once what each command is
(``asyncroscopy.mcp.descriptors``), and offers every command as an MCP tool. A tool call passes an
ordered list of interceptors (``asyncroscopy.mcp.interceptors``): the job checks,
logging and the trace, an acquisition's preview. The native tools (data, jobs, discovery, skills,
the trace and the emergency stop) come from the components in ``asyncroscopy.mcp.components``.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import inspect
import json
import re
import socket
import traceback
import warnings
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Annotated, Any, Callable

from fastmcp import FastMCP
from fastmcp.server.server import Transport
from fastmcp.tools import Tool, tool
from mcp.types import ToolAnnotations
from pydantic import Field
from tango import CmdArgType, CommandInfo, Database, DeviceProxy, DispLevel
from tango.utils import TO_TANGO_TYPE, is_array_type, is_bool_type, is_float_type, is_int_type, is_scalar_type, is_str_type

from asyncroscopy import settings
from asyncroscopy.core.names import CALLER_HEADER, ENVELOPE_VERBS, RUN_HEADER, TANGO_READS, endpoint_urls, tool_name
from asyncroscopy.core.net import bind_host, is_remote_host
from asyncroscopy.data.data_reader import numpy_to_python
from asyncroscopy.mcp import endpoint_auth, host_guard, local_docs
from asyncroscopy.mcp.attribute_tools import AttributeCommand, attribute_tools, unmatched_warnings
from asyncroscopy.mcp.components import (capabilities, data_tools, discovery, estop, jobs, memory_tools, permissions, preconditions, reference_tools,
                                         skills_tools, trace_tools, turns)
from asyncroscopy.mcp.descriptors import DeviceInfo, ToolDescriptor, describe_command, describe_native, read_hints, rule_risk, serves_hints, with_config_args
from asyncroscopy.mcp.limits import Limits
from asyncroscopy.mcp.readback import ReadBack
from asyncroscopy.mcp.interceptors import Call, Interceptor, TimedOut, run_call
from asyncroscopy.utils.commands import param_name as command_param_name
from asyncroscopy.utils.commands import placeholder_doc as _placeholder_doc
from asyncroscopy.safety.permissions import default_approval_ttl_s
from asyncroscopy.safety.policy import (check_command_entries, check_overrides, hard_blocked, is_corrector_device, is_envelope_device, is_probe_device, is_read_only,
                                         is_stem_device, names_command, operator_only)
from asyncroscopy.trace.clock import InstrumentClock
from asyncroscopy.trace.writer import ToolCallLog, TraceWriter

ENDPOINT_ROLES = ("agent", "operator", "monitor")
# The Tango client default of 3000 ms is shorter than a real acquisition: the first acquire_camera_image
# of the digital twin takes over 3 s cold. This is the default when the config gives no mcp.command_timeout_s
# (run_mcp.py also reads the stack's device_timeout_seconds). endpoint_info reports the limit as command_timeout_s.
COMMAND_TIMEOUT_MILLIS = 30_000
# On the agent and monitor endpoints, a DevEncoded reply with more payload bytes than this is not sent to the model:
# the reply gives its metadata and size instead (a whole image in base64 fills a model's context).
ENCODED_REPLY_LIMIT_BYTES = 4096
JOB_LIMITS = ("max_duration_s", "max_dose_e_per_a2")


def _without_param_name(desc: str) -> str:
    """A parameter's description without its ":param name:" prefix, which only names it."""
    return re.sub(r"^(?::param|@param)\s+\w+:\s*", "", desc.strip())


@dataclass
class ServerConfig:
    """What the components are configured with (the MCP config's mcp section, resolved)."""

    name: str
    endpoint_role: str
    data_device_address: str
    risk_overrides: dict[str, str] = field(default_factory=dict)
    auto_routine: dict[str, list[str]] | None = None  # from mcp.safety.auto_routine. None means the routine declarations of the devices apply.
    urls: dict[str, str | None] = field(default_factory=endpoint_urls)
    needs_approval: dict[str, list[str]] = field(default_factory=dict)
    never: dict[str, list[str]] = field(default_factory=dict)  # mcp.never: commands no endpoint runs, besides policy.hard_blocked
    permissions_file: str = ""
    approval_ttl_s: float = default_approval_ttl_s
    job_limits: dict[str, float] = field(default_factory=dict)
    trace_follow: list[str] = field(default_factory=list)
    verbose: bool = True
    auth: Any = None
    agent_profile: str | None = None  # agent profile file whose tool selection endpoint_info reports
    argument_hints: dict[str, dict] = field(default_factory=dict)  # the preconditions file's: args for commands that declare none
    beam_path: dict = field(default_factory=dict)  # the preconditions file's, checked (components.preconditions.check_beam_path)
    instrument_notes: str | None = None  # mcp.instrument_notes: this stack's notes file, served as text (asyncroscopy.agents.memory)
    acquisition_time: dict = field(default_factory=dict)  # the preconditions file's, checked (components.preconditions.check_acquisition_time)

    def high_overrides(self) -> dict[str, str]:
        """The mcp.safety.risk patterns that mark commands high: what a job's dry run must record, not pass through."""
        return {pattern: level for pattern, level in self.risk_overrides.items() if level == "high"}


class MCPServer:
    def __init__(
        self,
        name: str,
        tango_host: str,
        tango_port: int,
        needs_approval: dict[str, list[str]],
        blocked_classes: list[str],
        data_device_address: str,
        include_only_functions: list[str] | None = None,
        verbose: bool = True,
        tool_log_path: str | None = None,
        endpoint_role: str = "agent",
        risk_overrides: dict[str, str] | None = None,
        trace_path: str | None = None,
        database: Any = None,
        urls: dict[str, str | None] | None = None,
        job_limits: dict[str, float] | None = None,
        auth: dict | None = None,
        clock_device: str | None = None,
        trace_follow: list[str] | None = None,
        auto_routine: dict[str, list[str]] | None = None,
        agent_profile: str | None = None,
        permissions_file: str | None = None,
        approval_ttl_s: float = default_approval_ttl_s,
        attribute_tools: list[str] | None = None,
        descriptions: dict[str, str] | None = None,
        argument_hints: dict[str, dict] | None = None,
        beam_path: dict | None = None,
        command_timeout_s: float | None = None,
        never: dict[str, list[str]] | None = None,
        instrument_notes: str | None = None,
        acquisition_time: dict | None = None,
    ) -> None:
        """
        Args:
            name: Display name for the MCP server instance.
            tango_host, tango_port: The Tango database server (e.g. "localhost", 9094).
            needs_approval: Commands the agent endpoint holds for a person's approval unless a person set them otherwise,
                keyed by Tango class name ("*" for every class); entries are command names, "Class.command" or globs.
            blocked_classes: Tango device class names to skip entirely.
            data_device_address: Tango DATA device whose Tiled server list_data and view_data read.
            include_only_functions: Command names/patterns to allow exclusively.
            verbose: Print device discovery and tool registration progress.
            tool_log_path: JSONL file with one line per tool call. Off when empty.
            endpoint_role: "agent" (default) hides operator-only commands such as
                export_ground_truth; "operator" is for the GUI; "monitor" offers only pure reads (get_*,
                list_*, State, Status) and the trace, for a status panel or an agent that must not act.
            risk_overrides: {"Class.command" or tool-name glob: "low"|"high"}, checked before what devices declare.
            trace_path: Instrument Trace JSONL file. Off when empty.
            database: Stands in for the Tango database (anything with get_device_exported);
                asyncroscopy.testing uses it to serve the devices of a test context.
            urls: The other endpoints endpoint_info reports (``asyncroscopy.core.names.endpoint_url_names``), from the
                config; with ``analysis``, wait_for_job also waits on the analysis server's jobs.
            job_limits: {"max_duration_s": ..., "max_dose_e_per_a2": ...}: run_job refuses a plan whose estimate is over either.
            auth: the MCP config's ``auth`` section (asyncroscopy.mcp.endpoint_auth); None: no token check.
            clock_device: Instrument whose clock_s stamps this server's trace events. Empty: this computer's time.
            trace_follow: Trace files, directories or globs the operator endpoint's trace_since reads.
                Empty: the directory of trace_path (every *.jsonl there).
            auto_routine: High-risk commands auto mode runs without a person, as {device kind ("stem", "probe",
                "envelope"): [command globs], "tools": [tool-name or Class.command globs]}; it replaces what the
                devices declare routine. None: the devices' declarations (an electron microscope's imaging,
                spectra, stage moves and beam placement; asyncroscopy.utils.commands.command(routine=True)).
            agent_profile: Agent profile YAML whose tool selection endpoint_info.agent_tools reports. None: the
                packaged default (asyncroscopy/agents/profiles/default.yaml).
            permissions_file: Where people's permission settings are kept, shared with the stack's other endpoints
                (``asyncroscopy.safety.permissions``). None: ``$ASYNCROSCOPY_PERMISSIONS_FILE``, else
                outputs/permissions/permissions.json.
            approval_ttl_s: How long a held call waits for a person, and an approval waits for its call.
            attribute_tools: "Class.attribute" or attribute globs: the writable attributes offered as set_ and get_ tools
                (``asyncroscopy.mcp.attribute_tools``). None or empty: none.
            descriptions: {"Class.command" or tool name: text}: a command's description when its device gives none; added
                to an attribute tool's. "{command_timeout_s}" in a text becomes the bridge's command timeout.
            argument_hints: {"Class.command" or tool-name glob: {"args": [{name, enum, min, max, units}], "readback"}}: the
                args of commands whose device declares none (an older server), or a narrowing of args it declares; shown
                in the tool schema and checked before the call. "readback" as ``readback`` takes it, where none is declared.
            beam_path: {"state_command", "state_from", "blocked_when"}: every endpoint refuses an acquisition while a
                related state reading says the beam path is blocked. None: asyncroscopy.routines.beam's defaults.
            command_timeout_s: How long one device command may take. None: COMMAND_TIMEOUT_MILLIS.
            never: {Tango class or "*": [command names or Class.command globs]} that no endpoint runs, as for
                ``policy.hard_blocked``: the agent endpoint lists and refuses them, the others do not serve them.
            instrument_notes: This stack's instrument notes file, read on this machine: notes_for reads it, and
                endpoint_info serves its text to agents (``asyncroscopy.agents.memory``). None: the notes seeded for
                this stack, or $ASYNCROSCOPY_INSTRUMENT_NOTES.
            acquisition_time: {"limit_s", "estimates": {"Class.command" or tool glob: {"product": [...], "what"}}}: an
                acquisition whose time, estimated from device settings read at call time, is over the limit is refused.
                None: no estimates. ``components.preconditions.check_acquisition_time``.
        """
        if endpoint_role not in ENDPOINT_ROLES:
            raise ValueError(f"endpoint_role must be one of {ENDPOINT_ROLES}, got {endpoint_role!r}")
        limits = {k: float(v) for k, v in (job_limits or {}).items() if v not in (None, "")}
        unknown_limits = set(limits) - set(JOB_LIMITS)
        if unknown_limits:
            raise ValueError(f"unknown job_limits {sorted(unknown_limits)}; allowed: {', '.join(JOB_LIMITS)}")
        self.config = ServerConfig(
            name=name, endpoint_role=endpoint_role, data_device_address=data_device_address,
            risk_overrides=check_overrides(risk_overrides),
            auto_routine=None if auto_routine is None else dict(auto_routine), urls=endpoint_urls(urls),
            needs_approval=check_command_entries(needs_approval), never=_never_entries(never),
            permissions_file=str(Path(permissions_file or settings.get().permissions_file).resolve()), approval_ttl_s=float(approval_ttl_s),
            job_limits=limits, trace_follow=list(trace_follow or ([str(Path(trace_path).parent)] if trace_path else [])),
            verbose=verbose, auth=auth, agent_profile=agent_profile or None,
            argument_hints=dict(argument_hints or {}), beam_path=preconditions.check_beam_path(beam_path),
            instrument_notes=str(Path(instrument_notes).resolve()) if instrument_notes else None,
            acquisition_time=preconditions.check_acquisition_time(acquisition_time),
        )
        # A given database replaces the Tango database lookup. asyncroscopy.testing passes a device list this way.
        self.database = database if database is not None else Database(tango_host, tango_port)
        # This says which stack the endpoint serves. Every endpoint of one stack names the same Tango database,
        # so a client groups the agent, operator and monitor endpoints of an instrument by it.
        self.stack_id = f"tango://{tango_host}:{tango_port}"
        self.mcp = FastMCP(name)
        self.auth = None  # set at the end of __init__
        self.blocked_classes = list(blocked_classes)
        self._blocked_classes_normalized = {cls_name.lower() for cls_name in self.blocked_classes}
        self.include_only_functions = check_command_entries({"*": list(include_only_functions or [])}, "include_only_functions")["*"]
        if any(e.startswith("@") for e in self.include_only_functions):
            raise ValueError("include_only_functions lists commands by name or Class.command glob; selectors such as @acts belong in needs_approval")
        self.attribute_tools = check_command_entries({"*": list(attribute_tools or [])}, "attribute_tools")["*"]
        if any(e.startswith("@") for e in self.attribute_tools):
            raise ValueError("attribute_tools lists attributes by name or Class.attribute glob, not selectors")
        self.descriptions = {str(k).lower(): str(v) for k, v in (descriptions or {}).items()}
        self.verbose = verbose
        self.endpoint_role = endpoint_role
        if command_timeout_s is not None and not float(command_timeout_s) > 0:
            raise ValueError(f"command_timeout_s must be more than 0, got {command_timeout_s!r}")
        self.command_timeout_millis = int(float(command_timeout_s) * 1000) if command_timeout_s is not None else COMMAND_TIMEOUT_MILLIS
        self.tool_log = ToolCallLog(tool_log_path) if tool_log_path else None
        self.trace = TraceWriter(
            trace_path, source="mcp", writer=f"mcp:{name}:{endpoint_role}", clock=InstrumentClock(clock_device or ""),
        ) if trace_path else None
        self.devices: dict[str, DeviceInfo] = {}  # tool prefix -> its device
        self.descriptors: dict[str, ToolDescriptor] = {}  # maps a tool name to what it is, for device tools and native tools
        self.tools: dict[str, dict[str, Callable]] = {}  # tool prefix -> command -> its wrapper
        self.registered: dict[str, Tool] = {}  # maps a tool name to the MCP tool with its description and input schema
        # Tool name -> its device call alone (JSON-safe reply, no interceptors), for reads the bridge makes itself (read-back).
        self.invokers: dict[str, Callable[..., Any]] = {}
        self.native_names: set[str] = set()
        self.interceptors: list[Interceptor] = []
        self._lowered: set[str] = set()  # tools an override made low that the declarations or rules would hold
        self.risk_warnings: list[str] = []  # the safety lines that setup printed
        self.risk_fallbacks: dict[str, list[str]] = {}  # tool prefix -> commands whose risk only the name rules decided
        self.discovery_warnings: list[str] = []
        # Says whether the token of the current caller may call a tool. endpoint_auth.attach replaces it, and find_tools and call_tool ask it.
        self.may_call: Callable[[str], bool] = lambda name: True
        cfg = self.config
        self.data = data_tools.register(self, cfg)
        self.skills = skills_tools.register(self, cfg)
        self.memory = memory_tools.register(self, cfg)
        self.reference = reference_tools.register(self, cfg)
        self.discovery = discovery.register(self, cfg)
        self.estop = estop.register(self, cfg)
        self.jobs = jobs.register(self, cfg)
        self.traces = trace_tools.register(self, cfg)
        self.turns = turns.register(self, cfg)
        self.permissions = permissions.register(self, cfg)
        self.argument_check = preconditions.register(self, cfg.beam_path, cfg.acquisition_time)
        self.capabilities = capabilities.register(self, cfg)
        self.components = [self.data, self.skills, self.memory, self.reference, self.discovery, self.estop, self.jobs, self.traces, self.turns, self.permissions,
                           self.capabilities]
        self.add_interceptor(ReadBack(self))  # a setting is read back after the call that set it
        self._simulated: bool | None = None
        self._memory_simulated: bool | None = None
        self.auth = endpoint_auth.attach(self, auth)  # None without mcp.auth
        self.permissions.attach()
        self.add_interceptor(TimedOut(self.command_timeout_s))

    def add_interceptor(self, interceptor: Interceptor) -> None:
        """Add a step every applicable tool call passes through; the list stays sorted by ``order``."""
        self.interceptors.append(interceptor)
        self.interceptors.sort(key=lambda i: i.order)

    def add_device(self, prefix: str, proxy: Any = None, dev_class: str | None = None, **facts: Any) -> DeviceInfo:
        """Register the device behind a tool prefix (discovery does this; so can a test). ``facts``: DeviceInfo fields."""
        device = DeviceInfo(prefix=prefix, dev_class=dev_class or prefix, proxy=proxy, **facts)
        self.devices[prefix] = device
        return device

    def stack_simulated(self) -> bool:
        """Whether the stack drives a simulator: run_servers' top-level ``simulated:``, which every device holds as
        its ``simulated`` property. True only when every device with a command that acts says simulated true; one that
        says false, says nothing or cannot be read counts as real hardware, and so does a stack with no such device."""
        if self._simulated is None:
            acting = {t.device for t in self.descriptors.values() if not t.native and t.acts}
            devices = [d for prefix, d in self.devices.items() if prefix in acting]
            self._simulated = bool(devices) and all(_says_simulated(d.proxy) for d in devices)
        return bool(self._simulated)

    def memory_simulated(self) -> bool:
        """Whether the agent memory counts this stack as simulated: any device says simulated true. A mixed twin's
        notes and lessons then never go into the hardware folder; ``stack_simulated`` keeps the stricter rule for
        safety (binding, approvals)."""
        if self._memory_simulated is None:
            self._memory_simulated = self.stack_simulated() or any(_says_simulated(d.proxy) for d in self.devices.values())
        return bool(self._memory_simulated)

    @property
    def command_timeout_s(self) -> float:
        return self.command_timeout_millis / 1000

    @property
    def tool_risks(self) -> dict[str, str]:
        """Each device tool's risk."""
        return {name: t.risk for name, t in self.descriptors.items() if not t.native}

    def tool_names(self) -> set[str]:
        """Names of every tool this endpoint offers (device and native)."""
        return {tool_name(prefix, command) for prefix, commands in self.tools.items() for command in commands} | self.native_names

    def caller(self) -> str | None:
        """Who is calling: with mcp.auth, the verified token's subject; without, the self-reported
        X-Asyncroscopy-Caller header. None outside an HTTP request."""
        if self.auth is not None:
            return endpoint_auth.token_subject()
        return self._header(CALLER_HEADER) or None

    def run_id(self) -> str:
        """The agent run of the current request (X-Asyncroscopy-Run; "" without one). Agents open a new MCP
        session for every call, so a held run_job is found again by caller and run, not by session."""
        return self._header(RUN_HEADER)

    def never_runs(self, dev_class: str, command: str) -> bool:
        """Whether no endpoint may run the command: the fixed hard-block set or the config's mcp.never."""
        return hard_blocked(dev_class, command) or names_command(self.config.never, dev_class, command, acts=False, risk="low")

    def client_scope(self) -> str:
        """The client of the current request, for state that must follow one client from call to call (the turn, the
        failure count): its run id; without one, its MCP session ("session:..."); "" when nothing identifies it from
        one request to the next (an unauthenticated stateless HTTP request)."""
        run = self.run_id()
        if run:
            return run
        try:
            from fastmcp.server.dependencies import get_context

            # FastMCP's own key for data that follows one client: the session, or the token's user on a stateless connection.
            key = get_context()._session_scope_key()
        except Exception:
            return ""
        return f"session:{key}" if key else ""

    @staticmethod
    def _header(name: str) -> str:
        try:
            from fastmcp.server.dependencies import get_http_headers

            return get_http_headers().get(name.lower()) or ""
        except Exception:
            return ""

    def _is_blocked_class(self, class_name: str) -> bool:
        return class_name.lower() in self._blocked_classes_normalized

    def _list_all_devices(self) -> list[str]:
        return list(self.database.get_device_exported("*").value_string)

    @staticmethod
    def _is_admin_device(device_name: str) -> bool:
        return device_name.lower().startswith("dserver/")

    @tool()
    def list_devices(self) -> list[str]:
        """List available devices filtered by blocked classes."""
        available = []
        for device_name in self._list_all_devices():
            if self._is_admin_device(device_name):
                continue
            try:
                if not self._is_blocked_class(DeviceProxy(device_name).info().dev_class):
                    available.append(device_name)
            except Exception as exc:
                warnings.warn(f"list_devices: left out {device_name}: {type(exc).__name__}: {exc}", RuntimeWarning, stacklevel=2)
        return available

    def _find_tools(self) -> dict[str, dict[str, tuple[Callable, CommandInfo]]]:
        """Discover devices and their commands in the Tango database; registers each device (``add_device``).

        Returns tool prefix (the class name, or <Class>_<member> when several devices share a class)
        -> command name -> (func, cmd_info).
        """
        opened = self._open_devices()
        members: dict[str, list[str]] = {}
        families: dict[str, list[str]] = {}
        for name, _dev, dev_class in opened:
            members.setdefault(dev_class, []).append(name.split("/")[-1])
            families.setdefault(dev_class, []).append(name.split("/")[1] if name.count("/") == 2 else name)
        self.devices.clear()
        self.descriptors.clear()
        self.invokers.clear()
        self._lowered.clear()
        self.discovery_warnings = []
        tools: dict[str, dict[str, tuple[Callable, CommandInfo]]] = {}
        matched: set[str] = set()  # the attribute_tools patterns that selected an attribute
        writable: list[str] = []
        for device_name, dev, dev_class in opened:
            prefix = self._tool_prefix(device_name, dev_class, members[dev_class], families[dev_class])
            try:
                commands = dev.command_list_query()
            except Exception as exc:
                if self.verbose:
                    print(f"Skipping {device_name}: failed to query commands ({exc})")
                continue
            names = [c.cmd_name for c in commands]
            hints, problem = read_hints(dev)
            if hints is not None:
                hints = with_config_args(hints, dev_class, prefix, names, self.config.argument_hints, self.discovery_warnings)
            if problem:
                held = "" if self.endpoint_role == "operator" else "; this endpoint offers only its State and Status until it is fixed and the server restarted"
                self.discovery_warnings.append(f"{prefix}: {problem}{held}")
            device = self.add_device(prefix, dev, dev_class, stem=is_stem_device(names), probe=is_probe_device(names),
                                     envelope=is_envelope_device(names), corrector=is_corrector_device(names), hints=hints or {}, hints_unreadable=hints is None,
                                     serves_hints=hints is None or serves_hints(dev))
            if device.envelope:
                device.job_kind = self._attribute(dev, "job_kind")
                device.plan_example = self._attribute(dev, "plan_example") or None
            for cmd in commands:
                command_name = cmd.cmd_name
                if not self._offers_command(prefix, dev_class, command_name, hints, getattr(cmd, "disp_level", None)):
                    continue
                try:
                    func = getattr(dev, command_name)
                except Exception as exc:
                    if self.verbose:
                        print(f"Skipping {device_name}.{command_name}: failed to resolve command ({exc})")
                    continue
                tools.setdefault(prefix, {})[command_name] = (func, cmd)
                device.in_types[command_name] = getattr(cmd, "in_type", None)
            # A device whose action_hints cannot be read offers no attribute tools either.
            found = attribute_tools(dev, dev_class, self.attribute_tools if hints is not None else [], set(names))
            matched |= found.matched
            writable += found.writable
            if found.problem:
                self.discovery_warnings.append(f"{prefix}: {found.problem}")
            for command_name, func, cmd, hint in found.tools:
                device.attribute_hints[command_name] = hint  # the Tango range; the config may only narrow it
                device.hints[command_name] = with_config_args({command_name: hint}, dev_class, prefix, [command_name], self.config.argument_hints,
                                                               self.discovery_warnings)[command_name]
                if self._offers_command(prefix, dev_class, command_name, device.hints):
                    tools.setdefault(prefix, {})[command_name] = (func, cmd)
                    device.in_types[command_name] = cmd.in_type
        self.discovery_warnings += unmatched_warnings(self.attribute_tools, matched, writable)
        return tools

    def _open_devices(self) -> list[tuple[str, DeviceProxy, str]]:
        """Each device this endpoint may serve, as (name, proxy, class)."""
        opened: list[tuple[str, DeviceProxy, str]] = []
        for device_name in self._list_all_devices():
            if self._is_admin_device(device_name):
                continue
            try:
                dev = DeviceProxy(device_name)
                dev.set_timeout_millis(self.command_timeout_millis)
                dev_class = dev.info().dev_class
            except Exception as exc:
                if self.verbose:
                    print(f"Skipping {device_name}: failed to open proxy ({exc})")
                continue
            if not self._is_blocked_class(dev_class):
                opened.append((device_name, dev, dev_class))
                self._warn_if_fault(device_name, dev)
        return opened

    @staticmethod
    def _tool_prefix(device_name: str, dev_class: str, members: list[str], families: list[str]) -> str:
        """The start of a device's tool names, which is its class name.

        When several devices share a class each gets <Class>_<suffix>, so neither hides the other.
        The suffix is the member ("lab/mapper/2" gives 2). If that is
        not unique it is the family ("asyncroscopy/grid2/default" gives grid2), and failing that the whole name.
        """
        if len(members) < 2:
            return dev_class
        parts = device_name.split("/")
        member, family = parts[-1], (parts[1] if len(parts) == 3 else device_name)
        suffix = member if members.count(member) == 1 else family if families.count(family) == 1 else "_".join(parts)
        return f"{dev_class}_{suffix}".replace("/", "_").replace("-", "_")

    def _offers_command(self, prefix: str, dev_class: str, command_name: str, hints: dict | None, disp_level: Any = None) -> bool:
        """Whether this endpoint's role and its allow list let it serve the command. The operator endpoint never serves
        a hard-blocked command (``policy.hard_blocked``); the agent endpoint lists Disconnect and refuses it.

        ``hints``: the device's action_hints, None when they could not be read; then only the operator endpoint
        serves more than State and Status. ``disp_level``: the command's Tango display level; EXPERT is
        operator only (``asyncroscopy.utils.commands.command(operator_only=True)`` sets it), whatever the hints say.
        """
        if self.endpoint_role != "operator":
            if hints is None:
                return command_name in TANGO_READS
            if disp_level == DispLevel.EXPERT:
                return False
            if hints.get(command_name, {}).get("operator_only") is True or operator_only(dev_class, command_name):
                return False
            if hints.get(command_name, {}).get("unsupported") is True:  # the device always refuses it
                return False
        if self.endpoint_role == "monitor":
            name = tool_name(prefix, command_name).lower()
            marked_high = any(level == "high" and fnmatchcase(name, pattern.lower()) for pattern, level in self.config.risk_overrides.items())
            if marked_high or not (is_read_only(dev_class, command_name, self.config.risk_overrides) or command_name in ("job_status", "results")):
                return False
        if self.endpoint_role != "agent" and self.never_runs(dev_class, command_name):
            return False
        allowed = self.include_only_functions
        return not allowed or names_command({"*": allowed}, dev_class, command_name)

    @staticmethod
    def _attribute(dev: DeviceProxy, name: str) -> str | None:
        try:
            return str(getattr(dev, name))
        except Exception:  # an older job device without it
            return None

    def _warn_if_fault(self, device_name: str, dev: DeviceProxy) -> None:
        """A device in FAULT (an instrument file that does not load) offers only what it could set up, often just the
        job envelope: say so, rather than serve its few tools as if the instrument were there."""
        try:
            state, status = str(dev.state()), str(dev.status())
        except Exception:
            return
        if state == "FAULT":
            print(f"[safety] {device_name} is in FAULT ({status.strip()[:300]}); its tools are registered but it cannot run them. Fix it and restart this server", flush=True)

    @staticmethod
    def _tango_type_to_python(cmd_type: CmdArgType) -> Any:
        if cmd_type == CmdArgType.DevVoid:
            return type(None)
        if cmd_type == CmdArgType.DevEncoded:
            return dict
        if is_scalar_type(cmd_type):
            if is_bool_type(cmd_type):
                return bool
            if is_float_type(cmd_type):
                return float
            if is_int_type(cmd_type):
                return int
            if is_str_type(cmd_type):
                return str
            candidates = [py_type for py_type, tango_type in TO_TANGO_TYPE.items() if tango_type == cmd_type and isinstance(py_type, type)]
            if not candidates:
                return Any
            return next((t for t in candidates if t.__module__ == "builtins"), candidates[0])
        if is_array_type(cmd_type):
            if is_bool_type(cmd_type, inc_array=True):
                return list[bool]
            if is_float_type(cmd_type, inc_array=True):
                return list[float]
            if is_int_type(cmd_type, inc_array=True):
                return list[int]
            if is_str_type(cmd_type, inc_array=True):
                return list[str]
            return list
        return Any

    @staticmethod
    def _normalize_command_result(out_type: CmdArgType, result: Any) -> Any:
        """Convert Tango command output into JSON-safe data for MCP transport."""
        result = numpy_to_python(result)  # numpy types, nested too, as plain Python
        if out_type != CmdArgType.DevEncoded or not isinstance(result, tuple) or len(result) != 2:
            return result
        metadata_raw, payload_raw = result
        metadata_str = metadata_raw.decode("utf-8", errors="replace") if isinstance(metadata_raw, bytes) else str(metadata_raw)
        try:
            metadata = json.loads(metadata_str)
        except (json.JSONDecodeError, TypeError):
            metadata = metadata_str
        if isinstance(payload_raw, memoryview):
            payload_bytes = payload_raw.tobytes()
        elif isinstance(payload_raw, (bytes, bytearray)):
            payload_bytes = bytes(payload_raw)
        else:
            payload_bytes = str(payload_raw).encode("utf-8")
        return {"encoding": "base64", "metadata": metadata, "payload": base64.b64encode(payload_bytes).decode("ascii")}

    def _for_caller(self, out_type: CmdArgType, reply: Any) -> Any:
        """A DevEncoded reply as this endpoint sends it. On the agent and monitor endpoints a payload over
        ENCODED_REPLY_LIMIT_BYTES is left out, and the reply says to read the data by its key instead."""
        if self.endpoint_role == "operator" or out_type != CmdArgType.DevEncoded or not isinstance(reply, dict) or "payload" not in reply:
            return reply
        size = len(reply["payload"]) * 3 // 4 - reply["payload"][-2:].count("=")  # bytes in the base64 text
        if size <= ENCODED_REPLY_LIMIT_BYTES:
            return reply
        return {"metadata": reply["metadata"], "payload_bytes": size,
                "note": f"payload of {size} bytes not sent; read the data with view_data and the key its acquisition returned"}

    def _describe(self, prefix: str, dev_class: str, command_name: str, in_type: Any) -> ToolDescriptor:
        """Decide what one device command is, once, and keep it in ``descriptors``."""
        device = self.devices.get(prefix) or self.add_device(prefix, None, dev_class)
        device.in_types.setdefault(command_name, in_type)
        descriptor = describe_command(device, command_name, overrides=self.config.risk_overrides, routine=self.config.auto_routine,
                                      warnings=self.discovery_warnings)
        if descriptor.risk == "low" and descriptor.risk_source == "override" and rule_risk(device, command_name) == "high":
            self._lowered.add(descriptor.name)
        self.descriptors[descriptor.name] = descriptor
        return descriptor

    def _create_wrapper(self, func: Callable, cmd_info: CommandInfo, command_name: str, dev_class: str, tool_prefix: str | None = None) -> Callable:
        """A tool function, with a proper signature and description, for one Tango command.

        Args:
            func: The raw Tango device command method.
            cmd_info: The CommandInfo object from Tango.
            command_name: The name of the command.
            dev_class: The Tango device class name.
            tool_prefix: Tool-name prefix; defaults to the class name.
        """
        prefix = tool_prefix or dev_class
        in_type, in_desc, out_type = cmd_info.in_type, cmd_info.in_type_desc, cmd_info.out_type
        # Fill in missing command docs from the local source so a model is not left with only a name. Only for a device
        # that runs this repository's code (it serves action_hints): an older server with the same class name behaves
        # otherwise, so it keeps its own Tango doc or none.
        device = self.devices.get(prefix)
        local_summary, local_in = local_docs.describe(dev_class, command_name) if device is not None and device.serves_hints else ("", "")
        if local_in and in_type != CmdArgType.DevVoid and not (in_desc and not _placeholder_doc(in_desc) and _without_param_name(in_desc)):
            named = re.search(r"(?::param|@param)\s+(\w+):", in_desc or "")
            # Keep the argument name the device gave and only fill in the description.
            in_desc = (f":param {named.group(1)}: " if named else "") + _without_param_name(local_in)
        py_type = self._tango_type_to_python(in_type)
        descriptor = self._describe(prefix, dev_class, command_name, in_type)
        unique_name = descriptor.name
        chain = [i for i in self.interceptors if i.applies(descriptor)]
        self.invokers[unique_name] = lambda *args: self._normalize_command_result(out_type, func(*args))

        def _run(arguments: dict, *call_args: Any) -> Any:
            call = Call(tool=descriptor, arguments=arguments, call_args=call_args, caller=self.caller(), run=self.run_id() or None,
                        scope=self.client_scope())
            return run_call(call, chain, lambda args: self._for_caller(out_type, self._normalize_command_result(out_type, func(*args))))

        py_return_type = self._tango_type_to_python(out_type)
        doc = self._tool_doc(prefix, command_name, cmd_info, local_summary)

        # The name of the parameter comes from the param line of the description. Without one it is arg.
        param_name = command_param_name(in_desc)
        if in_desc and not _placeholder_doc(in_desc):
            clean_desc = _without_param_name(in_desc.replace("\n", " "))
            arg_type = Annotated[py_type, Field(description=clean_desc)]
        else:
            clean_desc = ""
            arg_type = py_type
        # A string parameter documented as JSON also accepts the object itself. Models pass
        # an object with a job_id field far more reliably than a JSON string of it.
        json_string = py_type is str and clean_desc.upper().startswith("JSON")
        if json_string:
            arg_type = Annotated[str | dict[str, Any] | list[Any], Field(description=clean_desc)]

        wrapper, params = self._wrapper_and_params(_run, in_type, py_type, param_name, arg_type, clean_desc if json_string else None)

        # Annotations without VAR_KEYWORD parameters, so Pydantic allows dynamic extra fields.
        wrapper.__annotations__ = {p.name: p.annotation for p in params if p.kind != inspect.Parameter.VAR_KEYWORD}
        wrapper.__annotations__["return"] = py_return_type
        wrapper.__signature__ = inspect.Signature(parameters=params, return_annotation=py_return_type)
        wrapper.__doc__ = doc
        wrapper.__name__ = unique_name
        wrapper.__qualname__ = unique_name
        return wrapper

    @staticmethod
    def _wrapper_and_params(_run: Callable, in_type: CmdArgType, py_type: Any, param_name: str, arg_type: Any,
                            json_desc: str | None) -> tuple[Callable, list[inspect.Parameter]]:
        """The function a tool call lands in and its parameters. ``json_desc`` is the description of a string
        parameter documented as JSON, or None for any other parameter."""
        if in_type == CmdArgType.DevVoid:
            def wrapper():
                return _run({})

            params = []
        elif py_type is dict:
            # A command that takes a dictionary accepts any keyword arguments.
            def wrapper(**kwargs):
                arg_input = kwargs["arg"] if "arg" in kwargs and len(kwargs) == 1 and isinstance(kwargs["arg"], dict) else kwargs
                return _run({"arg": arg_input}, arg_input)

            params = [inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD)]
        elif json_desc is not None:
            # A command that takes a JSON object accepts the object, its JSON text, or its fields given directly.
            # The field names come from the example in the description because FastMCP does not allow **kwargs.
            fields = [f for f in dict.fromkeys(re.findall(r'"(\w+)"\s*:', json_desc)) if f != param_name]

            def wrapper(*args, **kwargs):
                arg = args[0] if args else kwargs.get(param_name)
                if arg is None:
                    arg = {k: v for k, v in kwargs.items() if k in fields and v is not None}
                if isinstance(arg, str):
                    try:
                        arg = json.loads(arg)
                    except json.JSONDecodeError:
                        pass  # the device reports text that is not JSON
                if isinstance(arg, (dict, list)):
                    # Every form of one call becomes the same text, so the trace records one form.
                    arg = json.dumps(arg, sort_keys=True, separators=(",", ":"))
                return _run({param_name: numpy_to_python(arg)}, arg)

            # One description: arg_type carries it too, and nesting it would print it twice.
            params = [inspect.Parameter(param_name, inspect.Parameter.KEYWORD_ONLY, annotation=Annotated[str | dict[str, Any] | list[Any] | None, Field(description=json_desc)], default=None)]
            params += [inspect.Parameter(f, inspect.Parameter.KEYWORD_ONLY, annotation=Annotated[Any, Field(description=f"Same as {param_name}.{f}.")], default=None) for f in fields]
        else:
            def wrapper(*args, **kwargs):
                arg = args[0] if args else kwargs.get(param_name)
                return _run({param_name: numpy_to_python(arg)}, arg)

            params = [inspect.Parameter(param_name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=arg_type)]
        return wrapper, params

    def _tool_doc(self, prefix: str, command_name: str, cmd_info: CommandInfo, local_summary: str) -> str:
        """The description a model reads for one command: what it does. The Tango class, command and types are left
        out (they tell a model nothing, and the argument's own description says what it takes)."""
        device = self.devices[prefix]
        lines = []
        configured = self.descriptions.get(f"{device.dev_class}.{command_name}".lower()) or self.descriptions.get(tool_name(prefix, command_name).lower())
        configured = configured and configured.replace("{command_timeout_s}", f"{self.command_timeout_s:g}")
        if cmd_info.out_type_desc and not _placeholder_doc(cmd_info.out_type_desc):
            lines.append(cmd_info.out_type_desc)
            if configured and isinstance(cmd_info, AttributeCommand):  # the bridge, not the device, wrote that line
                lines.append(configured)
        elif configured:
            lines.append(configured)
        elif local_summary:
            lines.append(local_summary)
        if device.envelope and device.job_kind and command_name.lower() in ENVELOPE_VERBS:
            lines.insert(0, f"{prefix} job: {device.job_kind}.")
        if device.envelope and command_name == "reserve" and device.plan_example:
            lines.insert(1, f'Example request: {{"plan": {device.plan_example}}}')
        return "\n".join(lines) or command_name.replace("_", " ")

    def _warn_about_risks(self) -> None:
        """Print what an instrument author most likely got wrong in the risk settings: an override that matches no
        command."""
        found = []
        devices = [t for t in self.descriptors.values() if not t.native]
        example = next((t.name for t in devices if not t.name.endswith(("_State", "_Status"))), "Class_command")
        for pattern in self.config.risk_overrides:
            p = pattern.lower()
            # A command only for the operator is real but not on this endpoint. It is either declared so or an admin command of Tango.
            hidden = any(fnmatchcase(f"{d.dev_class}.{c}".lower(), p) or fnmatchcase(tool_name(d.prefix, c).lower(), p)
                         for d in self.devices.values() for c, h in d.hints.items() if h.get("operator_only") is True)
            hidden = hidden or ("." in pattern and operator_only(*pattern.split(".", 1)))
            if not hidden and not any(fnmatchcase(t.name.lower(), p) or fnmatchcase(f"{t.dev_class}.{t.command}".lower(), p) for t in devices):
                found.append(f"risk override {pattern!r} matches no command; write it as Class.command or a tool name such as {example}")
        found += self._unheld_warnings(devices)
        tools = {f"{t.dev_class}.{t.command}".lower() for t in devices} | {t.name.lower() for t in devices}
        found += [f"description for {key!r} matches no tool; write it as Class.command or a tool name such as {example}"
                  for key in self.descriptions if key not in tools]
        unchecked = self.acquisition_time_check.unchecked()
        if unchecked:
            found.append(f"acquisition time not checked for {', '.join(unchecked)}: no acquisition_time estimate in the stack's "
                         "preconditions names them, so the bridge may stop waiting while one still acquires")
        self.risk_warnings = found
        for line in found + self.discovery_warnings:
            print(f"[safety] {line}")

    def _unheld_warnings(self, devices: list[ToolDescriptor]) -> list[str]:
        """On the agent endpoint, a class mcp.needs_approval names whose other high-risk commands still run at once: a
        list by name misses the commands a device gains later (@high holds them all)."""
        if self.endpoint_role != "agent":
            return []
        rules = self.config.needs_approval
        found = []
        for dev_class in sorted(c for c in rules if c != "*" and not c.startswith("@")):
            unheld = sorted(t.command for t in devices if t.dev_class == dev_class and t.held_risk == "high" and t.acts and t.command
                            and not names_command(rules, dev_class, t.command, t.acts, t.held_risk) and not self.never_runs(dev_class, t.command))
            if unheld:
                found.append(f"needs_approval holds some {dev_class} commands but not its high-risk {', '.join(unheld)}; "
                             f"list them too, or write {dev_class}: [\"@high\"]")
        return found

    def _report_fallbacks(self) -> None:
        """Record which commands declare no risk, so the name rules decided it (endpoint_info and tests read it)."""
        fallbacks: dict[str, list[str]] = {}
        for t in self.descriptors.values():
            if t.risk_source == "rule":
                fallbacks.setdefault(t.device or "", []).append(t.command or "")
        self.risk_fallbacks = {prefix: sorted(commands) for prefix, commands in sorted(fallbacks.items())}

    def _natives(self) -> list[tuple[Any, Callable, ToolDescriptor]]:
        """(component, tool, descriptor) for each native tool this endpoint offers, in registration order. The monitor
        endpoint offers none that acts, whatever component offers it."""
        from asyncroscopy.mcp.agent_tools import CALL_TOOL

        found: list[tuple[Any, Callable, ToolDescriptor]] = []
        for component in self.components:
            for t in component.natives() + ([self.list_devices] if component is self.data else []):
                name = getattr(t, "__name__", getattr(t, "name", ""))
                found.append((component, t, describe_native(name, operator_only=name in getattr(component, "operator_only_natives", ()))))
        # call_tool acts when a tool it can reach acts (the device tools and the other natives, less those hidden from it).
        hidden = self.discovery.hidden_from_models()
        reached = [t for t in self.descriptors.values() if t.name not in hidden] + [d for _c, _t, d in found if d.name not in hidden]
        found = [(c, t, replace(d, acts=any(r.acts for r in reached)) if d.name == CALL_TOOL else d) for c, t, d in found]
        return [(c, t, d) for c, t, d in found if self.endpoint_role != "monitor" or not d.acts]

    def setup(self, print_summary: bool = True) -> None:
        """Discover the devices, decide what each command is, and add every tool to the MCP instance."""
        raw_tools = self._find_tools()
        self.tools = {
            prefix: {command: self._create_wrapper(func, cmd_info, command, self.devices[prefix].dev_class, tool_prefix=prefix)
                     for command, (func, cmd_info) in raw_tools[prefix].items()}
            for prefix in raw_tools
        }
        if print_summary and self.verbose:
            print("Discovered tools by Tango class:")
            for prefix in sorted(raw_tools):
                print(f"- {prefix}: {len(raw_tools[prefix])}")
                for command_name in sorted(raw_tools[prefix]):
                    print(f"    - {command_name}")
        if self.trace is not None and "simulated" not in self.trace.defaults and self.devices:
            self.trace.defaults["simulated"] = self.stack_simulated()
        natives = self._natives()
        self.native_names = {d.name for _c, _t, d in natives}
        for component, native_tool, descriptor in natives:
            name = descriptor.name
            description = getattr(component, "description_of", lambda _n: None)(name)
            self.descriptors[name] = descriptor
            added = self.mcp.add_tool(Tool.from_function(native_tool, description=description, annotations=_annotations(self.descriptors[name].acts)))
            if isinstance(added, Tool):
                self.registered[added.name] = added
            if self.verbose:
                print(f"Registered native tool: {name}")
        num_device_tools = 0
        self.limits = Limits(self)
        for prefix, commands in self.tools.items():
            for command_name, wrapped in commands.items():
                try:
                    descriptor = self.descriptors[wrapped.__name__]
                    tool_obj = Tool.from_function(wrapped, annotations=_annotations(descriptor.acts))
                    tool_obj = self.limits.add(tool_obj, prefix, command_name)
                    self.mcp.add_tool(tool_obj)
                    self.registered[tool_obj.name] = tool_obj
                    num_device_tools += 1
                except Exception as e:
                    if self.verbose:
                        print(f"Failed to wrap {prefix}.{command_name}: {e}")
                        traceback.print_exc()
        self.mcp.add_middleware(self.limits)
        self._warn_about_risks()
        self._report_fallbacks()
        self.permissions.publish()
        self.capabilities.publish()
        # Printed unconditionally, so the count shows even in quiet mode; the startup GUI reads it (run_mcp.STATUS_PATTERNS).
        # The operator endpoint words it differently: it usually starts beside an agent endpoint in the same
        # terminal, and the startup window's tool count is what the agent endpoint offers.
        ready = "MCP operator endpoint ready" if self.endpoint_role == "operator" else "MCP ready"
        print(f"{ready}: {len(natives) + num_device_tools} tool(s) registered", flush=True)
        if print_summary and self.verbose:
            print(f"\nRegistered {len(natives)} native tool(s)\nRegistered {num_device_tools} Tango device command tool(s)\nTotal: {len(natives) + num_device_tools} tools")
            print("\nAll MCP tools available:")
            for prefix in sorted(self.tools):
                for command_name in sorted(self.tools[prefix]):
                    wrapped = self.tools[prefix][command_name]
                    print(f"  - {prefix}.{command_name}{inspect.signature(wrapped)}")
                    for line in (wrapped.__doc__ or "").split("\n"):
                        if line.strip():
                            print(line.strip())
                    print("")
                print("")

    def start(self, transport: Transport | None = None, allowed_hosts: list[str] | None = None, **kwargs: Any) -> None:
        """Synchronize with the Tango database and serve the MCP protocol ("stdio", "http", "sse" or "streamable-http").

        Over HTTP only requests whose Host and Origin are the bind host, this computer or ``allowed_hosts`` reach it
        (``asyncroscopy.mcp.host_guard``)."""
        self.setup()
        if transport not in (None, "stdio"):
            kwargs["middleware"] = [*kwargs.get("middleware", []), *host_guard.middleware(kwargs.get("host", ""), allowed_hosts or [])]
        self.mcp.run(transport=transport, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tango-host", required=True)
    parser.add_argument("--tango-port", type=int, required=True)
    parser.add_argument("--transport", required=True)
    parser.add_argument("--http-host", required=True)
    parser.add_argument("--http-port", type=int, required=True)
    parser.add_argument("--blocked-classes-json", required=True)
    parser.add_argument("--needs-approval-json", default="{}", help='{"Class" or "*": [command, ...]}: what the agent endpoint holds for a person by default.')
    parser.add_argument("--permissions-file", default="", help="People's permission settings, shared by the stack's endpoints; empty: $ASYNCROSCOPY_PERMISSIONS_FILE, else outputs/permissions/permissions.json.")
    parser.add_argument("--approval-ttl-s", type=float, default=default_approval_ttl_s, help="How long a held call waits for a person.")
    parser.add_argument("--include-only-functions-json", default="[]")
    parser.add_argument("--descriptions-json", default="{}", help='{"Class.command": text}: descriptions for commands their device does not describe.')
    parser.add_argument("--attribute-tools-json", default="[]", help='["Class.attribute" glob, ...]: writable attributes offered as set_ and get_ tools.')
    parser.add_argument("--data-device-address", required=True)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--tool-log", default="", help="JSONL file for per-call tool logging; off when empty.")
    parser.add_argument("--endpoint-role", default="agent", choices=ENDPOINT_ROLES)
    parser.add_argument("--approvals-device-address", default="", help=argparse.SUPPRESS)  # ignored and kept so old launch lines still parse
    parser.add_argument("--risk-json", default="{}", help='{"Class.command" glob: "low"|"high"} overrides.')
    parser.add_argument("--auto-routine-json", default="", help='{"stem": [command globs], "tools": [tool globs]}: what auto mode runs; empty: the packaged profile.')
    parser.add_argument("--agent-profile", default="", help="Agent profile YAML whose tool selection endpoint_info reports; empty: the default.")
    parser.add_argument("--trace", default="", help="Instrument Trace JSONL file; off when empty.")
    parser.add_argument("--clock-device", default="", help="Instrument whose clock_s stamps trace events; empty: this computer's time.")
    parser.add_argument("--trace-follow-json", default="[]", help="Trace files, directories or globs trace_since reads (operator); default: the --trace file's directory.")
    parser.add_argument("--data-views-json", default="[]", help="Modules to import first; each registers data kinds with asyncroscopy.data.views.")
    parser.add_argument("--urls-json", default="{}", help='{"operator", "agent_server", "workflow_operator", "tiled", "analysis": URL}: the endpoints endpoint_info reports.')
    parser.add_argument("--job-limits-json", default="{}", help='{"max_duration_s": ..., "max_dose_e_per_a2": ...}: run_job refuses plans over these.')
    parser.add_argument("--argument-hints-json", default="{}", help='{"Class.command" glob: {"args": [...]}}: args for commands whose device declares none.')
    parser.add_argument("--beam-path-json", default="", help='{"state_command", "blocked_when"}: what blocks an acquisition; empty: the defaults.')
    parser.add_argument("--never-json", default="{}", help='{"Class" or "*": [command, ...]}: commands no endpoint runs.')
    parser.add_argument("--acquisition-time-json", default="", help='{"limit_s", "estimates"}: acquisitions estimated over the limit are refused; empty: none.')
    parser.add_argument("--instrument-notes", default="", help="This stack's instrument notes file for notes_for; empty: the notes seeded for this stack.")
    parser.add_argument("--command-timeout-s", type=float, default=None, help="How long one device command may take; default: COMMAND_TIMEOUT_MILLIS.")
    parser.add_argument("--allow-remote-bind", action="store_true", help="Bind 0.0.0.0 even when the stack is not simulated; otherwise such a stack binds 127.0.0.1.")
    parser.add_argument("--auth-json", default="", help="The MCP config's auth section (bearer-token verification); empty: none.")
    parser.add_argument("--allowed-hosts-json", default="[]", help="Hosts besides the bind host and this computer that requests may name in Host or Origin.")
    return parser.parse_args(argv)


def check_port_free(host: str, port: int) -> str | None:
    """An error string if (host, port) cannot be bound, else None: a previous MCP server may still hold the port."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((host, port))
    except OSError as exc:
        return str(exc)
    finally:
        probe.close()
    return None


def _never_entries(raw: dict | None) -> dict[str, list[str]]:
    """mcp.never checked: names and globs by class or "*" only. A selector (@high) or a device-kind key needs what
    discovery decides, and the operator endpoint must know before that which commands it does not serve."""
    checked = check_command_entries(raw or {}, "never")
    selectors = sorted({e for entries in checked.values() for e in entries if e.startswith("@")} | {k for k in checked if k.startswith("@")})
    if selectors:
        raise ValueError(f"never takes command names and Class.command globs by class, not {', '.join(selectors)}")
    return checked


def _annotations(acts: bool) -> ToolAnnotations:
    return ToolAnnotations(read_only_hint=not acts, destructive_hint=acts)


def _says_simulated(proxy: Any) -> bool:
    """Whether a device's ``simulated`` property is true; unset or unreadable is False (real hardware)."""
    if proxy is None:
        return False
    try:
        values = proxy.get_property(["simulated"]).get("simulated") or []
    except Exception:
        return False
    return bool(values) and str(values[0]).strip().lower() == "true"


def stack_simulated(tango_host: str, tango_port: int, _unused: str | None = None) -> bool:
    """Whether the stack drives a simulator: every device in the database holds ``simulated`` true (run_servers'
    top-level ``simulated:``). One device without it, or saying false, or a database that cannot be read, counts as
    real hardware: this decides whether an endpoint may bind beyond this computer without tokens."""
    try:
        database = Database(tango_host, tango_port)
        names = [n for n in database.get_device_exported("*") if not n.lower().startswith(("dserver/", "sys/"))]
        if not names:
            return False
        for name in names:
            values = database.get_device_property(name, ["simulated"]).get("simulated") or []
            if not (values and str(values[0]).strip().lower() == "true"):
                return False
        return True
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    auth = json.loads(args.auth_json) if args.auth_json else None
    if args.transport == "streamable-http":
        simulated = is_remote_host(args.http_host) and not args.allow_remote_bind and stack_simulated(args.tango_host, args.tango_port)
        args.http_host, note = bind_host(args.http_host, args.allow_remote_bind, simulated)
        if note:
            print(note, flush=True)
        if not auth and is_remote_host(args.http_host):  # run_mcp checks this too, but a direct start must not skip it
            refused = endpoint_auth.remote_without_auth(args.http_host, stack_simulated(args.tango_host, args.tango_port), auth)
            if refused:
                print(f"MCP ERROR: {refused}", flush=True)
                return 1
        bind_error = check_port_free(args.http_host, args.http_port)
        if bind_error:
            # "MCP ERROR:" is parsed by startup GUIs; keep the prefix stable.
            print(f"MCP ERROR: http://{args.http_host}:{args.http_port} is already in use - another MCP server is likely still running "
                  f"with a different config. Stop it or choose a different port. ({bind_error})", flush=True)
            return 1
    for module in json.loads(args.data_views_json):
        try:
            importlib.import_module(module)  # registers its data kinds for view_data and previews
        except Exception as exc:
            print(f"MCP ERROR: mcp.data_views lists {module!r}, which could not be imported: {type(exc).__name__}: {exc}", flush=True)
            return 1
    server = MCPServer(
        name=args.name, tango_host=args.tango_host, tango_port=args.tango_port,
        blocked_classes=json.loads(args.blocked_classes_json), needs_approval=json.loads(args.needs_approval_json),
        include_only_functions=json.loads(args.include_only_functions_json), data_device_address=args.data_device_address,
        verbose=not args.quiet, tool_log_path=args.tool_log or None, endpoint_role=args.endpoint_role,
        risk_overrides=json.loads(args.risk_json),
        trace_path=args.trace or None, urls=json.loads(args.urls_json), job_limits=json.loads(args.job_limits_json),
        auth=auth, clock_device=args.clock_device or None, trace_follow=json.loads(args.trace_follow_json) or None,
        auto_routine=json.loads(args.auto_routine_json) if args.auto_routine_json else None, agent_profile=args.agent_profile or None,
        permissions_file=args.permissions_file or None, approval_ttl_s=args.approval_ttl_s,
        attribute_tools=json.loads(args.attribute_tools_json), descriptions=json.loads(args.descriptions_json),
        argument_hints=json.loads(args.argument_hints_json), beam_path=json.loads(args.beam_path_json) if args.beam_path_json else None,
        command_timeout_s=args.command_timeout_s, never=json.loads(args.never_json), instrument_notes=args.instrument_notes or None,
        acquisition_time=json.loads(args.acquisition_time_json) if args.acquisition_time_json else None,
    )
    if args.transport == "streamable-http":
        print(f"Starting {args.name} at http://{args.http_host}:{args.http_port}/mcp for Tango DB {args.tango_host}:{args.tango_port}", flush=True)
        server.start(transport="streamable-http", host=args.http_host, port=args.http_port, allowed_hosts=json.loads(args.allowed_hosts_json))
    else:
        server.start(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
