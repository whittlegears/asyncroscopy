"""Checks before a device call, here in the bridge so they also cover device servers too old to check for themselves.

* ``ArgumentCheck``: a call whose arguments break the ``args`` that the MCP config's ``argument_hints`` give a command
  (one whose device declares none) is refused before the device sees it. An old server that accepts only
  "open" can print "Invalid valve state" for "Open" and still report success. On the agent endpoint the permissions
  gate asks it first, so a person is never asked to approve a call that is then refused.
* ``BeamPathCheck``: before each acquisition (an ``acquire.*`` role) the state reading (``beam_path.state_command``)
  of the acquiring device, and of the devices ``beam_path.state_from`` relates it to, is read. When a rule of
  ``beam_path.blocked_when`` matches, the call is refused: it would save detector noise as data. A reading that
  cannot be judged (unreadable, not a JSON object, or no related device) does not stop the acquisition; the reply
  and the trace say so.

Both run on every endpoint role. An endpoint that must acquire with a blocked path (a dark frame on purpose) gets
its own preconditions with ``blocked_when: {}``.
"""

from __future__ import annotations

import json
import time
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from asyncroscopy.mcp.descriptors import argument_problem
from asyncroscopy.mcp.interceptors import Call, Interceptor, describe_error
from asyncroscopy.routines.beam import BEAM_PATH_BLOCKS, BEAM_PATH_STATE_COMMAND, beam_path_blocked, beam_path_rules

if TYPE_CHECKING:
    from asyncroscopy.mcp.descriptors import ToolDescriptor
    from asyncroscopy.mcp.mcp_server import MCPServer


def check_beam_path(raw: Any) -> dict:
    """The config's beam_path, checked: {"state_command": str, "state_from": {glob or @kind: class glob},
    "blocked_when": {key: {"values" or "open_when", "reason", "remedy", "tools"}}}; None gives the defaults."""
    raw = {} if raw is None else raw
    if not isinstance(raw, dict) or set(raw) - {"state_command", "state_from", "blocked_when"}:
        raise ValueError(f"beam_path takes state_command, state_from and blocked_when, got {raw!r}")
    state_from = raw.get("state_from") or {}
    if not isinstance(state_from, dict) or not all(isinstance(v, str) for v in state_from.values()):
        raise ValueError(f"beam_path.state_from is {{acquiring Class.command or tool glob: class glob of the device to read}}, got {state_from!r}")
    return {"state_command": str(raw.get("state_command") or BEAM_PATH_STATE_COMMAND), "state_from": {str(k): v for k, v in state_from.items()},
            "blocked_when": beam_path_rules(raw.get("blocked_when", BEAM_PATH_BLOCKS))}


def _matches(server: MCPServer, tool: ToolDescriptor, patterns) -> bool:
    """Whether a "Class.command" or tool-name glob of ``patterns`` names the tool, or a device-kind selector
    ("@corrector", "@stem", ...: ``DeviceInfo.kinds``) names its device, whatever its class is called."""
    keys = [tool.name.lower(), f"{tool.dev_class}.{tool.command}".lower()]
    device = server.devices.get(tool.device or "")
    kinds = device.kinds() if device is not None else set()
    return any(str(p)[1:].lower() in kinds if str(p).startswith("@") else fnmatchcase(k, str(p).lower()) for p in patterns for k in keys)


def device_groups(server: MCPServer, state_from: dict[str, str]) -> dict[str, int]:
    """{tool prefix: group} of the devices ``beam_path.state_from`` relates: a device with a tool that matches a pattern
    and a device whose class matches its class glob are one instrument (joined transitively). A device it does not
    name is not in the result."""
    group: dict[str, str] = {}

    def root(prefix: str) -> str:
        while group.setdefault(prefix, prefix) != prefix:
            prefix = group[prefix]
        return prefix

    tools = [t for t in server.descriptors.values() if not t.native and t.device]
    for pattern, class_glob in state_from.items():
        sources = {t.device for t in tools if _matches(server, t, [pattern])}
        targets = {d.prefix for d in server.devices.values() if fnmatchcase(d.dev_class.lower(), class_glob.lower())}
        for a in sources:
            for b in targets:
                group[root(a)] = root(b)
    roots = sorted({root(p) for p in list(group)})
    return {p: roots.index(root(p)) for p in list(group)}


class ArgumentCheck(Interceptor):
    order = 4  # first of the interceptors; on the agent endpoint the permissions gate also asks it before anything else

    def __init__(self, server: MCPServer) -> None:
        self.server = server

    def problem(self, tool: ToolDescriptor, arguments: dict) -> str | None:
        """The refusal text for a call outside the config's args, or None."""
        prefix, command = tool.device or "", tool.command or ""
        limits = getattr(self.server, "limits", None)
        device = self.server.devices.get(prefix)
        hints = (limits.hints.get(prefix) if limits is not None else None) or (device.hints if device is not None else {})
        hint = hints.get(command) or {}
        if hint.get("args_source") != "config":  # a device that declares its args checks them itself, in its own words
            return None
        problem = argument_problem(arguments, hint)
        return f"{tool.name} refused: {problem} (the MCP config's argument_hints); nothing was sent to the device" if problem else None

    def before_call(self, call: Call) -> Any:
        problem = self.problem(call.tool, call.arguments)
        if problem:
            raise ToolError(problem)
        return None


class BeamPathCheck(Interceptor):
    order = 16  # after the turn check, before the trace records the call as made

    def __init__(self, server: MCPServer, beam_path: dict) -> None:
        self.server = server
        self.state_command = beam_path["state_command"]
        self.state_from = beam_path["state_from"]
        self.blocked_when = beam_path["blocked_when"]
        server.beam_path_check = self

    def applies(self, tool: ToolDescriptor) -> bool:
        return bool(self.blocked_when) and tool.action_role.startswith("acquire.")

    def readers(self, tool: ToolDescriptor) -> list:
        """The acquiring device when it has the state command, and the devices state_from relates the tool to."""
        classes = [c for pattern, c in self.state_from.items() if _matches(self.server, tool, [pattern])]
        return [d for d in self.server.devices.values() if d.proxy is not None and self.state_command in d.in_types
                and (d.prefix == tool.device or any(fnmatchcase(d.dev_class.lower(), c.lower()) for c in classes))]

    def before_call(self, call: Call) -> Any:
        rules = {k: r for k, r in self.blocked_when.items() if not r["tools"] or _matches(self.server, call.tool, r["tools"])}
        if not rules:
            return None
        readers = self.readers(call.tool)
        unread, read = [], []
        if not readers:
            unread.append(f"no device with {self.state_command} is related to it (beam_path.state_from)")
        for device in readers:
            source, t0 = f"{device.prefix}_{self.state_command}", time.perf_counter()
            try:
                state = json.loads(str(getattr(device.proxy, self.state_command)()))
            except Exception as exc:
                unread.append(f"{source}: {describe_error(exc)}")
                continue
            finally:
                read.append(f"{source} {time.perf_counter() - t0:.2f} s")
            if not isinstance(state, dict):
                unread.append(f"{source} is not a JSON object")
                continue
            blocked = beam_path_blocked(state, rules)
            if blocked:
                raise ToolError(f"{call.tool.name} refused: {blocked} ({source}); nothing acquired. "
                                "Clear the beam path, read the state again, then acquire")
        if read:
            call.trace["beam_path_read"] = "; ".join(read)
        if unread:
            call.trace["beam_path_unchecked"] = "; ".join(unread)[:300]
        return None


class UncheckedNote(Interceptor):
    """Tells the caller, in the reply, that the beam path was not checked. Its after_call runs after the preview (10)."""

    order = 8

    def __init__(self, check: BeamPathCheck) -> None:
        self.check = check

    def applies(self, tool: ToolDescriptor) -> bool:
        return self.check.applies(tool)

    def after_call(self, call: Call, result: Any) -> Any:
        note = call.trace.get("beam_path_unchecked")
        if not note:
            return result
        text = TextContent(type="text", text=f"beam path not checked before this acquisition: {note}")
        if isinstance(result, ToolResult):
            result.content.append(text)
            return result
        if isinstance(result, str):
            return ToolResult(content=[TextContent(type="text", text=result), text], structured_content={"result": result})
        return result


def register(server: MCPServer, beam_path: dict) -> ArgumentCheck:
    """Both checks, on every endpoint role; returns the argument check for the permissions gate."""
    arguments = ArgumentCheck(server)
    server.add_interceptor(arguments)
    beam = BeamPathCheck(server, beam_path)
    server.add_interceptor(beam)
    server.add_interceptor(UncheckedNote(beam))
    return arguments
