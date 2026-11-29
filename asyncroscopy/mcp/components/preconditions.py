"""Checks before a device call, here in the bridge so they also cover device servers too old to check for themselves.

* ``ArgumentCheck``: a call whose arguments break the ``args`` that ``mcp.argument_hints`` gives a command (one whose
  device declares none) is refused before the device sees it. An old server that accepts only
  "open" can print "Invalid valve state" for "Open" and still report success.
* ``BeamPathCheck``: before each acquisition (an ``acquire.*`` role) the instrument's state reading
  (``mcp.beam_path.state_command``) is read; when it says the beam path is blocked (``mcp.beam_path.blocked_when``,
  for example closed column valves), the call is refused: it would save detector noise as data.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError

from asyncroscopy.mcp.descriptors import argument_problem
from asyncroscopy.mcp.interceptors import Call, Interceptor, describe_error
from asyncroscopy.routines.beam import BEAM_PATH_BLOCKS, BEAM_PATH_STATE_COMMAND, beam_path_blocked

if TYPE_CHECKING:
    from asyncroscopy.mcp.descriptors import ToolDescriptor
    from asyncroscopy.mcp.mcp_server import MCPServer


def check_beam_path(raw: Any) -> dict:
    """mcp.beam_path, checked: {"state_command": str, "blocked_when": {key: [values]}}; None gives the defaults."""
    raw = {} if raw is None else raw
    if not isinstance(raw, dict) or set(raw) - {"state_command", "blocked_when"}:
        raise ValueError(f"mcp.beam_path takes state_command and blocked_when, got {raw!r}")
    blocked = raw.get("blocked_when", BEAM_PATH_BLOCKS)
    if not isinstance(blocked, dict) or not all(isinstance(v, (list, tuple)) for v in blocked.values()):
        raise ValueError(f"mcp.beam_path.blocked_when is {{key of the state reading: [values that block]}}, got {blocked!r}")
    return {"state_command": str(raw.get("state_command") or BEAM_PATH_STATE_COMMAND), "blocked_when": {str(k): list(v) for k, v in blocked.items()}}


class ArgumentCheck(Interceptor):
    order = 4  # before a person is asked to approve a call that would be refused anyway

    def __init__(self, server: MCPServer) -> None:
        self.server = server

    def before_call(self, call: Call) -> Any:
        prefix, command = call.tool.device or "", call.tool.command or ""
        limits = getattr(self.server, "limits", None)
        device = self.server.devices.get(prefix)
        hints = (limits.hints.get(prefix) if limits is not None else None) or (device.hints if device is not None else {})
        hint = hints.get(command) or {}
        if hint.get("args_source") != "config":  # a device that declares its args checks them itself, in its own words
            return None
        problem = argument_problem(call.arguments, hint)
        if problem:
            raise ToolError(f"{call.tool.name} refused: {problem} (the MCP config's argument_hints); nothing was sent to the device")
        return None


class BeamPathCheck(Interceptor):
    order = 16  # after the turn check, before the trace records the call as made

    def __init__(self, server: MCPServer, beam_path: dict) -> None:
        self.server = server
        self.state_command = beam_path["state_command"]
        self.blocked_when = beam_path["blocked_when"]

    def applies(self, tool: ToolDescriptor) -> bool:
        return bool(self.blocked_when) and tool.action_role.startswith("acquire.")

    def readers(self, prefix: str) -> list:
        """The acquiring device when it has the state command, else every device that has it (a detector's
        acquisition depends on the column of the microscope)."""
        having = [d for d in self.server.devices.values() if d.proxy is not None and self.state_command in d.in_types]
        own = [d for d in having if d.prefix == prefix]
        return own or having

    def before_call(self, call: Call) -> Any:
        unread = []
        for device in self.readers(call.tool.device or ""):
            try:
                state = json.loads(str(getattr(device.proxy, self.state_command)()))
            except Exception as exc:
                unread.append(f"{device.prefix}: {describe_error(exc)}")
                continue
            blocked = beam_path_blocked(state, self.blocked_when) if isinstance(state, dict) else None
            if blocked:
                raise ToolError(f"{call.tool.name} refused: {blocked} ({device.prefix}_{self.state_command}); nothing acquired. "
                                "Clear the beam path, read the state again, then acquire")
        if unread:  # not judged: an unreadable state does not stop an acquisition, but the trace says it was not checked
            call.trace["beam_path_unchecked"] = "; ".join(unread)[:300]
        return None


def register(server: MCPServer, beam_path: dict) -> None:
    """Both checks; the beam path one not on the operator endpoint, where a person may take a dark frame on purpose."""
    server.add_interceptor(ArgumentCheck(server))
    if server.endpoint_role != "operator":
        server.add_interceptor(BeamPathCheck(server, beam_path))
