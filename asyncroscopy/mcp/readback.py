"""Read-back: after a command that changes a setting, read the setting from the device and put it in the reply.

A device can report success for a value it did not apply (an old server prints "Invalid valve state" on its
console and returns). So after each acting tool with a role in ``action_roles.SETTER_ROLES``, the bridge reads the
setting back with, in order:

1. the command the device declares in its ``action_hints`` (``readback``: a command name);
2. the paired getter: a served, observing, no-argument command with the same subject (set_fov: get_fov, read_fov);
3. a state reading: a served, observing, no-argument command named get_/read_ plus a ``STATE_WORDS`` word
   (get_parameters), whose JSON object has a key with the same subject (column_valves).

The reply gains ``read_back``. The call fails when the read-back clearly contradicts the request: the value does not
match what was asked and did not change from the reading taken just before the call. Without a read command the reply
says the setting is not verified.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from asyncroscopy.data.data_reader import numpy_to_python
from asyncroscopy.mcp.action_roles import READ_VERBS, SETTER_ROLES, STATE_WORDS, subject
from asyncroscopy.mcp.interceptors import Call, Interceptor, describe_error
from asyncroscopy.safety.policy import _word_list

if TYPE_CHECKING:
    from asyncroscopy.mcp.descriptors import ToolDescriptor
    from asyncroscopy.mcp.mcp_server import MCPServer

REL_TOL = 0.01  # a number read back within 1 % of the request matches (devices round and quantize)


class ReadBack(Interceptor):
    """Reads a setting back after the command that set it (see the module docstring). Innermost: its reading before
    the call runs after every check that may refuse the call, and the trace logs the reply with the read-back."""

    order = 90

    def __init__(self, server: MCPServer) -> None:
        self.server = server

    def applies(self, tool: ToolDescriptor) -> bool:
        return not tool.native and tool.acts and tool.action_role in SETTER_ROLES

    def before_call(self, call: Call) -> Any:
        source = call.context["read_back"] = self.source(call.tool)
        if source is not None and requested(call) is not None:
            call.context["before"] = self.read(call.tool, source)
        return None

    def after_call(self, call: Call, result: Any) -> Any:
        source = call.context.get("read_back")
        if source is None:
            report = {"verified": False, "note": f"{call.tool.device} has no command that reads {' '.join(subject(call.tool.command or '')) or 'this setting'} back; "
                                                 "the device's reply alone does not show the setting was applied"}
        else:
            report = self.compare(call, source)
        if report.get("applied") is False:
            raise ToolError(json.dumps({
                "error": {"code": "setting_not_applied", "message": report["note"]},
                "state": "not_applied", "result": result, "read_back": report,
            }, default=str))
        call.reply = {"result": call.reply, "read_back": report}
        text = json.dumps({"result": result, "read_back": report}, default=str)
        return ToolResult(content=[TextContent(type="text", text=text)], structured_content=None if result is None else {"result": result})

    def source(self, tool: ToolDescriptor) -> tuple[str, list[str] | None] | None:
        """(read command, subject words to look up in its JSON object, None to take the whole reply), or None."""
        device = self.server.devices.get(tool.device or "")
        if device is None or tool.command is None:
            return None
        want = subject(tool.command)
        reads = {t.command: t for t in self.server.descriptors.values()
                 if t.device == tool.device and t.command and not t.acts and t.void and t.command != tool.command}
        declared = (device.hints.get(tool.command) or {}).get("readback")
        if isinstance(declared, str) and declared in reads:
            return declared, None
        words = {name: _word_list(name) for name in reads}
        for name, w in words.items():
            if want and w[:1] and w[0] in READ_VERBS and w[1:] == want:
                return name, None
        for name, w in words.items():
            if want and len(w) > 1 and w[0] in READ_VERBS and set(w[1:]) <= STATE_WORDS:
                return name, want
        return None

    def read(self, tool: ToolDescriptor, source: tuple[str, list[str] | None]) -> dict:
        """{"value": ...} as read, with "key" when it came from a state reading, or {"error": ...}."""
        command, want = source
        try:
            value = numpy_to_python(getattr(self.server.devices[tool.device or ""].proxy, command)())
        except Exception as exc:
            return {"error": describe_error(exc)}
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        if want is None:
            return {"value": value}
        key = find_key(value, want) if isinstance(value, dict) else None
        if key is None:
            return {"error": f"{command} has no entry for {'_'.join(want)}"}
        return {"value": value[key], "key": key}

    def compare(self, call: Call, source: tuple[str, list[str] | None]) -> dict:
        after = self.read(call.tool, source)
        report: dict[str, Any] = {"command": source[0], **after}
        if "error" in after:
            report.update(verified=False, note=f"could not read the setting back ({after['error']}); it is not verified")
            return report
        asked, before = requested(call), call.context.get("before") or {}
        if "value" in before:
            report["before"] = before["value"]
        if asked is None:
            report["verified"] = False
            return report
        agree = matches(asked, after["value"])
        report["requested"] = asked
        report["verified"] = agree is True
        where = f"{source[0]}{'.' + after['key'] if 'key' in after else ''}"
        if agree is False and "value" in before and before["value"] == after["value"]:
            report["applied"] = False
            report["note"] = (f"the device reported success, but the setting did not change: asked {asked!r}, {where} still reads "
                              f"{after['value']!r}. Check the accepted values in the tool description and try again; do not go on as if it were set")
        elif agree is False:
            report["note"] = f"{where} reads {after['value']!r}, not the {asked!r} asked; check it before going on"
        elif agree is None:
            report["note"] = f"{where} reads {after['value']!r}; it could not be compared with {asked!r}"
        return report


def requested(call: Call) -> Any:
    """The one value the call asked for, or None when it took no argument or several."""
    values = list(call.arguments.values())
    return values[0] if len(values) == 1 else None


def find_key(state: dict, want: list[str]) -> str | None:
    """The key of ``state`` that names the subject ``want``: same words, else one holding all of them."""
    keys = {str(k): _word_list(str(k)) for k in state}
    return (next((k for k, w in keys.items() if w == want), None)
            or next((k for k, w in keys.items() if w and set(want) <= set(w)), None))


def matches(asked: Any, read: Any) -> bool | None:
    """Whether a read value is what was asked: numbers within REL_TOL, lists element by element (the read may have more
    elements), text ignoring case and endings ("close" matches "Closed"). None when the two cannot be compared."""
    if isinstance(asked, bool) or isinstance(read, bool):
        return asked == read if isinstance(asked, bool) and isinstance(read, bool) else None
    if isinstance(asked, (int, float)) and isinstance(read, (int, float)):
        return math.isclose(asked, read, rel_tol=REL_TOL, abs_tol=0.0) or asked == read
    if isinstance(asked, list) and isinstance(read, list) and asked and len(read) >= len(asked):
        each = [matches(a, r) for a, r in zip(asked, read)]
        return None if None in each else all(each)
    if isinstance(asked, str) and isinstance(read, str) and asked.strip() and read.strip():
        a, r = asked.strip().casefold(), read.strip().casefold()
        return a.startswith(r) or r.startswith(a)
    return None
