"""Read-back: after a command that changes a setting, read the setting from the device and put it in the reply.

A device can report success for a value it did not apply (an old server prints "Invalid valve state" on its
console and returns). So after each acting tool with one argument and a role in ``action_roles.SETTER_ROLES``, the
bridge reads the setting back with, in order:

1. what the device declares in the command's ``action_hints`` ``readback``: a command name, or
   {"command", "key" (an entry of its JSON object), "values" ({asked: as read}), "explain" ({read: why the device
   may stay there}), "settle_s"}; for an older device the MCP config's argument_hints give it (``with_config_args``).
   This compares any command, whatever its first word;
2. for a command that sets its subject to its argument (first word in ``action_roles.SET_VERBS``; not aim_image_shift,
   whose argument is a stage position), the paired getter: a served, observing, no-argument command with the same
   subject (set_fov: get_fov, read_fov);
3. a state reading: a served, observing, no-argument command named get_/read_ plus a ``STATE_WORDS`` word
   (get_parameters), whose JSON object has a key with exactly the same subject (column_valves).

The reply gains ``read_back``. The call fails only when a declared read-back (1) or a state reading (3) clearly
contradicts the request: the value does not match what was asked and is still the value read before the call, also
after ``settle_s``. A paired getter (2) may not show the setting in every mode (an old server's
get_diffraction_shift reads [0, 0] outside the Diffraction optical mode), and it may measure a quantity rather than
read the setting (get_screen_current), so a mismatch there is a note, not a failure. A command with no argument, or
one with a role in ``action_roles.UNCOMPARED_ROLES``, is not compared; its reply says it is not verified.
"""

from __future__ import annotations

import json
import math
import time
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from asyncroscopy.data.data_reader import numpy_to_python
from asyncroscopy.core.names import tool_name
from asyncroscopy.mcp.action_roles import READ_VERBS, SET_VERBS, SETTER_ROLES, STATE_WORDS, UNCOMPARED_ROLES, subject
from asyncroscopy.mcp.interceptors import Call, Interceptor, describe_error
from asyncroscopy.safety.policy import _word_list

if TYPE_CHECKING:
    from asyncroscopy.mcp.descriptors import ToolDescriptor
    from asyncroscopy.mcp.mcp_server import MCPServer

REL_TOL = 0.01  # a number read back within 1 % of the request matches (devices round and quantize)
SETTLE_S = 0.5  # wait before the second reading that confirms a failure; a command's readback settle_s overrides it
_ENDINGS = ("ing", "ed", "es", "s", "e")  # "close", "closed" and "closes" are one word


class ReadBack(Interceptor):
    """Reads a setting back after the command that set it (see the module docstring). Innermost: its reading before
    the call runs after every check that may refuse the call, and the trace logs the reply with the read-back."""

    order = 90

    def __init__(self, server: MCPServer) -> None:
        self.server = server

    def applies(self, tool: ToolDescriptor) -> bool:
        return not tool.native and tool.acts and ((tool.action_role in SETTER_ROLES and not tool.void) or tool.action_role in UNCOMPARED_ROLES)

    def before_call(self, call: Call) -> Any:
        compared = call.tool.action_role in SETTER_ROLES and requested(call) is not None
        source = call.context["read_back"] = self.source(call.tool) if compared else None
        if source is not None:
            call.context["before"] = self.read(call, source)
        return None

    def after_call(self, call: Call, result: Any) -> Any:
        source = call.context.get("read_back")
        if source is None:
            what = " ".join(subject(call.tool.command or "")) or "this setting"
            compared = call.tool.action_role in SETTER_ROLES and requested(call) is not None
            why = (f"{call.tool.device} has no command that reads {what} back" if compared and writes_its_argument(call.tool.command or "")
                   else f"{call.tool.command} does not set {what} to the value it is given, so the bridge does not compare them" if compared
                   else f"the bridge does not read a {call.tool.action_role} change back")
            report = {"verified": False, "note": f"{why}; the device's reply alone does not show the setting was applied"}
        else:
            report = self.compare(call, source)
        if report.get("applied") is False:
            raise ToolError(json.dumps({
                "error": {"code": "setting_not_applied", "message": report["note"]},
                "state": "not_applied", "result": result, "read_back": report,
            }, default=str))
        call.reply = {"result": call.reply, "read_back": report}
        text = json.dumps({"result": result, "read_back": report}, default=str)
        # structured_content keeps the result alone, as without read-back, so programmatic callers get the same value
        return ToolResult(content=[TextContent(type="text", text=text)], structured_content={"result": result})

    def source(self, tool: ToolDescriptor) -> dict | None:
        """{"commands": read commands to try in order, "want": subject words to look up in a JSON object (None: the
        whole reply), "strict": a mismatch may fail the call, "values", "settle_s"}, or None."""
        device = self.server.devices.get(tool.device or "")
        if device is None or tool.command is None:
            return None
        want = subject(tool.command)
        reads = {t.command: t for t in self.server.descriptors.values()
                 if t.device == tool.device and t.command and not t.acts and t.void and t.command != tool.command}
        declared = (device.hints.get(tool.command) or {}).get("readback")
        declared = {"command": declared} if isinstance(declared, str) else declared if isinstance(declared, dict) else {}
        extra = {"values": declared.get("values") or {}, "explain": declared.get("explain") or {}, "settle_s": declared.get("settle_s", SETTLE_S)}
        if declared.get("command") in reads:
            key = declared.get("key")
            return {"commands": [declared["command"]], "want": _word_list(key) if key else None, "strict": True, **extra}
        words = {name: _word_list(name) for name in reads}
        if not want or not writes_its_argument(tool.command):  # aim_image_shift's argument is not the image shift
            return None
        paired = [name for name, w in words.items() if w[:1] and w[0] in READ_VERBS and w[1:] == want]
        if paired:
            return {"commands": paired[:1], "want": None, "strict": False, **extra}
        states = [name for name, w in words.items() if len(w) > 1 and w[0] in READ_VERBS and set(w[1:]) <= STATE_WORDS]
        return {"commands": states, "want": want, "strict": True, **extra} if states else None

    def read(self, call: Call, source: dict) -> dict:
        """{"value": ..., "command": ...} as read, with "key" when it came from a state reading, or {"error": ...}.
        Each read is added to the call's trace (``read_back``), so the audit shows the device calls the result used."""
        errors = []
        for command in source["commands"]:
            t0 = time.perf_counter()
            try:
                # The tool's own device call (MCPServer.invokers), so any getter the bridge serves works, command or not.
                value = numpy_to_python(self.server.invokers[tool_name(call.tool.device or "", command)]())
            except Exception as exc:
                errors.append(describe_error(exc))
                continue
            finally:
                call.trace.setdefault("read_back", []).append({"command": command, "s": round(time.perf_counter() - t0, 4)})
            if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            if source["want"] is None:
                return {"command": command, "value": value}
            key, candidates = find_key(value, source["want"]) if isinstance(value, dict) else (None, [])
            if key is not None:
                return {"command": command, "value": value[key], "key": key}
            errors.append(f"{command} has no entry for {'_'.join(source['want'])}"
                          + (f" (it has {', '.join(candidates)}; which one is meant is not known)" if candidates else ""))
        return {"error": "; ".join(errors)}

    def compare(self, call: Call, source: dict) -> dict:
        after = self.read(call, source)
        if "error" in after:
            return {"command": source["commands"][0], **after, "verified": False,
                    "note": f"could not read the setting back ({after['error']}); it is not verified"}
        report: dict[str, Any] = dict(after)
        asked, before = requested(call), call.context.get("before") or {}
        if "value" in before:
            report["before"] = before["value"]
        agree = matches(asked, after["value"], source["values"])
        report["requested"] = asked
        report["verified"] = agree is True
        where = f"{after['command']}{'.' + after['key'] if 'key' in after else ''}"
        if agree is False and source["strict"] and unchanged(before, after):
            time.sleep(float(source["settle_s"]))
            again = self.read(call, source)
            if "value" in again and matches(asked, again["value"], source["values"]) is False and unchanged(before, again):
                report["applied"] = False
                explained = {str(k).casefold(): str(v) for k, v in (source.get("explain") or {}).items()}.get(str(after["value"]).strip().casefold())
                why = (f"{explained}. Do not send the same value again until that is cleared" if explained else
                       "The device may need another spelling or case of this value; do not send the same value again")
                report["note"] = (f"the device reported success, but {where} still reads {after['value']!r}, not the {asked!r} asked. {why}, "
                                  f"and do not go on as if it were set. If {after['value']!r} is already the state you want, no change is needed")
                return report
            report.update({k: again[k] for k in ("value", "key") if k in again})
            agree = matches(asked, report["value"], source["values"])
            report["verified"] = agree is True
        if agree is False:
            report["note"] = f"{where} reads {report['value']!r}, not the {asked!r} asked; check it before going on" + (
                "" if source["strict"] else f" ({where} may not show this setting in every mode, or may measure rather than read it)")
        elif agree is None:
            report["note"] = f"{where} reads {report['value']!r}; it could not be compared with {asked!r}, so it is not verified"
        return report


def writes_its_argument(command: str) -> bool:
    """Whether a command sets its subject to the value it is given (its first word is in ``action_roles.SET_VERBS``), so
    a getter's reading can be compared with the request. Only a declared readback compares any other command."""
    words = _word_list(command)
    return bool(words) and words[0] in SET_VERBS


def requested(call: Call) -> Any:
    """The one value the call asked for, or None when it took no argument or several."""
    values = list(call.arguments.values())
    return values[0] if len(values) == 1 else None


def unchanged(before: dict, after: dict) -> bool:
    return "value" in before and (before["value"] == after["value"] or matches(before["value"], after["value"]) is True)


def find_key(state: dict, want: list[str]) -> tuple[str | None, list[str]]:
    """(the key of ``state`` with exactly the words ``want``, or None; the other keys that hold all of them)."""
    keys = {str(k): _word_list(str(k)) for k in state}
    exact = next((k for k, w in keys.items() if w == want), None)
    return exact, [] if exact else [k for k, w in keys.items() if w and set(want) <= set(w)]


def _stems(text: str) -> list[str]:
    return [next((w[:-len(e)] for e in _ENDINGS if w.endswith(e) and len(w) - len(e) >= 3), w) for w in _word_list(text)]


def matches(asked: Any, read: Any, values: dict | None = None, scale: float = 0.0) -> bool | None:
    """Whether a read value is what was asked. Numbers: within REL_TOL of the largest number asked (a list's other
    elements give the scale, so [1e-9, 0] matches [1e-9, 1e-15]); a request of only zeros has no scale and is not
    compared unless read exactly. Lists: element by element (the read may have more). Text: the declared ``values``
    ({asked: as read}), else the same words up to their endings ("close" matches "Closed", "in" does not match
    "Invalid"). None when the two cannot be compared."""
    if isinstance(asked, bool) or isinstance(read, bool):
        return asked == read if isinstance(asked, bool) and isinstance(read, bool) else None
    if isinstance(asked, (int, float)) and isinstance(read, (int, float)):
        tol = REL_TOL * max(abs(asked), scale)
        return True if asked == read else (math.isclose(asked, read, rel_tol=0.0, abs_tol=tol) if tol > 0 else None)
    if isinstance(asked, list) and isinstance(read, list) and asked and len(read) >= len(asked):
        size = max((abs(a) for a in asked if isinstance(a, (int, float)) and not isinstance(a, bool)), default=0.0)
        each = [matches(a, r, values, size) for a, r in zip(asked, read)]
        return None if None in each else all(each)
    if isinstance(asked, str) and isinstance(read, str) and asked.strip() and read.strip():
        declared = {str(k).casefold(): v for k, v in (values or {}).items()}.get(asked.strip().casefold())
        if isinstance(declared, str):
            return _stems(declared) == _stems(read)
        return _stems(asked) == _stems(read)
    return None
