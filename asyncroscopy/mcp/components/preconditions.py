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

* ``AcquisitionTimeCheck``: before a call that ``acquisition_time.estimates`` names, its time is estimated as the
  product of numbers and device settings ("Class.attribute", read from the device at call time), such as
  imsize x imsize x dwell_time. Over ``acquisition_time.limit_s`` (default: ``DEFAULT_TIMEOUT_SHARE`` of the bridge's
  command timeout) the call is refused: the bridge would stop waiting while the instrument goes on exposing. A
  setting that cannot be read refuses the call too, since its time is then unknown, and so does an estimate that is
  ``refuse: <why>`` (a time no setting bounds). Once an endpoint has estimates, an acquisition (``acquire.*``) that
  none names is said at startup and its reply says "acquisition time not checked".

All run on every endpoint role. An endpoint that must acquire with a blocked path (a dark frame on purpose) gets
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


# The part of the bridge's command timeout an acquisition may take when the config gives no limit_s: the rest is left
# for the readout, saving and the reply, so the bridge does not stop waiting while the instrument still exposes.
DEFAULT_TIMEOUT_SHARE = 0.8


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_acquisition_time(raw: Any) -> dict:
    """The config's acquisition_time, checked: {"limit_s": seconds or None, "estimates": {"Class.command" or tool glob:
    {"product": [number or "Class.attribute", ...], "what": text} or {"refuse": why}}}; None or {} gives no estimates."""
    raw = {} if raw is None else raw
    if not isinstance(raw, dict) or set(raw) - {"limit_s", "estimates"}:
        raise ValueError(f"acquisition_time takes limit_s and estimates, got {raw!r}")
    limit = raw.get("limit_s")
    if limit is not None and not (_number(limit) and limit > 0):
        raise ValueError(f"acquisition_time.limit_s is a number of seconds over 0, got {limit!r}")
    estimates = {}
    for pattern, rule in (raw.get("estimates") or {}).items():
        if isinstance(rule, dict) and set(rule) == {"refuse"} and str(rule["refuse"]).strip():
            estimates[str(pattern)] = {"refuse": str(rule["refuse"]).strip()}
            continue
        product = rule.get("product") if isinstance(rule, dict) else None
        if not isinstance(product, list) or not product or not all(_number(f) or (isinstance(f, str) and f.count(".") == 1) for f in product):
            raise ValueError(f"acquisition_time.estimates[{pattern!r}].product is a list of numbers and Class.attribute names, got {product!r}")
        estimates[str(pattern)] = {"product": list(product), "what": str(rule.get("what") or " x ".join(map(str, product)))}
    return {"limit_s": None if limit is None else float(limit), "estimates": estimates}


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


class AcquisitionTimeCheck(Interceptor):
    order = 15  # after the argument check, before the beam-path reading and the trace records the call as made

    def __init__(self, server: MCPServer, acquisition_time: dict) -> None:
        self.server = server
        self.limit_s = acquisition_time.get("limit_s")
        self.estimates = acquisition_time.get("estimates") or {}

    def applies(self, tool: ToolDescriptor) -> bool:
        return bool(self.estimates) and not tool.native and any(_matches(self.server, tool, [p]) for p in self.estimates)

    def limit(self) -> tuple[float, str]:
        if self.limit_s is not None:
            return self.limit_s, "acquisition_time.limit_s"
        timeout = self.server.command_timeout_millis / 1000
        return DEFAULT_TIMEOUT_SHARE * timeout, f"{DEFAULT_TIMEOUT_SHARE:g} of the bridge's {timeout:g} s command timeout"

    def setting(self, name: str) -> float:
        """A "Class.attribute" read now from the one device of that class."""
        dev_class, attribute = name.split(".")
        devices = [d for d in self.server.devices.values() if d.dev_class.lower() == dev_class.lower() and d.proxy is not None]
        if len(devices) != 1:
            raise LookupError(f"{len(devices)} devices of class {dev_class} here, not one")
        return float(devices[0].proxy.read_attribute(attribute).value)

    def estimate(self, rule: dict) -> tuple[float, list[str]]:
        seconds, parts = 1.0, []
        for factor in rule["product"]:
            value = self.setting(factor) if isinstance(factor, str) else float(factor)
            seconds *= value
            parts.append(f"{factor} {value:g}" if isinstance(factor, str) else f"{value:g}")
        return seconds, parts

    def before_call(self, call: Call) -> Any:
        limit, source = self.limit()
        for pattern, rule in self.estimates.items():
            if not _matches(self.server, call.tool, [pattern]):
                continue
            if "refuse" in rule:
                raise ToolError(f"{call.tool.name} refused: its time is not bounded here: {rule['refuse']} "
                                "(acquisition_time in the stack's preconditions); nothing acquired")
            try:
                seconds, parts = self.estimate(rule)
            except Exception as exc:
                raise ToolError(f"{call.tool.name} refused: its time ({rule['what']}) cannot be estimated: {describe_error(exc)} "
                                "(acquisition_time in the stack's preconditions); nothing acquired") from None
            call.trace["acquisition_time_s"] = round(seconds, 3)
            if not seconds <= limit:
                raise ToolError(f"{call.tool.name} refused: it would take about {seconds:.4g} s ({rule['what']}: {', '.join(parts)}), "
                                f"over the limit of {limit:.4g} s ({source}); nothing acquired. Lower those settings, then acquire")
        return None


    def unchecked(self) -> list[str]:
        """The acquisitions (an ``acquire.*`` role) no estimate names, on an endpoint that has estimates."""
        if not self.estimates:
            return []
        return sorted(t.name for t in self.server.descriptors.values()
                      if not t.native and t.action_role.startswith("acquire.") and not any(_matches(self.server, t, [p]) for p in self.estimates))


class UncheckedTimeNote(Interceptor):
    """Tells the caller, in the reply, that an acquisition's time was not checked. Its after_call runs after the preview (10)."""

    order = 9

    def __init__(self, check: AcquisitionTimeCheck) -> None:
        self.check = check

    def applies(self, tool: ToolDescriptor) -> bool:
        return bool(self.check.estimates) and not tool.native and tool.action_role.startswith("acquire.") and not self.check.applies(tool)

    def after_call(self, call: Call, result: Any) -> Any:
        text = TextContent(type="text", text="acquisition time not checked: no acquisition_time estimate names this tool")
        if isinstance(result, ToolResult):
            result.content.append(text)
            return result
        if isinstance(result, str):
            return ToolResult(content=[TextContent(type="text", text=result), text], structured_content={"result": result})
        return result


def register(server: MCPServer, beam_path: dict, acquisition_time: dict | None = None) -> ArgumentCheck:
    """The checks, on every endpoint role; returns the argument check for the permissions gate."""
    arguments = ArgumentCheck(server)
    server.add_interceptor(arguments)
    timing = AcquisitionTimeCheck(server, acquisition_time or {})
    server.acquisition_time_check = timing
    server.add_interceptor(timing)
    server.add_interceptor(UncheckedTimeNote(timing))
    beam = BeamPathCheck(server, beam_path)
    server.add_interceptor(beam)
    server.add_interceptor(UncheckedNote(beam))
    return arguments
