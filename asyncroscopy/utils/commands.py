"""``command``: tango.server.command that also tells agents what the command does, and declares what it is.

Tango does not carry a command's Python docstring to clients. The MCP server
builds each tool's description from the command's ``doc_in`` and ``doc_out``,
so a command declared with only a docstring reaches an agent as
":return: (not documented)". This decorator copies the docstring's first
paragraph into ``doc_out`` when ``doc_out`` is not given:

    from asyncroscopy.utils.commands import action_hints_attribute, command

    class Indenter(Device):
        action_hints = action_hints_attribute()

        @command(dtype_in=float, dtype_out=str, doc_in=":param load_n: Peak load in newtons.", risk="high")
        def indent(self, load_n):
            \"\"\"Make one indent at the current position. Returns JSON with hardness (GPa).\"\"\"

        @command(risk="low", stop=True, role="probe.retract")
        def retract(self):
            \"\"\"Lift the indenter off the sample.\"\"\"

When ``doc_in`` does not start with ":param <name>:", the Python parameter's
name is added, so the agent's tool argument is called ``load_n`` rather than
``arg``. It accepts everything tango.server.command accepts, with or without
arguments, and these declarations, which the MCP server reads through the
device's ``action_hints`` attribute (``action_hints_attribute``) instead of
guessing from the command's name:

- ``risk``: "low" or "high" (as the safety policy classes it);
- ``operator_only``: only the operator endpoint offers it. It also sets the command's Tango display level
  to EXPERT, which every client reads from ``command_list_query`` without reading ``action_hints``, so the
  MCP server keeps it from agents even when the attribute cannot be read;
- ``stop``: a no-argument command the emergency stop calls;
- ``routine``: auto mode runs it without a person;
- ``role``: its canonical action role (``asyncroscopy.core.names.ROLES``). While the command runs it is
  ``asyncroscopy.data.record.acting_role``, so an acquisition it saves records it as its ``acquisition_type``;
- ``readback``: how the MCP bridge reads the setting back after the command (``asyncroscopy.mcp.readback``): a
  command name, or {"command", "key" (an entry of its JSON reply), "values" ({asked: as read}), "settle_s"}.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
from typing import Any, Callable

from tango import DispLevel
from tango.server import attribute
from tango.server import command as tango_command

from asyncroscopy.core.names import ACTION_HINTS, READ_ROLES, check_role
from asyncroscopy.data.record import acting

DECLARED = "__asyncroscopy_declares__"


def summary(func: Callable[..., Any]) -> str:
    """First paragraph of a function's docstring, on one line."""
    doc = inspect.getdoc(func) or ""
    return " ".join(doc.split("\n\n", 1)[0].split())


def _declaration(risk: str | None, operator_only: bool | None, stop: bool | None, routine: bool | None, role: str | None,
                 readback: str | dict | None = None) -> dict[str, Any]:
    found: dict[str, Any] = {}
    if readback is not None:
        if not isinstance(readback, (str, dict)):
            raise ValueError(f"readback must be a command name or a dict, got {readback!r}")
        found["readback"] = readback
    if risk is not None:
        if risk not in ("low", "high"):
            raise ValueError(f"risk must be 'low' or 'high', got {risk!r}")
        found["risk"] = risk
    for key, value in (("operator_only", operator_only), ("stop", stop), ("routine", routine)):
        if value is not None:
            found[key] = bool(value)
    if role is not None:
        found["role"] = check_role(role)
    return found


def _acting_as(func: Callable[..., Any], role: str) -> Callable[..., Any]:
    @functools.wraps(func)
    def run(*args: Any, **kwargs: Any) -> Any:
        with acting(role):
            return func(*args, **kwargs)

    return run


def command(f: Callable[..., Any] | None = None, *, risk: str | None = None, operator_only: bool | None = None, stop: bool | None = None,
            routine: bool | None = None, role: str | None = None, readback: str | dict | None = None, **kwargs: Any) -> Any:
    declared = _declaration(risk, operator_only, stop, routine, role, readback)

    def decorate(func: Callable[..., Any]) -> Any:
        options = dict(kwargs)  # a decorator reused on several functions must not share their docs
        if declared.get("operator_only") is True:
            options["display_level"] = DispLevel.EXPERT
        if not options.get("doc_out"):
            options["doc_out"] = summary(func)
        # The MCP server names the tool's argument from the param line of doc_in.
        # Take the name from the Python signature when doc_in does not give one.
        params = [p for p in inspect.signature(func).parameters.values() if p.name != "self"]
        doc_in = options.get("doc_in") or ""
        if params and options.get("dtype_in") is not None and ":param " not in doc_in:
            options["doc_in"] = f":param {params[0].name}: {doc_in}".rstrip()
        wrapped = tango_command(_acting_as(func, declared["role"]) if "role" in declared else func, **options)
        if declared:
            setattr(wrapped, DECLARED, (options.get("name") or func.__name__, dict(declared)))
        return wrapped

    return decorate(f) if f is not None else decorate


def declared_hints(device_class: type) -> dict[str, dict[str, Any]]:
    """{command: declarations} of every command of ``device_class`` (and its bases) declared with ``command``."""
    found: dict[str, dict[str, Any]] = {}
    for klass in reversed(device_class.__mro__):
        for value in vars(klass).values():
            entry = getattr(value, DECLARED, None)
            if entry is not None:
                name, declared = entry
                found[name] = {**found.get(name, {}), **declared}
    return found


def param_name(doc_in: str | None) -> str:
    """The argument name a command's ``doc_in`` gives (":param <name>:"), else "arg". The MCP server names the tool's argument the same way."""
    match = re.search(r"(?::param|@param)\s+(\w+):", doc_in or "")
    return match.group(1) if match else "arg"


def placeholder_doc(text: str) -> bool:
    """True for the text PyTango fills in when a command has no doc_in/doc_out.

    Such text must never lead a tool description: models read the first line to
    pick a tool. Use asyncroscopy.utils.commands.command to carry the docstring.
    """
    # A plain tango.server.command gives a param line that says not documented and then a type line.
    t = re.sub(r"^(?::param|@param)\s+\w+:\s*", "", text.strip())
    t = "\n".join(line for line in t.splitlines() if not line.strip().startswith(":type")).strip().lower()
    return t in ("", "uninitialised", "uninitialized", "none", "(not documented)") or t.startswith((":return: (not documented)", "no input parameter", "no output parameter"))


def _json_type(dtype: Any) -> dict[str, str]:
    """{"type", "items"} of a Tango command type ("DevVarFloatArray" -> array of number); {} for one with no JSON match."""
    name = getattr(dtype, "name", str(dtype))
    array = name.startswith("DevVar") and name.endswith("Array")
    element = name[len("DevVar"):-len("Array")] if array else name[len("Dev"):]
    kind = {"String": "string", "Boolean": "boolean", "Float": "number", "Double": "number"}.get(element)
    if kind is None and element.lstrip("U") in ("Short", "Long", "Long64", "Char"):
        kind = "integer"
    if kind is None:
        return {}
    return {"type": "array", "items": kind} if array else {"type": kind}


def capabilities(device_class: type) -> dict[str, dict[str, Any]]:
    """{command: {doc, args, effect}} of every Tango command of ``device_class``, from what Tango holds for it (doc_in,
    doc_out, dtype_in) and its declarations. ``effect`` ("act" or "observe") only when it declares a role."""
    found: dict[str, dict[str, Any]] = {}
    declared = declared_hints(device_class)
    for klass in reversed(device_class.__mro__):
        for value in vars(klass).values():
            spec = getattr(value, "__tango_command__", None)
            if spec is None:
                continue
            name, ((dtype_in, doc_in), (_dtype_out, doc_out), _options) = spec
            entry: dict[str, Any] = {} if placeholder_doc(str(doc_out or "")) else {"doc": str(doc_out)}
            if getattr(dtype_in, "name", "") != "DevVoid":
                doc = "" if placeholder_doc(str(doc_in or "")) else re.sub(r"^(?::param|@param)\s+\w+:\s*", "", str(doc_in)).strip()
                entry["args"] = [{"name": param_name(doc_in), **_json_type(dtype_in), **({"doc": doc} if doc else {})}]
            role = declared.get(name, {}).get("role")
            if role:
                entry["effect"] = "observe" if role in READ_ROLES and declared[name].get("risk") != "high" else "act"
            found[name] = entry
    return found


def published_hints(device_class: type, extra: dict[str, dict] | None = None) -> dict[str, dict[str, Any]]:
    """What ``action_hints`` serves for ``device_class``: capabilities, then declarations, then ``extra`` over both."""
    hints = capabilities(device_class)
    for layer in (declared_hints(device_class), extra or {}):
        for command_name, hint in layer.items():
            hints[command_name] = {**hints.get(command_name, {}), **hint}
    return hints


def action_hints_attribute(
    extra: Callable[[Any], dict[str, dict]] | None = None,
    served: Callable[[Any, dict[str, dict]], dict[str, dict]] | None = None,
) -> Any:
    """A read-only Tango attribute named ``action_hints`` serving, as JSON {command: {...}}, each command's
    capabilities (``capabilities``: description, arguments, effect) and declarations (risk, role, stop).
    ``extra(device)`` adds hints the device works out itself (units, ranges, roles); its ``args`` replace the plain ones.
    ``served(device, hints)`` gives the hints the device serves (a twin of an older server serves fewer)."""

    def read(device: Any) -> str:
        hints = published_hints(type(device), extra(device) if extra is not None else None)
        return json.dumps(served(device, hints) if served is not None else hints)

    return attribute(fget=read, name=ACTION_HINTS, dtype=str,
                     doc="What this device's commands are and do (risk, role, stop, effect, arguments, description), for the MCP server.")
