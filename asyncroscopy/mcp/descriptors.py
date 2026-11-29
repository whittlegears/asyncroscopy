"""What the MCP server knows about each tool, decided once at discovery: ``ToolDescriptor``.

``find_tools``, ``endpoint_info``, ``action_space``, the token role check
(``endpoint_auth``) and ``stop_all`` all read the descriptor; none of them parses a tool's name again.

A device command's facts come from, in order:

1. the MCP config (``mcp.safety.risk`` overrides; ``mcp.safety.auto_routine``, which, when the config
   gives it, replaces every device's ``routine`` declaration);
2. what the device declares in its ``action_hints`` attribute, per command: ``risk`` ("low" or "high"),
   ``operator_only``, ``stop`` (a no-argument command stop_all calls), ``routine`` (auto mode runs it
   without a person), ``role`` (``asyncroscopy.core.names.ROLES``; a read role also says the command
   only observes), ``readback`` (how the MCP bridge reads the setting back after the command: a command name, or
   {"command", "key", "values", "settle_s"}; see ``asyncroscopy.mcp.readback``). A Python device declares them with ``asyncroscopy.utils.commands.command(risk=..., ...)``
   on its base class, so every vendor and twin subclass inherits them; a YAML instrument from its file.
   Tango's own State, Status (low, read) and Init (high, operator only) need no declaration;
3. the safety policy's name rules (``asyncroscopy.safety.policy``), only for what a device leaves out (a
   third-party device). Unknown is high. The server prints, at startup, which commands fell back to the rules.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any, Callable

import tango

from asyncroscopy.core.names import ACTION_HINTS, READ_ROLES, TANGO_ADMIN, TANGO_READS, check_role, tool_name
from asyncroscopy.mcp.action_roles import role_for
from asyncroscopy.safety import policy

# Native tools of the MCP server, which have no device behind them.
# Each gives role, risk, whether it acts and whether it starts a job.
NATIVE: dict[str, tuple[str, str, bool, bool]] = {
    "run_job": ("job.run", "high", True, True),
    "wait_for_job": ("job.status", "low", False, False),
    "list_data": ("data.read", "low", False, False),
    "view_data": ("data.read", "low", False, False),
    # They change what every later agent is told, not the instrument, so a token needs the operate role for them.
    "save_skill": ("other", "high", True, False),
    "delete_skill": ("other", "high", True, False),
    "switch_skill": ("other", "high", True, False),
    "list_pending_approvals": ("setting.read", "low", False, False),
    "approve_call": ("other", "high", True, False),
    "deny_call": ("other", "low", True, False),
    "get_permissions": ("setting.read", "low", False, False),
    "set_permission": ("setting.set", "high", True, False),
    "set_group_permission": ("setting.set", "high", True, False),
    # It stops what acts; a stop is never held, so it is low.
    "stop_all": ("safe_stop", "low", True, False),
    # They decide which run may act on the instrument; they move nothing themselves.
    "take_turn": ("other", "low", True, False),
    "give_turn": ("other", "low", True, False),
    # It runs another tool. The token check and the permissions gate judge the tool it names on each call; setup
    # sets ``acts`` from the tools it can reach (MCPServer._natives).
    "call_tool": ("other", "low", True, False),
}
# Envelope verbs that only read a job.
JOB_READS = frozenset({"job_status", "results"})


@dataclass(frozen=True)
class ToolDescriptor:
    """One tool as the server decided it at discovery.

    ``device``/``command``: the tool prefix and Tango command (None for a native tool). ``risk``: "low" or
    "high", and ``risk_source`` where that came from ("override",
    "declared", "rule", "native"). ``acts``: it changes something (else it only observes).
    ``routine``: auto mode runs it without a person. ``stop``: stop_all calls it (no argument).
    ``job_start``: it starts a job.
    """

    name: str
    device: str | None
    command: str | None
    native: bool
    action_role: str
    risk: str
    acts: bool
    operator_only: bool
    dev_class: str | None = None
    role_source: str = "rule"
    risk_source: str = "rule"
    routine: bool = False
    stop: bool = False
    job_start: bool = False
    void: bool = False  # takes no argument
    declared_risk: str = ""  # the risk the declarations and rules give it, before any mcp.safety.risk override

    @property
    def held_risk(self) -> str:
        """The risk an mcp.needs_approval selector goes by: high when either the declarations or an override say so, so
        an override can add a command to "@high" but never take one out of it."""
        return "high" if "high" in (self.risk, self.declared_risk) else self.risk


@dataclass
class DeviceInfo:
    """One device behind a tool prefix, as found at discovery."""

    prefix: str
    dev_class: str
    proxy: Any = None
    stem: bool = False  # scans images and blanks a beam
    probe: bool = False  # brings a probe to the sample
    envelope: bool = False  # runs jobs
    corrector: bool = False  # corrects aberrations (policy.is_corrector_device)
    job_kind: str | None = None
    plan_example: str | None = None
    in_types: dict[str, Any] = field(default_factory=dict)  # Tango input type of each command
    hints: dict[str, dict] = field(default_factory=dict)  # action_hints entry of each command
    attribute_hints: dict[str, dict] = field(default_factory=dict)  # the hint of each attribute tool (asyncroscopy.mcp.attribute_tools)
    hints_unreadable: bool = False  # it has action_hints that could not be read: agents get only State and Status
    # It serves an action_hints attribute, which only this repository's device code does. A device without one runs
    # other code (an older server), so the MCP server does not describe its commands from this repository's source.
    serves_hints: bool = False

    def kinds(self) -> set[str]:
        return {k for k in ("stem", "probe", "envelope", "corrector") if getattr(self, k)}


def read_hints(proxy: Any) -> tuple[dict[str, dict] | None, str | None]:
    """A device's ``action_hints`` ({command: {...}}; {} for a device without the attribute) and None with a
    warning when they cannot be read. None is not "nothing declared": the declarations that keep a command
    from agents (``operator_only``) are unknown, so the server must not offer that device's commands to agents."""
    try:
        names = {a.lower() for a in proxy.get_attribute_list()}
        if ACTION_HINTS not in names:
            return {}, None
        raw = json.loads(str(proxy.read_attribute(ACTION_HINTS).value) or "{}")
    except Exception as exc:
        return None, f"could not read its {ACTION_HINTS} ({type(exc).__name__}: {exc})"
    if not isinstance(raw, dict):
        return None, f"its {ACTION_HINTS} is not a JSON object"
    return {str(c): h for c, h in raw.items() if isinstance(h, dict)}, None


def serves_hints(proxy: Any) -> bool:
    """Whether a device serves an ``action_hints`` attribute (False when its attributes cannot be listed)."""
    try:
        return ACTION_HINTS in {a.lower() for a in proxy.get_attribute_list()}
    except Exception:
        return False


def _specificity(pattern: str) -> tuple[int, int]:
    """How specific a glob is: more literal characters first, then fewer wildcards."""
    return (sum(c not in "*?[]" for c in pattern), -sum(c in "*?" for c in pattern))


def _warn(warnings: list[str] | None, text: str) -> None:
    if warnings is not None and text not in warnings:  # limits re-read hints; say each thing once
        warnings.append(text)


def with_config_args(hints: dict[str, dict], dev_class: str, prefix: str, commands, argument_hints: dict[str, dict],
                     warnings: list[str] | None = None) -> dict[str, dict]:
    """``hints`` with what the MCP config gives (``mcp.argument_hints``: {"Class.command" or tool-name glob:
    {"args": [...], "readback": {...}}}) for each of ``commands``, such as a command of an older device server that
    has no action_hints. Every matching pattern counts: for each field (``args``, ``readback``) the most specific
    pattern that gives it wins (``_specificity``), so a broad pattern's readback is kept beside a narrow one's args.

    ``args``: a command that declares none takes the config's. One that declares its own (a device, or the Tango range
    of an attribute tool) keeps them; the config can only narrow them (``narrowed_args``), never widen them.
    ``readback``: taken when the command declares none (the values a state reads back as, ``readback.ReadBack``).
    The bridge checks the args of every command marked ``args_source: config``. ``warnings`` gets what in the config
    could not be used (an arg name the command does not declare, enum words it does not accept)."""
    if not argument_hints:
        return hints
    out = dict(hints)
    for command in commands:
        matching = sorted((p for p, h in argument_hints.items()
                           if isinstance(h, dict) and matched_overrides(tool_name(prefix, command), f"{dev_class}.{command}", {p: "x"})),
                          key=_specificity, reverse=True)
        with_args = next((p for p in matching if argument_hints[p].get("args")), None)
        with_readback = next((p for p in matching if isinstance(argument_hints[p].get("readback"), dict)), None)
        current = dict(out.get(command) or {})
        if with_args is not None and not current.get("args"):
            current.update(args=list(argument_hints[with_args]["args"]), args_source="config")
        elif with_args is not None:
            args, narrower = narrowed_args(current["args"], argument_hints[with_args]["args"], warnings,
                                           f"mcp.argument_hints[{with_args!r}] for {prefix}.{command}")
            if narrower:
                current.update(args=args, args_source="config")
        if with_readback is not None and not current.get("readback"):
            current["readback"] = dict(argument_hints[with_readback]["readback"])
        if current != (out.get(command) or {}):
            out[command] = current
    return out


def narrowed_args(declared: list, config: list, warnings: list[str] | None = None, where: str = "the config") -> tuple[list, bool]:
    """``declared`` args with each config arg of the same name laid over it so that it only narrows: the larger
    ``min``, the smaller ``max`` (a number, or element by element for lists of the same length), the shared ``enum``
    words, compared without case (the declared spelling kept). A config arg with no declared arg of its name, and a
    key the device leaves out, are not added; an unknown name, or enum words with none in common (which would leave
    an empty enum, read as any word), keep what is declared and add a line to ``warnings`` naming ``where``.
    Returns (args, whether anything was narrowed)."""
    by_name = {a.get("name"): a for a in config if isinstance(a, dict) and a.get("name")}
    known = {a.get("name") for a in declared if isinstance(a, dict)}
    for name in sorted(set(by_name) - known, key=str):
        _warn(warnings, f"{where}: arg {name!r} matches no declared arg ({', '.join(sorted(map(str, known - {None}))) or 'none'}); it is not used")
    out, changed = [], False
    for arg in declared:
        given = by_name.get(arg.get("name")) if isinstance(arg, dict) else None
        if given is None:
            out.append(arg)
            continue
        new = dict(arg)
        for key, pick in (("min", max), ("max", min)):
            new[key] = _narrower(arg.get(key), given.get(key), pick)
            if new[key] is None:
                del new[key]
        if isinstance(given.get("enum"), list) and isinstance(arg.get("enum"), list):
            allowed = {str(w).casefold() for w in given["enum"]}
            shared = [w for w in arg["enum"] if str(w).casefold() in allowed]
            if shared:
                new["enum"] = shared
            else:
                _warn(warnings, f"{where}: enum {given['enum']!r} for {arg.get('name')!r} shares no word with the declared "
                                f"{arg['enum']!r}; the declared enum is kept")
        elif isinstance(given.get("enum"), list):
            new["enum"] = list(given["enum"])
        changed = changed or new != arg
        out.append(new)
    return out, changed


def _narrower(declared: Any, given: Any, pick: Callable) -> Any:
    """The narrower of two limits: ``pick`` (max for a minimum, min for a maximum) of two numbers, element by element
    for two lists of one length; the declared limit when the config gives none, the config's when the device gives none."""
    if given is None:
        return declared
    if declared is None:
        return given
    if isinstance(declared, list) and isinstance(given, list) and len(declared) == len(given):
        return [_narrower(d, g, pick) for d, g in zip(declared, given)]
    if _is_number(declared) and _is_number(given):
        return pick(declared, given)
    return declared


def matched_overrides(name: str, key: str, overrides: dict[str, str]) -> list[str]:
    """The levels of the mcp.safety.risk patterns matching a tool name or its "Class.command"."""
    return [level for pattern, level in overrides.items()
            if fnmatchcase(name.lower(), pattern.lower()) or fnmatchcase(key.lower(), pattern.lower())]


def is_routine(device: DeviceInfo, command: str, name: str, routine: dict[str, list[str]]) -> bool:
    """Whether the auto-routine data (``mcp.safety.auto_routine`` or the packaged profile) lists this command:
    a device-kind key ("stem", "probe", "envelope") with command globs, or "tools" with tool-name or
    "Class.command" globs."""
    key = f"{device.dev_class}.{command}".lower()
    for kind, patterns in routine.items():
        if kind == "tools":
            if any(fnmatchcase(name.lower(), p.lower()) or fnmatchcase(key, p.lower()) for p in patterns):
                return True
        elif kind in device.kinds() and any(fnmatchcase(command.lower(), p.lower()) for p in patterns):
            return True
    return False


def tango_builtin(command: str) -> dict[str, Any] | None:
    """What a Tango built-in command is, as a declaration: State and Status read, Init is the operator's."""
    if command in TANGO_READS:
        return {"risk": "low", "role": "setting.read"}
    if command in TANGO_ADMIN:
        return {"risk": "high", "operator_only": True}
    return None


def describe_command(device: DeviceInfo, command: str, *, overrides: dict[str, str], routine: dict[str, list[str]] | None,
                     warnings: list[str]) -> ToolDescriptor:
    """The descriptor of one device command (see the module docstring for the order of sources).

    ``routine``: the config's mcp.safety.auto_routine, which replaces the devices' routine declarations;
    None when the config gives none (the declarations decide).
    """
    name = tool_name(device.prefix, command)
    key = f"{device.dev_class}.{command}"
    builtin = tango_builtin(command)
    hint = builtin if builtin is not None and command not in device.hints else device.hints.get(command, {})
    matched = matched_overrides(name, key, overrides)
    declared = str(hint.get("risk", "")).strip().lower()
    if declared and declared not in ("low", "high"):
        warnings.append(f"{device.prefix}.{command}: declared risk {hint.get('risk')!r} is not low or high; the rules decide")
        declared = ""
    if matched:  # when overrides disagree the high one wins
        risk, source = ("high" if "high" in matched else matched[0]), "override"
    elif declared:
        risk, source = declared, ("tango" if hint is builtin else "declared")
    else:
        risk = policy.risk_of(device.dev_class, command, envelope=device.envelope, stem=device.stem, probe=device.probe)
        source = "rule"
    role, role_source = None, "rule"
    if hint.get("role"):
        try:
            role, role_source = check_role(str(hint["role"]), f"{device.prefix}.{command}"), "annotation"
        except ValueError as exc:
            warnings.append(f"{exc}; the rules decide instead")
    role = role or role_for(device.dev_class, command, envelope=device.envelope, probe=device.probe)
    if role == "other" and role_source == "rule":
        role_source = "default"
    marked_high = "high" in matched
    if role_source == "annotation":  # a declared role says whether the command only observes; a declared or marked high risk acts
        reads = role in READ_ROLES and not marked_high and declared != "high"
    else:
        reads = policy.is_read_only(device.dev_class, command, overrides) or (device.envelope and command.lower() in JOB_READS)
    if routine is None:
        listed = hint.get("routine") is True
    else:
        listed = is_routine(device, command, name, routine)
    return ToolDescriptor(
        name=name, device=device.prefix, command=command, native=False, action_role=role, risk=risk, acts=not reads,
        operator_only=hint.get("operator_only") is True or policy.operator_only(device.dev_class, command),
        dev_class=device.dev_class, role_source=role_source, risk_source=source,
        routine=not marked_high and listed,
        stop=hint.get("stop") is True, job_start=device.envelope and command == "start",
        void=_is_void(device.in_types.get(command)), declared_risk=rule_risk(device, command),
    )


def rule_risk(device: DeviceInfo, command: str) -> str:
    """The risk the declarations and rules give a command before any mcp.safety.risk override."""
    hint = device.hints.get(command) or tango_builtin(command) or {}
    declared = str(hint.get("risk", "")).strip().lower()
    if declared in ("low", "high"):
        return declared
    return policy.risk_of(device.dev_class, command, envelope=device.envelope, stem=device.stem, probe=device.probe)


def describe_native(name: str, operator_only: bool = False) -> ToolDescriptor:
    """The descriptor of a native tool (one the server itself offers): low and observing unless NATIVE says otherwise.
    ``operator_only``: its component offers it only for a person (a token then needs the approve role)."""
    role, risk, acts, job_start = NATIVE.get(name, ("other", "low", False, False))
    return ToolDescriptor(name=name, device=None, command=None, native=True, action_role=role, risk=risk, acts=acts,
                          operator_only=operator_only, role_source="rule" if role != "other" else "default", risk_source="native",
                          job_start=job_start)


def _is_void(in_type: Any) -> bool:
    return in_type == tango.CmdArgType.DevVoid


def with_declared_limits(parameters: dict, hint: dict) -> dict:
    """A tool's JSON input schema with the ranges, choices and units its command declares in ``action_hints``
    (``args``: name, min, max, enum, units). Ranges go in ``minimum`` and ``maximum`` (on an array's items when
    one range holds for every item) and text choices in ``enum``; units, number choices and ranges that differ
    element by element go in the property's description. Only keywords every model provider accepts are used.
    The device enforces what it declares; the bridge checks only the args the MCP config gives (``argument_problem``)."""
    properties = (parameters or {}).get("properties") or {}
    args = [a for a in (hint or {}).get("args") or [] if isinstance(a, dict)]
    if not properties or not args:
        return parameters
    out = {**parameters, "properties": dict(properties)}
    for arg in args:
        name = _property_for(arg, properties, len(args))
        if name is None:
            continue
        prop = dict(properties[name])
        value = _value_schema(prop)
        if value is None:
            continue
        target = value
        if value.get("type") == "array":
            target = value["items"] = dict(value.get("items") or {})
        for key, keyword in (("min", "minimum"), ("max", "maximum")):
            if _is_number(arg.get(key)) and math.isfinite(arg[key]):  # JSON has no infinity
                target[keyword] = arg[key]
        choices = arg.get("enum")
        if isinstance(choices, list) and choices and all(isinstance(c, str) for c in choices):
            target["enum"] = choices
        said = _limits_in_words(arg)
        if said and said not in (prop.get("description") or ""):
            prop["description"] = f"{prop['description'].rstrip('. ')}. {said}" if prop.get("description") else said
        out["properties"][name] = prop
    return out


def argument_problem(arguments: dict, hint: dict) -> str | None:
    """Why ``arguments`` (a tool call's, by parameter name) break the ``args`` of ``hint`` (an ``action_hints`` entry),
    or None. Checks text choices (``enum``: exact, or without case when the arg has ``ignore_case: true``), ranges
    (``min``/``max``) and ``finite``, each one for every element or one per element; a value of another shape is left
    to the device."""
    args = [a for a in (hint or {}).get("args") or [] if isinstance(a, dict)]
    for arg in args:
        name = _property_for(arg, arguments, len(args))
        if name is None or arguments[name] is None:
            continue
        value, label = arguments[name], arg.get("name") or name
        choices = arg.get("enum")
        fold = (lambda v: v.lower() if isinstance(v, str) else v) if arg.get("ignore_case") else (lambda v: v)
        if isinstance(choices, list) and choices and fold(value) not in {fold(c) for c in choices}:
            return f"{label} {value!r} is not one of {', '.join(repr(c) for c in choices)}"
        values = value if isinstance(value, list) else [value]
        for i, item in enumerate(values):
            if not _is_number(item):
                continue
            low, high = (_per_element(arg.get(k), len(values))[i] for k in ("min", "max"))
            # NaN is in no range. ``finite: true`` (one, or one per element) refuses NaN and infinity without a range: an
            # older server can send them on to the hardware as a position. ``finite: false``, said for an element, lets
            # NaN through its range: the device takes it as "leave this axis where it is".
            finite = _per_element(arg.get("finite"), len(values))[i]
            if finite is True and not math.isfinite(item):
                return f"{label}{f' (element {i})' if isinstance(value, list) else ''} {item!r} is not a finite number"
            nan_refused = math.isnan(item) and finite is not False
            if (_is_number(low) or _is_number(high)) and nan_refused or _is_number(low) and item < low or _is_number(high) and item > high:
                where = f" (element {i})" if isinstance(value, list) else ""
                return f"{label}{where} {item!r} is outside {low if low is not None else ''}..{high if high is not None else ''}"
    return None


def _property_for(arg: dict, properties: dict, count: int) -> str | None:
    """The schema property an argument describes: the one of its name, else the only one there is."""
    if arg.get("name") in properties:
        return arg["name"]
    if len(properties) == 1 and count == 1:
        return next(iter(properties))
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _limits_in_words(arg: dict) -> str:
    """Units, number choices and element-by-element ranges as a sentence."""
    units, low, high, elements, choices = (arg.get(k) for k in ("units", "min", "max", "elements", "enum"))
    words = []
    if isinstance(choices, list) and choices and not all(isinstance(c, str) for c in choices):
        words.append("One of " + ", ".join(str(c) for c in choices) + ".")
    lists = [v for v in (units, low, high) if isinstance(v, list)]
    if not lists:
        return " ".join(words + ([f"Units: {units}."] if isinstance(units, str) and units else []))
    n = max(len(v) for v in lists + ([elements] if isinstance(elements, list) else []))
    labels = _per_element(elements, n) if isinstance(elements, list) else [f"element {i}" for i in range(n)]
    parts = []
    for label, lo, hi, unit in zip(labels, _per_element(low, n), _per_element(high, n), _per_element(units, n)):
        span = f"{lo}..{hi}" if lo is not None or hi is not None else ""
        parts.append(f"{label}: {' '.join(p for p in (span, unit) if p)}" if span or unit else str(label))
    return " ".join(words + ["Elements " + ", ".join(parts) + "."])


def _per_element(value: Any, n: int) -> list:
    """``value`` for each of ``n`` elements: a list padded with None, or one value repeated."""
    return list(value) + [None] * (n - len(value)) if isinstance(value, list) else [value] * n


def _value_schema(prop: dict) -> dict | None:
    """The part of a property's schema that holds its value: itself, or its one non-null branch of an anyOf
    (copied into ``prop``, so it can be changed)."""
    if "anyOf" not in prop:
        return prop
    branches = [i for i, b in enumerate(prop["anyOf"]) if b.get("type") != "null"]
    if len(branches) != 1:
        return None
    prop["anyOf"] = list(prop["anyOf"])
    prop["anyOf"][branches[0]] = dict(prop["anyOf"][branches[0]])
    return prop["anyOf"][branches[0]]
