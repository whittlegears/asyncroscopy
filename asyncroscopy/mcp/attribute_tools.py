"""Writable Tango attributes as tools: ``set_<attribute>`` and ``get_<attribute>``.

An older device server keeps some settings only as attributes, with no command to set them (an EELS device's
exposure time). The MCP config's ``mcp.attribute_tools`` names the attributes that become tools, as "Class.attribute"
or attribute-name globs. It names none by default: a write to an attribute skips the checks a device's own commands
make (a stage position written directly is not a checked stage move), so a person chooses each one.

The server then describes each tool as it describes a command of the same name (``descriptors.describe_command``):
the set tool has the role setting.set and the get tool setting.read, the risk comes from the same rules and
overrides, and the permission, approval and limit gates apply as to any command. The unit, minimum and maximum the
attribute configuration gives go in the set tool's schema. The device still checks its own limits on each write.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Callable, NamedTuple

from tango import AttrDataFormat, AttrMemorizedType, AttrWriteType, CmdArgType

from asyncroscopy.core.names import ACTION_HINTS

# What Tango puts in an attribute configuration field that the device left empty.
UNSET = {"", "not specified", "no unit", "no description", "no standard unit", "no display unit"}
WRITABLE = (AttrWriteType.READ_WRITE, AttrWriteType.WRITE)
MEMORIZED = (AttrMemorizedType.MEMORIZED, AttrMemorizedType.MEMORIZED_WRITE_INIT)  # kept across a restart


@dataclass(frozen=True)
class AttributeCommand:
    """The CommandInfo fields the server reads, for one attribute tool."""

    cmd_name: str
    in_type: CmdArgType
    in_type_desc: str
    out_type: CmdArgType
    out_type_desc: str
    disp_level: Any = None


def selected(patterns: list[str], dev_class: str, attribute: str) -> bool:
    """Whether a "Class.attribute" or attribute-name glob of ``patterns`` names this attribute."""
    key = f"{dev_class}.{attribute}".lower()
    return any(fnmatchcase(key if "." in p else attribute.lower(), p.lower()) for p in patterns)


def _given(text: Any) -> str:
    text = str(text or "").strip()
    return "" if text.lower() in UNSET else text


def _number(text: Any) -> float | None:
    try:
        return float(_given(text))
    except ValueError:
        return None


class Found(NamedTuple):
    """What ``attribute_tools`` found on one device."""

    tools: list[tuple[str, Callable, AttributeCommand, dict]]  # (command name, function, command info, action hint)
    matched: set[str]  # the patterns that selected an attribute
    writable: list[str]  # every writable scalar attribute, as Class.attribute, for a warning's example
    problem: str | None = None  # why the attributes could not be read


def attribute_tools(dev: Any, dev_class: str, patterns: list[str], taken: set[str]) -> Found:
    """The tools for the selected writable scalar attributes of ``dev``.

    A name in ``taken`` (a command the device already has) is left out, so a device command always wins."""
    if not patterns:
        return Found([], set(), [])
    try:
        infos = dev.attribute_list_query_ex()
    except Exception as exc:
        return Found([], set(), [], f"its attributes could not be read for attribute_tools ({type(exc).__name__}: {' '.join(str(exc).split())[:200]})")
    found = Found([], set(), [])
    for info in infos:
        name = info.name
        if info.data_format != AttrDataFormat.SCALAR or info.writable not in WRITABLE or name.lower() == ACTION_HINTS:
            continue
        found.writable.append(f"{dev_class}.{name}")
        hits = {p for p in patterns if selected([p], dev_class, name)}
        if not hits:
            continue
        found.matched.update(hits)
        kind = CmdArgType(int(info.data_type))
        units = _given(info.unit)
        what = (_given(info.description) or _given(info.label) or name.replace("_", " ")).rstrip(".") + "."
        arg = {"name": "value", **({"units": units} if units else {})}
        arg.update({k: v for k, v in (("min", _number(info.min_value)), ("max", _number(info.max_value))) if v is not None})
        read_back = info.writable == AttrWriteType.READ_WRITE
        kept = getattr(info, "memorized", None) in MEMORIZED
        if f"set_{name}" not in taken:
            found.tools.append((f"set_{name}", _writer(dev, name, read_back),
                                AttributeCommand(f"set_{name}", kind, f":param value: {what}", kind if read_back else CmdArgType.DevVoid,
                                                 f"Set the {name} attribute. {what}" + (" Returns the value the device then reads." if read_back else "")
                                                 + ("" if kept else " Not kept across a device restart.")),
                                {"role": "setting.set", "args": [arg]}))
        if read_back and f"get_{name}" not in taken:
            found.tools.append((f"get_{name}", lambda name=name: dev.read_attribute(name).value,
                                AttributeCommand(f"get_{name}", CmdArgType.DevVoid, "", kind, f"Read the {name} attribute{f' ({units})' if units else ''}. {what}"),
                                {"role": "setting.read", "returns": {"units": units} if units else {}}))
    return found


def unmatched_warnings(patterns: list[str], matched: set[str], writable: list[str]) -> list[str]:
    """A warning for each attribute_tools pattern that selected no writable scalar attribute (a typo, or a tool name)."""
    example = f", such as {writable[0]}" if writable else "; no device here has a writable scalar attribute"
    return [f"attribute_tools {p!r} names no writable scalar attribute; write it as Class.attribute{example}" for p in patterns if p not in matched]


def _writer(dev: Any, name: str, read_back: bool) -> Callable:
    def write(value: Any) -> Any:
        dev.write_attribute(name, value)
        return dev.read_attribute(name).value if read_back else None

    return write
