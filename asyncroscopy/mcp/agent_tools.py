"""Which of an endpoint's tools a tool-using model is given.

One rule set for every client: the general agent (``asyncroscopy.agents.graphs.general``)
builds its tool list with it, and the agent MCP endpoint reports the same globs as
``endpoint_info.agent_tools``, so another harness (e.g. SciAgentGUI) gives a small model the
same tools. The lists themselves are model-specific data in an agent profile
(``asyncroscopy/agents/profiles/*.yaml``, its ``tools`` section); this module holds only the rules.
It reads the profile file as data and imports nothing from ``asyncroscopy.agents`` (the MCP server uses it).
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import yaml

from asyncroscopy.core.names import TANGO_ADMIN, TANGO_READS, check_role

# The packaged agent profiles.
PROFILES = Path(__file__).resolve().parents[1] / "agents" / "profiles"
# The profile used when none is chosen (ASYNCROSCOPY_AGENT_PROFILE): capable, for the lab's gemma4:31b.
DEFAULT_PROFILE_NAME = "capable"
DEFAULT_PROFILE = PROFILES / f"{DEFAULT_PROFILE_NAME}.yaml"


@dataclass(frozen=True)
class ToolLists:
    """A profile's tool selection: on a STEM, the device tools whose canonical role is in ``roles`` (most needed
    first) and the tools matching the ``stem`` name globs (for what a role cannot say); the generic job and map
    tools; the analysis server's waits (only when the endpoint cannot wait on analysis jobs itself); and tools
    never given to a model. ``max_role_tools``: the most device tools ``roles`` may add (None: no limit)."""

    stem: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    max_role_tools: int | None = None
    generic: tuple[str, ...] = ()
    analysis_waits: tuple[str, ...] = ()
    not_for_models: tuple[str, ...] = field(default=("list_skills", "skills_for", "notes_for", "skill_text", "save_skill", "delete_skill", "switch_skill", "endpoint_info", "action_space",
                                                  "take_turn", "give_turn", "turn_status"))


@dataclass(frozen=True)
class Selection:
    """The tool-name globs a model is given, and the device tools the profile's role cap left out."""

    patterns: list[str]
    left_out: tuple[str, ...] = ()
    cap: int | None = None

    def warnings(self) -> list[str]:
        if not self.left_out:
            return []
        return [f"the agent profile's max_role_tools ({self.cap}) left out {len(self.left_out)} tools whose role it lists: "
                f"{', '.join(self.left_out)}. A model still reaches them through find_tools and call_tool."]


def profile_data(path: str | Path) -> dict:
    """An agent profile file as data, with ``extends`` applied.

    ``extends: default`` (a profile name in agents/profiles, or a path relative to this file) starts from that
    profile. A mapping in this file is merged into the one it extends, key by key; any other value replaces it.
    """
    return _profile_data(str(Path(path).resolve()), ())


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


@cache
def _profile_data(path: str, seen: tuple[str, ...]) -> dict:
    if path in seen:
        raise ValueError(f"{path}: extends goes round in a circle: {' -> '.join(seen + (path,))}")
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: an agent profile is a mapping")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    parent_path = Path(path).parent / str(parent) if str(parent).endswith((".yaml", ".yml")) else PROFILES / f"{parent}.yaml"
    return _merge(_profile_data(str(parent_path.resolve()), seen + (path,)), raw)


def tool_lists(path: str | Path | None = None) -> ToolLists:
    """The ``tools`` section of an agent profile file (the packaged default profile without ``path``)."""
    return _tool_lists(str(Path(path or DEFAULT_PROFILE).resolve()))


@cache
def _tool_lists(path: str) -> ToolLists:
    raw = profile_data(path)
    tools = dict(raw.get("tools") or {})
    cap = tools.pop("max_role_tools", None)
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
        raise ValueError(f"{path}: tools.max_role_tools must be a whole number of tools, got {cap!r}")
    if not all(isinstance(v, list) for v in tools.values()):
        raise ValueError(f"{path}: tools must map stem, roles, generic, analysis_waits and not_for_models to lists")
    unknown = set(tools) - {"stem", "roles", "generic", "analysis_waits", "not_for_models"}
    if unknown:
        raise ValueError(f"{path}: unknown tools lists {sorted(unknown)}")
    for role in tools.get("roles", []):
        check_role(str(role), f"{path}: tools.roles")
    return ToolLists(**{k: tuple(str(p) for p in v) for k, v in tools.items()}, max_role_tools=cap)


def _matches(name: str, pattern: str) -> bool:
    """fnmatch ignoring case on every OS, as the risk policy and SciAgentGUI match (fnmatch.fnmatch follows the OS)."""
    return fnmatch.fnmatchcase(name.lower(), pattern.lower())


def exact_glob(name: str) -> str:
    """A glob that matches only ``name``: its *, ? and [ ] put in brackets, as fnmatch and SciAgentGUI read them."""
    return "".join(f"[{c}]" if c in "*?[]" else c for c in name)


def by_role(names: Iterable[str], tools: Mapping[str, Mapping], lists: ToolLists) -> tuple[list[str], tuple[str, ...]]:
    """The device tools among ``names`` whose role is in the profile's ``roles``, in that list's order (then by
    name), cut to ``max_role_tools``, each as a glob that matches only it (``exact_glob``); and the names the cut left out.

    ``tools``: what endpoint_info says each tool is ({name: {"device", "command", "role"}}): the role the device
    declares, else the one ``action_roles.role_for`` gives. Native tools (no device) and Tango's own State,
    Status and Init are never selected by role; the profile names native tools in ``generic``.
    """
    rank = {role: i for i, role in enumerate(lists.roles)}
    found = sorted((rank[t["role"]], name) for name in set(names) for t in [tools.get(name) or {}]
                   if t.get("device") and t.get("command") not in TANGO_READS | TANGO_ADMIN and t.get("role") in rank)
    picked = [name for _, name in found]
    cap = len(picked) if lists.max_role_tools is None else lists.max_role_tools
    return [exact_glob(name) for name in picked[:cap]], tuple(sorted(picked[cap:]))


def select_agent_tools(names: Iterable[str], has_analysis_url: bool, chosen: list[str] | None = None, lists: ToolLists | None = None,
                       *, stem: bool = False, maps: bool = False, tools: Mapping[str, Mapping] | None = None) -> Selection:
    """Tool-name globs a model is given, for an instrument endpoint offering ``names``.

    ``names``: the instrument endpoint's own tools (not the analysis server's). ``stem``: the endpoint has
    an electron microscope, ``maps``: a Mapper (the stem and map kinds of endpoint_info's device_kinds, as discovery
    found them). ``tools``: endpoint_info's ``tools`` (each tool's device, command and role). ``chosen``: globs a
    caller picked (ASYNCROSCOPY_AGENT_TOOLS); otherwise on a STEM the exact names of the device tools whose role
    the profile lists (``by_role``: a separate spectrometer's acquisition comes with the microscope's, whatever
    it is called) and the profile's ``stem`` name globs (a Mapper alone does not make a STEM: it maps an AFM or a
    YAML twin too, and the STEM selection would hide that instrument's own tools; with the analysis server's
    waits when the endpoint has no analysis server to wait through), else every tool of the endpoint but its
    State/Status attributes, plus the generic job and map tools when it has a Mapper. ``lists``: the profile's
    tool lists (the default profile's when None). load_skill is always included, the profile's not_for_models never.
    """
    lists = lists or tool_lists()
    names = set(names)
    waits = [] if has_analysis_url else list(lists.analysis_waits)
    left_out: tuple[str, ...] = ()
    if chosen:
        patterns = list(chosen)
    elif stem:
        picked, left_out = by_role(names, tools or {}, lists)
        patterns = list(dict.fromkeys(picked + list(lists.stem) + list(lists.generic) + waits))
    else:
        patterns = sorted(n for n in names if not n.endswith(("_State", "_Status")))
        if maps:
            patterns += [p for p in list(lists.generic) + waits if p not in patterns]
    patterns = [p for p in patterns if p not in lists.not_for_models]
    patterns = patterns if "load_skill" in patterns else patterns + ["load_skill"]
    return Selection(patterns, left_out, lists.max_role_tools)


def agent_tool_patterns(names: Iterable[str], has_analysis_url: bool, chosen: list[str] | None = None, lists: ToolLists | None = None,
                        *, stem: bool = False, maps: bool = False, tools: Mapping[str, Mapping] | None = None) -> list[str]:
    """The globs of ``select_agent_tools``."""
    return select_agent_tools(names, has_analysis_url, chosen, lists, stem=stem, maps=maps, tools=tools).patterns


def for_model(name: str, patterns: Iterable[str], lists: ToolLists | None = None) -> bool:
    """Whether a tool named ``name`` goes to the model under ``patterns`` (never one of the profile's not_for_models)."""
    hidden = (lists or tool_lists()).not_for_models
    return name not in hidden and any(_matches(name, p) for p in patterns)


CALL_TOOL = "call_tool"


def called_tool(name: str | None, arguments: dict | None) -> tuple[str, dict]:
    """The tool a call runs and its arguments: for call_tool, the tool it names and that tool's arguments; for any
    other tool, the tool itself. Every check that goes by a tool's name reads it through this."""
    arguments = dict(arguments or {})
    if name != CALL_TOOL:
        return str(name or ""), arguments
    inner = arguments.get("arguments")
    return str(arguments.get("name") or ""), dict(inner) if isinstance(inner, dict) else {}


def calls_in(message: object) -> list[dict]:
    """A message's tool calls, each as the tool it runs (``called_tool``): what a check reading the history goes by."""
    found = []
    for call in getattr(message, "tool_calls", None) or []:
        name, arguments = called_tool(call.get("name"), call.get("args"))
        found.append({**call, "name": name, "args": arguments})
    return found
