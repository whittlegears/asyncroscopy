"""What this endpoint offers, for models and for agent programs: find_tools, call_tool, endpoint_info, action_space.

All four read the tool descriptors built at discovery (``asyncroscopy.mcp.descriptors``).
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult, tool

if TYPE_CHECKING:
    from asyncroscopy.mcp.mcp_server import MCPServer, ServerConfig

# When the best match has a query word in its name or role, find_tools drops the matches found in prose only below
# KEEP_SHARE of its score, or below COVER_SHARE when they have a query word the best one lacks.
KEEP_SHARE = 0.5
COVER_SHARE = 0.25
MIN_QUERY_WORD = 3  # shorter query words ("a", "in", "of") find almost every tool, so find_tools leaves them out
MIN_STEM = 4  # a word matches a longer one that it begins, or that begins it, only from this length ("blank" in "blanking")
SUFFIXES = ("ing", "es", "ed", "s", "e")  # English endings taken off before words are compared ("imaging", "image": "imag")
# What a query word found in each part of a tool counts, times the word's weight: a name says what the tool is, its
# canonical role (and the role's description) says it for every instrument, its description is prose about much else.
FIELD_WEIGHTS = {"name": 2.0, "role": 1.0, "description": 0.5}


def _words(text: str) -> set[str]:
    return {stem(t) for t in re.split(r"[\W_]+", text.lower()) if t}


def stem(word: str) -> str:
    """``word`` without one English ending, when at least three letters stay."""
    return next((word[: -len(end)] for end in SUFFIXES if word.endswith(end) and len(word) - len(end) >= 3), word)


def _has(word: str, tokens: set[str]) -> bool:
    """Whether a stemmed query word is among a tool's stemmed words, or begins one, or one begins it (both from MIN_STEM)."""
    return word in tokens or any(min(len(word), len(t)) >= MIN_STEM and (t.startswith(word) or word.startswith(t)) for t in tokens)


class Discovery:
    def __init__(self, server: MCPServer, cfg: ServerConfig) -> None:
        self.server = server
        self.urls = cfg.urls
        self.agent_profile = cfg.agent_profile  # the profile whose tool selection endpoint_info reports. None means the default profile.

    def natives(self) -> list:
        return [self.endpoint_info, self.action_space, self.find_tools, self.call_tool]

    def agent_tool_selection(self, tools: dict[str, dict] | None = None):
        """The tools a model is given here (the agent profile's selection), by what the discovered devices and their
        tools are (each tool's role), not their names. ``tools``: endpoint_info's tools, when already built."""
        from asyncroscopy.mcp.agent_tools import select_agent_tools, tool_lists

        devices = self.server.devices.values()
        return select_agent_tools(self.server.tool_names(), bool(self.urls["analysis"]), lists=tool_lists(self.agent_profile),
                                  stem=any(d.stem for d in devices), maps=any(d.envelope and d.dev_class == "Mapper" for d in devices),
                                  tools=self.tool_facts() if tools is None else tools)

    def agent_tool_globs(self) -> list[str]:
        """The globs of the tools a model is given here (``agent_tool_selection``)."""
        return self.agent_tool_selection().patterns

    def tool_facts(self, permissions: dict[str, str] | None = None) -> dict[str, dict]:
        """What each tool is, as endpoint_info reports it: device, command, canonical role, risk, acts, and the permission."""
        permissions = permissions or {}
        return {name: {"device": t.device, "command": t.command, "role": t.action_role, "risk": t.risk, "acts": t.acts,
                       **({"permission": permissions[name]} if name in permissions else {})}
                for name, t in sorted(self.server.descriptors.items())}

    def device_kinds(self) -> dict[str, list[str]]:
        """Each device's kinds, as discovery found them: stem, probe, envelope (runs jobs), map (a Mapper), stage (moves one)."""
        server = self.server
        moves = {t.device for t in server.descriptors.values() if not t.native and t.action_role == "stage.move"}
        found = {}
        for prefix, device in sorted(server.devices.items()):
            kinds = device.kinds()
            if device.envelope and device.dev_class == "Mapper":
                kinds.add("map")
            if prefix in moves:
                kinds.add("stage")
            found[prefix] = sorted(kinds)
        return found

    @tool()
    def endpoint_info(self) -> dict[str, Any]:
        """For agent programs, not models: each tool's risk and what it is (tools: its
        device, command, canonical role, risk, whether it acts and, on the agent endpoint, its permission), the job
        devices, each device's kinds, the other endpoints (urls), and agent_tools: globs of the tools (here and on the
        analysis server) to give a model."""
        server = self.server
        tools = server.descriptors
        simulated = server.stack_simulated()
        agent = server.endpoint_role == "agent"
        permissions, groups = server.permissions.effective() if agent else ({}, {})
        facts = self.tool_facts(permissions)
        selection = self.agent_tool_selection(facts)
        return {
            "role": server.endpoint_role,
            "stack_id": server.stack_id,
            # Draft workflows only run where this is true.
            "simulated": simulated,
            # Whether the agent memory keeps this stack's notes and lessons with the simulated ones: any device says
            # simulated true, so a mixed twin never writes into a real instrument's folder.
            "memory_simulated": server.memory_simulated(),
            # The instrument notes this stack's config names (mcp.instrument_notes), as {source, text}: agents read this
            # text in place of notes seeded for the stack; None when it names none.
            "instrument_notes": server.memory.instrument_notes(),
            "urls": dict(self.urls),
            "command_timeout_s": server.command_timeout_s,
            "job_devices": server.jobs.devices(),
            "device_kinds": self.device_kinds(),
            "job_limits": server.jobs.job_limits,
            "risks": {name: t.risk for name, t in sorted(tools.items())},
            **({"permission_groups": groups} if agent else {}),
            # What each tool is, so an agent program never guesses from a tool's name.
            "tools": facts,
            # The general agent's own tool selection, so other harnesses can match it: tool-name globs, the device
            # tools chosen by role given by exact name.
            "agent_tools": selection.patterns,
            # Tools the agent profile's role cap left out of agent_tools (find_tools and call_tool still reach them).
            "agent_tools_warnings": selection.warnings(),
            # The tools call_tool runs for this caller; a client resolves call_tool calls to these only.
            "call_tool_reaches": self.call_tool_reaches(),
            # Devices that declare nothing the bridge can read (an older server without action_hints, or hints that could
            # not be read): their risks, roles and limits come from the name rules and the MCP config.
            "devices_without_hints": sorted(p for p, d in server.devices.items() if d.hints_unreadable or not d.serves_hints),
            # Of those, the ones whose hints could not be read: only the operator endpoint offers more than State and Status.
            "devices_hints_unreadable": sorted(p for p, d in server.devices.items() if d.hints_unreadable),
            "discovery_warnings": list(server.discovery_warnings),
        }

    @tool()
    def action_space(self) -> dict[str, Any]:
        """For agent programs, not models: what can be controlled and observed here. Every tool with its
        canonical role (stage.move, acquire.image, ...; the same on every instrument whatever the command is
        called), arguments with units and ranges, risk and whether it acts or only observes; the readable
        state; each job device's plan schema and example; and which instruments are STEM, probe or job devices."""
        from asyncroscopy.mcp.action_space import build

        return build(self.server)

    def hidden_from_models(self) -> set[str]:
        """The tools find_tools and call_tool never reach: themselves and the agent profile's not_for_models, which a model
        must not get by searching for them."""
        from asyncroscopy.mcp.agent_tools import CALL_TOOL, tool_lists

        return {"find_tools", CALL_TOOL, *tool_lists(self.agent_profile).not_for_models}

    def call_tool_reaches(self) -> list[str]:
        """The tools find_tools lists and call_tool runs for the current caller. endpoint_info reports them, so a client
        that runs a call_tool call as the tool it names (asyncroscopy.agents.guards.CallToolMiddleware) never resolves
        one call_tool would refuse."""
        hidden = self.hidden_from_models()
        return sorted(n for n in self.server.registered if n not in hidden and self.server.may_call(n))

    @tool()
    def find_tools(self, query: str = "", limit: int = 10) -> dict[str, Any]:
        """Every tool this instrument offers, including ones not in your tool list. query: words to look for in a
        tool's name, description or canonical role (acquire.spectrum, ...); the best matches come first, and a tool needs
        only one of the words. An empty
        query lists the tools by name, up to limit. Each match has its description and its arguments. Run one with call_tool."""
        from asyncroscopy.core.names import ROLES

        server = self.server
        query = query.strip().lower()
        raw = [w for w in re.split(r"[\W_]+", query) if w]
        words = {stem(w) for w in raw if len(w) >= MIN_QUERY_WORD}
        # The initials of 2 to 4 query words in a row, as a name abbreviates them ("field of view": fov); kept below
        # when a tool's name has that word.
        initials = {"".join(w[0] for w in raw[i:i + n]) for n in (2, 3, 4) for i in range(len(raw) - n + 1)}
        tools = []
        for name in self.call_tool_reaches():
            registered = server.registered[name]
            description = (registered.description or "").strip()
            # The exact name, or the bare command without its device prefix: the descriptor's, else a name ending in "_<query>"
            descriptor = server.descriptors.get(name)
            command = (getattr(descriptor, "command", None) or "").lower()
            exact = bool(query) and (query in (name.lower(), command) or ("_" in query and name.lower().endswith("_" + query)))
            # The role the descriptor gives (declared, else action_roles.role_for at discovery) finds a tool whose own
            # name and text lack the word, as on an older server ("spectrum" finds an EELS acquisition).
            role = getattr(descriptor, "action_role", "") or ""
            fields = {"name": _words(name), "role": _words(f"{role} {ROLES.get(role, '')}"), "description": _words(description)}
            tools.append((name, registered, description, fields, exact, _words(command or name)))
        words |= {a for a in initials if len(a) >= MIN_QUERY_WORD and any(a in t[3]["name"] for t in tools)}
        df = {w: sum(any(_has(w, part) for part in t[3].values()) for t in tools) for w in words}
        # A word that more than half of the tools have tells nothing about which one is meant ("the", "set" on most
        # instruments), so it is left out, unless every word is such a word. The others count log((N + 1) / df), the
        # inverse document frequency of text search: a rare word counts much more than a common one.
        telling = {w for w in words if df[w] <= len(tools) / 2} or words
        weight = {w: math.log((len(tools) + 1) / max(1, df[w])) for w in telling}
        ranked = []
        for name, registered, description, fields, exact, command_words in tools:
            where = {w: [f for f, part in fields.items() if _has(w, part)] for w in telling}
            found = [w for w in telling if where[w]]
            if words and not found and not exact:
                continue
            score = sum(weight[w] * FIELD_WEIGHTS[f] for w in found for f in where[w])
            named = any({"name", "role"} & set(where[w]) for w in found)  # a word found in the name or role
            # Between equal scores, the tool whose command has fewer words the query lacks ("spectrum": acquire_spectrum
            # before acquire_spectrum_image).
            extra = sum(not any(_has(c, {w}) for w in telling) for c in command_words)
            ranked.append(((exact, score, len(found), -extra), named, set(found), name, registered, description))
        ranked.sort(key=lambda r: r[0], reverse=True)  # the exact name first, then the score, then more words, then fewer extra
        if ranked and ranked[0][1]:
            # The best match's lead comes from its name or role, not prose. Drop matches found in prose only, unless they
            # are close (KEEP_SHARE) or have a query word the best one lacks (from COVER_SHARE): another part of the question.
            best = ranked[0]
            ranked = [r for r in ranked if r[0][0] or r[1] or r[0][1] >= KEEP_SHARE * best[0][1] or (r[2] - best[2] and r[0][1] >= COVER_SHARE * best[0][1])]
        matches = [{"name": name, "description": description.splitlines()[0][:300] if description else "",
                    "arguments": sorted((registered.parameters or {}).get("properties", {}))}
                   for _key, _named, _found, name, registered, description in ranked]
        shown = max(1, int(limit))
        return {"count": len(matches), "tools": matches[:shown],
                **({"note": f"{len(matches) - shown} more: narrow the query"} if len(matches) > shown else {})}

    @tool()
    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Run any tool this instrument offers by name (find one with find_tools), with its arguments as an object."""
        if name in self.hidden_from_models():
            raise ToolError(f"{name} cannot be run through call_tool: it is for agent programs and people, not models")
        registered = self.server.registered.get(name)
        if registered is None:
            raise ToolError(f"no tool {name!r} here; find_tools lists what this instrument offers")
        if name not in self.call_tool_reaches():
            raise ToolError(f"{name} refused: your token does not grant the role it needs")
        return await registered.run(dict(arguments or {}))


def register(server: MCPServer, cfg: ServerConfig) -> Discovery:
    return Discovery(server, cfg)
