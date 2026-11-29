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

KEEP_SHARE = 0.5  # find_tools keeps a match only when it scores at least this share of the best match


class Discovery:
    def __init__(self, server: MCPServer, cfg: ServerConfig) -> None:
        self.server = server
        self.urls = cfg.urls
        self.agent_profile = cfg.agent_profile  # the profile whose tool selection endpoint_info reports. None means the default profile.

    def natives(self) -> list:
        return [self.endpoint_info, self.action_space, self.find_tools, self.call_tool]

    def agent_tool_globs(self) -> list[str]:
        """The globs of the tools a model is given here (the agent profile's selection), by what the discovered devices are, not their names."""
        from asyncroscopy.mcp.agent_tools import agent_tool_patterns, tool_lists

        devices = self.server.devices.values()
        return agent_tool_patterns(self.server.tool_names(), bool(self.urls["analysis"]), lists=tool_lists(self.agent_profile),
                                   stem=any(d.stem for d in devices), maps=any(d.envelope and d.dev_class == "Mapper" for d in devices))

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
        return {
            "role": server.endpoint_role,
            "stack_id": server.stack_id,
            # Draft workflows only run where this is true.
            "simulated": simulated,
            "urls": dict(self.urls),
            "command_timeout_s": server.command_timeout_s,
            "job_devices": server.jobs.devices(),
            "device_kinds": self.device_kinds(),
            "job_limits": server.jobs.job_limits,
            "risks": {name: t.risk for name, t in sorted(tools.items())},
            **({"permission_groups": groups} if agent else {}),
            # What each tool is, so an agent program never guesses from a tool's name.
            "tools": {name: {"device": t.device, "command": t.command, "role": t.action_role, "risk": t.risk, "acts": t.acts,
                             **({"permission": permissions[name]} if name in permissions else {})}
                      for name, t in sorted(tools.items())},
            # The general agent's own tool selection, so other harnesses can match it.
            "agent_tools": self.agent_tool_globs(),
            # The tools call_tool runs for this caller; a client resolves call_tool calls to these only.
            "call_tool_reaches": self.call_tool_reaches(),
            # Devices whose declarations could not be read: only the operator endpoint offers more than State and Status.
            "devices_without_hints": sorted(p for p, d in server.devices.items() if d.hints_unreadable),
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
        tool's name or description; the best matches come first, and a tool needs only one of the words. An empty
        query lists the tools by name, up to limit. Each match has its description and its arguments. Run one with call_tool."""
        server = self.server
        query = query.strip().lower()
        words = {w for w in re.split(r"[\W_]+", query) if w}
        tools = []
        for name in self.call_tool_reaches():
            registered = server.registered[name]
            description = (registered.description or "").strip()
            # The exact name, or the bare command without its device prefix: the descriptor's, else a name ending in "_<query>"
            command = (getattr(server.descriptors.get(name), "command", None) or "").lower()
            exact = bool(query) and (query in (name.lower(), command) or ("_" in query and name.lower().endswith("_" + query)))
            tokens = set(re.split(r"[\W_]+", f"{name} {description}".lower()))
            tools.append((name, registered, description, tokens, set(re.split(r"[\W_]+", name.lower())), exact))
        has = lambda word, tokens: any(t.startswith(word) for t in tokens)  # whole words or word prefixes ("valve" finds "valves")
        df = {w: sum(has(w, t[3]) for t in tools) for w in words}
        # A word that more than half of the tools have tells nothing about which one is meant ("the", "set" on most
        # instruments), so it is left out, unless every word is such a word. The others count log((N + 1) / df), the
        # inverse document frequency of text search: a rare word counts much more than a common one.
        telling = {w for w in words if df[w] <= len(tools) / 2} or words
        weight = {w: math.log((len(tools) + 1) / max(1, df[w])) for w in telling}
        ranked = []
        for name, registered, description, tokens, name_tokens, exact in tools:
            found = [w for w in telling if has(w, tokens)]
            if words and not found and not exact:
                continue
            ranked.append(((exact, sum(weight[w] for w in found), len(found), sum(has(w, name_tokens) for w in found)), name, registered, description))
        ranked.sort(key=lambda r: r[0], reverse=True)  # the exact name first, then the score, then more words, then words in the name
        best = max((r[0][1] for r in ranked), default=0.0)
        ranked = [r for r in ranked if r[0][0] or r[0][1] >= KEEP_SHARE * best]
        matches = [{"name": name, "description": description.splitlines()[0][:300] if description else "",
                    "arguments": sorted((registered.parameters or {}).get("properties", {}))}
                   for _, name, registered, description in ranked]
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
