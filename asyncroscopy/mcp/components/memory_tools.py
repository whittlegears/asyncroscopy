"""The agent memory this endpoint keeps (asyncroscopy.agents.memory), for agent programs: notes_for.

An app that runs its own agent against this endpoint reads the same instrument notes, lessons and
experiment summaries as asyncroscopy's own agents, so what the instrument has learned reaches every agent.
Read only: nothing here writes the memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastmcp.tools import tool

from asyncroscopy.core.names import devices_of_kind

if TYPE_CHECKING:
    from asyncroscopy.mcp.mcp_server import MCPServer, ServerConfig

# The most a caller may ask for, so one call cannot read the whole folder out.
MAX_BUDGET_CHARS = 4000


class MemoryTools:
    def __init__(self, server: MCPServer, cfg: ServerConfig) -> None:
        self.server = server

    def natives(self) -> list:
        return [self.notes_for]

    @tool(annotations={"readOnlyHint": True})
    def notes_for(self, request: str, budget: int = 1500) -> dict[str, Any]:
        """For agent programs, not models: this instrument's notes most relevant to a request, chosen as
        asyncroscopy's own agents choose them. Sources: this stack's instrument notes by section (the file
        mcp.instrument_notes names, else the ones seeded for this stack_id), LESSONS.md one lesson each,
        experiments/<page> summaries. Data keys and ids are replaced by placeholders. budget: characters, at
        most 4000. Returns notes ([{source, text}], best first) and text (them written out, "" if none), and problem
        when the notes the config names cannot be read or are empty."""
        from asyncroscopy.agents.catalog import ToolCatalog
        from asyncroscopy.agents.memory import Memory

        # This stack's notes only: a twin's are never read for a real instrument, nor one stack's for another.
        served = self.instrument_notes()
        memory = Memory.from_env({"stack_id": self.server.stack_id, "simulated": self.server.stack_simulated(),
                                  "memory_simulated": self.server.memory_simulated(), "instrument_notes": served})
        # An instrument no agent has run on yet still has notes to give: notes seeded from this endpoint's own tools,
        # as an agent's first run would (never over a person's edits or a team's shared notes).
        if not memory.instrument_file.exists() and not memory.has_named_notes():
            try:
                info = self.server.discovery.endpoint_info()
                memory.seed_instrument(ToolCatalog.from_info(info), stem=bool(devices_of_kind(info, "stem")))
            except Exception:  # noqa: BLE001 - notes are a help; a seeding fault must not fail the call
                pass
        found = memory.notes(request, max(0, min(int(budget), MAX_BUDGET_CHARS)))
        reply = {"notes": [{"source": source, "text": text} for source, text in found],
                 "text": "\n".join(f"[{source}] {text}" for source, text in found)}
        if memory.notes_problem:  # the config names notes that give no text: say so, and seed nothing in their place
            reply["problem"] = f"the instrument notes {memory.notes_source} that mcp.instrument_notes names were not read: {memory.notes_problem}"
        return reply

    def instrument_notes(self) -> dict[str, str] | None:
        """The notes file mcp.instrument_notes names, read now on this machine, as {source, text} (endpoint_info serves
        it so an agent elsewhere reads the text, not a path); None when the config names none."""
        path = self.server.config.instrument_notes
        if not path:
            return None
        try:
            return {"source": Path(path).name, "text": Path(path).read_text(encoding="utf-8")}
        except OSError as exc:
            return {"source": Path(path).name, "text": "", "problem": f"{type(exc).__name__}: {exc}"}


def register(server: MCPServer, cfg: ServerConfig) -> MemoryTools:
    return MemoryTools(server, cfg)
