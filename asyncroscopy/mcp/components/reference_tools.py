"""Reference values for models: the `reference` tool (asyncroscopy.data.reference).

X-ray emission lines and EELS edge onsets come from pyTEMlib, the tables view_data names EDS peaks with; a lab adds
its own values as CSV tables (asyncroscopy/agents/context/README.md). Read only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools import tool

if TYPE_CHECKING:
    from asyncroscopy.mcp.mcp_server import MCPServer, ServerConfig


class ReferenceTools:
    def __init__(self, server: MCPServer, cfg: ServerConfig) -> None:
        self.server = server

    def natives(self) -> list:
        return [self.reference]

    @tool(annotations={"readOnlyHint": True})
    def reference(self, element: str = "", energy_ev: float | None = None, tolerance_ev: float = 0.0, query: str = "") -> dict[str, Any]:
        """Look up a reference value instead of recalling it: X-ray line energies (EDS), EELS edge onsets, and the
        lab's own tables (lattice constants, peak positions, limits). Examples: element="Fe" for all its lines and
        edges; element="Fe", query="L3" for its L3 edge; energy_ev=6400 for what lies near 6.4 keV; query="silicon
        lattice" for a lab table. tolerance_ev: how far from energy_ev (default 1%, at least 10 eV). Every value
        comes with its source: cite it. No rows means there is no reference for it here."""
        from asyncroscopy.data.reference import MAX_ROWS, lookup

        if not element.strip() and energy_ev is None and not query.strip():
            raise ToolError("give an element, an energy_ev or a query")
        rows, problems = lookup(element, energy_ev, tolerance_ev, query)
        shown = rows[:MAX_ROWS]
        text = "\n".join(r.text() for r in shown) or "No reference value matches. Say that you have no reference for it; do not give one from memory."
        if len(rows) > len(shown):
            text += f"\n({len(rows) - len(shown)} more; narrow it with query or tolerance_ev)"
        return {"rows": [r.__dict__ for r in shown], "more": len(rows) - len(shown), "text": text, "problems": problems}


def register(server: MCPServer, cfg: ServerConfig) -> ReferenceTools:
    return ReferenceTools(server, cfg)
