"""What each tool of the instrument endpoint is, as the MCP server decided it at discovery.

Agent programs read it once per run from ``endpoint_info`` (its ``tools``: device, command, canonical
role, risk, whether it acts), through the MCP client (``AgentConfig.catalog``), and never guess from a
tool's name. A tool the catalog does not list is not one of the instrument endpoint's (an analysis
server tool, or a name a model made up): it is no instrument action and carries no risk here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# The action category for each canonical role.
_CATEGORIES = {
    "acquire.image": "acquire", "acquire.spectrum": "acquire", "acquire.other": "acquire",
    "stage.move": "move",
    "probe.approach": "probe", "probe.retract": "probe", "probe.feedback": "probe",
    "beam.blank": "beam", "beam.unblank": "beam", "beam.place": "beam",
    "optics.focus": "settings", "optics.fov": "settings", "optics.shift": "move",
    # Its own category, which no request wording allows: a corrector change is flagged unless a goal lists it.
    "optics.aberration": "aberration",
    "detector.setup": "settings", "setting.set": "settings",
    "job.run": "job", "job.reserve": "job", "job.revise": "job", "job.hold": "job", "job.start": "job", "job.step": "job",
    "job.status": "job", "job.abort": "job", "job.results": "job", "job.release": "job",
}


@dataclass(frozen=True)
class ToolInfo:
    """One tool: its device prefix and command (None for a native tool), canonical role, risk, and whether it acts."""

    name: str
    device: str | None
    command: str | None
    role: str
    risk: str
    acts: bool


class ToolCatalog:
    """The instrument endpoint's tools by name. ``known``: it came from the endpoint (an empty catalog knows nothing)."""

    def __init__(self, tools: Iterable[ToolInfo] = (), known: bool = True, job_limits: Mapping | None = None,
                 call_tool_reaches: Iterable[str] = ()) -> None:
        self.tools = {t.name: t for t in tools}
        self.known = known
        self.job_limits = {str(k): v for k, v in (job_limits or {}).items() if v is not None}  # endpoint_info's job_limits
        self.call_tool_reaches = frozenset(call_tool_reaches)  # the tools the endpoint's call_tool runs for this caller

    @classmethod
    def unknown(cls) -> ToolCatalog:
        """A catalog for a run without an endpoint to ask: nothing is an instrument action, no risk is known."""
        return cls((), known=False)

    @classmethod
    def from_info(cls, info: Mapping) -> ToolCatalog:
        """From an ``endpoint_info`` reply ({} or one without ``tools``: an unknown catalog)."""
        raw = info.get("tools") if isinstance(info, Mapping) else None
        if not isinstance(raw, Mapping) or not raw:
            return cls.unknown()
        limits, reaches = info.get("job_limits"), info.get("call_tool_reaches")
        return cls((ToolInfo(name=str(name), device=t.get("device"), command=t.get("command"), role=str(t.get("role") or "other"),
                             risk=str(t.get("risk") or "high"), acts=bool(t.get("acts", True)))
                    for name, t in raw.items() if isinstance(t, Mapping)), job_limits=limits if isinstance(limits, Mapping) else None,
                   call_tool_reaches=[str(n) for n in reaches] if isinstance(reaches, list) else ())

    def get(self, name: str) -> ToolInfo | None:
        return self.tools.get(name)

    def risk(self, name: str) -> str | None:
        """The tool's risk ("low" or "high", as the endpoint reports it); None for a tool the endpoint does not offer."""
        tool = self.tools.get(name)
        return tool.risk if tool is not None else None

    def device(self, name: str) -> str | None:
        """The device prefix of a device command; None for a native tool or one the endpoint does not offer."""
        tool = self.tools.get(name)
        return tool.device if tool is not None else None

    def role(self, name: str) -> str | None:
        tool = self.tools.get(name)
        return tool.role if tool is not None else None

    def is_device_tool(self, name: str) -> bool:
        return self.device(name) is not None

    def category(self, name: str) -> str:
        """What kind of instrument action a tool is: job, acquire, move, probe, beam, settings, or other.
        Only device commands and run_job are instrument actions; reads, stops and anything unknown are other."""
        tool = self.tools.get(name)
        if tool is None or (tool.device is None and tool.role != "job.run"):
            return "other"
        return _CATEGORIES.get(tool.role, "other")

    def device_names(self) -> set[str]:
        return {t.name for t in self.tools.values() if t.device is not None}
