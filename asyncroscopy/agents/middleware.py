"""The middleware an agent graph wraps its model in, built from the profile's list (``AgentConfig.middleware``)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from asyncroscopy.agents.catalog import ToolCatalog
from asyncroscopy.agents.claims import ClaimCheckMiddleware
from asyncroscopy.agents.guards import CallToolMiddleware, EmptyReplyMiddleware, JobWaitMiddleware, UserWordsMiddleware
from asyncroscopy.agents.profile import AgentProfile
from asyncroscopy.agents.skill_middleware import SkillMiddleware


def build_middleware(names: Iterable[str], *, prompt: str, tool_names: set[str], offered: set[str], tools: list,
                     memory: Callable | None = None, num_ctx: int = 8192, deadline: float | None = None,
                     claim_check: bool | None = None, catalog: ToolCatalog | None = None,
                     profile: AgentProfile | None = None, every: list | None = None) -> list[Any]:
    """One middleware per name, in order (the first wraps the rest), after the one that always comes first: a call_tool
    call runs as the tool it names (``CallToolMiddleware``), so every check here sees the real tool. ``tool_names``: the
    model's tools; ``offered``: every tool of the endpoint; ``tools``: the LangChain tools (job_wait calls wait_for_job);
    ``every``: the LangChain tools a call_tool call may be run as, of those the catalog says call_tool reaches (``tools`` when None);
    ``catalog``: what the endpoint's tools are (the claim check knows from it which calls acquire or move);
    ``memory``: ``Memory.notes_for``, given the profile's notes budget; ``profile``: the agent profile, whose
    skill limits and tool gates the skills middleware applies (none of either when None)."""
    limits = profile.skills if profile is not None else None
    gates = profile.tool_gates if profile is not None else ()
    notes = memory
    if memory is not None and limits is not None:
        def notes(request: str) -> str:
            return memory(request, limits.notes_chars)
    makers: dict[str, Callable[[], Any]] = {
        # Puts matching skills and memory notes in the system prompt.
        "skills": lambda: SkillMiddleware(prompt, tool_names, offered, memory=notes, num_ctx=num_ctx, limits=limits, gates=gates),
        # Holds a run_job map plan to the user's words: no dose limit they never stated, the whole sample when asked.
        "user_words": lambda: UserWordsMiddleware(tools, job_limits=(catalog.job_limits if catalog is not None else {})),
        # Makes a job of any length cost one tool round.
        "job_wait": lambda: JobWaitMiddleware(tools, deadline=deadline),
        "empty_reply": EmptyReplyMiddleware,
        # Last by default, so it wraps the model call itself and checks the final answer against the run's tool calls.
        "claim_check": lambda: ClaimCheckMiddleware(tool_names, enabled=claim_check, catalog=catalog),
    }
    unknown = [n for n in names if n not in makers]
    if unknown:
        raise ValueError(f"unknown middleware {unknown}; known: {list(makers)}")
    return [CallToolMiddleware(every if every is not None else tools, catalog), *(makers[name]() for name in names)]
