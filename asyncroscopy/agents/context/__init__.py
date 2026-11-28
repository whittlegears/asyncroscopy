"""What an agent is told, and where each part is edited: see README.md beside this file.

``python -m asyncroscopy.agents.context show "<request>"`` prints what a request brings into the model's context
and the file each part came from; ``python -m asyncroscopy.agents.context check`` reports files it cannot use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Part:
    """One piece of context: what it is, the files it came from, and its text."""

    channel: str
    files: list[str]
    text: str
    notes: list[str] = field(default_factory=list)


def gather(request: str, notes_budget: int = 1500) -> list[Part]:
    """What a request brings in, as asyncroscopy's skills_for, notes_for and reference choose it (no endpoint needed:
    skills are matched as if the model held every tool a skill names)."""
    from asyncroscopy.agents.memory import Memory
    from asyncroscopy import settings
    from asyncroscopy.data.reference import lookup, read_tables, table_dirs
    from asyncroscopy.skills.registry import list_skills, select_skills, skills_text

    skills = list_skills()
    every_tool = {t for s in skills for t in (*s.tools, *s.requires)}
    chosen = select_skills(request, every_tool, every_tool)
    text, cut = skills_text([s.name for s in chosen], every_tool)
    warn = [] if settings.get().skills else ["skills are off on this endpoint (ASYNCROSCOPY_SKILLS): it serves none"]
    warn += [f"too long to fit, offered through load_skill: {', '.join(cut)}"] if cut else []
    parts = [Part("skills (matched to the request)", [str(s.path) for s in chosen], text, warn)]

    memory = Memory.from_env()
    files = [str(p) for p in (memory.shared_instrument_file(), memory.instrument_file, memory.lessons_file) if p is not None and p.is_file()]
    found = memory.notes(request, notes_budget)
    parts.append(Part("instrument notes (matched to the request)", files, "\n".join(f"[{s}] {t}" for s, t in found),
                      [] if files else [f"no notes yet: write {memory.instrument_file}"]))

    words = [w for w in request.replace(",", " ").split() if w[:1].isupper() and len(w) <= 2 and w.isalpha()]
    rows = [r for w in words for r in lookup(w)[0]][:12]
    problems = read_tables()[1]
    parts.append(Part("reference tool (only when the model calls it; shown for element symbols in the request)",
                      [str(d) for d in table_dirs()], "\n".join(r.text() for r in rows), problems))
    return parts


def check() -> list[str]:
    """Problems an editor can fix: skills that cannot be used, reference rows that are not served."""
    from asyncroscopy.data.reference import read_tables
    from asyncroscopy.skills.registry import list_skills

    problems = [f"skill {s.name} ({s.path}): {s.problem}" for s in list_skills() if s.problem and not s.off]
    return problems + read_tables()[1]


def where() -> list[tuple[str, Path | None]]:
    """The folders and files an editor may change, as this process resolves them."""
    from asyncroscopy import settings
    from asyncroscopy.agents.memory import Memory, memory_dir
    from asyncroscopy.data.reference import table_dirs
    from asyncroscopy.skills.registry import skill_dirs

    memory = Memory.from_env()
    return [*(("skills", d) for d in skill_dirs()), ("instrument notes (team)", memory.shared_instrument_file()),
            ("instrument notes", memory.instrument_file), ("lessons", memory.lessons_file),
            ("reference tables", memory_dir() / "reference"),
            ("reference tables (team)", Path(settings.get().reference_tables) if settings.get().reference_tables else None),
            *(("reference tables in use", d) for d in table_dirs())]
