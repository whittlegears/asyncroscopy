"""The agent's Markdown memory: what the instrument is, lessons from past runs, and what each run did.

Kept as plain Markdown files a person can read and edit, in one folder
(``$ASYNCROSCOPY_AGENT_MEMORY``, default ``outputs/agent_memory``):

* ``stacks/<simulated|hardware>_<stack_id>/``: what one stack (an endpoint's ``stack_id`` and ``simulated``) has
  learned, kept apart so that a twin's notes and lessons never reach a real instrument, nor one stack's another:

  * ``INSTRUMENT.md``: what the stack is, its devices, limits and conventions. Seeded from its tool list on first
    use; edit it by hand. The notes the stack's MCP config names (``mcp.instrument_notes``), which endpoint_info
    serves as text, are read in its place.
  * ``LESSONS.md``: short dated lessons, one per line ("- 2026-10-28: ..."), added when a goal is not met.
  * ``experiments/<date>_<run>.md``: one page per goal run (request, goal, steps, keys produced, outcome, issues).

* ``INSTRUMENT.md``, ``LESSONS.md`` and ``experiments/`` at the top belong to no stack: only a caller that knows no
  stack reads them, and a stack says once that it does not.
* ``skills/<name>/SKILL.md``: skills learned from successful runs (``asyncroscopy.agents.learning``), for every
  stack: each is a draft until a person promotes it.

``notes_for(request)`` returns the sections most relevant to a request,
chosen with the same word matching as skills, within a character budget:
never the whole folder. Data keys, map keys and ids in the notes are replaced
by placeholders, so an agent never takes an earlier run's key for this one's.

Nothing here is reviewed before an agent reads it (unlike learned skills), so
what is written is kept small and checked: a lesson is one short line,
refused if it carries keys, ids or unsafe instructions (the learned-skill
lint), deduplicated, and LESSONS.md keeps the newest ``MAX_LESSONS``; at most
``MAX_EXPERIMENT_PAGES`` experiment pages are kept. Writes go through a
temporary file under a lock, so concurrent runs do not lose each other's lines.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from asyncroscopy import settings
from asyncroscopy.agents.catalog import ToolCatalog
from asyncroscopy.skills.registry import content_words, learned_dir

NOTES_BUDGET_CHARS = 1500  # about 400 tokens of notes per model call
MAX_EXPERIMENTS_SCANNED = 50
MAX_LESSONS = 100
MAX_LESSON_CHARS = 240
MAX_EXPERIMENT_PAGES = 200
_WRITE_LOCK = threading.Lock()
_SAID_UNSCOPED: set[tuple] = set()  # (folder, stack, simulated) already told that the top of the folder is not read


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def redact(text: str) -> str:
    """Text with data keys, map keys and request/job ids replaced by placeholders."""
    from asyncroscopy.core.names import DATA_KEY_IN_TEXT
    from asyncroscopy.agents.goals import HEX_ID, MAP_KEY

    text = MAP_KEY.sub("<an earlier map>", text)
    text = DATA_KEY_IN_TEXT.sub("<an earlier key>", text)
    return HEX_ID.sub("<an id>", text)


def memory_dir() -> Path:
    """$ASYNCROSCOPY_AGENT_MEMORY, default outputs/agent_memory (the registry looks for learned skills inside it)."""
    return learned_dir().parent


def _slug(text: str, limit: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:limit] or "run"


@dataclass
class Memory:
    root: Path
    stack: str | None = None  # the endpoint's stack_id; None: a caller that knows no stack
    simulated: bool = False  # kept with the simulated stacks (endpoint_info memory_simulated): apart from a real instrument's
    notes_source: str | None = None  # the name of the notes the stack's MCP config names (endpoint_info instrument_notes)
    notes_text: str | None = None  # their text, as the endpoint served it; None when it served none or could not read them
    notes_problem: str | None = None  # why the named notes give no text (unreadable, empty)

    @classmethod
    def from_env(cls, info: Mapping | None = None) -> Memory:
        """The memory folder of this process, for the stack an endpoint_info reply describes (``scoped``)."""
        return cls(memory_dir()).scoped(info)

    def scoped(self, info: Mapping | None) -> Memory:
        """This memory for the stack that ``info`` (an endpoint_info reply, or {stack_id, simulated, memory_simulated,
        instrument_notes}) names; unchanged when it names none. The stack is kept with the simulated ones when any of
        its devices says simulated (``memory_simulated``), so a mixed twin never writes into a real instrument's folder."""
        if not isinstance(info, Mapping) or not info.get("stack_id"):
            return self
        named = info.get("instrument_notes") if isinstance(info.get("instrument_notes"), Mapping) else None
        text = str(named.get("text") or "") if named else ""
        problem = (str(named.get("problem") or "") or ("" if text.strip() else "the file is empty")) if named else ""
        return replace(self, stack=str(info["stack_id"]), simulated=info.get("simulated") is True or info.get("memory_simulated") is True,
                       notes_source=str(named.get("source") or "instrument notes") if named else None,
                       notes_text=text if named and not problem else None, notes_problem=problem or None)

    @property
    def stack_dir(self) -> Path:
        """This stack's own folder, or the top of the memory folder for a caller that knows no stack."""
        if self.stack is None:
            return self.root
        return self.root / "stacks" / f"{'simulated' if self.simulated else 'hardware'}_{_slug(self.stack, 80)}"

    @property
    def instrument_file(self) -> Path:
        return self.stack_dir / "INSTRUMENT.md"

    @property
    def lessons_file(self) -> Path:
        return self.stack_dir / "LESSONS.md"

    @property
    def experiments_dir(self) -> Path:
        return self.stack_dir / "experiments"

    def unscoped_files(self) -> list[Path]:
        """The notes, lessons and pages at the top of the folder, which belong to no stack: not read for a stack."""
        if self.stack is None:
            return []
        return [p for p in (self.root / "INSTRUMENT.md", self.root / "LESSONS.md", self.root / "experiments") if p.exists()]

    def has_named_notes(self) -> bool:
        """Whether the stack's config, or $ASYNCROSCOPY_INSTRUMENT_NOTES, names notes: none are seeded then, even when
        the named ones cannot be read (``notes_problem`` says why), so a fault is shown and not covered by seeded notes."""
        return self.notes_source is not None or self.shared_instrument_file() is not None

    def stack_dirs(self) -> list[Path]:
        """Every stack folder this memory folder has."""
        return sorted(d for d in (self.root / "stacks").glob("*") if d.is_dir())

    def adopt_unscoped(self) -> list[Path]:
        """Move the top-level INSTRUMENT.md, LESSONS.md and experiments/ into this stack's folder; returns what moved.
        Refuses, moving nothing, when the stack is unknown or its folder already has one of them."""
        if self.stack is None:
            raise ValueError("name the stack (its stack_id) to adopt the notes into")
        pairs = [(self.root / n, self.stack_dir / n) for n in ("INSTRUMENT.md", "LESSONS.md", "experiments") if (self.root / n).exists()]
        taken = [str(target) for _source, target in pairs if target.exists()]
        if taken:
            raise ValueError(f"this stack already has {', '.join(taken)}: merge by hand; nothing was moved")
        with _WRITE_LOCK:
            self.stack_dir.mkdir(parents=True, exist_ok=True)
            for source, target in pairs:
                os.replace(source, target)
        return [target for _source, target in pairs]

    def _say_unscoped(self) -> None:
        """Once per process and folder: what at the top of the folder this stack does not read."""
        unread = self.unscoped_files()
        if not unread or (self.root, self.stack, self.simulated) in _SAID_UNSCOPED:
            return
        _SAID_UNSCOPED.add((self.root, self.stack, self.simulated))
        print(f"[memory] {', '.join(str(p) for p in unread)} belong to no stack, so they are not read for {self.stack} "
              f"({'simulated' if self.simulated else 'hardware'}); this stack's are in {self.stack_dir}: move what is true of it there",
              file=sys.stderr, flush=True)

    @property
    def skills_dir(self) -> Path:
        return self.root / "skills"

    def shared_instrument_file(self) -> Path | None:
        """A team's own instrument notes kept in their repository ($ASYNCROSCOPY_INSTRUMENT_NOTES), if set and present.

        outputs/ is not tracked by git, so a team that wants its notes versioned names a file in the repo
        (e.g. configs/instrument_notes/raman.md); it is read as well as the memory folder's, and no notes are
        seeded into the memory folder then. A stack's MCP config names its own (``mcp.instrument_notes``), which
        the endpoint serves as text (``notes_text``).
        """
        path = settings.get().instrument_notes
        return Path(path) if path and Path(path).is_file() else None

    # reading
    def _sections(self) -> list[tuple[str, str]]:
        """(source, text) chunks: the instrument notes by heading, each lesson, each experiment page's summary."""
        self._say_unscoped()
        notes = [(self.notes_source, self.notes_text)] if self.notes_text is not None else []
        notes += [(f.name, f.read_text(encoding="utf-8")) for f in (self.shared_instrument_file(), self.instrument_file) if f is not None and f.is_file()]
        chunks: list[tuple[str, str]] = []
        for source, text in notes:
            for part in re.split(r"(?m)^(?=## )", text):
                if part.strip():
                    chunks.append((source, part.strip()))
        if self.lessons_file.is_file():
            for line in self.lessons_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("- "):
                    chunks.append(("LESSONS.md", line))
        if self.experiments_dir.is_dir():
            pages = sorted(self.experiments_dir.glob("*.md"), reverse=True)[:MAX_EXPERIMENTS_SCANNED]
            for page in pages:
                head = page.read_text(encoding="utf-8")[:600]
                chunks.append((f"experiments/{page.name}", head.strip()))
        return chunks

    def notes(self, request: str, budget: int = NOTES_BUDGET_CHARS) -> list[tuple[str, str]]:
        """(source, text) of the memory most relevant to ``request``, best first, redacted, within ``budget``
        characters as notes_for writes them out ([] if none)."""
        from asyncroscopy.skills.index import rank_texts

        if not content_words(request):
            return []
        sections = self._sections()
        # Ranked with the skills' BM25, so a word few notes share counts more than one in every lesson.
        ranked = [sections[i] for i in rank_texts([text for _source, text in sections], [(request, 1.0)])]
        out: list[tuple[str, str]] = []
        used = 0
        for source, text in ranked:
            text = redact(text)
            size = len(source) + 3 + len(text)  # "[source] text"
            if used + size > budget:
                if not out:
                    out.append((source, text[: max(0, budget - len(source) - 3)]))
                break
            out.append((source, text))
            used += size + 1  # and the newline between entries
        return out

    def notes_for(self, request: str, budget: int = NOTES_BUDGET_CHARS) -> str:
        """The memory most relevant to ``request``, best first, within ``budget`` characters ("" if none)."""
        return "\n".join(f"[{source}] {text}" for source, text in self.notes(request, budget))

    # writing
    def seed_instrument(self, catalog: ToolCatalog, stem: bool = False) -> bool:
        """Write INSTRUMENT.md from what the endpoint's tools are (``catalog``, from endpoint_info) if it does not exist
        yet; ``stem``: the endpoint has an electron microscope. True if written; never from an unknown catalog."""
        if self.instrument_file.exists() or self.has_named_notes() or not catalog.known:
            self._say_unscoped()
            return False
        devices: dict[str, list[str]] = {}
        native = []
        starts: set[str] = set()
        for name in sorted(catalog.tools):
            tool = catalog.tools[name]
            if tool.device is not None:
                devices.setdefault(tool.device, []).append(tool.command or name)
                if tool.role == "job.start":
                    starts.add(tool.device)
            else:
                native.append(name)
        jobs = sorted(starts)
        lines = [
            "# Instrument",
            "",
            "Seeded from the MCP tool list" + (f" of {self.stack} ({'simulated' if self.simulated else 'hardware'})" if self.stack else "")
            + " on " + time.strftime("%Y-%m-%d") + ". Edit it: agents read the sections that match their task.",
            "",
            "## Devices",
            "",
        ]
        for device, commands in devices.items():
            shown = ", ".join(commands[:12]) + (f" and {len(commands) - 12} more" if len(commands) > 12 else "")
            lines.append(f"- {device}: {shown}")
        lines += ["", "## Jobs", ""]
        lines.append(f"- Job devices (run_job, then wait_for_job): {', '.join(jobs) or 'none'}")
        lines.append("- A long experiment is one job, not a loop of moves and acquisitions.")
        lines += [
            "",
            "## Conventions",
            "",
            "- Lengths are metres. Each command's description gives its arguments"
            + (" (a STEM stage position, for one, is [x, y, z, alpha, beta] in metres and degrees)." if stem else "."),
            "- Data are keys in Tiled; look at them with view_data (text or png).",
            "",
            "## Limits",
            "",
            "- (fill in: stage travel, field of view range, dose limits, detectors to avoid)",
            "",
            "## Tools without a device",
            "",
            f"- {', '.join(native) or 'none'}",
            "",
        ]
        with _WRITE_LOCK:
            if not self.instrument_file.exists():
                _atomic_write(self.instrument_file, "\n".join(lines))
        self._say_unscoped()
        return True

    def add_lesson(self, lesson: str) -> str:
        """Add one short dated lesson line. Returns "added", "duplicate" or "refused: why".

        Keys and ids are taken out first (a lesson is about what to do, not about one run's
        data); a lesson the learned-skill lint still refuses (unsafe advice) is not written.
        """
        from asyncroscopy.agents.learning import lint

        text = redact(" ".join(lesson.split()))[:MAX_LESSON_CHARS]
        problems = [p for p in lint(text, []) if not p.startswith("longer than")]
        if problems:
            return "refused: " + "; ".join(problems)
        line = "- " + time.strftime("%Y-%m-%d") + ": " + text
        with _WRITE_LOCK:
            existing = self.lessons_file.read_text(encoding="utf-8") if self.lessons_file.is_file() else ""
            lessons = [entry for entry in existing.splitlines() if entry.startswith("- ")]
            if any(entry.split(": ", 1)[-1] == text for entry in lessons):
                return "duplicate"
            lessons = (lessons + [line])[-MAX_LESSONS:]
            _atomic_write(self.lessons_file, "# Lessons from past runs\n\n" + "\n".join(lessons) + "\n")
        return "added"

    def record_experiment(self, run_id: str, request: str, goal: str, steps: list[str], keys: list[str], outcome: str, issues: list[str]) -> Path:
        """Write experiments/<date>_<run>.md and return its path (the oldest pages beyond MAX_EXPERIMENT_PAGES go)."""
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        path = self.experiments_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{_slug(run_id, 20)}.md"
        lines = [
            f"# {request[:120]}",
            "",
            f"- Outcome: {outcome}",
            f"- Goal: {goal}",
            f"- Keys: {', '.join(keys[:20]) or 'none'}",
            "",
            "## Steps",
            "",
            *[f"{i + 1}. {s}" for i, s in enumerate(steps[:40])],
            "",
            "## Issues",
            "",
            *([f"- {i}" for i in issues[:20]] or ["- none"]),
            "",
        ]
        with _WRITE_LOCK:
            _atomic_write(path, "\n".join(lines))
            for old in sorted(self.experiments_dir.glob("*.md"))[:-MAX_EXPERIMENT_PAGES]:
                old.unlink(missing_ok=True)
        return path
