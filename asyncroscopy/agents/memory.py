"""The agent's Markdown memory: what the instrument is, lessons from past runs, and what each run did.

Kept as plain Markdown files a person can read and edit, in one folder
(``$ASYNCROSCOPY_AGENT_MEMORY``, default ``outputs/agent_memory``):

* ``instruments/<simulated|hardware>_<stack>.md``: what one stack (an endpoint's ``stack_id``) is, its
  devices, limits and conventions. Seeded from that stack's tool list on first use; edit it by hand. A twin's
  notes are never read for a real instrument, nor one stack's for another. The notes the stack's MCP config
  names (``mcp.instrument_notes``, published as endpoint_info ``instrument_notes``) are read in their place.
  ``INSTRUMENT.md`` at the top is read only by a caller that knows no stack.
* ``LESSONS.md``: short dated lessons, one per line ("- 2026-10-28: ..."), added
  when a goal is not met.
* ``experiments/<date>_<run>.md``: one page per goal run (request, goal, steps,
  keys produced, outcome, issues).
* ``skills/<name>/SKILL.md``: skills learned from successful runs
  (``asyncroscopy.agents.learning``).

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
    simulated: bool = False  # the endpoint's simulated: a twin's notes are kept apart from a real instrument's
    notes_file: str | None = None  # the instrument notes the stack's MCP config names (endpoint_info instrument_notes)

    @classmethod
    def from_env(cls, info: Mapping | None = None) -> Memory:
        """The memory folder of this process, for the stack an endpoint_info reply describes (``scoped``)."""
        return cls(memory_dir()).scoped(info)

    def scoped(self, info: Mapping | None) -> Memory:
        """This memory for the stack that ``info`` (an endpoint_info reply, or {stack_id, simulated, instrument_notes})
        names; unchanged when it names none."""
        if not isinstance(info, Mapping) or not info.get("stack_id"):
            return self
        return replace(self, stack=str(info["stack_id"]), simulated=info.get("simulated") is True,
                       notes_file=str(info.get("instrument_notes") or "") or None)

    @property
    def instrument_file(self) -> Path:
        """The notes seeded for this stack, or INSTRUMENT.md for a caller that knows no stack."""
        if self.stack is None:
            return self.root / "INSTRUMENT.md"
        return self.root / "instruments" / f"{'simulated' if self.simulated else 'hardware'}_{_slug(self.stack, 80)}.md"

    @property
    def unscoped_instrument_file(self) -> Path:
        """INSTRUMENT.md at the top of the folder, which belongs to no stack: not read once the stack is known."""
        return self.root / "INSTRUMENT.md"

    @property
    def lessons_file(self) -> Path:
        return self.root / "LESSONS.md"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def skills_dir(self) -> Path:
        return self.root / "skills"

    def shared_instrument_file(self) -> Path | None:
        """A team's own instrument notes kept in their repository, if named and present: the ones the stack's MCP
        config names (``notes_file``), else $ASYNCROSCOPY_INSTRUMENT_NOTES.

        outputs/ is not tracked by git, so a team that wants its notes versioned names a file in the repo
        (e.g. configs/instrument_notes/raman.md); it is read as well as the memory folder's, and no notes are
        seeded into the memory folder then.
        """
        path = self.notes_file or settings.get().instrument_notes
        return Path(path) if path and Path(path).is_file() else None

    # reading
    def _sections(self) -> list[tuple[str, str]]:
        """(source, text) chunks: INSTRUMENT.md by heading, each lesson, each experiment page's summary."""
        chunks: list[tuple[str, str]] = []
        for notes in (self.shared_instrument_file(), self.instrument_file):
            if notes is not None and notes.is_file():
                text = notes.read_text(encoding="utf-8")
                for part in re.split(r"(?m)^(?=## )", text):
                    if part.strip():
                        chunks.append((notes.name, part.strip()))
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
        if self.instrument_file.exists() or self.shared_instrument_file() is not None or not catalog.known:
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
        if self.stack is not None and self.unscoped_instrument_file.is_file():
            print(f"[memory] {self.unscoped_instrument_file} names no stack, so it is not read for {self.stack}; this stack's notes "
                  f"are {self.instrument_file}: move what is true of this stack there", file=sys.stderr, flush=True)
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
