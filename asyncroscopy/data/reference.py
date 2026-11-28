"""Reference values an agent may cite: X-ray emission lines and EELS edge onsets from pyTEMlib, and a lab's own tables.

The `reference` tool (asyncroscopy.mcp.components.reference_tools) answers from here, and EDS peak naming
(asyncroscopy.data.kinds.eds) reads the same X-ray lines, so a value the model looks up is the value view_data
names peaks with.

A lab's own tables are CSV files: every file in the agent memory folder's ``reference/`` and in
$ASYNCROSCOPY_REFERENCE_TABLES. Each needs a header row and a ``source`` column; asyncroscopy/agents/context/README.md
says how to write one. Files are read on each call, so an edit needs no restart.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PYTEMLIB_SOURCE = "pyTEMlib"
# Below this an onset in pyTEMlib's tables is a valence level, not a core-loss edge (Fe M4,5 is listed at 3.6 eV).
MIN_EDGE_ONSET_EV = 10.0
# Most rows one answer gives, so a broad question cannot flood a small model's context.
MAX_ROWS = 12

# The Siegbahn names people and models use for the common lines (pyTEMlib names lines by their IUPAC levels).
SIEGBAHN = {
    "K-L3": "Kα1", "K-L2": "Kα2", "K-M3": "Kβ1", "K-M2": "Kβ3", "K-N3": "Kβ2",
    "L3-M5": "Lα1", "L3-M4": "Lα2", "L2-M4": "Lβ1", "L3-N5": "Lβ2", "L2-N4": "Lγ1", "L3-M1": "Lℓ", "L2-M1": "Lη",
    "M5-N7": "Mα1", "M5-N6": "Mα2", "M4-N6": "Mβ", "M3-N5": "Mγ",
}
EDGE_KEY = re.compile(r"[KLMNO]\d?")


@dataclass(frozen=True)
class Row:
    """One reference value. ``kind`` is "X-ray line", "EELS edge" or a lab table's name."""

    element: str
    kind: str
    name: str
    energy_ev: float | None
    source: str
    detail: str = ""

    def text(self) -> str:
        energy = f" {self.energy_ev:.1f} eV" if self.energy_ev is not None else ""
        detail = f", {self.detail}" if self.detail else ""
        return f"{self.element} {self.name} ({self.kind}){energy}{detail} [{self.source}]".replace("  ", " ")


def _sections() -> dict:
    try:
        from pyTEMlib import xrpa_x_sections
    except ImportError:
        return {}
    return xrpa_x_sections.x_sections


@lru_cache(maxsize=1)
def xray_lines() -> tuple[tuple[float, str, float], ...]:
    """(energy eV, "Fe K-L3", weight) for the X-ray lines in pyTEMlib's tables, down to 1% of their family's
    strongest: a Pt particle's L3-M1 and L2-N4 peaks (weights 0.06 and 0.08) were left unnamed at 10%."""
    out = []
    for entry in _sections().values():
        for line, info in (entry.get("lines") or {}).items():
            if float(info.get("weight", 0)) >= 0.01 and 100.0 <= float(info["position"]) <= 40000.0:
                out.append((float(info["position"]), f"{entry['name']} {line}", float(info["weight"])))
    return tuple(sorted(out))


@lru_cache(maxsize=1)
def lines_by_element() -> dict[str, list[tuple[float, str, float]]]:
    out: dict[str, list[tuple[float, str, float]]] = {}
    for energy, name, weight in xray_lines():
        element, line = name.split(" ", 1)
        out.setdefault(element, []).append((energy, line, weight))
    return out


@lru_cache(maxsize=1)
def eels_edges() -> tuple[tuple[float, str, str], ...]:
    """(onset eV, element, edge) for the core-loss edges in pyTEMlib's tables, sorted by onset.

    Two kinds of entry are left out: onsets under MIN_EDGE_ONSET_EV, and onsets out of order. An edge's onset rises
    with Z, so for each edge only the longest run of elements whose onsets rise is kept; the fewest entries are
    dropped (pyTEMlib lists Cs K at 40443 eV, above Ba K at 37441 eV)."""
    by_edge: dict[str, list[tuple[int, str, float]]] = {}
    for z, entry in _sections().items():
        for key, info in entry.items():
            if EDGE_KEY.fullmatch(str(key)) and isinstance(info, dict) and info.get("onset") is not None:
                if float(info["onset"]) >= MIN_EDGE_ONSET_EV:
                    by_edge.setdefault(str(key), []).append((int(z), entry["name"], float(info["onset"])))
    out = []
    for key, rows in by_edge.items():
        rows.sort()
        for _z, element, onset in _rising(rows):
            out.append((onset, element, "K" if key == "K1" else key))
    return tuple(sorted(out))


def _rising(rows: list[tuple[int, str, float]]) -> list[tuple[int, str, float]]:
    """The longest run of rows (in Z order) whose onsets strictly rise."""
    best = [1] * len(rows)
    before = [-1] * len(rows)
    for i in range(len(rows)):
        for j in range(i):
            if rows[j][2] < rows[i][2] and best[j] + 1 > best[i]:
                best[i], before[i] = best[j] + 1, j
    i = max(range(len(rows)), key=best.__getitem__, default=-1)
    kept = []
    while i >= 0:
        kept.append(rows[i])
        i = before[i]
    return kept[::-1]


def _xray_row(element: str, line: str, energy: float, weight: float) -> Row:
    name = f"{line} ({SIEGBAHN[line]})" if line in SIEGBAHN else line
    return Row(element, "X-ray line", name, round(energy, 2), PYTEMLIB_SOURCE, f"weight {weight:g}")


def _edge_row(element: str, edge: str, onset: float) -> Row:
    return Row(element, "EELS edge", edge, round(onset, 2), PYTEMLIB_SOURCE, "onset; a measured edge can sit a few eV off")


def table_dirs() -> list[Path]:
    """Folders holding a lab's reference CSVs: the agent memory folder's reference/, then $ASYNCROSCOPY_REFERENCE_TABLES."""
    from asyncroscopy import settings
    from asyncroscopy.agents.memory import memory_dir

    dirs = [memory_dir() / "reference"]
    extra = settings.get().reference_tables
    if extra:
        dirs.append(Path(extra))
    return [d for d in dirs if d.is_dir()]


def read_tables(dirs: list[Path] | None = None) -> tuple[list[Row], list[str]]:
    """Every row of the lab's tables, and a problem line for each file or row that could not be read.

    A row is kept only with a source. Its element is the ``element`` (or ``symbol``) column, its energy the first
    column whose name contains "ev" and holds a number, its name the ``name`` (or first) column; other columns
    become its detail."""
    rows: list[Row] = []
    problems: list[str] = []
    for folder in table_dirs() if dirs is None else dirs:
        for path in sorted(folder.glob("*.csv")):
            try:
                with path.open(newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    fields = [h.strip() for h in reader.fieldnames or []]
                    lower = {h.lower(): h for h in fields}
                    if "source" not in lower:
                        problems.append(f"{path.name}: no 'source' column; its rows are not served")
                        continue
                    for number, raw in enumerate(reader, start=2):
                        cells = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
                        row = _table_row(path.stem, cells, lower)
                        if row is None:
                            problems.append(f"{path.name} line {number}: empty source; not served")
                        else:
                            rows.append(row)
            except (OSError, UnicodeDecodeError, csv.Error) as e:
                problems.append(f"{path.name}: {e}")
    return rows, problems


def _table_row(table: str, cells: dict[str, str], lower: dict[str, str]) -> Row | None:
    source = cells.get(lower["source"], "")
    if not source:
        return None
    element = cells.get(lower.get("element") or lower.get("symbol") or "", "")
    energy_column = next((h for k, h in lower.items() if re.search(r"(?<![a-z])ev(?![a-z])", k)), None)
    energy = None
    if energy_column:
        try:
            energy = float(cells.get(energy_column, ""))
        except ValueError:
            energy = None
    name_column = lower.get("name") or next(iter(cells), "")
    used = {lower["source"], lower.get("element"), lower.get("symbol"), energy_column, name_column}
    detail = ", ".join(f"{k} {v}" for k, v in cells.items() if k not in used and v)
    return Row(element, table, cells.get(name_column, ""), energy, source, detail)


def lookup(element: str = "", energy_ev: float | None = None, tolerance_ev: float = 0.0, query: str = "") -> tuple[list[Row], list[str]]:
    """Reference rows for an element, near an energy, or matching words, best first, and any table problems.

    element: a symbol ("Fe"), case-insensitive. energy_ev with tolerance_ev: rows within that distance, nearest first
    (tolerance 0 means 1% of the energy, at least 10 eV). query: words every returned row contains, whole words ("L3" matches "Fe L3", not "L30")."""
    element = element.strip()
    symbol = element[:1].upper() + element[1:].lower() if element else ""
    tables, problems = read_tables()
    found: list[Row] = []
    if symbol:
        found += [_xray_row(symbol, line, e, w) for e, line, w in sorted(lines_by_element().get(symbol, []), key=lambda t: (t[1][0], -t[2]))]
        found += [_edge_row(el, edge, onset) for onset, el, edge in eels_edges() if el == symbol]
        found += [r for r in tables if r.element.lower() == symbol.lower()]
    if energy_ev is not None:
        tol = tolerance_ev if tolerance_ev > 0 else max(10.0, 0.01 * energy_ev)
        near = [(abs(e - energy_ev), _xray_row(*name.split(" ", 1), e, w)) for e, name, w in xray_lines() if abs(e - energy_ev) <= tol]
        near += [(abs(o - energy_ev), _edge_row(el, edge, o)) for o, el, edge in eels_edges() if abs(o - energy_ev) <= tol]
        near += [(abs(r.energy_ev - energy_ev), r) for r in tables if r.energy_ev is not None and abs(r.energy_ev - energy_ev) <= tol]
        rows = [r for _d, r in sorted(near, key=lambda t: t[0])]
        found = [r for r in found if r in rows] if symbol else rows
    words = [w for w in re.findall(r"\w+", query.lower()) if w]
    if words:
        pool = found if (symbol or energy_ev is not None) else tables
        found = [r for r in pool if set(words) <= set(re.findall(r"\w+", r.text().lower()))]
    unique: list[Row] = []
    for r in found:
        if r not in unique:
            unique.append(r)
    return unique, problems
