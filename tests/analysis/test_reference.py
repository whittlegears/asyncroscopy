"""The reference values an agent may cite (asyncroscopy.data.reference) and the `reference` tool that serves them."""

from __future__ import annotations

import pytest
from fastmcp.exceptions import ToolError

from asyncroscopy.data import reference
from asyncroscopy.data.kinds import eds
from asyncroscopy.mcp.components.reference_tools import ReferenceTools


@pytest.fixture
def memory(monkeypatch, tmp_path):
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(tmp_path / "memory"))
    monkeypatch.delenv("ASYNCROSCOPY_REFERENCE_TABLES", raising=False)
    (tmp_path / "memory").mkdir()
    return tmp_path / "memory"


def _values(rows):
    return {(r.element, r.kind, r.name.split(" ")[0]): r.energy_ev for r in rows}


def test_iron_lines_and_edges_come_from_pytemlib(memory) -> None:
    rows, problems = reference.lookup("fe")
    values = _values(rows)
    assert values[("Fe", "X-ray line", "K-L3")] == pytest.approx(6403.9, abs=1)
    assert values[("Fe", "EELS edge", "L3")] == pytest.approx(708.1, abs=1)
    assert values[("Fe", "EELS edge", "K")] == pytest.approx(7112, abs=2)
    assert all(r.source == reference.PYTEMLIB_SOURCE for r in rows) and problems == []
    assert "Kα1" in next(r.name for r in rows if r.name.startswith("K-L3"))


def test_valence_levels_and_out_of_order_onsets_are_not_served_as_edges(memory) -> None:
    edges = {(e, edge): onset for onset, e, edge in reference.eels_edges()}
    assert ("Fe", "M4") not in edges and ("Fe", "M5") not in edges  # 3.6 eV in pyTEMlib: a valence level
    assert edges[("C", "K")] == pytest.approx(284, abs=1)
    assert edges[("O", "K")] == pytest.approx(532, abs=2)
    by_edge: dict[str, list[float]] = {}
    for onset, element, edge in sorted(reference.eels_edges(), key=lambda t: _z(t[1])):
        by_edge.setdefault(edge, []).append(onset)
    assert all(a < b for onsets in by_edge.values() for a, b in zip(onsets, onsets[1:]))


def _z(symbol: str) -> int:
    return next(int(z) for z, entry in reference._sections().items() if entry["name"] == symbol)


def test_eds_names_peaks_from_the_same_lines(memory) -> None:
    assert eds._xray_lines is reference.xray_lines
    rows, _ = reference.lookup(energy_ev=6404, tolerance_ev=20)
    nearest = [f"{r.element} {r.name.split(' ')[0]}" for r in rows if r.kind == "X-ray line"]
    assert nearest[0] == eds.xray_candidates(6404, 20).split(", ")[0] == "Fe K-L3"


def test_query_matches_whole_words(memory) -> None:
    rows, _ = reference.lookup("Fe", query="L3")
    assert rows and all("L3" in r.name.replace("-", " ").split() or r.name.startswith("L3") or "-L3" in r.name for r in rows)
    assert reference.lookup("Fe", query="L30")[0] == []


def test_a_lab_table_is_served_with_its_source_and_bad_rows_are_reported(memory, tmp_path, monkeypatch) -> None:
    (memory / "reference").mkdir()
    (memory / "reference" / "lattice.csv").write_text(
        "name,element,a_nm,source\nsilicon lattice,Si,0.5431,CRC Handbook\nbad row,Ge,0.5658,\n", encoding="utf-8")
    team = tmp_path / "team"
    team.mkdir()
    (team / "peaks.csv").write_text("name,energy_eV,source\nSi Raman,0.0647,lab calibration 2026-11\n", encoding="utf-8")
    (team / "nosource.csv").write_text("name,value\nx,1\n", encoding="utf-8")
    monkeypatch.setenv("ASYNCROSCOPY_REFERENCE_TABLES", str(team))
    rows, problems = reference.lookup(query="silicon lattice")
    assert [(r.kind, r.source) for r in rows] == [("lattice", "CRC Handbook")]
    assert "a_nm 0.5431" in rows[0].text()
    assert any("line 3" in p for p in problems) and any("nosource.csv" in p for p in problems)
    assert any(r.kind == "lattice" for r in reference.lookup("si")[0])
    assert reference.lookup(query="raman")[0][0].energy_ev == pytest.approx(0.0647)


def test_the_tool_answers_with_text_and_refuses_an_empty_question(memory) -> None:
    tools = ReferenceTools(server=None, cfg=None)  # type: ignore[arg-type]
    found = tools.reference(element="Cu", query="K-L3")
    assert "Cu K-L3" in found["text"] and "pyTEMlib" in found["text"]
    assert "do not give one from memory" in tools.reference(element="Xx")["text"]
    many = tools.reference(energy_ev=1000, tolerance_ev=400)
    assert len(many["rows"]) == reference.MAX_ROWS and many["more"] > 0
    with pytest.raises(ToolError):
        tools.reference()
    assert tools.reference.__fastmcp__.annotations.read_only_hint
