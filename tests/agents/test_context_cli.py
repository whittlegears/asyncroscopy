"""python -m asyncroscopy.agents.context: what a request brings into an agent's context, and where it is edited."""

from __future__ import annotations

from asyncroscopy.agents.context import __main__ as cli


def test_show_lists_notes_and_reference_with_their_files(monkeypatch, tmp_path, capsys) -> None:
    memory = tmp_path / "memory"
    (memory / "reference").mkdir(parents=True)
    (memory / "INSTRUMENT.md").write_text("# Twin\n\n## Limits\nThe stage moves at most 1 mm per call.\n", encoding="utf-8")
    (memory / "reference" / "lattice.csv").write_text("name,element,a_nm,source\nsilicon lattice,Si,0.5431,CRC\n", encoding="utf-8")
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(memory))
    monkeypatch.setenv("ASYNCROSCOPY_SKILLS", "0")
    assert cli.main(["show", "move the stage within its limits and check Si"]) == 0
    out = capsys.readouterr().out
    assert "skills are off" in out
    assert "at most 1 mm per call" in out and str(memory / "INSTRUMENT.md") in out
    assert "silicon lattice" in out and "Si K-L3" in out


def test_check_reports_a_table_without_a_source(monkeypatch, tmp_path, capsys) -> None:
    memory = tmp_path / "memory"
    (memory / "reference").mkdir(parents=True)
    (memory / "reference" / "bad.csv").write_text("name,value\nx,1\n", encoding="utf-8")
    monkeypatch.setenv("ASYNCROSCOPY_AGENT_MEMORY", str(memory))
    assert cli.main(["check"]) == 1
    assert "bad.csv: no 'source' column" in capsys.readouterr().out
    assert cli.main(["where"]) == 0
    assert str(memory / "reference") in capsys.readouterr().out
