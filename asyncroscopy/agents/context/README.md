# What the agent knows, and where to edit it

Everything an agent learns about this instrument, beyond its tools, comes from three kinds of files. Each kind has one home. The same files reach asyncroscopy's own agents and every app connected to this endpoint (such as Angstrom), so you write a thing once.

| Kind | Put here | What the model gets | Edit, then |
| :-- | :-- | :-- | :-- |
| **How to do something** (a procedure) | `asyncroscopy/skills/<name>/SKILL.md`, or your lab's own in `$ASYNCROSCOPY_LAB_SKILLS` (default `outputs/lab_skills`) | The one or two skills that match the request, whole; the rest through `load_skill` | Saved files apply at once |
| **What is true of this instrument** (devices, limits, conventions, samples, lessons) | `INSTRUMENT.md` and `LESSONS.md` in `$ASYNCROSCOPY_AGENT_MEMORY` (default `outputs/agent_memory`), or a team's versioned copy at `$ASYNCROSCOPY_INSTRUMENT_NOTES` | The sections that share the most words with the request, about 1500 characters | Read on each request |
| **Reference numbers** (line energies, edge onsets, lattice constants, peak positions) | CSV tables in `outputs/agent_memory/reference/`, or a team's versioned folder at `$ASYNCROSCOPY_REFERENCE_TABLES` | Nothing until the model calls the `reference` tool; then the matching rows, each with its source | Read on each call |

X-ray emission lines and EELS edge onsets are built in: `reference` reads them from pyTEMlib, the same tables `view_data` names EDS peaks with. Add a table only for values pyTEMlib does not have.

`outputs/` is not tracked by git. Keep lab-specific limits, sample names and lessons there, or in your own repository pointed to by the variables above, and not in this package.

## See what a request brings in

```bash
python -m asyncroscopy.agents.context show "map the particle and take an EDS spectrum"
python -m asyncroscopy.agents.context where   # the folders and files this machine reads
python -m asyncroscopy.agents.context check   # skills and table rows that cannot be used, and why
```

`show` prints each part the model would get, its size and the file it came from. Run it after an edit to see that the request you care about finds it. Skills are served only with `ASYNCROSCOPY_SKILLS=1`; `show` says when they are off.

## Writing each kind

**A skill** is a procedure: steps, the tools for them, and what to check. Copy a shipped one (`asyncroscopy/skills/eds_survey/SKILL.md`) and change its front matter (`name`, `description`, `keywords` in the words your requests use, `tools`) and its steps. See `asyncroscopy/skills/README.md`. Do not put numbers that are true of the instrument in a skill; put them in `INSTRUMENT.md`, so one edit fixes every skill.

**INSTRUMENT.md** has one `## ` section per topic (`## Limits`, `## Detectors`, `## Samples`). A section is shown whole when the request shares its words, so name a section and write it in the words requests use. Start from `docs/Operation/templates/INSTRUMENT.md`. **LESSONS.md** is one line per lesson: `- 2026-11-28: the stage drifts left about 2 nm per minute after a large move`.

**A reference table** is a CSV file with a header row and a `source` column. Optional columns: `element` (or `symbol`), `name`, and an energy column whose header contains `eV` (such as `energy_eV`). Every other column is shown as a detail. A row with no source is not served; `check` lists it.

```csv
name,element,a_nm,source
silicon lattice,Si,0.5431,CRC Handbook 97th ed.
gold lattice,Au,0.4078,CRC Handbook 97th ed.
```

## What not to do

- Do not paste a large document into `INSTRUMENT.md` or a skill. A small model gets about 1500 characters of notes and two skills; the rest is never read. Split it into sections, or into table rows the model looks up.
- Do not repeat a value in two places. When two places disagree, the model cannot tell which is right.
