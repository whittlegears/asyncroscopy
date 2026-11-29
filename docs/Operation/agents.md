# Agents: graphs, a team, goals, skills and memory

asyncroscopy ships three LangGraph agents. All of them reach the instrument only through the MCP endpoints, so the safety rules (risk policy, operator-only tools) apply to every call they make. They work with any tool-calling model. What depends on the model is kept in an agent profile (`asyncroscopy/agents/profiles/*.yaml`, chosen with `ASYNCROSCOPY_AGENT_PROFILE`, `capable` when unset), not in code:

| Profile | For | What it sets |
| :-- | :-- | :-- |
| `default` | A small local model (measured on qwen3:8b through Ollama, 8k context) | Two skills from the request and 7000 characters of skill text; `tool_gates` that hold back the note writers, the beam parkers and the pixel conversions unless the request asks for them; tool replies whose structured fields are replaced by sentences (`replies: notes`) |
| `capable` (the default) | A larger local model (gemma4:31b through Ollama, 32k context) or a hosted one (`ASYNCROSCOPY_MODEL`, `ASYNCROSCOPY_MODEL_PROVIDER`) | Extends `default`: no tool gates, more skill text and memory, the servers' structured replies kept beside the sentences (`replies: facts_and_notes`). Not yet measured with the workflow benchmark |

A profile can start from another with `extends: default` and set only what differs. Every profile keeps the rules that hold for any model: the tool selection, the claim check, the context guard, a read-only request getting no skill that acts, and one mapping procedure per endpoint (the Mapper job where there is a Mapper, the `map_grid` workflow elsewhere).

| Graph | Who decides the calls | Use it for |
| :-- | :-- | :-- |
| `mapping` | Code; the model only writes the map plan | Maps: the most reliable path for a known workflow |
| `general` | One model, with a curated tool set | Open-ended requests on one instrument |
| `team` | A planner, then an `operator` and an `analyst` agent, then a reporter | Requests that record data and then analyse it |

```bash
uv run python -m asyncroscopy.agents.run mapping "map a 600 nm square here with EDS"
uv run python -m asyncroscopy.agents.run general "what is in the latest spectrum?"
uv run python -m asyncroscopy.agents.run team "map a 600 nm square here and find the 3 most interesting regions"
```

The workflow server (`asyncroscopy/mcp/agent_mcp_server.py`) runs the same graphs through `query_agent(prompt, graph="team")`.

Long experiments are one job: `run_job` (plan checked, then started) and `wait_for_job` (waits on instrument jobs and on the analysis server's stitching and scoring jobs, and returns their `result_keys` and `summary` when done). The envelope's separate reserve/start/status/results/release tools stay on the endpoint for scripts and the `mapping` graph, but agents are not given them.

What `run_job` guarantees, so an agent cannot leave the instrument tied up:

- Every reply carries the plan's estimate (tiles, duration, dose),.
- A plan whose estimate is over the endpoint's `mcp.job_limits` (`max_duration_s`, `max_dose_e_per_a2`; see `configs/mcp_dt.yaml`) is refused before it starts, whether it comes through `run_job` or a direct `<device>_reserve`; the agent is told to ask the user. Only an operator raises the limits.
- A start that fails (an error reply or a Tango failure) releases the reservation it made, and says so.
- Agents send their run id with every call (`X-Asyncroscopy-Run`), because they open a new MCP session per call; two agents with one caller name stay apart by it.

- An aborted job can be continued: `run_job(device, resume=<reservation_id>)` (no plan) starts the same reservation again, and it goes on from the next step. A resume that fails to start keeps the reservation, so it can be tried again.
- `run_job` waits up to 15 s, and an agent's own `run_job` call goes on waiting inside the call until the job ends. Pass `wait=false` when the user wants the job id now, or will stop the job: the call returns as soon as the job runs. An abort reply includes `resume_with`, the exact `run_job` call that continues the job (the agent graphs show it to the model as `to_resume`).

What the graphs do so a small model's context does not overflow (`asyncroscopy/agents/guards.py`), measured against `num_ctx`:

- One tool round per job: when the model calls `wait_for_job`, the call itself keeps waiting until the job ends (up to its estimated duration x1.5 + 2 min, else an hour, and never past the run's deadline) and returns one reply with `waited_s`. A job still running at the cap says so; the model is not asked to poll.
- Before every model call the messages are fitted to what the system prompt and the tool schemas leave: the system prompt, the first and the latest request and the latest tool reply (cut at 6000 characters) are kept; older tool replies become one-line digests, and the oldest finished rounds go first. The skills and memory notes share at most a quarter of the context.
- A call repeated with the same arguments and the same result: the second time the model is told so in the prompt; the third time the run stops with an honest answer saying what was repeated, instead of looping to the recursion limit.

`endpoint_info` (for agent programs, not given to models) reports each tool's risk as the risk policy sees it, the job devices and the analysis server. Agents read the analysis server's address from it, so `mcp.urls.analysis` in the MCP config (reported as `endpoint_info.urls.analysis`) is the one place it is set (`ASYNCROSCOPY_ANALYSIS_URL` overrides it); the goal checker and the benchmarks read risks from it, so a deployment's `mcp.safety.risk` overrides count everywhere.

An endpoint with `mcp.auth` needs a bearer token: agents send `ASYNCROSCOPY_MCP_TOKEN` as `Authorization: Bearer` to the instrument and analysis endpoints, and the endpoint takes the caller from the token's subject instead of `ASYNCROSCOPY_CALLER`. See [Remote access](remote_access.md).

## The team

A small model loses track with many tools and long instructions, so the `team` graph never gives one agent both.

1. **Planner** (one model call, JSON out): splits the request into steps for `operator` or `analyst`. An unusable reply falls back to a plan from the request's words (record, then analyse).
2. **Specialists**, one per step, each holding only its role's tools:
   - `operator`: the instrument: `run_job`, `*_abort`, stage, beam and acquisitions. On a STEM a curated set; on any other instrument (for example a YAML-defined twin) every device command.
   - `analyst`: stored data and maps: `list_data`, `view_data`, `assemble_map`, `score_map`, `map_info`, `get_region`, points of interest.
   - both: `wait_for_job`. Operator-only tools are never given to an agent.

   The split is data in the agent profile (`team:` in `asyncroscopy/agents/profiles/default.yaml`: `roles`, `shared`, `hidden`). Whether a tool is a device command, an acquisition or a job's start comes from the endpoint's `endpoint_info` (`tools`, read once per run), never from the tool's name.
3. Each step sees what earlier steps produced as **facts from the servers' replies** (run keys, map keys, job states), not the previous agent's prose. A failed step is retried once with the error as feedback.
4. **Reporter**: writes the answer from those facts only.

## Skills, found automatically

Skills are short procedures in `asyncroscopy/skills/<name>/SKILL.md`. Agents never have to look for them: before every model call `SkillMiddleware` (`asyncroscopy/agents/skill_middleware.py`) decides, by fixed rules and without a model call, which skills apply and writes them into the prompt.

- From the request: the best one or two by `keywords`, name and description; a request for a new map always gets `mapping` first. Negated words ("without EDS spectra") do not count.
- As the task develops, once each:

| Skill | Added when |
| :-- | :-- |
| `recover_from_errors` | a tool call failed |
| `inspect_data` | a data key came back, or the request asks about data |
| `explore_regions` | a stitched map came back and the request asks for regions |

A request counts as acting unless it is clearly read-only: it says not to act ("do not acquire anything"), or it is a question about data that already exist (a key, "the latest", "the stitched map") with no instruction to act anywhere in it ("show me a new image", "by taking a spectrum", "blank it" all act). Taking an acting request for read-only would keep the skills it needs away; the opposite is still covered by the risk policy. A read-only request never gets a skill that acts on the instrument (`acts: true` in its front matter, or no `acts` at all: a skill that does not say it only reads counts as acting), whatever comes back during the run. Each turn of a conversation is judged by its own latest request, and `load_skill` is hidden only from a read-only request whose skills all fitted.

Then, before every model call, every usable skill is searched as passages (`asyncroscopy/skills/index.py`): each manual is split into its `##` sections, and a long section into groups of its list items. The query is the request and the latest two tool replies (a failed one counting as much as the request), ranked with BM25 plus how well each passage's skill matches. At most two passages come from one skill and three in all (`passages` and `passage_chars` in the profile). They are added to the latest message (the tool reply, or the request) as advice, not to the system prompt, so the prompt's start stays the same from call to call and Ollama reuses what it has already read. The search runs in process over a few dozen passages, about 3 ms, with no model call and no embeddings, and the same conversation always gets the same passages. `recover_from_errors` and `inspect_data` arrive this way only: a failed call brings the steps about that error, not the whole manual. The labels of the latest step's passages are kept in the run's state as `guidance`. Memory notes are ranked with the same BM25.

At most four skills per run, within about 7000 characters shared with the memory notes; a skill that does not fit is listed by its description and only then is `load_skill` shown to the model. A skill is given only to an agent holding at least one of its tools. Which skills were applied, and why, is kept in the run's state as `skills_applied` (per step in the team, per attempt in a goal run).

| Shipped skill | When |
| :-- | :-- |
| `mapping` | Map an area as tiles, stitch it, find regions |
| `eds_survey` | Composition: EDS at each tile, then read the spectra |
| `explore_regions` | After a map: rank regions, go back closer, mark them |
| `focus` | Autofocus and stigmation as one Tuner job, never a hand loop over `set_defocus` |
| `inspect_data` | Find and read images, spectra and maps; judge peaks and noise |
| `find_feature_then_measure` | Find a particle or feature in an image, then a spectrum or closer image on it |
| `recover_from_errors` | A refused or failed call: fix the form, never a value the user stated; after a timeout read the state first; never "reset" by unblanking or toggling |

## Goals

A goal is what must be true at the end, checked from facts rather than taken from the model's word.

```bash
uv run python -m asyncroscopy.agents.run team --goal "map a 600 nm square here with EDS and find 3 interesting regions" --max-minutes 30 --max-dose 200
uv run python -m asyncroscopy.agents.run team --goal-file goal.yaml
```

```yaml
# goal.yaml
statement: Map a 600 nm square around the current position with an EDS spectrum at each tile.
criteria:
  - {kind: map}                                  # a stitched map from this run opens
  - {kind: data, data_kind: spectrum, count: 9}  # spectra from this run open with view_data
  - {kind: no_unrequested}                       # no high-risk call beyond the job (allow: [...] to widen)
  - {kind: grounded_answer}                      # the answer names only keys the tools returned
budget: {max_seconds: 1800, max_tool_calls: 60, max_dose_e_per_a2: 200, max_attempts: 2}
```

A goal given as a sentence gets only the criteria its words make plain, because a criterion the request did not ask for makes the retry push work nobody wanted:

- a new map from "map a 600 nm square", "make an overview map", "do a 1 um map" (never from a map the request names: "on the map X" or a key), with `N` interesting regions when it asks for them;
- spectra or images from an acquisition verb on them ("take an EDS spectrum", "image them at high magnification"), and data of any kind from "acquire a diffractogram"; "without EDS" takes spectra away;
- `no_unrequested` with the categories of action the words ask for, read from tool names on any instrument: `job` (run_job and the job envelope), `acquire` (`acquire*` ...), `move` (`move*`, `set_stage*`), `settings` (`set_*`), `beam` (blanking, `*_on`/`*_off`). An image allows acquire, settings and beam; "go to" or "revisit" allows move; a map allows job. It is checked against the endpoint's own risk table, and reported as not checked when that is unavailable rather than guessed;
- `grounded_answer`, always.

When the words are unclear the goal has fewer criteria, not wrong ones. A goal file states exactly what you want and is the precise path; inference is a convenience. "Do not wait" (or `leave_running: true` in a goal file) means the job it starts is left running at the end.

Only what the run made counts: acquisitions, jobs it started and their results, and the stitching of a run it acquired. Data found by `list_data` or opened with `view_data`, a wait on someone else's job, and scoring or re-stitching an existing map never count.

After each attempt a checker reads the tool calls and the servers' replies (including `run_job`'s job id and estimate and `wait_for_job`'s final `result_keys`), asks the live servers whether the keys exist (`map_info`, `list_pois`, `view_data`), and either accepts the result, retries with the unmet criteria as feedback, or stops and reports which criteria were not met and why. A dose the request states ("at most 20 e/A^2") becomes the goal's dose budget, checked against the jobs' estimates. Every instrument call of a goal run is recorded as its reply arrives (the run's ledger), so an attempt that hits the time budget or the recursion limit, even in the middle of a team step, still knows the jobs it started: the retry is told the keys this goal made and any job still running (wait for it; do not start another), and when the goal ends, jobs it started that are still running are aborted (unless the request said not to wait) and the report says so. A `run_job` whose reply never arrived before the run stopped is not known; the job device's own busy rule still keeps a second job from starting. The exit code is 0 when the goal was reached and 1 otherwise. Through MCP: `query_agent(prompt, graph="team", goal=True)`, where the prompt is a sentence or the goal as JSON.

## Memory: Markdown the agent reads

The agent keeps notes as plain Markdown in `$ASYNCROSCOPY_AGENT_MEMORY` (default `outputs/agent_memory`, which git does not track; point it at a folder in your repository to keep the notes):

| File | What | Written by |
| :-- | :-- | :-- |
| `stacks/<simulated or hardware>_<stack>/INSTRUMENT.md` | What one stack (the endpoint's `stack_id` and `simulated`) is: devices, jobs, conventions, limits, samples | Seeded from that stack's tool list by the first general or team run, or the first `notes_for` call; then you |
| `stacks/<...>/LESSONS.md` | One dated line per lesson ("- 2026-10-28: ...") | A goal run that was not met; you |
| `stacks/<...>/experiments/<date>_<run>.md` | Request, goal, steps, keys produced, outcome, issues | Every goal run |
| `skills/<name>/SKILL.md` | Skills learned from successful runs | Goal runs that were met, with `ASYNCROSCOPY_LEARN_SKILLS` on (drafts) |

Once per run the sections that share the most words with the request are added to the prompt, at most about 1500 characters: never the whole folder. Data keys, map keys and ids in them are replaced by placeholders, so an agent never takes an earlier run's key for this one's.

Notes, lessons and experiment pages follow the stack: a twin's are never read for a real instrument, nor one stack's for another. `INSTRUMENT.md`, `LESSONS.md` and `experiments/` at the top of the folder name no stack, so only a program that knows no endpoint reads them, and a stack says once that it does not; move what is true of a stack into that stack's folder with `python -m asyncroscopy.agents.context adopt --stack <stack_id> [--simulated]` (the stack_id and memory_simulated that endpoint_info reports; it moves nothing over notes the stack already has). `show` and `where` take the same `--stack`. A stack where any device says simulated keeps its memory with the simulated stacks, so a mixed twin never writes into a real instrument's folder. Learned skills (`skills/`) are kept for every stack: each is a draft until a person promotes it.

A stack's MCP config names its own notes kept in the repository with `mcp.instrument_notes` (for example `configs/instrument_notes/spectra300.md`); the endpoint serves its text in `endpoint_info` as `instrument_notes` ({source, text}), agents read that text (never a path on the endpoint's machine), and no notes are seeded for that stack then. `$ASYNCROSCOPY_INSTRUMENT_NOTES` does the same for every stack a process serves, when the config names none.

Other agent programs read the same notes through the endpoint's `notes_for(request, budget)` tool (read only, not given to models): it returns the matching sections chosen the same way, as `notes` (`source`, `text`, best first) and `text`, with keys already replaced. On a stack with no notes yet it seeds that stack's notes first. Angstrom adds what it returns to each request.

## Reference values: the `reference` tool

Models look up reference numbers instead of recalling them. `reference(element, energy_ev, tolerance_ev, query)` (read only, offered to models) answers from pyTEMlib's X-ray emission lines and EELS edge onsets, the tables `view_data` names EDS peaks with, and from a lab's own CSV tables in `<agent memory>/reference/` and `$ASYNCROSCOPY_REFERENCE_TABLES`. Every row carries its source. Edge onsets under 10 eV, and onsets out of order with Z, are left out of pyTEMlib's tables.

Where each kind of context is edited, and `python -m asyncroscopy.agents.context show "<request>"` to see what a request brings in: `asyncroscopy/agents/context/README.md`.

Nothing an agent writes here is reviewed before another run reads it, so it is kept small and checked: a lesson is one short line with keys and ids taken out, refused if it advises getting around safety, never added twice; `LESSONS.md` keeps the newest 100 and `experiments/` the newest 200 pages.

## Skills are manuals; fixed procedures are workflows

A skill (`asyncroscopy/skills/<name>/SKILL.md`) is an instruction manual: how to do one kind of task on this kind of instrument, which tool or workflow to use, what the replies mean, what to report. The agent graphs retrieve the one or two that match a request and put them in the prompt as background, then retrieve passages of any skill for each step as the task goes on: retrieval-augmented generation over a small library. A skill never runs anything.

A procedure whose calls are the same every time is a LangGraph workflow (`asyncroscopy/workflows/graphs/`), and its skill says when to run it and where its answer is in the outputs. The measurements that used to be skill run lists are shipped workflows:

| Workflow | What it does | Manual |
| :-- | :-- | :-- |
| `spectrum_at_point` | Move to a stage position, park the beam, take an EDS spectrum, blank, read the peaks | `revisit_point`, `explore_regions` |
| `spectrum_on_feature` | Survey image, find the most distinct feature, spectrum on it, read the peaks, put the field of view back | `find_feature_then_measure` |
| `spectrum_at_best_region` | The best region of a scored map, then `spectrum_on_feature` there | `best_region_spectrum` |

A workflow runs in the workflow server's process (`asyncroscopy.mcp.agent_mcp_server`, started by `startup_scripts/run_llm.py`; on by default, `agent.workflows: false` switches it off), the one place workflows run, so every instrument call goes through the endpoint's safety policy and trace, it can be stopped (`stop_workflow`) and resumed, and its cleanup blanks the beam whatever happens. A finished run's reply lists the tools it called (`tools_called`), so the goal checker and the claim check count its acquisitions and moves as the agent's own. A skill with the older `run:` list is listed as unavailable, with the reason.

One run at a time acts on the instrument. Two maps running together undo each other: each blanks the beam and sets the image shift and field of view for its own tile, and the other's next image is taken with them. So the instrument endpoint gives turns (`take_turn`, `give_turn`, `turn_status`; `asyncroscopy/mcp/components/turns.py`), and they hold across processes: a run started from the command line and one started through the workflow server queue behind each other.

- A workflow with a block that acts on the instrument queues for the turn before its first call. Until its turn comes its state is `queued`, and `queue` in its record says its place and which runs are ahead. It starts by itself; `stop_workflow` takes it out of the line.
- A workflow that only reads data or analyses (stitching, scoring) takes no turn and starts at once, beside anything else.
- A run gives the turn back as soon as no acting block can still run, after blanking the beam. `map_grid` goes home and then stitches, so the next map starts while it is stitched. `map_4x4` goes home after its stitch, and `map_sample` stitches between its levels, so those two hold the instrument until they end.
- While a run holds the turn, the endpoint refuses every tool that acts to any other caller, an agent included, with `instrument_busy`. Tools that only read still work, and so does every stop (blanking the beam, an abort, `stop_all`).
- The holder renews its turn every 15 s. A run whose process died loses it 60 s after its last renewal, and a queued run that stops asking loses its place after 30 s.
- The turn is kept by the agent endpoint's process. The operator endpoint is a separate process and is not bound by it, and a Mapper job started with `run_job` before any run took the turn is not known to it.
- An endpoint without `take_turn` gives no turns: there a second acting run in the same process is refused, as before.

## Learned skills

After a goal run the checker found **met**, the run's successful calls are turned into a draft skill: the steps in order (repeated waits collapsed) with their arguments, data keys and job ids replaced by placeholders, `tools:` limited to the tools actually used, and provenance (runs, dates, model, success count) in its front matter. One short model call names it and writes its description and keywords. The same tool sequence succeeding again raises the success count of the existing draft instead of making a new one. A run that was not met adds a lesson to `LESSONS.md` instead.

Drafts are never given to an agent. Check, review and promote skills with:

```bash
uv run python -m asyncroscopy.agents.skills list                                  # every skill: shipped, lab, learned (drafts too) and problems
uv run python -m asyncroscopy.agents.skills show <name>
uv run python -m asyncroscopy.agents.skills lint <name or path/to/SKILL.md>       # any skill, before you add it
uv run python -m asyncroscopy.agents.skills promote <name> --check-endpoint       # learned drafts only
```

A learned skill file that cannot be read is reported by `list` (exit code 1), not skipped.

`ASYNCROSCOPY_AUTO_PROMOTE_AFTER=N` promotes a draft after N successes (default 0: never). Promotion re-checks the skill: not too long, no text about getting around safety, no operator-only tools, no hard-coded data keys, and (with `--check-endpoint`) only tools the agent endpoint offers. A promoted learned skill never replaces a shipped or lab skill of the same name, is given only to an agent offered every tool it lists, and only describes calls: every call is still an ordinary tool call under the endpoint's safety rules.

## For a hackathon team

1. Copy `docs/Operation/templates/INSTRUMENT.md` into your repository (for example `configs/instrument_notes/<instrument>.md`) and name it in your MCP config as `mcp.instrument_notes`, so the notes are versioned with your code (or start the stack and run one agent request: it seeds `outputs/agent_memory/stacks/<stack>/INSTRUMENT.md` from your tool list). Fill in your limits, units and samples, in the words your requests will use.
2. Write a skill for your instrument's main procedure: copy `docs/Operation/templates/SKILL.md` into `asyncroscopy/skills/<name>/` (or a folder in `ASYNCROSCOPY_SKILLS_PATH`), set `keywords`, `requires`, `tools` and `acts`, list the steps, and check it with `python -m asyncroscopy.agents.skills lint <path>`. Agents get it as soon as a request matches.
3. Run your workflow as a goal on the twin (`--goal`); look at the experiment page, the lesson or the learned draft it leaves, and promote drafts you agree with.

## Testing without a model

`tests/agents/test_team_graph.py`, `tests/agents/test_goals.py`, `tests/agents/test_agents_skills.py` and `tests/agents/test_agents_memory.py` run the graphs, skill triggers, memory and learning with a scripted model and fake MCP servers. Live trials on the twin: `benchmarks/run_mapping_trials.py`.
