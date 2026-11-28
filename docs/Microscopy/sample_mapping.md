# Sample mapping

A sample map is a grid of overlapping images stitched into one zoomable map,
with regions worth a closer look marked on it. Three pieces make one:

| Piece | Where | What it does |
|---|---|---|
| Moves and tiles | `ElectronMicroscope.calibrate_map_moves`, `set_image_shift`, `move_stage`, `acquire_scanned_image` (instrument MCP bridge) | Measure how beam shift and the stage move the image; one short call per move and tile |
| One-call grid (twin and tests) | `ElectronMicroscope.acquire_map_grid` | Steps the stage over the whole grid in one command |
| Stitching and analysis | pyTEMlib analysis MCP server (`python -m pyTEMlib.analysis_server`) | Stitches, scores regions, keeps points of interest and notes |
| Workflow | `asyncroscopy.agent_workflows.sample_map` (a LangGraph graph) | Joins the two, pauses for a person, reports |

asyncroscopy has no stitcher and no mapping server of its own.

## Start the servers

```bash
uv run startup_scripts/run_servers.py --yaml configs/DigitalTwin.yaml
```

```bash
uv run python -m pyTEMlib.analysis_server --tiled http://localhost:9091 --api-key secret --port 8003
```

```bash
uv run startup_scripts/run_llm.py --yaml configs/gemma-llm.yaml
```

The pyTEMlib server comes from the fork pinned in `pyproject.toml` until it
is merged into pycroscopy/pyTEMlib. `configs/gemma-llm.yaml` connects the
agents to the instrument bridge (port 8000) and to pyTEMlib (port 8003). The
agent server (port 8002) offers `list_workflows`, `start_workflow`,
`resume_workflow` and `workflow_status`.

## Run the workflow

```python
start_workflow("sample_map", '{"request": {"name": "grid1", "rows": 3, "cols": 3, "overlap": 0.25, "fov_m": 1e-8, "calibration_fov_m": 2e-8}}')
```

1. **Plan.** The request is checked, and the spec and time estimate are
   worked out. A bad request (for example overlap 0.9) fails here.
2. **Approve.** The run pauses with the plan, because the scan moves the
   stage. Answer with `resume_workflow(thread_id, '{"approved": true}')`, or
   `false`, or `{"changes": {...}}` to plan again.
3. **Calibrate, then tile.** See "Tile by tile" below. (With
   `"positioning": "grid_command"`, or an instrument without
   `calibrate_map_moves`, it is one `acquire_map_grid` call instead.)
4. **Collect.** The tiles become a pyTEMlib map run (`collect_map_run`, or
   a run file written directly when the workflow is given `run_dir`).
5. **Assemble.** `assemble_map` stitches, and the workflow waits for the job.
6. **Score.** `score_map` ranks regions and adds the best as candidates.
7. **Review.** The run pauses with a varied shortlist: the best candidate,
   then each next one as far as possible from those already picked. Answer
   with `{"actor": "human:<name>", "decisions": [{"id": ..., "status":
   "accepted"|"rejected", "note": ...}], "more": false}`. Each decision is
   saved as a note on the map (`annotate`), with its author and history.
8. **Report.** The stitch quality, calibration, candidates, decisions and
   any errors.

A failure at any step ends in the report, with the instrument's or the
server's own message.

## Tile by tile: beam shift inside blocks, the stage between them

Beam (image) shift places the probe far more precisely than the stage. A
stage lands nanometres off, with backlash and settling, and its encoders
read back where it was told to go. At atomic resolution a pixel is tens of
picometres. But beam shift reaches only a short way, and large shifts add
off-axis aberrations. So the workflow maps in blocks, as SerialEM's hybrid
montages do: every tile in a block is reached by beam shift from the block's
centre, and the stage moves only from block to block.

| `positioning` | Moves |
|---|---|
| `hybrid` (default when the bridge offers beam shift) | Beam shift inside blocks sized to `max_shift_m`; the stage between blocks |
| `beam_shift` | Beam shift only; the stage never moves (the grid must fit in `max_shift_m`) |
| `stage` | The stage for every tile |
| `grid_command` | One `acquire_map_grid` call (twin and tests only: on a microscope it outlasts the bridge's 30 s command limit) |

The grid is centred on the starting view. The loop is plain code, with no
model inside it:

1. **Calibrate.** `calibrate_map_moves` measures how beam shift (and the
   stage) moves the image, with one small move per axis. A known matrix can
   be passed instead (`shift_to_image_px_per_m`, `stage_to_image_px_per_m`).
2. **Survey after each stage move.** One image at `survey_fov_m` (default
   `calibration_fov_m`, else twice the field of view) is matched against the
   last block's survey. A wider view shows features where a tile's overlap
   shows only lattice, so this finds the stage's error, and beam shift then
   takes it out.
3. **Each tile.** Set the beam shift and read it back, acquire, and match the
   tile against a neighbour already taken (pyTEMlib `match_tiles`). Inside a
   block the search is only 6 px wide, too small to lock one lattice period
   off. The measured error corrects the next aim. A tile that lands more than
   `retake_px` (default 2% of the tile) off is taken again, once.
4. **Refine as it goes.** Every matched pair in a block measures how beam
   shift really moves the image. From two pairs on, the calibration is
   refitted, so a 1% error in the test moves does not grow across the block.
5. **Ask when it cannot tell.** After `max_misses` (default 3) tiles in a row
   that do not match, the run pauses (`mapping_quality`) for an agent or a
   person: continue, or stop and stitch what is taken.
6. **Restore.** The beam shift and the stage go back to where they started,
   on every path.

Each tile goes to the stitcher at the place its matches put it, and the
stitcher's search is then tightened to a few pixels. Every tile records its
commanded and read-back stage and beam shift, its time, and its match, so a
real run keeps what is needed to replay it later.

Measured on `asyncroscopy/digitaltwin/mapping_real`: a twin whose stage lands
0.6 nm (15 px) off and reads back the commanded position, with beam shift
limited to 12 nm and turned 3 degrees against the stage. 3 x 3 grid of 10 nm,
256 px tiles; tile places before stitching against where the beam really
looked, over four random seeds (`tests/test_beam_shift_mapping.py`):

| Positioning | Error before stitching |
|---|---|
| `stage`, no matching | median 12-35 px, up to 57 px |
| `beam_shift` | at most 1.8 px |
| `hybrid`, 2 x 2 blocks (`max_shift_m` 6 nm) | at most 1.0 px, with stage errors of up to 36 px measured by the surveys |

Not yet known for the microscope: the beam-shift range in STEM on this
instrument (AutoScript's limits are not published), how far shifts can go
before off-axis aberrations matter, and how long each tile's inline preview
takes. The AutoScript backend now raises when a shift is refused or does not
read back, instead of logging it and imaging the old place again.

## Which way the stage moves the image

Before the grid, `acquire_map_grid` makes one small test move per stage axis
(20% of the field of view) and measures how far and which way the image moved.
That 2 x 2 matrix goes in the manifest as `calibration.px_per_m`, and the grid
is planned from it. Tile `(r, c + 1)` is then always to the right of tile
`(r, c)` in the image, whatever the scan rotation or axis convention. The
digital twin, for example, draws stage x down the image rows.

The scan stops before the grid, with the numbers, when:

- a test move shifts the image by more than 15% more or less than the pixel
  size predicts, or
- the two stage axes do not look roughly perpendicular in the image.

At atomic resolution a crystal lattice can fool the correlation by one lattice
period; then do the test moves at a lower magnification with
`calibration_fov_m` (this assumes the scan rotation is the same at both). To
skip the test moves, pass `stage_to_image_px_per_m` from an earlier manifest.
`calibrate: false` keeps the old assumption (stage x moves the view right),
adjusted with `flip_x` / `flip_y`. Each tile records `stage_xy_m` (read back
after the move) and `commanded_xy_m`.

pyTEMlib assumes image columns run along +x and rows along +y.
`asyncroscopy.mapping.run_file` converts every tile centre into that frame
using only the direction of the measured matrix; the scale comes from the
pixel size, which is better known than the length of a test move.

## Measured

`tests/test_agent_workflows.py` and `tests/test_mapping.py`:

| Case | Result |
|---|---|
| 3 x 3 synthetic grid, stage axes swapped, with the conversion | 20 / 20 matches used, median residual 0.014 px |
| The same grid, raw stage axes | 7 / 14 matches used, one tile placed from the stage alone |
| 3 x 3 twin grid (10 nm tiles, 256 px), pyTEMlib before the fix | tiles up to 9 px from the true stage |
| The same, identity `scan_linear` (the old workaround) | every tile within 0.9 px (39 pm) over 9 runs |
| The same, pyTEMlib `c4a2f75` measuring its own `scan_linear` | every tile within 0.46 px (18 pm) |

On 9 atomic-resolution tiles pyTEMlib used to fit a 0.2-0.9 degree scan turn
that the twin does not have, from matches one lattice period off. pyTEMlib
`c4a2f75` (on the fork's `fix/scan-linear-small-grids`) refuses those matches
and fits no distortion on fewer than 16 matched tiles, so the workflow no
longer passes an identity `scan_linear` for small grids. A request can still pass
or its own matrix, and `stage_sigma_m` for how well the stage repeats. Tiles of
128 px or less leave too few overlap pixels for reliable matching.
