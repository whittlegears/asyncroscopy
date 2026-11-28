"""Map a sample, stitch it on the pyTEMlib analysis server, and review what it found with a person.

Graph::

    plan -> approve_scan -> acquire -> collect -> assemble -> score -> shortlist -> review -> report
              |  (declined)     | (any step fails: report with the error)          ^          |
              v                 v                                                  |__________| more rounds
             END              report

There is no mapping server in asyncroscopy. The instrument does the grid scan;
the pyTEMlib analysis MCP server (``python -m pyTEMlib.analysis_server``) does
the stitching, scoring, points of interest and notes. This graph joins them, and
no model sits inside the loop:

- ``plan`` checks the request and works out the grid spec and a time estimate.
- ``approve_scan`` pauses (``interrupt``) with the plan, since the scan moves the
  stage. Resume with ``{"approved": true}``, ``{"approved": false}``, or
  ``{"changes": {...}}`` to plan again.
- ``acquire`` calls the instrument's ``acquire_map_grid`` once. It measures which
  way the stage moves the image, steps the stage and saves every tile.
- ``collect`` turns the grid into a pyTEMlib map run, with tile centres in the
  image frame pyTEMlib expects (columns +x, rows +y), converted with the grid's
  calibration. With ``run_dir`` it writes the run file itself (the analysis
  server must be started with ``--local-root`` on that folder). Otherwise it
  calls ``collect_map_run`` on the server, which reads the tiles from Tiled.
- ``assemble`` stitches with ``assemble_map`` and waits for the job.
- ``score`` ranks regions with ``score_map`` and lists the candidates.
- ``shortlist`` picks a varied set: the best candidate, then each next one as far
  as possible from those picked.
- ``review`` pauses with the shortlist. Resume with ``{"actor": "human:<name>",
  "decisions": [{"id": <poi id>, "status": "accepted"|"rejected", "note": ...}],
  "more": bool}``. Each decision becomes a note on the map (``annotate``), so it
  is kept with its author in the map's history.
- ``report`` summarises the stitch, the candidates and the decisions.

Tools (any instrument prefix): ``acquire_map_grid`` and optionally ``set_fov`` on
the instrument bridge; ``collect_map_run`` (unless ``run_dir``),
``assemble_map``, ``analysis_job_status``, ``analysis_job_results``,
``score_map``, ``list_pois``, ``annotate`` and ``map_info`` on pyTEMlib.
"""

from __future__ import annotations

import json
import math
import operator
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from asyncroscopy.mapping import tile_plan
from asyncroscopy.mapping.run_file import image_frame_positions, write_map_run

from .tools import ToolBox, ToolCallError

DEFAULT_SECONDS_PER_TILE = 15.0  # move, settle, scan, save: replace with a measured value
DEFAULT_ANALYSIS_WAIT_S = 900.0
JOB_DONE = {"done", "failed", "aborted", "error", "cancelled"}


class SampleMapRequest(TypedDict, total=False):
    name: str
    rows: int
    cols: int
    overlap: float
    fov_m: float  # set the field of view first; omit to keep the current one
    calibration_fov_m: float  # do the stage test moves at this field of view
    scorer: str  # one of pyTEMlib's list_scorers(); default "baseline"
    top_k: int  # candidates the scorer adds
    shortlist_size: int
    seconds_per_tile: float
    analysis_wait_s: float
    stage_sigma_m: float  # how well the stage repeats; bounds pyTEMlib's overlap search
    scan_linear: Any  # 2 x 2 matrix to impose; omit (or "measure") to let pyTEMlib measure it
    positioning: str  # "hybrid" (default when beam shift is offered), "beam_shift", "stage", or "grid_command"
    max_shift_m: float  # largest |beam shift| to use; blocks are sized to stay inside it
    shift_to_image_px_per_m: Any  # known beam-shift matrix (skips its test moves)
    stage_to_image_px_per_m: Any  # known stage matrix (skips its test moves)
    detectors: list
    match: bool  # check each tile against a neighbour as it is taken and correct the next move (default true)
    retake_px: float  # retake a tile (once) that lands further than this from its place; default 2% of the tile
    max_misses: int  # tiles in a row that fail to match before asking for a decision (default 3)
    search_m: float  # after a stage move: how far from the expected place match_tiles looks (default a fifth of the field of view)
    shift_search_px: float  # inside a beam-shift block (default 6 px: too small to lock one lattice period off)
    survey_fov_m: float  # hybrid: after each stage move, one image this wide finds the stage's error (default calibration_fov_m or 2 x fov_m; 0 turns it off)


def assemble_arguments(request: SampleMapRequest, manifest: dict) -> dict:
    """Extra assemble_map arguments: stage_sigma_m, and scan_linear only when the request gives a matrix.

    pyTEMlib measures the scan's stretch and turn itself. It fits none on fewer than 16
    matched tiles and refuses matches one lattice period off, so small atomic-resolution
    grids no longer get an invented turn (tests/test_mapping.py).
    """
    args: dict[str, Any] = {}
    if request.get("stage_sigma_m"):
        args["stage_sigma_m"] = float(request["stage_sigma_m"])
    elif manifest.get("tiles") and all((t.get("match") or {}).get("matched") for t in manifest["tiles"][1:]):
        # Every tile was matched to a neighbour as it was taken, so its place is known
        # to a few pixels, not to the stage's error: a tight search keeps lattice
        # matches one period off out of reach.
        args["stage_sigma_m"] = 3.0 * float(manifest["pixel_size_nm"]) * 1e-9
    choice = request.get("scan_linear")
    if isinstance(choice, (list, tuple)):
        args["scan_linear"] = [[float(v) for v in row] for row in choice]
    return args


class SampleMapState(TypedDict, total=False):
    request: SampleMapRequest
    plan: dict
    status: str  # planned, approved, declined, acquired, collected, assembled, scored, reviewing, done, failed
    manifest: dict
    run: str
    map: str
    stitch: dict
    candidates: list
    shortlist: list
    layout: dict  # tile loop: calibrations, starts, blocks, order
    acquired: list  # tile loop: one record per tile taken so far
    index: int
    correction_px: list  # view correction (rows, cols) added to every aim, learnt from the matches
    misses: int
    stage_block: str
    reviewed_ids: Annotated[list, operator.add]
    decisions: Annotated[list, operator.add]
    more: bool
    report: dict
    errors: Annotated[list, operator.add]


TILE_LOOP_MOVERS = {"hybrid": ["beam_shift", "stage"], "beam_shift": ["beam_shift"], "stage": ["stage"]}
TILES_PER_STEP_LIMIT = 60  # graph steps for the tile loop stay under the runner's recursion limit


def plan_request(request: SampleMapRequest, default_positioning: str = "grid_command") -> dict:
    rows, cols = int(request.get("rows", 3)), int(request.get("cols", 3))
    overlap = float(request.get("overlap", 0.2))
    problems = []
    if not (1 <= rows and 1 <= cols and rows * cols <= 400):
        problems.append("rows x cols must be between 1 and 400")
    if not 0.0 < overlap < 0.6:
        problems.append("overlap must be between 0 and 0.6")
    fov = request.get("fov_m")
    if fov is not None and not float(fov) > 0:
        problems.append("fov_m must be > 0")
    positioning = str(request.get("positioning") or default_positioning)
    if positioning not in (*TILE_LOOP_MOVERS, "grid_command"):
        problems.append(f"positioning must be one of {[*TILE_LOOP_MOVERS, 'grid_command']}")
    if request.get("max_shift_m") is not None and not float(request["max_shift_m"]) > 0:
        problems.append("max_shift_m must be > 0")
    spec: dict[str, Any] = {"rows": rows, "cols": cols, "overlap": overlap}
    if request.get("calibration_fov_m"):
        spec["calibration_fov_m"] = float(request["calibration_fov_m"])
    seconds = float(request.get("seconds_per_tile", DEFAULT_SECONDS_PER_TILE)) * (rows * cols + 3)  # + 3 calibration images
    plan = {
        "spec": spec,
        "positioning": positioning,
        "fov_m": None if fov is None else float(fov),
        "tiles": rows * cols,
        "estimated_minutes": round(seconds / 60.0, 1),
        "span_fov": [1 + (rows - 1) * (1 - overlap), 1 + (cols - 1) * (1 - overlap)],
        "problems": problems,
    }
    if fov is not None:
        plan["span_m"] = [s * float(fov) for s in plan["span_fov"]]
    return plan


def diverse_shortlist(candidates: list[dict], k: int) -> list[dict]:
    """Best score first, then each next one as far as possible (in stage metres) from those picked."""
    pool = [p for p in candidates if p.get("x_m") is not None and p.get("y_m") is not None]
    if not pool or k <= 0:
        return []
    pool.sort(key=lambda p: -(p.get("score") or 0.0))
    picked = [pool.pop(0)]
    while pool and len(picked) < k:
        def gap(p):
            return min(math.dist((p["x_m"], p["y_m"]), (q["x_m"], q["y_m"])) for q in picked)

        best = max(pool, key=lambda p: (gap(p), p.get("score") or 0.0))
        pool.remove(best)
        picked.append(best)
    return picked


def build_graph(tools, checkpointer=None, prefer: tuple[str, ...] = (), run_dir: str | Path | None = None):
    """Compile the graph. ``tools``: a list or dict of tools, or a ToolBox. A checkpointer is needed to pause.

    ``run_dir``: write map runs here instead of calling ``collect_map_run`` (the
    analysis server must be allowed to read it, with ``--local-root``).
    """
    box = tools if isinstance(tools, ToolBox) else ToolBox(tools, prefer=prefer)
    run_dir = Path(run_dir) if run_dir is not None else None

    async def wait_for(job: dict, wait_s: float) -> dict:
        """Wait for an analysis job and return its results; raise ToolCallError when it fails."""
        if "job_id" not in job:
            raise ToolCallError("analysis job", f"no job_id in {str(job)[:200]}")
        deadline = time.monotonic() + wait_s
        status = job
        while status.get("state") not in JOB_DONE:
            if time.monotonic() > deadline:
                raise ToolCallError("analysis_job_status", f"job {job['job_id']} still {status.get('state')} after {wait_s:.0f} s")
            status = await box.call("analysis_job_status", job_id=job["job_id"], wait_s=min(25.0, max(1.0, deadline - time.monotonic())))
        if status["state"] != "done":
            raise ToolCallError("analysis job", f"{job['job_id']} {status['state']}: {status.get('last_error') or status}")
        return await box.call("analysis_job_results", job_id=job["job_id"])

    def failed(exc: Exception) -> SampleMapState:
        return {"status": "failed", "errors": [str(exc)]}

    def default_positioning() -> str:
        return "hybrid" if box.has("calibrate_map_moves") and box.has("set_image_shift") else "grid_command"

    def plan(state: SampleMapState) -> SampleMapState:
        return {"plan": plan_request(state.get("request", {}), default_positioning()), "status": "planned"}

    def approve_scan(state: SampleMapState) -> SampleMapState:
        p = state["plan"]
        if p["problems"]:
            return {"status": "failed", "errors": p["problems"]}
        answer = interrupt({"kind": "approve_scan", "plan": p, "ask": "Approve this grid scan? It moves the stage."})
        if isinstance(answer, dict) and answer.get("changes"):
            request = {**state.get("request", {}), **answer["changes"]}
            return {"request": request, "plan": plan_request(request, default_positioning()), "status": "replanned"}
        approved = answer is True or (isinstance(answer, dict) and answer.get("approved") is True)
        return {"status": "approved" if approved else "declined"}

    async def acquire(state: SampleMapState) -> SampleMapState:
        p = state["plan"]
        try:
            if p.get("fov_m") is not None:
                await box.call("set_fov", fov=p["fov_m"])
            manifest = await box.call("acquire_map_grid", spec=json.dumps(p["spec"]))
        except ToolCallError as exc:
            return failed(exc)
        if isinstance(manifest, str):
            manifest = json.loads(manifest)
        return {"manifest": manifest, "status": "acquired"}

    # ---------------------------------------------------------------- tile loop
    def as_json(value):
        return json.loads(value) if isinstance(value, str) else value

    async def calibrate(state: SampleMapState) -> SampleMapState:
        p, request = state["plan"], state.get("request", {})
        mover = p["positioning"]
        spec: dict[str, Any] = {"movers": TILE_LOOP_MOVERS[mover]}
        for key in ("calibration_fov_m", "shift_to_image_px_per_m", "stage_to_image_px_per_m"):
            if request.get(key) is not None:
                spec[key] = request[key]
        try:
            if p.get("fov_m") is not None:
                await box.call("set_fov", fov=p["fov_m"])
            cal = as_json(await box.call("calibrate_map_moves", spec=json.dumps(spec)))
        except ToolCallError as exc:
            return failed(exc)
        pixel = float(cal["pixel_size_nm"]) * 1e-9
        step_px = int(cal["imsize_px"]) * (1.0 - float(p["spec"]["overlap"]))
        cals = cal["calibrations"]
        layout = tile_plan.plan_tiles(p["spec"]["rows"], p["spec"]["cols"], step_px, mover, cals.get("beam_shift"), cals.get("stage"),
                                      cal["shift_start_m"], request.get("max_shift_m"))
        if layout["problems"]:
            return {"status": "failed", "errors": layout["problems"]}
        layout.update(cal, step_px=step_px, pixel_size_m=pixel)
        return {"layout": layout, "acquired": [], "index": 0, "correction_px": [0.0, 0.0], "misses": 0, "stage_block": None,
                "status": "tiling"}

    def refit_shift(layout: dict, acquired: list) -> Optional[list]:
        """Refine the beam-shift calibration from matched pairs in the same block.

        Each pair gives a beam-shift difference and the view difference it really
        made. With two or more pairs spanning both axes, the least-squares 2 x 2
        matrix replaces the one from the test moves, so the next tiles are aimed
        with what the map itself measured. Returns the new px_per_m, or None.
        """
        rows, cols = [], []
        for a in acquired:
            m = a.get("match") or {}
            if a.get("placed_by") != "match" or not a.get("shift_xy_m"):
                continue
            n = next((b for b in acquired if [b["row"], b["col"]] == m.get("neighbour")), None)
            if n is None or n["block"] != a["block"] or not n.get("shift_xy_m"):
                continue
            rows.append([s - t for s, t in zip(a["shift_xy_m"], n["shift_xy_m"])])
            cols.append([s - t for s, t in zip(a["est_view_px"], n["est_view_px"])])
        if len(rows) < 2:
            return None
        shifts, views = np.asarray(rows), np.asarray(cols)
        if np.linalg.matrix_rank(shifts, tol=1e-3 * np.abs(shifts).max()) < 2:
            return None
        view_per_m, *_ = np.linalg.lstsq(shifts, views, rcond=None)  # views = shifts @ view_per_m
        return (-view_per_m.T).tolist()  # content moves opposite to the view

    async def survey(layout: dict, block: str, request: dict) -> tuple[list, dict]:
        """After a stage move: image the block's centre wide and match it to the last block's survey.

        At atomic resolution a tile's overlap is often lattice, which a search as wide
        as a stage error cannot match safely. A wider field of view shows features
        instead, so the stage's error is measured there (as SerialEM realigns) and
        beam shift takes it out. Returns (the block's error in map pixels, layout).
        """
        surveys = list(layout.get("surveys", []))
        fov, pixel = float(layout["fov_m"]), layout["pixel_size_m"]
        wide = request.get("survey_fov_m", request.get("calibration_fov_m") or 2.0 * fov)
        if not wide or len(layout["blocks"]) < 2 or not box.has("match_tiles") or not request.get("match", True):
            return [0.0, 0.0], layout
        wide = float(wide)
        await box.call("set_image_shift", shift=layout["shift_start_m"])
        await box.call("set_fov", fov=wide)
        try:
            key = await box.call("acquire_scanned_image", detector_list=list(request.get("detectors") or ["HAADF"]))
        finally:
            await box.call("set_fov", fov=fov)
        record = {"block": block, "key": key, "fov_m": wide, "error_px": [0.0, 0.0], "matched": None}
        if surveys:
            last = surveys[-1]
            here, there = layout["blocks"][block]["view_px"], layout["blocks"][last["block"]]["view_px"]
            expected = [(h - t) * pixel for h, t in zip(here, there)]  # (rows, cols) in metres
            out = as_json(await box.call("match_tiles", image=key, neighbour=last["key"], offset_xy_m=[expected[1], expected[0]],
                                         fov_m=wide, search_m=0.2 * wide))
            record["matched"] = bool(out.get("matched")) and out.get("error_xy_m") is not None
            if record["matched"]:
                ex, ey = (float(v) for v in out["error_xy_m"][:2])
                record["error_px"] = [last["error_px"][0] + ey / pixel, last["error_px"][1] + ex / pixel]
            else:
                record["error_px"] = list(last["error_px"])
                record["reason"] = out.get("reason")
        surveys.append(record)
        return record["error_px"], {**layout, "surveys": surveys}

    def neighbour_of(tile: dict, acquired: list) -> Optional[dict]:
        """An acquired grid neighbour with a known place, preferring one in the same block."""
        near = [a for a in acquired if a.get("est_view_px") is not None
                and abs(a["row"] - tile["row"]) + abs(a["col"] - tile["col"]) == 1]
        near.sort(key=lambda a: (a["block"] != tile["block"], a.get("placed_by") != "match", -acquired.index(a)))
        return near[0] if near else None

    async def take(layout: dict, tile: dict, aim_px: list, request: dict) -> dict:
        """Place the view at ``aim_px`` (beam shift, or the stage when it is the mover), acquire, read back."""
        mover = layout["mover"]
        entry: dict[str, Any] = {"row": tile["row"], "col": tile["col"], "block": tile["block"], "view_px": tile["view_px"],
                                 "aim_view_px": [float(v) for v in aim_px]}
        if mover == "stage":
            dx, dy = tile_plan.move_for_view(layout["calibrations"]["stage"], aim_px)
            target = list(layout["stage_start_m"])
            target[0] += dx
            target[1] += dy
            await box.call("move_stage", position=target)
            entry["stage_commanded_m"] = target
        else:
            centre = layout["blocks"][tile["block"]]["view_px"]
            sx, sy = tile_plan.move_for_view(layout["calibrations"]["beam_shift"], [a - c for a, c in zip(aim_px, centre)])
            shift = [layout["shift_start_m"][0] + sx, layout["shift_start_m"][1] + sy]
            limit = request.get("max_shift_m")
            if limit and math.hypot(*shift) > float(limit) * (1 + 1e-9):
                # A correction would take the beam past its range: aim without it instead.
                if aim_px != tile["view_px"]:
                    return await take(layout, tile, tile["view_px"], request)
                raise ToolCallError("set_image_shift", f"tile {tile['row']},{tile['col']} needs a beam shift of {shift} m, beyond max_shift_m")
            await box.call("set_image_shift", shift=shift)
            entry["shift_commanded_m"] = shift
            entry["shift_xy_m"] = [float(v) for v in as_json(await box.call("get_image_shift"))]
        entry["key"] = await box.call("acquire_scanned_image", detector_list=list(request.get("detectors") or ["HAADF"]))
        entry["acquired_s"] = time.time()
        entry["stage_xy_m"] = [float(v) for v in as_json(await box.call("get_stage"))[:2]]
        return entry

    async def match(layout: dict, entry: dict, acquired: list, request: dict, new_block: bool) -> Optional[dict]:
        """Where the tile really is, from its overlap with a neighbour: {"matched", "error_px", ...} or None."""
        if not request.get("match", True) or not box.has("match_tiles"):
            return None
        neighbour = neighbour_of(entry, acquired)
        if neighbour is None:
            return None
        pixel, fov = layout["pixel_size_m"], float(layout["fov_m"])
        expected = [v - n for v, n in zip(entry["view_px"], neighbour["est_view_px"])]
        if layout["mover"] != "stage" and not new_block:
            # Both placed by beam shift from the same stage position: they land within a
            # pixel or so, and a tight search cannot lock one lattice period off.
            search = float(request.get("shift_search_px") or 6.0) * pixel
        else:
            # After a stage move the error is the stage's (nanometres); the search must
            # still stay inside the overlap.
            search = float(request.get("search_m") or 0.2 * fov)
        out = as_json(await box.call("match_tiles", image=entry["key"], neighbour=neighbour["key"],
                                     offset_xy_m=[expected[1] * pixel, expected[0] * pixel], fov_m=fov, search_m=search))
        result = {"neighbour": [neighbour["row"], neighbour["col"]], "matched": bool(out.get("matched")),
                  "score": out.get("score"), "reason": out.get("reason")}
        if result["matched"] and out.get("error_xy_m") is not None:
            ex, ey = (float(v) for v in out["error_xy_m"][:2])
            result["error_px"] = [ey / pixel, ex / pixel]
        else:
            result["matched"] = False
        return result

    async def tile(state: SampleMapState) -> SampleMapState:
        layout, request = state["layout"], state.get("request", {})
        order = layout["tiles"]
        acquired, index = list(state["acquired"]), int(state["index"])
        correction, misses, stage_block = list(state["correction_px"]), int(state["misses"]), state.get("stage_block")
        retake_px = float(request.get("retake_px") or 0.02 * int(layout["imsize_px"]))
        max_misses = int(request.get("max_misses", 3))
        batch = max(1, math.ceil(len(order) / TILES_PER_STEP_LIMIT))
        try:
            for _ in range(batch):
                if index >= len(order):
                    break
                t = order[index]
                new_block = t["block"] != stage_block and layout["mover"] != "stage"
                if new_block and layout["mover"] == "hybrid":
                    dx, dy = layout["blocks"][t["block"]]["stage_offset_m"]
                    target = list(layout["stage_start_m"])
                    target[0] += dx
                    target[1] += dy
                    await box.call("move_stage", position=target)
                    stage_block = t["block"]
                    # A stage move lands somewhere new: the last block's correction does not apply.
                    block_error, layout = await survey(layout, t["block"], request)
                    correction = [-e for e in block_error]
                    if (layout.get("surveys") or [{}])[-1].get("matched"):
                        new_block = False  # the survey found the stage's error: aim and search as inside a block
                elif new_block:
                    stage_block = t["block"]
                aim = [v + c for v, c in zip(t["view_px"], correction)]
                entry = await take(layout, t, aim, request)
                found = await match(layout, entry, acquired, request, new_block and index > 0)
                if found and found["matched"]:
                    error = found["error_px"]
                    gain = 1.0 if new_block else 0.5  # a stage move is a fresh offset; inside a block, smooth
                    correction = [c - gain * e for c, e in zip(correction, error)]
                    if math.hypot(*error) > retake_px:
                        aim = [v + c for v, c in zip(t["view_px"], correction)]
                        retaken = await take(layout, t, aim, request)
                        again = await match(layout, retaken, acquired, request, False)
                        if again and again["matched"]:
                            retaken["retake_of"] = {"key": entry["key"], "error_px": error}
                            entry, found = retaken, again
                            correction = [c - 0.5 * e for c, e in zip(correction, found["error_px"])]
                    entry["est_view_px"] = [v + e for v, e in zip(entry["view_px"], found["error_px"])]
                    entry["placed_by"] = "match"
                    misses = 0
                else:
                    # Not matched (the first tile, no neighbour yet, or no clear match): assume it
                    # landed where it was aimed, the learnt correction included.
                    entry["est_view_px"] = list(entry["view_px"])
                    entry["placed_by"] = "anchor" if index == 0 else "plan"
                    if found is not None:
                        misses += 1
                entry["match"] = found
                acquired.append(entry)
                index += 1
                if layout["mover"] != "stage" and found and found["matched"]:
                    refined = refit_shift(layout, acquired)
                    if refined is not None:
                        layout = {**layout, "calibrations": {**layout["calibrations"],
                                                             "beam_shift": {**layout["calibrations"]["beam_shift"], "px_per_m": refined}},
                                  "shift_refits": int(layout.get("shift_refits", 0)) + 1}
                if misses >= max_misses:
                    break
        except ToolCallError as exc:
            return {**failed(exc), "layout": layout, "acquired": acquired, "index": index, "stage_block": stage_block}
        status = "tiled" if index >= len(order) else ("check" if misses >= max_misses else "tiling")
        return {"layout": layout, "acquired": acquired, "index": index, "correction_px": correction, "misses": misses,
                "stage_block": stage_block, "status": status}

    def check_quality(state: SampleMapState) -> SampleMapState:
        recent = state["acquired"][-int(state.get("request", {}).get("max_misses", 3)):]
        answer = interrupt({
            "kind": "mapping_quality",
            "tiles_done": len(state["acquired"]),
            "tiles_planned": len(state["layout"]["tiles"]),
            "unmatched": [{"row": a["row"], "col": a["col"], "match": a.get("match")} for a in recent],
            "correction_px": state.get("correction_px"),
            "ask": "These tiles did not match their neighbours (featureless area, drift, or a move that went wrong). "
                   "Continue the map, or stop and stitch what is taken?",
        })
        go_on = answer is True or (isinstance(answer, dict) and answer.get("continue") is True)
        return {"misses": 0, "status": "tiling"} if go_on else {"status": "stopped"}

    async def restore(state: SampleMapState) -> SampleMapState:
        """Beam shift and stage back to the start on every path; then the manifest of what was taken."""
        layout, errors = state.get("layout") or {}, []
        if layout.get("mover") in ("hybrid", "beam_shift"):
            try:
                await box.call("set_image_shift", shift=layout["shift_start_m"])
            except ToolCallError as exc:
                errors.append(f"could not restore the beam shift: {exc}")
        if layout.get("mover") in ("hybrid", "stage") and state.get("acquired"):
            try:
                await box.call("move_stage", position=layout["stage_start_m"])
            except ToolCallError as exc:
                errors.append(f"could not move the stage back: {exc}")
        acquired = state.get("acquired") or []
        if state.get("status") == "failed" or not acquired:
            return {"status": "failed", "errors": errors or ([] if state.get("status") == "failed" else ["no tiles were taken"])}
        cals, pixel = layout["calibrations"], layout["pixel_size_m"]
        views = []
        for a in acquired:
            if a.get("est_view_px") is not None and (a.get("placed_by") in ("match", "anchor", "plan")):
                views.append(a["est_view_px"])
                continue
            view = [0.0, 0.0]  # unmatched: from the read-back moves
            if "stage" in cals:
                ds = [s - s0 for s, s0 in zip(a["stage_xy_m"], layout["stage_start_m"][:2])]
                view = [v + d for v, d in zip(view, tile_plan.view_for_move(cals["stage"], ds))]
            if "beam_shift" in cals and a.get("shift_xy_m"):
                ds = [s - s0 for s, s0 in zip(a["shift_xy_m"], layout["shift_start_m"])]
                view = [v + d for v, d in zip(view, tile_plan.view_for_move(cals["beam_shift"], ds))]
            views.append(view)
        centres = tile_plan.frame_centres(views, layout["stage_start_m"][:2], pixel)
        tiles = [{**a, "centre_xy_m": c} for a, c in zip(acquired, centres)]
        manifest = {
            "grid": [state["plan"]["spec"]["rows"], state["plan"]["spec"]["cols"]],
            "overlap": state["plan"]["spec"]["overlap"],
            "fov_m": layout["fov_m"], "imsize_px": layout["imsize_px"], "pixel_size_nm": layout["pixel_size_nm"],
            "stage_origin_m": layout["stage_start_m"][:2], "positioning": layout["mover"], "block_size": layout["block_size"],
            "calibration": cals.get("stage") or cals.get("beam_shift"), "calibrations": cals, "surveys": layout.get("surveys", []),
            "complete": len(acquired) == len(layout["tiles"]), "tiles": tiles,
        }
        return {"manifest": manifest, "status": "acquired", "errors": errors}

    async def collect(state: SampleMapState) -> SampleMapState:
        manifest, request = state["manifest"], state.get("request", {})
        facts = {"name": request.get("name", "sample_map"), "grid": manifest.get("grid"), "overlap": manifest.get("overlap"),
                 "fov_m": manifest.get("fov_m"), "calibration": manifest.get("calibration"), "workflow": "asyncroscopy.sample_map"}
        try:
            if run_dir is not None:
                path = write_map_run(run_dir / f"map_{uuid.uuid4().hex[:12]}.h5", manifest, plan=facts)
                return {"run": str(path), "status": "collected"}
            pixel_size_m = float(manifest["pixel_size_nm"]) * 1e-9
            matrix = (manifest.get("calibration") or {}).get("px_per_m")
            stage = [t["stage_xy_m"] for t in manifest["tiles"]]
            if all("centre_xy_m" in t for t in manifest["tiles"]):
                centres = [t["centre_xy_m"] for t in manifest["tiles"]]  # the tile loop's own placement
            else:
                centres = image_frame_positions(stage, matrix, pixel_size_m) if matrix else stage
            out = await box.call("collect_map_run", image_keys=[t["key"] for t in manifest["tiles"]], plan=facts,
                                 stage_xy_m=centres, fov_m=float(manifest["fov_m"]))
        except (ToolCallError, OSError, ValueError, KeyError) as exc:
            return failed(exc)
        return {"run": out["run"], "status": "collected"}

    async def assemble(state: SampleMapState) -> SampleMapState:
        wait_s = float(state.get("request", {}).get("analysis_wait_s", DEFAULT_ANALYSIS_WAIT_S))
        try:
            extra = assemble_arguments(state.get("request", {}), state.get("manifest") or {})
            results = await wait_for(await box.call("assemble_map", run=state["run"], **extra), wait_s)
        except ToolCallError as exc:
            return failed(exc)
        return {"map": results["result_keys"]["map"], "stitch": results.get("summary", {}), "status": "assembled"}

    async def score(state: SampleMapState) -> SampleMapState:
        request = state.get("request", {})
        wait_s = float(request.get("analysis_wait_s", DEFAULT_ANALYSIS_WAIT_S))
        try:
            await wait_for(await box.call("score_map", map=state["map"], scorer=request.get("scorer", "baseline"),
                                          top_k=int(request.get("top_k", 8)), tag="sample_map"), wait_s)
            found = await box.call("list_pois", map=state["map"], kind="candidate", limit=500)
        except ToolCallError as exc:
            return failed(exc)
        return {"candidates": found.get("pois", []), "status": "scored"}

    def shortlist(state: SampleMapState) -> SampleMapState:
        k = int(state.get("request", {}).get("shortlist_size", 5))
        seen = set(state.get("reviewed_ids", []))
        return {"shortlist": diverse_shortlist([c for c in state.get("candidates", []) if c["id"] not in seen], k), "status": "reviewing"}

    async def review(state: SampleMapState) -> SampleMapState:
        items = state.get("shortlist", [])
        if not items:
            return {"more": False}
        answer = interrupt({
            "kind": "review_candidates",
            "map": state["map"],
            "shortlist": items,
            "ask": "Accept or reject each candidate. get_region on the analysis server shows the pixels around a stage box.",
        })
        answer = answer if isinstance(answer, dict) else {}
        actor = str(answer.get("actor", "human:operator"))
        by_id = {c["id"]: c for c in items}
        applied, errors = [], []
        for decision in answer.get("decisions", []):
            poi = by_id.get(decision.get("id"))
            status = decision.get("status")
            if poi is None or status not in ("accepted", "rejected"):
                errors.append(f"skipped decision {decision}: unknown id or status")
                continue
            try:
                note = await box.call("annotate", dataset=state["map"], shape="pin", coords={"x": poi["x_m"], "y": poi["y_m"]},
                                      frame="stage_m", kind=status, note=decision.get("note", ""), links=[poi["id"]], reported_by=actor)
                applied.append({"id": poi["id"], "status": status, "note": decision.get("note", ""), "actor": actor, "note_id": note.get("id")})
            except ToolCallError as exc:
                errors.append(str(exc))
        return {"decisions": applied, "reviewed_ids": list(by_id), "more": bool(answer.get("more")), "errors": errors}

    async def report(state: SampleMapState) -> SampleMapState:
        info = None
        if state.get("map"):
            try:
                info = await box.call("map_info", map=state["map"])
            except ToolCallError as exc:
                info = {"error": str(exc)}
        stitch = state.get("stitch", {})
        final = state["status"] if state.get("status") in ("failed", "declined") else "done"
        layout = state.get("layout") or {}
        acquired = state.get("acquired") or []
        matched = [a for a in acquired if (a.get("match") or {}).get("matched")]
        out = {
            "status": final,
            "positioning": layout.get("mover") or (state.get("plan") or {}).get("positioning"),
            "tiles": {"planned": len(layout.get("tiles", [])), "taken": len(acquired), "matched": len(matched),
                      "retaken": sum(1 for a in acquired if a.get("retake_of")),
                      "worst_error_px": max((math.hypot(*a["match"]["error_px"]) for a in matched), default=None),
                      "block_size": layout.get("block_size"), "shift_calibration_refits": layout.get("shift_refits", 0),
                      "stage_errors_px": [[round(v, 2) for v in sv["error_px"]] for sv in layout.get("surveys", [])]} if layout else None,
            "run": state.get("run"),
            "map": state.get("map"),
            "map_info": info,
            "stitch": {k: stitch.get(k) for k in ("tiles", "matches_used", "matches_found", "median_residual_px", "p95_residual_px", "fallback_tiles", "unplaced_tiles", "scan_linear") if k in stitch},
            "calibration": (state.get("manifest") or {}).get("calibration"),
            "candidates": len(state.get("candidates", [])),
            "decisions": state.get("decisions", []),
            "errors": state.get("errors", []),
        }
        return {"report": out, "status": final}

    def after_approval(s):
        if s["status"] == "approved":
            return "acquire" if s["plan"]["positioning"] == "grid_command" else "calibrate"
        return {"replanned": "approve_scan", "declined": END}.get(s["status"], "report")

    routes = {
        "approve_scan": after_approval,
        "calibrate": lambda s: "tile" if s["status"] == "tiling" else "report",
        "tile": lambda s: {"tiling": "tile", "check": "check_quality"}.get(s["status"], "restore"),
        "check_quality": lambda s: "tile" if s["status"] == "tiling" else "restore",
        "restore": lambda s: "collect" if s["status"] == "acquired" else "report",
        "acquire": lambda s: "collect" if s["status"] == "acquired" else "report",
        "collect": lambda s: "assemble" if s["status"] == "collected" else "report",
        "assemble": lambda s: "score" if s["status"] == "assembled" else "report",
        "score": lambda s: "shortlist" if s["status"] == "scored" else "report",
        "review": lambda s: "shortlist" if s.get("more") else "report",
    }
    graph = StateGraph(SampleMapState)
    for node in (plan, approve_scan, acquire, calibrate, tile, check_quality, restore, collect, assemble, score, shortlist, review, report):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "approve_scan")
    graph.add_conditional_edges("approve_scan", routes["approve_scan"], ["acquire", "calibrate", "approve_scan", "report", END])
    graph.add_conditional_edges("calibrate", routes["calibrate"], ["tile", "report"])
    graph.add_conditional_edges("tile", routes["tile"], ["tile", "check_quality", "restore"])
    graph.add_conditional_edges("check_quality", routes["check_quality"], ["tile", "restore"])
    graph.add_conditional_edges("restore", routes["restore"], ["collect", "report"])
    graph.add_conditional_edges("acquire", routes["acquire"], ["collect", "report"])
    graph.add_conditional_edges("collect", routes["collect"], ["assemble", "report"])
    graph.add_conditional_edges("assemble", routes["assemble"], ["score", "report"])
    graph.add_conditional_edges("score", routes["score"], ["shortlist", "report"])
    graph.add_edge("shortlist", "review")
    graph.add_conditional_edges("review", routes["review"], ["shortlist", "report"])
    graph.add_edge("report", END)
    return graph.compile(checkpointer=checkpointer)


WORKFLOW = {
    "name": "sample_map",
    "what": ("Map a sample tile by tile (beam shift inside blocks, the stage between them, each tile matched to a "
             "neighbour as it is taken and the next move corrected), stitch it on the pyTEMlib analysis server, score "
             "regions, and review the candidates with a person. Pauses for approval before anything moves."),
    "inputs": {"request": {"name": "str", "rows": "int", "cols": "int", "overlap": "0-0.6", "fov_m": "float",
                           "calibration_fov_m": "float", "scorer": "str", "top_k": "int", "shortlist_size": "int",
                           "stage_sigma_m": "float", "scan_linear": "2 x 2 list or 'measure'",
                           "positioning": "hybrid | beam_shift | stage | grid_command", "max_shift_m": "float",
                           "match": "bool", "retake_px": "float", "max_misses": "int", "survey_fov_m": "float"}},
}

TILE_LOOP_TOOLS = ("calibrate_map_moves", "set_image_shift", "get_image_shift", "get_stage", "acquire_scanned_image")
REQUIRED_TOOLS = ("acquire_map_grid", "assemble_map", "analysis_job_status", "analysis_job_results", "score_map", "list_pois", "annotate", "map_info")


def missing_tools(tools, prefer: tuple[str, ...] = (), local_runs: bool = False) -> list[str]:
    box = tools if isinstance(tools, ToolBox) else ToolBox(tools, prefer=prefer)
    needed = REQUIRED_TOOLS + (() if local_runs else ("collect_map_run",))
    if all(box.has(name) for name in TILE_LOOP_TOOLS):
        needed = tuple(n for n in needed if n != "acquire_map_grid")  # the tile loop replaces the one-call grid
    return [name for name in needed if not box.has(name)]


def describe(result: Optional[dict]) -> dict:
    """The run's report, or what is known so far."""
    result = result or {}
    return result.get("report") or {"status": result.get("status"), "plan": result.get("plan"), "errors": result.get("errors", [])}
