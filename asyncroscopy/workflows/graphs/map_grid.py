"""Map a square as a grid of tiles and stitch them into one map.

    START -> plan -> tile --(tile.remaining > 0)--> tile
                      |
                      +--(otherwise)--> home -> run -> stitch -> save -> END

Give the size of the square or the number of tiles along each side. Tiles are taken at the field of view the
instrument is at unless fov_m is given. They are reached by image shift by default, so the stage does not move;
use ``move_by: stage`` for a square larger than the image shift can reach.
The no-signal check runs only when a dark_std is set (the input, or the stack's ASYNCROSCOPY_DARK_STD; unset by
default), and only on the detectors that have one.
A tile with no signal stops the map when the beam path is blocked, and is noted when every reading of the path is
open (vacuum, a hole). On an instrument that does not report every reading (AutoScript reports no screen), the map
stops after dark_in_a_row dark images in a row instead.

At the end the field of view and the image shift (or, with ``move_by: stage``, the stage) are put back, and the
stitched map is saved as a file in the run's folder; a failed save is a note. The beam is blanked after every tile
unless blank_between_images is off; then it is blanked before each stage move and when the tiles end or fail.
State is saved after each tile, so resume_workflow continues a stopped or failed run at the tile that was not finished.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from ..graph import Steps, Workflow, WorkflowState
from ..shipped_blocks import EXPOSE_INPUTS

INPUTS = {
    "size_m": {"type": "number", "default": 0, "min": 0, "max": 2.0e-5,
               "doc": "Side of the square to map, metres. Give this or tiles_per_side."},
    "tiles_per_side": {"type": "integer", "default": 0, "min": 0, "max": 44,
                       "doc": "Tiles along each side: 4 for 'a 4 by 4 grid'. Give this, not size_m, when the request names a count. "
                              "0: as many as size_m needs."},
    "fov_m": {"type": "number", "default": 0, "min": 0, "max": 5.0e-6,
              "doc": "Field of view of one tile, metres. 0: the field of view the instrument is at now."},
    "overlap": {"type": "number", "default": 0.3, "min": 0.05, "max": 0.5,
                "doc": "Fraction of a tile shared with its neighbour. Lower values leave less to match on."},
    "move_by": {"type": "string", "default": "image_shift",
                "doc": "image_shift: set the image shift for each tile, the stage stays still (the square may reach max_shift_m from the "
                       "stage position). stage: move the stage."},
    "max_shift_m": {"type": "number", "default": 0, "min": 0, "max": 1.0e-4,
                    "doc": "With image_shift: the largest shift per axis, metres. A square that needs more is refused before anything moves. "
                           "0: the instrument's own limit; a value above that limit still gets only the limit."},
    "stage_sigma_m": {"type": "number", "default": 0, "min": 0, "max": 5.0e-6,
                      "doc": "1-sigma error of the stage's reported position, metres; bounds the stitch's overlap search. 0: 5 % of fov_m. "
                             "A real stage may need a larger value."},
    **EXPOSE_INPUTS,
}


def build(use: Steps) -> StateGraph:
    graph = StateGraph(WorkflowState)

    # Nodes. "{node.output}" is an earlier node's output, "{inputs.name}" a run input.
    graph.add_node("plan", use.block(
        "plan_grid",
        size_m="{inputs.size_m}",
        per_side="{inputs.tiles_per_side}",
        fov_m="{inputs.fov_m}",
        overlap="{inputs.overlap}",
        move_by="{inputs.move_by}",
        max_shift_m="{inputs.max_shift_m}",
    ))
    graph.add_node("tile", use.block(
        "acquire_tile",
        tiles="{plan.tiles}",
        fov_m="{plan.fov_m}",
        stage_rest="{plan.stage_rest}",
        move_by="{inputs.move_by}",
        origin_xy_m="{plan.start_xy_m}",
        start_shift_m="{plan.start_shift_m}",
        start_fov_m="{plan.start_fov_m}",
        blank_between_images="{inputs.blank_between_images}",
        dark_std="{inputs.dark_std}",
        dark_in_a_row="{inputs.dark_in_a_row}",
    ))
    graph.add_node("home", use.block(
        "return_start",
        xy_m="{plan.start_xy_m}",
        stage_rest="{plan.stage_rest}",
        move_by="{inputs.move_by}",
        shift_m="{plan.start_shift_m}",
        fov_m="{plan.start_fov_m}",
        if_failed="The tiles are in Tiled; the map was not stitched or written as a file.",
    ))
    graph.add_node("run", use.block(
        "collect_run",
        keys="{tile.keys}",
        stage_xy_m="{tile.stage_xy_m}",
        fov_m="{plan.fov_m}",
        plan={"workflow": "map_grid", "size_m": "{plan.size_m}", "tiles_per_side": "{plan.rows}", "fov_m": "{plan.fov_m}", "overlap": "{inputs.overlap}"},
    ))
    graph.add_node("stitch", use.block("stitch_map", run="{run.run}", stage_sigma_m="{inputs.stage_sigma_m}"))
    graph.add_node("save", use.block("save_map", maps=["{stitch.map}"]))

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "tile")
    graph.add_conditional_edges("tile", use.when("tile.remaining > 0", then="tile", otherwise="home", max_visits=2000))
    graph.add_edge("home", "run")
    graph.add_edge("run", "stitch")
    graph.add_edge("stitch", "save")
    graph.add_edge("save", END)
    return graph


WORKFLOW = Workflow(
    name="map_grid",
    summary="Map a square around the current stage position as a grid of scanned-image tiles at the current field of view (or fov_m), "
            "reached by image shift (the stage stays still) or by moving the stage, then stitch it into one map. Give size_m, or for "
            "'an N by N grid' tiles_per_side=N.",
    inputs=INPUTS,
    budget={"max_seconds": 43200, "max_tool_calls": 16000},
    build=build,
)
