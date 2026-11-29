"""A 4 by 4 map at the current magnification. Its main setting is the overlap; the others have defaults.

    START -> fov -> plan -> tile --(tile.remaining > 0)--> tile
                             |
                             +--(otherwise)--> run -> stitch -> home -> save -> END

The field of view is read from the microscope, and sixteen tiles covering a square about 3.1 fields of view
across (at overlap 0.3) are centred on the current view. Tiles are reached by image shift, and each is checked
against the tile before it where the two overlap; a tile that does not fit gets one bridging image closer to the
last, and bridging images are added to the map. When the square is wider than the image shift reaches, the stage
moves between groups of tiles, and the first tile after a stage move is not checked.
The no-signal check runs only when a dark_std is set (the input, or the stack's ASYNCROSCOPY_DARK_STD; unset by
default), and only on the detectors that have one.
A tile with no signal stops the map when the beam path is blocked, and is noted when every reading of the path is
open (vacuum, a hole). On an instrument that does not report every reading (AutoScript reports no screen), the map
stops after dark_in_a_row dark images in a row instead.

At the end the field of view, image shift and stage are put back. A failed or stopped run puts back the field of
view and image shift and leaves the stage where it is. After the instrument is back home, the stitched map is saved
as a file in the run's folder; a failed save is a note. The beam is blanked after every image unless
blank_between_images is off; then it is blanked before each stage move and when the tiles end or fail.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from ..graph import Steps, Workflow, WorkflowState
from ..shipped_blocks import EXPOSE_INPUTS
from ..survey_blocks import TOLERANCE_INPUT

INPUTS = {
    "overlap": {"type": "number", "default": 0.3, "min": 0.05, "max": 0.5, "doc": "Fraction of a tile shared with its neighbour."},
    "tolerance": TOLERANCE_INPUT,
    **EXPOSE_INPUTS,
}


def build(use: Steps) -> StateGraph:
    graph = StateGraph(WorkflowState)

    # Nodes. "{node.output}" is an earlier node's output, "{inputs.name}" a run input.
    graph.add_node("fov", use.block("run_tool", tool="*_get_fov"))
    # per_side sets the grid; size_m is only plan_survey's required starting size, one field of view.
    graph.add_node("plan", use.block("plan_survey", size_m="{fov.result}", fov_m="{fov.result}", per_side=4, overlap="{inputs.overlap}"))
    graph.add_node("tile", use.block(
        "survey_tiles",
        levels="{plan.levels}",
        centre_xy_m="{plan.centre_xy_m}",
        stage_rest="{plan.stage_rest}",
        start_shift_m="{plan.start_shift_m}",
        start_fov_m="{plan.start_fov_m}",
        tolerance="{inputs.tolerance}",
        blank_between_images="{inputs.blank_between_images}",
        dark_std="{inputs.dark_std}",
        dark_in_a_row="{inputs.dark_in_a_row}",
    ))
    graph.add_node("run", use.block(
        "collect_run",
        keys="{tile.keys}",
        stage_xy_m="{tile.stage_xy_m}",
        fov_m="{tile.fov_m}",
        plan={"workflow": "map_4x4", "fov_m": "{tile.fov_m}", "overlap": "{inputs.overlap}"},
    ))
    graph.add_node("stitch", use.block("stitch_map", run="{run.run}"))
    graph.add_node("home", use.block(
        "return_home",
        xy_m="{plan.centre_xy_m}",
        stage_rest="{plan.stage_rest}",
        shift_m="{plan.start_shift_m}",
        fov_m="{plan.start_fov_m}",
        move_stage="{plan.moves_stage}",
        if_failed="The stitched map is in Tiled; its file was not written.",
    ))
    graph.add_node("save", use.block("save_map", maps=["{stitch.map}"]))

    graph.add_edge(START, "fov")
    graph.add_edge("fov", "plan")
    graph.add_edge("plan", "tile")
    graph.add_conditional_edges("tile", use.when("tile.remaining > 0", then="tile", otherwise="run", max_visits=40))
    graph.add_edge("run", "stitch")
    graph.add_edge("stitch", "home")
    graph.add_edge("home", "save")
    graph.add_edge("save", END)
    return graph


WORKFLOW = Workflow(
    name="map_4x4",
    summary="Map a 4 by 4 grid of scanned images around the current view at the current field of view, checking each tile "
            "against the one before it as it is taken, then stitch it into one map. Its main setting is the overlap (default 0.3); the others have defaults.",
    inputs=INPUTS,
    budget={"max_seconds": 3600, "max_tool_calls": 800},
    build=build,
)
