"""Plan a map tile by tile: beam shift inside blocks, the stage between them.

Beam (image) shift places the probe far more precisely than the stage, which
lands nanometres off, with backlash and settling, while an atomic-resolution
pixel is tens of picometres. But beam shift reaches only a short way. So the
grid is cut into blocks small enough that every tile in a block is reached by
beam shift from the block's centre, and the stage moves only from block to block
(the hybrid montage SerialEM also uses). With ``mover="beam_shift"`` the whole
grid is one block and the stage never moves; with ``mover="stage"`` every tile
is its own stage move, as ``acquire_map_grid`` does.

Positions here are view positions in pixels, (rows, cols), relative to the
centre of the grid, which sits at the view the map starts from. A mover's
calibration (``StageCalibration``: content shift in pixels per metre) turns a
view offset into a move: the content moves opposite to the view.

No Tango here; the workflow sends the moves.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from asyncroscopy.mapping.calibration import StageCalibration

MOVERS = ("hybrid", "beam_shift", "stage")


def calibration(data: dict | StageCalibration) -> StageCalibration:
    return data if isinstance(data, StageCalibration) else StageCalibration(**data)


def move_for_view(cal: dict | StageCalibration, view_px: Sequence[float]) -> list[float]:
    """The move (metres, along the mover's own axes) that moves the view by ``view_px`` (rows, cols)."""
    dx, dy = calibration(cal).stage_offset(float(view_px[0]), float(view_px[1]))
    return [dx, dy]


def view_for_move(cal: dict | StageCalibration, move_m: Sequence[float]) -> list[float]:
    """The view offset (rows, cols) in pixels that a move of ``move_m`` gives."""
    rows, cols = calibration(cal).image_shift(float(move_m[0]), float(move_m[1]))
    return [-rows, -cols]


def grid_views(rows: int, cols: int, step_px: float) -> dict[tuple[int, int], list[float]]:
    """Each tile's view position (rows, cols) in pixels, relative to the grid's centre."""
    return {(r, c): [(r - (rows - 1) / 2.0) * step_px, (c - (cols - 1) / 2.0) * step_px]
            for r in range(rows) for c in range(cols)}


def _fits(shift_cal, shift_start, views, max_shift_m) -> bool:
    if not max_shift_m:
        return True
    centre = np.mean(views, axis=0)
    return all(math.hypot(*np.add(shift_start, move_for_view(shift_cal, np.subtract(v, centre)))) <= max_shift_m
               for v in views)


def block_size(rows: int, cols: int, step_px: float, shift_cal, shift_start: Sequence[float], max_shift_m: Optional[float]) -> tuple[int, int]:
    """The largest block (rows, cols) whose tiles beam shift reaches from the block's centre, most tiles first."""
    views = grid_views(rows, cols, step_px)
    best = (1, 1)
    for kr in range(1, rows + 1):
        for kc in range(1, cols + 1):
            corners = [views[(r, c)] for r in (0, kr - 1) for c in (0, kc - 1)]
            if _fits(shift_cal, shift_start, corners, max_shift_m) and (kr * kc, -abs(kr - kc)) > (best[0] * best[1], -abs(best[0] - best[1])):
                best = (kr, kc)
    return best


def _snake(items_rows: int, items_cols: int) -> list[tuple[int, int]]:
    return [(r, c) for r in range(items_rows)
            for c in (range(items_cols) if r % 2 == 0 else range(items_cols - 1, -1, -1))]


def plan_tiles(
    rows: int,
    cols: int,
    step_px: float,
    mover: str,
    shift_cal: Optional[dict] = None,
    stage_cal: Optional[dict] = None,
    shift_start: Sequence[float] = (0.0, 0.0),
    max_shift_m: Optional[float] = None,
) -> dict:
    """The acquisition order and, for each tile, its block and intended view.

    Returns ``{"mover", "block_size", "blocks": {id: {"view_px", "stage_offset_m"}},
    "tiles": [{"row", "col", "block", "view_px"}], "problems"}``. A block's
    ``stage_offset_m`` is the stage move from the start to its centre; a tile's
    beam shift is worked out when it is taken, so a correction can be added.
    """
    problems: list[str] = []
    if mover not in MOVERS:
        return {"problems": [f"mover must be one of {MOVERS}, got {mover!r}"]}
    if mover in ("hybrid", "beam_shift") and shift_cal is None:
        problems.append(f"mover {mover!r} needs a beam-shift calibration")
    if mover in ("hybrid", "stage") and stage_cal is None:
        problems.append(f"mover {mover!r} needs a stage calibration")
    if problems:
        return {"problems": problems}
    views = grid_views(rows, cols, step_px)
    if mover == "stage":
        size = (1, 1)
    elif mover == "beam_shift":
        size = (rows, cols)
        if not _fits(shift_cal, shift_start, list(views.values()), max_shift_m):
            problems.append(f"beam shift cannot reach the whole {rows} x {cols} grid within {max_shift_m:.3g} m; use mover 'hybrid'")
    else:
        size = block_size(rows, cols, step_px, shift_cal, shift_start, max_shift_m)
        if size == (1, 1) and max_shift_m and not _fits(shift_cal, shift_start, [views[(0, 0)]], max_shift_m):
            problems.append("the starting beam shift is already beyond max_shift_m")
    kr, kc = size
    block_rows, block_cols = math.ceil(rows / kr), math.ceil(cols / kc)
    blocks, tiles = {}, []
    for br, bc in _snake(block_rows, block_cols):
        members = [(r, c) for r in range(br * kr, min(rows, (br + 1) * kr)) for c in range(bc * kc, min(cols, (bc + 1) * kc))]
        centre = np.mean([views[m] for m in members], axis=0).tolist()
        block_id = f"{br},{bc}"
        stage_offset = move_for_view(stage_cal, centre) if mover != "beam_shift" else [0.0, 0.0]
        blocks[block_id] = {"view_px": centre, "stage_offset_m": stage_offset}
        r0, c0 = br * kr, bc * kc
        local = [(r0 + r, c0 + c) for r, c in _snake(kr, kc) if (r0 + r, c0 + c) in members]
        for r, c in local:
            tiles.append({"row": r, "col": c, "block": block_id, "view_px": views[(r, c)]})
    return {"mover": mover, "block_size": [kr, kc], "blocks": blocks, "tiles": tiles, "problems": problems}


def frame_centres(views_px: Sequence[Sequence[float]], origin_xy_m: Sequence[float], pixel_size_m: float) -> list[list[float]]:
    """Tile centres in pyTEMlib's frame (columns along +x, rows along +y), in metres, from view positions."""
    return [[float(origin_xy_m[0]) + float(v[1]) * pixel_size_m, float(origin_xy_m[1]) + float(v[0]) * pixel_size_m]
            for v in views_px]
