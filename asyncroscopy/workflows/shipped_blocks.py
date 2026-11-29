"""The shipped blocks. Each does one thing through MCP tools and workflows connect them.

Tool names are glob patterns like ``*_move_stage`` because each instrument's tools carry its own prefix.
"""

from __future__ import annotations

import base64
import json
import math
import re

import numpy as np
import tifffile

from asyncroscopy import settings
from asyncroscopy.core.map_analysis import AnalysisFailed, stitch_map
from asyncroscopy.core.names import DATA_KEY_IN_TEXT
from asyncroscopy.routines.beam import BEAM_PATH, beam_path_open, beam_path_shut

from .blocks import Block, BlockContext, BlockFailed, Stopped, register_block

MAX_TILES = 2000
MOVES = ("image_shift", "stage")  # the two ways to reach a tile
DEFAULT_MAX_SHIFT_M = 1.0e-6  # per axis, same as scanning_beam.DEFAULT_MAX_IMAGE_SHIFT
# A tile whose pixel std is under this many dark-frame stds has no signal. On the Spectra 300 on 2026-11-28, three dark
# frames (column valves closed) had a HAADF std of 4.14 to 4.22 counts and a lit tile had 4908
# (docs/measurements/2026-11-28_spectra300.md). Thus 3 is far above a dark frame and far below a tile with a sample.
# A tile over vacuum or a hole in the film is as dark on HAADF, so the std alone never stops a map (_check_signal).
DARK_MARGIN = 3.0
NO_SIGNAL_NOTE = "no signal (vacuum or no sample?)"
NOTED_TILES = 10  # the dark tiles a run record lists one by one; the rest are only counted
FROM_SETTING = "setting"  # the dark_std value that means: the stack's ASYNCROSCOPY_DARK_STD
OPEN_PATH = "open"  # _beam_path's answer when the instrument reports every reading of the beam path open
NO_FINITE = "no finite values"  # view_data's stats text for an array with no finite pixel (views._stats)
STD_IN_TEXT = re.compile(r"\bstd (-?\d+(?:\.\d*)?(?:e[+-]?\d+)?)")  # view_data's text: "... mean 423.2, std 4.143, ..."
IMAGE_GROUP = "image"  # where data_writer puts a scanned image's detectors: image/<detector>
LISTED = re.compile(rf"^{IMAGE_GROUP}/([^/:]+): \(", re.MULTILINE)  # view_data's listing of that group: "image/HAADF: (512, 512) uint16"
# The largest side of a stitched map saved as a file. The finest pyramid level under it is saved: 8192 px a side is
# 256 MB at float32, which a desktop viewer opens. The whole map stays in Tiled.
MAX_SAVED_SIDE = 8192


def _move_by(args: dict) -> str:
    by = str(args.get("move_by") or "stage")
    if by not in MOVES:
        raise BlockFailed(f"move_by must be one of {', '.join(MOVES)}, not {by!r}")
    return by


def _numbers(value, count: int, what: str) -> list[float]:
    if isinstance(value, dict):
        value = value.get("position") or value.get("stage") or list(value.values())
    if not isinstance(value, (list, tuple)) or len(value) < count or not all(isinstance(v, (int, float)) for v in value[:count]):
        raise BlockFailed(f"{what} was not {count} numbers: {str(value)[:200]}")
    return [float(v) for v in value]


def _known(value: float) -> float | None:
    """A stage reading as a number, or None when it is unknown (an older AutoScript stage reads NaN for a tilt)."""
    return value if math.isfinite(value) else None


def _stage_reading(value) -> list[float | None]:
    """[x, y, z, alpha, beta] as get_stage reads it, with None for an unknown tilt (null in a workflow's outputs).
    x, y and z must be numbers: no tile can be placed without them."""
    stage = [_known(v) for v in _numbers(value, 5, "the stage position")[:5]]
    if None in stage[:3]:
        raise BlockFailed(f"the stage position has no number for x, y or z: {str(value)[:200]}")
    return stage


async def _move_rest(ctx: BlockContext, rest) -> list[float]:
    """[z, alpha, beta] for a stage move, never with NaN: Tango refuses NaN in a stage write, and a refused move can
    have moved x, y and z already. An unknown value takes what the stage reads now; when that is unknown too, the
    move is refused before any axis moves."""
    if not isinstance(rest, (list, tuple)) or len(rest) < 3:
        raise BlockFailed(f"stage_rest was not [z, alpha, beta]: {str(rest)[:200]}")
    known = [_known(float(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else None for v in rest[:3]]
    if None in known:
        now = [_known(v) for v in _numbers(await ctx.call("*_get_stage"), 5, "the stage position")[2:5]]
        known = [v if v is not None else n for v, n in zip(known, now)]
    if None in known:
        axes = ", ".join(name for name, v in zip(("z", "alpha", "beta"), known) if v is None)
        raise BlockFailed(f"the stage does not report its {axes}, so it was not moved: a move must give every axis a number. "
                          "Check the stage holder at the microscope, then resume")
    return known


async def _plan_grid(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    size, fov, overlap = float(args.get("size_m") or 0.0), float(args.get("fov_m") or 0.0), float(args["overlap"])
    if not 0.0 <= overlap < 0.9:
        raise BlockFailed(f"overlap {overlap} must be from 0 to below 0.9")
    asked = int(args.get("per_side") or 0)  # when given, the tile count sets the size
    if asked < 0:
        raise BlockFailed(f"per_side {asked} must be 0 (work it out from size_m) or above")
    if size < 0 or fov < 0:
        raise BlockFailed("size_m and fov_m must not be negative")
    if size == 0 and asked == 0:
        raise BlockFailed("give size_m (the side of the square) or per_side (tiles along each side); neither was given")
    start_fov = await ctx.call("*_get_fov")  # the run puts this back when it ends
    if isinstance(start_fov, bool) or not isinstance(start_fov, (int, float)) or not start_fov > 0:
        raise BlockFailed(f"the field of view was not a number above 0: {str(start_fov)[:200]}")
    if fov == 0:  # 0: tiles at the field of view the instrument is at now
        fov = float(start_fov)
    stage = _stage_reading(await ctx.call("*_get_stage"))
    centre = args.get("centre_xy_m") or stage[:2]
    step = fov * (1.0 - overlap)
    per_side = asked or (max(1, math.ceil((size - fov) / step - 1e-9) + 1) if size > fov else 1)
    if per_side * per_side > MAX_TILES:
        raise BlockFailed(f"a {size:g} m square at a {fov:g} m field of view is {per_side * per_side} tiles, over the limit of {MAX_TILES}; use a larger fov_m")
    start = -(per_side - 1) * step / 2.0
    tiles = []
    for row in range(per_side):
        cols = range(per_side) if row % 2 == 0 else range(per_side - 1, -1, -1)  # snake order keeps moves short
        for col in cols:
            tiles.append([centre[0] + start + col * step, centre[1] + start + row * step])
    start_shift = [0.0, 0.0]
    if _move_by(args) == "image_shift":
        # Refuse a grid the image shift cannot reach now, before anything moves.
        reach = await ctx.call("*_get_image_shift_limit")
        if isinstance(reach, bool) or not isinstance(reach, (int, float)) or not (math.isfinite(reach) and reach > 0):
            raise BlockFailed(f"the instrument's image shift limit was not a number above 0: {str(reach)[:200]}")
        asked_limit = float(args.get("max_shift_m") or 0.0)
        limit = min(float(reach), asked_limit) if asked_limit > 0 else float(reach)
        furthest = max(max(abs(x - stage[0]), abs(y - stage[1])) for x, y in tiles)
        if furthest > limit * (1 + 1e-9):
            raise BlockFailed(f"this grid needs an image shift of {furthest:.3g} m, over the limit of {limit:.3g} m per axis: "
                              f"map a square of at most {2 * limit + fov:.3g} m around the stage position, or use move_by stage")
        start_shift = _numbers(await ctx.call("*_get_image_shift"), 2, "the image shift")[:2]
    return {"tiles": tiles, "count": len(tiles), "rows": per_side, "cols": per_side, "stage_rest": stage[2:5], "start_xy_m": stage[:2],
            "start_shift_m": start_shift, "start_fov_m": float(start_fov), "fov_m": fov, "size_m": fov + (per_side - 1) * step}


register_block(Block(
    name="plan_grid",
    summary="Plan a square grid of overlapping tiles around the current stage position (or a given centre). Moves nothing.",
    run=_plan_grid,
    inputs={
        "size_m": {"type": "number", "default": 0.0, "doc": "Side of the square to cover, metres. 0: per_side must be given."},
        "fov_m": {"type": "number", "default": 0.0, "doc": "Field of view of one tile, metres. 0: the field of view the instrument is at."},
        "overlap": {"type": "number", "default": 0.3, "doc": "Fraction of a tile shared with its neighbour."},
        "per_side": {"type": "integer", "default": 0, "doc": "Tiles along each side (4 for a 4 by 4 grid); then size_m is not used. 0: as many as size_m needs."},
        "centre_xy_m": {"type": "list", "default": None, "doc": "[x, y] in metres; leave out for the current position."},
        "move_by": {"type": "string", "default": "stage", "doc": "How tiles will be reached: image_shift (the image shift is set, the stage stays still) or stage."},
        "max_shift_m": {"type": "number", "default": 0.0, "doc": "With image_shift: the largest shift per axis, metres; a grid that needs more is "
                                                                 "refused. 0: the instrument's own limit (get_image_shift_limit); never more than it."},
    },
    outputs={"tiles": "list", "count": "integer", "rows": "integer", "cols": "integer", "stage_rest": "list", "start_xy_m": "list",
             "start_shift_m": "list", "start_fov_m": "number", "fov_m": "number", "size_m": "number"},
    tools=("*_get_stage", "*_get_image_shift", "*_get_fov"),
    conditional_tools=("*_get_image_shift_limit",),  # only for move_by image_shift
))


SCAN_BUSY = ("scantask is already active", "scan task is already active")


async def _put_back(ctx: BlockContext, pattern: str, arguments: dict) -> None:
    """Restore a setting even when the run is stopped or failing.

    A restore that fails is noted in ``ctx.unrestored`` and does not raise, so it never hides the failure that led
    here.
    """
    try:
        await ctx.call_always(pattern, arguments)
    except Exception as exc:
        ctx.unrestored.append({"tool": pattern, "arguments": dict(arguments), "error": str(exc)[:300]})


def _dark_stds(args: dict) -> dict[str, float]:
    """The dark-frame std in effect for each detector of the image, {detector: std}; empty: no check.

    dark_std is "setting" (the stack's ASYNCROSCOPY_DARK_STD), null (no check) or {detector: std}.
    """
    given = args.get("dark_std", FROM_SETTING)
    if given == FROM_SETTING:
        given = settings.get().dark_std
    if given is None:
        return {}
    try:
        stds = settings.per_detector(given, "dark_std")
    except ValueError as exc:
        raise BlockFailed(str(exc)) from exc
    if not args.get("detectors"):  # the microscope's default detector: _datasets keeps the ones the image has
        return dict(stds)
    wanted = {str(d).lower() for d in args["detectors"]}
    return {detector: std for detector, std in stds.items() if detector.lower() in wanted}


async def _datasets(ctx: BlockContext, key: str, index: int, stds: dict, signal: dict, named: bool = True) -> dict[str, str]:
    """The dataset of each detector of ``stds``, by the names view_data lists in the image group. Read once a run.
    named False (the map takes the microscope's default detector): a detector the image does not have is left out.
    When that leaves none, the run notes it (signal "note") so the check is not off in silence."""
    if "dataset" not in signal:
        try:
            text = str(await ctx.call("view_data", {"key": key, "format": "text", "dataset": IMAGE_GROUP}))
        except BlockFailed as exc:
            raise BlockFailed(f"{key} has no {IMAGE_GROUP} group of detector images (an acquisition saved as one file, such as a .tiff, "
                              f"has none), so its signal cannot be checked; run the map with dark_std null to map without the check. {exc}") from exc
        stored = {name.lower(): name for name in LISTED.findall(text)}
        missing = [d for d in stds if d.lower() not in stored]
        if not named:
            kept = {d: s for d, s in stds.items() if d.lower() in stored}
            if not kept:
                has = f"images of {', '.join(sorted(stored.values()))}" if stored else f"no detector images in {IMAGE_GROUP}/ (one flat array)"
                signal["note"] = {"tile": index, "key": key, "note": f"no no-signal check runs in this run: the image has {has}, and dark_std is "
                                                                     f"set only for {', '.join(sorted(stds))}"}
            stds, missing = kept, []
        if missing:
            raise BlockFailed(f"{key} has no image of {', '.join(missing)} in {IMAGE_GROUP}/ (it has {sorted(stored.values())}), so the "
                              "signal cannot be checked; give dark_std for the detectors the map takes")
        signal["dataset"] = {d: f"{IMAGE_GROUP}/{stored[d.lower()]}" for d in stds}
    return signal["dataset"]


async def _pixel_std(ctx: BlockContext, key: str, dataset: str) -> float:
    text = str(await ctx.call("view_data", {"key": key, "format": "text", "dataset": dataset}))
    found = STD_IN_TEXT.search(text)
    if not found and NO_FINITE in text:
        raise BlockFailed(f"{dataset} of {key} has no finite pixels (each is NaN or infinite), so its signal cannot be checked: "
                          "the acquisition gave no data")
    if not found:
        raise BlockFailed(f"view_data gave no pixel std for {dataset} of {key}, so its signal cannot be checked: {text[:200]}")
    return float(found.group(1))


async def _beam_path(ctx: BlockContext) -> str | None:
    """Why the beam cannot get to the detector, OPEN_PATH, or None when the instrument does not say. The readings are
    the get_parameters of the device that takes the scanned image."""
    acquire = await ctx.resolve("*_acquire_scanned_image")
    tool = acquire.removesuffix("acquire_scanned_image") + "get_parameters"
    if tool not in await ctx.tool_names():
        return None
    readings = await ctx.call(tool)
    if not isinstance(readings, dict):
        return None
    return beam_path_shut(readings) or (OPEN_PATH if beam_path_open(readings) else None)


async def _check_signal(ctx: BlockContext, args: dict, key: str, index: int, signal: dict) -> None:
    """Check that an image has signal: on at least one detector its pixel std is DARK_MARGIN dark-frame stds or more.

    A dark image stops the map when the instrument reports the beam path blocked. A tile over vacuum or a hole in the
    film is as dark on HAADF, so when it reports every reading of the path open the tile is noted and the map goes
    on. When it does not, the map stops after dark_in_a_row dark images in a row. The path is read once for each run
    of dark images. ``signal`` keeps the stds in effect, the datasets, the count and the first dark tiles.
    """
    stds = _dark_stds(args)
    if stds:
        datasets = await _datasets(ctx, key, index, stds, signal, named=bool(args.get("detectors")))
        # A resumed run keeps the datasets of its start; the setting's keys may differ in case since then.
        given = {d.lower(): s for d, s in stds.items()}
        gone = [d for d in datasets if d.lower() not in given]
        if gone:
            raise BlockFailed(f"this run checks {', '.join(datasets)} since its start, but dark_std now gives no std for {', '.join(gone)} "
                              f"(it gives {', '.join(sorted(stds))}); resume with the dark_std the run started with, or start the map again")
        stds = {d: given[d.lower()] for d in datasets}
    signal["dark_std"] = stds
    if not stds:
        return
    read = {d: await _pixel_std(ctx, key, datasets[d]) for d in stds}
    if any(read[d] >= DARK_MARGIN * stds[d] for d in stds):
        signal["in_a_row"] = 0
        return
    signal["in_a_row"] = in_a_row = int(signal.get("in_a_row", 0)) + 1
    what = (f"tile {index} ({key}): its pixel std is " + ", ".join(f"{read[d]:.4g} on {d}" for d in stds)
            + f", under {DARK_MARGIN:g} times the dark frame (" + ", ".join(f"{stds[d]:.4g}" for d in stds) + ")"
            + ("; a std of 0 is one value in every pixel: no signal, or a saturated detector" if 0 in read.values() else ""))
    if in_a_row == 1:
        signal["path"] = await _beam_path(ctx)
    path = signal.get("path")
    if path not in (OPEN_PATH, None):
        raise BlockFailed(f"no signal at {what}: {path}. The map stopped here; resume the run when the beam gets to the detector.")
    if path is None and in_a_row >= int(args["dark_in_a_row"]):
        raise BlockFailed(f"no signal at {what}, and the last {in_a_row} images had none. The instrument does not report every "
                          f"reading of the beam path ({', '.join(BEAM_PATH)}), so the map stops: look at the beam path, then "
                          "resume the run. To map over vacuum or holes in the film, start the map again with a larger "
                          "dark_in_a_row, or with dark_std null.")
    signal["no_signal"] = int(signal.get("no_signal", 0)) + 1
    noted = signal.setdefault("no_signal_tiles", [])
    if len(noted) < NOTED_TILES:
        noted.append({"tile": index, "key": key, "std": read, "note": NO_SIGNAL_NOTE})


async def _expose(ctx: BlockContext, args: dict, index: int, signal: dict) -> str:
    """Unblank the beam, take one scanned image, blank again (unless blank_between_images is off) and check that the
    image has signal (``_check_signal``, which keeps its count in ``signal``). Returns the image's data key."""
    key, failure = None, None
    try:
        await ctx.call("*_unblank_beam")
        key = await ctx.call("*_acquire_scanned_image", {"detector_list": list(args["detectors"])})
    except BlockFailed as exc:
        if any(text in str(exc).lower() for text in SCAN_BUSY):
            failure = BlockFailed(f"tile {index} was not taken: a scan is already running on the microscope (its own software's live view or an "
                                  "acquisition). Stop that scan at the microscope, then resume this run; nothing is repeated. "
                                  f"The instrument said: {str(exc)[:300]}")
            failure.__cause__ = exc
        else:
            failure = exc
    except BaseException as exc:
        failure = exc
    # Blank the beam after a failure always, else when asked. If blanking fails, the error still says why the tile
    # failed or which image was taken. With blank_between_images off, the tile block blanks it (_blank_kept_beam).
    if failure is not None or args.get("blank_between_images", True):
        try:
            await ctx.call_always("*_blank_beam")
        except Exception as blank_error:
            if failure is not None:
                raise BlockFailed(f"{failure} (and the beam could not be blanked after it: {str(blank_error)[:300]})") from failure
            taken = f"; tile {index} was taken as {key}, and is taken again when the run is resumed" if isinstance(key, str) else ""
            raise BlockFailed(f"the beam could not be blanked after tile {index}{taken}: {str(blank_error)[:300]}") from blank_error
    if failure is not None:
        raise failure
    if not isinstance(key, str):
        raise BlockFailed(f"the acquisition at tile {index} gave no data key: {str(key)[:200]}")
    await _check_signal(ctx, args, key, index, signal)
    return key


# What _check_signal calls, only with a dark-frame std. An endpoint without get_parameters cannot say whether the beam
# path is blocked; one without view_data fails the check after the image is taken.
SIGNAL_TOOLS = ("view_data", "*_get_parameters")


async def _blank_kept_beam(ctx: BlockContext, args: dict, cleanup: bool = False) -> None:
    """With blank_between_images off, blank the beam before a stage move and when a tile block's visit ends, so it is
    never left on through a move, a stitch or a save. A failed blank raises, so nothing moves with the beam on;
    on the ``cleanup`` path it is only noted, so it never hides why a visit failed."""
    if not args.get("blank_between_images", True):
        await (_put_back(ctx, "*_blank_beam", {}) if cleanup else ctx.call("*_blank_beam"))


# The inputs of every block that takes images with _expose.
EXPOSE_INPUTS = {
    "blank_between_images": {"type": "boolean", "default": True,
                             "doc": "Blank the beam after each image. False: the beam stays on, parked on one spot of the sample, while the "
                                    "next image is set up (image shift, checks), which adds dose there; it is blanked before each stage "
                                    "move and when the tiles end or fail."},
    "dark_std": {"type": "any", "default": FROM_SETTING,
                 "doc": f'Pixel std of a dark frame (no beam) per detector, in its counts: {{"haadf": 4.2}}, measured at one gain and '
                        f"dwell, so measure it again when they change. A tile under {DARK_MARGIN:g} times it on every detector has no "
                        "signal: the map stops when the instrument reports the beam path blocked, else notes the tile and goes on. "
                        f"\"{FROM_SETTING}\": the stack's ASYNCROSCOPY_DARK_STD. null: no check."},
    "dark_in_a_row": {"type": "integer", "default": 3, "min": 1,
                      "doc": "On an instrument that does not report every reading of its beam path: stop after this many images in a "
                             "row with no signal."},
}


async def _acquire_tile(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    tiles = args["tiles"]
    index = int(previous["index"]) + 1 if previous else 0
    keys = list(previous["keys"]) if previous else []
    taken_at = list(previous.get("stage_xy_m") or []) if previous else []
    signal = dict(previous.get("signal") or {}) if previous else {}
    if index >= len(tiles):
        return {"index": index - 1, "remaining": 0, "keys": keys, "last_key": keys[-1] if keys else None, "stage_xy_m": taken_at, "signal": signal}
    x, y = _numbers(tiles[index], 2, f"tile {index}")
    rest = await _move_rest(ctx, args["stage_rest"])  # before anything moves
    by_shift = _move_by(args) == "image_shift"
    home_shift = _numbers(args.get("start_shift_m") or [0.0, 0.0], 2, "start_shift_m")[:2]
    home_fov = args.get("start_fov_m")
    try:
        # Set on every tile because a run that failed put the old field of view back before it was resumed.
        await ctx.call("*_set_fov", {"fov": float(args["fov_m"])})
        if by_shift:
            origin = _numbers(args.get("origin_xy_m"), 2, "origin_xy_m (plan_grid's start_xy_m)")
            try:
                await ctx.call("*_set_image_shift", {"shift": [x - origin[0], y - origin[1]]})
                shift = _numbers(await ctx.call("*_get_image_shift"), 2, f"the image shift at tile {index}")[:2]
                reported = [origin[0] + shift[0], origin[1] + shift[1]]
                key = await _expose(ctx, args, index, signal)
            finally:
                # Put the image shift back after every tile so a stopped run never leaves it shifted.
                await _put_back(ctx, "*_set_image_shift", {"shift": home_shift})
        else:
            await _blank_kept_beam(ctx, args)
            await ctx.call("*_move_stage", {"position": [x, y, *rest]})
            # Read where the stage really stopped. The map uses this when an image records no position.
            reported = _numbers(await ctx.call("*_get_stage"), 2, f"the stage position at tile {index}")[:2]
            key = await _expose(ctx, args, index, signal)
        if index == len(tiles) - 1:
            await _blank_kept_beam(ctx, args)
    except BaseException:  # on any failure or stop, put back the field of view and the stage
        await _blank_kept_beam(ctx, args, cleanup=True)
        if not by_shift and args.get("origin_xy_m"):
            # A resumed run moves to this tile again, so going back loses nothing.
            home_xy = _numbers(args["origin_xy_m"], 2, "origin_xy_m (plan_grid's start_xy_m)")[:2]
            await _put_back(ctx, "*_move_stage", {"position": [*home_xy, *rest]})
        if home_fov:
            await _put_back(ctx, "*_set_fov", {"fov": float(home_fov)})
        raise
    keys.append(key)
    taken_at.append(reported)
    return {"index": index, "remaining": len(tiles) - index - 1, "keys": keys, "last_key": key, "stage_xy_m": taken_at, "signal": signal}


register_block(Block(
    name="acquire_tile",
    summary="Take the next tile of a planned grid: go there (by image shift, or by moving the stage), read where it is, unblank, acquire one scanned image, blank; "
            "an image shift is put back after every tile, and the field of view if the tile fails. With dark_std it checks that "
            "each image has signal (output 'signal'). Visit it in a loop while its 'remaining' output is above 0.",
    run=_acquire_tile,
    inputs={
        "tiles": {"type": "list", "doc": "plan_grid's tiles."},
        "fov_m": {"type": "number", "doc": "Field of view of one tile, metres."},
        "stage_rest": {"type": "list", "doc": "[z, alpha, beta] kept for every move (plan_grid's stage_rest)."},
        "detectors": {"type": "list", "default": [], "doc": "Detectors of the scanned image; [] (the default): the microscope's default detector."},
        "move_by": {"type": "string", "default": "stage", "doc": "image_shift: set the image shift for each tile and leave the stage still; stage: move the stage."},
        "origin_xy_m": {"type": "list", "default": None, "doc": "With image_shift: the stage [x, y] the shifts are measured from (plan_grid's start_xy_m)."},
        "start_shift_m": {"type": "list", "default": None, "doc": "With image_shift: the image shift to go back to after every tile (plan_grid's start_shift_m); left out: [0, 0]."},
        "start_fov_m": {"type": "number", "default": None, "doc": "The field of view to put back if the tile fails or the run is stopped (plan_grid's start_fov_m)."},
        **EXPOSE_INPUTS,
    },
    outputs={"index": "integer", "remaining": "integer", "keys": "list", "last_key": "string", "stage_xy_m": "list", "signal": "object"},
    tools=("*_set_fov", "*_move_stage", "*_get_stage", "*_set_image_shift", "*_get_image_shift", "*_unblank_beam", "*_acquire_scanned_image",
           "*_blank_beam"),
    conditional_tools=SIGNAL_TOOLS,
    always=("*_blank_beam",),
    acts=True,
))


async def _return_stage(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    x, y = _numbers(args["xy_m"], 2, "xy_m")
    await ctx.call("*_move_stage", {"position": [x, y, *await _move_rest(ctx, args["stage_rest"])]})
    return {"xy_m": [x, y]}


register_block(Block(
    name="return_stage",
    summary="Move the stage to a position, usually back to where the workflow started.",
    run=_return_stage,
    inputs={"xy_m": {"type": "list", "doc": "[x, y] in metres."}, "stage_rest": {"type": "list", "doc": "[z, alpha, beta]."}},
    outputs={"xy_m": "list"},
    tools=("*_move_stage", "*_get_stage"),
    acts=True,
))


async def _saying(args: dict, step) -> dict:
    """Run a home step; when it fails, add its if_failed text to the error, so the run record says what did not happen
    after it (the map file that is written after home)."""
    try:
        return await step
    except BlockFailed as exc:
        if not args.get("if_failed"):
            raise
        raise BlockFailed(f"{exc}. {args['if_failed']}") from exc


# The input of the blocks that put the instrument back, for the workflow to say what comes after them.
IF_FAILED_INPUT = {"type": "string", "default": "", "doc": "Added to the error when this step fails: what the run then did not do."}


async def _return_start(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    return await _saying(args, _go_start(ctx, args, previous))


async def _go_start(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    if args.get("fov_m"):
        await ctx.call("*_set_fov", {"fov": float(args["fov_m"])})
    if _move_by(args) == "image_shift":
        shift = _numbers(args.get("shift_m"), 2, "shift_m (plan_grid's start_shift_m)")[:2]
        await ctx.call("*_set_image_shift", {"shift": shift})
        return {"xy_m": _numbers(args["xy_m"], 2, "xy_m")[:2], "shift_m": shift}
    out = await _return_stage(ctx, args, previous)
    return {**out, "shift_m": []}


register_block(Block(
    name="return_start",
    summary="Put the instrument back where a tile loop started: the image shift it had (move_by image_shift) or the stage position (move_by stage), and the field of view.",
    run=_return_start,
    inputs={"xy_m": {"type": "list", "doc": "The stage [x, y] at the start, metres (plan_grid's start_xy_m)."},
            "stage_rest": {"type": "list", "doc": "[z, alpha, beta]."},
            "move_by": {"type": "string", "default": "stage", "doc": "image_shift or stage: what the tile loop moved."},
            "shift_m": {"type": "list", "default": None, "doc": "With image_shift: the image shift at the start (plan_grid's start_shift_m)."},
            "fov_m": {"type": "number", "default": None, "doc": "The field of view to put back (plan_grid's start_fov_m); left out: it stays as the tiles had it."},
            "if_failed": IF_FAILED_INPUT},
    outputs={"xy_m": "list", "shift_m": "list"},
    tools=("*_move_stage", "*_get_stage", "*_set_image_shift", "*_set_fov"),
    acts=True,
))


async def _collect_run(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    request = {"image_keys": list(args["keys"]), "plan": dict(args.get("plan") or {})}
    if args.get("stage_xy_m") and args.get("fov_m"):  # used to place images that record no position
        request.update(stage_xy_m=[list(xy) for xy in args["stage_xy_m"]], fov_m=float(args["fov_m"]))
    spectra = _spectra_by_tile(request["image_keys"], args.get("spectrum_keys") or [], args.get("spectrum_tiles") or [])
    if any(spectra):
        if not args.get("spectra_at"):
            raise BlockFailed("spectrum_keys needs spectra_at, where on each tile the spectra were taken")
        request.update(spectrum_keys=spectra, spectra_at=_numbers(args["spectra_at"], 2, "spectra_at")[:2])
    reply = await ctx.analyse("collect_map_run", request)
    if not isinstance(reply, dict) or "run" not in reply:
        raise BlockFailed(f"collect_map_run gave no run: {str(reply)[:300]}")
    return {"run": reply["run"], "tiles": int(reply.get("tiles", len(args["keys"]))), "spectra": int(reply.get("spectra") or 0),
            "note": str(reply.get("note") or "")}


def _spectra_by_tile(image_keys: list, spectrum_keys: list, spectrum_tiles: list) -> list[str]:
    """One entry per image: the key of the spectrum taken on it, "" for none. Spectra on tiles of another run are left out."""
    if len(spectrum_keys) != len(spectrum_tiles):
        raise BlockFailed(f"spectrum_keys has {len(spectrum_keys)} keys for {len(spectrum_tiles)} tiles in spectrum_tiles; give the tile of each")
    position = {str(key): k for k, key in enumerate(image_keys)}
    out = [""] * len(image_keys)
    for spectrum, tile in zip(spectrum_keys, spectrum_tiles):
        k = position.get(str(tile))
        if not spectrum or k is None:
            continue
        if out[k]:
            raise BlockFailed(f"tile {tile} has two spectra, {out[k]} and {spectrum}; a run keeps one per tile")
        out[k] = str(spectrum)
    return out


register_block(Block(
    name="collect_run",
    summary="Gather acquired tile images into one map run that can be stitched.",
    run=_collect_run,
    inputs={"keys": {"type": "list", "doc": "The tiles' data keys (acquire_tile's keys)."},
            "plan": {"type": "object", "default": None, "doc": "Facts to keep with the run (size, field of view)."},
            "stage_xy_m": {"type": "list", "default": None, "doc": "Where the stage was for each tile (acquire_tile's stage_xy_m): places tiles that record no position."},
            "fov_m": {"type": "number", "default": None, "doc": "Field of view of every tile, metres; needed with stage_xy_m."},
            "spectrum_keys": {"type": "list", "default": None, "doc": "Keys of EDS point spectra taken on the tiles (spectrum_here's keys); the map marks each where it was taken."},
            "spectrum_tiles": {"type": "list", "default": None, "doc": "The tile each of spectrum_keys was taken on (spectrum_here's at)."},
            "spectra_at": {"type": "list", "default": None, "doc": "Where on each tile the spectra were taken: [x, y] fractions, x from the left, y from the top."}},
    outputs={"run": "string", "tiles": "integer", "spectra": "integer", "note": "string"},
    analysis_tools=("collect_map_run",),
))


async def _stitch_map(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    try:
        stitched = await stitch_map(ctx.analyse, str(args["run"]), refine=bool(args["refine"]), stage_sigma_m=float(args["stage_sigma_m"]) if args.get("stage_sigma_m") else None)
    except AnalysisFailed as exc:
        raise BlockFailed(f"stitching {args['run']} failed: {exc}") from exc
    return {"map": stitched["map"], "summary": stitched["summary"]}


register_block(Block(
    name="stitch_map",
    summary="Stitch a map run into one zoomable map and wait for it.",
    run=_stitch_map,
    inputs={"run": {"type": "string", "doc": "The run's key (collect_run's run)."},
            "refine": {"type": "boolean", "default": True, "doc": "Refine tile positions by matching overlaps; turn off for blank samples."},
            "stage_sigma_m": {"type": "number", "default": None, "doc": "1-sigma error of the stage positions, metres; bounds the overlap search. 0 or left out: 5 % of the field of view."}},
    outputs={"map": "string", "summary": "object"},
    analysis_tools=("assemble_map", "analysis_job_status", "analysis_job_results"),
))


async def _save_map(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    files, notes = [], []
    for key in [m for m in args["maps"] if m]:
        try:
            files.append(await _save_one_map(ctx, str(key), int(args["max_side"])))
        # The map is in Tiled, so a copy that fails, or is stopped or out of budget, is a note: the map run still ends done.
        except (BlockFailed, Stopped, OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"{key} was not saved as a file: {str(exc)[:300]}")
    return {"files": files, "note": "; ".join(notes)}


async def _save_one_map(ctx: BlockContext, key: str, most: int) -> str:
    if ctx.out_dir is None:
        raise BlockFailed("this run has no folder to save the map in")
    info = await ctx.analyse("map_info", {"map": key})
    pyramid = info.get("pyramid") if isinstance(info, dict) else None
    if not pyramid:
        raise BlockFailed(f"map_info gave no pyramid for {key}: {str(info)[:300]}")
    level = next((lv for lv in pyramid if max(lv["shape"]) <= most), pyramid[-1])  # the finest that fits, else the coarsest
    rows, cols = level["chunks"]
    pixels = np.zeros(level["shape"], dtype=np.dtype(level["dtype"]))
    for i in range(len(rows)):
        for j in range(len(cols)):
            block = await ctx.analyse("read_map_block", {"map": key, "level": int(level["level"]), "block": [i, j]}, structured=True)
            if not isinstance(block, dict) or "data" not in block:
                raise BlockFailed(f"read_map_block gave no pixels for block {[i, j]} of {key}: {str(block)[:300]}")
            data = np.frombuffer(base64.b64decode(block["data"]), dtype=np.dtype(block["dtype"])).reshape(block["shape"])
            r0, c0 = sum(rows[:i]), sum(cols[:j])
            pixels[r0:r0 + data.shape[0], c0:c0 + data.shape[1]] = data
    path = ctx.out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = {"map": key, "level": level["level"], "pixel_size_m": level.get("pixel_size_m"), "origin_xy_m": level.get("origin_xy_m"),
             "axes": info.get("axes")}
    tifffile.imwrite(str(path), pixels, description=json.dumps(frame))
    ctx.files.append(str(path))
    return str(path)


register_block(Block(
    name="save_map",
    summary="Save stitched maps as TIFF files in the run's folder, each at the finest pyramid level up to max_side pixels a side, "
            "with its pixel size and stage origin. The run record lists the files. A map that cannot be saved is a note, not a "
            "failure: it stays in Tiled.",
    run=_save_map,
    inputs={"maps": {"type": "list", "doc": 'The stitched maps\' keys: ["{stitch.map}"], or a keep node\'s items.'},
            "max_side": {"type": "integer", "default": MAX_SAVED_SIDE, "doc": "The largest side of a saved image, pixels; a larger map is saved at a coarser level."}},
    outputs={"files": "list", "note": "string"},
    analysis_tools=("map_info", "read_map_block"),
))


SERVERS = ("instrument", "analysis")


async def _run_tool(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    arguments = args.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise BlockFailed(f"arguments must be a mapping of the tool's arguments, not {str(arguments)[:200]}")
    server = str(args.get("server") or "instrument")
    if server not in SERVERS:
        raise BlockFailed(f"server must be one of {', '.join(SERVERS)}, not {server!r}")
    result = await (ctx.analyse if server == "analysis" else ctx.call)(str(args["tool"]), arguments)
    return {"result": result, "key": result if isinstance(result, str) and DATA_KEY_IN_TEXT.fullmatch(result) else None}


register_block(Block(
    name="run_tool",
    summary="Call one tool of the instrument endpoint (or of the analysis server) with fixed arguments: the general step, for anything "
            "no other block does. The tool is named in the workflow itself, so whoever approves it sees every tool it can call. "
            "Two of these on parallel branches are called at the same time.",
    run=_run_tool,
    inputs={
        "tool": {"type": "string", "doc": "The tool's name, written out (not taken from an input or another node). A leading *_ stands for "
                                          "the instrument's own prefix: *_acquire_spectrum."},
        "arguments": {"type": "object", "default": None, "doc": 'The tool\'s arguments as {name: value}; a value may be "{inputs.name}" or "{node.output}".'},
        "server": {"type": "string", "default": "instrument", "doc": "instrument or analysis: which server has the tool."},
    },
    outputs={"result": "any", "key": "string"},
    acts=True,
    tool_input="tool",
))


async def _ask_person(ctx: BlockContext, args: dict, previous: dict | None) -> dict:
    question = str(args.get("question") or "").strip()
    if not question:
        raise BlockFailed("question is empty: say what the person is to decide")
    options = [str(o) for o in (args.get("options") or [])]
    answer = ctx.ask({"question": question, "options": options, "show": args.get("show")})
    if options:
        chosen = next((o for o in options if o.strip().lower() == str(answer).strip().lower()), None)
        if chosen is None:
            raise BlockFailed(f"the answer {str(answer)[:200]!r} is not one of {options}")
        answer = chosen
    return {"answer": answer, "question": question}


register_block(Block(
    name="ask_person",
    summary="Stop and ask a person a question (a go-ahead, a choice, a recommendation), and wait for the answer. Nothing runs while "
            'it waits. Branch on the answer with a condition: ok.answer == "yes".',
    run=_ask_person,
    inputs={
        "question": {"type": "string", "doc": "What the person is to decide, in a sentence they can answer without reading the workflow."},
        "options": {"type": "list", "default": None, "doc": 'The answers allowed, as text (["yes", "no"]); left out: any answer.'},
        "show": {"type": "any", "default": None, "doc": 'What the person should look at first, usually a data key: "{image.key}".'},
    },
    outputs={"answer": "any", "question": "string"},
))
