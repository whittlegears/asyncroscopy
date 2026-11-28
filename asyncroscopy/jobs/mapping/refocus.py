"""Refocus during a map: a Tuner job every N tiles, so the focus cannot wander across a large map.

Off by default. A plan turns it on with ``"refocus": {"every_tiles": 10, "dose_budget_e_per_a2": 300}``
(docs/Operation/agentic_mapping.md, "Refocus during a map"). Before the first tile and then before
every N-th tile, after the stage move and before drift correction and the acquisition, the Mapper
runs one job on its Tuner (``tuner_device_address``) at that tile's position and waits for it.
The Tuner bounds every focus step, counts its own dose, keeps the better focus and puts the field
of view and scan settings back. If it fails, it restores the focus it started from.

* Plan: ``every_tiles`` and ``dose_budget_e_per_a2`` (the most one refocus may give) are required.
  The other fields go to the Tuner as they are (``corrections``, ``strategy``, ``focus_range_m``,
  ``imsize``, ``dwell_s``, ``metric``). ``fov_m`` defaults to the tile's and may not be larger, so a
  refocus never doses outside the tile it sits on.
* Reserve: the Mapper reserves the refocus plan on the Tuner once and releases it, so a plan the
  Tuner would refuse is refused with the map, before anything moves. The map's dose estimate adds
  one refocus budget for each tile that can overlap a spot, so the map's dose budget covers them.
* A refocus that fails leaves the focus as it was, and the map goes on. The summary counts it. A
  Tuner that cannot be reserved or started fails the map (a resume tries again).
* An abort of the map aborts the running refocus, and a resume redoes that tile, refocus included.
* A dry run takes no images, so it runs no refocus, and the tile's record says so.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .profile import InstrumentProfile

KEY = "refocus"
REQUIRED = ("every_tiles", "dose_budget_e_per_a2")
TUNER_FIELDS = frozenset({"dose_budget_e_per_a2", "corrections", "strategy", "focus_range_m", "imsize", "dwell_s", "metric", "fov_m"})
TUNER_COMMANDS = ["reserve", "start", "job_status", "results", "abort", "release"]
FINISHED = frozenset({"done", "failed", "aborted"})
POLL_S = 0.2
ABORT_WAIT_S = 120.0  # how long an aborted refocus may take to put the focus back


def settings(plan: dict) -> dict | None:
    """The plan's resolved refocus settings when refocus is on, else None."""
    refocus = plan.get(KEY)
    return refocus if isinstance(refocus, dict) else None


def resolve(p: dict, profile: InstrumentProfile, tile_size_m: tuple[float, float]) -> None:
    """Check ``p["refocus"]`` at reserve and split it into how often and the Tuner's own plan."""
    refocus = p.get(KEY)
    if refocus is None:
        return
    if not getattr(profile, "can_refocus", False):
        raise ValueError(f"refocus runs a Tuner job, and the {profile.name!r} instrument profile has no focus to tune. "
                         "Nothing was run; resend the plan without refocus")
    missing = [k for k in REQUIRED if k not in refocus]
    if missing:
        raise ValueError(f"refocus needs {' and '.join(missing)}, e.g. {{\"every_tiles\": 10, \"dose_budget_e_per_a2\": 300}}")
    every = refocus["every_tiles"]
    if not isinstance(every, int) or isinstance(every, bool) or every < 1:
        raise ValueError(f"refocus.every_tiles must be a whole number of tiles, at least 1 (got {every!r})")
    tuner_plan = {k: v for k, v in refocus.items() if k != "every_tiles"}
    tile_fov = min(tile_size_m)
    fov = float(tuner_plan.setdefault("fov_m", tile_fov))
    if fov > tile_fov:
        raise ValueError(f"refocus.fov_m {fov:g} m is larger than the {tile_fov:g} m tile, so it would dose outside the tile it refocuses on")
    p[KEY] = {"every_tiles": every, "tuner_plan": tuner_plan}


def due(plan: dict, tile_index: int) -> bool:
    refocus = settings(plan)
    return refocus is not None and tile_index % int(refocus["every_tiles"]) == 0


def dose_per_spot(p: dict, exposures: int) -> float:
    """The most dose refocusing can add to one spot: one refocus budget for each tile that overlaps it."""
    refocus = settings(p)
    return float(refocus["tuner_plan"]["dose_budget_e_per_a2"]) * exposures if refocus else 0.0


def _reply(text: str) -> dict:
    reply = json.loads(text)
    if "error" in reply:
        raise RuntimeError(f"the Tuner refused: {reply.get('error')}: {reply.get('message', '')}".strip())
    return reply


def check_with_tuner(tuner, plan: dict) -> dict[str, list[str]]:
    """Reserve the refocus plan on the Tuner and release it at once; the commands the Tuner drives."""
    reserved = _reply(tuner.reserve(json.dumps({"plan": settings(plan)["tuner_plan"]})))
    tuner.release(json.dumps({"reservation_id": reserved["reservation_id"]}))
    return dict((reserved.get("resolved_plan") or {}).get("drives") or {})


def run(tuner, job: dict, tile_index: int, aborting) -> dict | None:
    """One refocus at the current position; its record, or None when the map was aborted during it."""
    state = job.setdefault(KEY, {"runs": 0, "done": 0, "failed": 0})
    reserved = _reply(tuner.reserve(json.dumps({"plan": settings(job["resolved_plan"])["tuner_plan"]})))
    reservation = {"reservation_id": reserved["reservation_id"]}
    try:
        job_id = _reply(tuner.start(json.dumps(reservation)))["job_id"]
        aborted = False
        abort_deadline = None
        while (status := json.loads(tuner.job_status(json.dumps({"job_id": job_id}))))["state"] not in FINISHED:
            if aborting() and not aborted:
                tuner.abort(json.dumps({"job_id": job_id}))
                aborted, abort_deadline = True, time.time() + ABORT_WAIT_S
            if abort_deadline is not None and time.time() > abort_deadline:
                raise RuntimeError(f"the refocus at tile {tile_index} did not stop within {ABORT_WAIT_S:.0f} s of the map's abort")
            time.sleep(POLL_S)
        if aborted:
            return None
        tune = (json.loads(tuner.results(json.dumps({"job_id": job_id}))).get("summary") or {}).get("tune") or {}
    finally:
        tuner.release(json.dumps(reservation))
    record: dict[str, Any] = {"tile": tile_index, "outcome": status["state"]}
    for key in ("defocus_after_m", "dose_e_per_a2", "sharpness_before", "sharpness_after"):
        if tune.get(key) is not None:
            record[key] = tune[key]
    if status["state"] != "done":
        record["reason"] = tune.get("reason") or status.get("last_error")
    state["runs"] += 1
    state["done" if status["state"] == "done" else "failed"] += 1
    state["last"] = record
    return record


def summary(job: dict) -> dict | None:
    refocus = settings(job.get("resolved_plan") or {})
    if refocus is None:
        return None
    state = job.get(KEY) or {"runs": 0, "done": 0, "failed": 0}
    return {"every_tiles": refocus["every_tiles"], **state}
