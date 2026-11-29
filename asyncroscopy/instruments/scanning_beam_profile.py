"""The map profile every scanning-beam instrument shares: ``ScanningBeamProfile``.

It drives the instrument through the command subset of ``ScanningBeamInstrument``: ``move_stage``,
``get_stage``, ``set_fov``, ``acquire_scanned_image``, ``blank_beam`` and ``unblank_beam`` on the microscope,
and the SCAN device's ``imsize``, ``dwell_time`` and ``scan_region``. The beam is blanked between tiles and
whenever the job stops, and unblanked only while a tile or revisit image is acquired. The budget is electron
dose: ``dose_e_per_a2`` (the plan's ``dose_budget_e_per_a2``), counted where overlapping tiles stack and refused
on a real instrument when the beam current is only assumed; a budgeted job checks the current again when it
starts or resumes (asyncroscopy/routines/beam.py).

Its own Mapper settings (``settings``; set under the Mapper's ``properties:``): ``scan_device_address`` and
``max_beam_current_age_s``. The current is the microscope's own (``get_parameters``): measured, or its
``default_beam_current_pa``, assumed. A plan without ``detectors`` uses the instrument's ``default_detector``,
and live drift tracking (plan ``drift.track``) moves the image by ``set_image_shift`` within the instrument's
``image_shift_limit_m``.

The modalities register their subclasses: ``stem`` in electron_microscope/map_profile.py and ``sem`` in
scanning_electron_microscope/map_profile.py.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import tango

from asyncroscopy.jobs.mapping.plan import stated_dose
from asyncroscopy.jobs.mapping.profile import Cost, InstrumentProfile, Setting
from asyncroscopy.routines.beam import DEFAULT_MAX_BEAM_CURRENT_AGE_S, BeamCurrentRefused, beam_current, beam_path_shut, beam_path_unread, check_current_at_start
from asyncroscopy.routines.dose import EDS_DOSE_SPREAD_M, frame_dose
from asyncroscopy.routines.grid import max_exposures

BEAM_COMMANDS = ("move_stage", "get_stage", "set_fov", "acquire_scanned_image", "blank_beam", "unblank_beam")
DOSE_BUDGET = "dose_e_per_a2"
# Spectrometers: never an imaging detector in a map plan's detectors.
SPECTRUM_DETECTORS = frozenset({"eds", "edx", "eels", "cl", "wds"})
BEAM_SETTINGS = {
    "scan_device_address": Setting(str, "asyncroscopy/scan/default", "SCAN settings device (imsize, dwell_time, scan_region)."),
    "max_beam_current_age_s": Setting(
        float, DEFAULT_MAX_BEAM_CURRENT_AGE_S, "Oldest screen-current measurement a dose budget accepts on hardware (asyncroscopy/routines/beam.py says why 15 min).",
    ),
    "send_current_axes": Setting(
        bool, False, "Send z and the tilts a tile move leaves alone as the stage reads them, not NaN: for an older "
        "microscope server whose Tango STAGE.position write refuses NaN (initial-testing edf0d7e). This repository's "
        "servers keep a NaN axis where it is themselves, from where it was last sent.",
    ),
}


class ScanningBeamProfile(InstrumentProfile):
    """A scanned electron beam: stage moves, a blanker, a field of view, an image per tile, electron dose."""

    plan_fields = frozenset({"imsize", "dwell_s", "detectors", "dose_budget_e_per_a2", "z_m"})
    plan_defaults = {"imsize": 512, "dwell_s": 1e-6}
    plan_example = {"size_m": [6e-7, 6e-7], "fov_m": 1.6e-7}  # a 600 nm square around the current stage position
    image_fields = frozenset({"imsize", "dwell_s", "detectors"})
    budget_fields = {"dose_budget_e_per_a2": DOSE_BUDGET}
    settings = BEAM_SETTINGS
    needs = {"microscope_device_address": BEAM_COMMANDS}
    # The instrument_type values this profile drives. A plan for any other instrument is refused at reserve.
    instrument_types: tuple[str, ...] = ()

    # Live drift tracking moves the image with set_image_shift, which uses the image shift deflector by default.
    image_shift_commands = ("set_image_shift", "get_image_shift")

    @property
    def image_shift_limit_m(self) -> float:
        """How far the instrument lets the image move without the stage (its max_image_shift)."""
        return float(self.instrument().read_attribute("image_shift_limit_m").value)

    def shift_to_stage(self, job: dict) -> np.ndarray:
        """The instrument's image-shift-to-stage transform (get_parameters image_shift_to_stage), read once per job and
        kept with it, so a shift it sets and the shift it puts back use the same one."""
        if job.get("image_shift_to_stage") is None:
            parameters, failure = self._parameters()
            matrix = parameters.get("image_shift_to_stage") or np.eye(2).tolist()
            job["image_shift_to_stage"] = {"matrix": [[float(v) for v in row] for row in matrix],
                                           "source": parameters.get("image_shift_to_stage_source", "assumed")}
        return np.asarray(job["image_shift_to_stage"]["matrix"], dtype=np.float64)

    def check_tracking(self, p: dict) -> None:
        """Live drift tracking on a real instrument needs a measured image_shift_to_stage: with the identity only
        assumed, a shift whose axes or signs differ from the stage's adds to the drift instead of cancelling it."""
        if self.ctx.settings.simulated:
            return
        parameters, failure = self._parameters()
        source = parameters.get("image_shift_to_stage_source")
        if source != "calibrated":
            why = failure or f"the transform is {source or 'not reported'}"
            raise ValueError(f"live drift tracking on this instrument needs its measured image_shift_to_stage property ({why}); "
                             "measure it and set it, or resend the plan without drift.track")

    def shift_on_stage(self, job: dict, raw: list[float]) -> list[float]:
        return (self.shift_to_stage(job) @ np.asarray([float(raw[0]), float(raw[1])])).tolist()

    def get_image_shift(self, job: dict) -> list[float]:
        """The image shift as it moves the field on the stage [x, y] (m)."""
        return self.shift_on_stage(job, list(self.instrument().get_image_shift())[:2])

    def set_image_shift(self, job: dict, xy: list[float]) -> None:
        """Move the field by ``xy`` on the stage (m): the instrument's shift that gives it."""
        raw = np.linalg.solve(self.shift_to_stage(job), np.asarray([float(xy[0]), float(xy[1])]))
        self.instrument().set_image_shift([float(raw[0]), float(raw[1])])

    def example_plan(self, request: str) -> dict | None:
        if '"zoom"' in request:
            return None  # the Mapper's zoom example
        example = dict(self.plan_example)
        # A caller who gave a dose limit sees where it goes, with its own number. A fixed number here
        # gets copied into plans whose user set no limit, and those plans are then refused.
        stated = stated_dose(request)
        if stated is not None:
            example["dose_budget_e_per_a2"] = stated
        return example

    # beam current
    def _parameters(self) -> tuple[dict, str | None]:
        """The microscope's get_parameters, and why it could not be read."""
        try:
            return json.loads(self.instrument().get_parameters()), None
        except (tango.DevFailed, ValueError, TypeError) as error:
            return {}, f"get_parameters failed: {str(error).strip()[:200]}"

    def beam_current(self) -> dict:
        """The current dose estimates use: {"pa", "source" ("measured" or "default"), "reason" (when default),
        "refused" (why a dose budget may not rely on it; asyncroscopy.routines.beam), "simulated"}."""
        parameters, failure = self._parameters()
        beam = beam_current(parameters, self.ctx.settings.simulated, float(self.setting("max_beam_current_age_s")))
        current = {"simulated": beam.simulated, "pa": beam.pa, "source": beam.source, "refused": beam.refused}
        if beam.age_s is not None:
            current["age_s"] = beam.age_s
        if beam.source == "default":
            current["reason"] = failure or parameters.get("beam_current_reason") or beam.refused or "the microscope reports an assumed current"
        return current

    @staticmethod
    def refuse_assumed_current(current: dict, budget) -> None:
        """A dose budget means nothing with an assumed current on a real instrument: refuse it there."""
        if budget is not None and current.get("refused"):
            what = "is assumed" if current["source"] == "default" else "cannot be used for a dose budget"
            raise ValueError(
                f"this plan has a dose budget, but the beam current {what} ({current['pa']:g} pA; {current['refused']}). "
                "On an instrument the budget needs a recent measured current: insert the screen, call get_screen_current, "
                "retract the screen and reserve again, or leave out the dose budget"
            )

    def check_start(self, job: dict) -> None:
        """At start and on every resume. The beam must be able to reach the detector: each beam-path reading the
        instrument reports must be its open value (``beam_path_shut``), else every tile is black. A reading it does
        not report does not refuse; the job notes it (``notes``). A plan with a dose budget also needs its current
        again: the start may come long after the reserve, so the current must still be usable and no higher than the
        one the budget was checked with (routines/beam.py)."""
        parameters, failure = self._parameters()
        shut = beam_path_shut(parameters)
        if shut:
            raise RuntimeError(f"the map cannot start: {shut}")
        unread = beam_path_unread(parameters)
        if unread:
            note = (f"the beam path was not fully checked at start: the instrument does not report {', '.join(unread)}"
                    + (f" ({failure})" if failure else ""))
            notes = job.setdefault("notes", [])
            if note not in notes:
                notes.append(note)
        plan = job["resolved_plan"]
        if plan.get("dose_budget_e_per_a2") is None and DOSE_BUDGET not in (plan.get("budgets") or {}):
            return
        try:
            check_current_at_start(
                parameters, self.ctx.settings.simulated, job["estimate"].get("beam_current_pa"),
                float(self.setting("max_beam_current_age_s")),
            )
        except BeamCurrentRefused as exc:
            raise RuntimeError(f"the map's dose budget no longer holds at start: {exc}") from exc

    # plan
    def resolve(self, p: dict) -> None:
        """Refuse an instrument of another kind, and take the plan's detectors from the instrument when it names none."""
        if self.instrument_types:
            found = str(self.instrument().read_attribute("instrument_type").value)
            if found not in self.instrument_types:
                raise ValueError(f"the {self.name!r} instrument profile drives {' or '.join(self.instrument_types)} instruments; "
                                 f"{self.ctx.settings.microscope_device_address} is a {found}: set this Mapper's instrument_profile to one for it")
        if "detectors" not in p:
            p["detectors"] = [str(self.instrument().read_attribute("default_detector").value).lower()]
        # A spectrometer is not an imaging detector: a plan naming one there would map with no spectra at all
        # (gemma4 wrote detectors: [haadf, eds] for "an EDS spectrum with each image").
        spectra = [d for d in p["detectors"] if str(d).lower() in SPECTRUM_DETECTORS]
        if spectra:
            hint = ' For an EDS spectrum at each tile give "per_tile": ["eds_point"].' if "per_tile" in self.plan_fields else ""
            raise ValueError(f"detectors lists imaging detectors (such as haadf); {', '.join(map(str, spectra))} records spectra, not images.{hint}")

    def current_xy(self) -> tuple[float, float]:
        x, y = list(self.instrument().get_stage())[:2]
        return float(x), float(y)

    def current_fov_m(self) -> float | None:
        return float(self.instrument().get_fov())

    def resolve_revisit(self, p: dict, revisit: dict) -> dict:
        return {"fov_m": float(revisit["fov_m"]), "imsize": int(revisit.get("imsize", int(p["imsize"]))), "dwell_s": float(revisit.get("dwell_s", float(p["dwell_s"])))}

    def tile_seconds(self, p: dict) -> float:
        return int(p["imsize"]) * int(p["imsize"]) * float(p["dwell_s"]) + self._eds_seconds(p)

    def _eds_seconds(self, p: dict) -> float:
        return 0.0

    def revisit_seconds(self, revisit: dict) -> float:
        return revisit["imsize"] ** 2 * revisit["dwell_s"]

    def call_seconds(self, p: dict, revisit: dict | None, tiles: bool = True) -> dict[str, float]:
        """A tile's image and a revisit image are one acquire_scanned_image each: imsize x imsize x dwell_s."""
        found = {"a tile image (imsize x imsize x dwell_s)": int(p["imsize"]) ** 2 * float(p["dwell_s"])} if tiles else {}
        if revisit:
            found["a revisit image (imsize x imsize x dwell_s)"] = self.revisit_seconds(revisit)
        return {**found, **(self._extra_call_seconds(p) if tiles else {})}

    def _extra_call_seconds(self, p: dict) -> dict[str, float]:
        return {}

    def _spectra_dose(self, p: dict, current: float, fov: float, exposures: int) -> float:
        return 0.0

    def costs(self, p: dict, grid: dict, revisit: dict | None, revisits: int, budgets: dict) -> tuple[dict[str, Cost], dict]:
        imsize, dwell, fov = int(p["imsize"]), float(p["dwell_s"]), float(p["fov_m"])
        beam = self.beam_current()
        current = beam["pa"]
        self.refuse_assumed_current(beam, budgets.get(DOSE_BUDGET))
        exposures = max_exposures(grid, fov)
        tile_dose = frame_dose(current, dwell, fov, imsize) * exposures
        # A revisit adds its frame on top of whatever the tiles gave that spot. Regions lie a scoring window apart,
        # so one spot gets at most one revisit.
        revisit_dose = frame_dose(current, revisit["dwell_s"], revisit["fov_m"], revisit["imsize"]) if revisit else 0.0
        # EDS spectra park the beam inside a tile, so their dose is added on top of the tile's frames.
        spectra_dose = self._spectra_dose(p, current, fov, exposures)
        max_dose = tile_dose + revisit_dose + spectra_dose
        parts = f"{tile_dose:.3g} from overlapping tiles" + (f" plus {spectra_dose:.3g} from EDS spectra" if spectra_dose else "") + (f" plus {revisit_dose:.3g} from a revisit image" if revisit else "")
        # List only the remedies that apply to this plan. An agent told to widen a revisit the plan lacks may add one.
        remedies = ["lower dwell_s or overlap"] + (["lower eds_exposure_s"] if spectra_dose else []) + (["widen revisit fov_m"] if revisit else [])
        advice = ", ".join(remedies) + "; the budget is the user's: give dose_budget_e_per_a2 only when they set a limit"
        extra = {
            "max_dose_e_per_a2": round(max_dose, 3),
            "beam_current_pa": current,
            # The dose estimate is only as good as the current, so say when the current was assumed or is too old.
            **self.current_fields(beam),
        }
        if revisit:
            extra["revisit_dose_e_per_a2"] = round(revisit_dose, 3)
        if spectra_dose:
            extra["eds_dose_e_per_a2"] = round(spectra_dose, 3)
            extra["note"] = f"max_dose_e_per_a2 includes the EDS spectra's parked-beam dose, counted over {EDS_DOSE_SPREAD_M:.2g} m squares (asyncroscopy.routines.dose.EDS_DOSE_SPREAD_M)."
        return {DOSE_BUDGET: Cost(max_dose, "e/A^2", why=parts, advice=advice)}, extra

    @staticmethod
    def current_fields(beam: dict) -> dict:
        """The estimate's account of the current: where it came from, its age, and why a dose budget may not rely on it."""
        fields = {"beam_current_source": beam["source"]}
        if "age_s" in beam:
            fields["beam_current_age_s"] = beam["age_s"]
        reason = beam.get("reason") if beam["source"] == "default" else beam.get("refused")
        if reason:
            fields["beam_current_reason"] = reason
        return fields

    def revisit_only_costs(self, p: dict, revisit: dict, count: int, budgets: dict) -> tuple[dict[str, Cost], dict]:
        beam = self.beam_current()
        current = beam["pa"]
        self.refuse_assumed_current(beam, budgets.get(DOSE_BUDGET))
        dose = frame_dose(current, revisit["dwell_s"], revisit["fov_m"], revisit["imsize"])
        message = "each revisit image would give {value:.3g} e/A^2, above the budget of {budget} e/A^2; widen revisit fov_m or lower dwell_s"
        extra = {"max_dose_e_per_a2": round(dose, 3), "revisit_dose_e_per_a2": round(dose, 3), "beam_current_pa": current, **self.current_fields(beam)}
        return {DOSE_BUDGET: Cost(dose, "e/A^2", message=message)}, extra

    def stage_targets(self, plan: dict, xs: list[tuple[str, float]], ys: list[tuple[str, float]]) -> list[dict]:
        stage = self.ctx.settings.stage_device_address
        if not stage:
            return []
        return [{"step": s, "device": stage, "attribute": "x", "value": float(v)} for s, v in xs] + [
            {"step": s, "device": stage, "attribute": "y", "value": float(v)} for s, v in ys
        ]

    def move_target(self, plan: dict, name: str, arguments: Any) -> dict | None:
        if name != "move_stage":
            return None
        x, y = (float(v) for v in list(arguments[0])[:2])
        return {"x": x, "y": y}

    def image_shift_target(self, name: str, arguments: Any) -> list[float] | None:
        return [float(v) for v in list(arguments[0])[:2]] if name == "set_image_shift" else None

    # run
    def _scan(self) -> tango.DeviceProxy:
        return self.ctx.proxy(self.setting("scan_device_address"))

    def setup(self, job: dict) -> None:
        plan = job["resolved_plan"]
        microscope = self.instrument()
        scan = self._scan()
        scan.imsize = int(plan["imsize"])
        scan.dwell_time = float(plan["dwell_s"])
        scan.scan_region = [0.0, 0.0, 1.0, 1.0]
        microscope.set_fov(float(plan["fov_m"]))
        job.setdefault("pose", {"z": float(plan["z_m"]) if plan.get("z_m") is not None else None, "alpha": None, "beta": None})
        self._setup_extras(job, plan)
        # The beam stays blanked between tiles. acquire_tile unblanks it only while acquiring.
        microscope.blank_beam()

    def _setup_extras(self, job: dict, plan: dict) -> None:
        pass

    def make_safe(self, job: dict) -> None:
        self.instrument().blank_beam()

    def move(self, job: dict, x: float, y: float) -> bool:
        """Move to (x, y). The plan's z_m is sent when it has one; every other axis is NaN, so the stage leaves it
        where it is and an x/y step never takes the path that changes z or a tilt. With ``send_current_axes`` (an older
        server whose STAGE.position write refuses NaN) those axes are sent as the stage reads them now instead, and an
        axis the stage does not report (beta on a single-tilt stage) is left out."""
        pose = job["pose"]
        # A move already under way from just before the job started would make this one refused.
        if not self.ctx.wait_for_stage(job):
            return False
        if self.setting("send_current_axes"):
            axes = self._current_axes(pose)
        else:
            axes = [math.nan if pose.get(axis) is None else float(pose[axis]) for axis in ("z", "alpha", "beta")]
        self.ctx.proxy(self.ctx.settings.microscope_device_address, timeout_s=self.stage_call_timeout_s()).move_stage([x, y, *axes])
        return self.ctx.wait_for_stage(job)

    def _current_axes(self, pose: dict) -> list[float]:
        """z, alpha and beta for a tile move: the pose's, else as the stage reads them now; a trailing axis the stage
        does not report is left out."""
        current = [float(v) for v in self.instrument().get_stage()]
        axes = [float(pose[axis]) if pose.get(axis) is not None else (current[i] if i < len(current) else None)
                for i, axis in enumerate(("z", "alpha", "beta"), start=2)]
        while axes and axes[-1] is None:
            axes.pop()
        if len(axes) < 2 or any(v is None or not math.isfinite(v) for v in axes):
            raise RuntimeError(f"the stage reads {current}, so a tile move cannot keep z and the tilts where they are; nothing was moved")
        return axes

    def stage_call_timeout_s(self) -> float:
        """How long the Mapper waits for one move_stage: the instrument's own stage timeout (stage_call_timeout_s),
        which a move may use in full, plus the Mapper's step_timeout_s for the rest of the command."""
        step = float(self.ctx.settings.step_timeout_s)
        try:
            return float(self.instrument().read_attribute("stage_call_timeout_s").value) + step
        except (tango.DevFailed, AttributeError, TypeError, ValueError):
            return step

    def stage_reported(self, job: dict) -> list[float]:
        return [float(v) for v in self.instrument().get_stage()]

    def acquire_tile(self, job: dict, tile: dict) -> dict | None:
        plan = job["resolved_plan"]
        microscope = self.instrument()
        # Unblank only for this tile's acquisitions. A beam left on during the stage move, file
        # writes and Tiled reads would park on one spot and put dose there that no estimate counts.
        # The tile is timed on the instrument's clock, not this computer's, because on a twin the two can
        # differ by any factor. The stitch fits drift against these times and revisits extrapolate it.
        frame_start = self.ctx.clock_s()
        microscope.unblank_beam()
        try:
            image_key = microscope.acquire_scanned_image([d.lower() for d in plan["detectors"]])
            acquired = (frame_start + self.ctx.clock_s()) / 2.0  # the middle of the frame
            extras = self._tile_extras(job, plan, tile, microscope)
        finally:
            microscope.blank_beam()
        if extras is None:
            return None  # aborted part way through the spectrum image, so a resume redoes this tile
        return {"image_key": image_key, "acquired": acquired, **self._store_extras(job, plan, tile, extras)}

    def _tile_extras(self, job: dict, plan: dict, tile: dict, microscope) -> dict | None:
        return {}

    def _store_extras(self, job: dict, plan: dict, tile: dict, extras: dict) -> dict:
        """Anything slow to store, done with the beam already blanked again."""
        return extras

    def acquire_revisit(self, job: dict, revisit: dict) -> str:
        plan = job["resolved_plan"]
        microscope = self.instrument()
        microscope.set_fov(float(revisit["fov_m"]))
        scan = self._scan()
        scan.imsize = int(revisit["imsize"])
        scan.dwell_time = float(revisit["dwell_s"])
        microscope.unblank_beam()
        try:
            return microscope.acquire_scanned_image([d.lower() for d in plan["detectors"]])
        finally:
            microscope.blank_beam()
            microscope.set_fov(float(plan["fov_m"]))
            scan.imsize = int(plan["imsize"])
            scan.dwell_time = float(plan["dwell_s"])
