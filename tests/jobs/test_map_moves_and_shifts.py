"""The Mapper's stage moves and image shifts on a scanning-beam instrument (no Tango server).

* A tile move changes x and y only (NaN for z and the tilts), and waits as long as the instrument lets a stage move take.
* A stage_moving read that fails for any reason but "this instrument has none" stops the job instead of reading as arrived.
* The profile's image shift is on the stage: it goes through the instrument's image_shift_to_stage both ways.
* Live drift tracking on hardware needs a measured image_shift_to_stage.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import tango

from asyncroscopy.jobs.mapping.profile import MapContext, MapSettings, get_profile


def _failed(reason: str) -> tango.DevFailed:
    try:
        tango.Except.throw_exception(reason, f"{reason} here", "read")
    except tango.DevFailed as exc:
        return exc


class Microscope:
    def __init__(self, transform=None, moving=False, source="assumed"):
        self.calls, self.timeouts, self.shift = [], [], [0.0, 0.0]
        self.transform, self.source, self.moving = transform, source, moving

    def read_attribute(self, name):
        if name == "stage_moving":
            if isinstance(self.moving, tango.DevFailed):
                raise self.moving
            return type("V", (), {"value": self.moving})
        if name == "stage_call_timeout_s":
            return type("V", (), {"value": 240.0})
        raise _failed("API_AttrNotFound")

    def move_stage(self, position):
        self.calls.append(list(position))

    def get_parameters(self):
        return json.dumps({"image_shift_to_stage": self.transform, "image_shift_to_stage_source": self.source})

    def get_image_shift(self):
        return list(self.shift)

    def set_image_shift(self, shift):
        self.shift = [float(v) for v in shift]


def stem(microscope: Microscope, simulated: bool = True, **settings):
    cls = get_profile("stem")

    def proxy(address, timeout_s=None):
        microscope.timeouts.append(timeout_s)
        return microscope

    map_settings = MapSettings("m", simulated=simulated, profile={n: s.default for n, s in cls.settings.items()}, **settings)
    return cls(MapContext(map_settings, proxy, lambda job: False))


def test_a_tile_move_changes_x_and_y_only_and_waits_for_the_instruments_stage_timeout():
    microscope = Microscope()
    profile = stem(microscope, step_timeout_s=120.0)
    job = {"pose": {"z": None, "alpha": None, "beta": None}}
    assert profile.move(job, 1e-6, -2e-6)
    (sent,) = microscope.calls
    assert sent[:2] == [1e-6, -2e-6] and all(math.isnan(v) for v in sent[2:])
    assert 240.0 + 120.0 in microscope.timeouts
    profile.move({"pose": {"z": 3e-6, "alpha": None, "beta": None}}, 0.0, 0.0)  # a plan's z_m is sent
    assert microscope.calls[-1][2] == 3e-6


def test_only_a_missing_stage_moving_reads_as_arrived():
    profile = stem(Microscope(moving=_failed("UnsupportedCommand")))
    assert profile.ctx.wait_for_stage({}) is True
    profile = stem(Microscope(moving=_failed("API_DeviceTimedOut")))
    with pytest.raises(RuntimeError, match="could not be read"):
        profile.ctx.wait_for_stage({})


def test_the_profiles_image_shift_is_on_the_stage():
    turn = [[0.0, -1.0], [1.0, 0.0]]
    microscope = Microscope(transform=turn)
    profile = stem(microscope)
    job: dict = {}
    profile.set_image_shift(job, [0.0, 2e-8])  # +y on the stage is +x of the instrument's shift
    assert microscope.shift == pytest.approx([2e-8, 0.0], abs=1e-20)
    assert profile.get_image_shift(job) == pytest.approx([0.0, 2e-8], abs=1e-20)
    assert job["image_shift_to_stage"]["matrix"] == turn  # kept with the job, so the shift put back uses the same one
    assert profile.shift_on_stage(job, [1e-8, 0.0]) == pytest.approx([0.0, 1e-8], abs=1e-20)


def test_an_instrument_that_reports_no_shift_transform_is_taken_as_the_identity():
    microscope = Microscope(transform=None)
    stem(microscope).set_image_shift({}, [1e-9, 0.0])
    assert microscope.shift == pytest.approx([1e-9, 0.0])


@pytest.mark.parametrize("source, refused", [("calibrated", False), ("assumed", True), (None, True)])
def test_tracking_on_hardware_needs_a_measured_transform(source, refused):
    profile = stem(Microscope(transform=np.eye(2).tolist(), source=source), simulated=False)
    if refused:
        with pytest.raises(ValueError, match="measured image_shift_to_stage"):
            profile.check_tracking({})
    else:
        profile.check_tracking({})
    stem(Microscope(transform=np.eye(2).tolist(), source="assumed"), simulated=True).check_tracking({})
