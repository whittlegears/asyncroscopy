"""What the Spectra 300 showed on 2026-11-28 (validate_27nov/live_20261128/MEASUREMENTS.md), on the twin.

A dark frame (column valves closed) is the detector's offset plus Gaussian read noise and nothing else. The profile
records both (measured_not_applied: the gain is not measured) from the frame means and standard deviations; the
percentiles below were not used to set them, so they check that the model describes the measured frames. The 06937bd
server: vendor frame tags, valve words not checked, no action_hints, and the beam_shift deflector's frame.
"""

import json

import numpy as np
import pytest
import tango

from asyncroscopy.calibration import profile as instrument_profile
from asyncroscopy.instruments.electron_microscope.digital_twin import FRAME_POSITION_KEYS, VENDOR_FRAME_KEYS
from asyncroscopy.instruments.electron_microscope.twin.detector import DetectorParams, count
from tests.twin.test_twin_configs import ROOT, _read_config
from tests.twin.test_twin_device import acquire

PROFILE = ROOT / "configs" / "profiles" / "spectra300.yaml"
OLD_SERVER = ROOT / "configs" / "digital_twin_old_server.yaml"
# Measured on the two map-tile dark frames of MEASUREMENTS.md (512 x 512 HAADF, valves closed).
MEASURED_P1 = (414, 413)
MEASURED_P99 = (433, 432)
MEASURED_MIN_MAX = ((405, 442), (402, 441))
FRAME_KEYS = ("image_shift_frame_xx", "image_shift_frame_xy", "image_shift_frame_yx", "image_shift_frame_yy")
IDENTITY = dict(zip(FRAME_KEYS, (1.0, 0.0, 0.0, 1.0)))


def dark_frame(offset: float, read_noise: float, seed: int = 0, size: int = 512) -> np.ndarray:
    """A frame with no electrons on the detector, as with the column valves closed."""
    params = DetectorParams(beam_current_pa=0.0, gain=1.0, offset=offset, read_noise=read_noise)
    return count(np.ones((size, size)), 1e-6, params, np.random.default_rng(seed)).astype(float)


@pytest.fixture(scope="module")
def recorded():
    return instrument_profile.load(PROFILE)["measured_not_applied"]


@pytest.fixture(scope="module")
def measured(recorded):
    return recorded["detector_offset"], recorded["detector_read_noise"]


@pytest.fixture(scope="module")
def frame(recorded):
    return np.array([recorded[k]["value"] for k in FRAME_KEYS]).reshape(2, 2)


def test_the_measurements_say_where_they_come_from_and_are_not_applied(recorded):
    for entry in recorded.values():
        assert entry["measured"] and entry["n"] >= 1 and entry["source"] and entry["not_applied"]
    applied = instrument_profile.twin_properties(instrument_profile.load(PROFILE))["instrument"]
    # A twin built from the profile keeps its placeholders (detector_read_noise 0.5), not the recorded values.
    assert all(applied.get(name) != entry["value"] for name, entry in recorded.items())


def test_a_dark_frame_at_the_measured_values_has_the_measured_percentiles(measured):
    offset, noise = measured
    frame = dark_frame(offset["value"], noise["value"])
    assert frame.mean() == pytest.approx(offset["value"], abs=0.05)
    assert frame.std() == pytest.approx(noise["value"], abs=0.05)
    assert min(MEASURED_P1) - 1 <= np.percentile(frame, 1) <= max(MEASURED_P1) + 1
    assert min(MEASURED_P99) - 1 <= np.percentile(frame, 99) <= max(MEASURED_P99) + 1
    low, high = min(m[0] for m in MEASURED_MIN_MAX), max(m[1] for m in MEASURED_MIN_MAX)
    assert low - 3 <= frame.min() and frame.max() <= high + 3  # extremes of 262144 Gaussian pixels


def test_dark_noise_scales_with_read_noise():
    # The dwell of the measured dark frames is not recorded, so how the read noise depends on dwell is not known.
    assert dark_frame(400.0, 8.0).std() == pytest.approx(2.0 * dark_frame(400.0, 4.0).std(), rel=0.02)


def test_without_read_noise_a_dark_frame_is_the_offset():
    assert np.all(dark_frame(422.4, 0.0) == 422.0)


def test_closed_valves_give_the_dark_frame_and_open_valves_do_not(live_twin_proxy, live_scan_proxy, measured):
    """The live test twin carries the recorded dark level and read noise (tests/conftest.py). With the gain not
    measured (1 count per electron) the open-valve signal is weak against that noise, so the check is statistical."""
    offset, noise = measured
    live_twin_proxy.unblank_beam()
    live_twin_proxy.set_column_valves("open")
    lit = acquire(live_twin_proxy, live_scan_proxy, imsize=128)["HAADF"][0].astype(float)
    live_twin_proxy.set_column_valves("close")
    try:
        dark = acquire(live_twin_proxy, live_scan_proxy, imsize=128)["HAADF"][0].astype(float)
    finally:
        live_twin_proxy.set_column_valves("open")
    assert dark.mean() == pytest.approx(offset["value"], abs=0.1)
    assert dark.std() == pytest.approx(noise["value"], abs=0.15)  # read noise and rounding to counts only
    standard_error = np.hypot(lit.std(), dark.std()) / np.sqrt(dark.size)
    assert lit.mean() - dark.mean() > 10 * standard_error  # open valves add electrons; closed ones add none


def test_the_current_server_refuses_a_valve_word_other_than_open_or_close(mapping_twin_proxy):
    with pytest.raises(tango.DevFailed, match="nothing was changed"):
        mapping_twin_proxy.set_column_valves("Open")


def test_the_old_server_accepts_a_wrong_valve_word_and_does_nothing(live_twin_proxy):
    live_twin_proxy.set_column_valves("close")
    live_twin_proxy.set_column_valves("Open")  # no error
    assert json.loads(live_twin_proxy.get_parameters())["column_valves"] == "Closed"
    live_twin_proxy.set_column_valves("open")
    assert json.loads(live_twin_proxy.get_parameters())["column_valves"] == "Opened"


def test_the_old_server_saves_the_frame_as_vendor_tags(live_twin_proxy, live_scan_proxy, mapping_twin_proxy, mapping_scan_proxy):
    live_twin_proxy.unblank_beam()
    live_twin_proxy.set_image_shift([2e-8, -1e-8])
    try:
        _, attrs = acquire(live_twin_proxy, live_scan_proxy, imsize=32)["HAADF"]
    finally:
        live_twin_proxy.set_image_shift([0.0, 0.0])
    assert not set(FRAME_POSITION_KEYS) & set(attrs)
    assert all(isinstance(attrs[key], str) for keys in VENDOR_FRAME_KEYS.values() for key in keys)  # text, as AutoScript gives
    tags = {what: [float(attrs[key]) for key in keys] for what, keys in VENDOR_FRAME_KEYS.items()}
    assert tags["beam_shift"] == pytest.approx([2e-8, -1e-8])
    assert tags["stage"] == pytest.approx(list(live_twin_proxy.get_stage())[:2], abs=1e-12)
    assert tags["pixel_size"] == pytest.approx([1e-7 / 32] * 2) and tags["field_of_view"] == pytest.approx([1e-7] * 2)
    mapping_twin_proxy.unblank_beam()
    _, attrs = acquire(mapping_twin_proxy, mapping_scan_proxy, imsize=32)["HAADF"]
    assert set(FRAME_POSITION_KEYS) <= set(attrs)


def test_the_old_server_serves_only_the_operator_only_marks(live_twin_proxy, mapping_twin_proxy):
    old = json.loads(live_twin_proxy.action_hints)
    current = json.loads(mapping_twin_proxy.action_hints)
    assert old and all(hint.get("operator_only") is True for hint in old.values())
    assert set(old) == {name for name, hint in current.items() if hint.get("operator_only") is True}
    assert len(current) > len(old)


def test_only_the_old_server_config_applies_the_recorded_beam_shift_frame(recorded):
    properties = _read_config(OLD_SERVER)["instrument"]["properties"]
    assert (properties["frame_metadata"], properties["strict_words"], properties["serve_action_hints"]) == (False, False, False)
    for key in FRAME_KEYS:
        assert properties[key] == recorded[key]["value"] and recorded[key]["deflector"] == "beam_shift"
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        others = (_read_config(path).get("instrument") or {}).get("properties") or {}
        if path != OLD_SERVER:
            assert all(others.get(key, value) == value for key, value in IDENTITY.items()), path.name


def field_move(twin, scan, shift) -> np.ndarray:
    """Where the field centre really went on the sample for an image shift, from the twin's ground truth."""
    centres = []
    for s in ([0.0, 0.0], list(shift)):
        twin.set_image_shift(s)
        acquire(twin, scan, imsize=16)
        centres.append(json.loads(twin.export_ground_truth())["acquisitions"][-1]["center_true_m"])
    twin.set_image_shift([0.0, 0.0])
    return np.subtract(centres[1], centres[0])


def test_the_measured_frame_mirrors_x_and_turns(frame):
    assert np.linalg.det(frame) < 0  # x reversed: a mirror image
    u, _, vt = np.linalg.svd(frame @ np.diag([-1.0, 1.0]))  # reverse x back, then take the rotation part
    turn = np.degrees(np.arctan2((u @ vt)[1, 0], (u @ vt)[0, 0]))
    assert 10.0 <= abs(turn) <= 14.0  # the x and y axes alone turn by 14.0 and 9.4 deg: the frame also shears


def test_the_field_moves_by_the_frame_times_the_shift_and_scales_with_it(live_twin_proxy, live_scan_proxy, frame):
    live_twin_proxy.unblank_beam()
    step = 3.5e-8  # the 4 x 4 map's tile step at 100 nm field and 0.3 overlap
    for shift in ([step, 0.0], [0.0, step], [2 * step, -step]):
        assert field_move(live_twin_proxy, live_scan_proxy, shift) == pytest.approx(frame @ shift, abs=1e-12)
    assert list(live_twin_proxy.get_image_shift()) == pytest.approx([0.0, 0.0])  # the reading is the command, not the truth


def test_the_identity_frame_is_the_ideal_deflector(twin_proxy, scan_proxy):
    twin_proxy.unblank_beam()
    imsize, dwell, region = scan_proxy.imsize, scan_proxy.dwell_time, list(scan_proxy.scan_region)
    try:
        assert field_move(twin_proxy, scan_proxy, [3.5e-8, -2e-8]) == pytest.approx([3.5e-8, -2e-8], abs=1e-12)
    finally:  # the default SCAN is shared: leave it as other tests expect it
        scan_proxy.imsize, scan_proxy.dwell_time, scan_proxy.scan_region = imsize, dwell, region


def test_a_workflow_that_assumes_the_identity_puts_tiles_in_the_wrong_place(live_twin_proxy, live_scan_proxy):
    """A map that places each tile at stage + shift: a step along x lands on the other side (x reversed), more than the
    overlap from where it expects, as on the instrument. A step along y is off by the turn and scale only (about 12 nm)."""
    live_twin_proxy.unblank_beam()
    fov, overlap = 1e-7, 0.3
    step = fov * (1 - overlap)
    error = lambda shift: float(np.hypot(*(field_move(live_twin_proxy, live_scan_proxy, shift) - shift)))  # noqa: E731
    assert error([step, 0.0]) > overlap * fov
    assert 0.0 < error([0.0, step]) < overlap * fov
