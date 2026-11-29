"""What the Spectra 300 showed on 2026-11-28 (validate_27nov/live_20261128/MEASUREMENTS.md), on the twin.

A dark frame (column valves closed) is the detector's offset plus Gaussian read noise and nothing else. The profile's
two measured values come from the frame means and standard deviations; the percentiles below were not used to set
them, so they check that the model describes the measured frames. The 06937bd server: no frame metadata, valve words
not checked, no action_hints.
"""

import json

import numpy as np
import pytest
import tango

from asyncroscopy.calibration import profile as instrument_profile
from asyncroscopy.instruments.electron_microscope.digital_twin import FRAME_POSITION_KEYS
from asyncroscopy.instruments.electron_microscope.twin.detector import DetectorParams, count
from tests.twin.test_twin_configs import ROOT, _read_config
from tests.twin.test_twin_device import acquire

PROFILE = ROOT / "configs" / "profiles" / "spectra300.yaml"
OLD_SERVER = ROOT / "configs" / "digital_twin_old_server.yaml"
# Measured on the two map-tile dark frames of MEASUREMENTS.md (512 x 512 HAADF, valves closed).
MEASURED_P1 = (414, 413)
MEASURED_P99 = (433, 432)
MEASURED_MIN_MAX = ((405, 442), (402, 441))


def dark_frame(offset: float, read_noise: float, seed: int = 0, size: int = 512, dwell_s: float = 1e-6) -> np.ndarray:
    """A frame with no electrons on the detector, as with the column valves closed."""
    params = DetectorParams(beam_current_pa=0.0, gain=1.0, offset=offset, read_noise=read_noise)
    return count(np.ones((size, size)), dwell_s, params, np.random.default_rng(seed)).astype(float)


@pytest.fixture(scope="module")
def measured():
    parameters = instrument_profile.load(PROFILE)["parameters"]
    return parameters["detector_offset"], parameters["detector_read_noise"]


def test_the_measured_parameters_say_where_they_come_from(measured):
    for entry in measured:
        assert entry["measured"] and entry["n"] == 3 and entry["source"] != instrument_profile.PLACEHOLDER


def test_a_dark_frame_at_the_measured_values_has_the_measured_percentiles(measured):
    offset, noise = measured
    frame = dark_frame(offset["value"], noise["value"])
    assert frame.mean() == pytest.approx(offset["value"], abs=0.05)
    assert frame.std() == pytest.approx(noise["value"], abs=0.05)
    assert min(MEASURED_P1) - 1 <= np.percentile(frame, 1) <= max(MEASURED_P1) + 1
    assert min(MEASURED_P99) - 1 <= np.percentile(frame, 99) <= max(MEASURED_P99) + 1
    low, high = min(m[0] for m in MEASURED_MIN_MAX), max(m[1] for m in MEASURED_MIN_MAX)
    assert low - 3 <= frame.min() and frame.max() <= high + 3  # extremes of 262144 Gaussian pixels


def test_dark_noise_scales_with_read_noise_and_not_with_dwell():
    base = dark_frame(400.0, 4.0)
    assert dark_frame(400.0, 8.0).std() == pytest.approx(2.0 * base.std(), rel=0.02)
    assert dark_frame(400.0, 4.0, dwell_s=1e-4).std() == pytest.approx(base.std(), rel=0.02)  # no electrons, no shot noise


def test_without_read_noise_a_dark_frame_is_the_offset():
    assert np.all(dark_frame(422.4, 0.0) == 422.0)


def test_closed_valves_give_the_dark_frame(old_server_twin_proxy, scan_proxy, measured):
    """The old-server twin carries the measured dark level and read noise (tests/conftest.py reads the profile).
    tests/twin/test_twin_column.py shows that open valves add signal."""
    offset, noise = measured
    old_server_twin_proxy.unblank_beam()
    old_server_twin_proxy.set_column_valves("close")
    try:
        dark = acquire(old_server_twin_proxy, scan_proxy, imsize=128)["HAADF"][0].astype(float)
    finally:
        old_server_twin_proxy.set_column_valves("open")
    assert dark.mean() == pytest.approx(offset["value"], abs=0.1)
    assert dark.std() == pytest.approx(noise["value"], abs=0.15)  # read noise and rounding to counts only


def test_the_current_server_refuses_a_valve_word_other_than_open_or_close(mapping_twin_proxy):
    with pytest.raises(tango.DevFailed, match="nothing was changed"):
        mapping_twin_proxy.set_column_valves("Open")


def test_the_old_server_accepts_a_wrong_valve_word_and_does_nothing(old_server_twin_proxy):
    old_server_twin_proxy.set_column_valves("close")
    old_server_twin_proxy.set_column_valves("Open")  # no error
    assert json.loads(old_server_twin_proxy.get_parameters())["column_valves"] == "Closed"
    old_server_twin_proxy.set_column_valves("open")
    assert json.loads(old_server_twin_proxy.get_parameters())["column_valves"] == "Opened"


def test_the_old_server_saves_no_frame_position(old_server_twin_proxy, scan_proxy, mapping_twin_proxy, mapping_scan_proxy):
    old_server_twin_proxy.unblank_beam()
    _, attrs = acquire(old_server_twin_proxy, scan_proxy, imsize=32)["HAADF"]
    assert not set(FRAME_POSITION_KEYS) & set(attrs)
    mapping_twin_proxy.unblank_beam()
    _, attrs = acquire(mapping_twin_proxy, mapping_scan_proxy, imsize=32)["HAADF"]
    assert set(FRAME_POSITION_KEYS) <= set(attrs)


def test_the_old_server_serves_only_the_operator_only_marks(old_server_twin_proxy, mapping_twin_proxy):
    old = json.loads(old_server_twin_proxy.action_hints)
    current = json.loads(mapping_twin_proxy.action_hints)
    assert old and all(hint.get("operator_only") is True for hint in old.values())
    assert set(old) == {name for name, hint in current.items() if hint.get("operator_only") is True}
    assert len(current) > len(old)


def test_the_old_server_config_sets_the_three_behaviours():
    properties = _read_config(OLD_SERVER)["instrument"]["properties"]
    assert (properties["frame_metadata"], properties["strict_words"], properties["serve_action_hints"]) == (False, False, False)
