"""Hardware and data fixes from the hardware-layer review, on the fake AutoScript client (no instrument, no Tango server).

* A device blanks the beam as it goes away (delete_device).
* An x/y move leaves z and the tilts alone (NaN axes), and z/tilt read-back within the stage's tolerance is no change.
* place_beam_at, aim_image_shift and the dose ledger go through the scan-to-stage transform.
* stop_beam latches: unblank and acquisitions are refused until clear_stop, and a frame the beam was blanked during is not saved.
* Every AutoScript acquisition records what the dose ledger needs, through one helper.
* A refused Tiled registration still puts the exposure in the ledger.
* Attribute reads do not reach the instrument while a command holds it.
* 4D-STEM needs STEM mode, and the stage call timeout is the device's own.
"""

from __future__ import annotations

import json
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import tango

import asyncroscopy.instruments.electron_microscope.auto_script as auto_script_module
from asyncroscopy.data import data_writer
from asyncroscopy.data.dose_ledger import LEDGER_ENV, exposure_of
from asyncroscopy.instruments.electron_microscope.electron_microscope import ElectronMicroscope as EM
from asyncroscopy.instruments.scanning_beam import ScanningBeamInstrument, StopLatched
from tests.fake_autoscript import FakeAutoScriptClient
from tests.instruments.test_parity import FakeStageProxy, autoscript_device


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setenv(LEDGER_ENV, str(path))
    return path


@pytest.fixture
def autoscript(tmp_path, monkeypatch):
    monkeypatch.setattr(auto_script_module, "SCREEN_SETTLE_S", 0.0)
    client = FakeAutoScriptClient()
    device = autoscript_device(client, tmp_path)
    EM.set_fov(device, 2e-7)
    return device, client


def entries(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


# 1: the device makes itself safe as it goes
def test_delete_device_blanks_the_beam_before_the_device_goes(autoscript, monkeypatch):
    device, client = autoscript
    gone = []
    monkeypatch.setattr(tango.server.Device, "delete_device", lambda self: gone.append(bool(client.optics.blanker._blanked)))
    EM.unblank_beam(device)
    ScanningBeamInstrument.delete_device(device)
    assert gone == [True] and client.writes("optics.blanker.blank")


def test_delete_device_still_goes_when_the_blank_fails(autoscript, monkeypatch):
    device, client = autoscript
    errors, gone = [], []
    device.error_stream = errors.append
    device._microscope = None
    monkeypatch.setattr(tango.server.Device, "delete_device", lambda self: gone.append(True))
    ScanningBeamInstrument.delete_device(device)
    assert gone == [True] and "not blanked" in errors[0]


# 2: an x/y move never takes the z/tilt path
def test_a_nan_axis_is_left_where_it_is_and_an_xy_step_uses_the_plain_move(autoscript):
    device, client = autoscript
    EM.move_stage(device, [0.0, 0.0, 5e-6, 10.0, 0.0])
    EM.move_stage(device, [1e-6, 2e-6, math.nan, math.nan, math.nan])
    moves = client.writes("specimen.stage.absolute_move")
    assert [c["path"].rsplit(".", 1)[1] for c in moves] == ["absolute_move_safe", "absolute_move"]
    assert moves[-1]["value"][2:] == [None, None, None]
    assert [float(v) for v in EM.get_stage(device)] == pytest.approx([1e-6, 2e-6, 5e-6, 10.0, 0.0])


def test_read_back_within_the_stage_tolerance_is_no_change(autoscript):
    device, client = autoscript
    stage = device._detector_proxies["stage"]
    EM.move_stage(device, [0.0, 0.0, 5e-6, 10.0, 0.0])
    p = client.specimen.stage._position
    object.__setattr__(client.specimen.stage, "_position", type(p)(p.x, p.y, p.z + 3e-9, p.a + math.radians(0.004), p.b))  # encoder jitter
    EM.move_stage(device, [1e-6, 0.0, 5e-6, 10.0, 0.0])
    assert client.writes("specimen.stage.absolute_move_safe")[-1]["value"][0] == pytest.approx(1e-6)  # no tolerance: safe path
    stage.z_resolution_m, stage.tilt_resolution_deg = 1e-8, 0.01
    EM.move_stage(device, [2e-6, 0.0, 5e-6, 10.0, 0.0])
    assert client.writes("specimen.stage.absolute_move")[-1]["path"].endswith(".absolute_move")


def test_a_move_of_no_axis_or_an_infinite_one_is_refused(autoscript):
    device, client = autoscript
    for bad in ([math.nan] * 5, [math.inf, 0.0, 0.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="finite"):
            EM.move_stage(device, bad)
    assert client.writes("specimen.stage.absolute_move") == []


def test_a_nan_axis_is_checked_against_the_limits_where_it_is():
    client = FakeAutoScriptClient()
    stage = FakeStageProxy(client)
    stage.position = [0.0, 0.0, 3e-4, 0.0, 0.0]
    with pytest.raises(ValueError, match="pole piece"):  # z stays at 3e-4 m, too far from eucentric for 20 deg
        stage.move_axes(json.dumps({"position": [0.0, 0.0, None, 20.0, None]}))
    with pytest.raises(tango.DevFailed):  # Tango refuses NaN or inf in an attribute write, so NaN never goes that way
        stage.position = [0.0, 0.0, math.nan, 0.0, 0.0]


# 3: the scan-to-stage transform
def test_place_beam_at_and_aim_image_shift_follow_the_scan_rotation(autoscript):
    device, client = autoscript
    client.optics._state["scan_rotation"] = math.pi / 2
    stage = [float(v) for v in EM.get_stage(device)]
    fraction = EM.place_beam_at(device, [stage[0] + 5e-8, stage[1]])  # +x on the stage is -y in a scan turned by +90 deg
    assert fraction == pytest.approx([0.5, 0.25])
    shift = EM.aim_image_shift(device, [stage[0], stage[1] + 1e-7])  # the scan rotation turns the raster, not the shift
    assert shift == pytest.approx([0.0, 1e-7], abs=1e-15)
    parameters = json.loads(EM.get_parameters(device))
    assert parameters["scan_to_stage_source"] == "scan_rotation"
    assert np.asarray(parameters["scan_to_stage"]) == pytest.approx(np.array([[0.0, -1.0], [1.0, 0.0]]), abs=1e-12)


def test_a_measured_scan_to_stage_overrides_the_rotation(autoscript):
    device, client = autoscript
    client.optics._state["scan_rotation"] = 0.3
    device.scan_to_stage = json.dumps([[1.0, 0.0], [0.0, -1.0]])  # rows run along -y on this column
    stage = [float(v) for v in EM.get_stage(device)]
    assert EM.place_beam_at(device, [stage[0], stage[1] + 5e-8]) == pytest.approx([0.5, 0.25])
    assert json.loads(EM.get_parameters(device))["scan_to_stage_source"] == "calibrated"


def test_an_unknown_transform_is_said_not_guessed(autoscript, monkeypatch):
    device, client = autoscript
    monkeypatch.setattr(type(device), "_scan_rotation_rad", lambda self: None)
    with pytest.raises(ValueError, match="scan-to-stage transform, which is not known"):
        EM.place_beam_at(device, [0.0, 0.0])
    assert client.writes("optics.paused_scan_beam_position") == []
    parameters = json.loads(EM.get_parameters(device))
    assert parameters["scan_to_stage"] is None and "scan_to_stage" in parameters["scan_to_stage_reason"]


def test_the_ledger_places_a_spot_with_the_recorded_transform():
    attrs = {"stage_reported_m": [0.0, 0.0, 0.0], "fov_m": 1e-6, "beam_current_pa": 10.0, "axes": "rows=+y, columns=+x",
             "beam_position": [0.75, 0.5], "real_time_s": 1.0}
    assert np.mean(exposure_of(attrs)["box_m"][:2]) == pytest.approx(2.5e-7)
    turned = exposure_of({**attrs, "scan_to_stage": [[0.0, -1.0], [1.0, 0.0]], "image_shift_m": [1e-7, 0.0]})
    assert np.mean(turned["box_m"][:2]) == pytest.approx(1e-7) and np.mean(turned["box_m"][2:]) == pytest.approx(2.5e-7)  # the shift is not turned


# 4: the latched stop
def test_stop_beam_latches_until_clear_stop(autoscript):
    device, client = autoscript
    EM.stop_beam(device)
    assert client.optics.blanker._blanked and device.read_stop_latched()
    with pytest.raises(StopLatched, match="clear_stop"):
        EM.unblank_beam(device)
    with pytest.raises(StopLatched):
        EM.acquire_scanned_image(device, ["haadf"])
    assert client.writes("acquisition.acquire_stem_images_advanced") == []
    EM.blank_beam(device)  # the routine blank does not clear it
    proxies = dict(device._detector_proxies)
    ScanningBeamInstrument._init_device_attributes(device)  # nor does an Init
    device._detector_proxies, device._microscope = proxies, client
    assert device.read_stop_latched()
    EM.clear_stop(device)
    EM.unblank_beam(device)
    assert not client.optics.blanker._blanked


def test_a_frame_the_beam_was_blanked_during_is_not_saved(autoscript, tmp_path):
    device, client = autoscript
    acquire = client.acquisition.acquire_stem_images_advanced

    def blanked_part_way(settings):
        EM.blank_beam(device)  # another client's blank, mid-frame
        return acquire(settings)

    object.__setattr__(client.acquisition, "acquire_stem_images_advanced", blanked_part_way)
    before = set(tmp_path.rglob("*.h5"))
    with pytest.raises(StopLatched, match="not saved"):
        EM.acquire_scanned_image(device, ["haadf"])
    assert set(tmp_path.rglob("*.h5")) == before and client.optics.blanker._blanked


def test_blank_and_stop_are_declared_for_the_estop():
    from asyncroscopy.utils.commands import declared_hints

    hints = declared_hints(EM)
    assert hints["stop_beam"]["stop"] and hints["stop_beam"]["role"] == "safe_stop" and hints["clear_stop"]["operator_only"]


# 5 and 6: every acquisition records its exposure
def test_every_autoscript_acquisition_records_its_exposure_in_the_ledger(autoscript, ledger):
    device, client = autoscript
    device._detector_proxies["camera"] = SimpleNamespace(exposure_time=0.01, imsize=64, camera_detector="BM-Ceta", readout_area="full",
                                                         frame_combining=1, output_format=".h5")
    device._detector_proxies["scan"].imsize = 4
    device.max_spectrum_image_points, device.max_4dstem_imsize, device.min_4dstem_exposure_s = 16, 64, 1e-3
    EM.place_beam(device, [0.25, 0.75])
    EM.acquire_scanned_image(device, ["haadf"])
    EM.acquire_spectrum(device, "eds")
    EM.acquire_spectrum_image(device, 4)
    EM.acquire_scanned_data_advanced(device)
    EM.acquire_eels_spectra(device, json.dumps({"detector": "Zebra", "exposure_time_s": 0.01}))
    EM.acquire_eels_spectrum_image(device, json.dumps({"detector": "Zebra", "exposure_time_s": 0.01, "size": 4}))
    kinds = [e["kind"] for e in entries(ledger)]
    assert kinds == ["frame", "spot", "frame", "frame", "spot", "frame"], kinds
    spot = entries(ledger)[1]
    assert np.mean(spot["box_m"][:2]) == pytest.approx(-0.25 * 2e-7, abs=1e-12)  # the spot is where place_beam left the beam
    EM.acquire_camera_image(device)
    assert len(entries(ledger)) == 6  # a camera frame says why it is not counted, rather than vanishing silently


def test_a_refused_registration_still_records_the_exposure(autoscript, ledger):
    device, client = autoscript

    def refuse(path):
        raise RuntimeError("Tiled is down")

    device._detector_proxies["data"].register_path = refuse
    with pytest.raises(RuntimeError, match="Tiled is down"):
        EM.acquire_scanned_image(device, ["haadf"])
    (entry,) = entries(ledger)
    assert entry["kind"] == "frame" and entry["key"].endswith(".h5")


def test_a_save_without_frame_attributes_is_reported(autoscript, ledger, tmp_path):
    device, client = autoscript
    reported = []
    device.error_stream = reported.append
    data_writer.save_acquisition(device, device._detector_proxies["data"], "stem_image", ["haadf"], [np.zeros((2, 2))])
    assert entries(ledger) == [] and "did not record" in reported[0] and "frame_attrs" in reported[0]


# 9: attribute reads stay off a busy instrument
def test_an_attribute_read_does_not_reach_the_instrument_while_a_command_runs(autoscript):
    device, client = autoscript
    first = device.read_acceleration_voltage()
    held, release = threading.Event(), threading.Event()

    def hold():
        with device._command_lock:
            held.set()
            release.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    try:
        assert held.wait(5)
        reads = len(client.calls)
        assert device.read_acceleration_voltage() == first and device.read_beam_current_source() in ("measured", "default")
        assert len(client.calls) == reads
    finally:
        release.set()
        worker.join(5)


# 10 and 8
def test_4dstem_is_refused_outside_stem(autoscript):
    device, client = autoscript
    device._detector_proxies["camera"] = SimpleNamespace(exposure_time=0.01)
    client.optics.optical_mode = "Tem"
    with pytest.raises(ValueError, match="STEM mode only"):
        EM.acquire_scanned_data_advanced(device)
    assert client.writes("optics.paused_scan_beam_position") == []


def test_the_stage_call_timeout_is_the_devices_own(autoscript):
    device, _ = autoscript
    device.stage_timeout_seconds = 240.0
    assert device.read_stage_call_timeout_s() == pytest.approx(240.0)


# follow-ups from the review of these fixes
def test_a_measured_image_shift_to_stage_is_separate_from_the_scan(autoscript):
    device, client = autoscript
    client.optics._state["scan_rotation"] = math.pi / 2
    device.image_shift_to_stage = json.dumps([[-1.0, 0.0], [0.0, 1.0]])  # this column's x deflector runs along -x
    stage = [float(v) for v in EM.get_stage(device)]
    assert EM.aim_image_shift(device, [stage[0] + 1e-7, stage[1]]) == pytest.approx([-1e-7, 0.0], abs=1e-15)
    parameters = json.loads(EM.get_parameters(device))
    assert parameters["image_shift_to_stage_source"] == "calibrated" and parameters["scan_to_stage_source"] == "scan_rotation"


@pytest.mark.parametrize("command, args", [("auto_focus", ()), ("run_stem_auto_focus", ("{}",)), ("acquire_camera_image", ())])
def test_the_latch_refuses_every_command_that_exposes_the_sample(autoscript, command, args):
    from asyncroscopy.instruments.scanning_beam import exposing_commands

    device, client = autoscript
    assert {"auto_focus", "run_stem_auto_focus", "run_beam_tilt_auto_focus", "unblank_beam", "acquire_scanned_image"} <= exposing_commands(type(device))
    assert not {"blank_beam", "set_defocus", "get_parameters", "move_stage"} & exposing_commands(type(device))
    EM.stop_beam(device)
    calls = len(client.calls)
    with pytest.raises(StopLatched):
        getattr(EM, command)(device, *args)
    assert not [c for c in client.calls[calls:] if c["path"].startswith(("auto_functions", "acquisition"))]


def test_the_eels_detector_has_its_own_latch(monkeypatch, tmp_path):
    from asyncroscopy.instruments.electron_microscope.detectors.eels import EELSBase
    from asyncroscopy.instruments.common.stop_latch import STOP_DIR_ENV

    monkeypatch.setenv(STOP_DIR_ENV, str(tmp_path))
    taken = []
    eels = SimpleNamespace(_device_name="asyncroscopy/eels/test", _acquire_eels_spectrum=lambda: taken.append(1) or "key")
    eels._latch_name = lambda: EELSBase._latch_name(eels)
    EELSBase.stop(eels)
    with pytest.raises(StopLatched):
        EELSBase.acquire_eels_spectrum(eels)
    assert taken == [] and (tmp_path / "asyncroscopy_eels_test.json").exists()
    EELSBase.clear_stop(eels)
    assert EELSBase.acquire_eels_spectrum(eels) == "key"


def test_the_latch_survives_a_restart(autoscript, monkeypatch, tmp_path):
    from asyncroscopy.instruments.common.stop_latch import STOP_DIR_ENV

    monkeypatch.setenv(STOP_DIR_ENV, str(tmp_path))
    device, client = autoscript
    device.instrument_id = "asyncroscopy/instrument/restart"
    EM.stop_beam(device)
    restarted = autoscript_device(client, tmp_path)
    restarted.instrument_id = device.instrument_id
    ScanningBeamInstrument._init_device_attributes(restarted)
    assert restarted.read_stop_latched()
    EM.clear_stop(restarted)
    assert not (tmp_path / "asyncroscopy_instrument_restart.json").exists()


def test_a_discarded_frame_is_still_in_the_ledger(autoscript, ledger):
    device, client = autoscript
    acquire = client.acquisition.acquire_stem_images_advanced

    def blanked_part_way(settings):
        EM.blank_beam(device)
        return acquire(settings)

    object.__setattr__(client.acquisition, "acquire_stem_images_advanced", blanked_part_way)
    with pytest.raises(StopLatched):
        EM.acquire_scanned_image(device, ["haadf"])
    (entry,) = entries(ledger)
    assert entry["kind"] == "frame" and "discarded" in entry["discarded"]


def test_a_discarded_vendor_file_is_quarantined_not_deleted(autoscript, ledger, tmp_path):
    device, client = autoscript
    vendor = tmp_path / "spectrum_image_eds.emd"
    vendor.write_bytes(b"emd")
    attrs = device.scan_frame_attrs(4, 1e-3, [0.0, 0.0, 1.0, 1.0])
    with device.beam_watch("acquire_spectrum_image"):
        EM.blank_beam(device)  # an e-stop while the vendor wrote its file
        with pytest.raises(StopLatched):
            data_writer.record_vendor_file(device, vendor, attrs)
    kept = tmp_path / "discarded" / vendor.name
    assert not vendor.exists() and kept.read_bytes() == b"emd"
    (entry,) = entries(ledger)
    assert entry["key"] == str(kept) and entry["discarded"]


def test_a_stale_reading_says_how_old_it_is(autoscript):
    device, client = autoscript
    device._read_cache = {"beam_current": ({"pa": 40.0, "source": "measured", "age_s": 10.0}, 0.0)}
    held, release = threading.Event(), threading.Event()

    def hold():
        with device._command_lock:
            held.set()
            release.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    try:
        assert held.wait(5)
        reading = device._beam_current_read()
        assert reading["stale_s"] > 0 and reading["age_s"] > 10.0 and reading["source"] == "measured"
    finally:
        release.set()
        worker.join(5)


# A beam point must be in the region of the image it refers to
def last_beam_position(client) -> list[float]:
    return [float(v) for v in client.writes("optics.paused_scan_beam_position")[-1]["value"]]


def test_place_beam_takes_fractions_of_the_last_image_even_of_part_of_the_field(autoscript):
    device, client = autoscript
    device._detector_proxies["scan"].imsize = 4
    EM.place_beam(device, [0.9, 0.9])  # no image yet: the whole field
    assert last_beam_position(client) == pytest.approx([0.9, 0.9])
    device._detector_proxies["scan"].scan_region = [0.5, 0.5, 0.5, 0.5]
    EM.acquire_scanned_image(device, ["haadf"])
    EM.place_beam(device, [384 / 512, 384 / 512])  # pixel (384, 384) of a 512 x 512 image of that region
    assert last_beam_position(client) == pytest.approx([0.875, 0.875])


def test_place_beam_at_outside_the_last_image_is_refused_while_the_field_is_unchanged(autoscript):
    device, client = autoscript
    device._detector_proxies["scan"].imsize = 4
    device._detector_proxies["scan"].scan_region = [0.25, 0.25, 0.5, 0.5]
    EM.acquire_scanned_image(device, ["haadf"])
    placed = len(client.writes("optics.paused_scan_beam_position"))
    stage = [float(v) for v in EM.get_stage(device)]
    with pytest.raises(ValueError, match=r"outside the image .*covers x 0.25 to 0.75 and y 0.25 to 0.75"):
        EM.place_beam_at(device, [stage[0] - 8e-8, stage[1]])  # in the 200 nm field, outside the region scanned
    assert len(client.writes("optics.paused_scan_beam_position")) == placed  # the beam did not move
    EM.move_stage(device, [stage[0] + 1e-7, *stage[1:]])  # after a move the old image says nothing: the whole field
    EM.place_beam_at(device, [stage[0] + 1e-7 - 8e-8, stage[1]])
    assert len(client.writes("optics.paused_scan_beam_position")) == placed + 1


def test_place_beam_after_the_field_moved_asks_for_a_new_image(autoscript):
    device, client = autoscript
    device._detector_proxies["scan"].imsize = 4
    EM.acquire_scanned_image(device, ["haadf"])
    EM.set_fov(device, 4e-7)
    with pytest.raises(ValueError, match="the field of view changed since it.*Take a new image"):
        EM.place_beam(device, [0.2, 0.3])
    EM.place_beam(device, [0.5, 0.5])  # the field's centre is always known
    stage = [float(v) for v in EM.get_stage(device)]
    EM.move_stage(device, [stage[0] + 1e-7, *stage[1:]])
    with pytest.raises(ValueError, match="the field of view, the stage changed"):
        EM.place_beam(device, [0.2, 0.3])
    EM.acquire_scanned_image(device, ["haadf"])
    EM.place_beam(device, [0.2, 0.3])
    assert last_beam_position(client) == pytest.approx([0.2, 0.3])
    ScanningBeamInstrument._init_device_attributes(device)  # Init forgets the images
    assert device._image_frames == []


def test_place_beam_uses_the_image_taken_where_the_field_is_now(autoscript):
    device, client = autoscript
    scan = device._detector_proxies["scan"]
    scan.imsize, scan.scan_region = 4, [0.0, 0.0, 0.5, 0.5]
    stage = [float(v) for v in EM.get_stage(device)]
    EM.acquire_scanned_image(device, ["haadf"])  # a first tile, of the top left quarter
    scan.scan_region = [0.0, 0.0, 1.0, 1.0]
    EM.move_stage(device, [stage[0] + 1e-7, *stage[1:]])
    EM.acquire_scanned_image(device, ["haadf"])  # a second tile, of the whole field
    EM.move_stage(device, stage)  # back to the first tile, as a survey measures it
    EM.place_beam(device, [0.5, 0.5])
    assert last_beam_position(client) == pytest.approx([0.25, 0.25])  # the centre of the first tile's image


def test_the_frame_tolerance_is_the_stage_noise_or_half_a_pixel_whichever_is_larger(autoscript, monkeypatch):
    from asyncroscopy.routines.grid import DEFAULT_STAGE_SIGMA_M

    device, client = autoscript
    scan = device._detector_proxies["scan"]
    scan.imsize, scan.scan_region = 4, [0.0, 0.0, 1.0, 1.0]  # 200 nm field, 50 nm pixels: half a pixel is 25 nm
    assert ScanningBeamInstrument._stage_noise_m(device) == DEFAULT_STAGE_SIGMA_M  # the fake STAGE gives none
    device._detector_proxies["stage"].position_sigma_m = 1e-7  # a STAGE that says its position error is 100 nm
    stage = [float(v) for v in EM.get_stage(device)]
    EM.acquire_scanned_image(device, ["haadf"])
    read = type(device)._get_stage
    jitter = iter([8e-8, -6e-8, 9e-8])  # the read-back jitters by less than the stage's noise
    monkeypatch.setattr(type(device), "_get_stage", lambda self: [v + (next(jitter) if i == 0 else 0.0) for i, v in enumerate(read(self))])
    for _ in range(3):
        EM.place_beam(device, [0.2, 0.3])  # allowed: jitter is not a move
    monkeypatch.setattr(type(device), "_get_stage", read)
    EM.move_stage(device, [stage[0] + 1.5e-7, *stage[1:]])  # a move larger than the noise
    with pytest.raises(ValueError, match="the stage changed since it"):
        EM.place_beam(device, [0.2, 0.3])


def test_a_field_that_cannot_be_read_refuses_the_placement(autoscript, monkeypatch):
    device, client = autoscript
    device._detector_proxies["scan"].imsize = 4
    EM.acquire_scanned_image(device, ["haadf"])
    monkeypatch.setattr(type(device), "_get_stage", lambda self: (_ for _ in ()).throw(RuntimeError("stage server down")))
    with pytest.raises(ValueError, match="could not be read .*stage server down"):
        EM.place_beam(device, [0.2, 0.3])


def test_the_reply_says_which_image_the_fractions_were_taken_against(autoscript):
    device, client = autoscript
    scan = device._detector_proxies["scan"]
    scan.imsize, scan.scan_region = 4, [0.5, 0.5, 0.5, 0.5]
    small = EM.acquire_scanned_image(device, ["haadf"])
    scan.scan_region = [0.0, 0.0, 1.0, 1.0]
    whole = EM.acquire_scanned_image(device, ["haadf"])  # the newest image of the same field covers all of it
    reply = EM.place_beam(device, [0.6, 0.6])
    assert last_beam_position(client) == pytest.approx([0.6, 0.6])
    assert f"of image {whole}" in reply and f"not against the earlier image {small}" in reply
