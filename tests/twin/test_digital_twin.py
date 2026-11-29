"""
Tests for the DigitalTwin Tango device.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from pathlib import Path

import h5py
import numpy as np
import pytest
import tango

class TestDigitalTwin:

    def test_state_is_on(self, twin_proxy: tango.DeviceProxy):
        assert twin_proxy.state() == tango.DevState.ON

    def test_manufacturer_is_digital_twin(self, twin_proxy: tango.DeviceProxy):
        assert twin_proxy.manufacturer == "UTKTeam"

    def test_defocus_commands_round_trip(self, twin_proxy: tango.DeviceProxy):
        twin_proxy.set_defocus(8e-9)

        assert twin_proxy.get_defocus() == pytest.approx(8e-9)

    def test_get_parameters_returns_status_json(self, twin_proxy: tango.DeviceProxy):
        import json

        parameters = json.loads(twin_proxy.get_parameters())

        assert parameters["manufacturer"] == "UTKTeam"
        assert parameters["stem_mode"] is True
        assert "defocus_m" in parameters
        assert "stage_position" in parameters
        assert "fov_m" in parameters
        assert parameters["scan_detectors"] == ["adf", "bf", "haadf"]
        assert parameters["spectrum_detectors"] == ["eds"]
        assert parameters["camera_detectors"] == []  # no camera model: acquire_camera_image is refused
        assert "scan" in parameters["device_proxies"]
        assert "detectors" not in parameters, "device roles must not be published as detectors"

    def test_get_image_returns_saved_hdf5(self, twin_proxy: tango.DeviceProxy, scan_proxy: tango.DeviceProxy):
        scan_proxy.imsize = 32
        scan_proxy.dwell_time = 1e-6
        scan_proxy.scan_region = [0.0, 0.0, 1.0, 1.0]

        saved_path = Path(twin_proxy.acquire_scanned_image(["haadf"]))

        assert saved_path.suffix == ".h5"
        assert saved_path.exists()
        with h5py.File(saved_path, "r") as h5:
            image = h5["image/HAADF"][()]
            assert image.shape == (32, 32)
            assert h5["image/HAADF"].attrs["acquisition_type"] == "acquire.image"
            assert h5["image/HAADF"].attrs["detector"] == "HAADF"
            assert h5.attrs["acquisition_type"] == "acquire.image" and h5.attrs["primary_array"] == "image/HAADF"
            assert h5.attrs["kind"] == "stem_image"

    def test_stage_navigation_changes_and_restores_view(
        self,
        twin_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        monkeypatch: pytest.MonkeyPatch,
    ):
        def fake_stage_render(self, imsize: int, dwell_time: float, detector_list: list, *args, **kwargs):
            self._sync_stage_from_proxy()
            stage_signal = int(round((self._stage_position[0] - self._stage_position[1]) * 1e10))
            return np.full((imsize, imsize), stage_signal, dtype=np.int16)

        from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin

        monkeypatch.setattr(DigitalTwin, "_render_stem_image", fake_stage_render)

        scan_proxy.imsize = 64
        scan_proxy.dwell_time = 1e-6
        scan_proxy.scan_region = [0.0, 0.0, 1.0, 1.0]

        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        with h5py.File(twin_proxy.acquire_scanned_image(["haadf"]), "r") as h5:
            image_a = h5["image/HAADF"][()]

        twin_proxy.move_stage([8e-9, -7e-9, 0.0, 0.0, 0.0])
        with h5py.File(twin_proxy.acquire_scanned_image(["haadf"]), "r") as h5:
            image_b = h5["image/HAADF"][()]
        assert not np.array_equal(image_a, image_b)

        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        with h5py.File(twin_proxy.acquire_scanned_image(["haadf"]), "r") as h5:
            image_a_again = h5["image/HAADF"][()]
        assert np.array_equal(image_a, image_a_again)

    def test_a_stage_position_given_to_place_beam_says_how_to_get_there(self, twin_proxy: tango.DeviceProxy):
        with pytest.raises(tango.DevFailed, match="call place_beam_at with it"):
            twin_proxy.place_beam([2.5e-7, -1.0e-7])
        twin_proxy.place_beam([0.5, 0.5])

    def test_a_position_outside_the_view_given_to_place_beam_at_says_the_move_that_reaches_it(self, twin_proxy: tango.DeviceProxy):
        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        twin_proxy.set_fov(2e-7)
        with pytest.raises(tango.DevFailed, match=r'call move_stage with \{"position": \[5e-07, -2e-07, 0\.0, 0\.0, 0\.0\]\}'):
            twin_proxy.place_beam_at([5e-7, -2e-7])

    def test_spectrum_is_repeatable_at_same_pose_and_beam(
        self,
        twin_proxy: tango.DeviceProxy,
        eds_proxy: tango.DeviceProxy,
    ):
        eds_proxy.exposure_time = 0.05
        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        twin_proxy.acquire_scanned_image([])  # place_beam takes fractions of an image of this field
        twin_proxy.place_beam([0.45, 0.55])

        with h5py.File(twin_proxy.acquire_spectrum("eds"), "r") as h5:
            spec_1 = h5["spectrum"][()]
        with h5py.File(twin_proxy.acquire_spectrum("eds"), "r") as h5:
            spec_2 = h5["spectrum"][()]
        assert spec_1.tolist() == spec_2.tolist()
