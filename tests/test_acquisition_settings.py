"""Tests for the microscope settings saved in each .h5 acquisition."""

import json
import types
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pytest
from tiled.adapters.hdf5 import HDF5Adapter
from tiled.client import Context, from_context
from tiled.server.app import build_app

from asyncroscopy.data.data_reader import describe_tiled_node
from asyncroscopy.instruments.electron_microscope.auto_script import AutoScriptMicroscope
from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin
from asyncroscopy.instruments.electron_microscope.digital_twin_tilt import DigitalTwinTilt

FULL_FRAME = [0.0, 0.0, 1.0, 1.0]


def file_settings(path):
    with h5py.File(path, "r") as h5:
        return dict(h5.attrs)


@pytest.fixture
def scan(scan_proxy):
    """Set a small full-frame scan and restore the old scan settings afterwards."""
    old = (scan_proxy.imsize, scan_proxy.dwell_time, list(scan_proxy.scan_region), scan_proxy.output_format)
    scan_proxy.imsize = 32
    scan_proxy.dwell_time = 2e-6
    scan_proxy.scan_region = FULL_FRAME
    scan_proxy.output_format = ".h5"
    yield scan_proxy
    scan_proxy.imsize, scan_proxy.dwell_time, scan_proxy.scan_region, scan_proxy.output_format = old


def optics(**changes):
    values = {
        "optical_mode": "Stem",
        "illumination_mode": "Probe",
        "projector_mode": "Imaging",
        "spot_size_index": 6,
        "scan_field_of_view": 5e-8,
        "defocus": -2e-8,
        "acceleration_voltage": types.SimpleNamespace(value=300000.0),
        "camera_length": types.SimpleNamespace(value=types.SimpleNamespace(calibrated=0.115)),
    }
    values.update(changes)
    return types.SimpleNamespace(**values)


class FakeAcquisition:
    def acquire_stem_images_advanced(self, settings):
        return [types.SimpleNamespace(data=np.zeros((settings.size, settings.size), dtype=np.uint16))]

    def acquire_camera_image_advanced(self, settings):
        return types.SimpleNamespace(data=np.zeros((settings.size, settings.size), dtype=np.uint16))


async def fake_register(client, path, **kwargs):
    pass


@pytest.fixture
def connect_autoscript(monkeypatch):
    """Give the running AutoScript device a fake microscope handle."""
    def connect(**optics_changes):
        eds = types.SimpleNamespace(acquire_spectrum=lambda settings: np.arange(8))
        handle = types.SimpleNamespace(
            optics=optics(**optics_changes),
            acquisition=FakeAcquisition(),
            analysis=types.SimpleNamespace(eds=eds),
        )
        monkeypatch.setattr(AutoScriptMicroscope, "_microscope", property(lambda self: handle, lambda self, value: None), raising=False)
        # Registering a file must not contact a real Tiled server.
        monkeypatch.setattr("asyncroscopy.data.data.from_uri", lambda *args, **kwargs: object())
        monkeypatch.setattr("asyncroscopy.data.data.register", fake_register)
    return connect




def test_twin_image_file_holds_the_settings(twin_proxy, scan, stage_proxy):
    twin_proxy.set_fov(16e-9)
    twin_proxy.set_defocus(8e-9)
    twin_proxy.move_stage([1e-9, 2e-9, 0.0, 0.0, 0.0])
    settings = file_settings(twin_proxy.acquire_scanned_image(["haadf"]))
    twin_proxy.move_stage([0.0] * 5)

    assert settings["simulated"]
    assert settings["field_of_view_m"] == pytest.approx(16e-9)
    assert settings["pixel_size_m"] == pytest.approx(16e-9 / 32)
    assert settings["defocus_m"] == pytest.approx(8e-9)
    assert settings["dwell_time_s"] == pytest.approx(2e-6)
    assert json.loads(settings["scan_region"]) == FULL_FRAME
    assert json.loads(settings["stage_position"])[:2] == pytest.approx([1e-9, 2e-9])
    assert json.loads(settings["settings_unavailable"]) == []
    assert datetime.fromisoformat(settings["acquisition_started"]).tzinfo is not None


def test_partial_scan_has_no_pixel_size(twin_proxy, scan):
    scan.scan_region = [0.0, 0.0, 0.5, 0.5]
    settings = file_settings(twin_proxy.acquire_scanned_image(["haadf"]))
    assert "pixel_size_m" not in settings
    assert json.loads(settings["scan_region"]) == [0.0, 0.0, 0.5, 0.5]


def test_spectrum_file_holds_the_exposure_time(twin_proxy, eds_proxy):
    eds_proxy.exposure_time = 0.25
    settings = file_settings(twin_proxy.acquire_spectrum("eds"))
    assert settings["exposure_time_s"] == pytest.approx(0.25)
    assert "pixel_size_m" not in settings


def test_tilt_twin_4d_file_holds_the_settings(tilt_twin_proxy, scan, monkeypatch):
    # abTEM is optional, so replace the simulation.
    monkeypatch.setattr(DigitalTwinTilt, "_simulate_diffraction_from_atoms", lambda self, atoms, size: np.zeros((size, size)))
    scan.imsize = 2
    settings = file_settings(tilt_twin_proxy.acquire_scanned_data_advanced())
    assert settings["simulated"]
    assert settings["field_of_view_m"] == pytest.approx(tilt_twin_proxy.get_fov())


def test_autoscript_image_file_holds_the_settings(auto_script_proxy, scan, data_save_dir, data_proxy, connect_autoscript):
    data_proxy.save_path = str(data_save_dir)
    connect_autoscript()
    settings = file_settings(data_save_dir / auto_script_proxy.acquire_scanned_image(["haadf"]))
    assert not settings["simulated"]
    assert settings["acceleration_voltage_v"] == 300000.0
    assert settings["optical_mode"] == "Stem"
    assert settings["spot_size_index"] == 6
    assert settings["camera_length_m"] == pytest.approx(0.115)
    assert settings["pixel_size_m"] == pytest.approx(5e-8 / 32)
    assert json.loads(settings["settings_unavailable"]) == []


def test_autoscript_spectrum_file_holds_the_exposure_time(
    auto_script_proxy, eds_proxy, data_save_dir, data_proxy, connect_autoscript
):
    data_proxy.save_path = str(data_save_dir)
    connect_autoscript()
    eds_proxy.exposure_time = 0.5
    settings = file_settings(data_save_dir / auto_script_proxy.acquire_spectrum("eds"))
    assert settings["exposure_time_s"] == pytest.approx(0.5)
    assert settings["acceleration_voltage_v"] == 300000.0


def test_image_is_saved_when_settings_cannot_be_read(
    auto_script_proxy, scan, data_save_dir, data_proxy, connect_autoscript
):
    data_proxy.save_path = str(data_save_dir)
    # None has no .value, and an object() cannot be written to the file.
    connect_autoscript(acceleration_voltage=None, spot_size_index=object())
    path = data_save_dir / auto_script_proxy.acquire_scanned_image(["haadf"])
    settings = file_settings(path)
    assert json.loads(settings["settings_unavailable"]) == ["acceleration_voltage_v", "spot_size_index"]
    assert "acceleration_voltage_v" not in settings
    assert settings["defocus_m"] == pytest.approx(-2e-8)
    with h5py.File(path, "r") as h5:
        assert h5["image/HAADF"].shape == (32, 32)


def test_settings_are_read_before_the_acquisition(twin_proxy, scan, monkeypatch):
    def render_and_change_focus(self, imsize, dwell_time, detector_list):
        self._defocus = 99.0
        return np.zeros((imsize, imsize))

    monkeypatch.setattr(DigitalTwin, "_render_stem_image", render_and_change_focus)
    twin_proxy.set_defocus(3e-9)
    settings = file_settings(twin_proxy.acquire_scanned_image(["haadf"]))
    twin_proxy.set_defocus(0.0)
    assert settings["defocus_m"] == pytest.approx(3e-9)


def test_tiff_acquisition_does_not_read_the_settings(twin_proxy, scan, monkeypatch):
    def fail(self):
        raise AssertionError("settings were read for a .tiff acquisition")

    monkeypatch.setattr(DigitalTwin, "_settings_readers", fail)
    scan.output_format = ".tiff"
    assert twin_proxy.acquire_scanned_image(["haadf"]).startswith("stem_image_")


def test_tiled_shows_the_settings_to_the_agent(twin_proxy, scan):
    path = Path(twin_proxy.acquire_scanned_image(["haadf"]))
    tree = HDF5Adapter.from_uris(path.as_uri())
    with Context.from_app(build_app(tree)) as context:
        described = describe_tiled_node("image.h5", "", from_context(context), max_values=0)
    assert described["attrs"]["dwell_time_s"] == pytest.approx(2e-6)
    assert [item["name"] for item in described["datasets"]] == ["image/HAADF"]
