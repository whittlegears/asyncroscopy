"""The intensity, magnification and diffraction commands, and the declared units of beam tilt."""
import json
import types
from pathlib import Path

import pytest
import tango
from autoscript_tem_microscope_client.enumerations import ProjectorMode

from asyncroscopy.instruments.electron_microscope.auto_script import AutoScriptMicroscope, ApplicationServerException


def step(nominal: float) -> types.SimpleNamespace:
    return types.SimpleNamespace(nominal=nominal)


class Steps:
    """An AutoScript list of steps, such as magnification or camera length, that records each value set."""

    def __init__(self, nominals: list[float], current: float, mode: types.SimpleNamespace | None = None, needs=None) -> None:
        self.available_values = [step(n) for n in nominals]
        self._value = next(s for s in self.available_values if s.nominal == current)
        self.mode, self.needs, self.set = mode, needs, []

    @property
    def value(self):
        if self.needs is not None and self.mode.projector_mode != self.needs:
            raise RuntimeError("only available in diffraction mode")
        return self._value

    @value.setter
    def value(self, chosen) -> None:
        if self.needs is not None and self.mode.projector_mode != self.needs:
            raise RuntimeError("only available in diffraction mode")
        self._value = chosen
        self.set.append(chosen.nominal)


def driver(optics: types.SimpleNamespace) -> AutoScriptMicroscope:
    microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
    microscope._microscope = types.SimpleNamespace(optics=optics)
    microscope.logged = []
    microscope.error_stream = microscope.logged.append  # Tango's logger needs a running device server
    return microscope


def test_intensity_writes_autoscript_optics() -> None:
    optics = types.SimpleNamespace(intensity=1.0)
    AutoScriptMicroscope._set_intensity(driver(optics), 0.4)
    assert optics.intensity == pytest.approx(0.4)


def test_magnification_takes_the_nearest_step() -> None:
    optics = types.SimpleNamespace(magnification=Steps([8300, 46000, 190000], 190000))
    microscope = driver(optics)
    AutoScriptMicroscope._set_magnification(microscope, 50000)
    assert optics.magnification.value.nominal == 46000


def test_diffraction_switches_mode_and_puts_mode_and_length_back(monkeypatch) -> None:
    optics = types.SimpleNamespace(projector_mode=ProjectorMode.IMAGING)
    optics.camera_length = Steps([0.096, 0.235, 0.46], 0.235, optics, ProjectorMode.DIFFRACTION)
    microscope = driver(optics)
    seen = {}

    def fake_camera(self, *settings, kind="camera_image"):
        seen.update(mode=optics.projector_mode, length=optics.camera_length.value.nominal, kind=kind, settings=settings)
        return "diffraction_image_1.h5"

    monkeypatch.setattr(AutoScriptMicroscope, "_acquire_camera_image", fake_camera)
    key = AutoScriptMicroscope._acquire_diffraction_image(microscope, 0.5, 512, 0.1, "BM-Ceta", "Full", 1, ".h5")
    assert key == "diffraction_image_1.h5"
    assert seen == {"mode": ProjectorMode.DIFFRACTION, "length": 0.46, "kind": "diffraction",
                    "settings": (512, 0.1, "BM-Ceta", "Full", 1, ".h5")}
    assert optics.projector_mode == ProjectorMode.IMAGING and optics.camera_length.set == [0.46, 0.235]


def broken(self, *settings, kind="camera_image"):
    raise RuntimeError("camera lost")


def saved(self, *settings, kind="camera_image"):
    return "diffraction_image_1.h5"


def diffraction_optics(mode=ProjectorMode.IMAGING) -> types.SimpleNamespace:
    optics = types.SimpleNamespace(projector_mode=mode)
    optics.camera_length = Steps([0.096, 0.235, 0.46], 0.235, optics, ProjectorMode.DIFFRACTION)
    return optics


def test_diffraction_puts_mode_and_length_back_when_the_acquisition_fails(monkeypatch) -> None:
    optics = diffraction_optics()
    monkeypatch.setattr(AutoScriptMicroscope, "_acquire_camera_image", broken)
    with pytest.raises(RuntimeError, match="camera lost"):
        AutoScriptMicroscope._acquire_diffraction_image(driver(optics), 0.5, 512, 0.1, "BM-Ceta", "Full")
    assert optics.projector_mode == ProjectorMode.IMAGING and optics.camera_length.set == [0.46, 0.235]


def test_diffraction_already_in_diffraction_mode_stays_there(monkeypatch) -> None:
    optics = diffraction_optics(ProjectorMode.DIFFRACTION)
    monkeypatch.setattr(AutoScriptMicroscope, "_acquire_camera_image", saved)
    AutoScriptMicroscope._acquire_diffraction_image(driver(optics), 0.1, 512, 0.1, "BM-Ceta", "Full")
    assert optics.projector_mode == ProjectorMode.DIFFRACTION and optics.camera_length.value.nominal == 0.235


class StuckLength(Steps):
    """A camera length that accepts the first change and then refuses to change again."""

    @Steps.value.setter
    def value(self, chosen) -> None:
        if self.set:
            raise RuntimeError("camera length refused")
        Steps.value.fset(self, chosen)


def test_a_failed_restore_after_a_good_acquisition_names_the_saved_key(monkeypatch) -> None:
    optics = types.SimpleNamespace(projector_mode=ProjectorMode.IMAGING)
    optics.camera_length = StuckLength([0.235, 0.46], 0.235, optics, ProjectorMode.DIFFRACTION)
    monkeypatch.setattr(AutoScriptMicroscope, "_acquire_camera_image", saved)
    microscope = driver(optics)
    with pytest.raises(RuntimeError, match="saved as diffraction_image_1.h5, but the camera length could not be put back"):
        AutoScriptMicroscope._acquire_diffraction_image(microscope, 0.46, 512, 0.1, "BM-Ceta", "Full")
    assert optics.projector_mode == ProjectorMode.IMAGING
    assert microscope.logged == ["Could not put back the camera length: camera length refused"]


def test_a_failed_acquisition_stays_the_error_when_the_restore_also_fails(monkeypatch) -> None:
    optics = types.SimpleNamespace(projector_mode=ProjectorMode.IMAGING)
    optics.camera_length = StuckLength([0.235, 0.46], 0.235, optics, ProjectorMode.DIFFRACTION)
    monkeypatch.setattr(AutoScriptMicroscope, "_acquire_camera_image", broken)
    with pytest.raises(RuntimeError, match="camera lost"):
        AutoScriptMicroscope._acquire_diffraction_image(driver(optics), 0.46, 512, 0.1, "BM-Ceta", "Full")
    assert optics.projector_mode == ProjectorMode.IMAGING


def test_a_mode_switch_that_raises_after_switching_is_still_undone(monkeypatch) -> None:
    class Optics:
        def __init__(self):
            self._mode, self.camera_length = ProjectorMode.IMAGING, None

        @property
        def projector_mode(self):
            return self._mode

        @projector_mode.setter
        def projector_mode(self, mode):
            self._mode = mode
            if mode == ProjectorMode.DIFFRACTION:
                raise TimeoutError("the reply timed out after the switch")

    optics = Optics()
    with pytest.raises(TimeoutError):
        AutoScriptMicroscope._acquire_diffraction_image(driver(optics), 0.235, 512, 0.1, "BM-Ceta", "Full")
    assert optics.projector_mode == ProjectorMode.IMAGING


def test_no_available_steps_gives_a_clear_error_and_the_mode_comes_back(monkeypatch) -> None:
    optics = types.SimpleNamespace(projector_mode=ProjectorMode.IMAGING)
    optics.camera_length = Steps([0.235], 0.235, optics, ProjectorMode.DIFFRACTION)
    optics.camera_length.available_values = []
    with pytest.raises(ValueError, match="no camera length steps are available"):
        AutoScriptMicroscope._acquire_diffraction_image(driver(optics), 0.235, 512, 0.1, "BM-Ceta", "Full")
    assert optics.projector_mode == ProjectorMode.IMAGING
    with pytest.raises(ValueError, match="no magnification steps are available"):
        AutoScriptMicroscope._set_magnification(driver(types.SimpleNamespace(magnification=types.SimpleNamespace(available_values=[]))), 46000)


def test_a_failed_beam_tilt_is_raised_not_only_logged() -> None:
    class Deflectors:
        @property
        def beam_tilt(self):
            return types.SimpleNamespace(x=0.0, y=0.0)

        @beam_tilt.setter
        def beam_tilt(self, value):
            raise RuntimeError("deflector refused")

    with pytest.raises(RuntimeError, match="deflector refused"):
        AutoScriptMicroscope._set_beam_tilt(driver(types.SimpleNamespace(deflectors=Deflectors())), [1e-3, 0.0])


@pytest.mark.parametrize(("command", "value", "words"), [
    ("set_intensity", 1.5, "from 0 to 1"),
    ("set_intensity", -0.1, "from 0 to 1"),
    ("set_intensity", float("nan"), "from 0 to 1"),
    ("set_magnification", 0.0, "positive number"),
    ("set_magnification", float("inf"), "positive number"),
    ("acquire_diffraction_image", -0.2, "positive number"),
    ("acquire_diffraction_image", float("inf"), "positive number"),
    ("set_beam_tilt", [0.001], "two values"),
])
def test_values_out_of_range_are_refused_before_the_microscope(auto_script_proxy: tango.DeviceProxy, command, value, words) -> None:
    with pytest.raises(tango.DevFailed, match=words):
        auto_script_proxy.command_inout(command, value)


def test_the_commands_declare_their_units(auto_script_proxy: tango.DeviceProxy) -> None:
    described = {name: auto_script_proxy.command_query(name) for name in (
        "set_beam_tilt", "get_beam_tilt", "set_intensity", "set_magnification", "acquire_diffraction_image")}
    assert "radians" in described["set_beam_tilt"].in_type_desc
    assert "radians" in described["get_beam_tilt"].out_type_desc
    assert "get_parameters reports it" in described["set_intensity"].in_type_desc
    assert "get_parameters reports it" in described["set_magnification"].in_type_desc
    assert "saturate" in described["acquire_diffraction_image"].in_type_desc
    assert "0 to 1" in described["set_intensity"].in_type_desc
    assert "nearest available step" in described["set_magnification"].in_type_desc
    assert "meters" in described["acquire_diffraction_image"].in_type_desc


def test_the_twin_reports_intensity_and_the_nearest_magnification_step(twin_proxy: tango.DeviceProxy) -> None:
    def reported() -> dict:
        return json.loads(twin_proxy.get_parameters())

    twin_proxy.set_intensity(0.35)
    twin_proxy.set_magnification(44000)
    assert reported()["intensity"] == pytest.approx(0.35) and reported()["magnification"] == 46000
    with pytest.raises(tango.DevFailed, match="from 0 to 1"):
        twin_proxy.set_intensity(2.0)
    assert reported()["intensity"] == pytest.approx(0.35)
    twin_proxy.set_intensity(1.0)  # the twin fixture is shared by the whole test session
    twin_proxy.set_magnification(190000)


def test_a_twin_without_diffraction_refuses_rather_than_return_another_image(twin_proxy: tango.DeviceProxy) -> None:
    with pytest.raises(tango.DevFailed, match="does not support diffraction"):
        twin_proxy.acquire_diffraction_image(0.235)


def test_the_diffraction_twin_saves_a_pattern_with_its_camera_length(tmp_path) -> None:
    pytest.importorskip("abtem", exc_type=ImportError)
    import h5py
    import numpy as np
    from test_digital_twin_diffraction import twin_for_path

    twin = twin_for_path(tmp_path)
    twin._particle_id_map = np.zeros((64, 64), dtype=np.int16)
    twin._rattle_map = np.zeros((64, 64), dtype=np.float32)
    twin._particle_records_base = []
    path = twin._acquire_diffraction_image(0.5, 32, 0.1, "BM-Ceta", "Full")
    with h5py.File(path, "r") as h5:
        assert h5["image"].attrs["acquisition_type"] == "diffraction"
        assert h5["image"].attrs["camera_length_m"] == pytest.approx(0.46)  # the nearest step, as on AutoScript
        assert h5["image"][()].shape == (32, 32)
    assert twin._camera_length is None


def test_a_twin_without_a_camera_device_says_so(particles_twin_proxy: tango.DeviceProxy) -> None:
    with pytest.raises(tango.DevFailed, match="No camera device"):
        particles_twin_proxy.acquire_diffraction_image(0.235)


def test_the_tilt_twin_acquires_a_diffraction_pattern(tilt_twin_proxy: tango.DeviceProxy) -> None:
    pytest.importorskip("abtem", exc_type=ImportError)
    h5py = pytest.importorskip("h5py")
    with h5py.File(Path(tilt_twin_proxy.acquire_diffraction_image(0.25)), "r") as h5:
        assert h5["image"].attrs["acquisition_type"] == "diffraction"
        assert h5["image"].attrs["camera_length_m"] == pytest.approx(0.235)  # the nearest step


class StemOptics:
    """AutoScript optics in STEM mode, where reading the intensity is refused."""
    optical_mode, is_accelerator_on, acceleration_voltage = "Stem", True, types.SimpleNamespace(value=2e5)
    objective_lens_mode, projector_mode, spot_size_index, is_eftem_on = "HM", "Imaging", 5, False
    beam_stopper = types.SimpleNamespace(insertion_state="Retracted")
    blanker = types.SimpleNamespace(is_beam_blanked=False)
    scan_rotation, scan_field_of_view = 0.0, 1e-7
    aperture_mechanisms = types.SimpleNamespace(get_available=lambda: [])
    deflectors = types.SimpleNamespace(get_available_deflectors=lambda: [])

    @property
    def intensity(self):
        raise ApplicationServerException("Intensity is not available in STEM mode")

    @property
    def illumination_mode(self):
        raise ApplicationServerException("IlluminationMode is only available on systems with three condenser lenses.")


def test_get_parameters_works_in_stem_mode_on_two_condenser_systems() -> None:
    microscope = driver(StemOptics())
    microscope._microscope.service = types.SimpleNamespace(system=types.SimpleNamespace(name="twin"))
    microscope._microscope.vacuum = types.SimpleNamespace(state="Ready", column_valves=types.SimpleNamespace(state="Opened"))
    status = json.loads(AutoScriptMicroscope._get_parameters(microscope))
    assert status["scan_field_of_view"] == 1e-7
    assert not {"intensity", "magnification", "illumination_mode"} & status.keys()
