"""Every digital twin states what its images respond to, so nobody mistakes one twin for another."""

import pytest

from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin
from asyncroscopy.instruments.electron_microscope.digital_twin_diffraction import DigitalTwinDiffraction
from asyncroscopy.instruments.electron_microscope.digital_twin_particles import DigitalTwinParticles
from asyncroscopy.instruments.electron_microscope.digital_twin_tilt import DigitalTwinTilt
from asyncroscopy.instruments.electron_microscope.polycrystalline_gold_digital_twin import PolycrystallineGoldDigitalTwin

TWINS = [DigitalTwin, DigitalTwinDiffraction, DigitalTwinParticles, DigitalTwinTilt, PolycrystallineGoldDigitalTwin]


@pytest.mark.parametrize("twin", TWINS, ids=lambda cls: cls.__name__)
def test_each_twin_states_its_own_notes(twin):
    notes = twin.__dict__.get("SIMULATION_NOTES")

    assert notes is not None, f"{twin.__name__} must state its own SIMULATION_NOTES, not inherit them"
    assert notes["sample"] and notes["image_responds_to"] and notes["image_ignores"]


def test_only_the_gold_twin_images_follow_the_corrector():
    follows = [twin.__name__ for twin in TWINS if any("corrector" in item for item in twin.SIMULATION_NOTES["image_responds_to"])]

    assert follows == ["PolycrystallineGoldDigitalTwin"]


def test_a_twin_without_notes_is_reported_as_not_audited():
    class Unaudited(DigitalTwin):
        sample_seed = 1  # a plain value in place of the Tango device property

    twin = Unaudited.__new__(Unaudited)

    info = DigitalTwin._simulation_info(twin)

    assert info["twin_class"] == "Unaudited"
    assert info["image_ignores"] == "not audited"
