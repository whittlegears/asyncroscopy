from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import uniform_filter

from asyncroscopy.instruments.electron_microscope.polycrystalline_gold_digital_twin import PolycrystallineGoldDigitalTwin
from tests.gold_twin import gold_twin


def test_atomistic_grain_recipe_is_deterministic():
    sample_a = SimpleNamespace(volume_size_xy_nm=20.0, volume_thickness_nm=5.0, grain_size_angstrom=15.0, empty_grain_fraction=0.10, lattice_constant_angstrom=4.08, zone_axis_max_index=2, zone_axis_max_deviation_deg=2.0, acceleration_voltage_ev=200_000.0, convergence_angle_mrad=30.0)
    sample_b = SimpleNamespace(volume_size_xy_nm=20.0, volume_thickness_nm=5.0, grain_size_angstrom=15.0, empty_grain_fraction=0.10, lattice_constant_angstrom=4.08, zone_axis_max_index=2, zone_axis_max_deviation_deg=2.0, acceleration_voltage_ev=200_000.0, convergence_angle_mrad=30.0)
    PolycrystallineGoldDigitalTwin._generate_sample(sample_a, 41)
    PolycrystallineGoldDigitalTwin._generate_sample(sample_b, 41)

    assert np.array_equal(sample_a._grain_centers, sample_b._grain_centers)
    assert sample_a._grain_angles == sample_b._grain_angles
    assert all(np.array_equal(rotation_a, rotation_b) for rotation_a, rotation_b in zip(sample_a._grain_rotations, sample_b._grain_rotations))
    assert sample_a._empty_grain_indices == sample_b._empty_grain_indices
    assert sample_a._all_sample_elements == ["Au"]


def test_all_grains_are_within_two_degrees_of_a_primitive_zone_axis():
    sample = SimpleNamespace(volume_size_xy_nm=20.0, volume_thickness_nm=5.0, grain_size_angstrom=15.0, empty_grain_fraction=0.10, lattice_constant_angstrom=4.08, zone_axis_max_index=2, zone_axis_max_deviation_deg=2.0, acceleration_voltage_ev=200_000.0, convergence_angle_mrad=30.0)
    PolycrystallineGoldDigitalTwin._generate_sample(sample, 41)

    assert all(max(axis) <= 2 and np.gcd.reduce(axis) == 1 for axis in sample._grain_zone_axes)
    assert all(0.0 <= offset <= 2.0 for offset in sample._grain_zone_offsets)
    aligned_directions = [rotation @ (np.asarray(axis) / np.linalg.norm(axis)) for axis, rotation in zip(sample._grain_zone_axes, sample._grain_rotations)]
    actual_offsets = [np.degrees(np.arccos(np.clip(direction[2], -1.0, 1.0))) for direction in aligned_directions]
    assert all(offset <= 2.0 for offset in actual_offsets)
    assert all(parameter.zone_axis == sample._grain_zone_axes[index] for index, parameter in enumerate(sample._region_parameters))
    assert all(parameter.zone_offset_deg == sample._grain_zone_offsets[index] for index, parameter in enumerate(sample._region_parameters))


def test_atomistic_twin_has_no_voxel_size_property():
    assert not hasattr(PolycrystallineGoldDigitalTwin, "voxel_size_nm")


def test_raw_sample_potential_is_reused_for_an_unchanged_view():
    twin = gold_twin()

    first = twin._raw_sample_potential(32)
    second = twin._raw_sample_potential(32)

    assert second is first
    assert twin._raw_potential_cache_hits == 1


def test_probe_gets_corrector_values_converted_to_pytemlib_notation(monkeypatch):
    """The twin's probe uses the same aberration function as the correction score."""
    from asyncroscopy.analysis.correction import ceos_to_pytemlib
    from asyncroscopy.instruments.electron_microscope import polycrystalline_gold_digital_twin as gold_module

    captured = []
    real_get_probe = gold_module.probe_tools.get_probe

    def spy(aberrations, size_x, size_y, verbose=False):
        captured.append(dict(aberrations))
        return real_get_probe(aberrations, size_x, size_y, verbose=verbose)

    monkeypatch.setattr(gold_module.probe_tools, "get_probe", spy)
    twin = gold_twin(energy_spread_ev=0.0)  # one probe, at the corrector's own C1

    twin._render_stem_image(32, 1e-6)

    assert len(captured) == 1
    assert captured[0].items() >= ceos_to_pytemlib(twin.aberrations).items()


def test_focal_spread_averages_probes_around_the_corrector_focus(monkeypatch):
    from asyncroscopy.instruments.electron_microscope import polycrystalline_gold_digital_twin as gold_module

    focuses = []
    real_get_probe = gold_module.probe_tools.get_probe

    def spy(aberrations, size_x, size_y, verbose=False):
        focuses.append(aberrations["C10"])
        return real_get_probe(aberrations, size_x, size_y, verbose=verbose)

    monkeypatch.setattr(gold_module.probe_tools, "get_probe", spy)
    twin = gold_twin(energy_spread_ev=0.3, chromatic_aberration_mm=1.6)

    twin._render_stem_image(32, 1e-6)

    rms_nm = 1.6e6 * (0.3 / 2.3548) / 200_000.0
    assert len(focuses) == 7 and np.mean(focuses) == pytest.approx(0.0, abs=1e-9)
    assert max(focuses) == pytest.approx(np.sqrt(2) * rms_nm * np.polynomial.hermite.hermgauss(7)[0].max())


def test_source_size_blurs_the_probe():
    sharp = gold_twin(source_size_angstrom=0.0, energy_spread_ev=0.0)
    blurred = gold_twin(source_size_angstrom=1.0, energy_spread_ev=0.0)
    aberrations = {"C10": 0.0, "acceleration_voltage": 200_000.0, "FOV": 2.0, "convergence_angle": 30.0}

    peak_sharp = sharp._probe(dict(aberrations), 64).max()
    peak_blurred = blurred._probe(dict(aberrations), 64).max()

    assert peak_blurred < 0.8 * peak_sharp


def test_columnar_grains_give_one_orientation_through_the_thickness():
    twin = gold_twin(volume_size_xy_nm=6.0, volume_thickness_nm=3.0, grain_size_angstrom=20.0, empty_grain_fraction=0.0)

    atoms = twin._atoms_in_box(0.0, 60.0, 0.0, 60.0, 30.0)
    owner_from_xy = twin._grain_tree.query(atoms[:, :2])[1]

    assert twin._grain_dims == 2
    assert np.ptp(twin._grain_centers[:, 2]) == 0.0
    assert len(np.unique(owner_from_xy)) > 1
    assert atoms[:, 2].min() >= 0.0 and atoms[:, 2].max() < 30.0


def test_grain_size_sets_the_grain_count():
    columnar = gold_twin(volume_size_xy_nm=20.0, volume_thickness_nm=5.0, grain_size_angstrom=50.0)
    stacked = gold_twin(volume_size_xy_nm=20.0, volume_thickness_nm=5.0, grain_size_angstrom=50.0, columnar_grains=False)

    assert len(columnar._grain_centers) == round(200.0**2 / (np.pi * 25.0**2))
    assert len(stacked._grain_centers) == round(200.0**2 * 50.0 / (4 / 3 * np.pi * 25.0**3))


def test_the_sample_fills_the_box_at_gold_density():
    twin = gold_twin(volume_size_xy_nm=6.0, volume_thickness_nm=2.0, grain_size_angstrom=30.0, empty_grain_fraction=0.0)

    atoms = twin._atoms_in_box(10.0, 50.0, 10.0, 50.0, 20.0)

    density = len(atoms) / (40.0 * 40.0 * 20.0)
    assert density == pytest.approx(4 / 4.08**3, rel=0.03)


def test_dose_follows_the_collection_fraction_with_no_hidden_factor():
    dose = gold_twin()._dose_metadata(1e-6)

    assert dose["mean_collected_electrons_per_pixel"] == pytest.approx(1e-6 * 100e-12 / 1.602e-19 * 0.1)
    assert dose["haadf_collection_fraction"] == 0.1


def test_more_dose_means_less_shot_noise():
    def noise(fraction):
        image = gold_twin(haadf_collection_fraction=fraction, blur_noise_level=0.0)._render_stem_image(64, 1e-6)
        return float(np.std(image - uniform_filter(image, size=3)))

    assert noise(1.0) < noise(0.01)


def test_the_image_stays_within_zero_and_one_with_background_noise():
    image = gold_twin(blur_noise_level=0.5)._render_stem_image(64, 1e-6)

    assert image.min() >= 0.0 and image.max() <= 1.0
