"""A Tango-free PolycrystallineGoldDigitalTwin for unit tests.

The device's own methods run on a plain namespace that holds its properties, so a
test can render images without a Tango server or the corrector device.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np

from asyncroscopy.instruments.electron_microscope.hardware.corrector_digital_twin import DEFAULT_ABERRATIONS
from asyncroscopy.instruments.electron_microscope.polycrystalline_gold_digital_twin import PolycrystallineGoldDigitalTwin

# Small, fast defaults; each test overrides what it is about.
PROPERTIES = dict(
    volume_size_xy_nm=4.0, volume_thickness_nm=1.0, grain_size_angstrom=10.0, columnar_grains=True,
    empty_grain_fraction=0.15, lattice_constant_angstrom=4.08, zone_axis_max_index=2, zone_axis_max_deviation_deg=2.0,
    acceleration_voltage_ev=200_000.0, convergence_angle_mrad=30.0, beam_current_pa=100.0,
    haadf_collection_fraction=0.1, blur_noise_level=0.05, blur_noise_frequency=0.02,
    source_size_angstrom=0.5, energy_spread_ev=0.3, chromatic_aberration_mm=1.6, focus_height_m=0.0, sample_seed=1,
)
METHODS = ("_raw_sample_potential", "_atoms_in_box", "_probe", "_render_stem_image", "_dose_metadata", "_focus_error_m")


def gold_twin(fov_m: float = 2e-9, seed: int = 41, **overrides) -> SimpleNamespace:
    """A generated sample; ``twin.aberrations`` is the corrector state its probe uses (CEOS, metres)."""
    twin = SimpleNamespace(**{**PROPERTIES, **overrides}, _fov=fov_m, _stage_position=np.zeros(5))
    twin.aberrations = copy.deepcopy(DEFAULT_ABERRATIONS)
    twin._sync_stage_from_proxy = lambda: None
    twin._corrector_coefficients = lambda: copy.deepcopy(twin.aberrations)
    twin._noise_seed = lambda pose_seed: pose_seed
    for name in METHODS:
        setattr(twin, name, getattr(PolycrystallineGoldDigitalTwin, name).__get__(twin))
    PolycrystallineGoldDigitalTwin._generate_sample(twin, seed)
    return twin
