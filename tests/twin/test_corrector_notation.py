"""The twin hands pyTEMlib corrector values in its own (Krivanek) notation.

CEOS reports aberrations in Haider's notation (Uhlemann & Haider, Ultramicroscopy 72
(1998) 109). The conversion must give pyTEMlib's make_chi the same aberration function.
"""

import math

import numpy as np
import pytest
from pyTEMlib import probe_tools

from asyncroscopy.instruments.electron_microscope.twin.optics import (
    corrector_to_pytemlib_nm,
)

# Haider notation: name -> (power of w, power of conj(w), prefactor).
HAIDER_TERMS = {
    "C1": (1, 1, 1 / 2), "A1": (0, 2, 1 / 2), "B2": (2, 1, 1.0), "A2": (0, 3, 1 / 3), "C3": (2, 2, 1 / 4),
    "S3": (3, 1, 1.0), "A3": (0, 4, 1 / 4), "B4": (3, 2, 1.0), "D4": (4, 1, 1.0), "A4": (0, 5, 1 / 5),
}
WAVELENGTH_M = 2.508e-12  # 200 kV


def _haider_chi(aberrations, theta, phi):
    w = theta * np.exp(1j * phi)
    total = np.zeros(w.shape, dtype=complex)
    for name, (p, q, prefactor) in HAIDER_TERMS.items():
        x, y = (list(aberrations[name]) + [0.0])[:2]
        total += prefactor * (x + 1j * y) * w**p * np.conj(w) ** q
    return 2 * math.pi / WAVELENGTH_M * total.real


def test_pytemlib_gets_the_same_aberration_function_as_ceos_reports():
    rng = np.random.default_rng(7)
    scales = {"C1": 5e-9, "A1": 5e-9, "B2": 50e-9, "A2": 50e-9, "C3": 1e-6, "S3": 500e-9, "A3": 500e-9,
              "B4": 5e-6, "D4": 5e-6, "A4": 5e-6}
    ceos = {name: [rng.normal() * s] if name in ("C1", "C3") else [rng.normal() * s, rng.normal() * s]
            for name, s in scales.items()}
    theta = np.linspace(0.0, 0.04, 41)[:, None] * np.ones((1, 72))
    phi = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)[None, :] * np.ones((41, 1))

    expected = _haider_chi(ceos, theta, phi)
    actual = probe_tools.make_chi(phi, theta, {**corrector_to_pytemlib_nm(ceos), "wavelength": WAVELENGTH_M * 1e9})

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())


def test_d4_is_three_fold_and_b4_one_fold():
    assert corrector_to_pytemlib_nm({"D4": [1e-9, 0.0]}) == {"C43a": pytest.approx(5.0), "C43b": 0.0}
    assert corrector_to_pytemlib_nm({"B4": [1e-9, 0.0]}) == {"C41a": pytest.approx(5.0), "C41b": 0.0}


def test_a_two_component_aberration_given_one_value_is_refused():
    with pytest.raises(ValueError, match="B2"):
        corrector_to_pytemlib_nm({"B2": [1e-9]})
