"""Atomistic polycrystalline gold digital twin."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import pyTEMlib.image_tools as image_tools
import pyTEMlib.probe_tools as probe_tools
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tango.server import command, device_property

from asyncroscopy.analysis.correction import ceos_to_pytemlib
from asyncroscopy.data.data_writer import save_acquisition, scan_attrs, utc_now
from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin


@lru_cache(maxsize=8)
def _fcc_ball_cached(lattice_constant: float, radius_cells: int) -> np.ndarray:
    cells = np.arange(-radius_cells, radius_cells + 1)
    corners = np.stack(np.meshgrid(cells, cells, cells, indexing="ij"), axis=-1).reshape(-1, 3).astype(float)
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    positions = (corners[:, None, :] + basis[None, :, :]).reshape(-1, 3) * lattice_constant
    positions = positions[np.linalg.norm(positions, axis=1) <= (radius_cells - 1) * lattice_constant]
    positions.setflags(write=False)
    return positions


def _fcc_ball(lattice_constant: float, radius: float) -> np.ndarray:
    """FCC lattice sites within at least ``radius`` of the origin (cached by whole cells)."""
    return _fcc_ball_cached(float(lattice_constant), int(np.ceil(radius / lattice_constant)) + 2)


@dataclass(frozen=True)
class GrainParameters:
    label: int
    occupied: bool
    center_angstrom: tuple[float, float, float]
    zone_axis: tuple[int, int, int]
    zone_offset_deg: float
    orientation_euler_deg: tuple[float, float, float]
    composition: dict[str, float]


class PolycrystallineGoldDigitalTwin(DigitalTwin):
    """Atomistic FCC Au grains rendered through a digital-twin corrector probe."""

    SIMULATION_NOTES = {
        "sample": "atomistic polycrystalline FCC gold film (volume_size_xy_nm x volume_thickness_nm), columnar grains of grain_size_angstrom",
        "image_responds_to": [
            "stage x/y",
            "stage z (focus error = C1 - (z - focus_height_m))",
            "field of view",
            "corrector aberrations, including C1 set by set_defocus",
        ],
        "image_ignores": ["stage alpha/beta tilt"],
    }

    volume_size_xy_nm = device_property(dtype=float, default_value=200.0)
    volume_thickness_nm = device_property(dtype=float, default_value=20.0)
    grain_size_angstrom = device_property(dtype=float, default_value=50.0, doc="Mean grain diameter in Angstrom.")
    columnar_grains = device_property(
        dtype=bool,
        default_value=True,
        doc=(
            "True: each grain runs through the whole thickness, as in an evaporated film, so every "
            "projected column has one orientation. False: grains are 3D cells that stack in projection."
        ),
    )
    empty_grain_fraction = device_property(dtype=float, default_value=0.15)
    lattice_constant_angstrom = device_property(dtype=float, default_value=4.08)
    zone_axis_max_index = device_property(dtype=int, default_value=2)
    zone_axis_max_deviation_deg = device_property(dtype=float, default_value=2.0)
    acceleration_voltage_ev = device_property(dtype=float, default_value=200_000.0)
    convergence_angle_mrad = device_property(dtype=float, default_value=30.0)
    beam_current_pa = device_property(dtype=float, default_value=100.0)
    haadf_collection_fraction = device_property(
        dtype=float,
        default_value=0.1,
        doc=(
            "Fraction of the beam the HAADF detector collects, which sets the shot noise. "
            "0.1 at 100 pA and 1 us dwell is about 62 electrons per pixel."
        ),
    )
    blur_noise_level = device_property(
        dtype=float,
        default_value=0.05,
        doc="Weight of the slowly varying background added to the image (0 turns it off).",
    )
    blur_noise_frequency = device_property(
        dtype=float,
        default_value=0.02,
        doc="Width of the background's frequency filter in cycles per pixel; 0.02 gives features about 50 px across.",
    )
    source_size_angstrom = device_property(
        dtype=float,
        default_value=0.5,
        doc="FWHM of the demagnified source; blurs the probe intensity (finite spatial coherence). 0 turns it off.",
    )
    energy_spread_ev = device_property(
        dtype=float,
        default_value=0.3,
        doc="FWHM energy spread of the gun; with chromatic aberration it spreads the focus (finite temporal coherence).",
    )
    chromatic_aberration_mm = device_property(dtype=float, default_value=1.6, doc="Cc in millimetres.")
    focus_height_m = device_property(
        dtype=float,
        default_value=0.0,
        doc=(
            "Stage z at which the film is in focus with C1 = 0. Raising the stage by dz has the same "
            "effect as changing C1 by -dz, as in DigitalTwinTilt (in focus when defocus equals z)."
        ),
    )

    def init_device(self) -> None:
        super().init_device()
        self._fov = 20e-9
        self._manufacturer = "UTKTeam Atomistic Polycrystalline Gold Digital Twin"

    def _generate_sample(self, seed: int) -> None:
        sample_xy_angstrom = float(self.volume_size_xy_nm) * 10.0
        sample_z_angstrom = float(self.volume_thickness_nm) * 10.0
        grain_size_angstrom = float(self.grain_size_angstrom)
        empty_grain_fraction = float(self.empty_grain_fraction)
        zone_axis_max_index = int(self.zone_axis_max_index)
        zone_axis_max_deviation_deg = float(self.zone_axis_max_deviation_deg)
        if sample_xy_angstrom <= 0 or sample_z_angstrom <= 0 or grain_size_angstrom <= 0:
            raise ValueError("Sample dimensions and grain size must be positive")
        if not 0.0 <= empty_grain_fraction < 1.0:
            raise ValueError("empty_grain_fraction must be in [0, 1)")
        if zone_axis_max_index < 1 or zone_axis_max_deviation_deg < 0.0:
            raise ValueError("Zone-axis index must be positive and deviation must be nonnegative")

        rng = np.random.default_rng(int(seed))
        columnar = bool(getattr(self, "columnar_grains", False))
        radius = grain_size_angstrom / 2.0
        if columnar:  # Voronoi cells in the plane, each running through the thickness
            grain_count = max(1, int(round(sample_xy_angstrom**2 / (np.pi * radius**2))))
        else:  # 3D Voronoi cells
            grain_count = max(1, int(round(sample_xy_angstrom**2 * sample_z_angstrom / (4.0 / 3.0 * np.pi * radius**3))))
        sample_size = np.array([sample_xy_angstrom, sample_xy_angstrom, sample_z_angstrom])
        self._grain_centers = rng.random((grain_count, 3)) * sample_size
        if columnar:
            self._grain_centers[:, 2] = sample_z_angstrom / 2.0
        self._grain_dims = 2 if columnar else 3
        empty_count = int(grain_count * empty_grain_fraction)
        self._empty_grain_indices = set(int(index) for index in rng.choice(grain_count, empty_count, replace=False))
        zone_axes = [(n, m, ell) for n in range(zone_axis_max_index + 1) for m in range(n, zone_axis_max_index + 1) for ell in range(m, zone_axis_max_index + 1) if (n, m, ell) != (0, 0, 0) and np.gcd.reduce((n, m, ell)) == 1]
        self._grain_zone_axes = [zone_axes[int(rng.integers(len(zone_axes)))] for _index in range(grain_count)]
        self._grain_zone_offsets = []
        self._grain_rotations = []
        self._grain_angles = []
        for zone_axis in self._grain_zone_axes:
            zone_direction = np.asarray(zone_axis, dtype=float)
            zone_direction /= np.linalg.norm(zone_direction)
            while True:
                tilt_xy_deg = rng.normal(0.0, zone_axis_max_deviation_deg / 3.0, 2) if zone_axis_max_deviation_deg > 0.0 else np.zeros(2)
                if np.linalg.norm(tilt_xy_deg) <= zone_axis_max_deviation_deg:
                    break
            alignment, _error = Rotation.align_vectors([[0.0, 0.0, 1.0]], [zone_direction])
            tilt = Rotation.from_rotvec(np.radians([tilt_xy_deg[0], tilt_xy_deg[1], 0.0]))
            in_plane = Rotation.from_rotvec([0.0, 0.0, rng.uniform(0.0, 2.0 * np.pi)])
            rotation = in_plane * tilt * alignment
            self._grain_zone_offsets.append(float(np.linalg.norm(tilt_xy_deg)))
            self._grain_rotations.append(rotation.as_matrix())
            self._grain_angles.append(tuple(float(value) for value in rotation.as_euler("ZYX", degrees=True)))
        self._grain_tree = cKDTree(self._grain_centers[:, : self._grain_dims])
        self._region_parameters = [GrainParameters(index + 1, index not in self._empty_grain_indices, tuple(float(value) for value in self._grain_centers[index]), self._grain_zone_axes[index], self._grain_zone_offsets[index], self._grain_angles[index], {"Au": 1.0} if index not in self._empty_grain_indices else {}) for index in range(grain_count)]
        self._world_bounds_ang = {"x_min": 0.0, "x_max": sample_xy_angstrom, "y_min": 0.0, "y_max": sample_xy_angstrom, "z_min": 0.0, "z_max": sample_z_angstrom}
        self._all_sample_elements = ["Au"]
        self._particle_records_base = []
        self._particle_records_view = []
        self._last_rendered_atom_count = 0
        self._raw_potential_cache = None
        self._raw_potential_cache_key = None
        self._raw_potential_cache_atom_count = 0
        self._raw_potential_cache_hits = 0
        self._sample_metadata = {"sample_type": "atomistic_polycrystalline_gold_slab", "volume_size_xy_nm": float(self.volume_size_xy_nm), "volume_thickness_nm": float(self.volume_thickness_nm), "grain_size_angstrom": grain_size_angstrom, "columnar_grains": columnar, "lattice_constant_angstrom": float(self.lattice_constant_angstrom), "grain_count": grain_count, "occupied_grain_count": grain_count - empty_count, "empty_grain_count": empty_count, "zone_axis_families": [list(axis) for axis in zone_axes], "zone_axis_max_deviation_deg": zone_axis_max_deviation_deg, "corrector_backend": "DigitalTwinCorrector", "probe_backend": "pyTEMlib.probe_tools.get_probe", "acceleration_voltage_ev": float(self.acceleration_voltage_ev), "convergence_angle_mrad": float(self.convergence_angle_mrad)}

    def _corrector_coefficients(self) -> dict:
        corrector = self._detector_proxies.get("corrector")
        if corrector is None:
            raise RuntimeError("PolycrystallineGoldDigitalTwin requires the corrector digital twin")
        info = json.loads(corrector.get_info()).get("result", {})
        if not info.get("simulation") or info.get("model") != "DigitalTwinCorrector":
            raise RuntimeError("PolycrystallineGoldDigitalTwin requires DigitalTwinCorrector")
        coefficients = json.loads(corrector.get_aberrations_coeff_sim())
        if not coefficients:
            raise RuntimeError("DigitalTwinCorrector returned no aberrations")
        return coefficients

    def _set_defocus(self, defocus) -> None:
        coefficients = self._corrector_coefficients()
        coefficients["C1"] = [float(defocus)]
        self._detector_proxies["corrector"].set_aberrations_coeff_sim(json.dumps(coefficients))
        self._defocus = float(defocus)

    def _get_defocus(self) -> float:
        coefficients = self._corrector_coefficients()
        return float(coefficients.get("C1", [self._defocus])[0])

    def _raw_sample_potential(self, imsize: int) -> np.ndarray:
        self._sync_stage_from_proxy()
        self._imsize = int(imsize)
        fov_angstrom = float(self._fov) * 1e10
        pixel_size_angstrom = fov_angstrom / imsize
        edge_crop = max(12, int(round(0.06 * imsize)))
        padded_size = imsize + 2 * edge_crop
        padded_fov_angstrom = pixel_size_angstrom * padded_size
        # Only x and y change the projected film; z moves the focus (see _focus_error_m) and tilt is ignored.
        cache_key = (int(imsize), round(fov_angstrom, 9), tuple(np.round(self._stage_position[:2], 12)))
        if cache_key == self._raw_potential_cache_key:
            self._raw_potential_cache_hits += 1
            self._last_rendered_atom_count = self._raw_potential_cache_atom_count
            return self._raw_potential_cache
        sample_xy_angstrom = float(self.volume_size_xy_nm) * 10.0
        sample_z_angstrom = float(self.volume_thickness_nm) * 10.0
        center_x = sample_xy_angstrom / 2.0 + self._stage_position[0] * 1e10
        center_y = sample_xy_angstrom / 2.0 + self._stage_position[1] * 1e10
        x_min = center_x - padded_fov_angstrom / 2.0
        x_max = center_x + padded_fov_angstrom / 2.0
        y_min = center_y - padded_fov_angstrom / 2.0
        y_max = center_y + padded_fov_angstrom / 2.0

        atom_positions = self._atoms_in_box(x_min, x_max, y_min, y_max, sample_z_angstrom)
        self._last_rendered_atom_count = len(atom_positions)
        # Each atom is a Gaussian of 1 px sigma, splatted bilinearly and then blurred:
        # the same picture as stamping a sub-pixel Gaussian per atom, far faster.
        potential = np.zeros((padded_size, padded_size), dtype=np.float64)
        pixel_coordinates = (atom_positions[:, :2] - np.array([x_min, y_min])) / pixel_size_angstrom  # pixel i sits at x_min + i * pixel, as before
        base = np.floor(pixel_coordinates).astype(int)
        fraction = pixel_coordinates - base
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            weight = (fraction[:, 0] if dx else 1.0 - fraction[:, 0]) * (fraction[:, 1] if dy else 1.0 - fraction[:, 1])
            ix, iy = base[:, 0] + dx, base[:, 1] + dy
            keep = (ix >= 0) & (ix < padded_size) & (iy >= 0) & (iy < padded_size)
            np.add.at(potential, (ix[keep], iy[keep]), weight[keep])
        potential = gaussian_filter(potential, sigma=1.0, mode="constant").astype(np.float32)
        if potential.max() > 0:
            potential /= potential.max()
        self._raw_potential_cache = potential
        self._raw_potential_cache_key = cache_key
        self._raw_potential_cache_atom_count = self._last_rendered_atom_count
        return potential

    def _atoms_in_box(self, x_min: float, x_max: float, y_min: float, y_max: float, z_max: float) -> np.ndarray:
        """Atom positions (Angstrom) in the box, each grain filling its own Voronoi cell."""
        dims = getattr(self, "_grain_dims", 3)
        lattice = float(self.lattice_constant_angstrom)
        step = max(1.0, min(float(self.grain_size_angstrom) / 4.0, (x_max - x_min) / 12.0))
        axes = [np.arange(x_min, x_max + step, step), np.arange(y_min, y_max + step, step)]
        if dims == 3:
            axes.append(np.arange(0.0, z_max + step, step))
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dims)
        _distances, owners = self._grain_tree.query(grid, k=min(2, len(self._grain_centers)))
        owners = np.asarray(owners).reshape(len(grid), -1)
        all_positions = []
        for grain_index in np.unique(owners):
            grain_index = int(grain_index)
            if grain_index in self._empty_grain_indices:
                continue
            center = self._grain_centers[grain_index]
            near = grid[(owners == grain_index).any(axis=1)]
            reach = float(np.max(np.linalg.norm(near - center[:dims], axis=1))) + 2.0 * step
            if dims == 2:
                reach = float(np.hypot(reach, z_max / 2.0))
            positions = _fcc_ball(lattice, reach) @ self._grain_rotations[grain_index].T + center
            inside = (positions[:, 0] >= x_min) & (positions[:, 0] < x_max) & (positions[:, 1] >= y_min) & (positions[:, 1] < y_max) & (positions[:, 2] >= 0.0) & (positions[:, 2] < z_max)
            positions = positions[inside]
            if len(positions):
                positions = positions[self._grain_tree.query(positions[:, :dims])[1] == grain_index]
                all_positions.append(positions)
        return np.vstack(all_positions) if all_positions else np.empty((0, 3))

    def _probe(self, aberrations: dict, size: int) -> np.ndarray:
        """Probe intensity averaged over the focal spread, then blurred by the source size."""
        energy = float(self.acceleration_voltage_ev)
        focal_rms_nm = float(self.chromatic_aberration_mm) * 1e6 * (float(self.energy_spread_ev) / 2.3548) / energy
        nodes, weights = np.polynomial.hermite.hermgauss(7) if focal_rms_nm > 0 else (np.zeros(1), np.full(1, np.sqrt(np.pi)))
        base_c10 = float(aberrations.get("C10", 0.0))
        probe = np.zeros((size, size))
        for node, weight in zip(nodes, weights):
            aberrations["C10"] = base_c10 + np.sqrt(2.0) * focal_rms_nm * node
            probe += weight / np.sqrt(np.pi) * probe_tools.get_probe(aberrations, size, size, verbose=False)[0]
        aberrations["C10"] = base_c10
        pixel_angstrom = float(aberrations["FOV"]) * 10.0 / size
        sigma_px = float(self.source_size_angstrom) / 2.3548 / pixel_angstrom
        if sigma_px > 0:
            probe = gaussian_filter(probe, sigma=sigma_px, mode="wrap")
        return probe

    def _render_stem_image(self, imsize: int, dwell_time: float) -> np.ndarray:
        potential = self._raw_sample_potential(imsize)
        self._imsize = int(imsize)
        fov_angstrom = float(self._fov) * 1e10
        pixel_size_angstrom = fov_angstrom / imsize
        edge_crop = max(12, int(round(0.06 * imsize)))
        padded_size = imsize + 2 * edge_crop
        padded_fov_angstrom = pixel_size_angstrom * padded_size
        coefficients = self._corrector_coefficients()
        coefficients["C1"] = [self._focus_error_m(coefficients)]
        aberrations = probe_tools.get_target_aberrations("Spectra300", int(self.acceleration_voltage_ev))
        aberrations.update(ceos_to_pytemlib(coefficients))  # CEOS (Haider) -> pyTEMlib (Krivanek) notation
        aberrations["acceleration_voltage"] = float(self.acceleration_voltage_ev)
        aberrations["FOV"] = padded_fov_angstrom / 10.0
        aberrations["convergence_angle"] = float(self.convergence_angle_mrad)
        aberrations["wavelength"] = image_tools.get_wavelength(aberrations["acceleration_voltage"])
        probe = self._probe(aberrations, padded_size)
        image = np.fft.ifft2(np.fft.fft2(potential) * np.fft.fft2(np.fft.ifftshift(probe)))
        image = np.absolute(image)[edge_crop:-edge_crop, edge_crop:-edge_crop]

        scan_time = dwell_time * imsize * imsize
        counts = scan_time * (float(self.beam_current_pa) * 1e-12) / 1.602e-19 * float(self.haadf_collection_fraction)
        pose_seed = abs(hash((int(self.sample_seed), int(imsize), round(fov_angstrom, 6), tuple(np.round(self._stage_position, 12))))) % (2**32)
        rng = np.random.default_rng(self._noise_seed(pose_seed))
        image -= image.min()
        image /= image.sum() if image.sum() > 0 else 1.0
        noisy = rng.poisson(image * counts).astype(np.float32)
        noisy -= noisy.min()
        noisy /= noisy.max() if noisy.max() > 0 else 1.0
        noise = rng.normal(0.0, 0.1, noisy.shape)
        noise_fft = np.fft.fft2(noise)
        frequencies = np.fft.fftfreq(imsize)
        width = float(self.blur_noise_frequency)
        frequency_filter = np.outer(np.exp(-np.square(frequencies) / (2.0 * width**2)), np.exp(-np.square(frequencies) / (2.0 * width**2)))
        blur_noise = np.fft.ifft2(noise_fft * frequency_filter).real
        blur_noise -= blur_noise.min()
        blur_noise /= blur_noise.max() if blur_noise.max() > 0 else 1.0
        level = float(self.blur_noise_level)
        return np.asarray((noisy + blur_noise * level) / (1.0 + level), dtype=np.float32)  # stays within [0, 1]

    def _focus_error_m(self, coefficients: dict) -> float:
        """Defocus the probe sees at the film: the corrector's C1 less the stage's height above focus."""
        c1 = float(np.atleast_1d(coefficients.get("C1", [0.0]))[0])
        return c1 - (float(self._stage_position[2]) - float(self.focus_height_m))

    def _dose_metadata(self, dwell_time: float) -> dict:
        """The settings behind an image's shot and background noise, saved with every acquisition."""
        collected = dwell_time * float(self.beam_current_pa) * 1e-12 / 1.602e-19 * float(self.haadf_collection_fraction)
        return {
            "beam_current_pa": float(self.beam_current_pa),
            "haadf_collection_fraction": float(self.haadf_collection_fraction),
            "mean_collected_electrons_per_pixel": collected,
            "blur_noise_level": float(self.blur_noise_level),
            "blur_noise_frequency": float(self.blur_noise_frequency),
        }

    def _acquire_scanned_image(self, imsize: int, dwell_time: float, detector_list: list[str] = ["haadf"], scan_region: list[float] = [0.0, 0.0, 1.0, 1.0], output_format: str = ".h5") -> str:
        detector_list = [detector.upper() for detector in detector_list]
        started_at = utc_now()
        images = [self._render_stem_image(int(imsize), float(dwell_time)) for _detector in detector_list]
        metadata = {**self._sample_metadata, "last_rendered_atom_count": self._last_rendered_atom_count, "raw_potential_cache_hits": self._raw_potential_cache_hits, "defocus_m": self._get_defocus(), "corrector_aberrations": self._corrector_coefficients()}
        metadata.update(self._dose_metadata(float(dwell_time)))
        metadata["focus_error_m"] = self._focus_error_m(self._corrector_coefficients())  # C1 less stage height above focus
        scan = scan_attrs(int(imsize), float(dwell_time), started_at, pixel_size_m=float(self._fov) / int(imsize))
        attrs = [{**metadata, **scan} for _image in images]
        return save_acquisition(self, self._detector_proxies.get("data"), "stem_image", detector_list, images, dataset_attrs=attrs, file_attrs=metadata, output_format=output_format)

    @command(dtype_out=str)
    def get_volume_metadata(self) -> str:
        metadata = {**self._sample_metadata, "last_rendered_atom_count": self._last_rendered_atom_count, "raw_potential_cache_hits": self._raw_potential_cache_hits, "defocus_m": self._get_defocus(), "corrector_aberrations": self._corrector_coefficients()}
        return json.dumps(metadata)

    @command(dtype_out=str)
    def get_region_parameters(self) -> str:
        return json.dumps([asdict(parameter) for parameter in self._region_parameters])


if __name__ == "__main__":
    PolycrystallineGoldDigitalTwin.run_server()
