# Digital twins

`DigitalTwin` (`asyncroscopy/instruments/electron_microscope/digital_twin.py`) is a simulated `ElectronMicroscope`.
It provides realistic-enough image and spectrum behavior for development, testing, and demos without requiring AutoScript or hardware.

## How it works

1. On startup, the twin generates a **persistent synthetic sample** (deterministic from seed).
2. The stage pose `[x, y, z, alpha, beta]` sets the current view into that sample. x, y and z are in meters. alpha and beta are in degrees.
3. `acquire_scanned_image(["haadf"])` calls `_acquire_scanned_image()`. That helper renders the current pose and field of view, writes an HDF5 file with metadata, and returns the Tiled key if a DATA device is configured.
4. `acquire_spectrum("eds")` calls `_acquire_spectrum()`. That helper estimates the composition at the beam position and saves an HDF5 spectrum.

This means moving the stage navigates the sample, and revisiting the same pose can reproduce the same view when stage noise is disabled.

## Available features

- Persistent sample per device session
- Deterministic sample generation via seed
- Stage-coupled navigation in **XY + Z + alpha/beta tilt**
- Beam-position-dependent spectrum simulation
- Acquisitions saved to files with the same HDF5 writer as the hardware path
- Configurable stage move noise
- Viewport metadata reporting
- Manual sample regeneration with a new seed

## Twins that extend it

Each twin is a subclass of `DigitalTwin` with its own config:

| Class | Config | Simulates |
|---|---|---|
| `DigitalTwin` | `configs/DigitalTwin.yaml` | Particles for HAADF and EDS |
| `DigitalTwinParticles` | `configs/digital_twin_particles.yaml` | Voxel-backed oriented particles for HAADF and EDS |
| `DigitalTwinDiffraction` | `configs/diffraction.yaml` | Parked-beam nanoparticle diffraction |
| `DigitalTwinTilt` | `configs/digital_twin_tilt.yaml` | Silicon FIB-lamella tilt and diffraction |
| `PolycrystallineGoldDigitalTwin` | `configs/polycrystalline_gold.yaml` | Atomistic FCC gold grains through a twin corrector probe |

### What each twin's images respond to

The twins differ in which controls change the image. A focus or correction score can only improve on a twin whose images follow that control.

| Class | Images respond to | Images ignore |
|---|---|---|
| `DigitalTwin` | stage x/y, alpha/beta tilt, field of view | defocus, stage z, corrector (fixed Spectra300 target probe) |
| `DigitalTwinParticles` | stage x/y, alpha/beta tilt, field of view | defocus, corrector (fixed Spectra300 target probe) |
| `DigitalTwinDiffraction` | stage x/y, field of view, beam position | defocus, corrector |
| `DigitalTwinTilt` | stage x/y/z, alpha/beta tilt, defocus, field of view | corrector |
| `PolycrystallineGoldDigitalTwin` | stage x/y, stage z, field of view, corrector aberrations (`set_defocus` sets C1) | alpha/beta tilt |

Each class states this in its `SIMULATION_NOTES`. You can see it in three places:

- `get_parameters` returns it under `simulation`, with the twin class and sample seed.
- Every HDF5 file a twin saves has it as the `simulation` file attribute. TIFF output does not have it.
- When the MCP server starts, it prints one `SIMULATED INSTRUMENT:` line per twin. It also sends the same text as the MCP server instructions to every agent that connects. On real hardware it prints nothing.

A new twin class must state its own `SIMULATION_NOTES`. Without them it reports "not audited".

### Gold twin dose and noise

The gold twin's shot noise comes from `beam_current_pa` and `haadf_collection_fraction`, the part of the beam the HAADF detector collects. The mean count per pixel is dwell time × beam current / e × fraction. At the defaults (100 pA, 0.1, 1 µs) that is about 62 electrons. Before 2026-11-28 a hidden `/100` in the code gave about 6.

`blur_noise_level` (default 0.05) and `blur_noise_frequency` (default 0.02 cycles per pixel) add a slowly varying background. Its features are about 50 px across. Before, a filter width of 0.5 made this near-white noise at weight 0.5. The image now stays within 0 to 1. Every saved acquisition records these settings and `mean_collected_electrons_per_pixel`.

### Gold twin sample and probe

`grain_size_angstrom` is the mean grain diameter (default 50 Å). With `columnar_grains` on (the default), each grain runs through the whole thickness, as in an evaporated film. Every projected column then has one orientation, and the lattice shows in each grain. With it off, grains are 3D cells that stack in projection, which blurs the lattice into patches. Before 2026-11-28 the grain count mixed an area with a sphere volume, so the real grain spacing was about 35 Å rather than the 10 Å set, and it changed with the thickness.

The probe has finite coherence:

- `source_size_angstrom` (0.5 Å FWHM) blurs the probe intensity.
- `energy_spread_ev` (0.3 eV FWHM) and `chromatic_aberration_mm` (1.6 mm) set a focal spread. The probe is averaged over that spread at 7 focus values.

Atoms are now splatted onto the grid and blurred, instead of being stamped one at a time. On the configured sample a first frame takes about 5 s (it was 35 s), and later frames at the same view take about 1 s.

### Gold twin focus and stage z

The probe's focus at the film is the corrector's C1 less the stage's height above `focus_height_m` (default 0). Raising the stage by 10 nm has the same effect as 10 nm less C1, as in `DigitalTwinTilt`. Every acquisition records this as `focus_error_m`. A z move reuses the projected film, so each image in a z climb costs only the probe and the noise. In a test, the stage-Z climb started 8 nm from focus and found it in 10 images, scored by `edge_sharpness`. The depth of focus is a few nm, so use a `step_m` of a few nm, not the 0.1 µm default.

### Scoring focus

`fft_resolution` (ANALYSIS `resolution`) is a resolution measure. It reports the finest spacing whose spots rise above the noise. A defocused probe blurs the image by a disc about Δf × α across, and a disc's transfer never reaches zero, so faint lattice spots survive large defocus. On the gold twin it stops changing past about 5 nm. `edge_sharpness` keeps falling until only shot noise is left, so the stage-Z and aberration climbs now use it by default. They read it from the ANALYSIS `image_scores` command, which takes a data key, so it works over MCP. `fft_sharpness` is still offered.

`DigitalTwinDiffraction` keeps the HAADF overview, fixes the field of view at 500 nm, and saves a diffraction pattern at the beam position with `acquire_camera_image()`. If the beam is not on a nanoparticle, it waits 3 seconds and saves detector noise. It uses `abTEM` with a small Au FCC unit cell, and `ase` for the structure.

The diffraction and tilt twins need the optional simulation packages:

```bash
uv sync --extra diffraction
```

## Corrector twin

`DigitalTwinCorrector` (`hardware/corrector_digital_twin.py`) stands in for a CEOS corrector. It starts at pyTEMlib's Spectra300 target aberrations, written in CEOS notation. Converted with `ceos_to_pytemlib`, they give pyTEMlib's target probe exactly. Before 2026-11-28 the pyTEMlib numbers were stored under CEOS names, so B2, S3, B4 and D4 came out wrong after conversion. It is meant for testing code, not for simulating corrector physics. Corrections are exact and the readout has no noise unless you set `measurement_noise_fraction`. What it does copy is the shape of the real CEOS replies, so code that works on the twin also works on the hardware:

- `acquire_tableau` accepts only `Fast`, `Standard` or `Enhanced` (case-sensitive) and an angle above 0 mrad. The CEOS defaults are 9, 18 and 34 mrad.
- Each tableau type reports only the aberrations it fits. `Fast` gives C1, A1, A2 and B2. `Standard` adds C3, A3, S3 and A4. `Enhanced` adds D4 and B4. WD is included in all three.
- Every aberration is sent as an `[x, y]` pair. For the scalar aberrations C1 and C3, `y` is 0.
- `correct_aberration` removes the value you send. For C1 and C3 it accepts one value, or a pair whose y value is 0. A successful correction returns a `null` result, the same as the real server.

`get_aberrations_coeff_sim` and `set_aberrations_coeff_sim` read and write the simulated state directly. They keep one value for C1 and C3.

## Key properties

- `sample_seed`: controls deterministic sample generation
- `sample_particle_count`: controls synthetic particle count
- `sample_extent_scale`: controls sample XY size relative to FoV
- `stage_move_noise_std`: adds Gaussian perturbation to stage moves
- `frame_noise`: off by default, so the same pose always gives the same image. Turn it on to give each frame new shot noise, as a real detector does. The particle twin always draws new noise and ignores this setting.

Set them under `instrument.properties` in the config.

## Key commands

- `move_stage([x, y, z, alpha, beta])`
- `get_stage()`
- `set_fov(fov)`
- `set_defocus(defocus)` and `get_defocus()`
- `acquire_scanned_image(["haadf"])`
- `place_beam([x, y])`
- `acquire_spectrum("eds")`
- `get_viewport_metadata()`
- `get_ground_truth()`: the true particles in the current view, in image pixels (row, column, radius, type). Use it to grade an agent's results. The MCP configs block it, so the agent never sees the answer. Only the base twin has it; the particle and gold twins refuse it.

Every image the twins save carries `pixel_size_m`, `dwell_time_s`, `frame_time_s`, `imsize_px` and `acquisition_start_utc`, under the same names as images from the real microscope.

Note: the code no longer has `sample_extent_scale` or a sample regeneration command. `DigitalTwin` now sets the sample size with `sample_size_xy` and `sample_size_z`, in meters.
