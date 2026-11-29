# Spectra 300 (real instrument)

Notes for agents on the real Spectra 300, named by mcp.instrument_notes in configs/mcp.yaml and configs/mcp_operator.yaml (configs/mcp_spectra300_live.yaml extends mcp.yaml). Each line comes from the device code the microscope runs (initial-testing edf0d7e) or from AutoScript 1.17. The devices found at run time are in the tool list. Edit this file when the instrument teaches something new.

## Devices

- AutoScriptMicroscope: the microscope through AutoScript. It acquires scanned images, camera images and EDS spectra, moves the stage, and sets defocus, field of view, beam shift and beam tilt.
- SCAN, CAMERA, EDS: settings only. The microscope reads them when it acquires: SCAN dwell_time, imsize and scan_region; CAMERA exposure_time and imsize; EDS exposure_time.
- EELS: the Gatan EELS spectrometer. initialize_eels puts the filter in spectroscopy mode; acquire_eels_spectrum then takes exposure_time x number_of_frames.
- CORRECTOR: the CEOS aberration corrector (get_info, measure_c1a1, acquire_tableau, correct_aberration). Its commands that act wait for a person's approval.

## Focus and astigmatism

- auto_focus runs AutoScript OptiSTEM C1A1 in STEM mode: it corrects defocus C1 and two-fold astigmatism A1. Outside STEM mode it fails on this server.
- The corrector's measure_c1a1 asks the CEOS server to measure C1 and A1; it waits for a person's approval.

## Exposure and counts

- EDS spectrum counts grow with the EDS exposure_time, which is live time (set_exposure_time on the EDS device, 1e-6 to 100 s).
- A scanned image takes at least imsize x imsize x dwell_time. Image sizes are the AutoScript presets 128, 256, 512, 1024, 2048, 4096.
- One device command may take at most the bridge's command_timeout_s (endpoint_info). The bridge refuses a scanned image, a camera image, an EDS spectrum or an EELS spectrum whose estimated time is over its limit, a share of command_timeout_s (or limit_s when the stack sets one); lower imsize, dwell_time or the exposure first. It refuses a 4D data set (acquire_scanned_data_advanced) until a camera frame time is configured.

## Limits

- move_stage takes alpha -35 to 35 and beta -20 to 20 degrees: the bridge applies the stage device's tilt attribute limits, because the position move_stage writes has none. These are the device code's limits, not the holder's. x, y and z have no limit in the server.
- move_stage takes numbers only: to keep a tilt, send the current tilt from get_stage. Without a double-tilt holder it does not use beta.
- set_screen_current and calibrate_screen_current wait for a person's approval: they move the monochromator focus.
- The field of view limit 1e-9 to 1e-4 m is the bridge's (configs/preconditions/spectra300.yaml), not the instrument's.

## Conventions

- A stage position is [x, y, z, alpha, beta] in metres and degrees.
- A scan region is [left, top, width, height], relative, 0 to 1.
- Data are keys in Tiled; look at them with view_data.
