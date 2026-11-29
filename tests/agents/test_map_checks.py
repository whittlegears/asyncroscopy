"""Tests for the map workflows' checks: no signal, the beam path, blanking, and saving the map. Fake instrument only."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from asyncroscopy.data import views
from asyncroscopy.instruments.scanning_beam_profile import ScanningBeamProfile
from asyncroscopy.routines.beam import beam_path_open, beam_path_shut
from asyncroscopy.workflows.blocks import BlockContext, BlockFailed
from asyncroscopy.workflows.runner import run_workflow
from asyncroscopy.workflows.shipped_blocks import NO_SIGNAL_NOTE, NOTED_TILES, STD_IN_TEXT, _check_signal

from test_survey_workflows import survey_twin
from test_workflows import FakeServer, run

RNG = np.random.default_rng(5)
DARK = RNG.normal(423.0, 4.14, (64, 64)).round()  # like the closed-valve HAADF frames of 2026-11-28 (docs/measurements)
LIT = RNG.gamma(1.5, 4000.0, (64, 64)).round()  # a std of about 4900, like the lit tile of that day
# get_parameters of the old AutoScript server (auto_script.py at upstream 06937bd): no screen reading.
OLD_SERVER = {"system": "Spectra 300", "vacuum": "Ready", "column_valves": "Opened", "is_accelerator_on": True,
              "acceleration_voltage": 300000.0, "optical_mode": "Stem", "beam_stopper": "Retracted", "beam_blanker": False,
              "is_eftem_on": False}
OPEN = {**OLD_SERVER, "screen": "Retracted"}
CLOSED = {**OPEN, "column_valves": "Closed"}
PER_DETECTOR = {"haadf": 4.2}


def image_text(pixels: np.ndarray) -> str:
    """view_data's text for one image, with the statistics line the data views write."""
    return f"img / image/HAADF: image, shape [64, 64], uint16\nstatistics of the pixels read: {views._stats(pixels)}"


def viewer(images: dict):
    """A fake view_data. ``images`` maps a stored detector name to a function giving its pixels now."""
    def view(args):
        dataset = args.get("dataset")
        if dataset == "image":
            return "img contains:\n" + "\n".join(f"image/{name}: (64, 64) uint16" for name in images) + "\n" + image_text(LIT)
        name = str(dataset).removeprefix("image/")
        if name not in images:
            return f"Error: {args['key']!r} has no dataset {dataset!r}"
        return image_text(images[name]())
    return view


def dark_twin(dark_from: int, readings: dict | None = None):
    """survey_twin whose images are dark from image ``dark_from`` on, stored as image/HAADF (in capitals).
    ``readings``: what get_parameters reports; None: there is no get_parameters."""
    instrument, analysis, state, checks = survey_twin()
    instrument.tools["view_data"] = viewer({"HAADF": lambda: DARK if state["taken"] > dark_from else LIT})
    if readings is not None:
        instrument.tools["Twin_get_parameters"] = lambda a: readings
    state["fov"] = 3.0e-7
    return instrument, analysis, state


def test_the_std_is_read_from_what_the_data_views_write():
    for pixels in (DARK, LIT, np.full((8, 8), 123456.0)):
        assert float(STD_IN_TEXT.search(image_text(pixels)).group(1)) == pytest.approx(pixels.std(), rel=1e-3, abs=1e-9)


def test_each_beam_path_reading_given_is_judged_and_open_needs_them_all():
    assert beam_path_shut(OLD_SERVER) is None and not beam_path_open(OLD_SERVER)  # it reports no screen
    assert beam_path_open(OPEN) and beam_path_shut({}) is None
    for changed, said in (({"column_valves": "NotAllowed"}, "column valves are NotAllowed"), ({"screen": "Inserted"}, "screen is Inserted"),
                          ({"beam_stopper": "Inserted"}, "beam stopper is Inserted"), ({"is_accelerator_on": False}, "accelerator is off")):
        assert said in beam_path_shut({**OLD_SERVER, **changed})


def test_a_dark_tile_stops_the_map_when_the_column_valves_are_closed_or_not_allowed(tmp_path):
    for valves in ("Closed", "NotAllowed"):
        instrument, analysis, state = dark_twin(2, {**OLD_SERVER, "column_valves": valves})  # two lit tiles, then the valves close
        record = run(run_workflow("map_4x4", {"dark_std": PER_DETECTOR}, instrument=instrument, analysis=analysis, state_dir=tmp_path / valves))
        assert record["state"] == "failed" and "no signal at tile 2" in record["error"], record
        assert f"column valves are {valves}" in record["error"]
        assert state["taken"] == 3 and state["blanked"] and state["shift"] == [0.0, 0.0] and "assemble_map" not in analysis.names()


def test_a_dark_tile_over_an_open_beam_path_is_noted_and_the_map_goes_on(tmp_path):
    instrument, analysis, state = dark_twin(2, OPEN)
    record = run(run_workflow("map_4x4", {"dark_std": PER_DETECTOR}, instrument=instrument, analysis=analysis, state_dir=tmp_path))
    assert record["state"] == "done", record
    signal = record["outputs"]["tile"]["signal"]
    assert signal["dark_std"] == PER_DETECTOR and signal["dataset"] == {"haadf": "image/HAADF"} and signal["no_signal"] == 14
    assert [n["tile"] for n in signal["no_signal_tiles"]] == list(range(2, 2 + NOTED_TILES)) and signal["no_signal_tiles"][0]["note"] == NO_SIGNAL_NOTE
    assert instrument.names().count("Twin_get_parameters") == 1  # once for the run of dark tiles


def test_on_the_old_server_with_no_screen_reading_three_dark_images_in_a_row_stop_the_map(tmp_path, monkeypatch):
    monkeypatch.setenv("ASYNCROSCOPY_DARK_STD", '{"HAADF": 4.2}')  # the stack's setting, its detector named in capitals
    instrument, analysis, state = dark_twin(1, OLD_SERVER)  # one lit tile, then dark, the screen perhaps in
    record = run(run_workflow("map_4x4", {}, instrument=instrument, analysis=analysis, state_dir=tmp_path / "a"))
    assert record["state"] == "failed" and "no signal at tile 3" in record["error"] and "last 3 images" in record["error"], record
    assert state["taken"] == 4 and instrument.names().count("Twin_get_parameters") == 1
    instrument, analysis, state = dark_twin(0)  # no get_parameters at all
    record = run(run_workflow("map_4x4", {"dark_in_a_row": 5}, instrument=instrument, analysis=analysis, state_dir=tmp_path / "b"))
    assert record["state"] == "failed" and "no signal at tile 4" in record["error"] and state["taken"] == 5, record
    # A run turns the check off with null whatever the stack's setting.
    instrument, analysis, state = dark_twin(0)
    record = run(run_workflow("map_4x4", {"dark_std": None}, instrument=instrument, analysis=analysis, state_dir=tmp_path / "c"))
    assert record["state"] == "done" and "view_data" not in instrument.names(), record


def test_an_image_is_dark_only_when_every_checked_detector_is():
    state = {"bf": LIT}
    instrument = FakeServer({"Twin_acquire_scanned_image": lambda a: "k", "Twin_get_parameters": lambda a: CLOSED,
                             "view_data": viewer({"HAADF": lambda: DARK, "BF": lambda: state["bf"]})})
    args = {"dark_std": {"haadf": 4.2, "bf": 4.2}, "detectors": ["haadf", "bf"], "dark_in_a_row": 3}
    signal: dict = {}
    asyncio.run(_check_signal(BlockContext(instrument), args, "k", 0, signal))  # HAADF dark, BF lit: signal
    assert signal["in_a_row"] == 0 and signal["dataset"] == {"haadf": "image/HAADF", "bf": "image/BF"}
    state["bf"] = DARK
    with pytest.raises(BlockFailed, match="no signal at tile 1"):
        asyncio.run(_check_signal(BlockContext(instrument), args, "k", 1, signal))


def test_a_dark_stage_map_stops_with_the_beam_blanked_before_every_stage_move(tmp_path):
    instrument, analysis, state = dark_twin(1, CLOSED)
    inputs = {"size_m": 5.0e-7, "fov_m": 3.0e-7, "move_by": "stage", "dark_std": PER_DETECTOR, "blank_between_images": False}
    record = run(run_workflow("map_grid", inputs, instrument=instrument, analysis=analysis, state_dir=tmp_path))
    assert record["state"] == "failed" and "no signal at tile 1" in record["error"] and "column valves are Closed" in record["error"], record
    assert state["blanked"] and state["stage"][:2] == [1e-6, 2e-6] and state["taken"] == 2 and all(state["beam_on_at_acquire"])
    names = instrument.names()
    assert all(names[i - 1] == "Twin_blank_beam" for i, name in enumerate(names) if name == "Twin_move_stage")


def test_a_blank_that_fails_before_a_stage_move_stops_the_move(tmp_path):
    instrument, analysis, state, checks = survey_twin()
    blank = instrument.tools["Twin_blank_beam"]
    instrument.tools["Twin_blank_beam"] = lambda a: "Error: the blanker did not answer" if state["taken"] == 1 else blank(a)
    inputs = {"size_m": 5.0e-7, "fov_m": 3.0e-7, "move_by": "stage", "blank_between_images": False}
    record = run(run_workflow("map_grid", inputs, instrument=instrument, analysis=analysis, state_dir=tmp_path))
    assert record["state"] == "failed" and "blanker did not answer" in record["error"] and state["taken"] == 1, record
    tile_moves = [args["position"][:2] for name, args in instrument.log if name == "Twin_move_stage"]
    assert len(tile_moves) == 2 and tile_moves[1] == [1e-6, 2e-6]  # the first tile, then back home: never the second tile


def test_with_blank_between_images_off_the_beam_is_blanked_when_the_tiles_end_fail_or_stop(tmp_path):
    instrument, analysis, state, checks = survey_twin()
    state["fov"] = 3.0e-7
    record = run(run_workflow("map_4x4", {"blank_between_images": False}, instrument=instrument, analysis=analysis, state_dir=tmp_path / "a"))
    assert record["state"] == "done" and all(state["beam_on_at_acquire"]) and len(state["beam_on_at_acquire"]) == 16, record
    names = instrument.names()
    # Blanked once as the tiles end, before stitching, and once by the run's cleanup.
    assert names.count("Twin_blank_beam") == 2 and names[names.index("Twin_blank_beam") - 1] == "Twin_acquire_scanned_image"
    instrument, analysis, state, checks = survey_twin()
    state["fov"] = 3.0e-7
    run(run_workflow("map_4x4", {}, instrument=instrument, analysis=analysis, state_dir=tmp_path / "on"))
    assert instrument.names().count("Twin_blank_beam") == 17  # after each tile, and the cleanup
    # A failed acquisition and a stop for no signal both blank the beam before the image shift is put back.
    instrument, analysis, state, checks = survey_twin()
    take = instrument.tools["Twin_acquire_scanned_image"]
    instrument.tools["Twin_acquire_scanned_image"] = lambda a: "Error: the scan failed" if state["taken"] == 4 else take(a)
    state["fov"] = 3.0e-7
    record = run(run_workflow("map_4x4", {"blank_between_images": False}, instrument=instrument, analysis=analysis, state_dir=tmp_path / "b"))
    assert record["state"] == "failed" and state["blanked"] and blanked_before_shift_back(instrument.names(), "Twin_acquire_scanned_image")
    instrument, analysis, state = dark_twin(2, CLOSED)
    inputs = {"blank_between_images": False, "dark_std": PER_DETECTOR}
    record = run(run_workflow("map_4x4", inputs, instrument=instrument, analysis=analysis, state_dir=tmp_path / "c"))
    assert record["state"] == "failed" and state["blanked"] and blanked_before_shift_back(instrument.names(), "Twin_get_parameters")


def blanked_before_shift_back(names: list[str], last_call: str) -> bool:
    """Whether, after the last ``last_call``, the beam was blanked before the image shift was put back."""
    after = names[len(names) - names[::-1].index(last_call):]
    return "Twin_blank_beam" in after and after.index("Twin_blank_beam") < after.index("Twin_set_image_shift")


def test_a_map_stopped_while_it_is_saved_ends_done_with_a_note(tmp_path):
    instrument, analysis, state, checks = survey_twin()
    block = analysis.tools["read_map_block"]

    def stop_then_read(args):
        (tmp_path / "runs" / "r1.stop").write_text("now", encoding="utf-8")  # the operator stops the run during the save
        return block(args)

    analysis.tools["read_map_block"] = stop_then_read
    state["fov"] = 3.0e-7
    record = run(run_workflow("map_4x4", {}, instrument=instrument, analysis=analysis, state_dir=tmp_path, run_id="r1"))
    assert record["state"] == "done" and "was not saved as a file: the run was stopped" in record["outputs"]["save"]["note"], record


def test_when_home_fails_the_record_says_the_map_file_was_not_written(tmp_path):
    instrument, analysis, state, checks = survey_twin()
    set_fov = instrument.tools["Twin_set_fov"]
    instrument.tools["Twin_set_fov"] = lambda a: "Error: the lens did not answer" if "assemble_map" in analysis.names() else set_fov(a)
    state["fov"] = 3.0e-7
    record = run(run_workflow("map_4x4", {}, instrument=instrument, analysis=analysis, state_dir=tmp_path))
    assert record["state"] == "failed" and "The stitched map is in Tiled; its file was not written." in record["error"], record
    assert "save" not in record["outputs"] and record.get("files") is None


# The real data views over a node shaped as data_writer writes it: the signal check read through views.view.
class _Array:
    def __init__(self, pixels):
        self.a, self.shape, self.dtype, self.metadata = pixels, pixels.shape, pixels.dtype, {}

    def read(self, *args, **kwargs):
        return self.a

    def __getitem__(self, index):
        return self.a[index]


class _Group(dict):
    metadata: dict = {}


def stored(**detectors):
    """A node with image/<DETECTOR>, as data_writer writes a scanned image."""
    return _Group(image=_Group({name: _Array(pixels) for name, pixels in detectors.items()}))


def real_views(node, readings=None):
    """An instrument whose view_data is views.view over ``node``; get_parameters gives ``readings`` when not None."""
    def view(args):
        try:
            return views.view(node, args["key"], "text", args.get("dataset"))[0]["text"]
        except Exception as exc:
            return f"Error: {exc}"
    tools = {"view_data": view, "Twin_acquire_scanned_image": lambda a: "k1"}
    if readings is not None:
        tools["Twin_get_parameters"] = lambda a: readings
    return FakeServer(tools)


def checked(node, args, signal, index=0, readings=None):
    instrument = real_views(node, readings)
    asyncio.run(_check_signal(BlockContext(instrument), {"dark_in_a_row": 3, **args}, "k1", index, signal))
    return instrument


@pytest.mark.parametrize("setting_key, stored_name", [("haadf", "HAADF"), ("HAADF", "HAADF"), ("HAADF", "haadf")])
def test_the_default_detector_is_found_without_case(setting_key, stored_name):
    signal: dict = {}
    checked(stored(**{stored_name: LIT}), {"detectors": [], "dark_std": {setting_key: 4.2, "df4": 2.0}}, signal)
    assert signal["dataset"] == {setting_key: f"image/{stored_name}"} and signal["dark_std"] == {setting_key: 4.2} and signal["in_a_row"] == 0
    assert "note" not in signal


def test_a_default_detector_without_a_dark_std_is_noted_not_skipped_in_silence():
    signal: dict = {}
    instrument = checked(stored(BF=DARK), {"detectors": [], "dark_std": {"haadf": 4.2}}, signal, readings=CLOSED)
    note = signal["note"]
    assert signal["dark_std"] == {} and note["tile"] == 0 and "no no-signal check" in note["note"] and "BF" in note["note"] and "haadf" in note["note"]
    assert instrument.names() == ["view_data"]
    with pytest.raises(BlockFailed, match="has no image of haadf"):  # a named detector fails
        checked(stored(BF=DARK), {"detectors": ["haadf"], "dark_std": {"haadf": 4.2}}, {})


def test_a_flat_image_entry_is_noted():
    signal: dict = {}
    checked(_Group(image=_Array(DARK)), {"detectors": [], "dark_std": {"haadf": 4.2}}, signal, readings=CLOSED)
    assert signal["dark_std"] == {} and "no detector images" in signal["note"]["note"]


def test_an_acquisition_with_no_image_group_fails_in_words():
    with pytest.raises(BlockFailed, match=r"no image group.*\.tiff"):
        checked(_Array(LIT), {"detectors": [], "dark_std": {"haadf": 4.2}}, {})


def test_an_image_with_no_finite_pixel_fails_in_words_and_some_nan_pixels_do_not():
    with pytest.raises(BlockFailed, match="no finite pixels"):
        checked(stored(HAADF=np.full((64, 64), np.nan, dtype=np.float32)), {"detectors": [], "dark_std": {"haadf": 4.2}}, {})
    pixels = LIT.astype(np.float32)
    pixels[:10] = np.nan
    signal: dict = {}
    checked(stored(HAADF=pixels), {"detectors": [], "dark_std": {"haadf": 4.2}}, signal)
    assert signal["in_a_row"] == 0


def mapper_profile(readings: dict) -> ScanningBeamProfile:
    """The Mapper's scanning-beam profile over an instrument whose get_parameters gives ``readings``."""
    scope = SimpleNamespace(get_parameters=lambda: json.dumps(readings))
    return ScanningBeamProfile(SimpleNamespace(instrument=lambda: scope))


@pytest.mark.parametrize("changed, said", [({"column_valves": "NotAllowed"}, "column valves are NotAllowed"),
                                           ({"is_accelerator_on": False}, "accelerator is off"),
                                           ({"beam_stopper": "Inserted"}, "beam stopper is Inserted"),
                                           ({"screen": "Inserted"}, "screen is Inserted")])
def test_the_mapper_does_not_start_while_any_beam_path_reading_is_shut(changed, said):
    with pytest.raises(RuntimeError, match=f"the map cannot start: .*{said}"):
        mapper_profile({**OPEN, **changed}).check_start({"resolved_plan": {}})


def test_the_mapper_starts_with_a_reading_not_reported_and_notes_it():
    profile, job = mapper_profile(OLD_SERVER), {"resolved_plan": {}}  # the old server reports no screen
    profile.check_start(job)
    profile.check_start(job)  # a resume adds the note once
    assert len(job["notes"]) == 1 and "does not report screen" in job["notes"][0]
    job = {"resolved_plan": {}}
    mapper_profile(OPEN).check_start(job)
    assert "notes" not in job


def test_a_resume_matches_the_setting_without_case_and_names_a_detector_it_lost():
    signal: dict = {}
    checked(stored(HAADF=LIT), {"detectors": [], "dark_std": {"haadf": 4.2}}, signal)
    instrument = checked(stored(HAADF=LIT), {"detectors": [], "dark_std": {"HAADF": 4.2}}, signal, index=1)
    assert signal["dark_std"] == {"haadf": 4.2} and instrument.names() == ["view_data"]  # the datasets of the start are kept
    with pytest.raises(BlockFailed, match="dark_std now gives no std for haadf"):
        checked(stored(HAADF=LIT), {"detectors": [], "dark_std": {"bf": 4.2}}, signal, index=2)
