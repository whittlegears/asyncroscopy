"""The gold twin's focus follows stage z, so the stage-Z focus climb can find focus on its images."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from asyncroscopy.analysis.sharpness import edge_sharpness, image_scores
from tests.gold_twin import gold_twin

FOV_M, IMSIZE, DWELL_S = 4e-9, 128, 4e-6


def _twin(**overrides):
    return gold_twin(FOV_M, volume_size_xy_nm=6.0, volume_thickness_nm=2.0, grain_size_angstrom=40.0,
                     empty_grain_fraction=0.0, zone_axis_max_index=1, zone_axis_max_deviation_deg=0.0,
                     blur_noise_level=0.0, **overrides)


def test_raising_the_stage_acts_like_less_defocus():
    twin = _twin(focus_height_m=5e-9)
    twin.aberrations["C1"] = [3e-9]
    twin._stage_position[2] = 12e-9

    assert twin._focus_error_m(twin.aberrations) == pytest.approx(3e-9 - (12e-9 - 5e-9))


def test_the_probe_sees_the_focus_error(monkeypatch):
    from asyncroscopy.instruments.electron_microscope import polycrystalline_gold_digital_twin as gold_module

    focuses = []
    real_get_probe = gold_module.probe_tools.get_probe

    def spy(aberrations, size_x, size_y, verbose=False):
        focuses.append(aberrations["C10"])
        return real_get_probe(aberrations, size_x, size_y, verbose=verbose)

    monkeypatch.setattr(gold_module.probe_tools, "get_probe", spy)
    twin = _twin(energy_spread_ev=0.0)
    twin._stage_position[2] = 10e-9

    twin._render_stem_image(32, 1e-6)

    assert focuses == [pytest.approx(-10.0)]  # nm: C1 = 0, stage 10 nm above focus


def test_a_z_move_reuses_the_projected_film():
    twin = _twin()
    twin._render_stem_image(32, 1e-6)
    twin._stage_position[2] = 7e-9

    twin._render_stem_image(32, 1e-6)

    assert twin._raw_potential_cache_hits == 1


def test_edge_sharpness_peaks_at_the_focus_height():
    twin = _twin(focus_height_m=-6e-9)
    scores = {}
    for z in (-14e-9, -6e-9, 2e-9):
        twin._stage_position[2] = z
        scores[z] = edge_sharpness(twin._render_stem_image(IMSIZE, DWELL_S))

    assert scores[-6e-9] > scores[-14e-9] and scores[-6e-9] > scores[2e-9]


def test_stage_z_climb_finds_focus_on_the_gold_twin():
    """The real LangGraph stage-Z workflow, scored by edge_sharpness of the twin's own images."""
    pytest.importorskip("langgraph.types")
    from asyncroscopy.agent_workflows import stage_z_focus
    from tests.workflow_twin import run_workflow

    focus = 3e-9
    twin = _twin(focus_height_m=focus)
    twin._stage_position[2] = focus + 8e-9
    images: dict[str, np.ndarray] = {}

    async def GoldTwin_get_stage():
        return [float(v) for v in twin._stage_position]

    async def GoldTwin_move_stage(position):
        twin._stage_position = np.asarray(position, dtype=float)

    async def GoldTwin_acquire_scanned_image(detector_list):
        key = f"gold/{len(images)}"
        images[key] = twin._render_stem_image(IMSIZE, DWELL_S)
        return key

    async def ANALYSIS_image_scores(key):
        return json.dumps({"key": key, **image_scores(images[key])})

    tools = {f.__name__: f for f in (GoldTwin_get_stage, GoldTwin_move_stage, GoldTwin_acquire_scanned_image, ANALYSIS_image_scores)}
    assert stage_z_focus.missing_tools(tools) == []
    request = {"step_m": 4e-9, "max_offset_m": 30e-9, "min_step_m": 0.5e-9, "max_iterations": 12}
    build = lambda cp: stage_z_focus.build_graph(tools, checkpointer=cp)  # noqa: E731

    step, _pauses = asyncio.run(run_workflow("stage_z_focus", build, {"request": request}, lambda pause: {"approved": True}))

    report = stage_z_focus.describe(step["state"])
    assert report["status"] == "done", report.get("errors")
    assert report["metric"] == "edge_sharpness"
    assert twin._stage_position[2] == pytest.approx(focus, abs=2e-9)
