"""Tile-by-tile maps placed by beam shift (inside blocks) and the stage (between blocks)."""

from __future__ import annotations

import asyncio
import json
import math

import numpy as np
import pytest

from asyncroscopy.mapping import tile_plan
from asyncroscopy.mapping.calibration import StageCalibration

PIXEL = 10e-9 / 256


def _cal(matrix):
    return StageCalibration.from_matrix(matrix, PIXEL).as_dict()


SHIFT = _cal([[-1 / PIXEL, 0.0], [0.0, -1 / PIXEL]])  # beam shift x moves the view down the rows, like the twin's stage


class TestPlan:
    def test_beam_shift_alone_is_one_block_with_no_stage_move(self):
        out = tile_plan.plan_tiles(3, 3, 192, "beam_shift", shift_cal=SHIFT)
        assert out["problems"] == [] and out["block_size"] == [3, 3]
        assert [b["stage_offset_m"] for b in out["blocks"].values()] == [[0.0, 0.0]]
        assert [(t["row"], t["col"]) for t in out["tiles"]][:4] == [(0, 0), (0, 1), (0, 2), (1, 2)]  # serpentine
        assert out["tiles"][4]["view_px"] == [0.0, 0.0]  # the grid is centred on the starting view

    def test_hybrid_blocks_fit_inside_the_beam_shift_limit(self):
        step = 192  # 7.5 nm
        out = tile_plan.plan_tiles(4, 4, step, "hybrid", shift_cal=SHIFT, stage_cal=SHIFT, max_shift_m=6e-9)
        assert out["problems"] == [] and out["block_size"] == [2, 2] and len(out["blocks"]) == 4
        for t in out["tiles"]:
            centre = out["blocks"][t["block"]]["view_px"]
            shift = tile_plan.move_for_view(SHIFT, np.subtract(t["view_px"], centre))
            assert math.hypot(*shift) <= 6e-9
        assert len({t["block"] for t in out["tiles"][:4]}) == 1  # a block is finished before the stage moves

    def test_beam_shift_out_of_range_and_missing_calibrations_are_refused(self):
        assert "use mover 'hybrid'" in tile_plan.plan_tiles(5, 5, 192, "beam_shift", shift_cal=SHIFT, max_shift_m=6e-9)["problems"][0]
        assert "stage calibration" in tile_plan.plan_tiles(3, 3, 192, "hybrid", shift_cal=SHIFT)["problems"][0]
        assert tile_plan.plan_tiles(2, 2, 192, "stage", stage_cal=SHIFT)["block_size"] == [1, 1]

    def test_view_and_move_are_inverse(self):
        rotated = _cal([[-math.cos(0.05) / PIXEL, math.sin(0.05) / PIXEL], [-math.sin(0.05) / PIXEL, -math.cos(0.05) / PIXEL]])
        move = tile_plan.move_for_view(rotated, [30.0, -12.0])
        assert tile_plan.view_for_move(rotated, move) == pytest.approx([30.0, -12.0])


class TestTwin:
    def test_beam_shift_moves_the_view_and_is_limited(self, mapping_real_twin_proxy, scan_proxy):
        twin = mapping_real_twin_proxy
        twin.set_fov(10e-9)
        twin.move_stage([0.0] * 5)
        before = json.loads(twin.get_parameters())["view_position"]
        twin.set_image_shift([2e-9, 0.0])
        after = json.loads(twin.get_parameters())["view_position"]
        assert list(twin.get_image_shift()) == pytest.approx([2e-9, 0.0])
        moved = [a - b for a, b in zip(after[:2], before[:2])]
        assert math.hypot(*moved) == pytest.approx(2e-9, rel=0.01)  # precise, unlike the stage
        assert math.degrees(math.atan2(moved[1], moved[0])) == pytest.approx(3.0, abs=0.6)  # turned against the stage (5 pm shift error: about 0.15 degrees)
        import tango

        with pytest.raises(tango.DevFailed, match="beyond"):
            twin.set_image_shift([13e-9, 0.0])
        twin.set_image_shift([0.0, 0.0])

    def test_the_realistic_stage_hides_its_error(self, mapping_real_twin_proxy):
        twin = mapping_real_twin_proxy
        errors = []
        for x in (1e-9, 2e-9, 3e-9):
            twin.move_stage([x, 0.0, 0.0, 0.0, 0.0])
            assert list(twin.get_stage())[0] == pytest.approx(x, abs=1e-18)  # reads back what it was told
            errors.append(abs(json.loads(twin.get_parameters())["view_position"][0] - x))
        twin.move_stage([0.0] * 5)
        assert max(errors) > 20e-12  # but it is somewhere else


def _workflow(tango_ctx, monkeypatch, tmp_path, request, twin, data_dir):
    """Run sample_map through the real bridge and the pyTEMlib analysis server; return (report, manifest, truth px)."""
    pytest.importorskip("pyTEMlib.analysis_server")
    pytest.importorskip("langgraph.types")
    from fastmcp import Client
    from pyTEMlib.analysis_server.server import create_server

    from asyncroscopy.agent_workflows import sample_map
    from asyncroscopy.agent_workflows.runner import WorkflowRunner
    from tests.workflow_twin import client_tools, mcp_server

    bridge = mcp_server(tango_ctx, monkeypatch, ["asyncroscopy/digitaltwin/mapping_real", "asyncroscopy/scan/default"])
    # No DATA server here: fetching each tile's inline preview would wait about 20 s and fail.
    monkeypatch.setattr(bridge, "_fetch_image_preview", lambda key: (None, "previews are off in this test"))
    np.random.seed(int(request.get("seed", 3)))  # the twin's stage and beam-shift errors, repeatable
    analysis, _ = create_server(local_roots=[str(tmp_path), str(data_dir)], annotations_path=str(tmp_path / "notes.jsonl"))

    # pyTEMlib's match_tiles reads images through Tiled, as on the microscope. The twin
    # here saves local files, so its reader is pointed at them: the matching is pyTEMlib's own.
    import h5py

    from asyncroscopy.mapping.run_file import _first_2d

    class LocalImage:
        def __init__(self, path):
            self.path = path
            with h5py.File(path, "r") as h5:
                self.metadata = dict(h5.attrs)

        def read(self):
            return _first_2d(self.path)

    monkeypatch.setattr("pyTEMlib.analysis_server.map_tools.image_node", lambda store, key: LocalImage(key))
    truth: dict[str, list[float]] = {}

    async def go():
        async with Client(bridge.mcp) as bc, Client(analysis.mcp if hasattr(analysis, "mcp") else analysis) as ac:
            log: list = []
            tools = client_tools(bc, [t.name for t in await bc.list_tools()], log)
            tools.update(client_tools(ac, [t.name for t in await ac.list_tools()], log))
            name = next(n for n in tools if n.endswith("_acquire_scanned_image"))
            acquire = tools[name]

            async def acquire_and_record(**arguments):
                key = await acquire(**arguments)
                truth[str(key)] = json.loads(twin.get_parameters())["view_position"][:2]
                return key

            tools[name] = acquire_and_record
            runner = WorkflowRunner()
            runner.register("sample_map", lambda cp: sample_map.build_graph(tools, checkpointer=cp, run_dir=tmp_path))
            step = await runner.start("sample_map", {"request": request})
            while step["waiting_for"] is not None:
                kind = step["waiting_for"]["kind"]
                answer = {"approved": True} if kind == "approve_scan" else (
                    {"continue": False} if kind == "mapping_quality" else {"decisions": [], "more": False})
                step = await runner.resume(step["thread_id"], answer)
            return step

    step = asyncio.run(go())
    state = step["state"]
    manifest = state.get("manifest") or {}
    pixel = float(manifest.get("pixel_size_nm", PIXEL * 1e9)) * 1e-9
    origin = truth[str(manifest["tiles"][0]["key"])] if manifest.get("tiles") else [0, 0]
    # The twin draws view x down the rows and view y across the columns.
    true_px = {k: [(v[0] - origin[0]) / pixel, (v[1] - origin[1]) / pixel] for k, v in truth.items()}
    return state["report"], manifest, true_px


def _prior_errors(manifest, true_px):
    """How far each tile's recorded place (before stitching) is from where the beam really looked, in pixels."""
    pixel = float(manifest["pixel_size_nm"]) * 1e-9
    first = manifest["tiles"][0]
    out = []
    for t in manifest["tiles"]:
        placed = [(t["centre_xy_m"][1] - first["centre_xy_m"][1]) / pixel, (t["centre_xy_m"][0] - first["centre_xy_m"][0]) / pixel]
        out.append(math.dist(placed, true_px[str(t["key"])]))
    return np.array(out)


REQUEST = {"rows": 3, "cols": 3, "overlap": 0.25, "fov_m": 10e-9, "calibration_fov_m": 20e-9, "top_k": 2, "shortlist_size": 1,
           "stage_to_image_px_per_m": [[-1 / PIXEL, 0.0], [0.0, -1 / PIXEL]], "analysis_wait_s": 120}


@pytest.fixture
def real_twin(mapping_real_twin_proxy, scan_proxy):
    scan_proxy.imsize = 256
    scan_proxy.dwell_time = 1e-6
    scan_proxy.output_format = ".h5"
    scan_proxy.scan_region = [0.0, 0.0, 1.0, 1.0]
    mapping_real_twin_proxy.move_stage([0.0] * 5)
    mapping_real_twin_proxy.set_image_shift([0.0, 0.0])
    yield mapping_real_twin_proxy
    mapping_real_twin_proxy.set_image_shift([0.0, 0.0])
    mapping_real_twin_proxy.move_stage([0.0] * 5)


def test_hybrid_map_places_tiles_by_beam_shift_and_corrects_each_stage_move(tango_ctx, monkeypatch, tmp_path, real_twin, data_save_dir):
    request = {**REQUEST, "positioning": "hybrid", "max_shift_m": 6e-9}
    report, manifest, true_px = _workflow(tango_ctx, monkeypatch, tmp_path, request, real_twin, data_save_dir)
    assert report["status"] == "done", report["errors"]
    assert report["positioning"] == "hybrid" and report["tiles"]["block_size"] == [2, 2]
    assert report["tiles"]["taken"] == 9 and report["tiles"]["matched"] == 8  # all but the anchor
    stage_errors = report["tiles"]["stage_errors_px"]
    assert len(stage_errors) == 4 and max(math.hypot(*e) for e in stage_errors) > 5  # the stage did land off; the surveys saw it
    errors = _prior_errors(manifest, true_px)
    print(f"\nhybrid priors: median {np.median(errors):.2f} px, max {errors.max():.2f} px; {report['tiles']}")
    # Matched as taken: each tile is placed from its neighbour to a fraction of a pixel, so
    # the error builds up slowly along the chain; the stage alone is 12-35 px off (below).
    assert errors.max() < 1.5
    assert report["stitch"]["unplaced_tiles"] == []
    assert list(real_twin.get_image_shift()) == pytest.approx([0.0, 0.0])  # restored
    assert list(real_twin.get_stage())[:2] == pytest.approx([0.0, 0.0])


def test_a_stage_only_map_on_the_same_stage_is_tens_of_pixels_off_before_stitching(tango_ctx, monkeypatch, tmp_path, real_twin, data_save_dir):
    request = {**REQUEST, "positioning": "stage", "match": False}
    report, manifest, true_px = _workflow(tango_ctx, monkeypatch, tmp_path, request, real_twin, data_save_dir)
    assert report["tiles"]["taken"] == 9
    errors = _prior_errors(manifest, true_px)
    print(f"\nstage priors: median {np.median(errors):.2f} px, max {errors.max():.2f} px")
    assert np.median(errors) > 5.0  # the stage reads back where it was told, not where it went


def test_shift_only_map_never_moves_the_stage(tango_ctx, monkeypatch, tmp_path, real_twin, data_save_dir):
    request = {**REQUEST, "positioning": "beam_shift", "max_shift_m": 12e-9}
    report, manifest, true_px = _workflow(tango_ctx, monkeypatch, tmp_path, request, real_twin, data_save_dir)
    assert report["status"] == "done", report["errors"]
    assert {t["block"] for t in manifest["tiles"]} == {"0,0"}
    assert all("stage_commanded_m" not in t for t in manifest["tiles"])
    errors = _prior_errors(manifest, true_px)
    print(f"\nbeam-shift priors: median {np.median(errors):.2f} px, max {errors.max():.2f} px")
    assert errors.max() < 2.0
    assert report["tiles"]["matched"] == 8
