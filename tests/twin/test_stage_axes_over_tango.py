"""Leaving a stage axis alone works through a real Tango proxy, which refuses NaN in an attribute write.

The Mapper's tile move is [x, y, NaN, NaN, NaN] on the microscope's move_stage. Nothing NaN may cross Tango as an
attribute value: the microscope fills the axes itself, or sends a STAGE device move_axes (JSON, null for an axis left
alone). No STAGE device stores a NaN.
"""

from __future__ import annotations

import json
import math

import pytest
import tango


@pytest.fixture
def holders_stage(tango_ctx):
    return tango.DeviceProxy(tango_ctx.get_device_access("asyncroscopy/stage/holders"))


def test_tango_refuses_nan_in_a_position_write(holders_stage):
    with pytest.raises(tango.DevFailed, match="NaN"):
        holders_stage.position = [0.0, 0.0, math.nan, 0.0, 0.0]


@pytest.mark.parametrize("name", ["asyncroscopy/stage/holders", "asyncroscopy/stage/mapping"])
def test_move_axes_leaves_the_null_axes_where_they_are_and_stores_no_nan(tango_ctx, name):
    stage = tango.DeviceProxy(tango_ctx.get_device_access(name))
    before = [float(v) for v in stage.position]
    try:
        stage.move_axes(json.dumps({"position": [before[0] + 2e-8, None, None, None, None]}))
        after = [float(v) for v in stage.position]
        assert all(math.isfinite(v) for v in after)
        assert after[1:] == pytest.approx(before[1:], abs=1e-12) and after[0] == pytest.approx(before[0] + 2e-8, abs=1e-12)
        with pytest.raises(tango.DevFailed, match="NaN for an axis"):
            stage.move_axes(json.dumps({"position": [None] * 5}))
    finally:
        stage.position = before


def test_a_twin_tile_move_with_nan_axes_goes_through_tango(mapping_twin_proxy, mapping_stage_proxy):
    before = [float(v) for v in mapping_twin_proxy.get_stage()]
    try:
        mapping_twin_proxy.move_stage([before[0] + 3e-8, before[1], math.nan, math.nan, math.nan])
        stored = [float(v) for v in mapping_stage_proxy.position]
        assert all(math.isfinite(v) for v in stored)
        assert [float(v) for v in mapping_twin_proxy.get_stage()][2:] == pytest.approx(before[2:], abs=1e-8)
    finally:
        mapping_twin_proxy.move_stage(before)
