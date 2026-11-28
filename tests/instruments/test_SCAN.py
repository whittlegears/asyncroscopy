"""
Tests for the SCAN hardware Tango device.

Runs against a real DeviceTestContext — exercises actual Tango
attribute machinery, not mocks.
"""

import pytest


class TestSCANAttributes:
    """Attribute read/write round-trips."""

    def test_default_dwell_time(self, scan_proxy):
        assert scan_proxy.dwell_time == pytest.approx(1e-6)

    def test_write_dwell_time(self, scan_proxy):
        scan_proxy.dwell_time = 5e-6
        assert scan_proxy.dwell_time == pytest.approx(5e-6)

    def test_default_imsize(self, scan_proxy):
        assert scan_proxy.imsize == 512

    def test_write_imsize(self, scan_proxy):
        scan_proxy.imsize = 256
        assert scan_proxy.imsize == 256


class TestSCANState:
    """Device state checks."""

    def test_initial_state_is_on(self, scan_proxy):
        import tango
        assert scan_proxy.state() == tango.DevState.ON


@pytest.fixture
def restored_scan(scan_proxy):
    """The SCAN proxy, with every setting put back afterwards: the device is shared between tests."""
    names = ("dwell_time", "imsize", "scan_region", "output_format")
    before = {name: getattr(scan_proxy, name) for name in names}
    yield scan_proxy
    for name, value in before.items():
        setattr(scan_proxy, name, value)


def _settings(scan):
    return (scan.get_dwell_time(), scan.get_imsize(), list(scan.get_scan_region()), scan.get_output_format())


class TestSCANCommands:
    """The MCP server makes tools from Tango commands, not attributes, so every setting needs a command."""

    def test_each_setting_round_trips_through_its_commands(self, restored_scan):
        restored_scan.set_dwell_time(2e-6)
        restored_scan.set_imsize(256)
        restored_scan.set_scan_region([0.25, 0.1, 0.5, 0.3])
        restored_scan.set_output_format(".tiff")

        dwell, imsize, region, output = _settings(restored_scan)
        assert dwell == pytest.approx(2e-6)
        assert imsize == 256
        assert region == pytest.approx([0.25, 0.1, 0.5, 0.3])
        assert output == ".tiff"

    @pytest.mark.parametrize("command, value", [
        ("set_imsize", 0),
        ("set_imsize", 10_000),
        ("set_scan_region", [0.8, 0.0, 0.5, 1.0]),
        ("set_scan_region", [0.0, 0.0, 1.0]),
        ("set_output_format", ".mrc"),
        ("set_dwell_time", 0.0),
        ("set_dwell_time", 60.0),
    ])
    def test_a_rejected_value_keeps_the_previous_setting(self, restored_scan, command, value):
        import tango

        before = _settings(restored_scan)
        with pytest.raises(tango.DevFailed):
            getattr(restored_scan, command)(value)
        assert _settings(restored_scan) == before
