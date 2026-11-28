"""A failed device call tells the model whether retrying can help."""

from types import SimpleNamespace

import pytest
import tango

from asyncroscopy.mcp.components import failure_diagnosis
from asyncroscopy.mcp.components.failure_diagnosis import FailureDiagnosis
from asyncroscopy.mcp.components.trace_tools import Recorder
from asyncroscopy.mcp.interceptors import Call, run_call


def _dev_failed(reason: str) -> tango.DevFailed:
    error = tango.DevError()
    error.reason, error.desc, error.origin = reason, "it failed", "test"
    return tango.DevFailed(error)


def _server():
    proxy = SimpleNamespace(dev_name=lambda: "asyncroscopy/stage/default")
    return SimpleNamespace(tool_log=None, trace=None, jobs=SimpleNamespace(via_name=lambda: None),
                           devices={"STAGE": SimpleNamespace(proxy=proxy)})


def _call_failing_with(exc: Exception, command: str = "move_stage") -> str:
    server = _server()
    tool = SimpleNamespace(name=f"STAGE.{command}", device="STAGE", command=command, native=False)
    chain = sorted([Recorder(server), FailureDiagnosis(server)], key=lambda i: i.order)

    def invoke(args):
        raise exc

    with pytest.raises(RuntimeError) as failed:
        run_call(Call(tool=tool, arguments={}, call_args=()), chain, invoke)
    return str(failed.value)


class FakeProxy:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def set_timeout_millis(self, ms):
        self.timeout = ms

    def command_inout(self, name):
        if self.error:
            raise self.error
        return self.reply


def test_an_unreachable_device_says_not_to_retry():
    message = _call_failing_with(_dev_failed("API_DeviceNotExported"))
    assert "Do not retry. Report this to the operator." in message


def test_a_timed_out_move_reports_where_the_stage_is(monkeypatch):
    monkeypatch.setattr(failure_diagnosis.tango, "DeviceProxy", lambda name: FakeProxy(reply=[1e-6, 0.0]))
    message = _call_failing_with(_dev_failed("API_DeviceTimedOut"))
    assert "Readback after timeout: get_stage = [1e-06, 0.0]" in message


def test_a_readback_that_also_times_out_says_the_device_is_busy(monkeypatch):
    busy = FakeProxy(error=_dev_failed("API_DeviceTimedOut"))
    monkeypatch.setattr(failure_diagnosis.tango, "DeviceProxy", lambda name: busy)
    message = _call_failing_with(_dev_failed("API_DeviceTimedOut"))
    assert "probably still running the earlier command" in message
    assert busy.timeout == failure_diagnosis.READBACK_TIMEOUT_MILLIS


def test_other_failures_get_no_extra_advice():
    message = _call_failing_with(_dev_failed("API_CommandFailed"))
    assert "Readback" not in message and "Do not retry" not in message
    assert "it failed" in message
