"""Extra advice for a failed device call, so a model does not retry blindly.

Two cases, from the Tango error of the call:

* The device server cannot be reached: retrying will not help, so say so and
  tell the model to report it to the operator.
* A setter timed out: Tango runs one command at a time on a device, so the
  move may still be under way. Read the setting back (with a short timeout)
  and report the value, or say the device is probably still busy.

``FailureDiagnosis`` leaves its text in ``call.context["diagnosis"]``; the
Recorder adds it to the message the model reads.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import tango

from asyncroscopy.data.data_reader import numpy_to_python
from asyncroscopy.mcp.interceptors import Call, Interceptor, describe_error

if TYPE_CHECKING:
    from asyncroscopy.mcp.mcp_server import MCPServer

# Setter -> the command that reads the same setting back.
READBACK_GETTERS = {
    "move_stage": "get_stage",
    "set_fov": "get_fov",
    "set_defocus": "get_defocus",
    "set_image_shift": "get_image_shift",
    "set_beam_tilt": "get_beam_tilt",
}
# A readback answers within this or it is reported as failed; it must not hold the model up.
READBACK_TIMEOUT_MILLIS = 3_000
# Tango reasons that mean the device server is not reachable at all.
UNREACHABLE_REASONS = {"API_DeviceNotExported", "API_CantConnectToDevice", "API_ConnectionFailed", "API_ServerNotRunning"}
TIMED_OUT_REASON = "API_DeviceTimedOut"


def _reasons(exc: Exception) -> set[str]:
    return {error.reason for error in exc.args} if isinstance(exc, tango.DevFailed) else set()


class FailureDiagnosis(Interceptor):
    """Runs before the Recorder turns the error into the model's message (higher order: earlier in on_error)."""

    order = 25

    def __init__(self, server: MCPServer) -> None:
        self.server = server

    def applies(self, tool: Any) -> bool:
        return not tool.native

    def on_error(self, call: Call, exc: Exception) -> None:
        with contextlib.suppress(Exception):  # advice is optional; never hide the real error
            call.context["diagnosis"] = self.diagnose(call, exc)

    def diagnose(self, call: Call, exc: Exception) -> str:
        reasons = _reasons(exc)
        if reasons & UNREACHABLE_REASONS:
            return "\nThe device server is not answering. Do not retry. Report this to the operator."
        getter = READBACK_GETTERS.get(call.tool.command or "")
        timed_out = TIMED_OUT_REASON in reasons or isinstance(exc, TimeoutError)
        device = self.server.devices.get(call.tool.device or "")
        if not (getter and timed_out and device is not None and device.proxy is not None):
            return ""
        try:
            proxy = tango.DeviceProxy(device.proxy.dev_name())
            proxy.set_timeout_millis(READBACK_TIMEOUT_MILLIS)
            value = numpy_to_python(proxy.command_inout(getter))
            return f"\nReadback after timeout: {getter} = {value}"
        except tango.DevFailed as read_exc:
            return (f"\nReadback after timeout: {getter} also failed ({describe_error(read_exc)}). "
                    "The device is probably still running the earlier command. "
                    f"Call {getter} again and check the state before you retry.")
