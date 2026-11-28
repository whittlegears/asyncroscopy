"""
AutoScript-backed STAGE Tango device.

This device exposes the same public stage API as the generic STAGE device, but
reads and writes the physical stage through AutoScript.
"""

import math
from tango import DevState
from tango.server import device_property

from asyncroscopy.instruments.electron_microscope.hardware.stage import STAGE
from asyncroscopy.utils.commands import command
# AutoScript imports — only available on the microscope PC.
# Wrapped in try/except so the device can still be imported and tested
# on a development machine without AutoScript installed.
try:
    from autoscript_tem_microscope_client import TemMicroscopeClient
    from autoscript_tem_microscope_client.enumerations import StageAxis
    _AUTOSCRIPT_AVAILABLE = True
except ImportError:
    _AUTOSCRIPT_AVAILABLE = False


def changes_z_or_tilt(current, target: tuple, z_tolerance_m: float = 0.0, tilt_tolerance_rad: float = 0.0) -> bool:
    """True when ``target`` (x, y, z, a[, b]; m and rad, None for an axis left alone) moves z or a tilt away from
    ``current`` (an AutoScript StagePosition) by more than the stage's tolerance: such a move goes through
    absolute_move_safe. The tolerances are the STAGE device's (``change_tolerances``); at 0 any difference counts."""
    if target[2] is not None and abs(float(target[2]) - float(current.z)) > float(z_tolerance_m):
        return True
    for wanted, now in zip(target[3:], (current.a, current.b)):
        if wanted is not None and (now is None or abs(float(wanted) - float(now)) > float(tilt_tolerance_rad)):
            return True
    return False


def _kept(value: float) -> float | None:
    """An axis value for AutoScript: None (left where it is) for NaN."""
    return None if math.isnan(value) else value


def _radians(degrees: float) -> float | None:
    return None if math.isnan(degrees) else math.radians(degrees)


NO_HOST = ("the device property hardware_host is not set: give it in the stack YAML (devices.stage.properties.hardware_host, as configs/Spectra300.yaml does); "
           "there is no default address")


class AutoScriptSTAGE(STAGE):
    """AutoScript-backed STAGE device.

    We use meters for x/y/z and degrees for alpha/beta.
    AutoScript expects alpha/beta in radians, so this device converts at the
    hardware boundary.
    """

    keeps_nan_axes = True  # AutoScript leaves an axis given as None where it is

    # ------------------------------------------------------------------
    # Device properties — set per-deployment in the Tango DB
    # ------------------------------------------------------------------
    hardware_host = device_property(
        dtype=str,
        default_value="",
        doc="Hostname or IP of the AutoScript microscope server. Required: there is no default, so a device never "
        "reaches an instrument its stack YAML does not name.",
    )
    hardware_port = device_property(
        dtype=int,
        default_value=9095,
        doc="Port of the AutoScript microscope server",
    )
    simulated = device_property(
        dtype=bool,
        default_value=False,
        doc="True when this stack drives a simulator, set from run_servers' top-level simulated:. "
        "False (real hardware): a stage without AutoScript is in FAULT.",
    )

    # ------------------------------------------------------------------
    # Attributes
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        self._connect_autoscript()

    def _read_hardware_limits(self) -> dict[str, tuple[float, float]]:
        """Each axis's limits from AutoScript (get_axis_limits: m, and rad for the tilts, given here in degrees). Beta is
        read only on a double-tilt holder; set_holder reads them again, so a double tilt fitted later brings its beta
        limits. An axis AutoScript cannot answer for is left to the configured limits and logged."""
        if getattr(self, "_microscope", None) is None:
            return {}
        stage = self._microscope.specimen.stage
        axes = [("x", StageAxis.X), ("y", StageAxis.Y), ("z", StageAxis.Z), ("alpha", StageAxis.A)]
        if self._read_beta_tilt_enabled():
            axes.append(("beta", StageAxis.B))
        found = {}
        for axis, name in axes:
            try:
                limits = stage.get_axis_limits(name)
                low, high = float(limits.min), float(limits.max)
            except Exception as exc:
                self.warn_stream(f"AutoScript gave no {axis} limits ({exc}); the configured ones apply")
                continue
            found[axis] = (math.degrees(low), math.degrees(high)) if axis in ("alpha", "beta") else (low, high)
        return found

    def _connect_autoscript(self) -> None:
        """Connect the AutoScript client; without it (no package, or a refused connection) the device is in FAULT
        with the reason as its Status, except on a simulated stack where a missing package is only a warning."""
        self._microscope = None
        if not _AUTOSCRIPT_AVAILABLE:
            reason = "autoscript_tem_microscope_client is not installed in this environment"
            if self.simulated:
                self.warn_stream(f"AutoScript not available ({reason}); the stack is simulated")
                return
            # On hardware a stage that cannot reach AutoScript must not look ready.
            self.set_state(DevState.FAULT)
            self.set_status(f"Not connected to AutoScript: {reason}")
            self.error_stream(f"AutoScript STAGE not available: {reason}")
            return

        try:
            if not self.hardware_host:
                raise ValueError(NO_HOST)
            self._microscope = TemMicroscopeClient()
            self._microscope.connect(self.hardware_host, self.hardware_port)
            self.info_stream(f"Connected AutoScript STAGE at {self.hardware_host}:{self.hardware_port}")
        except Exception as exc:
            self._microscope = None
            self.set_state(DevState.FAULT)
            self.set_status(f"Not connected to AutoScript at {self.hardware_host}:{self.hardware_port}: {exc}")
            self.error_stream(f"AutoScript STAGE connection failed: {exc}")

    # ------------------------------------------------------------------
    # Attribute read / write
    # ------------------------------------------------------------------

    def _read_position(self) -> list[float]:
        """Read [x, y, z, alpha, beta] from AutoScript, exposing tilts in degrees."""
        pos = self._microscope.specimen.stage.position
        beta_tilt_enabled = self._read_beta_tilt_enabled()
        position = [
            float(pos.x),
            float(pos.y),
            float(pos.z),
            float("nan") if pos.a is None else math.degrees(float(pos.a)),
            0.0 if not beta_tilt_enabled or pos.b is None else math.degrees(float(pos.b)),
        ]

        return position

    def _write_position(self, value) -> None:
        """Move AutoScript stage to [x, y, z, alpha, beta], with tilts supplied in degrees.

        A move that changes z or a tilt goes through absolute_move_safe, which AutoScript runs with the tilt
        set to zero first, so the holder does not swing into the pole piece on the way; an x/y move at the
        same height and tilt uses absolute_move.
        """
        position = [float(component) for component in value]
        beta_tilt_enabled = self._read_beta_tilt_enabled()

        if beta_tilt_enabled:
            if len(position) != 5:
                raise ValueError("Stage position must be [x, y, z, alpha, beta]")

            x, y, z, a, b = position
            position = (_kept(x), _kept(y), _kept(z), _radians(a), _radians(b))
        else:
            if len(position) not in (4, 5):
                raise ValueError("Stage position must be [x, y, z, alpha] or [x, y, z, alpha, beta]")
            if len(position) == 5 and not math.isnan(position[4]) and position[4] != 0.0:
                raise ValueError(f"stage beta = {position[4]:.6g}, but the fitted holder has no beta tilt: give beta 0; the stage did not move")

            x, y, z, a = position[:4]
            position = (_kept(x), _kept(y), _kept(z), _radians(a))

        stage = self._microscope.specimen.stage
        z_tolerance_m, tilt_tolerance_deg = self.change_tolerances()
        if changes_z_or_tilt(stage.position, position, z_tolerance_m, math.radians(tilt_tolerance_deg)):
            stage.absolute_move_safe(position)
        else:
            stage.absolute_move(position)

    def _is_moving(self) -> bool:
        if self._microscope is None:
            raise RuntimeError("not connected to AutoScript, so whether the stage is moving is not known; the stage did not move")
        return bool(self._microscope.specimen.stage.is_moving)

    @command(risk="low", stop=True, role="safe_stop")
    def stop_jogging(self) -> None:
        """Stop jogging on all stage axes (AutoScript stop_jogging). A move started with move_stage runs to its end."""
        if self._microscope is None:
            raise RuntimeError("not connected to AutoScript, so jogging could not be stopped; stop it at the microscope's stage controls")
        self._microscope.specimen.stage.stop_jogging()

    def _read_beta_tilt_enabled(self) -> bool:
        """Return True if the stage supports beta tilt, False otherwise."""
        stage_type = self._microscope.specimen.stage.get_holder_type()
        if stage_type == "DoubleTilt":
            return True
        else:
            return False

# ----------------------------------------------------------------------
# Server entry point
# ----------------------------------------------------------------------

if __name__ == "__main__":
    AutoScriptSTAGE.run_server()
