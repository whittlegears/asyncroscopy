"""Backend-neutral aberration-corrector Tango interface.

Two typed commands are what jobs (the Tuner) use, whatever the backend:

* ``measure_aberrations``: the first-order aberrations as JSON of one fixed schema,
  ``{"C1": [c1], "A1": [a1_x, a1_y]}``, every value in metres;
* ``correct``: one correction, ``([values in metres], [name])``, for example
  ``([2e-9], ["C1"])``. A correction subtracts the values sent from the aberration.

Each backend implements ``_measure_aberrations`` and ``_correct`` and keeps its wire
format to itself. The CEOS-compatible commands (``measure_c1a1``,
``correct_aberration``, ``acquire_tableau``, ``get_info``) stay for notebooks that use
the CEOS JSON-RPC replies directly.
"""

from __future__ import annotations

import json
import math
from abc import abstractmethod

import tango
from tango import AttrWriteType, DevState, DevString, DevVarDoubleStringArray
from tango.server import Device, attribute, device_property

from asyncroscopy.utils.commands import action_hints_attribute, command

# The number of components of each aberration a corrector reports, in CEOS naming. Round ones have one and the rest have two.
ABERRATION_COMPONENTS = {"WD": 2, "C1": 1, "A1": 2, "B2": 2, "A2": 2, "C3": 1, "S3": 2, "A3": 2, "D4": 2, "B4": 2, "A4": 2}
FIRST_ORDER = ("C1", "A1")


def check_values(name: str, values: list[float]) -> list[float]:
    """``values`` for aberration ``name`` as finite floats of the right length; ValueError otherwise."""
    if name not in ABERRATION_COMPONENTS:
        raise ValueError(f"unknown aberration {name!r}; known: {sorted(ABERRATION_COMPONENTS)}")
    numbers = [float(v) for v in values]
    if len(numbers) != ABERRATION_COMPONENTS[name] or not all(math.isfinite(v) for v in numbers):
        raise ValueError(f"{name} takes {ABERRATION_COMPONENTS[name]} finite value(s) in metres, got {values!r}")
    return numbers


def _parse_limits(text: str, property_name: str) -> dict[str, float]:
    """A JSON object of aberration name -> positive limit, in the aberration's unit."""
    limits = json.loads(text or "{}")
    if not isinstance(limits, dict):
        raise TypeError(f"{property_name} must be a JSON object of aberration name -> limit")
    unknown = sorted(set(limits) - set(ABERRATION_COMPONENTS))
    if unknown:
        raise ValueError(f"{property_name} names unknown aberrations: {unknown}")
    parsed = {name: float(value) for name, value in limits.items()}
    if any(not value > 0 for value in parsed.values()):
        raise ValueError(f"{property_name} limits must be > 0")
    return parsed


class CORRECTOR(Device):
    """Common Tango API implemented by real and simulated correctors.

    The public commands deliberately retain the CEOS-compatible JSON response
    structure used by the existing notebooks. Concrete implementations only
    supply backend operations.
    """

    # Tells the MCP server the risk, role and stop of each command, as its @command declares them.
    action_hints = action_hints_attribute()

    max_step = device_property(
        dtype=str,
        default_value="{}",
        doc='JSON object: the largest single correction per aberration, as the length of [x, y] in metres '
        '(rad for WD), e.g. {"C1": 50e-9}. Aberrations not listed are not limited. Set by the operators.',
    )
    max_total_since_measurement = device_property(
        dtype=str,
        default_value="{}",
        doc="JSON object: the largest sum of correction sizes per aberration before that aberration is measured "
        "again (a tableau measures all; measure_aberrations and measure_c1a1 measure C1 and A1). Stops many "
        "small steps from adding up past max_step.",
    )

    status_message = attribute(
        label="Status message",
        dtype=str,
        access=AttrWriteType.READ,
        doc="Last backend status string",
    )

    def init_device(self) -> None:
        Device.init_device(self)
        self.set_state(DevState.INIT)
        self._last_status = "Initialising"
        self._max_step = _parse_limits(self.max_step, "max_step")
        self._max_total = _parse_limits(self.max_total_since_measurement, "max_total_since_measurement")
        self._applied: dict[str, float] = {}  # correction size applied per aberration since it was last measured
        self._connect_backend()

    def read_status_message(self) -> str:
        return self._last_status

    @command(dtype_out=DevString, risk="low", role="setting.read")
    def get_info(self) -> str:
        return self._get_info()

    @command(dtype_in=str, dtype_out=DevString, risk="high", role="acquire.other")
    def acquire_tableau(self, args: str) -> str:
        parts = args.strip().split()
        if len(parts) != 2:
            raise ValueError("acquire_tableau expects '<type> <angle>'")
        tab_type, angle = parts
        result = self._acquire_tableau(tab_type, float(angle))
        if "error" not in json.loads(result):
            self._applied.clear()  # a tableau measures every aberration again
        return result

    @command(dtype_out=DevString, risk="high", role="other")
    def measure_c1a1(self) -> str:
        result = self._measure_c1a1()
        if "error" not in json.loads(result):
            self._forget(FIRST_ORDER)
        return result

    @command(dtype_in=str, dtype_out=DevString, risk="high", role="other")
    def correct_aberration(self, args: str) -> str:
        parts = args.strip().split()
        if len(parts) < 2:
            raise ValueError("correct_aberration expects '<name> <value> [value]' ")
        name = parts[0]
        values = [float(value) for value in parts[1:]]
        # CEOS sends round aberrations (C1, C3) as [x, 0]; accept that form but nothing else extra.
        checked = values[:1] if len(values) == 2 and ABERRATION_COMPONENTS.get(name) == 1 and values[1] == 0.0 else values
        self._check_limits(name, check_values(name, checked))
        result = self._correct_aberration(name, values)
        self._count(name, checked)
        return result

    @command(dtype_out=DevString, doc_out='JSON {"C1": [c1], "A1": [a1_x, a1_y]}, in metres.', risk="high", role="other")
    def measure_aberrations(self) -> str:
        """Measure the first-order aberrations (C1 and A1), in metres, in one fixed schema whatever the backend."""
        measured = self._measure_aberrations()
        try:
            reply = json.dumps({name: check_values(name, measured[name]) for name in FIRST_ORDER})
            self._forget(FIRST_ORDER)
            return reply
        except (KeyError, TypeError, ValueError) as exc:
            tango.Except.throw_exception("CorrectorMeasurement", f"the corrector's measurement has no usable C1/A1: {exc}", "measure_aberrations()")
            raise AssertionError("unreachable") from exc

    @command(dtype_in=DevVarDoubleStringArray, doc_in="([values in metres], [aberration name]), e.g. ([2e-9], ['C1']).", risk="high", role="other")
    def correct(self, request: tuple[list[float], list[str]]) -> None:
        """Correct one aberration by the values given: the corrector subtracts them from the aberration."""
        values, names = request
        if len(names) != 1:
            raise ValueError(f"correct takes one aberration name, got {list(names)!r}")
        name = str(names[0])
        checked = check_values(name, list(values))
        self._check_limits(name, checked)
        self._correct(name, checked)
        self._count(name, checked)

    @command(dtype_out=DevString, risk="low", role="setting.read")
    def get_correction_limits(self) -> str:
        """The correction limits, and how much of each running total is used."""
        return json.dumps({"max_step": self._max_step, "max_total_since_measurement": self._max_total,
                           "applied_since_measurement": self._applied})

    def _check_limits(self, name: str, values: list[float]) -> None:
        """Refuse a correction larger than the configured limits (before it reaches the hardware)."""
        size = math.hypot(*values)
        step_limit = self._max_step.get(name)
        if step_limit is not None and size > step_limit:
            raise ValueError(
                f"Refused {name} correction of size {size:.3g} m (rad for WD): larger than the max_step limit of "
                f"{step_limit:.3g}. Correct in smaller steps or ask the operator to change the limit."
            )
        total_limit = self._max_total.get(name)
        total = self._applied.get(name, 0.0) + size
        if total_limit is not None and total > total_limit:
            raise ValueError(
                f"Refused {name} correction: corrections since {name} was last measured would reach {total:.3g} "
                f"m (rad for WD), above the max_total_since_measurement limit of {total_limit:.3g}. Measure first."
            )

    def _count(self, name: str, values: list[float]) -> None:
        self._applied[name] = self._applied.get(name, 0.0) + math.hypot(*values)

    def _forget(self, names) -> None:
        for name in names:
            self._applied.pop(name, None)

    @command(risk="high", role="other")
    def reconnect(self) -> None:
        self._connect_backend()

    @abstractmethod
    def _connect_backend(self) -> None:
        """Connect or initialize the concrete backend."""

    @abstractmethod
    def _get_info(self) -> str:
        """Return a CEOS-compatible JSON response string."""

    @abstractmethod
    def _acquire_tableau(self, tab_type: str, angle: float) -> str:
        """Acquire aberrations and return a CEOS-compatible JSON response."""

    @abstractmethod
    def _measure_c1a1(self) -> str:
        """Measure first-order aberrations (CEOS-compatible JSON)."""

    @abstractmethod
    def _measure_aberrations(self) -> dict[str, list[float]]:
        """Measure first-order aberrations: at least {"C1": [m], "A1": [m, m]}."""

    @abstractmethod
    def _correct(self, name: str, values: list[float]) -> None:
        """Subtract ``values`` (metres, already checked) from aberration ``name``; raise on a refusal."""

    @abstractmethod
    def _correct_aberration(self, name: str, values: list[float]) -> str:
        """Apply a correction using backend-native semantics."""


if __name__ == "__main__":
    CORRECTOR.run_server()
