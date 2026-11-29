"""
What every scanning-beam instrument shares: ``ScanningBeamInstrument``.

A scanning-beam instrument rasters a blankable beam over a field of view on a stage: a STEM
(``electron_microscope/``), an SEM (``scanning_electron_microscope/``). This base holds what does not depend
on which, and backends implement only ``_x`` methods:

* limits: ``set_fov``, ``set_image_shift`` and the scans are checked against ``min_fov``, ``max_fov``,
  ``max_image_shift`` (and a scan region inside the field) before the backend sees the value, so every
  backend refuses the same values with the same messages (tests/instruments/test_parity.py);
* the beam current: ``beam_current_pa``, ``beam_current_source`` ("measured" or "default") and
  ``beam_current_age_s``, from the backend's ``_beam_current`` (by default the ``default_beam_current_pa``
  property, reported as assumed);
* ``stage_moving``, stage access (``get_stage``, ``move_stage``) and the instrument's ``clock_s``;
* the support-device proxies (``_connect_detector_proxies``, from ``proxy_addresses``);
* the SAMPLE device: every dataset records what it says is loaded (its own ``get_dose`` reads the dose ledger);
* one command lock: every public command that reaches the instrument runs under it (``hardware_call``),
  except ``blank_beam``, which never waits for another command. ``_check_connected`` lets a backend refuse
  a call when it has no connection;
* the declared risk and role of every command here (asyncroscopy.utils.commands).

Image commands return a string supplied by the concrete instrument, typically a DATA/Tiled unique id.
"""

import contextlib
import functools
import json
import math
import threading
import time
from abc import abstractmethod
from typing import Callable, Optional

import numpy as np
import tango
from tango import AttrWriteType, DevDouble, DevState, DevString, DevVarFloatArray, DevVarStringArray
from tango.server import attribute, device_property

from asyncroscopy.data.dose_ledger import AXES
from asyncroscopy.instruments.common import stop_latch
from asyncroscopy.instruments.common.stop_latch import StopLatched  # noqa: F401  (raised here; imported from here by callers)
from asyncroscopy.instruments.instrument import Instrument
from asyncroscopy.routines.beam import DEFAULT_BEAM_CURRENT_PA
from asyncroscopy.routines.grid import DEFAULT_STAGE_SIGMA_M
from asyncroscopy.utils.commands import action_hints_attribute, command, declared_hints
from asyncroscopy.core.names import UNSUPPORTED_COMMAND

# Support devices every scanning-beam instrument connects. Each name maps to the device property holding its address.
BEAM_ADDRESSES = {
    "stage": "stage_device_address",
    "scan": "scan_device_address",
    "sample": "sample_device_address",
    "data": "data_device_address",
}
# The limits the base enforces when a deployment sets none.
DEFAULT_MIN_FOV = 1e-9
DEFAULT_MAX_FOV = 1e-4
DEFAULT_MAX_IMAGE_SHIFT = 1e-6  # metres per axis, well inside a Spectra's beam-shift range
# The field moved since an image when a tilt changed by more than this (degrees) or the scan rotation by more than
# this (radians); for the stage, image shift and field of view see _stage_noise_m.
DEFAULT_FRAME_TILT_DEG = 0.1
DEFAULT_FRAME_ROTATION_RAD = 1e-3  # turns a point at the edge of a 1000-pixel image by half a pixel
FRAMES_KEPT = 200  # images remembered, so a survey can come back to the field of an earlier tile and place the beam in it
STAGE_ELEMENTS = ("x", "y", "z", "alpha", "beta")
STAGE_UNITS = ("m", "m", "m", "deg", "deg")
DETECTOR_TIMEOUT_MS = 12_000
DATA_TIMEOUT_MS = 3_600_000  # registering a large acquisition with Tiled can take long


def check_fov(fov: float, min_fov: float, max_fov: float) -> float:
    """Field of view in metres, refused outside [min_fov, max_fov]."""
    fov = float(fov)
    if not (math.isfinite(fov) and float(min_fov) <= fov <= float(max_fov)):
        raise ValueError(f"field of view must be between {min_fov} and {max_fov} m, got {fov}")
    return fov


def check_image_shift(shift: list[float], max_image_shift: float) -> list[float]:
    """Image shift [x, y] in metres, refused beyond +/-max_image_shift per axis."""
    value = np.asarray(shift, dtype=np.float64)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise ValueError(f"image shift must be [x, y] in metres, got {np.atleast_1d(value).tolist()}")
    if np.any(np.abs(value) > float(max_image_shift)):
        raise ValueError(f"image shift must be within +/-{float(max_image_shift)} m per axis (did you pass nanometres?), got {value.tolist()}")
    return value.tolist()


def check_scan(imsize: int, dwell_time: float, scan_region: list[float] | None) -> tuple[float, float, float, float]:
    """A scan's [left, top, width, height] (fractions of the field), refused unless it lies inside the field."""
    region = tuple(float(v) for v in scan_region) if scan_region is not None else (0.0, 0.0, 1.0, 1.0)
    if len(region) != 4 or not all(math.isfinite(v) for v in region):
        raise ValueError(f"scan_region must be four finite numbers [left, top, width, height], got {list(region)}")
    left, top, width, height = region
    if not (left >= 0 and top >= 0 and width > 0 and height > 0 and left + width <= 1 + 1e-9 and top + height <= 1 + 1e-9):
        raise ValueError(f"scan_region [left, top, width, height] must lie inside the field (0..1), got {list(region)}")
    if not (math.isfinite(imsize) and int(imsize) >= 1 and math.isfinite(dwell_time) and float(dwell_time) > 0):
        raise ValueError(f"imsize must be >= 1 and dwell_time > 0, got {imsize}, {dwell_time}")
    return region


def scan_to_stage_matrix(text: str, name: str = "scan_to_stage") -> np.ndarray | None:
    """A 2x2 JSON matrix property [[a, b], [c, d]] (``scan_to_stage``, ``image_shift_to_stage``); None when blank."""
    if not str(text or "").strip():
        return None
    try:
        matrix = np.asarray(json.loads(text), dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a JSON 2x2 matrix [[a, b], [c, d]]: {exc}") from None
    if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)) or abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError(f"{name} must be an invertible 2x2 matrix of finite numbers, got {matrix.tolist()}")
    return matrix


def rotation_matrix(angle_rad: float) -> np.ndarray:
    c, s = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    return np.array([[c, -s], [s, c]])


def property_value(device: object, name: str):
    """A device property's value, or its declared default on a device object made without Tango's initialisation."""
    value = getattr(device, name, None)
    return value.default_value if isinstance(value, device_property) else value


_EXPOSING: dict[type, frozenset] = {}


def exposing_commands(device_class: type) -> frozenset:
    """The commands of ``device_class`` that expose the sample, from what each declares (stop_latch.exposes)."""
    if device_class not in _EXPOSING:
        _EXPOSING[device_class] = frozenset(name for name, declared in declared_hints(device_class).items() if stop_latch.exposes(declared))
    return _EXPOSING[device_class]


def hardware_call(serialized: bool = True, acquires: bool = False):
    """A public command that reaches the instrument: refused when the backend is not connected
    (``_check_connected``), and run under the device's command lock unless ``serialized`` is False. A command that
    exposes the sample (its declared role says so, or ``acquires``) runs inside ``beam_watch``: refused while
    stop_beam holds the beam, and its data never saved when the beam was blanked or stopped while it was taken."""

    def decorate(method):
        @functools.wraps(method)
        def guarded(self, *args, **kwargs):
            self._check_connected(method.__name__)
            if not serialized:
                return method(self, *args, **kwargs)
            with self._command_lock:
                if not (acquires or method.__name__ in exposing_commands(type(self))):
                    return method(self, *args, **kwargs)
                with self.beam_watch(method.__name__):
                    return method(self, *args, **kwargs)

        return guarded

    return decorate


REFUSES = "__asyncroscopy_refuses__"


def refuses(command_name: str) -> Callable:
    """Mark a backend method whose default only refuses (``unsupported``): a device class that does not override it
    can never run ``command_name``, and its action_hints say so (``unsupported_commands``)."""

    def mark(method: Callable) -> Callable:
        setattr(method, REFUSES, command_name)
        return method

    return mark


def unsupported_commands(device_class: type) -> list[str]:
    """The commands ``device_class`` always refuses: those whose backend method is still a ``refuses`` default."""
    found = {getattr(getattr(device_class, name, None), REFUSES, None) for name in dir(device_class) if name.startswith("_")}
    return sorted(name for name in found if name)


def unsupported(device: object, what: str) -> None:
    """Raise the Tango error a backend gives for a command it does not implement."""
    tango.Except.throw_exception(
        UNSUPPORTED_COMMAND,
        f"{type(device).__name__} does not support {what}.",
        f"{what}()",
    )


class ScanningBeamInstrument(Instrument):
    """A blankable beam rastered over a field of view on a stage: the public commands every backend shares."""

    # The support devices _connect_detector_proxies connects. A modality adds its own.
    proxy_addresses = BEAM_ADDRESSES

    scan_device_address = device_property(
        dtype=str,
        doc="Tango device address for the SCAN settings device. "
        "DB mode: 'test/detector/scan' "
        "No-DB mode: 'tango://127.0.0.1:8888/test/nodb/scan#dbase=no'",
    )

    stage_device_address = device_property(
        dtype=str,
        doc="Tango device address for the STAGE settings device. "
        "DB mode: 'asyncroscopy/stage/default' "
        "No-DB mode: 'tango://127.0.0.1:8888/asyncroscopy/stage/default#dbase=no'",
    )

    sample_device_address = device_property(
        dtype=str,
        doc="Tango device address for the SAMPLE device (which sample is loaded, and the dose it has had). "
        "DB mode: 'asyncroscopy/sample/default' "
        "No-DB mode: 'tango://127.0.0.1:8888/asyncroscopy/sample/default#dbase=no'",
    )

    default_scan_detector = device_property(
        dtype=str,
        default_value="",
        doc="Scanning detector used when a caller names none: acquire_scanned_image with an empty list, a job plan without detectors.",
    )

    default_detector = attribute(
        label="Default scanning detector",
        dtype=str,
        access=AttrWriteType.READ,
        doc="The scanning detector used when a caller names none (the default_scan_detector property).",
    )

    # Limits checked before any backend sees a value. action_hints tells clients the same ranges.
    min_fov = device_property(dtype=float, default_value=DEFAULT_MIN_FOV, doc="Smallest field of view accepted (m).")
    max_fov = device_property(dtype=float, default_value=DEFAULT_MAX_FOV, doc="Largest field of view accepted (m).")
    max_image_shift = device_property(dtype=float, default_value=DEFAULT_MAX_IMAGE_SHIFT, doc="Largest |image shift| per axis accepted (m).")
    frame_tilt_deg = device_property(dtype=float, default_value=DEFAULT_FRAME_TILT_DEG, doc="Tilt change (deg) after which an image no longer shows the field.")
    frame_rotation_rad = device_property(dtype=float, default_value=DEFAULT_FRAME_ROTATION_RAD,
                                         doc="Scan rotation change (rad) after which an image no longer shows the field.")
    default_beam_current_pa = device_property(
        dtype=float,
        default_value=DEFAULT_BEAM_CURRENT_PA,
        doc="Reported as beam_current_pa, with beam_current_source 'default', while the backend has no measured current "
        "(on AutoScript: until the screen current has been measured). Dose budgets on hardware refuse it.",
    )

    scan_to_stage = device_property(
        dtype=str,
        default_value="",
        doc="Measured 2x2 matrix [[a, b], [c, d]] (JSON) taking an offset in the scan frame (x along image columns, y along "
        "image rows, m) to the stage offset it is. Blank: the rotation by the scan rotation the backend reports. "
        "place_beam_at and the dose ledger use it.",
    )
    image_shift_to_stage = device_property(
        dtype=str,
        default_value="",
        doc="Measured 2x2 matrix [[a, b], [c, d]] (JSON) taking an image shift (m) to the stage offset it moves the field "
        "by. The scan rotation turns the raster, not necessarily the shift deflectors, so it is its own. Blank: the "
        "identity, assumed. aim_image_shift, place_beam_at, live drift tracking and the dose ledger use it.",
    )

    beam_current_pa = attribute(dtype=float, unit="pA", access=AttrWriteType.READ, doc="The beam current dose estimates use (pA).")
    beam_current_source = attribute(dtype=str, access=AttrWriteType.READ, doc="'measured', or 'default' when beam_current_pa is assumed.")
    beam_current_age_s = attribute(dtype=float, unit="s", access=AttrWriteType.READ, doc="Age of the measured current (s); NaN when it is assumed.")
    stage_moving = attribute(dtype=bool, access=AttrWriteType.READ, doc="True while a stage move is under way.")
    image_shift_limit_m = attribute(dtype=float, unit="m", access=AttrWriteType.READ, doc="Largest |image shift| per axis this instrument accepts (m): how far a job may move the image without the stage.")
    stage_call_timeout_s = attribute(dtype=float, unit="s", access=AttrWriteType.READ, doc="How long this instrument lets one stage move take (s): a caller of move_stage waits at least this long.")
    stop_latched = attribute(dtype=str, access=AttrWriteType.READ, doc="Why the beam is held blanked by stop_beam (blank: it is not); clear_stop releases it.")
    # Describes each command and gives its arguments' units and ranges at this device's limits.
    action_hints = action_hints_attribute(extra=lambda device: device.argument_hints())

    def _init_device_attributes(self) -> None:
        self._microscope: Optional[object] = None
        self._detector_proxies: dict[str, tango.DeviceProxy] = {}
        # hardware_call takes this lock for every public command that reaches the instrument, except blank_beam.
        self._command_lock = threading.RLock()
        self._stop_reason = getattr(self, "_stop_reason", "") or stop_latch.load(getattr(self, "instrument_id", None))  # only clear_stop releases it
        self._blank_count = getattr(self, "_blank_count", 0)
        self._read_cache: dict = {}
        self._image_frames: list[dict] = []  # the images a beam point can refer to (remember_frame), last last; Init forgets them

    def _disconnect(self):
        self._microscope = None
        self.info_stream('Disconnected from microscope hardware')

    def _connect_detector_proxies(self) -> None:
        """A DeviceProxy for every configured detector and sub-device (``proxy_addresses``); a blank address is skipped."""
        for name, prop in self.proxy_addresses.items():
            address = getattr(self, prop, "")
            if not address:
                self.info_stream(f"Skipping {name}: no address configured")
                continue
            try:
                proxy = tango.DeviceProxy(address)
                proxy.set_timeout_millis(self._proxy_timeout_ms(name))
                self._detector_proxies[name] = proxy
                self.info_stream(f"Connected to detector proxy: {name} @ {address}")
            except tango.DevFailed as exc:
                self.error_stream(f"Failed to connect to {name} proxy at {address}: {exc}")

    def _proxy_timeout_ms(self, name: str) -> int:
        """How long a call to sub-device ``name`` may take."""
        return DATA_TIMEOUT_MS if name == "data" else DETECTOR_TIMEOUT_MS

    def _check_connected(self, command_name: str) -> None:
        """Raise a Tango error when the backend cannot reach the instrument; by default it always can."""

    def read_default_detector(self) -> str:
        return str(self.default_scan_detector)

    def _locked_read(self, name: str, read: Callable):
        """``read()`` under the command lock, so an attribute read never talks to the instrument beside a running
        command. While a command holds the lock it gives the last value read, said to be stale: a dict reading gets
        "stale_s" (seconds since it was read) and its "age_s" grows by as much. With none read yet it waits for the lock."""
        lock = getattr(self, "_command_lock", None)
        cache = self.__dict__.setdefault("_read_cache", {})
        if lock is None:
            return read()
        if name not in cache or lock.acquire(blocking=False):
            if name not in cache:
                lock.acquire()
            try:
                cache[name] = (read(), time.monotonic())
                return cache[name][0]
            finally:
                lock.release()
        value, at = cache[name]
        if not isinstance(value, dict):
            return value
        stale = time.monotonic() - at
        aged = {"age_s": float(value["age_s"]) + stale} if value.get("age_s") is not None else {}
        return {**value, **aged, "stale_s": round(stale, 3)}

    def _beam_current_read(self) -> dict:
        return self._locked_read("beam_current", self._beam_current)

    def read_beam_current_pa(self) -> float:
        return float(self._beam_current_read()["pa"])

    def read_beam_current_source(self) -> str:
        return str(self._beam_current_read()["source"])

    def read_beam_current_age_s(self) -> float:
        age = self._beam_current_read().get("age_s")
        return float("nan") if age is None else float(age)

    def read_image_shift_limit_m(self) -> float:
        return float(self.max_image_shift)

    def read_stage_call_timeout_s(self) -> float:
        return self._proxy_timeout_ms("stage") / 1000.0

    def read_stop_latched(self) -> str:
        return str(getattr(self, "_stop_reason", "") or "")

    def _scan_rotation_rad(self) -> float | None:
        """The scan rotation the backend reports (rad); None when it cannot say. A simulated backend without one has none."""
        return 0.0 if bool(property_value(self, "simulated")) else None

    def scan_transform(self) -> dict:
        """{"matrix": 2x2 list or None, "source": "calibrated", "scan_rotation" or "unknown", "reason" when unknown}: what
        takes a scan-frame offset or an image shift to the stage (the scan_to_stage property, else the scan rotation)."""
        measured = scan_to_stage_matrix(property_value(self, "scan_to_stage"))
        if measured is not None:
            return {"matrix": measured.tolist(), "source": "calibrated"}
        try:
            rotation = self._scan_rotation_rad()
        except Exception as exc:
            rotation, why = None, f"the scan rotation could not be read ({type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''})"
        else:
            why = f"{type(self).__name__} does not report its scan rotation"
        if rotation is None or not math.isfinite(float(rotation)):
            return {"matrix": None, "source": "unknown", "reason": f"{why}, and the scan_to_stage property is not set: measure it and set it"}
        return {"matrix": rotation_matrix(float(rotation)).tolist(), "source": "scan_rotation", "scan_rotation_rad": float(rotation)}

    def shift_transform(self) -> dict:
        """{"matrix", "source": "calibrated" or "assumed"}: what takes an image shift to the stage (image_shift_to_stage,
        else the identity, assumed: on hardware a job that relies on it, such as live drift tracking, asks for it measured)."""
        measured = scan_to_stage_matrix(property_value(self, "image_shift_to_stage"), "image_shift_to_stage")
        if measured is not None:
            return {"matrix": measured.tolist(), "source": "calibrated"}
        return {"matrix": np.eye(2).tolist(), "source": "assumed"}

    def _shift_to_stage(self) -> np.ndarray:
        return np.asarray(self.shift_transform()["matrix"], dtype=np.float64)

    def _scan_to_stage(self, what: str) -> np.ndarray:
        transform = self.scan_transform()
        if transform["matrix"] is None:
            raise ValueError(f"{what} needs the scan-to-stage transform, which is not known: {transform['reason']}; nothing was changed")
        return np.asarray(transform["matrix"], dtype=np.float64)

    def scan_frame_attrs(self, imsize: int, dwell_time: float, scan_region, positions: int | None = None, **fields) -> dict:
        """``frame_attrs`` for a scanned frame of ``imsize`` pixels per side of the field (or ``positions`` probe
        positions across ``scan_region``, as a 4D-STEM scan places them) at ``dwell_time`` each."""
        region = [float(v) for v in scan_region]
        attrs = self.frame_attrs(dwell_time_s=float(dwell_time), scan_region=region, **fields)
        if "fov_m" in attrs:
            attrs["pixel_size_m"] = attrs["fov_m"] / int(imsize) if positions is None else attrs["fov_m"] * region[2] / int(positions)
        return attrs

    def frame_attrs(self, **fields) -> dict:
        """What every saved acquisition records about where and how it was taken, for the data and the dose ledger: the
        stage, field of view, image shift (and on the stage, with the scan-to-stage transform), beam current and axes.
        ``fields`` add what only the caller knows (pixel_size_m, dwell_time_s and scan_region for a frame; beam_position
        and real_time_s for a parked beam). A value that cannot be read is said in "frame_attrs_error"."""
        attrs: dict = {"axes": AXES}
        try:
            attrs["stage_reported_m"] = [float(v) for v in self._get_stage()]
            attrs["fov_m"] = float(self._get_fov())
            current = self._beam_current()
            attrs.update(beam_current_pa=float(current["pa"]), beam_current_source=current["source"])
        except Exception as exc:
            return {"frame_attrs_error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}", **fields}
        transform = self.scan_transform()
        if transform["matrix"] is not None:
            attrs["scan_to_stage"] = transform["matrix"]
        attrs["scan_to_stage_source"] = transform["source"]
        try:
            shift = [float(v) for v in self._get_image_shift()][:2]
        except Exception as exc:
            attrs["image_shift_error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
        else:
            attrs["image_shift_m"] = shift
            attrs["image_shift_stage_m"] = (self._shift_to_stage() @ np.asarray(shift)).tolist()
        attrs.update(fields)
        return attrs

    def _refuse_if_stopped(self, what: str) -> None:
        reason = getattr(self, "_stop_reason", "")
        if reason:
            raise StopLatched(f"{what} refused: the beam is held blanked by stop_beam ({reason}); call clear_stop when it is safe to go on")

    def _note_blank(self) -> None:
        self._blank_count = getattr(self, "_blank_count", 0) + 1

    @contextlib.contextmanager
    def beam_watch(self, what: str):
        """Around one acquisition: refused while the stop is latched. A blank or stop during it (another client's
        blank_beam or stop_beam) means the data saw a beam that went away: ``assert_beam_held``, which every save calls
        before it writes, then refuses it, so it is never stored."""
        self._refuse_if_stopped(what)
        local = self.__dict__.setdefault("_watch_local", threading.local())
        outer = getattr(local, "watch", None)
        local.watch = (what, getattr(self, "_blank_count", 0)) if outer is None else outer
        try:
            yield
        finally:
            local.watch = outer

    def assert_beam_held(self) -> None:
        """Raise StopLatched when the beam was blanked or stopped since the acquisition this thread runs began."""
        watch = getattr(self.__dict__.get("_watch_local"), "watch", None)
        if watch is None:
            return
        what, before = watch
        if getattr(self, "_blank_count", 0) != before or getattr(self, "_stop_reason", ""):
            raise StopLatched(f"{what}: the beam was blanked or stopped while it was acquired, so the data was not saved")

    @hardware_call()
    def read_stage_moving(self) -> bool:
        return bool(self._stage_moving())

    def argument_hints(self) -> dict:
        """The commands' arguments and returns with the units and ranges the checks enforce, at this device's
        limits, in the shape of ``action_hints`` (asyncroscopy.mcp.action_space)."""
        stage = {"type": "array", "items": "number", "elements": list(STAGE_ELEMENTS), "units": list(STAGE_UNITS)}
        return {
            "set_fov": {"args": [{"name": "fov", "type": "number", "units": "m", "min": float(self.min_fov), "max": float(self.max_fov)}]},
            "get_fov": {"returns": {"type": "number", "units": "m"}},
            "place_beam": {"args": [{"name": "position", "type": "array", "items": "number", "elements": ["x", "y"],
                                     "units": "fraction of the last image", "min": 0.0, "max": 1.0}]},
            "move_stage": {"args": [{"name": "position", **stage}]},
            "get_stage": {"returns": stage},
            "acquire_scanned_image": {"primary": True, "args": [{"name": "detector_list", "type": "array", "items": "string",
                                                                 "doc": "scanning detectors; [] means the microscope's default_detector"}]},
            **{name: {"unsupported": True} for name in unsupported_commands(type(self))},
        }

    def beam_current_fields(self) -> dict:
        """The beam current as get_parameters reports it: beam_current_pa, beam_current_source, and
        beam_current_age_s (measured) or beam_current_reason (assumed)."""
        current = self._beam_current()
        fields = {"beam_current_pa": float(current["pa"]), "beam_current_source": current["source"]}
        if current.get("age_s") is not None:
            fields["beam_current_age_s"] = float(current["age_s"])
        if current["source"] != "measured":
            fields["beam_current_reason"] = current.get("reason") or "this microscope does not measure its beam current"
        return fields

    @command(risk="high", role="connection")
    def Disconnect(self) -> None:
        """Disconnect from microscope hardware gracefully."""
        self.set_state(DevState.OFF)
        self._disconnect()

    @command(
        dtype_in=DevVarStringArray,
        dtype_out=str,
        doc_in=":param detector_list: Scanning detector names, e.g. ['haadf'] on a STEM or ['se'] on an SEM. "
               "An empty list uses ['haadf'] on a STEM and ['se'] on an SEM.",
        risk="high", role="acquire.image", routine=True,
    )
    @hardware_call(acquires=True)
    def acquire_scanned_image(self, detector_list: list[str]) -> str:
        """
        Acquire an image with scanning detectors and return its DATA/Tiled key.
        The default detector list is ['haadf'] on a STEM and ['se'] on an SEM.
        """
        # Tango cannot send an omitted argument, so remote callers such as the
        # MCP bridge send an empty list when no detector is named.
        if not detector_list:
            detector_list = [str(self.default_scan_detector)]
        scan = self._detector_proxies.get('scan')
        region = list(check_scan(scan.imsize, scan.dwell_time, list(scan.scan_region)))  # a bad scan is refused before it reaches the instrument
        return self.remember_frame(self._acquire_scanned_image(scan.imsize, scan.dwell_time, detector_list, region, scan.output_format), region, scan.imsize)

    def _frame_state(self) -> dict:
        """Where the field is now: field of view, stage, image shift and scan rotation. A backend without an image shift
        gives [0, 0], and an unknown scan rotation None; a read that fails puts its reason under "unread"."""
        state: dict = {"unread": []}
        for name, read in (("fov", self._get_fov), ("stage", self._get_stage), ("shift", self._get_image_shift), ("rotation", self._scan_rotation_rad)):
            try:
                value = read()
                state[name] = None if value is None else np.atleast_1d(np.asarray(value, dtype=np.float64))
            except NotImplementedError:
                state[name] = np.zeros(2)
            except Exception as exc:
                state[name] = None
                state["unread"].append(f"{name}: {type(exc).__name__}: {str(exc).splitlines()[0][:120] if str(exc) else ''}")
        return state

    def remember_frame(self, key: str, region: list[float], pixels: int) -> str:
        """Record the image that a later beam point refers to: its key, the part of the field it covers ([left, top,
        width, height]), its pixel size and where the field was. Every acquisition that gives an image of the field calls it."""
        state = self._frame_state()
        fov = float(state["fov"][0]) if state.get("fov") is not None else math.nan
        frame = {"key": key, "region": [float(v) for v in region], "pixel_m": fov * float(region[2]) / max(int(pixels), 1), "state": state,
                 "noise_m": self._stage_noise_m()}
        self._image_frames = [*getattr(self, "_image_frames", []), frame][-FRAMES_KEPT:]
        return key

    def _frame_here(self, what: str) -> tuple[dict | None, str, dict | None]:
        """The latest image taken with the field where it is now, "" and an earlier image of the same field that covers
        less of it (or None). With none: None, what changed since the last image ("" when no image was taken), None.
        Refused when the field cannot be read now or could not be read for the last image: the check is never skipped."""
        frames = getattr(self, "_image_frames", [])
        if not frames:
            return None, "", None
        now = self._frame_state()
        unread = now["unread"] or frames[-1]["state"]["unread"]
        if unread:
            raise ValueError(f"{what}: where the field is could not be read ({'; '.join(unread)}), so it is not known that the "
                             "last image still shows it; the beam did not move")
        same = [f for f in frames if not self._frame_change(f, now)]
        if not same:
            return None, self._frame_change(frames[-1], now), None
        here = same[-1]
        smaller = next((f for f in reversed(same[:-1]) if f["region"][2] * f["region"][3] < here["region"][2] * here["region"][3]), None)
        return here, "", smaller

    def _stage_noise_m(self) -> float:
        """How far the stage's reported position can differ from where it is, 1 sigma: the STAGE device's position_sigma_m
        (its specification, or the twin's stage model from the instrument profile), the value the Mapper reads too;
        DEFAULT_STAGE_SIGMA_M when the STAGE does not give one."""
        try:
            reported = float(getattr(self._detector_proxies.get("stage"), "position_sigma_m"))
        except (tango.DevFailed, AttributeError, TypeError, ValueError):
            reported = 0.0
        return reported if math.isfinite(reported) and reported > 0 else DEFAULT_STAGE_SIGMA_M

    def _frame_change(self, frame: dict, now: dict) -> str:
        """What moved the field between ``frame`` and ``now`` ("" when nothing did). A point moves by more than the stage
        read-back noise (_stage_noise_m) and half a pixel of the frame's image when the stage or the image shift moves by
        more, or the field of view changes the half field by more; tilts and the scan rotation have their own limits."""
        then = frame["state"]
        noise = max(frame["noise_m"], frame["pixel_m"] / 2)  # a read-back jitter below the stage's noise is not a move
        changed = []
        if then["fov"] is not None and now["fov"] is not None and abs(float(now["fov"][0]) - float(then["fov"][0])) / 2 > noise:
            changed.append("the field of view")
        for name, said in (("stage", "the stage"), ("shift", "the image shift")):
            a, b = then[name], now[name]
            if a is not None and b is not None and a.shape == b.shape and np.any(np.abs(a[:2] - b[:2]) > noise):
                changed.append(said)
            elif name == "stage" and a is not None and b is not None and a.shape == b.shape and np.any(np.abs(a[3:5] - b[3:5]) > float(property_value(self, "frame_tilt_deg") or DEFAULT_FRAME_TILT_DEG)):
                changed.append("the stage tilt")  # elements 3 and 4 are the tilts, in degrees; z does not move the image
        a, b = then["rotation"], now["rotation"]
        if (a is None) != (b is None) or (a is not None and abs(float(a[0]) - float(b[0])) > float(property_value(self, "frame_rotation_rad") or DEFAULT_FRAME_ROTATION_RAD)):
            changed.append("the scan rotation")
        return ", ".join(changed)

    @command(dtype_in=DevVarFloatArray, dtype_out=DevString, doc_in=':param position: [x, y] as fractions of the last image, each from 0 to 1: x from the left edge, y from the top; '
                    '[0.5, 0.5] is the centre. Not metres and not pixels: a feature at column c, row r of a W x H image is [c / W, r / H].',
             risk="high", role="beam.place", routine=True)
    @hardware_call()
    def place_beam(self, position: list[float]) -> str:
        """Park the beam at a point of the last image for a spectrum: [x, y] as fractions of the image from 0 to 1
        (x from the left, y from the top; [0.5, 0.5] is its centre), not metres: the latest image taken with the field
        where it is now. Refused when the stage, field of view, image shift or scan rotation changed since the last image
        and no image was taken there (take a new image); [0.5, 0.5] is then the field's centre. Replies which image it used."""
        x, y = (float(v) for v in list(position)[:2])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            # Agents pass stage coordinates in metres here, so say what the command takes and how to reach a stage point.
            raise ValueError(
                f"place_beam takes [x, y] as fractions of the last image (0 to 1, [0.5, 0.5] is its centre), got [{x:g}, {y:g}]. "
                "To put the beam on a stage point given in metres (a find_features x_m, y_m), call place_beam_at with it."
            )
        frame, changed, smaller = self._frame_here("place_beam")
        if frame is None and (not changed or (x, y) == (0.5, 0.5)):
            # No image yet: fractions of the whole field. The field's centre is the stage plus the image shift, whatever an image showed.
            self._place_beam([x, y])
            return f"the beam is at [{x:.4g}, {y:.4g}] of the whole field" + (" (its centre)" if changed else " (no image taken yet)")
        if frame is None:
            raise ValueError(f"place_beam takes fractions of the last image, {self._image_frames[-1]['key']}, but {changed} changed "
                             "since it, so they no longer point at the same place. Take a new image and read the point off it, or "
                             "use place_beam_at with the stage position in metres; the beam did not move")
        left, top, width, height = frame["region"]
        field = [left + width * x, top + height * y]  # the image covers this part of the field
        self._place_beam(field)
        reply = f"the beam is at [{x:.4g}, {y:.4g}] of image {frame['key']}, [{field[0]:.4g}, {field[1]:.4g}] of the whole field"
        if smaller is not None:
            reply += (f". The fractions were taken against that image, the newest of this field, not against the earlier image "
                      f"{smaller['key']}, which covers only [{', '.join(f'{v:.4g}' for v in smaller['region'])}] of it")
        return reply

    @command(risk="low", role="beam.blank", stop=True)
    @hardware_call(serialized=False)  # never waits for a running command because blanking is the safe state
    def blank_beam(self) -> None:
        """Blank beam."""
        self._note_blank()
        self._blank_beam()

    @command(risk="low", role="safe_stop", stop=True)
    @hardware_call(serialized=False)  # never waits for a running command because blanking is the safe state
    def stop_beam(self) -> None:
        """Blank the beam and hold it blanked: unblank_beam and every acquisition are refused, and an acquisition under
        way is not saved, until clear_stop. The e-stop's blank; blank_beam is the routine one."""
        self._stop_reason = stop_latch.stopped_reason()
        stop_latch.save(getattr(self, "instrument_id", None), self._stop_reason)
        self._note_blank()
        self._blank_beam()

    @command(risk="high", operator_only=True, role="stop.clear")
    def clear_stop(self) -> None:
        """Release the hold stop_beam set; the beam stays blanked until unblank_beam."""
        self._stop_reason = ""
        stop_latch.save(getattr(self, "instrument_id", None), "")

    @command(risk="high", role="beam.unblank", routine=True)
    @hardware_call()
    def unblank_beam(self) -> None:
        """Unblank beam. Refused while stop_beam holds the beam blanked."""
        self._refuse_if_stopped("unblank_beam")
        self._unblank_beam()

    @command(dtype_in=DevDouble, doc_in=':param fov: Field of view in metres (e.g. 2e-7 for 200 nm).', risk="low", role="optics.fov")
    @hardware_call()
    def set_fov(self, fov: float) -> None:
        """Set the field of view for the next acquisition, in meters: a smaller field of view zooms in, a larger one zooms out."""
        self._set_fov(check_fov(fov, self.min_fov, self.max_fov))

    @command(dtype_out=DevDouble, risk="low", role="optics.read")
    @hardware_call()
    def get_fov(self) -> float:
        """Read the field of view for the next acquisition, in meters."""
        return self._get_fov()

    @command(dtype_in=DevVarFloatArray, doc_in=':param shift: [x, y] image shift in metres.', risk="high", role="optics.shift", routine=True)
    @hardware_call()
    def set_image_shift(self, shift: list[float]) -> None:
        """Set the image shift to [x_shift, y_shift] in meters."""
        self._set_image_shift(check_image_shift(shift, self.max_image_shift))

    @command(dtype_out=DevVarFloatArray, risk="low", role="optics.read")
    @hardware_call()
    def get_image_shift(self) -> list[float]:
        """Get the image shift as [x, y] in m."""
        return self._get_image_shift()

    @command(dtype_out=float, risk="low", role="optics.read")
    def get_image_shift_limit(self) -> float:
        """Read the largest image shift this instrument accepts on each axis, in metres; set_image_shift refuses more."""
        return float(self.max_image_shift)

    @command(dtype_in=DevVarFloatArray, dtype_out=DevVarFloatArray,
             doc_in=':param position: [x, y] stage position in metres for the centre of the next image.',
             risk="high", role="optics.shift", routine=True)
    @hardware_call()
    def aim_image_shift(self, position: list[float]) -> list[float]:
        """Centre the next image on stage position [x, y] (metres) with the image shift alone; the stage does not move.
        Sets the shift to the position minus the stage's and returns it, [x, y] in metres; set_image_shift [0, 0] goes
        back to the stage's centre. The instrument refuses a shift beyond its limit (image_shift_limit_m)."""
        stage = self._get_stage()
        offset = np.array([float(position[0]) - float(stage[0]), float(position[1]) - float(stage[1])])
        shift = np.linalg.solve(self._shift_to_stage(), offset).tolist()
        self._set_image_shift(check_image_shift(shift, self.max_image_shift))
        return shift

    @command(dtype_in=DevVarFloatArray, dtype_out=DevVarFloatArray,
             doc_in=':param position: [x, y] stage position in metres to park the beam on (inside the current field of view).',
             risk="high", role="beam.place", routine=True)
    @hardware_call()
    def place_beam_at(self, position: list[float]) -> list[float]:
        """Park the beam on stage position [x, y] (metres; a find_features x_m, y_m) for a spectrum, without moving the stage.
        For the centre of the image, or any other fraction of it, use place_beam (centre: [0.5, 0.5]). Works out place_beam's
        fractions from the stage, the image shift and the field of view, and returns them. Refused outside the current
        field of view (take an image there first). A small agent asked for fractions put the beam at the centre."""
        stage, shift, fov = self._get_stage(), self._get_image_shift(), float(self._get_fov())
        matrix = self._scan_to_stage("place_beam_at")
        offset = np.array([float(position[i]) - float(stage[i]) for i in (0, 1)]) - self._shift_to_stage() @ np.array([float(shift[0]), float(shift[1])])
        fraction = (0.5 + np.linalg.solve(matrix, offset) / fov).tolist()
        if not all(0.0 <= f <= 1.0 for f in fraction):
            if all(0.0 <= float(v) <= 1.0 for v in list(position)[:2]):
                # The reverse of the place_beam mistake, with fractions sent where stage metres go.
                raise ValueError(f"place_beam_at takes a stage position in metres; [{float(position[0]):g}, {float(position[1]):g}] look like "
                                 "fractions of the image: for those (the centre is [0.5, 0.5]) call place_beam with them")
            # Give the exact move with the stage's own z and tilts so an agent can copy it.
            there = [float(f"{float(v):.6g}") for v in (*list(position)[:2], *list(stage)[2:5])]  # rounded to drop float32 noise
            raise ValueError(f"[{float(position[0]):.4g}, {float(position[1]):.4g}] m is outside the current {fov:.3g} m field of view. "
                             f"To measure there, call move_stage with {{\"position\": {json.dumps(there)}}} (the stage keeps its z and tilts), "
                             "then place_beam_at with the same position")
        self._place_in_frame("place_beam_at", fraction)
        return fraction

    def _place_in_frame(self, what: str, fraction: list[float]) -> None:
        """Park the beam at ``fraction`` of the whole field. When an image was taken with the field where it is now, refuse a
        point outside the part of the field the latest such image covers (its scan_region): the point is not in the image
        the caller looked at. With no such image (a move, then a measurement), the whole field is allowed."""
        frame, _changed, _smaller = self._frame_here(what)
        x, y = (float(v) for v in list(fraction)[:2])
        if frame is not None:
            left, top, width, height = frame["region"]
            eps = 1e-9  # float noise of fractions that come through Tango
            if not (left - eps <= x <= left + width + eps and top - eps <= y <= top + height + eps):
                raise ValueError(f"{what}: the point is at [{x:.4g}, {y:.4g}] of the whole field, outside the image {frame['key']}, "
                                 f"which covers x {left:.4g} to {left + width:.4g} and y {top:.4g} to {top + height:.4g} of the field. "
                                 "Pick a point in that image, or take an image that holds the point first; the beam did not move")
        self._place_beam([x, y])

    @command(dtype_out=DevString, risk="low", role="setting.read")
    @hardware_call()
    def get_parameters(self) -> str:
        """Get all status parameters, as JSON, with the scan-to-stage transform and whether stop_beam holds the beam."""
        parameters = json.loads(self._get_parameters())
        transform, shift = self.scan_transform(), self.shift_transform()
        parameters.update(scan_to_stage=transform["matrix"], scan_to_stage_source=transform["source"],
                          image_shift_to_stage=shift["matrix"], image_shift_to_stage_source=shift["source"],
                          stop_latched=str(getattr(self, "_stop_reason", "") or ""))
        if transform.get("reason"):
            parameters["scan_to_stage_reason"] = transform["reason"]
        return json.dumps(parameters)

    @command(dtype_out=DevVarFloatArray, risk="low", role="stage.read")
    @hardware_call()
    def get_stage(self) -> list[float]:
        """Get the current stage position as [x, y, z, alpha, beta], with x/y/z in meters and tilts in degrees."""
        return self._get_stage()

    @command(dtype_in=DevVarFloatArray, doc_in=':param position: [x, y, z, alpha, beta]; x, y, z in metres, alpha and beta in degrees.', risk="high", role="stage.move", routine=True)
    @hardware_call()
    def move_stage(self, position: list[float]) -> None:
        """Move the stage to [x, y, z, alpha, beta], with x/y/z in meters and tilts in degrees. NaN on an axis leaves it
        where it is, so a move says which axes it changes."""
        self._move_stage(self._kept_axes(position))

    def _kept_axes(self, position: list[float]) -> list[float]:
        """``position`` with each NaN axis filled from the stage, for a backend that cannot leave an axis alone itself
        (``keeps_nan_axes`` False)."""
        target = [float(v) for v in position]
        if any(math.isinf(v) for v in target) or (target and all(math.isnan(v) for v in target)):
            raise ValueError(f"Stage position must be finite numbers, or NaN for an axis left where it is, got {target}; the stage did not move")
        if getattr(self, "keeps_nan_axes", False) or not any(math.isnan(v) for v in target):
            return target
        here = [float(v) for v in self._commanded_stage()]
        return [here[i] if math.isnan(v) and i < len(here) else v for i, v in enumerate(target)]

    def _commanded_stage(self) -> list[float]:
        """Where the stage was last sent, for the axes a move leaves alone; the reported position when the backend
        does not keep it."""
        return list(self._get_stage())

    keeps_nan_axes = False

    def delete_device(self) -> None:
        """Make the instrument safe before the device goes away (shutdown, restart or Init): the beam is blanked."""
        self._make_safe_on_exit()
        super().delete_device()

    def _make_safe_on_exit(self) -> None:
        try:
            self._check_connected("delete_device")
            self._note_blank()
            self._blank_beam()
        except Exception as exc:
            report = getattr(self, "error_stream", None)
            if callable(report):
                report(f"the beam was not blanked as the device stopped: {type(exc).__name__}: {exc}")

    # What a backend implements
    @abstractmethod
    def _acquire_scanned_image(self, imsize: int, dwell_time: float, detector_list: list[str], scan_region: list[float], output_format: str = '.h5') -> str:
        """Vendor-specific scanned image acquisition implementation."""
        raise NotImplementedError(f"{type(self).__name__} does not implement _acquire_scanned_image; this vendor backend is missing the override")

    def _beam_current(self) -> dict:
        """The beam current: {"pa", "source" ("measured" or "default"), "age_s" (measured) or "reason" (assumed)}.
        By default the default_beam_current_pa property, assumed: a backend that measures its current overrides this."""
        return {"pa": float(self.default_beam_current_pa), "source": "default", "age_s": None,
                "reason": f"{type(self).__name__} does not measure its beam current; default_beam_current_pa is assumed"}

    def _stage_moving(self) -> bool:
        """True while a stage move is under way; a backend whose moves return only on arrival may return False."""
        unsupported(self, "stage_moving")

    # A backend without a blanker or a parked beam refuses these. A blank that did nothing must never look like one that worked.
    @refuses("place_beam")
    def _place_beam(self, position):
        unsupported(self, "place_beam")

    @refuses("blank_beam")
    def _blank_beam(self):
        unsupported(self, "blank_beam")

    @refuses("unblank_beam")
    def _unblank_beam(self):
        unsupported(self, "unblank_beam")

    @abstractmethod
    def _move_stage(self, position):
        raise NotImplementedError(f"{type(self).__name__} does not implement _move_stage; this vendor backend is missing the override")

    @abstractmethod
    def _get_stage(self):
        raise NotImplementedError(f"{type(self).__name__} does not implement _get_stage; this vendor backend is missing the override")

    @abstractmethod
    def _get_image_shift(self):
        raise NotImplementedError(f"{type(self).__name__} does not implement _get_image_shift; this vendor backend is missing the override")

    @abstractmethod
    def _set_image_shift(self, shift):
        raise NotImplementedError(f"{type(self).__name__} does not implement _set_image_shift; this vendor backend is missing the override")

    @abstractmethod
    def _get_parameters(self):
        raise NotImplementedError(f"{type(self).__name__} does not implement _get_parameters; this vendor backend is missing the override")

    @abstractmethod
    def _set_fov(self, fov):
        raise NotImplementedError(f"{type(self).__name__} does not implement _set_fov; this vendor backend is missing the override")

    @abstractmethod
    def _get_fov(self):
        raise NotImplementedError(f"{type(self).__name__} does not implement _get_fov; this vendor backend is missing the override")
