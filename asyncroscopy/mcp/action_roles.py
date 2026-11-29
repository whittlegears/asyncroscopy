"""Canonical roles: what a tool does, in words that do not depend on what a twin calls it.

Two instruments name the same action differently (a STEM's ``move_stage``, an AFM file's
``move_xy``). Each tool in an endpoint's action space (``asyncroscopy.mcp.action_space``) carries
one role from ``asyncroscopy.core.names.ROLES``, so a controller written against roles runs on both. A tool's role comes from,
in order:

1. an annotation: a device's ``action_hints`` attribute (a YAML instrument's ``role:`` key, or a Python
   device's ``asyncroscopy.utils.commands.command(role=...)``);
2. the rules in ``role_for`` below, on the command's words (the safety policy's word lists);
3. ``other``.

The vocabulary is kept short on purpose: add a role only when a controller needs to tell two
tools apart that the existing roles lump together.
"""

from __future__ import annotations

import re

from asyncroscopy.core.names import ENVELOPE_VERBS
from asyncroscopy.safety.policy import ABERRATION_WORDS, OFF_OBJECTS, PROBE_WORDS, RETREAT_VERBS, STOP_VERBS, _word_list, is_read_only, is_safe_stop

# Things whose off switch counts as blanking the beam.
# A gun, filament, high tension or emission source is left out because it takes hours to come back.
_BEAM_OFF = OFF_OBJECTS - {"gun", "filament", "hv", "emission", "source"}
_JOB_ROLES = {"reserve": "job.reserve", "start": "job.start", "job_status": "job.status", "abort": "job.abort",
              "results": "job.results", "release": "job.release", "get_reservation": "job.status",
              "revise": "job.revise", "renew_lease": "job.hold"}
_STAGE = frozenset({"stage", "xy", "xyz", "position", "xy_m"})
_MOVE = frozenset({"move", "goto", "go", "jog", "translate"})
_IMAGE = frozenset({"image", "images", "topography", "camera", "frame", "micrograph", "brightfield"})
_SPECTRUM = frozenset({"spectrum", "spectra", "curve", "diffractogram", "pattern", "profile", "eels", "eds", "edx"})
_FOV = frozenset({"fov", "magnification", "mag", "zoom"})
_FOCUS = frozenset({"focus", "defocus", "autofocus"})
_CONNECT = frozenset({"connect", "disconnect", "reconnect", "resync", "refresh", "reload"})
_SERVER = frozenset({"server", "service", "daemon"})
_CLEARS = frozenset({"clear", "reset", "release"})
_CALIBRATE = frozenset({"calibrate", "calibration", "calibrated"})
_ANALYSE = frozenset({"segment", "analyze", "analyse", "classify"})
_INIT = frozenset({"initialize", "initialise", "init", "setup", "prepare"})
_DETECTOR = _SPECTRUM | _IMAGE | {"detector", "spectrometer"}
_HANDLE = frozenset({"pick", "drop", "aspirate", "dispense", "pipette", "grip", "gripper"})
# What "register" adds to the data store; any other register (register_stage) resyncs a device.
_STORED = frozenset({"path", "paths", "file", "files", "data", "directory", "dir", "folder"})
# Aberration names in the usual notation: c1, a1, c1a1, b2, s3.
_ABERRATION = re.compile(r"^(?:[abcs]\d+)+$")
# Verbs that change a part's state (an aperture, a valve) without moving the sample or the beam.
_SWITCH = frozenset({"insert", "retract", "enable", "disable", "select", "reset", "configure"})


def role_for(dev_class: str, command: str, *, envelope: bool = False, probe: bool = False) -> str:
    """The role the rules give ``command`` (no annotation): job verbs on a job device, stops, then words.

    ``envelope``: the device runs jobs (``policy.is_envelope_device``); ``probe``: it brings a probe to
    the sample, so a bare retract lifts it (``policy.is_probe_device``).
    """
    name = command.lower()
    if envelope and name in _JOB_ROLES:
        return _JOB_ROLES[name]
    words = _word_list(command)
    w = set(words)
    first = words[0] if words else ""
    # A read first, by the policy or by its verb (read_fov, check_server), so no read gets an acting role. Whether it
    # acts is still the policy's call (descriptors), so a read_ command the policy does not know stays acting.
    if is_read_only(dev_class, command) or first in QUERY_VERBS:
        if w & _STAGE:
            return "stage.read"
        if "data" in w and "image" in w:  # such as get_image_data
            return "data.read"
        if w & (_FOV | _FOCUS | {"stigmator", "stigmation"}) or (w & {"shift", "tilt"} and w & {"image", "beam"}):
            return "optics.read"
        return "setting.read"
    if "unblank" in w:
        return "beam.unblank"
    # Before the stops: clearing a stop latch is no stop, and stop_all must never call a server's stop.
    if w & _CLEARS and w & STOP_VERBS:
        return "stop.clear"
    if first not in SET_VERBS and (w & _CONNECT or w & _SERVER):  # a setter word wins: set_skills_service sets
        return "connection"
    if is_safe_stop(command, probe=probe):
        if "blank" in w or {"close", "shutter"} <= w or (words and words[-1] == "off" and w & _BEAM_OFF):
            return "beam.blank"
        if w & RETREAT_VERBS:
            return "probe.retract"
        return "safe_stop"
    if words and words[0].startswith("acquire"):
        if w & _SPECTRUM:
            return "acquire.spectrum"
        if w & _IMAGE:
            return "acquire.image"
        return "acquire.other"
    if w & _CALIBRATE:
        return "calibration"
    if "register" in w:
        return "data.write" if w & _STORED else "connection"
    if words and words[0] in _ANALYSE:
        return "data.write"
    if words and words[0] in _INIT and w & _DETECTOR:
        return "detector.setup"
    if "feedback" in w:
        return "probe.feedback"
    if words and words[0] in ("measure", "correct") and (w & ABERRATION_WORDS or any(_ABERRATION.match(x) for x in w)):
        return "optics.aberration"
    if ("shift" in w and w & {"image", "beam"}) or (words and words[0] == "aim"):
        return "optics.shift"
    if ("place" in w and "beam" in w) or ("probe" in w and w & (_MOVE | {"place"})):
        return "beam.place"
    if "indent" in w:
        return "acquire.other"
    if w & PROBE_WORDS and not w & {"abort", "stop"}:
        return "probe.approach"
    if w & _HANDLE:
        return "sample.handle"
    if w & _MOVE and (w & _STAGE or len(w) == 1):
        return "stage.move"
    if w & _FOCUS:
        return "optics.focus"
    if w & _FOV or ("scan" in w and "size" in w):
        return "optics.fov"
    if words and words[0] == "set":
        return "stage.move" if "stage" in w else "setting.set"
    if words and words[0] in _SWITCH:
        return "setting.set"
    return "other"


# Roles of commands that change a setting the device can report; the MCP bridge reads each back after the call
# (``asyncroscopy.mcp.readback``). A command of these roles with no argument (auto_focus) is a routine and is skipped.
SETTER_ROLES = frozenset({"setting.set", "optics.fov", "optics.focus", "optics.shift"})
# Roles of commands that change state the bridge does not yet compare with a request (no value, or several): their
# reply says the change is not verified, so an agent reads the state before it acquires.
UNCOMPARED_ROLES = frozenset({"beam.blank", "beam.unblank", "stage.move"})
# First words of a command that reads one setting (get_fov reads what set_fov changes).
READ_VERBS = frozenset({"get", "read"})
# First words of a command that writes exactly the value it is given, so read-back compares the two: set_image_shift
# does; aim_image_shift takes a stage position for the same setting and is not compared.
SET_VERBS = frozenset({"set"})
# First words of a command the rules give a read role: the readers, and a check (check_server).
QUERY_VERBS = READ_VERBS | {"check"}
# The rest of the name of a command that reads the whole device state as a JSON object (get_parameters, get_state).
STATE_WORDS = frozenset({"parameters", "params", "state", "status", "settings", "config", "configuration"})


def subject(command: str) -> list[str]:
    """The words a command acts on, without its first verb: set_column_valves and get_column_valves give ["column", "valves"]."""
    return _word_list(command)[1:]
