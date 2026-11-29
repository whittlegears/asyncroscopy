"""The name rules: which commands count as high risk, and which only an operator may call.

These rules are the fallback. The MCP server first takes what the MCP config says
(``mcp.safety.risk``) and then what a device declares for its own commands (``risk``,
``operator_only``, ``stop``, ``routine`` in its ``action_hints``; ``asyncroscopy.mcp.descriptors``);
only a command its device declares nothing for is decided here, and the server lists those at
startup. Unknown is high.

Risk is decided by ``Class.command`` patterns, first match wins:

1. the deployment's own patterns (the MCP config's ``safety.risk``), so a
   team can mark e.g. ``Opentrons.get_tip`` high or ``MyStage.jog`` high;
2. safe-stop commands, always low: an agent must always be able to
   abort, stop, retract, switch off or close a shutter. This is an allow-list,
   like the rest of the policy: a command's name (split on "_" and CamelCase)
   has exactly one stop verb (STOP_VERBS, RETREAT_VERBS, or "off" as the last
   word) and every other word is something that verb may stop (STOP_OBJECTS;
   MOTION_OBJECTS too after abort/stop/halt/pause; a named RETREAT_OBJECTS word
   for retract/withdraw (a bare one only on a probe device, ``is_probe_device``:
   a syringe pump's withdraw aspirates), a named DISENGAGE_OBJECTS word for disengage, and an
   OFF_OBJECTS word before "off"), or it is a stop pair (STOP_PAIRS) with only
   STOP_OBJECTS beside it; "beam stop" is the beamstop, not a stop. So ``stop_scan``,
   ``AbortScan``, ``abort_approach``, ``beam_off`` and ``shutter_close`` are
   low; ``Off``, ``brake_off``, ``vacuum_off``, ``disengage_motor``,
   ``retract_shutter``, ``BeamStopMove``, ``stop_retract``, ``retract_approach``
   and ``estop_ack`` are not. Mark other stops low with ``mcp.safety.risk``;
3. the job-envelope verbs other than ``start``, low on devices that implement
   the envelope (the MCP server knows which those are);
4. Tango's ``State`` and ``Status``, and the read-only naming convention of
   this code base (``get_*``, ``list_*``), plus, on a device that acquires
   scanned images, a few STEM commands that neither move hardware nor expose
   the sample (STEM_LOW);
5. everything else is high: a new or renamed command counts as high (token
   auth needs the operate role for it, and a job's dry run records it).

The convention in (4) is a promise instrument authors keep: a command named
``get_...`` or ``list_...`` must not move or change anything (an SPM
``get_image`` that scans the tip breaks it). Name commands that act
otherwise, or list them as high in ``safety.risk``.
"""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from typing import Iterable

from asyncroscopy.core.names import ENVELOPE_VERBS

# A safe stop is recognised by an allow-list, and anything else is high like any unknown name.
# It needs exactly one stop verb, and every other word must be an object that verb may take.
STOP_VERBS = frozenset({"abort", "stop", "halt", "pause", "estop"})  # may also stop a motion or a job
RETREAT_VERBS = frozenset({"retract", "withdraw", "disengage"})  # move away from the sample, and take hardware objects only
STOP_OBJECTS = frozenset({
    "beam", "emission", "lamp", "light", "laser", "shutter", "gun", "filament", "hv",
    "tip", "probe", "stage", "all", "x", "y", "z", "xy", "xyz", "motor", "motors", "now",
    "indenter", "head", "objective", "robot", "xray", "source",
})
# What retract or withdraw may move away from the sample. It must name one, because a bare
# Retract lifts the tip on an SPM but a syringe pump's Withdraw aspirates.
# A bare one or "retract_now" is low only on a probe device. See is_probe_device.
# retract_shutter opens a beam path, retract_stage or retract_robot moves an axis or an arm,
# and retract_screen uncovers the detectors.
RETREAT_OBJECTS = frozenset({"tip", "probe", "head", "z", "indenter", "objective", "needle", "now"})
# Words that make a device a probe instrument, where a bare retract or withdraw lifts the probe off the sample.
PROBE_WORDS = frozenset({"approach", "engage", "indent"})
# Words that make a device an aberration corrector (is_corrector_device).
ABERRATION_WORDS = frozenset({"aberration", "aberrations"})
# What "disengage" may take. It must name one, because disengage_motor or a bare Disengage can free an axis.
DISENGAGE_OBJECTS = frozenset({"tip", "probe", "head"})
# What "off" may switch off, which is a source of energy. "stage_off", "z_off" and "shutter_off" are not stops.
# A shutter without power may open, so close it with close_shutter.
OFF_OBJECTS = frozenset({"beam", "emission", "lamp", "light", "led", "illumination", "laser", "gun", "filament", "hv", "xray", "source"})
MOTION_OBJECTS = frozenset({"approach", "move", "motion", "movement", "scan", "scanning", "acquisition", "acquire", "job", "run", "travel", "focus", "autofocus", "live", "indent", "imaging", "exposure", "protocol"})
STOP_PAIRS = (frozenset({"close", "shutter"}), frozenset({"blank", "beam"}), frozenset({"safe", "state"}))
# "emergency" qualifies a stop verb, as in emergency_stop, and is never one by itself.
MODIFIERS = frozenset({"emergency"})

ENVELOPE_LOW = ("reserve", "job_status", "results", "release", "renew_lease")

DEFAULT_RISK: list[tuple[str, str]] = [
    # Read-only by naming convention.
    ("*.get_*", "low"),
    ("*.list_*", "low"),
    ("*.ping", "low"),
    ("*.state", "low"),
    ("*.status", "low"),
]
# STEM settings that neither move hardware nor expose the sample. They are low only on a device that
# acquires scanned images, since on an optical microscope set_defocus drives the objective.
# place_beam is left out because with the beam unblanked it parks the probe on one spot.
STEM_LOW = frozenset({"set_fov", "set_defocus"})

# Never offered on the agent endpoint, whatever the config says. These are Tango's own admin commands,
# which no device declares. Restarting a device resets its state.
# A device declares anything else it keeps from agents itself, by passing operator_only=True to command.
OPERATOR_ONLY: list[str] = [
    "*.init",
    "*.kill",
    "*.restartserver",
]


def _key(dev_class: str, command: str) -> str:
    return f"{dev_class}.{command}".lower()


def _word_list(name: str) -> list[str]:
    """Lower-case words of a command name: "AbortScan" and "abort_scan" both give ["abort", "scan"]."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return [w for w in re.split(r"[_\W]+", spaced.lower()) if w]


def looks_like_stop(command: str) -> bool:
    """A name with a stop word in it: if it is still high, the author probably meant it as a stop."""
    return bool(set(_word_list(command)) & (STOP_VERBS | RETREAT_VERBS | {"off", "unload", "park", "estop", "cancel", "shutdown", "close", "blank", "lift", "safe"}))


def is_safe_stop(command: str, probe: bool = False) -> bool:
    """Exactly one stop verb and nothing else but what it may stop (see STOP_OBJECTS), or a stop pair.

    "off" counts only as the last word (beam_off, lamp_off); "off_axis" and "kick_off" are not stops.
    A bare retract or withdraw counts only on a probe device (``probe``; see ``is_probe_device``).
    """
    ordered = [w for w in _word_list(command) if w not in MODIFIERS]
    # "beam" then "stop" names the beamstop, so the two count as one noun.
    for i in range(len(ordered) - 1, 0, -1):
        if ordered[i - 1] == "beam" and ordered[i] == "stop":
            ordered[i - 1:i + 1] = ["beamstop"]
    words = set(ordered)
    if not ordered:
        return False
    for pair in STOP_PAIRS:
        if pair <= words:
            return words - pair <= STOP_OBJECTS
    verbs = [w for w in ordered if w in STOP_VERBS | RETREAT_VERBS or w == "off"]
    if len(verbs) != 1 or (verbs[0] == "off" and ordered[-1] != "off"):
        return False
    verb_at = ordered.index(verbs[0])
    before, after = set(ordered[:verb_at]), set(ordered[verb_at + 1:])
    # A motion is stopped only when it follows the verb. "abort_approach" stops and "approach_stop" approaches.
    if verbs[0] == "off":  # a bare Off cuts power, and on a stage that drops holding torque
        return bool(before) and before <= OFF_OBJECTS
    if verbs[0] == "disengage":
        return bool(before | after) and (before | after) <= DISENGAGE_OBJECTS
    if verbs[0] in RETREAT_VERBS:
        named = (before | after) - {"now"}
        return (bool(named) or probe) and (before | after) <= RETREAT_OBJECTS
    allowed_after = STOP_OBJECTS | (MOTION_OBJECTS if verbs[0] in STOP_VERBS else frozenset())
    return before <= STOP_OBJECTS and after <= allowed_after


def check_overrides(overrides: dict[str, str] | None) -> dict[str, str]:
    """A deployment's risk patterns with their levels lower-cased; any level but low or high is refused.

    A typo such as "Hgih" must not quietly make a command unheld.
    """
    checked = {}
    for pattern, level in (overrides or {}).items():
        normalised = str(level).strip().lower()
        if normalised not in ("low", "high"):
            raise ValueError(f"risk level for {pattern!r} must be 'low' or 'high', got {level!r}")
        checked[pattern] = normalised
    return checked


def risk_of(dev_class: str, command: str, overrides: dict[str, str] | None = None, envelope: bool = False, stem: bool = False, probe: bool = False) -> str:
    """"low" or "high" for one command. ``envelope``: the device implements the job envelope;
    ``stem``: it acquires scanned images (see ``is_stem_device``); ``probe``: it approaches a sample
    with a probe, so a bare retract lifts it away (see ``is_probe_device``)."""
    key = _key(dev_class, command)
    matched = [level for pattern, level in check_overrides(overrides).items() if fnmatchcase(key, pattern.lower())]
    if matched:  # overrides that disagree never lower a command
        return "high" if "high" in matched else matched[0]
    name = command.lower()
    if is_safe_stop(command, probe=probe):
        return "low"
    if envelope and name in ENVELOPE_LOW:
        return "low"
    if stem and name in STEM_LOW:
        return "low"
    for pattern, level in DEFAULT_RISK:
        if fnmatchcase(key, pattern):
            return level
    return "high"


READ_ONLY_NAMES = frozenset({"state", "status", "ping"})
READ_ONLY_PREFIXES = ("get_", "list_")


def is_read_only(dev_class: str, command: str, overrides: dict[str, str] | None = None) -> bool:
    """True when the policy counts ``command`` as a pure read: the naming convention of (4) above
    (``get_*``, ``list_*``, ``State``, ``Status``, ``ping``) and no deployment pattern marks it high.

    Low risk is not the same thing: a safe stop (``blank_beam``) or a STEM_LOW setting is low but
    writes. A dry run passes a command through only when this is true (jobs/recording_proxy.py).
    """
    name = command.lower()
    if not (name in READ_ONLY_NAMES or name.startswith(READ_ONLY_PREFIXES)):
        return False
    key = _key(dev_class, command)
    return not any(level == "high" for pattern, level in check_overrides(overrides).items() if fnmatchcase(key, pattern.lower()))


def check_auto_routine(raw: object, where: str = "auto_routine") -> dict[str, list[str]]:
    """``raw`` checked as an auto-routine mapping (the MCP config's ``mcp.safety.auto_routine``): {device kind
    ("stem", "probe", "envelope"): [command globs], "tools": [tool-name or "Class.command" globs]}. Anything
    else raises ValueError: a typo must not quietly hold, or run, a whole instrument's commands."""
    kinds = ("stem", "probe", "envelope", "tools")
    if not isinstance(raw, dict) or not all(k in kinds for k in raw):
        raise ValueError(f"{where}: auto_routine must map {', '.join(kinds)} to lists of command globs, not {raw!r}")
    checked = {}
    for kind, patterns in raw.items():
        if not isinstance(patterns, list) or not all(isinstance(p, str) and p.strip() for p in patterns):
            raise ValueError(f"{where}: auto_routine.{kind} must be a list of command globs")
        checked[kind] = [p.strip() for p in patterns]
    return checked


def is_stem_device(command_names: Iterable[str]) -> bool:
    """True for an electron microscope: it scans images and blanks a beam, so the STEM_LOW
    commands are beam settings. An AFM's acquire_scanned_image alone does not count."""
    return {"acquire_scanned_image", "blank_beam"} <= {c.lower() for c in command_names}


def is_probe_device(command_names: Iterable[str]) -> bool:
    """True for a device that brings a probe to the sample (an SPM's approach, an indenter's indent):
    there a bare retract or withdraw lifts it away. A syringe pump's withdraw does not count."""
    return any(set(_word_list(str(c))) & PROBE_WORDS for c in command_names)


def is_corrector_device(command_names: Iterable[str]) -> bool:
    """True for an aberration corrector: a command corrects or sets aberrations (correct_aberration,
    set_aberrations_coeff_sim), whatever the device class is called."""
    return any(set(w[1:]) & ABERRATION_WORDS and w[0] in ("correct", "set") for w in (_word_list(str(c)) for c in command_names) if w)


def is_envelope_device(command_names: Iterable[str]) -> bool:
    """True when a device exposes the whole job envelope (reserve ... release)."""
    return ENVELOPE_VERBS <= {c.lower() for c in command_names}


def operator_only(dev_class: str, command: str) -> bool:
    key = _key(dev_class, command)
    return any(fnmatchcase(key, pattern) for pattern in OPERATOR_ONLY)


def hard_blocked(dev_class: str, command: str) -> bool:
    """Never run, whatever a person sets: Tango's admin commands (OPERATOR_ONLY) and Disconnect, after which even the
    e-stop cannot blank the beam."""
    return operator_only(dev_class, command) or _key(dev_class, command).endswith(".disconnect")


COMMAND_SELECTORS = {"@acts": "every command that changes something", "@high": "every high-risk command"}
# Keys that select devices by what discovery found they are, not by class name: {"@corrector": ["@high"]} holds the
# high-risk commands of every aberration corrector, whatever its class is called (DeviceInfo.kinds).
DEVICE_KIND_KEYS = {"@stem": "scans images and blanks a beam", "@probe": "brings a probe to the sample",
                    "@envelope": "runs jobs", "@corrector": "corrects aberrations"}


def check_command_entries(raw: object, where: str = "needs_approval") -> dict[str, list[str]]:
    """``raw`` checked as {Tango class, "*" or a device kind (DEVICE_KIND_KEYS): [entry, ...]}, an entry being a command
    name, a "Class.command" glob or a selector (COMMAND_SELECTORS) that takes what each command is from its declaration.
    Anything else raises ValueError, so a typo never quietly runs what it meant to hold."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must map Tango classes (or \"*\") to lists of commands, not {raw!r}")
    checked = {}
    for dev_class, entries in raw.items():
        if not isinstance(entries, list) or not all(isinstance(e, str) and e.strip() for e in entries):
            raise ValueError(f"{where}.{dev_class} must be a list of command names, globs or selectors")
        if str(dev_class).startswith("@") and dev_class not in DEVICE_KIND_KEYS:
            raise ValueError(f"{where}: unknown device kind {dev_class!r}; known: {', '.join(DEVICE_KIND_KEYS)}")
        unknown = [e for e in entries if e.strip().startswith("@") and e.strip() not in COMMAND_SELECTORS]
        if unknown:
            raise ValueError(f"{where}.{dev_class}: unknown selector(s) {unknown}; known: {', '.join(COMMAND_SELECTORS)}")
        checked[str(dev_class)] = [e.strip() for e in entries]
    return checked


def names_command(rules: dict[str, list[str]], dev_class: str, command: str, acts: bool = True, risk: str = "high",
                  kinds: Iterable[str] = ()) -> bool:
    """Whether {class, "*" or "@kind": [entries]} names this command: by name, by "Class.command" glob, or by a
    selector matching what the command is (``acts``, ``risk``, as the server decided them from the declarations).
    ``kinds``: the device's kinds (DeviceInfo.kinds), which select the "@kind" keys."""
    qualified = f"{dev_class}.{command}"
    for entry in [*rules.get("*", []), *rules.get(dev_class, []), *(e for k in kinds for e in rules.get(f"@{k}", []))]:
        if entry == "@acts" and acts or entry == "@high" and risk == "high":
            return True
        if not entry.startswith("@") and (fnmatchcase(command, entry) or fnmatchcase(qualified, entry)):
            return True
    return False
