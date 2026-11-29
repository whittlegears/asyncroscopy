"""Whether a beam current may be used for a dose budget: one rule for every job (Tuner, Mapper).

A microscope reports its current in ``get_parameters`` as ``beam_current_pa`` with
``beam_current_source`` ("measured" from the fluorescent screen, or "default": an assumed
nominal value) and, when measured, ``beam_current_age_s``. On a simulated stack any
current the twin reports is usable. On hardware:

* a missing ``beam_current_source`` counts as "default" (a backend that does not say where
  its number came from has not measured it);
* a "default" current is refused: a dose budget computed from an assumed current is not a
  budget;
* a measured current is refused when it reports no age, or is older than ``max_age_s``;
* a current that is not a finite number > 0 is refused everywhere (it would make every
  dose zero and so pass any budget).

``DEFAULT_MAX_BEAM_CURRENT_AGE_S`` is 15 minutes. The gun's emission drifts: a cold FEG's
(X-CFEG) falls steadily between flashes, and a Schottky FEG's (X-FEG) wanders more slowly.
A screen reading older than a quarter of an hour is not evidence of the current now. The
AutoScript backend already drops its reading when anything that sets the current changes
(monochromator focus, spot size, apertures, optical mode, high tension), so the age limit
only has to cover drift. Lengthen it per device (``max_beam_current_age_s``) once first
light has measured how far this gun drifts in that time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_MAX_BEAM_CURRENT_AGE_S = 900.0
# The Mapper's start check and the map signal check (beam_path_shut, beam_path_open): the get_parameters
# readings on the beam's path to a scanning detector: the value that lets the beam through
# (AutoScript's words, compared without case) and what to say when another value is read. Any other value blocks:
# the column valves are also "NotAllowed" (closed, and the vacuum forbids opening them).
BEAM_PATH = {
    "column_valves": ("opened", "the column valves are {}, so no beam reaches the sample: open them (set_column_valves 'open')"),
    "beam_stopper": ("retracted", "the beam stopper is {}, so no beam reaches the sample: retract it (set_beam_stopper)"),
    "is_accelerator_on": ("true", "the accelerator is off (is_accelerator_on {}), so there is no beam"),
    "screen": ("retracted", "the fluorescent screen is {}, so no beam reaches the scanning detectors: retract it (set_screen 'retracted')"),
}


# What blocks the beam path when the config (beam_path.blocked_when) gives nothing: {key of the state reading: rule}.
# Only column valves that are not opened, in AutoScript's words (the twin uses them too): "Closed", or "NotAllowed"
# (closed, and the vacuum interlock forbids opening them). They stop the beam above the sample, so every detector sees
# noise. A rule that depends on the detector (a screen, a beam stopper) goes in the config, limited with "tools", once
# a person who knows the instrument confirms which detectors it shadows.
BEAM_PATH_BLOCKS: dict[str, dict] = {
    "column_valves": {"open_when": ["opened"], "reason": "column valves that are not opened stop the beam above the sample"},
}
# The command whose JSON reply is the state reading, when beam_path.state_command gives none.
BEAM_PATH_STATE_COMMAND = "get_parameters"
RULE_LISTS = ("values", "open_when")  # a rule has one: the readings that block, or the only readings that do not


def beam_path_rules(raw) -> dict[str, dict]:
    """blocked_when, checked: each key's rule as {"values" or "open_when", "reason", "remedy", "tools"}; a rule may be
    only its list of values. ``values``: the readings that block. ``open_when``: the readings that let the beam
    through, so any other reading blocks (for a device with more than one closed state). ``tools``: the Class.command
    or tool-name globs it is limited to (none: every acquisition)."""
    form = "[values] or {values or open_when, reason, remedy, tools}"
    if not isinstance(raw, dict):
        raise ValueError(f"blocked_when is {{key of the state reading: {form}}}, got {raw!r}")
    rules = {}
    for key, rule in raw.items():
        rule = {"values": rule} if isinstance(rule, (list, tuple)) else rule
        given = [k for k in RULE_LISTS if isinstance(rule, dict) and k in rule]
        if not isinstance(rule, dict) or set(rule) - {*RULE_LISTS, "reason", "remedy", "tools"} or len(given) != 1 \
                or not isinstance(rule[given[0]], (list, tuple)):
            raise ValueError(f"blocked_when.{key} is {form}, with one of values and open_when; got {rule!r}")
        rules[str(key)] = {given[0]: list(rule[given[0]]), "reason": rule.get("reason"), "remedy": rule.get("remedy"),
                           "tools": list(rule.get("tools") or [])}
    return rules


def _word(value) -> str:
    return str(value).strip().lower()


def beam_path_blocked(parameters: dict, blocked_when: dict | None = None) -> str | None:
    """Why the beam path is blocked, from a state reading such as ``get_parameters``, or None.

    ``blocked_when``: rules as ``beam_path_rules`` takes them (a reading in ``values`` blocks, and so does one not in
    ``open_when``), compared without case (a JSON true or false as "true" or "false"); ``BEAM_PATH_BLOCKS`` when
    None. A reading without any of the keys is not judged. A key present but empty (JSON null) blocks under an
    ``open_when`` rule: an unknown state is not an open one.
    """
    for key, rule in beam_path_rules(BEAM_PATH_BLOCKS if blocked_when is None else blocked_when).items():
        if key not in parameters:
            continue
        found = parameters[key]
        if found is None:
            if "open_when" not in rule:
                continue
            text = f"{key.replace('_', ' ')}: the state reading has it empty (null), so it is not known to be open"
            return f"{text}; {rule['remedy']}" if rule["remedy"] else text
        word = _word(found)
        if word in {_word(v) for v in rule.get("values", [])} or ("open_when" in rule and word not in {_word(v) for v in rule["open_when"]}):
            text = f"{key.replace('_', ' ')} {str(found).strip()}: {rule['reason'] or 'the state reading says the beam path is blocked'}"
            return f"{text}; {rule['remedy']}" if rule["remedy"] else text
    return None


def beam_path_shut(parameters: dict) -> str | None:
    """Why a reading of BEAM_PATH does not let the beam through, from ``get_parameters``, or None. The Mapper's start
    check and the map's signal check (after a dark tile) use it: it judges each reading the reply has, and any value
    but the open one is shut.

    Each reading of BEAM_PATH that the reply has is judged; one it does not have is not. Closed column valves or an
    inserted screen make every frame black, and a map would spend hours recording nothing.
    """
    for name, (through, why) in BEAM_PATH.items():
        if name in parameters and str(parameters[name]).strip().lower() != through:
            return why.format(str(parameters[name]).strip())
    return None


def beam_path_unread(parameters: dict) -> list[str]:
    """The readings of BEAM_PATH that ``parameters`` does not have, so were not judged."""
    return [name for name in BEAM_PATH if name not in parameters]


def beam_path_open(parameters: dict) -> bool:
    """True only when the reply has every reading of BEAM_PATH and each lets the beam through. A backend that does not
    report one (AutoScript reports no screen) cannot say the path is open."""
    return all(name in parameters for name in BEAM_PATH) and beam_path_shut(parameters) is None
# The current a microscope assumes until it has measured one.
DEFAULT_BEAM_CURRENT_PA = 50.0


class BeamCurrentRefused(ValueError):
    """The reported current may not be used for a dose budget on this stack; the message says why."""


@dataclass(frozen=True)
class BeamCurrent:
    pa: float
    source: str  # "measured" or "default"
    age_s: float | None
    simulated: bool
    refused: str | None  # why it may not be used for a dose budget, or None when it may

    def estimate(self) -> dict:
        """The fields a job's estimate reports about the current it used."""
        out = {"beam_current_pa": self.pa, "beam_current_source": self.source}
        if self.age_s is not None:
            out["beam_current_age_s"] = self.age_s
        if self.refused:
            out["beam_current_reason"] = self.refused
        return out


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def beam_current(parameters: dict, simulated: bool, max_age_s: float = DEFAULT_MAX_BEAM_CURRENT_AGE_S, default_pa: float = DEFAULT_BEAM_CURRENT_PA) -> BeamCurrent:
    """The current a dose estimate should use, and (in ``refused``) why a budget may not rely on it."""
    parameters = parameters if isinstance(parameters, dict) else {}
    reported = _number(parameters.get("beam_current_pa"))
    age = _number(parameters.get("beam_current_age_s"))
    if "beam_current_pa" not in parameters or parameters.get("beam_current_pa") is None:
        pa, source = float(default_pa), "default"
        refused = f"the microscope reports no beam_current_pa; {default_pa:g} pA is assumed"
    else:
        pa = reported if reported is not None else float("nan")
        source = "measured" if parameters.get("beam_current_source") == "measured" else "default"
        refused = None
        if source == "default":
            refused = parameters.get("beam_current_reason") or (
                "the microscope reports an assumed current" if "beam_current_source" in parameters
                else "the microscope does not say the current was measured (no beam_current_source)"
            )
    if not (math.isfinite(pa) and pa > 0):
        # Never usable, simulated or not, because a zero or negative current makes every dose zero.
        return BeamCurrent(pa, source, age, simulated, f"beam_current_pa {parameters.get('beam_current_pa')!r} is not a current > 0")
    if simulated:
        return BeamCurrent(pa, source, age, simulated, None)
    if refused is None:
        if age is None:
            refused = "the measured current reports no age (beam_current_age_s), so it cannot be shown to be current"
        elif age < 0 or age > float(max_age_s):
            refused = f"the screen-current measurement is {age:g} s old, beyond the {float(max_age_s):g} s this stack accepts"
    return BeamCurrent(pa, source, age, simulated, refused)


def usable_beam_current(parameters: dict, simulated: bool, max_age_s: float = DEFAULT_MAX_BEAM_CURRENT_AGE_S, default_pa: float = DEFAULT_BEAM_CURRENT_PA) -> BeamCurrent:
    """The current, for a dose budget; raises ``BeamCurrentRefused`` with the reason when it may not be used."""
    current = beam_current(parameters, simulated, max_age_s, default_pa)
    if current.refused:
        what = "is assumed" if current.source == "default" else "cannot be used for a dose budget"
        raise BeamCurrentRefused(
            f"the beam current {what} ({current.pa:g} pA, {current.source}): {current.refused}. "
            "Insert the screen, call get_screen_current, retract the screen, then reserve again"
        )
    return current


# How far the current may rise between reserve and start before the dose budget no longer holds.
START_CURRENT_TOLERANCE = 0.05


def check_current_at_start(parameters: dict, simulated: bool, budgeted_pa: float | None, max_age_s: float = DEFAULT_MAX_BEAM_CURRENT_AGE_S, default_pa: float = DEFAULT_BEAM_CURRENT_PA) -> BeamCurrent:
    """The current, checked again when a job with a dose budget starts or resumes; raises ``BeamCurrentRefused``.

    The start may come long after the reserve: the current must still be usable for a budget, and no more
    than ``START_CURRENT_TOLERANCE`` above ``budgeted_pa``, the current the budget was checked with.
    """
    current = usable_beam_current(parameters, simulated, max_age_s, default_pa)
    budgeted = _number(budgeted_pa)
    if budgeted is None or budgeted <= 0:
        raise BeamCurrentRefused(f"the reservation does not say which beam current its dose budget was checked with ({budgeted_pa!r}); reserve again")
    if current.pa > budgeted * (1 + START_CURRENT_TOLERANCE):
        raise BeamCurrentRefused(f"the beam current is now {current.pa:g} pA, above the {budgeted:g} pA the dose budget was checked with; reserve again")
    return current
