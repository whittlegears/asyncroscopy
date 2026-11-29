"""One home for the names every layer shares: tool names, HTTP headers, job envelope verbs and states,
data-key patterns, the canonical action roles, and the default endpoint addresses.

Nothing here imports anything outside the standard library.
"""

from __future__ import annotations

import re

# endpoints and headers
DEFAULT_MCP_URL = "http://127.0.0.1:8000/mcp"
DEFAULT_ANALYSIS_URL = "http://127.0.0.1:8003/mcp"
# Who is calling and which agent run the call belongs to. With mcp.auth the token's subject replaces the caller.
# Agents send both with every call, and run_job uses them to find a held start again.
# HTTP header names ignore case, and servers read them lower-cased.
CALLER_HEADER = "X-Asyncroscopy-Caller"
RUN_HEADER = "X-Asyncroscopy-Run"


endpoint_url_names = ("operator", "agent_server", "workflow_operator", "tiled", "analysis")


def endpoint_urls(raw: dict | None = None, where: str = "urls") -> dict[str, str | None]:
    """Every name in ``endpoint_url_names`` with its URL from ``raw`` (empty is null); any other name is refused."""
    raw = dict(raw or {})
    unknown = sorted(set(raw) - set(endpoint_url_names))
    if unknown:
        raise ValueError(f"{where}: unknown {unknown}; the names are {', '.join(endpoint_url_names)}")
    return {name: raw.get(name) or None for name in endpoint_url_names}


def devices_of_kind(endpoint_info: dict, kind: str) -> list[str]:
    """The tool prefixes endpoint_info's device_kinds gives ``kind`` (stem, probe, envelope, map, stage)."""
    return sorted(prefix for prefix, kinds in (endpoint_info.get("device_kinds") or {}).items() if kind in (kinds or []))


# The agent graphs one request can name, besides the swarm the agent MCP server runs by default.
AGENT_GRAPHS = ("mapping", "general", "team")


def tool_name(prefix: str, command: str) -> str:
    """The MCP tool name of a device command: ``<prefix>_<command>`` with "/" and "-" made "_"."""
    return f"{prefix}_{command}".replace("/", "_").replace("-", "_")


# the job envelope
# A device that implements every one of these runs jobs.
ENVELOPE_VERBS = frozenset({"reserve", "start", "job_status", "abort", "results", "release"})
# Job states. A worker owns a job in RUNNING_JOB_STATES. ACTIVE_JOB_STATES adds a reservation
WORKER_STOP_S = 60.0  # a job device's delete_device waits this long for its workers' on_stop, and a launcher gives it as long to exit
# not yet started. FINISHED_JOB_STATES never change again.
RUNNING_JOB_STATES = frozenset({"queued", "running", "aborting", "paused_suspended", "paused"})
ACTIVE_JOB_STATES = RUNNING_JOB_STATES | {"reserved"}
FINISHED_JOB_STATES = frozenset({"done", "failed", "aborted"})

# data keys
# File types the DATA device registers with Tiled. An acquisition's result is a key ending in one.
REGISTRABLE_SUFFIXES = (".h5", ".hdf5", ".hdf", ".nxs", ".tif", ".tiff")
_SUFFIXES = "|".join(sorted((re.escape(s[1:]) for s in REGISTRABLE_SUFFIXES), key=len, reverse=True))
# A data key inside free text, such as a tool reply or a model's answer.
DATA_KEY_IN_TEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.]*\.(?:" + _SUFFIXES + r")" + r"(?![A-Za-z0-9_])")
# A whole string that is a data key. It may name a folder, as in "run_1/tile_0003.h5".
_DATA_KEY = re.compile(r"^[\w.\-/]+\.(?:" + _SUFFIXES + r")$", re.IGNORECASE)


def is_data_key(text: str) -> bool:
    """True when ``text`` (stripped) is one data key and nothing else."""
    return bool(_DATA_KEY.match(text.strip()))


# canonical action roles
# The Tango attribute where a device describes its commands as JSON. See asyncroscopy.utils.commands.
ACTION_HINTS = "action_hints"

# What a tool with each role does, as shown in the action space and the docs.
# Add a role only when a controller needs to tell two tools apart that these lump together.
ROLES: dict[str, str] = {
    "stage.move": "move the sample stage (all axes, or one)",
    "stage.read": "read the stage position",
    "beam.blank": "stop the probe beam (electrons, laser, X-rays) reaching the sample",
    "beam.unblank": "let the probe beam reach the sample",
    "beam.place": "park the beam or probe on one point of the field of view",
    "optics.focus": "set the focus or defocus, or run an autofocus",
    "optics.fov": "set the field of view (scan size, magnification)",
    "optics.shift": "move the image or beam with a deflector (image shift), the stage staying put",
    "optics.aberration": "measure or correct the lens aberrations",
    "optics.read": "read the optics state (field of view, focus, image shift, stigmator, beam tilt)",
    "acquire.image": "acquire (take) a 2-D image; returns a data key",
    "acquire.spectrum": "acquire (take) a 1-D spectrum or curve; returns a data key",
    "acquire.other": "acquire anything else (a value, a 4-D dataset, an indent)",
    "detector.setup": "prepare or initialize a detector before it acquires",
    "probe.approach": "bring a probe (tip, indenter) onto the sample",
    "probe.retract": "lift a probe off the sample",
    "probe.feedback": "switch a probe's feedback loop on or off",
    "sample.handle": "pick up, move or dispense with a handling robot (tips, liquids, samples)",
    "job.run": "run a whole job in one call (reserve, start, wait)",
    "job.reserve": "check a job plan and hold the device",
    "job.revise": "replace the plan of a reserved job before it starts",
    "job.hold": "hold a device for a job, or renew the hold or lease",
    "job.start": "start a reserved job",
    "job.step": "run one step of a job on the instrument (for the job device)",
    "job.status": "read a job's state, or wait for it",
    "job.abort": "stop a running job, leaving the instrument safe",
    "job.results": "read a finished job's results",
    "job.release": "free a reserved job device",
    "safe_stop": "stop or switch off something (always low risk)",
    "stop.clear": "release a latched stop so the device runs again",
    "calibration": "measure a calibration (beam current, scan frame)",
    "connection": "connect, disconnect or resync hardware, or start or stop a supporting server",
    "setting.read": "read a setting or the instrument's status",
    "setting.set": "change a setting",
    "data.read": "read stored data (by key)",
    "data.write": "add to stored data (register files, save an analysis result)",
    "other": "anything the rules do not place",
}
# Roles whose commands stop something; they are never held. stop_all (mcp/components/estop.py) calls, of the commands
# that take no argument, every beam.blank, a probe device's probe.retract, a job device's abort_all, and any command
# declared stop=True; a safe_stop command without that declaration is not called.
STOP_ROLES = frozenset({"beam.blank", "probe.retract", "safe_stop"})
# Roles whose commands only observe. A command declared with one of these changes nothing.
READ_ROLES = frozenset({"stage.read", "optics.read", "setting.read", "data.read", "job.status", "job.results"})

# Tango error reasons that say this command cannot serve the request, so another tool with the same role can. A device
# raises them with tango.Except.throw_exception(<constant>, ...), and the MCP server then names those tools in the error
# (components/capabilities.py). Only these qualify: a guard (a lock, a writes-off switch, a busy state, a range check)
# must use another reason, so that it never points to a way around itself.
UNKNOWN_DETECTOR = "UnknownDetector"  # no such detector on this device
UNSUPPORTED_COMMAND = "UnsupportedCommand"  # this backend cannot run the command
DEVICE_NOT_CONFIGURED = "DeviceNotConfigured"  # the device this command needs is not configured
WRONG_TOOL_REASONS = frozenset({UNKNOWN_DETECTOR, UNSUPPORTED_COMMAND, DEVICE_NOT_CONFIGURED})
# A device without these reasons (an older server) fails with PyTango's PYTHON_ERROR_REASON and the Python error first in
# its text. These errors can mean a name or part was not found ("'NoneType' object has no attribute 'exposure_time'" for a
# detector that is not configured), but also a lost connection, so the server names the other tools only as a maybe.
# ValueError, the usual argument or range check, and PermissionError do not qualify.
PYTHON_ERROR_REASON = "PyDs_PythonError"
WRONG_TOOL_PYTHON_ERRORS = frozenset({"AttributeError", "KeyError", "LookupError", "NotImplementedError"})

# Commands every Tango device has. Nobody declares them, so the MCP server knows them by name.
# State and Status read. Init restarts the device, which loses its state.
TANGO_READS = frozenset({"State", "Status"})
TANGO_ADMIN = frozenset({"Init"})


def check_role(role: str, where: str = "role") -> str:
    """``role`` if it is in the vocabulary; otherwise ValueError naming the roles there are."""
    if role not in ROLES:
        raise ValueError(f"{where}: {role!r} is not a role; roles: {', '.join(ROLES)}")
    return role
