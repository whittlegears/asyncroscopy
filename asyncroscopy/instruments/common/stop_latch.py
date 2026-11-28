"""The latched stop every device that can expose the sample shares.

An e-stop (the MCP server's stop_all calls every device's declared stop) latches each device: while it is latched the
device refuses every command that would expose the sample, until a person calls its clear_stop. The latch is kept on
disk per device (``ASYNCROSCOPY_STOP_DIR``, default ``<outputs>/stop``, outside what Tiled serves), so a restarted
device server comes back still stopped. A device without a name (one made without Tango's initialisation) keeps it in
memory only.

Which commands expose the sample follows from what each declares (``exposes``): an acquisition role, unblanking, or
a high-risk focus routine (a vendor autofocus scans the beam). A new command with such a role is covered without
naming it anywhere.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from asyncroscopy import settings

STOP_DIR_ENV = "ASYNCROSCOPY_STOP_DIR"


class StopLatched(RuntimeError):
    """The device was stopped (its stop command) and refuses to expose the sample until clear_stop."""


def exposes(declared: dict) -> bool:
    """Whether a command, by its declared role and risk, exposes the sample to the beam (or the probe)."""
    role = str(declared.get("role") or "")
    return role.startswith("acquire.") or role == "beam.unblank" or (role == "optics.focus" and declared.get("risk") == "high")


def stop_path(name: str) -> Path:
    root = Path(os.environ.get(STOP_DIR_ENV) or settings.get().outputs_root / "stop")
    return root / f"{name.replace('/', '_')}.json"


def load(name: str | None) -> str:
    """The reason ``name`` was stopped, from disk; blank when it is not (or has no name)."""
    if not name:
        return ""
    path = stop_path(name)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    except OSError as exc:
        return f"its stop file {path.name} could not be read ({exc})"
    try:
        return str(json.loads(text).get("reason") or f"its stop file {path.name} names no reason")
    except (ValueError, AttributeError):
        return f"its stop file {path.name} is not readable JSON"


def save(name: str | None, reason: str) -> None:
    """Keep (``reason``) or clear (blank) the latch of ``name`` on disk."""
    if not name:
        return
    path = stop_path(name)
    if not reason:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"reason": reason, "at": time.time()}), encoding="utf-8")


def stopped_reason() -> str:
    return f"stopped at {time.strftime('%Y-%m-%dT%H:%M:%S')}"
