"""Settings the startup scripts declare once, used both to validate their YAML and to build the startup GUI.

A startup script that the GUI can drive exposes:

    TITLE                 window title
    LAUNCHER              script path relative to the project, e.g. "startup_scripts/run_mcp.py"
    DEFAULT_CONFIG_PATH   YAML the script uses without --yaml (and the GUI opens first,
                          unless GUI_DEFAULT_CONFIG_PATH is set)
    SETTINGS              list[Setting], one per editable YAML value
    DEVICES               optional DeviceTable for a mapping of switchable entries
    STATUS_PATTERNS       optional [(regex, badge text, is_error)] matched against output lines
    is_config(raw)        True if a parsed YAML document is a config for this script
    read_config(path)     optional: the parsed document, when one config can build on another
                          (extends:); the GUI then edits and starts the whole config
    load_config(path)     the script's own loader; raises on any invalid config

The GUI edits the raw YAML in place, so keys it shows no widget for are kept as they are.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

MISSING = object()
KINDS = ("str", "int", "bool", "path", "dir", "list", "yaml")


class ConfigError(ValueError):
    """Every problem found in a config, reported together."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))



# Addresses of lab machines stay out of git. A tracked config writes ${NAME};
# the value comes from the environment, or else from configs/site.env, which git
# ignores and the team shares privately (configs/site.env.example lists the names).
SITE_FILE = Path(__file__).resolve().parents[1] / "configs" / "site.env"
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def site_values(path: Path = SITE_FILE) -> dict[str, str]:
    """NAME=value lines from the site file, with the environment taking priority."""
    values: dict[str, str] = {}
    if path.exists():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            if not separator:
                raise ConfigError([f"{path.name} line {number}: expected NAME=value"])
            values[name.strip()] = value.strip().strip("\"'")
    values.update(os.environ)
    return values


def fill_placeholders(raw: Any, values: dict[str, str] | None = None) -> Any:
    """Replace every ${NAME} in the config's text values; raise ConfigError naming any without a value."""
    values = site_values() if values is None else values
    missing: set[str] = set()

    def value_of(match: re.Match) -> str:
        if match.group(1) not in values:
            missing.add(match.group(1))
            return match.group(0)
        return values[match.group(1)]

    def fill(node: Any) -> Any:
        if isinstance(node, dict):
            return {key: fill(item) for key, item in node.items()}
        if isinstance(node, list):
            return [fill(item) for item in node]
        return _PLACEHOLDER.sub(value_of, node) if isinstance(node, str) else node

    filled = fill(raw)
    if missing:
        raise ConfigError(
            [f"set {', '.join(sorted(missing))} in configs/site.env or the environment (see configs/site.env.example)"]
        )
    return filled

@dataclass(frozen=True)
class Setting:
    path: str  # dotted YAML path like "tango.port"
    kind: str = "str"
    default: Any = None
    label: str = ""
    section: str = "General"
    help: str = ""
    required: bool = False
    choices: tuple[str, ...] = ()  # suggestions only, any value may still be typed
    presets: dict[str, str] = field(default_factory=dict)  # One click values. The first is applied when the GUI opens.

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Setting {self.path}: unknown kind {self.kind!r}")

    @property
    def title(self) -> str:
        return self.label or self.path.rsplit(".", 1)[-1].replace("_", " ").capitalize()


@dataclass(frozen=True)
class DeviceTable:
    """A YAML mapping of named entries, each switched on or off by a boolean key."""

    path: str = "devices"
    label: str = "Devices"
    enabled_key: str = "enabled"
    summary: Callable[[str, dict], str] | None = None


def get_path(raw: Any, path: str, default: Any = MISSING) -> Any:
    node = raw
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_path(raw: dict, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    node = raw
    for part in parents:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[last] = value


def coerce(setting: Setting, value: Any) -> Any:
    """Convert a YAML or GUI value to the setting's type; raises ValueError with a readable reason."""
    kind = setting.kind
    if value is None or (value == "" and kind in ("int", "bool", "yaml")):
        return [] if kind == "list" else copy.deepcopy(setting.default) if kind == "yaml" else None
    if kind == "int":
        if isinstance(value, bool):
            raise ValueError(f"{setting.path} must be a whole number, not {value!r}")
        try:
            return int(str(value).strip())
        except ValueError:
            raise ValueError(f"{setting.path} must be a whole number, not {value!r}") from None
    if kind == "bool":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "yes", "on", "1"}:
            return True
        if text in {"false", "no", "off", "0"}:
            return False
        raise ValueError(f"{setting.path} must be true or false, not {value!r}")
    if kind == "list":
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        raise ValueError(f"{setting.path} must be a list, not {value!r}")
    if kind == "yaml":
        expected = type(setting.default) if setting.default is not None else None
        if expected in (dict, list) and not isinstance(value, expected):
            raise ValueError(f"{setting.path} must be a {'mapping' if expected is dict else 'list'}, not {value!r}")
        return value
    return str(value)


def read_settings(raw: Any, settings: list[Setting]) -> dict[str, Any]:
    """Coerced value of every setting, by path; raises ConfigError listing every problem at once."""
    if not isinstance(raw, dict):
        raise ConfigError(["the config must be a YAML mapping"])
    values, problems = {}, []
    for setting in settings:
        value = get_path(raw, setting.path)
        if value is MISSING or (setting.required and value in (None, "")):
            if setting.required:
                problems.append(f"missing required setting '{setting.path}'")
                continue
            value = setting.default
        try:
            values[setting.path] = coerce(setting, value)
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise ConfigError(problems)
    return values


def merge_config(base: dict, override: dict, replace_values: bool = False) -> dict:
    """``override`` laid over ``base``: mappings merge key by key, anything else replaces, and null removes.
    Under a ``properties:`` mapping each property is replaced whole (a specimen mapping is one value)."""
    merged = dict(base)
    for key, value in override.items():
        if value is None:
            merged.pop(key, None)
        elif not replace_values and isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value, replace_values=key == "properties")
        else:
            merged[key] = value
    return merged


def read_config(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """A stack config as a mapping, with its ``extends:`` chain merged in.

    ``extends: other.yaml`` (relative to this file) starts from that config; this file's values win.
    Sections and devices merge key by key, each property is replaced whole, and a value of null removes
    what the base set (a device, a property). Lists are replaced, not appended to.
    The startup GUI opens configs through this too, so the file it generates needs no base beside it.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"{path}: extends goes round in a circle ({' -> '.join(p.name for p in (*_seen, resolved))})")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError([f"{path.name} is not valid YAML: {exc}"]) from exc
    if not isinstance(raw, dict):
        raise ConfigError(["the config must be a YAML mapping"])
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(f"{path}: extends must name one config file, got {parent!r}")
    return merge_config(read_config(path.parent / parent, (*_seen, resolved)), raw)
