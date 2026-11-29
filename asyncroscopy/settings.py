"""Every ASYNCROSCOPY_* variable and output path, resolved in one place when asked.

``settings.get()`` reads the environment at call time (never at import), so a test or a launcher can
set a variable first. It keeps nothing between calls: each call is a fresh, frozen ``Settings``.
Library code takes explicit values where it can, and otherwise calls ``settings.get()`` inside the
function that needs a value. No other code reads an ASYNCROSCOPY_* variable. The table of keys is in
``docs/Operation/settings.md``.

A variable that is unset gives the default below; ``None`` means the code using it has its own default
or the feature is off. Paths left unset fall under ``outputs_root``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

OUTPUTS_ENV = "ASYNCROSCOPY_OUTPUTS"

DEFAULT_LOG_ROTATE_BYTES = 64 * 2**20
DEFAULT_LOG_ROTATE_KEEP = 20


def _flag(text: str | None, default: bool) -> bool:
    if text is None:
        return default
    return text.strip().lower() not in ("", "0", "false", "no", "off")


def _number(env: Mapping[str, str], name: str, default, kind):
    """``env[name]`` as ``kind``; a missing or blank value is ``default``. A value that is not a number names the variable."""
    text = env.get(name, "")
    if not text.strip():
        return default
    try:
        value = kind(text)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {text!r}")
    return value


def per_detector(value, what: str) -> dict[str, float]:
    """``value`` as {detector name: a finite number above 0}. Raises ValueError naming ``what``."""
    if not isinstance(value, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                                              for v in value.values()):
        raise ValueError(f'{what} must map a detector name to a number above 0, such as {{"haadf": 4.2}}, not {str(value)[:200]}')
    return {str(k): float(v) for k, v in value.items()}


def _per_detector(env: Mapping[str, str], name: str) -> dict[str, float] | None:
    """``env[name]`` as a JSON object for ``per_detector``; missing or blank is None."""
    text = env.get(name, "")
    if not text.strip():
        return None
    try:
        value = json.loads(text)
    except ValueError:
        value = text
    return per_detector(value, name)


@dataclass(frozen=True)
class Settings:
    # Where servers write
    outputs_root: Path
    log_dir: Path
    trace_dir: Path
    log_rotate_bytes: int
    log_rotate_keep: int
    agent_memory: Path
    task_trace: str
    instrument_notes: str | None
    reference_tables: str | None
    acquisition_dir: str | None
    integrity_log: Path
    integrity_key_file: Path
    integrity_key: str | None = field(repr=False)
    dose_ledger: Path
    permissions_file: Path

    # Addresses and credentials
    mcp_url: str | None
    operator_url: str | None
    analysis_url: str | None
    mcp_token: str | None = field(repr=False)
    tiled_uri: str | None
    tiled_public_uri: str
    tiled_api_key: str | None = field(repr=False)
    plain_tiled_api_key: str | None = field(repr=False)  # TILED_API_KEY, the name Tiled's own tools use

    # Agents
    model: str | None
    model_provider: str | None
    num_ctx: int | None
    ollama_host: str | None  # OLLAMA_HOST, the name the Ollama client itself reads
    agent_profile: str
    agent_tools: tuple[str, ...]
    agent_prompt: str | None
    caller: str | None
    mapper: str | None
    microscope: str | None
    poll_s: float
    dark_std: dict[str, float] | None  # pixel std of a dark frame per detector, for the map's no-signal check; None: no check
    claim_check: bool
    auto_promote_after: int
    learn_skills: bool  # a goal run that met its goal drafts a learned skill

    # Extensions
    plugins: str
    skills_path: tuple[Path, ...]
    lab_skills: Path  # the lab's own skills, written from a client (asyncroscopy.skills.lab)
    skills: bool  # agent skills on or off
    skills_off: tuple[str, ...]  # skill names or globs to hide

    # GUIs and test switches
    qt_api: str
    write_golden: bool
    write_benchmarks: bool
    parity_autoscript: str | None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        outputs = Path(env.get(OUTPUTS_ENV) or "outputs").resolve()
        return cls(
            outputs_root=outputs,
            log_dir=Path(env.get("ASYNCROSCOPY_LOG_DIR") or outputs / "logs"),
            trace_dir=outputs / "trace",
            log_rotate_bytes=_number(env, "ASYNCROSCOPY_LOG_ROTATE_BYTES", DEFAULT_LOG_ROTATE_BYTES, int),
            log_rotate_keep=_number(env, "ASYNCROSCOPY_LOG_ROTATE_KEEP", DEFAULT_LOG_ROTATE_KEEP, int),
            agent_memory=Path(env.get("ASYNCROSCOPY_AGENT_MEMORY") or outputs / "agent_memory"),
            task_trace=env.get("ASYNCROSCOPY_TASK_TRACE", str(outputs / "trace" / "agent_tasks.jsonl")),  # "" turns it off
            instrument_notes=env.get("ASYNCROSCOPY_INSTRUMENT_NOTES") or None,
            reference_tables=env.get("ASYNCROSCOPY_REFERENCE_TABLES") or None,
            acquisition_dir=env.get("ASYNCROSCOPY_ACQUISITION_DIR") or None,
            integrity_log=Path(env.get("ASYNCROSCOPY_INTEGRITY_LOG") or outputs / "integrity" / "manifest.jsonl"),
            integrity_key_file=Path(env.get("ASYNCROSCOPY_INTEGRITY_KEY_FILE") or outputs / "integrity" / "key"),
            integrity_key=env.get("ASYNCROSCOPY_INTEGRITY_KEY") or None,
            dose_ledger=Path(env.get("ASYNCROSCOPY_DOSE_LEDGER") or outputs / "dose" / "ledger.jsonl"),
            permissions_file=Path(env.get("ASYNCROSCOPY_PERMISSIONS_FILE") or outputs / "permissions" / "permissions.json"),
            mcp_url=env.get("ASYNCROSCOPY_MCP_URL") or None,
            operator_url=env.get("ASYNCROSCOPY_OPERATOR_URL") or None,
            analysis_url=env.get("ASYNCROSCOPY_ANALYSIS_URL") or None,
            mcp_token=env.get("ASYNCROSCOPY_MCP_TOKEN") or None,
            tiled_uri=env.get("ASYNCROSCOPY_TILED_URI") or None,
            tiled_public_uri=env.get("ASYNCROSCOPY_TILED_PUBLIC_URI", "").strip().rstrip("/"),
            tiled_api_key=env.get("ASYNCROSCOPY_TILED_API_KEY"),  # "" is a key an operator set on purpose
            plain_tiled_api_key=env.get("TILED_API_KEY") or None,
            model=env.get("ASYNCROSCOPY_MODEL") or None,
            model_provider=env.get("ASYNCROSCOPY_MODEL_PROVIDER") or None,
            num_ctx=_number(env, "ASYNCROSCOPY_NUM_CTX", None, int),
            ollama_host=env.get("OLLAMA_HOST", "").strip() or None,
            agent_profile=env.get("ASYNCROSCOPY_AGENT_PROFILE") or "capable",  # agent_tools.DEFAULT_PROFILE_NAME
            agent_tools=tuple(p.strip() for p in env.get("ASYNCROSCOPY_AGENT_TOOLS", "").split(",") if p.strip()),
            agent_prompt=env.get("ASYNCROSCOPY_AGENT_PROMPT") or None,
            caller=env.get("ASYNCROSCOPY_CALLER") or None,
            mapper=env.get("ASYNCROSCOPY_MAPPER") or None,
            microscope=env.get("ASYNCROSCOPY_MICROSCOPE") or None,
            poll_s=_number(env, "ASYNCROSCOPY_POLL_S", 1.0, float),
            dark_std=_per_detector(env, "ASYNCROSCOPY_DARK_STD"),
            claim_check=_flag(env.get("ASYNCROSCOPY_CLAIM_CHECK"), True),
            auto_promote_after=_number(env, "ASYNCROSCOPY_AUTO_PROMOTE_AFTER", 0, int),
            learn_skills=_flag(env.get("ASYNCROSCOPY_LEARN_SKILLS"), False),
            plugins=env.get("ASYNCROSCOPY_PLUGINS", ""),
            skills_path=tuple(Path(p) for p in env.get("ASYNCROSCOPY_SKILLS_PATH", "").split(os.pathsep) if p),
            lab_skills=Path(env.get("ASYNCROSCOPY_LAB_SKILLS") or outputs / "lab_skills"),
            skills=_flag(env.get("ASYNCROSCOPY_SKILLS"), False),
            skills_off=tuple(p.strip() for p in env.get("ASYNCROSCOPY_SKILLS_OFF", "").split(",") if p.strip()),
            qt_api=env.get("ASYNCROSCOPY_QT_API", "").lower(),
            write_golden=env.get("ASYNCROSCOPY_WRITE_GOLDEN") == "1",
            write_benchmarks=env.get("ASYNCROSCOPY_WRITE_BENCHMARKS") == "1",
            parity_autoscript=env.get("ASYNCROSCOPY_PARITY_AUTOSCRIPT") or None,
        )

    def output(self, *parts: str) -> Path:
        """A path under ``outputs_root``, e.g. ``output("trace", "analysis.jsonl")``."""
        return self.outputs_root.joinpath(*parts)


def get() -> Settings:
    """The settings as the environment gives them now."""
    return Settings.from_env()
