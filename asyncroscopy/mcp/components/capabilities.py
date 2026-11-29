"""Tools by role, served by the endpoint itself, so no tool list goes into a model's prompt.

- A device tool that fails because it cannot serve the request (``wrong_tool``) names, in its error, the
  other tools here with the same role: "Other acquire.spectrum tools here: EELS_acquire_eels_spectrum (EELS)".
  Guards get no names: a held call or a person's pause refuses before the call (``before_call``, raised unchanged),
  the permission gate and the job limits answer with a reply, schema ranges refuse before the tool runs, and a
  device error with another reason (a lock, a busy state, a range check) is not in the set.
- MCP resources: ``capabilities://roles`` lists the roles served here, and ``capabilities://<role>`` gives each tool
  with that role (its device, purpose, arguments, and whether it acts or only observes). The bridge only relays
  them: each device publishes its capabilities in its ``action_hints`` (``utils.commands.capabilities``), read
  once at discovery. Nothing more is read from a device to build them.

A device that publishes none (an older device server) is still in: the rules give its roles (``action_roles.role_for``)
and the tool schema its arguments, and each such entry says so in ``source`` (``INFERRED``). Refusals use the same roles.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ResourceError
from fastmcp.resources import Resource, ResourceTemplate

from asyncroscopy.core.names import PYTHON_ERROR_REASON, ROLES, WRONG_TOOL_PYTHON_ERRORS, WRONG_TOOL_REASONS
from asyncroscopy.mcp.interceptors import Call, Interceptor, describe_error

if TYPE_CHECKING:
    from asyncroscopy.mcp.descriptors import ToolDescriptor
    from asyncroscopy.mcp.mcp_server import MCPServer, ServerConfig

MAX_ALTERNATIVES = 5  # a refusal names at most this many tools; the role's resource has them all
SCHEME = "capabilities"
LISTING_URI = f"{SCHEME}://roles"
UNPLACED_ROLE = "other"  # the rules' role for a tool they do not place; its tools have nothing in common
# Where an entry's role came from: the device's own action_hints, the bridge's rules (an older device publishes none),
# or the bridge itself (its native tools).
PUBLISHED = "published by the device"
INFERRED = "inferred by the bridge, not published by the device"
BRIDGE_TOOL = "a tool of the bridge itself"


def wrong_tool(exc: Exception | None) -> bool:
    """Whether ``exc`` is a device error that says this command cannot serve the request: a reason in
    ``WRONG_TOOL_REASONS``, or (an older server) a Python error in ``WRONG_TOOL_PYTHON_ERRORS``."""
    import tango

    if not isinstance(exc, tango.DevFailed):
        return False
    for error in exc.args:
        reason, desc = getattr(error, "reason", None), str(getattr(error, "desc", ""))
        if reason in WRONG_TOOL_REASONS or (reason == PYTHON_ERROR_REASON and desc.split(":", 1)[0].strip() in WRONG_TOOL_PYTHON_ERRORS):
            return True
    return False


class Capabilities:
    def __init__(self, server: MCPServer, cfg: ServerConfig) -> None:
        self.server = server

    def natives(self) -> list:
        return []

    def reachable(self) -> list[str]:
        """The tools the current caller may run, as find_tools lists them."""
        return self.server.discovery.call_tool_reaches()

    def same_role(self, tool: ToolDescriptor) -> list[ToolDescriptor]:
        descriptors = self.server.descriptors
        return [descriptors[n] for n in self.reachable() if n != tool.name and descriptors[n].action_role == tool.action_role]

    def alternatives_text(self, tool: ToolDescriptor) -> str:
        others = self.same_role(tool) if tool.action_role != UNPLACED_ROLE else []
        if not others:
            return ""
        names = ", ".join(t.name + (f" ({t.device})" if t.device else "") for t in others[:MAX_ALTERNATIVES])
        more = f"; {len(others) - MAX_ALTERNATIVES} more in {SCHEME}://{tool.action_role}" if len(others) > MAX_ALTERNATIVES else ""
        return f"Other {tool.action_role} tools here: {names}{more}"

    def catalog(self, role: str) -> dict[str, Any]:
        """The ``capabilities://<role>`` document: each tool with ``role`` that the caller may run."""
        if role not in ROLES:
            raise ResourceError(f"{role!r} is not a role; read {LISTING_URI} for the roles here")
        from asyncroscopy.mcp.action_space import action_of

        tools = []
        for name in self.reachable():
            tool = self.server.descriptors[name]
            action = action_of(self.server, name) if tool.action_role == role else None
            if action is None:
                continue
            device = self.server.devices.get(tool.device or "")
            published = device.hints.get(tool.command or "", {}) if device is not None else {}
            tools.append({"tool": name, "device": tool.device, "purpose": published.get("doc") or action["purpose"],
                          "effect": published.get("effect") or action["effect"], "risk": action["risk"], "args": action["args"],
                          "source": BRIDGE_TOOL if tool.native else PUBLISHED if published.get("role") else INFERRED})
        return {"role": role, "description": ROLES[role], "tools": tools}

    def listing(self) -> dict[str, Any]:
        """The ``capabilities://roles`` document: each role served here, what it means, its URI and how many tools have it."""
        counts: dict[str, int] = {}
        for name in self.reachable():
            role = self.server.descriptors[name].action_role
            counts[role] = counts.get(role, 0) + 1
        return {"roles": [{"role": r, "description": ROLES[r], "uri": f"{SCHEME}://{r}", "tools": counts[r]} for r in ROLES if r in counts]}

    def publish(self) -> None:
        """Add the resources (setup calls this once the tools are registered): the listing, one per role served, and the template."""
        mcp = self.server.mcp

        def one_role(role: str) -> str:
            return json.dumps(self.catalog(role))

        mcp.add_resource(Resource.from_function(lambda: json.dumps(self.listing()), LISTING_URI, name="roles",
                                                description="The tool roles this endpoint serves, with the URI of each.", mime_type="application/json"))
        for role in sorted({t.action_role for t in self.server.descriptors.values()} & set(ROLES)):
            mcp.add_resource(Resource.from_function(lambda r=role: one_role(r), f"{SCHEME}://{role}", name=role,
                                                    description=f"Tools that {ROLES[role]}.", mime_type="application/json"))
        mcp.add_template(ResourceTemplate.from_function(one_role, f"{SCHEME}://{{role}}", name="role",
                                                        description="The tools with one role.", mime_type="application/json"))


class Alternatives(Interceptor):
    """A device refusal that says this tool cannot serve the request names the other tools with its role. Runs after the
    trace's on_error (lower order), so the log keeps the device's own error."""

    order = 18

    def __init__(self, owner: Capabilities) -> None:
        self.owner = owner

    def on_error(self, call: Call, exc: Exception) -> Exception | None:
        if not wrong_tool(call.error):
            return None
        tail = self.owner.alternatives_text(call.tool)
        if not tail:
            return None
        return RuntimeError(f"{describe_error(exc) if exc is call.error else exc}\n{tail}")


def register(server: MCPServer, cfg: ServerConfig) -> Capabilities:
    capabilities = Capabilities(server, cfg)
    server.add_interceptor(Alternatives(capabilities))
    return capabilities
