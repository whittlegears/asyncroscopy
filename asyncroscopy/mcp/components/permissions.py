"""Permissions: the agent endpoint holds calls a person must approve; the operator endpoint lists and decides them.

On the agent endpoint a middleware checks every tool call (and the tool ``call_tool`` runs) against the tool's
effective permission (``asyncroscopy.safety.permissions``) before it runs. On the operator endpoint the person's
tools: list_pending_approvals, approve_call, deny_call, get_permissions, set_permission, set_group_permission.
``docs/MCP/permissions.md`` is the contract.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult, tool
from mcp.types import TextContent

from asyncroscopy.core.names import STOP_ROLES
from asyncroscopy.mcp.agent_tools import called_tool
from asyncroscopy.mcp.interceptors import Call, Interceptor
from asyncroscopy.safety.permissions import PermissionStore, effective_permission
from asyncroscopy.safety.policy import hard_blocked, names_command

if TYPE_CHECKING:
    from asyncroscopy.mcp.mcp_server import MCPServer, ServerConfig

# The endpoint's own contract tools: never held. call_tool is judged as the tool it names; take_turn and give_turn move
# nothing, and holding them for a person would stop a run from queueing for the instrument.
always_run = frozenset({"endpoint_info", "action_space", "find_tools", "call_tool", "stop_all", "take_turn", "give_turn"})
STRICTNESS = {"allow": 0, "approve": 1, "never": 2}
cleared: ContextVar[frozenset[str]] = ContextVar("permission_cleared", default=frozenset())  # the tools the gate decided for the call being served


def listed_in(rules: dict[str, list[str]], dev_class: str, command: str, acts: bool = True, risk: str = "high", kinds=()) -> bool:
    """Whether a {class or "*": [command, "Class.command" or selector]} mapping (``mcp.needs_approval``) names this command."""
    return names_command(rules, dev_class, command, acts=acts, risk=risk, kinds=kinds)


def refusal(text: str, structured: dict[str, Any]) -> ToolResult:
    return ToolResult(content=[TextContent(type="text", text=text)], structured_content=structured, is_error=True)


def _fixed(entries: dict[str, dict[str, Any] | None]) -> bool:
    """Whether every tool of a call always runs (or is not offered here, so the call itself refuses it)."""
    return all(e is None or e["fixed"] for e in entries.values())


class HeldCall(ToolError):
    """A device tool reached without the gate (a native running it inside its own call) that a person must decide. A
    ToolError, so FastMCP raises it to the gate unchanged and the gate answers with the held call itself."""

    def __init__(self, result: ToolResult) -> None:
        super().__init__(result.content[0].text if result.content else "held for a person")
        self.result = result


class Gate(Middleware):
    def __init__(self, owner: Permissions) -> None:
        self.owner = owner

    async def on_call_tool(self, context: MiddlewareContext, call_next: CallNext) -> Any:
        name, arguments = called_tool(context.message.name, context.message.arguments)
        tool, check = self.owner.server.descriptors.get(name), getattr(self.owner.server, "argument_check", None)
        problem = check.problem(tool, arguments) if tool is not None and check is not None else None
        if problem:  # refused in words before a person is asked to approve it
            return refusal(problem, {"status": "refused", "tool": name})
        decided = self.owner.always_runs(name, arguments)
        if decided is None:
            held, decided = await asyncio.to_thread(self.owner.decide, name, arguments)
            if held is not None:
                return held
        token = cleared.set(decided)
        try:
            return await call_next(context)
        except HeldCall as exc:
            return exc.result
        finally:
            cleared.reset(token)


class PermissionCheck(Interceptor):
    """Every device tool call the gate did not decide (one a native tool makes inside its own call) is checked here,
    so no path reaches a device past a person's approve or never."""

    order = 5

    def __init__(self, owner: Permissions) -> None:
        self.owner = owner

    def before_call(self, call: Call) -> Any:
        if call.tool.name in cleared.get():
            return None
        held = self.owner.check(call.tool.name, call.arguments)
        if held is not None:
            raise HeldCall(held)
        return None


class Permissions:
    operator_only_natives = frozenset({"list_pending_approvals", "approve_call", "deny_call", "get_permissions", "set_permission", "set_group_permission"})

    def __init__(self, server: MCPServer, cfg: ServerConfig) -> None:
        self.server = server
        self.needs_approval = cfg.needs_approval
        self.store = PermissionStore(cfg.permissions_file, server.stack_id, cfg.approval_ttl_s)

    def attach(self) -> None:
        """Put the gate on the agent endpoint, inside the token check so a refused caller holds nothing, and the same
        check on every device tool call, for the ones a native tool makes inside its own call."""
        if self.server.endpoint_role == "agent":
            self.server.mcp.add_middleware(Gate(self))
            self.server.add_interceptor(PermissionCheck(self))

    def natives(self) -> list:
        if self.server.endpoint_role != "operator":
            return []
        return [self.list_pending_approvals, self.approve_call, self.deny_call, self.get_permissions, self.set_permission,
                self.set_group_permission]

    def entry(self, name: str) -> dict[str, Any]:
        t = self.server.descriptors[name]
        registered = self.server.registered.get(name)
        description = ((registered.description if registered is not None else "") or "").strip()
        device_command = not t.native and t.dev_class is not None and t.command is not None
        return {"acts": t.acts, "risk": t.risk, "description": description.splitlines()[0][:300] if description else "",
                "needs_approval": device_command and listed_in(self.needs_approval, t.dev_class, t.command, t.acts, t.held_risk,
                                                                self.server.devices[t.device].kinds() if t.device in self.server.devices else ()),
                "never": device_command and self.server.never_runs(t.dev_class, t.command),
                "fixed": name in always_run or t.stop or t.action_role in STOP_ROLES}

    def catalog(self) -> dict[str, dict[str, Any]]:
        return {name: self.entry(name) for name in sorted(self.server.descriptors) if name in self.server.registered}

    def publish(self) -> None:
        if self.server.endpoint_role == "agent":
            self.store.publish(self.catalog())
        elif self.server.endpoint_role == "operator" and (problem := self.unpublished()):
            print(f"[safety] {problem}", flush=True)

    def unpublished(self) -> str:
        """Why this operator endpoint sees no agent endpoint's tools ("" when it does): the two read different files."""
        if self.store.permissions()["tools"]:
            return ""
        return (f"no agent endpoint of {self.server.stack_id} has published its tools to {self.store.path}: start it, or give both "
                "endpoints the same permissions_file, or approvals made here never reach it")

    def effective(self) -> tuple[dict[str, str], dict[str, str]]:
        """(each tool's effective permission, the group defaults), for endpoint_info."""
        settings = self.store.settings()
        return {name: effective_permission(name, entry, settings) for name, entry in self.catalog().items()}, settings["groups"]

    def driven(self, name: str, arguments: dict[str, Any]) -> list[str]:
        """The device tools a native tool runs inside its call (each component says for its own natives, with ``drives``)."""
        found: list[str] = []
        for component in self.server.components:
            if component is not self:
                found += getattr(component, "drives", lambda _n, _a: [])(name, arguments)
        return found

    def check(self, name: str, arguments: dict[str, Any]) -> ToolResult | None:
        """None when the call may run now, else the refusal or the held call to return in its place."""
        return self.decide(name, arguments)[0]

    def _entries(self, name: str, arguments: dict[str, Any]) -> dict[str, dict[str, Any]]:
        names = [name, *self.driven(name, arguments)]
        return {n: self.entry(n) if n in self.server.descriptors and n in self.server.registered else None for n in names}

    def always_runs(self, name: str, arguments: dict[str, Any]) -> frozenset[str] | None:
        """The tools decided, when the call always runs (the stops, stop_all, the contract tools, a tool not offered
        here) and so needs neither the permissions file nor a worker thread; None when the file must be read."""
        entries = self._entries(name, arguments)
        return frozenset(entries) if _fixed(entries) else None

    def decide(self, name: str, arguments: dict[str, Any]) -> tuple[ToolResult | None, frozenset[str]]:
        """(``check``'s answer, the tools now decided for this call).

        A native tool that runs device tools needs what the strictest of them needs, so run_job is held when its
        job device's start is. A tool that always runs (the stops, stop_all) never waits on the permissions file."""
        found = self._entries(name, arguments)
        decided = frozenset(found)
        if _fixed(found):
            return None, decided
        entries = {n: e for n, e in found.items() if e is not None}
        try:
            settings = self.store.settings()
        except (OSError, ValueError) as exc:
            return refusal(f"{name} was not run: the permissions file {self.store.path} could not be read ({type(exc).__name__}: {exc}).",
                           {"status": "permissions_unreadable", "tool": name}), frozenset()
        permissions = {n: effective_permission(n, e, settings) for n, e in entries.items()}
        strictest = max(permissions, key=lambda n: STRICTNESS[permissions[n]])
        through = "" if strictest == name else f" (it runs {strictest})"
        if permissions[strictest] == "allow":
            return None, decided
        if permissions[strictest] == "never":
            ran_by = "" if strictest == name else f" {name} runs it."
            return refusal(f"{strictest} is never run from this endpoint.{ran_by}", {"status": "never", "tool": strictest}), frozenset()
        acts = any(e["acts"] for e in entries.values())
        risk = "high" if any(e["risk"] == "high" for e in entries.values()) else "low"
        record = self.store.request(name, arguments, acts, risk, self.server.caller())
        if record["status"] == "approved":
            return None, decided
        if record["status"] == "denied":
            reason = record.get("reason") or ""
            return refusal(f"{name} was denied by a person: {reason}" if reason else f"{name} was denied by a person.",
                           {"status": "denied", "request_id": record["request_id"], "reason": reason}), frozenset()
        held = {k: record[k] for k in ("request_id", "tool", "arguments", "arguments_sha256", "acts", "risk", "expires_at", "requested_by")}
        return refusal(f"{name}{through} is waiting for a person to approve it (request {record['request_id']}). "
                       "Send the same call again once it is approved.", {"status": "approval_required", **held}), frozenset()

    @tool()
    def list_pending_approvals(self) -> list[dict[str, Any]]:
        """The agent endpoint's calls waiting for a person to approve or deny them, oldest first."""
        return self.store.pending()

    @tool()
    def approve_call(self, request_id: str) -> dict[str, Any]:
        """Approve one held call. The agent's next identical call runs, once."""
        try:
            return self.store.approve(request_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from None

    @tool()
    def deny_call(self, request_id: str, reason: str) -> dict[str, Any]:
        """Deny one held call, with the reason the agent is told."""
        try:
            return self.store.deny(request_id, reason)
        except ValueError as exc:
            raise ToolError(str(exc)) from None

    @tool()
    def get_permissions(self) -> dict[str, Any]:
        """The group defaults (reads, acts) and each agent-endpoint tool's permission: allow, approve or never. A warning
        says when no agent endpoint has published its tools to the file this endpoint reads."""
        problem = self.unpublished()
        return {**self.store.permissions(), **({"warning": problem} if problem else {})}

    @tool()
    def set_permission(self, tool: str, permission: str) -> dict[str, Any]:
        """Set one agent-endpoint tool to allow or approve, or to default to clear the setting."""
        try:
            self.store.set_tool(tool, permission)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        return self.store.permissions()

    @tool()
    def set_group_permission(self, group: str, permission: str) -> dict[str, Any]:
        """Set the default of a group (reads or acts) to allow or approve."""
        try:
            self.store.set_group(group, permission)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        return self.store.permissions()


def register(server: MCPServer, cfg: ServerConfig) -> Permissions:
    return Permissions(server, cfg)
