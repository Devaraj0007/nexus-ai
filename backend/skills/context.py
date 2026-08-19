"""The only Nexus API a running skill gets (phase 13, steps 4, 12, 13).

    Skill -> SkillContext -> Tool Registry -> Policy -> Permission -> Executor
          -> Observation -> Verification -> Audit

`call_tool` is the whole surface. There is no `run_shell`, no `open` helper, no
`requests` wrapper, no path utility that writes. A skill that wants to touch the
machine names a registered tool, and that call lands on `agent.executor` — the
same function a workflow step and a one-off task go through, so the policy
engine, permission broker, verifier and audit log see identical traffic. A skill
gains no authority by being a skill.

Four checks happen here that the executor does not do, because they are about
*this skill's* declared contract rather than about the action itself:

1. **The tool must be declared in the manifest.** A skill may only call tools
   the user saw when they decided to install it.
2. **The permission the tool needs must have been granted** — and granted to
   this skill, not merely held by Nexus generally.
3. **A scoped grant is enforced against the actual path**, so
   `filesystem.write scope: documents/Reports` refuses a write to
   `documents/Taxes`.
4. **Resource limits.** Tool-call count and elapsed runtime, checked before
   every call, so a loop inside a skill body cannot run forever.

What this is not: a sandbox. For a Python skill, the module was imported into
this process and can ignore this object entirely. That is precisely why
untrusted Python is never imported (see `skills.models`). This constrains
cooperative code and makes its behaviour auditable; the trust boundary is at
import time.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

from skills.models import (
    ExecutionContext,
    Permission,
    SkillError,
    ToolCallRecord,
)

log = logging.getLogger("nexus.skills.context")

#: Parameter names that carry a filesystem path, for scope enforcement.
_PATH_KEYS = ("path", "source", "destination", "target", "directory", "folder", "file")


class SkillRefused(Exception):
    """A skill asked for something it may not have. Carries a standard code."""

    def __init__(self, code: SkillError, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ToolOutcome:
    """What a skill sees back from a tool call. Deliberately narrow."""

    def __init__(
        self,
        *,
        success: bool,
        data: dict[str, Any] | None = None,
        message: str = "",
        error: str = "",
        verification: str = "unknown",
    ) -> None:
        self.success = success
        self.data = data or {}
        self.message = message
        self.error = error
        self.verification = verification

    def __bool__(self) -> bool:
        return self.success

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "message": self.message,
            "error": self.error,
            "verification": self.verification,
        }


class SkillContext:
    """Handed to a skill for the duration of one execution."""

    def __init__(
        self,
        execution: ExecutionContext,
        *,
        declared_tools: list[str],
        skill_name: str = "",
    ) -> None:
        self._execution = execution
        self._declared = set(declared_tools)
        self._skill_name = skill_name or execution.skill_id
        self._calls: list[ToolCallRecord] = []
        self._started = time.perf_counter()
        self._logs: list[str] = []

    # -- what a skill may read -------------------------------------------

    @property
    def inputs(self) -> dict[str, Any]:
        return dict(self._execution.inputs)

    @property
    def execution_id(self) -> str:
        return self._execution.execution_id

    @property
    def skill_id(self) -> str:
        return self._execution.skill_id

    @property
    def tool_calls(self) -> list[ToolCallRecord]:
        return list(self._calls)

    @property
    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._started) * 1000)

    @property
    def logs(self) -> list[str]:
        return list(self._logs)

    def note(self, message: str) -> None:
        """A line for the execution record. Not a logger, and never a secret."""
        self._logs.append(str(message)[:300])
        if len(self._logs) > 100:
            del self._logs[: len(self._logs) - 100]

    def has_permission(self, permission: Permission) -> bool:
        return any(g.permission is permission for g in self._execution.permissions)

    def may_call(self, tool: str) -> tuple[bool, str]:
        """Whether `call_tool(tool, …)` would be allowed, without calling it.

        Lets a skill degrade gracefully — a research skill can check for the
        browser and report CAPABILITY_UNAVAILABLE rather than failing mid-run.
        """
        try:
            self._authorise(tool, {})
        except SkillRefused as exc:
            return False, exc.message
        return True, ""

    # -- the one door ------------------------------------------------------

    async def call_tool(self, tool: str, **parameters: Any) -> ToolOutcome:
        """Call a registered tool through the shared executor.

        Raises `SkillRefused` when this skill may not make the call at all.
        A call the skill *may* make but which fails returns an unsuccessful
        `ToolOutcome` — a refusal and a failure are different things, and
        collapsing them would let a skill retry a refusal by mistake.
        """
        self._authorise(tool, parameters)

        from agent.executor import executor
        from ai.schemas import PlanStep

        started = time.perf_counter()
        try:
            outcome = await asyncio.wait_for(
                executor.run(
                    PlanStep(
                        tool=tool,
                        parameters=dict(parameters),
                        description=f"{self._skill_name}: {tool}",
                    ),
                    task_id=self._execution.execution_id,
                ),
                timeout=max(1.0, self._execution.limits.max_runtime_seconds),
            )
        except asyncio.TimeoutError:
            self._record(tool, False, started, "the tool call exceeded the skill's runtime limit")
            raise SkillRefused(
                SkillError.TIMEOUT,
                f"'{tool}' exceeded the skill's runtime limit",
            ) from None

        verdict = "unknown"
        if getattr(outcome, "verification", None) is not None:
            verdict = outcome.verification.verdict.value

        self._record(tool, outcome.success, started, outcome.error, verdict)

        result = outcome.result if isinstance(outcome.result, dict) else {}
        return ToolOutcome(
            success=outcome.success,
            data=result.get("data") if isinstance(result.get("data"), dict) else {},
            message=str(result.get("message", "")),
            error=outcome.error,
            verification=verdict,
        )

    # -- enforcement --------------------------------------------------------

    def _authorise(self, tool: str, parameters: dict[str, Any]) -> None:
        limits = self._execution.limits

        if len(self._calls) >= limits.max_tool_calls:
            raise SkillRefused(
                SkillError.LIMIT_EXCEEDED,
                f"this skill has used its {limits.max_tool_calls} tool calls",
            )

        if (time.perf_counter() - self._started) > limits.max_runtime_seconds:
            raise SkillRefused(
                SkillError.TIMEOUT,
                f"this skill exceeded its {limits.max_runtime_seconds:.0f}s runtime limit",
            )

        from automation.registry import registry

        if not registry.has(tool):
            raise SkillRefused(
                SkillError.TOOL_UNAVAILABLE, f"'{tool}' is not a registered tool"
            )

        # 1. Declared in the manifest — what the user was shown when they installed.
        if tool not in self._declared:
            raise SkillRefused(
                SkillError.PERMISSION_DENIED,
                f"'{self._skill_name}' did not declare '{tool}' in its manifest",
            )

        # 2. Every permission the tool needs must have been granted to this skill.
        from skills.manifest import permissions_for_tool

        for permission in permissions_for_tool(tool):
            grants = [g for g in self._execution.permissions if g.permission is permission]
            if not grants:
                raise SkillRefused(
                    SkillError.PERMISSION_DENIED,
                    f"'{self._skill_name}' has not been granted '{permission.value}'",
                )

            # 3. A scoped grant is enforced against the real path.
            if permission in {Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE}:
                for path in self._paths_in(parameters):
                    if not any(g.covers(permission, path)[0] for g in grants):
                        scopes = ", ".join(g.scope for g in grants if g.scope) or "(unscoped)"
                        raise SkillRefused(
                            SkillError.PERMISSION_DENIED,
                            f"'{path}' is outside this skill's granted scope ({scopes})",
                        )

        # 4. A declared network scope is enforced on URL-shaped parameters.
        if limits.network_scope:
            for key in ("url", "query"):
                value = parameters.get(key)
                if key == "url" and isinstance(value, str) and value.strip():
                    if not self._host_allowed(value, limits.network_scope):
                        raise SkillRefused(
                            SkillError.PERMISSION_DENIED,
                            f"'{value}' is outside this skill's network scope "
                            f"({', '.join(limits.network_scope)})",
                        )

    def _paths_in(self, parameters: dict[str, Any]) -> list[Path]:
        """Resolve path-shaped parameters, including named locations."""
        from automation.filesystem import NAMED_LOCATIONS, named_location

        found: list[Path] = []
        for key in _PATH_KEYS:
            value = parameters.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            text = value.strip()
            root_name = text.lower().split("/")[0].split("\\")[0]
            try:
                if root_name in NAMED_LOCATIONS:
                    base = named_location(root_name)
                    remainder = text[len(root_name):].strip("/\\")
                    found.append((base / remainder) if remainder else base)
                else:
                    found.append(Path(text).expanduser())
            except Exception as exc:  # noqa: BLE001 - unresolvable is refused below
                log.debug("could not resolve '%s': %s", text, exc)
                # An unresolvable path is treated as out of scope rather than
                # skipped: skipping would let a malformed path bypass the check.
                found.append(Path("/__unresolvable__") / text)

        # `location` names a directory rather than a path, and a scope granted
        # over that location has to be able to authorise it.
        location = parameters.get("location")
        if isinstance(location, str) and location.strip():
            try:
                found.append(named_location(location.strip()))
            except Exception:  # noqa: BLE001
                found.append(Path("/__unresolvable__") / location)

        return found

    @staticmethod
    def _host_allowed(url: str, allowed: list[str]) -> bool:
        from urllib.parse import urlparse

        try:
            host = (urlparse(url if "://" in url else f"https://{url}").hostname or "").lower()
        except ValueError:
            return False
        if not host:
            return False
        return any(host == a.lower() or host.endswith(f".{a.lower()}") for a in allowed)

    def _record(
        self,
        tool: str,
        success: bool,
        started: float,
        error: str = "",
        verification: str = "unknown",
    ) -> None:
        self._calls.append(
            ToolCallRecord(
                tool=tool,
                success=success,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error=error,
                verification=verification,
            )
        )
