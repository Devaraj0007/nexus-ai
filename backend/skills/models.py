"""Skill domain model (phase 13, steps 1, 6, 7, 12, 13).

A skill is a *capability package*: a manifest, a declared set of tools it may
call, the permissions those tools need, and either a step list or a Python body
that decides the order.

The distinction that shapes everything else is `SkillKind`.

``DECLARATIVE``
    A manifest plus an ordered list of tool calls. There is no code anywhere in
    it, so it is safe to install from an untrusted source: the worst a hostile
    declarative skill can do is name tools it is not permitted to call, and be
    refused.

``PYTHON``
    A Python module. Importing one **is** arbitrary code execution — an
    imported module can `import os` and the process is its own. No in-process
    sandbox changes that, so this codebase does not pretend to offer one. The
    boundary is placed where it can actually hold: **untrusted Python is never
    imported.** Built-in skills ship in-tree and are trusted because they were
    reviewed with the rest of the codebase; an external Python skill stays
    unimportable until the user explicitly marks it trusted.

For a skill that *is* imported, `SkillContext` is the only Nexus API it gets,
and every call through it lands on the existing executor, policy engine and
permission broker. That constrains cooperative code — which is the honest claim,
and is stated as such rather than as a sandbox.

Skill trust is deliberately **not** `memory.trust.TrustLevel`. That enum grades
how far a piece of *content* may be believed; this grades whether a package's
code may run. Sharing one vocabulary across both would mean a document marked
`trusted` and a skill marked `trusted` looked like the same claim.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

#: Hard ceilings for one skill execution (step 13). A manifest may lower these,
#: never raise them.
MAX_RUNTIME_SECONDS = 300.0
MAX_TOOL_CALLS = 40
MAX_RETRIES = 3
MAX_OUTPUT_CHARS = 100_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class SkillKind(str, Enum):
    DECLARATIVE = "declarative"
    PYTHON = "python"


class SkillStatus(str, Enum):
    """Lifecycle (step 1). Persisted."""

    DISCOVERED = "discovered"
    VALIDATING = "validating"
    INSTALLED = "installed"
    ENABLED = "enabled"
    DISABLED = "disabled"
    UPDATED = "updated"
    REMOVED = "removed"

    @property
    def runnable(self) -> bool:
        return self is SkillStatus.ENABLED


class SkillTrust(str, Enum):
    """Whether this package's code may run (step 7)."""

    #: Ships in-tree, reviewed with the codebase.
    TRUSTED = "trusted"
    #: Known origin, not reviewed. Declarative only; Python is not imported.
    UNTRUSTED = "untrusted"
    #: Nothing is known about it. Same restriction as untrusted.
    UNKNOWN = "unknown"
    #: Explicitly refused. Never loads, never runs, cannot be enabled.
    BLOCKED = "blocked"

    @property
    def may_import_python(self) -> bool:
        return self is SkillTrust.TRUSTED


class Permission(str, Enum):
    """The permission vocabulary a manifest may declare (step 6)."""

    BROWSER_READ = "browser.read"
    BROWSER_WRITE = "browser.write"
    FILESYSTEM_READ = "filesystem.read"
    FILESYSTEM_WRITE = "filesystem.write"
    DESKTOP_CONTROL = "desktop.control"
    NETWORK = "network"
    MICROPHONE = "microphone"
    CAMERA = "camera"
    CLIPBOARD_READ = "clipboard.read"
    CLIPBOARD_WRITE = "clipboard.write"


class SkillError(str, Enum):
    """The standard error codes (steps 5, 12)."""

    SKILL_NOT_FOUND = "SKILL_NOT_FOUND"
    SKILL_DISABLED = "SKILL_DISABLED"
    SKILL_INVALID = "SKILL_INVALID"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    DEPENDENCY_MISSING = "DEPENDENCY_MISSING"
    TOOL_UNAVAILABLE = "TOOL_UNAVAILABLE"
    CAPABILITY_UNAVAILABLE = "CAPABILITY_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    TRUST_REFUSED = "TRUST_REFUSED"


@dataclass(frozen=True)
class PermissionGrant:
    """One permission the user granted to one skill, optionally scoped.

    `scope` is a named location ("documents") or empty for unscoped. An empty
    scope is *not* unrestricted: the tool layer's own workspace confinement
    still applies underneath. It means "wherever a tool would already allow",
    not "anywhere".
    """

    permission: Permission
    scope: str = ""
    #: False for ALLOW ONCE — held for one execution and never persisted.
    persistent: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "permission": self.permission.value,
            "scope": self.scope,
            "persistent": self.persistent,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PermissionGrant":
        return cls(
            permission=Permission(str(data.get("permission"))),
            scope=str(data.get("scope", "")),
            persistent=bool(data.get("persistent", True)),
        )

    def covers(self, permission: Permission, path: Path | None = None) -> tuple[bool, str]:
        """Whether this grant authorises `permission` for `path`."""
        if self.permission is not permission:
            return False, "different permission"
        if not self.scope or path is None:
            return True, ""

        from automation.filesystem import NAMED_LOCATIONS, named_location

        root_name = self.scope.strip().lower().split("/")[0].split("\\")[0]
        try:
            if root_name in NAMED_LOCATIONS:
                base = named_location(root_name)
                remainder = self.scope.strip().lower()[len(root_name):].strip("/\\")
                root = (base / remainder).resolve() if remainder else base.resolve()
            else:
                root = Path(self.scope).expanduser().resolve()
            path.resolve().relative_to(root)
        except (OSError, ValueError):
            return False, f"outside the granted scope '{self.scope}'"
        return True, ""


@dataclass
class ResourceLimits:
    """Step 13. Defaults are the ceilings; a manifest may only lower them."""

    max_runtime_seconds: float = MAX_RUNTIME_SECONDS
    max_tool_calls: int = MAX_TOOL_CALLS
    max_retries: int = MAX_RETRIES
    #: Named locations this skill's filesystem calls are confined to. Empty
    #: means "whatever the tool layer already allows", not "anywhere".
    filesystem_scope: list[str] = field(default_factory=list)
    #: Hosts the skill may reach. Empty means the browser tools' own rules.
    network_scope: list[str] = field(default_factory=list)

    def clamped(self) -> "ResourceLimits":
        return ResourceLimits(
            max_runtime_seconds=max(1.0, min(self.max_runtime_seconds, MAX_RUNTIME_SECONDS)),
            max_tool_calls=max(1, min(self.max_tool_calls, MAX_TOOL_CALLS)),
            max_retries=max(0, min(self.max_retries, MAX_RETRIES)),
            filesystem_scope=list(self.filesystem_scope),
            network_scope=list(self.network_scope),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_runtime_seconds": self.max_runtime_seconds,
            "max_tool_calls": self.max_tool_calls,
            "max_retries": self.max_retries,
            "filesystem_scope": self.filesystem_scope,
            "network_scope": self.network_scope,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResourceLimits":
        return cls(
            max_runtime_seconds=float(data.get("max_runtime_seconds", MAX_RUNTIME_SECONDS)),
            max_tool_calls=int(data.get("max_tool_calls", MAX_TOOL_CALLS)),
            max_retries=int(data.get("max_retries", MAX_RETRIES)),
            filesystem_scope=[str(s) for s in data.get("filesystem_scope", [])],
            network_scope=[str(s) for s in data.get("network_scope", [])],
        ).clamped()


@dataclass
class ToolCallRecord:
    """One tool call a skill made. The audit trail of what it actually did."""

    tool: str
    success: bool
    duration_ms: int = 0
    error: str = ""
    verification: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "success": self.success,
            "duration_ms": self.duration_ms,
            "error": self.error[:200],
            "verification": self.verification,
        }


@dataclass
class SkillResult:
    """The standard result shape (step 12)."""

    status: str = "success"  # success | failed
    output: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    error_code: SkillError | None = None
    skill_id: str = ""
    skill_version: str = ""
    execution_id: str = ""
    duration_ms: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    started_at: str = field(default_factory=_now)
    finished_at: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "success"

    @classmethod
    def failure(cls, code: SkillError, message: str, **kwargs: Any) -> "SkillResult":
        return cls(status="failed", errors=[message], error_code=code, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "output": self.output,
            "verification": self.verification,
            "errors": [e[:300] for e in self.errors],
            "error_code": self.error_code.value if self.error_code else None,
            "skill_id": self.skill_id,
            "skill_version": self.skill_version,
            "execution_id": self.execution_id,
            "duration_ms": self.duration_ms,
            "tool_calls": [t.to_dict() for t in self.tool_calls],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class SkillRecord:
    """One installed skill, as persisted (steps 1, 3, 21)."""

    skill_id: str
    name: str = ""
    version: str = "0.0.0"
    description: str = ""
    kind: SkillKind = SkillKind.DECLARATIVE
    status: SkillStatus = SkillStatus.DISCOVERED
    trust: SkillTrust = SkillTrust.UNKNOWN
    #: The full manifest, kept verbatim so an update can diff against it.
    manifest: dict[str, Any] = field(default_factory=dict)
    #: Where it came from: "builtin", or a path under the skills directory.
    location: str = ""
    granted: list[PermissionGrant] = field(default_factory=list)
    #: Previous versions, newest last. Drives rollback (step 10).
    history: list[dict[str, Any]] = field(default_factory=list)
    installed_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    last_error: str = ""

    @property
    def declared_permissions(self) -> list[Permission]:
        out: list[Permission] = []
        for raw in self.manifest.get("permissions", []):
            try:
                permission = Permission(str(raw))
            except ValueError:
                continue
            if permission not in out:
                out.append(permission)
        return out

    @property
    def declared_tools(self) -> list[str]:
        return [str(t) for t in self.manifest.get("tools", [])]

    @property
    def ungranted_permissions(self) -> list[Permission]:
        held = {g.permission for g in self.granted if g.persistent}
        return [p for p in self.declared_permissions if p not in held]

    @property
    def limits(self) -> ResourceLimits:
        return ResourceLimits.from_dict(self.manifest.get("limits") or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "kind": self.kind.value,
            "status": self.status.value,
            "trust": self.trust.value,
            "manifest": self.manifest,
            "location": self.location,
            "granted": [g.to_dict() for g in self.granted],
            "history": self.history[-10:],
            "installed_at": self.installed_at,
            "updated_at": self.updated_at,
            "last_error": self.last_error[:300],
            # Derived, for the UI. Never read back as authority.
            "permissions": [p.value for p in self.declared_permissions],
            "tools": self.declared_tools,
            "dependencies": [str(d) for d in self.manifest.get("dependencies", [])],
            "ungranted_permissions": [p.value for p in self.ungranted_permissions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillRecord":
        grants: list[PermissionGrant] = []
        for raw in data.get("granted", []):
            try:
                grants.append(PermissionGrant.from_dict(raw))
            except (ValueError, TypeError):
                continue

        def _enum(cls_, raw, fallback):  # noqa: ANN001
            try:
                return cls_(str(raw))
            except ValueError:
                return fallback

        return cls(
            skill_id=str(data.get("skill_id", "")),
            name=str(data.get("name", "")),
            version=str(data.get("version", "0.0.0")),
            description=str(data.get("description", "")),
            kind=_enum(SkillKind, data.get("kind"), SkillKind.DECLARATIVE),
            status=_enum(SkillStatus, data.get("status"), SkillStatus.DISCOVERED),
            # An unrecognised trust string degrades to UNKNOWN, never to
            # TRUSTED: a corrupted or hand-edited record must not promote
            # itself into being importable.
            trust=_enum(SkillTrust, data.get("trust"), SkillTrust.UNKNOWN),
            manifest=dict(data.get("manifest") or {}),
            location=str(data.get("location", "")),
            granted=grants,
            history=list(data.get("history") or []),
            installed_at=str(data.get("installed_at") or _now()),
            updated_at=str(data.get("updated_at") or _now()),
            last_error=str(data.get("last_error", "")),
        )


@dataclass
class ExecutionContext:
    """Everything one skill execution is allowed to know and do (step 12)."""

    skill_id: str
    skill_version: str
    inputs: dict[str, Any] = field(default_factory=dict)
    permissions: list[PermissionGrant] = field(default_factory=list)
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    execution_id: str = field(default_factory=lambda: _new_id("skx"))
    #: Set when a workflow or another skill invoked this one.
    parent_id: str = ""
    timeout: float = MAX_RUNTIME_SECONDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "skill_version": self.skill_version,
            "execution_id": self.execution_id,
            "inputs": self.inputs,
            "permissions": [p.to_dict() for p in self.permissions],
            "limits": self.limits.to_dict(),
            "parent_id": self.parent_id,
            "timeout": self.timeout,
        }
