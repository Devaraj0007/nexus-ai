"""The tool registry — the only way an action can reach the operating system.

Nothing executes unless it is registered here with a schema, a risk floor and
an executor. There is deliberately no generic `run_command` / `eval` tool.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Iterator

from pydantic import BaseModel, ValidationError

from security.risk_classifier import RiskLevel


class ExecutionScope(str, Enum):
    """Where a tool may run (phase 14, step 12).

    ``ANY`` is the default and means "this tool may run on this computer or, if
    a trusted device advertises the capability, on that one". It is not a grant:
    the target device re-checks its own policy, capability and permissions
    before running anything, so a remotable tool is still refused by a machine
    that does not want it.

    ``LOCAL`` means the tool is meaningless or unsafe across a device boundary
    and is never dispatched. The six that carry it are not an arbitrary list —
    they are the ones whose parameters are *this screen's* coordinates, or which
    hold state between calls on the input device. Sending "move to (840, 210)"
    to a machine with a different display is not automation, it is a guess, and
    a `key_down` whose matching `key_up` is lost to a dropped connection leaves
    a key held on somebody else's keyboard.
    """

    ANY = "any"
    LOCAL = "local"

    @property
    def remotable(self) -> bool:
        return self is ExecutionScope.ANY


class ToolError(Exception):
    """Raised by an executor when the action could not be completed."""

    def __init__(self, message: str, *, recoverable: bool = True, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.recoverable = recoverable
        self.hint = hint


class ToolNotFound(ToolError):
    def __init__(self, name: str) -> None:
        super().__init__(f"Tool '{name}' is not registered", recoverable=False)
        self.name = name


@dataclass
class ToolResult:
    """Uniform return shape for every tool."""

    success: bool
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    evidence: str | None = None  # path to a screenshot, when one was taken
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "data": self.data,
            "error": self.error,
            "evidence": self.evidence,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def ok(cls, message: str = "", **data: Any) -> "ToolResult":
        return cls(success=True, message=message, data=data)

    @classmethod
    def fail(cls, error: str, **data: Any) -> "ToolResult":
        return cls(success=False, error=error, message=error, data=data)


Executor = Callable[[BaseModel], Awaitable[ToolResult]]
Validator = Callable[[BaseModel], None]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params_model: type[BaseModel]
    permission_level: RiskLevel
    executor: Executor
    category: str = "general"
    destructive: bool = False
    #: Blocked outright when NEXUS_AUTOMATION_MODE=test
    blocked_in_test_mode: bool = False
    #: Reaches the network / the outside world
    external: bool = False
    #: Needs the expected window focused; triggers hijack checks
    requires_focus: bool = False
    #: Extra parameter checks beyond the pydantic schema
    validator: Validator | None = None
    #: Short natural-language example for the planner prompt
    example: str = ""
    #: Whether this tool may be dispatched to another device (phase 14)
    scope: ExecutionScope = ExecutionScope.ANY

    def parse(self, parameters: dict[str, Any]) -> BaseModel:
        """Validate raw parameters into the typed model."""
        try:
            model = self.params_model.model_validate(parameters or {})
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()[:5]
            )
            raise ToolError(
                f"Invalid parameters for '{self.name}': {details}", recoverable=True
            ) from exc
        if self.validator is not None:
            self.validator(model)
        return model

    def schema(self) -> dict[str, Any]:
        return self.params_model.model_json_schema()


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        *,
        description: str,
        params_model: type[BaseModel],
        permission_level: RiskLevel,
        category: str = "general",
        destructive: bool = False,
        blocked_in_test_mode: bool = False,
        external: bool = False,
        requires_focus: bool = False,
        validator: Validator | None = None,
        example: str = "",
        scope: ExecutionScope = ExecutionScope.ANY,
    ) -> Callable[[Executor], Executor]:
        """Decorator registering an async executor as a callable tool."""

        def decorator(fn: Executor) -> Executor:
            if name in self._tools:
                raise RuntimeError(f"Duplicate tool registration: {name}")
            self._tools[name] = ToolSpec(
                name=name,
                description=description,
                params_model=params_model,
                permission_level=permission_level,
                executor=fn,
                category=category,
                destructive=destructive,
                blocked_in_test_mode=blocked_in_test_mode,
                external=external,
                requires_focus=requires_focus,
                validator=validator,
                example=example,
                scope=scope,
            )
            return fn

        return decorator

    def remotable(self, name: str) -> bool:
        """Whether this tool may be dispatched to another device (step 12)."""
        spec = self._tools.get(name)
        return spec is not None and spec.scope.remotable

    def get(self, name: str) -> ToolSpec:
        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFound(name)
        return spec

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def all(self) -> list[ToolSpec]:
        return [self._tools[n] for n in sorted(self._tools)]

    def by_category(self) -> dict[str, list[ToolSpec]]:
        out: dict[str, list[ToolSpec]] = {}
        for spec in self.all():
            out.setdefault(spec.category, []).append(spec)
        return out

    def __iter__(self) -> Iterator[ToolSpec]:
        return iter(self.all())

    def __len__(self) -> int:
        return len(self._tools)

    def catalogue(self) -> list[dict[str, Any]]:
        """Machine-readable catalogue for the API and the frontend."""
        return [
            {
                "name": s.name,
                "description": s.description,
                "category": s.category,
                "permission_level": int(s.permission_level),
                "risk_label": s.permission_level.label,
                "destructive": s.destructive,
                "external": s.external,
                "blocked_in_test_mode": s.blocked_in_test_mode,
                "scope": s.scope.value,
                "parameters": s.schema(),
            }
            for s in self.all()
        ]

    def prompt_manifest(self) -> str:
        """Compact tool list injected into the planner's system prompt."""
        lines: list[str] = []
        for category, specs in self.by_category().items():
            lines.append(f"\n## {category}")
            for s in specs:
                props = s.params_model.model_json_schema().get("properties", {})
                required = set(s.params_model.model_json_schema().get("required", []))
                params = ", ".join(
                    f"{k}: {v.get('type', 'any')}{'' if k in required else '?'}"
                    for k, v in props.items()
                ) or "none"
                lines.append(f"- {s.name}({params}) — {s.description} [L{int(s.permission_level)}]")
                if s.example:
                    lines.append(f"    e.g. {s.example}")
        return "\n".join(lines)


registry = ToolRegistry()


async def timed(fn: Callable[[], Awaitable[ToolResult]]) -> ToolResult:
    """Run an executor and stamp the elapsed time onto its result."""
    start = time.perf_counter()
    result = await fn()
    result.duration_ms = int((time.perf_counter() - start) * 1000)
    return result
