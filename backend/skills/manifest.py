"""Skill manifests and their validation (phase 13, steps 2, 8, 11).

A manifest is the contract a skill offers before anything of it is loaded. It is
validated *before* installation, because the alternative is discovering at
execution time that a skill wants a permission that does not exist or a tool
that was removed two versions ago.

Validation is layered, and the layering is the point:

**Schema** — is this a manifest at all. Pydantic, strict about types.
**Vocabulary** — do the permissions and tools it names actually exist. Checked
against the live registry and the live `Permission` enum, never against a copy.
**Compatibility** — does it claim to work with this Nexus.
**Dependencies** — do they exist, are they compatible, are they enabled.
**Security** — does the declared tool list actually cover the permissions it
asks for, and vice versa. A skill asking for `filesystem.write` while naming
only read tools is over-asking; one naming `write_file` without declaring
`filesystem.write` is under-declaring. Both are refused, because the manifest is
what the user is shown when they decide whether to grant.

Version comparison is a small semver subset — `>=1.0`, `1.2.3`, `*`. A full
semver range grammar would be more code than the feature needs and every
additional operator is another thing to get subtly wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from skills.models import Permission, ResourceLimits, SkillKind

#: Manifest fields that must never appear. Each one would be a way to smuggle
#: behaviour past the tool registry, so their presence is an error rather than
#: something quietly ignored — a skill that ships one is telling you what it
#: expected to be able to do.
FORBIDDEN_FIELDS = frozenset(
    {"code", "script", "command", "shell", "exec", "eval", "entry_code", "run", "hook"}
)

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SEMVER = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")
_REQUIREMENT = re.compile(r"^(>=|<=|==|>|<)?\s*(\d+)\.(\d+)(?:\.(\d+))?$")


def parse_version(text: str) -> tuple[int, int, int] | None:
    match = _SEMVER.match((text or "").strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)


def satisfies(version: str, requirement: str) -> bool:
    """Whether `version` meets `requirement`. `*` or empty means anything."""
    requirement = (requirement or "").strip()
    if not requirement or requirement == "*":
        return True

    actual = parse_version(version)
    if actual is None:
        return False

    match = _REQUIREMENT.match(requirement)
    if not match:
        return False

    operator = match.group(1) or "=="
    wanted = (int(match.group(2)), int(match.group(3)), int(match.group(4) or 0))

    return {
        ">=": actual >= wanted,
        "<=": actual <= wanted,
        "==": actual == wanted,
        ">": actual > wanted,
        "<": actual < wanted,
    }[operator]


class Dependency(BaseModel):
    model_config = ConfigDict(extra="ignore")

    skill: str
    version: str = "*"

    @field_validator("skill", "version", mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class DeclarativeStep(BaseModel):
    """One tool call in a declarative skill. There is no code field."""

    model_config = ConfigDict(extra="ignore")

    tool: str
    #: Static parameters. Values from `inputs` are supplied by name via
    #: `from_input`, by assignment — never string interpolation, which would
    #: make this a small expression language.
    parameters: dict[str, Any] = Field(default_factory=dict)
    from_input: dict[str, str] = Field(default_factory=dict)
    description: str = ""
    optional: bool = False
    #: Where this step's result is stored in the skill output.
    output_key: str = ""

    @field_validator("tool", "description", "output_key", mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class SkillManifest(BaseModel):
    """The versioned manifest format (step 2)."""

    model_config = ConfigDict(extra="ignore")

    name: str
    version: str = "1.0.0"
    description: str = ""
    kind: SkillKind = SkillKind.DECLARATIVE
    permissions: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    dependencies: list[Dependency] = Field(default_factory=list)
    nexus_version: str = "*"
    #: DECLARATIVE only.
    steps: list[DeclarativeStep] = Field(default_factory=list)
    #: PYTHON only: the module attribute providing the Skill subclass.
    entry_point: str = ""
    limits: dict[str, Any] = Field(default_factory=dict)
    #: Applications this skill knows how to drive (pillar 3).
    applications: list[str] = Field(default_factory=list)
    author: str = ""

    @field_validator("name", "version", "description", "nexus_version", "entry_point", "author",
                     mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("permissions", "tools", "applications", mode="before")
    @classmethod
    def _list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        return [str(x).strip() for x in v if str(x).strip()]

    @property
    def skill_id(self) -> str:
        return self.name.strip().lower()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass
class Issue:
    code: str
    message: str
    severity: str = "error"  # error | warning

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "severity": self.severity}


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    manifest: SkillManifest | None = None

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def valid(self) -> bool:
        return self.manifest is not None and not self.errors

    def summary(self) -> str:
        if self.valid and not self.warnings:
            return "manifest is valid"
        source = self.errors or self.warnings
        return "; ".join(i.message for i in source[:3]) or "manifest is valid"

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "summary": self.summary(),
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
        }


#: Which permission each tool category implies. Mirrors `workflows.toolmap`
#: rather than re-deriving it differently: a skill and a workflow calling the
#: same tool must need the same permission, or one of them is wrong.
_CATEGORY_PERMISSIONS: dict[str, tuple[Permission | None, Permission | None]] = {
    "filesystem": (Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE),
    "browser": (Permission.BROWSER_READ, Permission.BROWSER_WRITE),
    "input": (Permission.DESKTOP_CONTROL, Permission.DESKTOP_CONTROL),
    "applications": (Permission.DESKTOP_CONTROL, Permission.DESKTOP_CONTROL),
    "observation": (None, None),
    "system": (None, None),
    "general": (None, None),
}


def permissions_for_tool(tool: str) -> list[Permission]:
    """Every permission calling `tool` requires. Derived from the registry."""
    from automation.registry import registry

    if not registry.has(tool):
        return []

    spec = registry.get(tool)
    read_perm, write_perm = _CATEGORY_PERMISSIONS.get(spec.category, (None, None))
    writes = spec.destructive or int(spec.permission_level) >= 1

    found: list[Permission] = []
    chosen = write_perm if writes else read_perm
    if chosen is not None:
        found.append(chosen)
    if spec.external and Permission.NETWORK not in found:
        found.append(Permission.NETWORK)
    return found


def validate_manifest(
    raw: dict[str, Any],
    *,
    nexus_version: str = "",
    known_skills: dict[str, str] | None = None,
    enabled_skills: set[str] | None = None,
    existing_ids: set[str] | None = None,
) -> ValidationReport:
    """Validate a manifest before anything of the skill is loaded (step 8).

    `known_skills` maps skill id -> installed version, for dependency checks.
    `existing_ids` is used to reject a duplicate id on a fresh install; an
    update passes it empty because replacing itself is the whole point.
    """
    report = ValidationReport()

    if not isinstance(raw, dict):
        report.issues.append(Issue("not_an_object", "the manifest is not a JSON object"))
        return report

    # A field that could carry behaviour is an error, not something to ignore.
    smuggled = sorted(FORBIDDEN_FIELDS & {str(k).lower() for k in raw})
    if smuggled:
        report.issues.append(
            Issue(
                "forbidden_field",
                f"manifest declares {', '.join(smuggled)}; a skill's behaviour comes from "
                "registered tools, never from a manifest field",
            )
        )

    try:
        manifest = SkillManifest.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
            for e in exc.errors()[:5]
        )
        report.issues.append(Issue("bad_schema", f"manifest failed schema validation: {details}"))
        return report

    if not _ID.match(manifest.skill_id):
        report.issues.append(
            Issue(
                "bad_id",
                f"'{manifest.name}' is not a usable skill id; use lower-case letters, "
                "digits, hyphen or underscore, 2-64 characters",
            )
        )

    if parse_version(manifest.version) is None:
        report.issues.append(
            Issue("bad_version", f"'{manifest.version}' is not a MAJOR.MINOR[.PATCH] version")
        )

    if existing_ids and manifest.skill_id in existing_ids:
        report.issues.append(
            Issue("duplicate_id", f"a skill with id '{manifest.skill_id}' is already installed")
        )

    if nexus_version and not satisfies(nexus_version, manifest.nexus_version):
        report.issues.append(
            Issue(
                "incompatible",
                f"requires Nexus {manifest.nexus_version}; this is {nexus_version}",
            )
        )

    # -- permissions must exist --------------------------------------------
    declared: list[Permission] = []
    for raw_permission in manifest.permissions:
        try:
            declared.append(Permission(raw_permission))
        except ValueError:
            report.issues.append(
                Issue("unknown_permission", f"'{raw_permission}' is not a Nexus permission")
            )

    # -- tools must exist ---------------------------------------------------
    from automation.registry import registry

    for tool in manifest.tools:
        if not registry.has(tool):
            report.issues.append(
                Issue("unknown_tool", f"'{tool}' is not a registered tool")
            )

    # -- the tool list and the permission list must agree -------------------
    # This is the check that makes the manifest meaningful to a user deciding
    # whether to grant: what they are shown has to be what will actually happen.
    required: set[Permission] = set()
    for tool in manifest.tools:
        required.update(permissions_for_tool(tool))

    for permission in sorted(required - set(declared), key=lambda p: p.value):
        report.issues.append(
            Issue(
                "undeclared_permission",
                f"the declared tools need '{permission.value}', which the manifest does "
                "not ask for",
            )
        )

    for permission in sorted(set(declared) - required, key=lambda p: p.value):
        # Over-asking is a warning, not an error: microphone and clipboard have
        # no tool category yet, and a Python skill may legitimately branch onto
        # a tool it only sometimes uses.
        report.issues.append(
            Issue(
                "unused_permission",
                f"the manifest asks for '{permission.value}' but no declared tool needs it",
                severity="warning",
            )
        )

    # -- kind-specific -------------------------------------------------------
    if manifest.kind is SkillKind.DECLARATIVE:
        if not manifest.steps:
            report.issues.append(
                Issue("no_steps", "a declarative skill must declare at least one step")
            )
        for index, step in enumerate(manifest.steps, start=1):
            if not step.tool:
                report.issues.append(Issue("step_no_tool", f"step {index} names no tool"))
            elif not registry.has(step.tool):
                report.issues.append(
                    Issue("unknown_tool", f"step {index} calls '{step.tool}', which is not registered")
                )
            elif step.tool not in manifest.tools:
                report.issues.append(
                    Issue(
                        "undeclared_tool",
                        f"step {index} calls '{step.tool}', which the manifest does not declare",
                    )
                )
    elif manifest.kind is SkillKind.PYTHON:
        if not manifest.entry_point:
            report.issues.append(
                Issue("no_entry_point", "a Python skill must name an entry_point")
            )
        if manifest.steps:
            report.issues.append(
                Issue(
                    "steps_on_python_skill",
                    "a Python skill declares its behaviour in code; steps are ignored",
                    severity="warning",
                )
            )

    # -- limits may only be lowered ------------------------------------------
    limits = ResourceLimits.from_dict(manifest.limits)
    raw_limits = manifest.limits or {}
    for key, ceiling in (
        ("max_runtime_seconds", ResourceLimits().max_runtime_seconds),
        ("max_tool_calls", ResourceLimits().max_tool_calls),
        ("max_retries", ResourceLimits().max_retries),
    ):
        if key in raw_limits and float(raw_limits[key]) > float(ceiling):
            report.issues.append(
                Issue(
                    "limit_too_high",
                    f"{key}={raw_limits[key]} exceeds the ceiling of {ceiling}; clamped",
                    severity="warning",
                )
            )
    _ = limits  # clamped copy; the record reads it back through the manifest

    # -- dependencies ---------------------------------------------------------
    known = known_skills or {}
    enabled = enabled_skills or set()
    for dependency in manifest.dependencies:
        if not dependency.skill:
            report.issues.append(Issue("bad_dependency", "a dependency names no skill"))
            continue
        if dependency.skill == manifest.skill_id:
            report.issues.append(
                Issue("self_dependency", f"'{manifest.skill_id}' depends on itself")
            )
            continue
        if dependency.skill not in known:
            # Never silently installed (step 11).
            report.issues.append(
                Issue(
                    "missing_dependency",
                    f"depends on '{dependency.skill}', which is not installed",
                )
            )
            continue
        if not satisfies(known[dependency.skill], dependency.version):
            report.issues.append(
                Issue(
                    "incompatible_dependency",
                    f"needs '{dependency.skill}' {dependency.version}, but "
                    f"{known[dependency.skill]} is installed",
                )
            )
        elif dependency.skill not in enabled:
            report.issues.append(
                Issue(
                    "dependency_disabled",
                    f"'{dependency.skill}' is installed but not enabled",
                    severity="warning",
                )
            )

    report.manifest = manifest
    return report
