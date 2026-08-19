"""Nexus skills (phase 13).

An extensible capability layer: skills, tools, extensions and connectors can be
added without changing Nexus core logic for each one.

    Extension -> Validation -> Registration -> Permission -> Policy
              -> Execution -> Observation -> Verification -> Audit

``models``      lifecycle, trust, permission grants, results, resource limits
``manifest``    the versioned manifest format and its validation
``registry``    the one authoritative skill registry
``store``       signed persistence for records, executions and events
``base``        the `Skill` interface a Python skill implements
``context``     the only Nexus API a running skill gets
``runner``      execution: pre-flight, limits, verification, telemetry
``lifecycle``   install, enable, disable, update, rollback, remove, trust
``discovery``   capability discovery, model-facing selection, composition
``devmode``     validate / test / reload / inspect a local package
``builtin``     six working skills
``manager``     startup, reconciliation and status

Two properties hold across all of it.

**A skill gains no authority by being a skill.** Every action goes through
`agent.executor`, so the policy engine, permission broker, verifier and audit
log see identical traffic to a workflow step or a one-off task. On top of that,
`SkillContext` enforces the skill's *own* declared contract: only manifest-
declared tools, only granted permissions, only within a granted path scope, and
within its resource limits.

**Untrusted code is not imported.** Declarative skills carry no code at all and
are safe to install from anywhere. Python skills are arbitrary code execution by
construction — an imported module owns the process — so the boundary is placed
where it can actually hold, at import time, rather than pretending an in-process
sandbox exists. `SkillContext` constrains cooperative code and makes its
behaviour auditable; it is not claimed to contain hostile code.
"""

from __future__ import annotations

from skills.base import Skill
from skills.context import SkillContext, SkillRefused, ToolOutcome
from skills.discovery import (
    Capability,
    ChainStep,
    Selection,
    SkillSelection,
    capabilities,
    catalogue,
    choose,
    compose,
    select_skill,
)
from skills.manager import manager
from skills.manifest import (
    SkillManifest,
    ValidationReport,
    permissions_for_tool,
    satisfies,
    validate_manifest,
)
from skills.models import (
    ExecutionContext,
    Permission,
    PermissionGrant,
    ResourceLimits,
    SkillError,
    SkillKind,
    SkillRecord,
    SkillResult,
    SkillStatus,
    SkillTrust,
)
from skills.registry import registry
from skills.runner import run_skill
from skills.store import executions as execution_store
from skills.store import skills as skill_store

__all__ = [
    "Skill",
    "SkillContext",
    "SkillRefused",
    "ToolOutcome",
    "Capability",
    "ChainStep",
    "Selection",
    "SkillSelection",
    "capabilities",
    "catalogue",
    "choose",
    "compose",
    "select_skill",
    "manager",
    "SkillManifest",
    "ValidationReport",
    "permissions_for_tool",
    "satisfies",
    "validate_manifest",
    "ExecutionContext",
    "Permission",
    "PermissionGrant",
    "ResourceLimits",
    "SkillError",
    "SkillKind",
    "SkillRecord",
    "SkillResult",
    "SkillStatus",
    "SkillTrust",
    "registry",
    "run_skill",
    "execution_store",
    "skill_store",
]
