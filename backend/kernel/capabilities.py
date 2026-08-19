"""Capability resolution (section 6).

A plan names capabilities. This module turns a capability name into a concrete
provider -- a registered tool, an installed skill, a stored workflow, or a tool
on a trusted remote device -- and answers, before anything runs, whether that
provider actually exists and is reachable.

It resolves through the registries the project already has. There is no new
capability catalogue here, because a second list of what Nexus can do would
immediately start disagreeing with the first one:

    automation.registry      local tools
    skills.registry          installed skills
    workflows.store          stored workflows
    distributed.registry     trusted devices, and what each advertises
    intelligence.profiles    how a named application is best driven

An unresolvable capability returns `CAPABILITY_UNAVAILABLE` rather than an
empty resolution. "We know of no such thing" must never read as "it needs
nothing", which is the same rule `distributed.capabilities.required_for_tool`
already applies to unknown tools.

Learned routing is explicitly out of scope for this phase: resolution is
deterministic and reads only what is registered.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import settings
from automation.registry import ExecutionScope, registry as tool_registry
from kernel.models import CapabilityResolution, KernelError, KernelPlanStep, Provider
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.kernel.capabilities")

#: Dotted aliases the planner and the API may use for the common desktop verbs.
#: A convenience over the tool names, never a second vocabulary: every value
#: here must be a registered tool, and `unknown_aliases()` proves it at import
#: time in the tests.
ALIASES: dict[str, str] = {
    "desktop.open_application": "open_application",
    "desktop.close_application": "close_application",
    "desktop.focus_application": "focus_application",
    "desktop.list_applications": "list_applications",
    "desktop.observe": "observe_screen",
    "desktop.screenshot": "take_screenshot",
    "desktop.wait_for_window": "wait_for_window",
    "desktop.active_window": "get_active_window",
    "desktop.type_text": "type_text",
    "desktop.press_key": "press_key",
    "desktop.press_hotkey": "press_hotkey",
    "desktop.click": "mouse_click",
    "browser.open": "browser_open",
    "browser.navigate": "browser_navigate",
    "browser.search": "browser_search",
    "browser.close": "browser_close",
    "filesystem.read": "read_file",
    "filesystem.write": "write_file",
    "filesystem.list": "list_directory",
    "filesystem.create_folder": "create_folder",
    "system.info": "get_system_info",
    "system.processes": "list_processes",
}

#: Which tool a step's outcome is checked with, by tool category. The kernel's
#: deterministic verification (`kernel.verification`) uses the same names, so a
#: plan that asks for `window_exists` and a verifier that provides it are the
#: same word rather than two conventions.
_VERIFICATION_BY_CATEGORY: dict[str, str] = {
    "applications": "window_exists",
    "input": "screen_changed",
    "browser": "browser_state",
    "filesystem": "path_exists",
    "observation": "observation_recorded",
    "system": "result_reported",
    "general": "result_reported",
}

#: Categories whose tools drive the desktop; used to tag DESKTOP_ACTION.
_DESKTOP_CATEGORIES = frozenset({"applications", "input"})


def canonical(capability: str) -> str:
    """The registered name behind a capability id."""
    value = (capability or "").strip()
    if not value:
        return ""
    lowered = value.lower()
    if lowered in ALIASES:
        return ALIASES[lowered]
    for prefix in ("tool:", "skill:", "workflow:"):
        if lowered.startswith(prefix):
            return value[len(prefix):].strip()
    return value


def unknown_aliases() -> list[str]:
    """Aliases whose target tool is not registered. Should always be empty."""
    return sorted({a for a, t in ALIASES.items() if not tool_registry.has(t)})


def verification_for(tool: str) -> str:
    if not tool_registry.has(tool):
        return ""
    return _VERIFICATION_BY_CATEGORY.get(tool_registry.get(tool).category, "result_reported")


def catalogue() -> dict[str, Any]:
    """Everything the kernel can currently resolve. Drives the UI and the API."""
    from skills.registry import registry as skill_registry
    from workflows.store import workflows as workflow_store

    tools = [
        {
            "capability": s.name,
            "provider": Provider.LOCAL_TOOL.value,
            "category": s.category,
            "risk": int(s.permission_level),
            "remotable": s.scope.remotable,
            "verification": verification_for(s.name),
        }
        for s in tool_registry.all()
    ]
    skills = [
        {
            "capability": f"skill:{r.skill_id}",
            "provider": Provider.SKILL.value,
            "category": "skill",
            "risk": int(RiskLevel.MODERATE),
            "remotable": True,
            "verification": "skill_self_check",
        }
        for r in skill_registry.enabled()
    ]
    flows: list[dict[str, Any]] = []
    try:
        for workflow in workflow_store.list():
            flows.append(
                {
                    "capability": f"workflow:{workflow.workflow_id}",
                    "provider": Provider.WORKFLOW.value,
                    "category": "workflow",
                    "risk": int(RiskLevel.MODERATE),
                    "remotable": False,
                    "verification": "workflow_steps",
                }
            )
    except Exception as exc:  # noqa: BLE001 - a bad store must not break the API
        log.debug("workflow catalogue unavailable: %s", exc)

    return {
        "aliases": dict(ALIASES),
        "capabilities": tools + skills + flows,
        "counts": {"tools": len(tools), "skills": len(skills), "workflows": len(flows)},
    }


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def _unavailable(capability: str, reason: str, code: KernelError) -> CapabilityResolution:
    return CapabilityResolution(
        capability=capability,
        available=False,
        reason=reason,
        error_code=code,
        risk=RiskLevel.HIGH_RISK,
    )


def _profile_for(step: KernelPlanStep) -> dict[str, Any]:
    """Application-profile hints for a step that names an application (29.3).

    Advisory only: the profile influences how a step is observed and verified,
    never whether it is allowed. Nothing here can lower a risk level.
    """
    name = str(
        step.target
        or step.parameters.get("name")
        or step.parameters.get("application")
        or ""
    ).strip()
    if not name:
        return {}
    try:
        from intelligence.profiles import profiles

        if not profiles.known(name):
            return {}
        profile = profiles.get(name)
        return {
            "application": profile.name,
            "observation": (
                profile.preferred_observation.value if profile.preferred_observation else ""
            ),
            "method": profile.preferred_method.value if profile.preferred_method else "",
            "known": True,
        }
    except Exception as exc:  # noqa: BLE001 - a profile is a hint, never a gate
        log.debug("profile lookup failed for %r: %s", name, exc)
        return {}


def _resolve_skill(skill_id: str, capability: str) -> CapabilityResolution:
    from skills.models import SkillStatus, SkillTrust
    from skills.registry import registry as skill_registry

    record = skill_registry.get(skill_id)
    if record is None:
        return _unavailable(
            capability, f"no skill '{skill_id}' is installed", KernelError.CAPABILITY_UNAVAILABLE
        )
    if record.trust is SkillTrust.BLOCKED:
        return _unavailable(
            capability, f"skill '{skill_id}' is blocked", KernelError.POLICY_BLOCKED
        )
    if record.status is not SkillStatus.ENABLED:
        return _unavailable(
            capability,
            f"skill '{skill_id}' is {record.status.value}, not enabled",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    held = {g.permission for g in record.granted}
    missing = [p.value for p in record.declared_permissions if p not in held]
    return CapabilityResolution(
        capability=capability,
        provider=Provider.SKILL,
        available=not missing,
        permissions=[p.value for p in record.declared_permissions],
        risk=RiskLevel.MODERATE,
        verification="skill_self_check",
        handle=record.skill_id,
        reason=(
            "" if not missing else "skill permissions not granted: " + ", ".join(missing)
        ),
        error_code=None if not missing else KernelError.PERMISSION_DENIED,
    )


def _resolve_workflow(workflow_id: str, capability: str) -> CapabilityResolution:
    from workflows.store import workflows as workflow_store

    workflow = workflow_store.load(workflow_id)
    if workflow is None:
        # Workflows are addressed by id, but a user names them. Fall back to a
        # case-insensitive name match so "Daily Workspace" resolves.
        wanted = workflow_id.strip().lower()
        for candidate in workflow_store.list():
            if candidate.name.strip().lower() == wanted:
                workflow = candidate
                break
    if workflow is None:
        return _unavailable(
            capability,
            f"no workflow '{workflow_id}' is stored",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    unapproved = [p.value for p in workflow.unapproved_permissions]
    return CapabilityResolution(
        capability=capability,
        provider=Provider.WORKFLOW,
        available=not unapproved,
        permissions=[p.value for p in workflow.required_permissions],
        risk=RiskLevel.MODERATE,
        verification="workflow_steps",
        handle=workflow.workflow_id,
        reason=(
            "" if not unapproved else "workflow permissions not granted: " + ", ".join(unapproved)
        ),
        error_code=None if not unapproved else KernelError.PERMISSION_DENIED,
    )


def _resolve_remote(tool: str, capability: str, device_id: str) -> CapabilityResolution:
    """A tool on another computer. Trust first, then capability."""
    from distributed.capabilities import missing_on, required_for_tool
    from distributed.registry import registry as device_registry

    if not settings.distributed_enabled:
        return _unavailable(
            capability,
            "multi-computer execution is disabled on this machine",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    device = device_registry.get(device_id)
    if device is None:
        return _unavailable(
            capability, f"no device '{device_id}' is known", KernelError.CAPABILITY_UNAVAILABLE
        )
    if not device.trust_state.may_execute:
        return _unavailable(
            capability,
            f"device '{device.name}' is {device.trust_state.value}, not trusted",
            KernelError.DEVICE_UNTRUSTED,
        )

    spec = tool_registry.get(tool) if tool_registry.has(tool) else None
    if spec is None:
        return _unavailable(
            capability, f"'{tool}' is not a registered tool", KernelError.CAPABILITY_UNAVAILABLE
        )
    if spec.scope is not ExecutionScope.ANY:
        return _unavailable(
            capability,
            f"'{tool}' is local-only and is never dispatched to another device",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    required = required_for_tool(tool)
    missing = missing_on(device, required)
    if missing:
        return _unavailable(
            capability,
            f"'{device.name}' does not advertise: {', '.join(missing)}",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    resolution = CapabilityResolution(
        capability=capability,
        provider=Provider.REMOTE_TOOL,
        target=device.device_id,
        available=device.status.can_receive_tasks,
        permissions=required,
        risk=spec.permission_level,
        verification=verification_for(tool),
        handle=tool,
    )
    if not resolution.available:
        resolution.reason = f"'{device.name}' is {device.status.value}"
        resolution.error_code = KernelError.DEVICE_UNREACHABLE
    return resolution


def resolve(step: KernelPlanStep, *, target_device: str = "") -> CapabilityResolution:
    """Resolve one plan step. Never raises; an unresolvable step is a result."""
    capability = (step.capability or "").strip()
    if not capability:
        return _unavailable("", "the step names no capability", KernelError.CAPABILITY_UNAVAILABLE)

    lowered = capability.lower()
    name = canonical(capability)

    if lowered.startswith("skill:"):
        return _resolve_skill(name.lower(), capability)
    if lowered.startswith("workflow:"):
        return _resolve_workflow(name, capability)

    device = (step.target if lowered.startswith("remote:") else target_device or "").strip()
    if lowered.startswith("remote:"):
        remote_tool, _, remote_device = name.partition("@")
        name = remote_tool.strip()
        device = (remote_device or target_device).strip()

    if device:
        resolution = _resolve_remote(name, capability, device)
        resolution.profile = _profile_for(step)
        return resolution

    if not tool_registry.has(name):
        return _unavailable(
            capability,
            f"'{capability}' is not a registered capability",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    spec = tool_registry.get(name)
    provider = (
        Provider.DESKTOP_ACTION if spec.category in _DESKTOP_CATEGORIES else Provider.LOCAL_TOOL
    )
    return CapabilityResolution(
        capability=capability,
        provider=provider,
        target="",
        available=True,
        permissions=[f"tool:{spec.name}"],
        risk=spec.permission_level,
        verification=step.verification or verification_for(name),
        handle=spec.name,
        profile=_profile_for(step),
    )


def resolve_plan(
    steps: list[KernelPlanStep], *, target_device: str = ""
) -> list[CapabilityResolution]:
    return [resolve(step, target_device=target_device) for step in steps]
