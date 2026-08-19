"""Deriving a step's contract from the tool it names (phase 12, steps 9, 10, 13, 14, 29).

A workflow step declares a risk level, a permission set and a verification
method. Those three could be typed by hand into every template and every
AI-generated workflow — and then they would be wrong, because the person writing
the step is guessing at facts the registry already states.

So they are derived instead. The registry knows each tool's category, its
permission level, whether it is destructive and whether it reaches the network;
`intelligence.actions` already maps tools to a verification method; and
`intelligence.profiles` knows how a given application is best observed. This
module is the single place those are combined.

The consequence worth stating: a workflow cannot under-declare. If a step names
`delete_file`, it gets HIGH risk and `filesystem.write` whatever the definition
claimed, because the claim is overwritten from the registry rather than merged
with it. An AI that writes `"risk": "LOW"` next to `delete_file` achieves
nothing.
"""

from __future__ import annotations

from intelligence.actions import RiskLevel
from workflows.models import Permission, Verification, WorkflowStep

#: Category -> the permission a tool in it needs at read level / at write level.
_CATEGORY_PERMISSIONS: dict[str, tuple[Permission | None, Permission | None]] = {
    "filesystem": (Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE),
    "browser": (Permission.BROWSER_READ, Permission.BROWSER_WRITE),
    "input": (Permission.DESKTOP_CONTROL, Permission.DESKTOP_CONTROL),
    "applications": (Permission.DESKTOP_CONTROL, Permission.DESKTOP_CONTROL),
    # Observation and system queries read state without changing it. Giving
    # them a permission would train the user to click through prompts that
    # never mattered, which is how a real prompt gets clicked through too.
    "observation": (None, None),
    "system": (None, None),
    "general": (None, None),
}

#: `intelligence.actions.VerificationMethod` -> the `Verification.method`
#: vocabulary the workflow model uses.
_METHOD_NAMES = {
    "window_state": "window_detection",
    "process_state": "process",
    "filesystem": "filesystem",
    "dom": "dom",
    "accessibility": "accessibility",
    "visual_diff": "visual_diff",
    "none": "none",
}

#: Fallback when `intelligence.actions` has no entry for a tool. That map lists
#: tools individually, so anything added since — `move_item`, `rename_item` —
#: falls through it. A category-level answer is still a real answer: whatever
#: else `move_item` does, the filesystem is where its effect can be seen.
#: Without this, a MEDIUM-risk step would declare no verification and the
#: validator would refuse the workflow, which is a correct refusal of an
#: incorrect derivation.
_CATEGORY_VERIFICATION = {
    "filesystem": "filesystem",
    "browser": "dom",
    "applications": "window_detection",
    "input": "visual_diff",
    "observation": "none",
    "system": "none",
}


def risk_for(tool: str) -> RiskLevel:
    """The registry's view of how dangerous a tool is.

    An unregistered tool is HIGH, not LOW. The workflow will be refused by the
    validator either way, but a report that shows an unknown step as harmless
    while it waits to be fixed is the wrong default.
    """
    from automation.registry import registry

    if not registry.has(tool):
        return RiskLevel.HIGH

    spec = registry.get(tool)
    risk = RiskLevel.from_level(int(spec.permission_level))
    if spec.destructive and risk.numeric < RiskLevel.HIGH.numeric:
        risk = RiskLevel.HIGH
    return risk


def permissions_for(tool: str) -> list[Permission]:
    """Every permission a tool needs, derived from its registration."""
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

    # `external` is the registry's own word for "this leaves the machine".
    if spec.external and Permission.NETWORK not in found:
        found.append(Permission.NETWORK)

    return found


def verification_for(tool: str, *, application: str = "", timeout: float = 10.0) -> Verification:
    """How a step running `tool` should prove it worked.

    When an application is named, its Phase 11 profile gets the first say — the
    profile is the module that knows Chrome exposes a DOM and Notepad does not,
    and duplicating that judgement here would let the two drift apart (step 29).
    """
    from automation.registry import registry
    from intelligence.actions import from_plan_step

    action = from_plan_step({"tool": tool, "parameters": {}})
    method = _METHOD_NAMES.get(action.verification_method.value, "none")

    if method == "none" and registry.has(tool):
        method = _CATEGORY_VERIFICATION.get(registry.get(tool).category, "none")

    if application:
        from intelligence.profiles import ObservationSource, profiles

        profile = profiles.get(application)
        preferred = profile.observation_sources[0] if profile.observation_sources else None
        # Only upgrade a claim we could not make otherwise. A tool that already
        # says "filesystem" should not be talked into "dom" by the profile of
        # whatever application happens to be named alongside it.
        if method == "none" and preferred is not None:
            method = {
                ObservationSource.DOM: "dom",
                ObservationSource.ACCESSIBILITY: "accessibility",
                ObservationSource.WINDOW_METADATA: "window_detection",
                ObservationSource.SYSTEM_API: "process",
                ObservationSource.OCR: "visual_diff",
                ObservationSource.VISION: "visual_diff",
            }.get(preferred, "none")

    return Verification(method=method, expected_state="", timeout=timeout)


def apply_contract(step: WorkflowStep, *, application: str = "") -> WorkflowStep:
    """Overwrite a step's risk, permissions and verification from the registry.

    Mutates and returns the step. Called on every step of every workflow before
    it is validated or saved, so a definition's own claims about its danger are
    never the ones that end up being enforced.
    """
    from workflows.models import StepKind

    if not step.action:
        return step

    # A SKILL step's `action` is a skill id, not a tool name. Deriving from the
    # tool registry would look it up, find nothing, and mark it HIGH risk with
    # no permissions — a confident answer to the wrong question. The skill's own
    # manifest already fixed its risk and permissions at install time.
    if step.kind is StepKind.SKILL:
        return step

    step.risk = risk_for(step.action)
    step.permissions = permissions_for(step.action)

    if step.verification.method == "none":
        step.verification = verification_for(
            step.action, application=application, timeout=min(step.timeout, 30.0)
        )

    return step
