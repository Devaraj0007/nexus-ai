"""Capability discovery (phase 13, steps 5, 15, 17).

What Nexus — and a model acting on its behalf — is allowed to know about what
it can do, and the one path by which a model's *choice* becomes an execution.

The rule the spec states and this module enforces: **AI may select only
registered capabilities, and must never invent one.** That is enforced
structurally rather than by prompting. `select_skill` takes a name and looks it
up; a name that does not resolve returns `CAPABILITY_UNAVAILABLE` with the list
of things that do exist. There is no branch in which an unrecognised skill name
becomes an attempt to run something.

`SkillSelection` is the model's contract. It names a skill and supplies inputs
as a typed object — no code, no tool names, no permission grants. A model cannot
widen what a skill may do by asking nicely, because the skill's own manifest
already fixed that at install time and the grant is the user's.

Composition (step 17) lives here too, for the same reason: a chain is a list of
skill *names* with a declared mapping between one's output and the next one's
input. There is no step in a chain that runs code, and one skill cannot call
another directly — `compose` walks the list through `run_skill`, so every hop
passes the full pre-flight again.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from skills.models import SkillError, SkillResult, SkillStatus
from skills.registry import registry

log = logging.getLogger("nexus.skills.discovery")

#: A chain may not be longer than this. Composition is for "research then
#: write", not for building a program out of skills.
MAX_CHAIN = 6


@dataclass
class Capability:
    """One thing Nexus can do, as offered to a planner."""

    skill_id: str
    name: str
    description: str
    inputs: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    applications: list[str] = field(default_factory=list)
    available: bool = True
    unavailable_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "inputs": self.inputs,
            "tools": self.tools,
            "permissions": self.permissions,
            "applications": self.applications,
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
        }


def _declared_inputs(manifest: dict[str, Any]) -> list[str]:
    """Input names a declarative skill reads, so a planner knows what to supply.

    Python skills declare nothing machine-readable here — their inputs live in
    code — so this returns what can actually be known rather than guessing.
    """
    names: set[str] = set()
    for step in manifest.get("steps") or []:
        if isinstance(step, dict):
            for input_name in (step.get("from_input") or {}).values():
                names.add(str(input_name))
    return sorted(names)


def capabilities(*, include_unavailable: bool = False) -> list[Capability]:
    """Every skill a planner may choose from (step 5).

    Only ENABLED skills are available. A disabled or ungranted skill is either
    omitted or reported with a reason — never offered as though it would run.
    """
    from automation.registry import registry as tools

    out: list[Capability] = []
    for record in registry.list():
        reason = ""
        if record.status is not SkillStatus.ENABLED:
            reason = f"the skill is {record.status.value}, not enabled"
        elif record.ungranted_permissions:
            reason = "needs permission: " + ", ".join(
                p.value for p in record.ungranted_permissions
            )
        else:
            missing = [t for t in record.declared_tools if not tools.has(t)]
            if missing:
                reason = f"needs tools that are not registered: {', '.join(missing)}"

        available = not reason
        if not available and not include_unavailable:
            continue

        out.append(
            Capability(
                skill_id=record.skill_id,
                name=record.name,
                description=record.description,
                inputs=_declared_inputs(record.manifest),
                tools=record.declared_tools,
                permissions=[p.value for p in record.declared_permissions],
                applications=[str(a) for a in record.manifest.get("applications", [])],
                available=available,
                unavailable_reason=reason,
            )
        )
    return out


def catalogue() -> dict[str, Any]:
    """Skills and tools together — the whole capability surface."""
    from automation.registry import registry as tools

    available = capabilities()
    return {
        "skills": [c.to_dict() for c in capabilities(include_unavailable=True)],
        "available_skills": [c.skill_id for c in available],
        "tools": sorted(tools.names()),
        "tool_count": len(tools),
        "skill_count": len(registry.list()),
    }


def prompt_manifest() -> str:
    """Compact skill list for a planner prompt. Only what is actually runnable.

    Unavailable skills are omitted rather than listed with a caveat: a model
    shown a name will eventually use it, and the caveat is one more thing for it
    to overlook.
    """
    lines: list[str] = []
    for capability in capabilities():
        inputs = ", ".join(capability.inputs) or "see description"
        lines.append(f"- {capability.skill_id}({inputs}) — {capability.description}")
    return "\n".join(lines) or "(no skills are currently available)"


# ---------------------------------------------------------------------------
# What a model is allowed to return (step 15)
# ---------------------------------------------------------------------------


class SkillSelection(BaseModel):
    """A model's choice of skill. Names and data only."""

    model_config = ConfigDict(extra="ignore")

    skill_id: str = Field(description="The id of an available skill")
    inputs: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""

    @field_validator("skill_id", "reasoning", mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("inputs", mode="before")
    @classmethod
    def _object(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if isinstance(v, dict):
            return v
        raise ValueError("inputs must be an object")


@dataclass
class Selection:
    """The result of resolving a model's choice against the registry."""

    ok: bool
    skill_id: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    error_code: SkillError | None = None
    reason: str = ""
    alternatives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "skill_id": self.skill_id,
            "inputs": self.inputs,
            "error_code": self.error_code.value if self.error_code else None,
            "reason": self.reason,
            "alternatives": self.alternatives,
        }


def select_skill(skill_id: str, inputs: dict[str, Any] | None = None) -> Selection:
    """Resolve a chosen skill against what actually exists (step 5).

    An invented name does not become an execution attempt. It becomes
    CAPABILITY_UNAVAILABLE plus the list of real alternatives.
    """
    wanted = (skill_id or "").strip().lower()
    available = {c.skill_id for c in capabilities()}

    if not wanted:
        return Selection(
            False,
            error_code=SkillError.CAPABILITY_UNAVAILABLE,
            reason="no skill was named",
            alternatives=sorted(available),
        )

    if wanted not in available:
        record = registry.get(wanted)
        if record is None:
            reason = f"there is no skill called '{wanted}'"
        else:
            reason = (
                f"'{wanted}' is installed but not available: "
                f"{next((c.unavailable_reason for c in capabilities(include_unavailable=True) if c.skill_id == wanted), 'unavailable')}"
            )
        return Selection(
            False,
            skill_id=wanted,
            error_code=SkillError.CAPABILITY_UNAVAILABLE,
            reason=reason,
            alternatives=sorted(available),
        )

    return Selection(True, skill_id=wanted, inputs=dict(inputs or {}))


async def choose(request: str, *, allow_ai: bool = True) -> Selection:
    """Pick a skill for a request (step 15).

    Tries an exact/substring match first — "run system-monitor" or "system
    monitor" should not need a model — and only then asks the planner. With no
    model configured and no textual match, this refuses rather than picking
    something plausible.
    """
    text = (request or "").strip().lower()
    if not text:
        return Selection(
            False, error_code=SkillError.CAPABILITY_UNAVAILABLE, reason="the request was empty"
        )

    available = capabilities()

    for capability in available:
        if capability.skill_id in text or capability.skill_id.replace("-", " ") in text:
            return Selection(True, skill_id=capability.skill_id)

    if not allow_ai:
        return Selection(
            False,
            error_code=SkillError.CAPABILITY_UNAVAILABLE,
            reason="no skill name matched, and the AI selector was not permitted",
            alternatives=[c.skill_id for c in available],
        )

    from ai.nvidia_client import AIResponseError, AIUnavailable, get_ai

    ai = get_ai()
    if not ai.configured:
        return Selection(
            False,
            error_code=SkillError.CAPABILITY_UNAVAILABLE,
            reason="NVIDIA_API_KEY is not set and no skill name matched the request",
            alternatives=[c.skill_id for c in available],
        )

    try:
        selection = await ai.structured(
            SkillSelection,
            system=(
                "Choose the single Nexus skill that best serves the user's request.\n"
                "You MUST choose a skill_id from the list below. Never invent one.\n"
                "Supply `inputs` as a flat object. Never emit code, tool names or "
                "permissions.\n\n"
                f"AVAILABLE SKILLS:\n{prompt_manifest()}"
            ),
            user=f"USER REQUEST:\n{request}",
            temperature=0.1,
            max_tokens=500,
        )
    except (AIUnavailable, AIResponseError) as exc:
        return Selection(
            False,
            error_code=SkillError.CAPABILITY_UNAVAILABLE,
            reason=f"the selector was unavailable: {exc}",
            alternatives=[c.skill_id for c in available],
        )

    # The model's answer is resolved against the registry, never trusted.
    return select_skill(selection.skill_id, selection.inputs)


# ---------------------------------------------------------------------------
# Composition (step 17)
# ---------------------------------------------------------------------------


@dataclass
class ChainStep:
    """One hop in a composition."""

    skill_id: str
    inputs: dict[str, Any] = field(default_factory=dict)
    #: Maps this step's input name -> the previous step's output key.
    from_previous: dict[str, str] = field(default_factory=dict)


@dataclass
class ChainResult:
    ok: bool
    results: list[SkillResult] = field(default_factory=list)
    failed_at: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "failed_at": self.failed_at,
            "reason": self.reason,
            "results": [r.to_dict() for r in self.results],
        }


async def compose(steps: list[ChainStep], *, parent_id: str = "") -> ChainResult:
    """Run skills in sequence, passing structured output forward (step 17).

    Data moves between skills by **named assignment** from the previous result's
    output. One skill never calls another, and nothing in a chain is evaluated:
    a hop is a skill id, a dict, and a mapping of key names.
    """
    from skills.runner import run_skill

    chain = ChainResult(ok=True)
    if not steps:
        return ChainResult(False, reason="the chain has no steps")
    if len(steps) > MAX_CHAIN:
        return ChainResult(
            False, reason=f"a chain may have at most {MAX_CHAIN} steps, not {len(steps)}"
        )

    previous: dict[str, Any] = {}

    for step in steps:
        selection = select_skill(step.skill_id, step.inputs)
        if not selection.ok:
            chain.ok = False
            chain.failed_at = step.skill_id
            chain.reason = selection.reason
            return chain

        inputs = dict(step.inputs)
        for target, source in step.from_previous.items():
            if source in previous:
                inputs[target] = previous[source]
            else:
                chain.ok = False
                chain.failed_at = step.skill_id
                chain.reason = (
                    f"'{step.skill_id}' expects '{source}' from the previous skill, "
                    "which did not produce it"
                )
                return chain

        result = await run_skill(step.skill_id, inputs, parent_id=parent_id)
        chain.results.append(result)

        if not result.ok:
            chain.ok = False
            chain.failed_at = step.skill_id
            chain.reason = "; ".join(result.errors)[:300]
            return chain

        previous = dict(result.output)

    return chain
