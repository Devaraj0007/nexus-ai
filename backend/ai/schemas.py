"""Structured contracts between the model and the rest of Nexus.

The model never returns prose that gets executed. It returns one of these
shapes, or the response is rejected.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IntentKind(str, Enum):
    #: One or two deterministic actions ("open notepad").
    SIMPLE_ACTION = "simple_action"
    #: Multi-step work needing planning and observation.
    COMPLEX_TASK = "complex_task"
    #: The user wants information about the machine or the screen.
    QUERY = "query"
    #: Small talk / clarification, nothing to execute.
    CONVERSATION = "conversation"
    #: Nexus should refuse.
    REFUSE = "refuse"


class Intent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: IntentKind = IntentKind.COMPLEX_TASK
    goal: str = Field(default="", description="One-line restatement of what the user wants")
    entities: dict[str, str] = Field(default_factory=dict)
    requires_browser: bool = False
    requires_screen: bool = False
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reasoning: str = ""

    @field_validator("goal")
    @classmethod
    def _trim(cls, v: str) -> str:
        return v.strip()[:400]

    @field_validator("entities", mode="before")
    @classmethod
    def _clean_entities(cls, v: Any) -> dict[str, str]:
        """Models routinely emit `null` for an entity they did not find, and
        occasionally a number or a list. Drop the empties and stringify the
        rest rather than failing the whole plan over a slot that was simply
        not present."""
        if not isinstance(v, dict):
            return {}
        cleaned: dict[str, str] = {}
        for key, value in v.items():
            if value is None or value == "" or value == []:
                continue
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(x) for x in value if x is not None)
                if not value:
                    continue
            cleaned[str(key)] = str(value)[:300]
        return cleaned


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool: str = Field(description="Name of a registered tool")
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str = Field(default="", description="Human-readable intent of this step")
    #: What should be true afterwards; drives verification.
    expectation: str = ""
    #: Steps that may fail without failing the task.
    optional: bool = False

    @field_validator("description", "expectation", mode="before")
    @classmethod
    def _null_is_empty(cls, v: Any) -> str:
        # Same reason as RecoveryPlan: `null` for an unset optional string
        # would otherwise throw away an entire otherwise-valid plan.
        return "" if v is None else str(v)

    @field_validator("tool")
    @classmethod
    def _clean_tool(cls, v: str) -> str:
        return v.strip()

    @field_validator("parameters", mode="before")
    @classmethod
    def _coerce_params(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if isinstance(v, dict):
            return v
        raise ValueError("parameters must be an object")


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task: str = ""
    steps: list[PlanStep] = Field(default_factory=list)
    expected_outcome: str = ""
    reasoning: str = ""
    #: Set by the planner, not the model.
    source: str = "ai"

    @field_validator("steps")
    @classmethod
    def _drop_repeats(cls, v: list[PlanStep]) -> list[PlanStep]:
        """Collapse a step repeated back-to-back with identical parameters.

        Smaller models get stuck emitting the same call dozens of times (a real
        plan arrived with 29 consecutive `browser_open` steps). Running the
        identical action again immediately is never meaningful, and a plan that
        long burns the step budget before the useful work starts. Only
        *consecutive* duplicates are removed — legitimately revisiting a tool
        later in a plan is untouched.
        """
        cleaned: list[PlanStep] = []
        for step in v:
            if cleaned:
                last = cleaned[-1]
                if last.tool == step.tool and last.parameters == step.parameters:
                    continue
            cleaned.append(step)
        return cleaned

    def tool_names(self) -> list[str]:
        return [s.tool for s in self.steps]

    def to_dicts(self) -> list[dict[str, Any]]:
        return [{"tool": s.tool, "parameters": s.parameters} for s in self.steps]


class VerificationVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNCERTAIN = "uncertain"


class Verification(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verdict: VerificationVerdict = VerificationVerdict.UNCERTAIN
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence: str = ""
    reasoning: str = ""


class RecoveryStrategy(str, Enum):
    RETRY = "retry"
    ALTERNATE_TOOL = "alternate_tool"
    REPLAN = "replan"
    REOBSERVE = "reobserve"
    ASK_USER = "ask_user"
    ABORT = "abort"


class RecoveryPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    strategy: RecoveryStrategy = RecoveryStrategy.ASK_USER
    diagnosis: str = ""
    steps: list[PlanStep] = Field(default_factory=list)
    question: str = Field(default="", description="Set when strategy is ask_user")

    @field_validator("diagnosis", "question", mode="before")
    @classmethod
    def _null_is_empty(cls, v: Any) -> str:
        """A model emits `null` for a field it has nothing to say about.

        Observed live: a recovery plan with `"question": null` was rejected by
        the schema, which sent recovery down its fallback path *every time a
        step failed* — precisely when the agent most needs a real plan. An
        absent optional string is an empty one, not a validation error.
        """
        return "" if v is None else str(v)


class ScreenReading(BaseModel):
    """What the vision/OCR layer believes is on screen."""

    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    active_application: str = ""
    visible_text: list[str] = Field(default_factory=list)
    matches_expectation: bool | None = None
    reasoning: str = ""


class FinalResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speech: str = Field(default="", description="Short spoken reply, one or two sentences")
    detail: str = Field(default="", description="Longer written answer for the UI")
