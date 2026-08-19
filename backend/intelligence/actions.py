"""The standardised computer action (phase 11, step 7).

Until now an action was a `PlanStep` — a tool name and a parameter bag. That is
the right shape for *executing*, and the wrong shape for reasoning about: it
cannot say what must be true first, what should be true after, how long to
wait, or how the result will be checked.

`ComputerAction` is the reasoning-layer view. It carries the fourteen action
types the spec names, plus the contract around each one. It does **not**
execute anything: `to_plan_step()` hands it back to the existing executor, so
there is exactly one path to the machine and this layer cannot become a second.

Risk here is descriptive, not authoritative. `security.risk_classifier` remains
the one that decides; this records what the action expects so a plan can be
inspected before it runs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from intelligence.confidence import Confidence, UNKNOWN


class ActionType(str, Enum):
    MOVE = "MOVE"
    CLICK = "CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    TYPE = "TYPE"
    PRESS = "PRESS"
    HOTKEY = "HOTKEY"
    SCROLL = "SCROLL"
    DRAG = "DRAG"
    SELECT = "SELECT"
    FOCUS = "FOCUS"
    OPEN = "OPEN"
    CLOSE = "CLOSE"
    WAIT = "WAIT"


class RiskLevel(str, Enum):
    """The spec's four-level vocabulary (step 11).

    Maps onto the existing numeric levels rather than replacing them — the
    policy engine keeps deciding, this only names what it decided.
    """

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @classmethod
    def from_level(cls, level: int) -> "RiskLevel":
        return {0: cls.LOW, 1: cls.MEDIUM, 2: cls.HIGH, 3: cls.CRITICAL}.get(int(level), cls.HIGH)

    @property
    def numeric(self) -> int:
        return {self.LOW: 0, self.MEDIUM: 1, self.HIGH: 2, self.CRITICAL: 3}[self]


class VerificationMethod(str, Enum):
    """How an action's postcondition will be checked."""

    WINDOW_STATE = "window_state"
    PROCESS_STATE = "process_state"
    FILESYSTEM = "filesystem"
    DOM = "dom"
    ACCESSIBILITY = "accessibility"
    VISUAL_DIFF = "visual_diff"
    NONE = "none"


#: Actions that need a target before they mean anything. CLICK with no target
#: is not an action, it is a coordinate guess.
_NEEDS_TARGET = frozenset(
    {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK,
     ActionType.SELECT, ActionType.FOCUS, ActionType.DRAG}
)

#: Default seconds to wait for the postcondition, per type. Launching an
#: application is slow; pressing a key is not.
_DEFAULT_TIMEOUT: dict[ActionType, float] = {
    ActionType.OPEN: 20.0,
    ActionType.CLOSE: 10.0,
    ActionType.WAIT: 15.0,
    ActionType.TYPE: 8.0,
    ActionType.DRAG: 8.0,
}


@dataclass
class ComputerAction:
    """One action, with the contract around it."""

    action_type: ActionType
    tool: str
    target: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    preconditions: list[str] = field(default_factory=list)
    postconditions: list[str] = field(default_factory=list)
    timeout: float = 5.0
    risk_level: RiskLevel = RiskLevel.LOW
    verification_method: VerificationMethod = VerificationMethod.NONE
    target_confidence: Confidence = field(default_factory=lambda: UNKNOWN)
    action_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    description: str = ""

    def __post_init__(self) -> None:
        if self.timeout == 5.0 and self.action_type in _DEFAULT_TIMEOUT:
            self.timeout = _DEFAULT_TIMEOUT[self.action_type]

    @property
    def needs_target(self) -> bool:
        return self.action_type in _NEEDS_TARGET

    def validate(self) -> tuple[bool, str]:
        """Whether this action is coherent enough to attempt."""
        if not self.tool:
            return False, "no tool is named"
        if self.needs_target and not self.target:
            return False, f"{self.action_type.value} requires a target"
        if self.timeout <= 0:
            return False, "timeout must be positive"
        # An action that changes the machine and claims no way to check itself
        # is how "the library returned cleanly" became "it worked".
        if self.risk_level.numeric >= RiskLevel.HIGH.numeric:
            if self.verification_method is VerificationMethod.NONE:
                return False, (
                    f"{self.action_type.value} is {self.risk_level.value} risk and declares "
                    "no verification method"
                )
        return True, ""

    def to_plan_step(self) -> dict[str, Any]:
        """Hand back to the existing executor. The only route to the machine."""
        return {
            "tool": self.tool,
            "parameters": dict(self.arguments),
            "description": self.description or f"{self.action_type.value} {self.target}".strip(),
            "expectation": "; ".join(self.postconditions),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type.value,
            "tool": self.tool,
            "target": self.target,
            "arguments": self.arguments,
            "preconditions": self.preconditions,
            "postconditions": self.postconditions,
            "timeout": self.timeout,
            "risk_level": self.risk_level.value,
            "verification_method": self.verification_method.value,
            "target_confidence": self.target_confidence.to_dict(),
            "description": self.description,
        }


#: Tool name -> (action type, verification method). Derived from the registry's
#: categories rather than guessed, so a new tool inherits a sensible default.
_TOOL_ACTIONS: dict[str, tuple[ActionType, VerificationMethod]] = {
    "open_application": (ActionType.OPEN, VerificationMethod.PROCESS_STATE),
    "close_application": (ActionType.CLOSE, VerificationMethod.PROCESS_STATE),
    "focus_application": (ActionType.FOCUS, VerificationMethod.WINDOW_STATE),
    # `mouse_click` carries the button and click count as parameters rather
    # than being three separate tools, so DOUBLE_CLICK and RIGHT_CLICK are
    # resolved from those arguments in `from_plan_step`, not from the name.
    "mouse_click": (ActionType.CLICK, VerificationMethod.VISUAL_DIFF),
    "mouse_move": (ActionType.MOVE, VerificationMethod.NONE),
    "mouse_scroll": (ActionType.SCROLL, VerificationMethod.VISUAL_DIFF),
    "mouse_drag": (ActionType.DRAG, VerificationMethod.VISUAL_DIFF),
    "type_text": (ActionType.TYPE, VerificationMethod.ACCESSIBILITY),
    "press_key": (ActionType.PRESS, VerificationMethod.NONE),
    "press_hotkey": (ActionType.HOTKEY, VerificationMethod.WINDOW_STATE),
    "key_down": (ActionType.PRESS, VerificationMethod.NONE),
    "key_up": (ActionType.PRESS, VerificationMethod.NONE),
    "create_folder": (ActionType.OPEN, VerificationMethod.FILESYSTEM),
    "create_file": (ActionType.OPEN, VerificationMethod.FILESYSTEM),
    "write_file": (ActionType.TYPE, VerificationMethod.FILESYSTEM),
    "delete_file": (ActionType.CLOSE, VerificationMethod.FILESYSTEM),
    "browser_open": (ActionType.OPEN, VerificationMethod.DOM),
    "browser_navigate": (ActionType.OPEN, VerificationMethod.DOM),
    "browser_click": (ActionType.CLICK, VerificationMethod.DOM),
    "browser_type": (ActionType.TYPE, VerificationMethod.DOM),
    "browser_scroll": (ActionType.SCROLL, VerificationMethod.DOM),
    "browser_close": (ActionType.CLOSE, VerificationMethod.DOM),
    "wait_for_window": (ActionType.WAIT, VerificationMethod.WINDOW_STATE),
}


def from_plan_step(step: dict[str, Any]) -> ComputerAction:
    """Lift an existing plan step into the reasoning-layer action model.

    Unknown tools become a WAIT-free generic OPEN with no verification claim,
    rather than being assigned a verification method they do not support —
    claiming a check that will not happen is worse than admitting none.
    """
    tool = str(step.get("tool", ""))
    action_type, method = _TOOL_ACTIONS.get(tool, (ActionType.OPEN, VerificationMethod.NONE))
    arguments = step.get("parameters") or {}

    # One click tool, three click actions: the distinction lives in the
    # parameters, so read it from there rather than inventing tool names that
    # do not exist in the registry.
    if action_type is ActionType.CLICK:
        button = str(arguments.get("button", "left")).lower()
        clicks = int(arguments.get("clicks", 1) or 1)
        if button in {"right", "secondary"}:
            action_type = ActionType.RIGHT_CLICK
        elif clicks >= 2:
            action_type = ActionType.DOUBLE_CLICK

    target = ""
    for key in ("element_name", "name", "target", "selector", "query", "path", "url"):
        if arguments.get(key):
            target = str(arguments[key])[:200]
            break

    risk = RiskLevel.LOW
    try:
        from automation.registry import registry

        if registry.has(tool):
            spec = registry.get(tool)
            risk = RiskLevel.from_level(int(spec.permission_level))
    except Exception:  # noqa: BLE001 - description only; never blocks anything
        pass

    return ComputerAction(
        action_type=action_type,
        tool=tool,
        target=target,
        arguments=dict(arguments),
        postconditions=[step["expectation"]] if step.get("expectation") else [],
        risk_level=risk,
        verification_method=method,
        description=str(step.get("description", "")),
    )
