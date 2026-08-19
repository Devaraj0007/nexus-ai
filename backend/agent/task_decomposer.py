"""How much thinking a request is worth.

The expensive failure mode of an AI agent is not a wrong answer — it is a 70B
model deciding how to open Notepad. Nexus already has a deterministic fast path
for that; this module is what *chooses* the path, and it does so without a
model call, because asking a model how hard a request is costs the same as
answering it.

Five tiers, each with a budget:

============  ====================================  ==================
TRIVIAL       one deterministic action              no AI at all
SIMPLE        a short known sequence                no AI at all
MODERATE      two or three linked actions           AI plans, small budget
COMPLEX       synthesis: compare, summarise, report AI plans, full budget
AUTONOMOUS    open-ended: "find three and…"         AI plans + decomposition
============  ====================================  ==================

TRIVIAL and SIMPLE are defined by what the deterministic planner can already
handle, rather than by a second set of patterns that would drift out of sync
with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Complexity(str, Enum):
    TRIVIAL = "trivial"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    AUTONOMOUS = "autonomous"


@dataclass(frozen=True)
class ReasoningBudget:
    """What this tier is allowed to spend."""

    complexity: Complexity
    use_ai: bool
    max_tokens: int
    max_steps: int
    decompose: bool
    #: Verify with model reasoning rather than structural checks alone.
    ai_verification: bool

    def to_dict(self) -> dict:
        return {
            "complexity": self.complexity.value,
            "use_ai": self.use_ai,
            "max_tokens": self.max_tokens,
            "max_steps": self.max_steps,
            "decompose": self.decompose,
            "ai_verification": self.ai_verification,
        }


BUDGETS: dict[Complexity, ReasoningBudget] = {
    Complexity.TRIVIAL: ReasoningBudget(
        Complexity.TRIVIAL, use_ai=False, max_tokens=0, max_steps=3,
        decompose=False, ai_verification=False,
    ),
    Complexity.SIMPLE: ReasoningBudget(
        Complexity.SIMPLE, use_ai=False, max_tokens=0, max_steps=6,
        decompose=False, ai_verification=False,
    ),
    Complexity.MODERATE: ReasoningBudget(
        Complexity.MODERATE, use_ai=True, max_tokens=1200, max_steps=10,
        decompose=False, ai_verification=False,
    ),
    Complexity.COMPLEX: ReasoningBudget(
        Complexity.COMPLEX, use_ai=True, max_tokens=1800, max_steps=18,
        decompose=True, ai_verification=True,
    ),
    Complexity.AUTONOMOUS: ReasoningBudget(
        Complexity.AUTONOMOUS, use_ai=True, max_tokens=2400, max_steps=25,
        decompose=True, ai_verification=True,
    ),
}

#: Verbs that mean "produce something new from what you found" rather than
#: "perform an action". Their presence is what separates a sequence of steps
#: from a task with a deliverable.
_SYNTHESIS = re.compile(
    r"\b(compare|summari[sz]e|summary|analy[sz]e|analysis|report|evaluate|"
    r"review|rank|recommend|best|decide|conclude|explain why)\b",
    re.I,
)

#: Open-ended quantities: the agent has to decide what counts and when to stop.
_OPEN_ENDED = re.compile(
    r"\b(three|four|five|several|a few|multiple|as many|each|every|all the)\b",
    re.I,
)

#: Sequencing markers. "and then", ", and", "after that".
_SEQUENCE = re.compile(r"\b(and then|then|after that|afterwards|next|finally)\b", re.I)

_CONJUNCTION = re.compile(r",|\band\b", re.I)

_ACTION_VERB = re.compile(
    r"\b(open|launch|start|run|close|quit|search|find|navigate|click|type|press|"
    r"scroll|create|make|write|save|read|extract|take|capture|copy|move|rename|"
    r"delete|compare|summari[sz]e|report|tell|send|list|show)\b",
    re.I,
)


def action_count(text: str) -> int:
    """Distinct action verbs, which approximates the number of stages."""
    return len({m.group(0).lower() for m in _ACTION_VERB.finditer(text or "")})


def classify(request: str, *, fastpath_steps: int | None = None) -> Complexity:
    """Rate a request.

    `fastpath_steps` is the number of steps the deterministic planner produced
    for it, or None if it did not match. Passing it keeps this classification
    consistent with what the planner will actually do, instead of guessing.
    """
    text = (request or "").strip()
    if not text:
        return Complexity.TRIVIAL

    synthesis = bool(_SYNTHESIS.search(text))
    open_ended = bool(_OPEN_ENDED.search(text))

    # The deterministic path handles it — but a request that also asks for
    # synthesis is not simple just because its first step matched a rule.
    if fastpath_steps is not None and not synthesis:
        return Complexity.TRIVIAL if fastpath_steps <= 1 else Complexity.SIMPLE

    if synthesis and open_ended:
        return Complexity.AUTONOMOUS
    if synthesis:
        return Complexity.COMPLEX

    stages = action_count(text)
    if stages >= 4 or (stages >= 3 and _SEQUENCE.search(text)):
        return Complexity.COMPLEX
    if stages >= 2 or _CONJUNCTION.search(text):
        return Complexity.MODERATE
    return Complexity.SIMPLE


def budget_for(complexity: Complexity) -> ReasoningBudget:
    return BUDGETS[complexity]


def assess(request: str, *, fastpath_steps: int | None = None) -> ReasoningBudget:
    """Classify and return the budget in one call."""
    return budget_for(classify(request, fastpath_steps=fastpath_steps))
