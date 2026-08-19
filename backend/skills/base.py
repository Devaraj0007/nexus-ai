"""The Python skill interface (phase 13, steps 1, 12, 18).

A Python skill subclasses `Skill` and implements one coroutine:

    class MySkill(Skill):
        MANIFEST = {...}

        async def run(self, ctx: SkillContext) -> dict:
            result = await ctx.call_tool("take_screenshot")
            return {"captured": result.success}

`run` receives a `SkillContext` and returns a plain dictionary. It does not
receive the registry, the executor, the policy engine or the settings object,
and it is not given a way to reach them that is easier than importing them
directly — which a Python skill in this process can always do. The narrow
signature is there to make the *intended* path obvious and the actual behaviour
auditable through `ctx.tool_calls`, not to prevent an author who is trying to
get around it. Prevention lives at import time: see `skills.models`.

Returning a dictionary rather than a free-form object is what makes composition
work (step 17): one skill's output is another's input, and both ends are JSON.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from skills.context import SkillContext


class Skill(ABC):
    """Base class for a Python skill."""

    #: The manifest, as a dict. Validated exactly like a file-based one.
    MANIFEST: dict[str, Any] = {}

    @property
    def skill_id(self) -> str:
        return str(self.MANIFEST.get("name", "")).strip().lower()

    @property
    def version(self) -> str:
        return str(self.MANIFEST.get("version", "0.0.0"))

    @abstractmethod
    async def run(self, ctx: SkillContext) -> dict[str, Any]:
        """Do the work. Every machine action goes through `ctx.call_tool`.

        Return a JSON-serialisable dict. Raise `SkillRefused` (or let one
        propagate from `call_tool`) when the skill may not proceed; the runner
        turns that into the standard error shape rather than a crash.
        """

    async def verify(self, ctx: SkillContext, output: dict[str, Any]) -> dict[str, Any]:
        """Optional self-check, reported alongside the result.

        The default reports what the tool calls themselves verified rather than
        claiming anything extra. A skill that can genuinely check its own
        postcondition should override this; one that cannot should leave it,
        because an invented `"verified": true` is worse than an honest unknown.
        """
        verdicts = [c.verification for c in ctx.tool_calls]
        if not verdicts:
            return {"method": "none", "verdict": "unknown", "detail": "no tool calls were made"}
        if "fail" in verdicts:
            verdict = "fail"
        elif all(v == "pass" for v in verdicts):
            verdict = "pass"
        else:
            verdict = "uncertain"
        return {
            "method": "tool_verification",
            "verdict": verdict,
            "detail": f"{verdicts.count('pass')}/{len(verdicts)} tool call(s) verified",
        }
