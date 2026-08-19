"""Intent understanding and task planning.

Two paths:

* **Fast path** — deterministic regex rules for unambiguous requests. No model
  call, no latency, no cost. "Open Calculator" must not require a 70B model.
* **AI path** — NVIDIA planning for anything genuinely open-ended.

Both produce a `TaskPlan`, and both plans are validated against the tool
registry before they are handed to the agent.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable
from urllib.parse import quote_plus

from ai.nvidia_client import AIResponseError, AIUnavailable, get_ai
from ai.prompts import INTENT_PROMPT, PLANNER_PROMPT
from ai.schemas import Intent, IntentKind, PlanStep, TaskPlan
from app.config import settings
from automation.registry import registry
from memory.conversation import is_referential
from security.audit import AuditEvent, audit
from security.input_sanitizer import SanitisationResult

log = logging.getLogger("nexus.planner")


class PlanningError(Exception):
    pass


@dataclass
class _Rule:
    pattern: re.Pattern[str]
    build: Callable[[re.Match[str]], list[PlanStep]]
    intent: IntentKind
    title: Callable[[re.Match[str]], str]


def _steps(*steps: PlanStep) -> list[PlanStep]:
    return list(steps)


# --------------------------------------------------------------------------
# Fast-path rules
# --------------------------------------------------------------------------

_SEARCH_ENGINES = {
    "google": "https://www.google.com/search?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "bing": "https://www.bing.com/search?q={q}",
    "duckduckgo": "https://duckduckgo.com/?q={q}",
}


def _search_plan(engine: str, query: str) -> list[PlanStep]:
    url = _SEARCH_ENGINES.get(engine, _SEARCH_ENGINES["google"]).format(q=quote_plus(query))
    return _steps(
        PlanStep(
            tool="browser_open",
            parameters={},
            description="Start the managed browser",
            expectation="a browser session is available",
        ),
        PlanStep(
            tool="browser_navigate",
            parameters={"url": url},
            description=f"Search {engine} for '{query}'",
            expectation=f"the {engine} results page for '{query}' is loaded",
        ),
        PlanStep(
            tool="browser_extract_results",
            parameters={"limit": 5},
            description="Read the result list",
            expectation="search results were extracted",
        ),
    )


FASTPATH_RULES: list[_Rule] = [
    _Rule(
        pattern=re.compile(
            r"^(?:please\s+)?(?:can you\s+)?(?:open|launch|start|run)\s+"
            r"(?:the\s+)?(?:app\s+|application\s+|program\s+)?"
            r"(?P<app>[\w .+#-]{2,40}?)\s*$",
            re.I,
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="open_application",
                parameters={"name": m.group("app").strip()},
                description=f"Open {m.group('app').strip()}",
                expectation=f"{m.group('app').strip()} is running and in the foreground",
            )
        ),
        intent=IntentKind.SIMPLE_ACTION,
        title=lambda m: f"Open {m.group('app').strip()}",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:please\s+)?(?:close|quit|exit|kill)\s+(?:the\s+)?(?P<app>[\w .+#-]{2,40}?)\s*$",
            re.I,
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="close_application",
                parameters={"name": m.group("app").strip()},
                description=f"Close {m.group('app').strip()}",
                expectation=f"{m.group('app').strip()} is no longer running",
            )
        ),
        intent=IntentKind.SIMPLE_ACTION,
        title=lambda m: f"Close {m.group('app').strip()}",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:please\s+)?(?:take|grab|capture)\s+(?:a\s+)?screenshot\s*$", re.I
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="take_screenshot",
                parameters={},
                description="Capture the screen",
                expectation="a screenshot file exists",
            )
        ),
        intent=IntentKind.SIMPLE_ACTION,
        title=lambda m: "Take a screenshot",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:what(?:'s| is)\s+(?:currently\s+)?on\s+(?:my\s+)?screen|describe\s+(?:my\s+)?screen)\??\s*$",
            re.I,
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="observe_screen",
                parameters={},
                description="Observe the desktop",
                expectation="the current desktop state was captured",
            )
        ),
        intent=IntentKind.QUERY,
        title=lambda m: "Describe the screen",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:please\s+)?(?:create|make|add)\s+(?:a\s+)?(?:new\s+)?folder\s+"
            r"(?:called|named)?\s*[\"']?(?P<name>[^\"'/\\:*?<>|]{1,80}?)[\"']?\s*"
            r"(?:(?:on|in|at)\s+(?:my\s+|the\s+)?(?P<where>desktop|documents|downloads))?\s*$",
            re.I,
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="create_folder",
                parameters={
                    "name": m.group("name").strip(),
                    "location": (m.group("where") or "desktop").lower(),
                },
                description=f"Create folder '{m.group('name').strip()}'",
                expectation=f"the folder '{m.group('name').strip()}' exists",
            )
        ),
        intent=IntentKind.SIMPLE_ACTION,
        title=lambda m: f"Create folder {m.group('name').strip()}",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:please\s+)?(?:open\s+)?(?P<engine>google|youtube|bing|duckduckgo)\s+"
            r"and\s+search\s+(?:for\s+)?(?P<q>.+?)\s*$",
            re.I,
        ),
        build=lambda m: _search_plan(m.group("engine").lower(), m.group("q").strip(" .")),
        intent=IntentKind.COMPLEX_TASK,
        title=lambda m: f"Search {m.group('engine')} for {m.group('q').strip(' .')}",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:please\s+)?search\s+(?:on\s+)?(?P<engine>google|youtube|bing|duckduckgo)\s+"
            r"(?:for\s+)?(?P<q>.+?)\s*$",
            re.I,
        ),
        build=lambda m: _search_plan(m.group("engine").lower(), m.group("q").strip(" .")),
        intent=IntentKind.COMPLEX_TASK,
        title=lambda m: f"Search {m.group('engine')} for {m.group('q').strip(' .')}",
    ),
    _Rule(
        pattern=re.compile(r"^(?:please\s+)?search\s+(?:for\s+)?(?P<q>.+?)\s*$", re.I),
        build=lambda m: _search_plan("google", m.group("q").strip(" .")),
        intent=IntentKind.COMPLEX_TASK,
        title=lambda m: f"Search for {m.group('q').strip(' .')}",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:show|list|what(?:'s| is|\s+are))\s+.*\b(cpu|ram|memory|system\s+(?:stats|info|usage))\b.*$",
            re.I,
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="get_system_info",
                parameters={},
                description="Read system metrics",
                expectation="CPU and memory statistics were collected",
            )
        ),
        intent=IntentKind.QUERY,
        title=lambda m: "System status",
    ),
    _Rule(
        pattern=re.compile(
            r"^(?:show|list|what)\s+.*\b(running\s+apps?|open\s+apps?|applications?|processes)\b.*$",
            re.I,
        ),
        build=lambda m: _steps(
            PlanStep(
                tool="list_applications",
                parameters={},
                description="Enumerate visible applications",
                expectation="the running application list was collected",
            )
        ),
        intent=IntentKind.QUERY,
        title=lambda m: "List running applications",
    ),
]


class Planner:
    """Turns a sanitised user request into a validated `TaskPlan`."""

    def __init__(self) -> None:
        self._ai = get_ai()

    # -- fast path -----------------------------------------------------
    def fast_path(self, text: str) -> tuple[TaskPlan | None, Intent | None]:
        cleaned = text.strip().rstrip(".!").strip()
        if not cleaned:
            return None, None

        for rule in FASTPATH_RULES:
            match = rule.pattern.match(cleaned)
            if not match:
                continue
            try:
                steps = rule.build(match)
            except Exception:  # noqa: BLE001 - a broken rule must not kill planning
                log.exception("fast-path rule raised")
                continue

            # A rule is only usable if every tool it names actually exists.
            if not all(registry.has(s.tool) for s in steps):
                missing = [s.tool for s in steps if not registry.has(s.tool)]
                log.debug("fast-path rule skipped, unknown tools: %s", missing)
                continue

            plan = TaskPlan(
                task=rule.title(match),
                steps=steps,
                expected_outcome=steps[-1].expectation,
                reasoning="Matched a deterministic fast-path rule; no AI call needed.",
                source="fastpath",
            )
            intent = Intent(
                kind=rule.intent,
                goal=rule.title(match),
                confidence=0.95,
                requires_browser=any(s.tool.startswith("browser_") for s in steps),
                requires_screen=any(s.tool in {"observe_screen", "take_screenshot"} for s in steps),
                reasoning="deterministic rule match",
            )
            return plan, intent

        return None, None

    # -- AI path -------------------------------------------------------
    async def understand(self, text: str) -> Intent:
        if not self._ai.configured:
            raise AIUnavailable("NVIDIA_API_KEY is not set")
        intent = await self._ai.structured(
            Intent,
            system=INTENT_PROMPT,
            user=f"USER REQUEST:\n{text}",
            temperature=0.1,
            max_tokens=500,
        )
        audit.record(
            AuditEvent.INTENT_DETECTED,
            message=intent.goal or text[:120],
            detail={"kind": intent.kind.value, "confidence": intent.confidence},
        )
        return intent

    async def create_plan(
        self,
        text: str,
        *,
        intent: Intent | None = None,
        context: str = "",
        max_tokens: int = 1800,
    ) -> TaskPlan:
        if not self._ai.configured:
            raise AIUnavailable("NVIDIA_API_KEY is not set")

        system = PLANNER_PROMPT.format(
            tool_manifest=registry.prompt_manifest(),
            max_steps=settings.max_steps,
        )
        parts = [f"USER REQUEST:\n{text}"]
        if intent is not None:
            parts.append(
                f"\nCLASSIFIED INTENT:\nkind={intent.kind.value}; goal={intent.goal}"
            )
        if context:
            parts.append(f"\nCONTEXT:\n{context}")

        plan = await self._ai.structured(
            TaskPlan,
            system=system,
            user="\n".join(parts),
            temperature=0.15,
            # The reasoning budget for this request's complexity tier; a
            # two-step task does not need a report-sized token allowance.
            max_tokens=max(400, max_tokens),
        )
        plan.source = "ai"
        if not plan.task:
            plan.task = (intent.goal if intent else text)[:120]
        return plan

    # -- orchestration --------------------------------------------------
    async def plan(
        self,
        sanitised: SanitisationResult,
        *,
        task_id: str | None = None,
        context: str = "",
        max_tokens: int = 1800,
    ) -> tuple[TaskPlan, Intent]:
        """Full pipeline: fast path first, model second."""
        text = sanitised.text

        # The fast path matches on surface form ("open X") and never sees the
        # conversation. For a request like "open the first result", that turns a
        # reference into a literal application name and fails. Anything
        # referential must go to the model, which does get the context.
        use_fast_path = not (context and is_referential(text))

        plan, intent = self.fast_path(text) if use_fast_path else (None, None)
        if plan is not None and intent is not None:
            audit.record(
                AuditEvent.PLAN_CREATED,
                task_id=task_id,
                message=f"fast path: {plan.task}",
                detail={"steps": plan.tool_names(), "source": "fastpath"},
            )
            return plan, intent

        intent = await self.understand(text)

        if intent.kind is IntentKind.REFUSE:
            raise PlanningError(
                intent.reasoning or "This request was classified as unsafe to perform."
            )

        if intent.kind is IntentKind.CONVERSATION:
            return (
                TaskPlan(
                    task=intent.goal or "Conversation",
                    steps=[],
                    expected_outcome="a spoken reply",
                    reasoning="no desktop action required",
                    source="conversation",
                ),
                intent,
            )

        try:
            plan = await self.create_plan(
                text, intent=intent, context=context, max_tokens=max_tokens
            )
        except AIResponseError as exc:
            raise PlanningError(f"The planner returned an unusable plan: {exc}") from exc

        if not plan.steps:
            raise PlanningError(
                plan.reasoning or "No plan could be produced from the available tools."
            )

        unknown = [t for t in plan.tool_names() if not registry.has(t)]
        if unknown:
            raise PlanningError(
                f"Plan referenced tools that do not exist: {', '.join(sorted(set(unknown)))}"
            )

        audit.record(
            AuditEvent.PLAN_CREATED,
            task_id=task_id,
            message=plan.task,
            detail={"steps": plan.tool_names(), "source": "ai"},
        )
        return plan, intent


_planner: Planner | None = None


def get_planner() -> Planner:
    global _planner
    if _planner is None:
        _planner = Planner()
    return _planner
