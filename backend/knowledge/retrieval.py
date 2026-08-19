"""Context retrieval for one task (phase 18, steps 18.4 and 18.9).

    USER INTENT -> RELEVANT CONTEXT -> APPLICATION CONTEXT -> TASK CONTEXT -> PLAN

The instruction that shapes this module is the negative one: *avoid blindly
injecting the entire memory store into prompts.* A planner given everything
Nexus knows plans worse, not better — the relevant sentence is buried, the
token budget goes on irrelevance, and every additional line of retrieved text
is another line an attacker might have authored.

So retrieval is selective in four ways:

**Relevance.** A personal record is included only if the request or the active
application touches it. A project is included only when its id, name or root is
mentioned, or its applications are in play.

**Budget.** Each section has a character ceiling and the whole block has one.
Sections are added in priority order — personal, application, project,
knowledge — and what does not fit is dropped, with the drop *reported* rather
than silently truncated mid-sentence.

**Permission.** Only records whose permission allows it are read at all.
`SENSITIVE` records are never in a prompt, however relevant they look.

**Trust.** This is 18.9, and it is not new machinery: `memory.retrieval`
already fences retrieved knowledge and drops chunks that read like
instructions, and this module goes through it rather than around it. Personal
context is first-party and labelled as such; document knowledge stays fenced
and stays untrusted, whatever it says about itself.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from knowledge.models import MemoryType, Permission
from knowledge.store import store

log = logging.getLogger("nexus.knowledge.retrieval")

#: Per-section and total ceilings, in characters. Small on purpose.
PERSONAL_BUDGET = 800
APPLICATION_BUDGET = 700
PROJECT_BUDGET = 700
TOTAL_BUDGET = 2400

#: Words too common to indicate that a record is relevant.
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "my", "me", "please", "open", "start", "run", "do", "make", "get",
    }
)


def _tokens(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9_]+", (text or "").lower())
        if len(word) > 2 and word not in _STOPWORDS
    }


@dataclass
class TaskContext:
    """What was retrieved for one task, and what was left out."""

    text: str = ""
    personal: list[dict[str, Any]] = field(default_factory=list)
    application: str = ""
    project: str = ""
    knowledge_hits: list[dict[str, Any]] = field(default_factory=list)
    withheld: list[str] = field(default_factory=list)
    dropped_for_budget: list[str] = field(default_factory=list)
    #: Sections that were considered and found empty.
    empty: list[str] = field(default_factory=list)

    @property
    def used(self) -> bool:
        return bool(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "chars": len(self.text),
            "personal": self.personal,
            "application": self.application,
            "project": self.project,
            "knowledge_hits": self.knowledge_hits,
            "withheld": self.withheld,
            "dropped_for_budget": self.dropped_for_budget,
            "empty": self.empty,
            "used": self.used,
        }


def _relevant_personal(request: str, application: str) -> list[Any]:
    """Approved records that this request actually touches."""
    wanted = _tokens(request) | _tokens(application)
    records = store.usable(type=MemoryType.USER_APPROVED)

    relevant: list[Any] = []
    for record in records:
        key = str(record.key)
        # Automation preferences apply to every task: they are about how Nexus
        # should behave, not about what the task is.
        if key.startswith("automation:"):
            relevant.append(record)
            continue
        haystack = _tokens(f"{key} {record.value}")
        if haystack & wanted:
            relevant.append(record)
    return relevant


def _relevant_project(request: str, application: str) -> Any | None:
    from knowledge.personal import personal

    wanted = _tokens(request) | _tokens(application)
    if not wanted:
        return None

    best = None
    best_score = 0
    for project in personal.projects():
        haystack = _tokens(
            f"{project.project_id} {project.name} {project.root} "
            + " ".join(project.applications)
        )
        score = len(haystack & wanted)
        if score > best_score:
            best, best_score = project, score
    return best


def _personal_block(records: list[Any]) -> str:
    if not records:
        return ""
    lines = [
        "APPROVED PERSONAL CONTEXT (declared by the operator; first-party, "
        "not retrieved content):"
    ]
    for record in records:
        lines.append(f"- {record.key}: {record.value}")
    return "\n".join(lines)


def _project_block(project: Any) -> str:
    if project is None:
        return ""
    lines = [f"PROJECT CONTEXT — {project.name or project.project_id}:"]
    if project.root:
        lines.append(f"- root: {project.root}")
    if project.applications:
        lines.append(f"- applications: {', '.join(project.applications)}")
    if project.notes:
        lines.append(f"- notes: {project.notes[:300]}")
    return "\n".join(lines)


def _fit(section: str, budget: int) -> tuple[str, bool]:
    """Trim a section to a whole line under `budget`. (text, was_dropped)."""
    if len(section) <= budget:
        return section, False
    lines = section.split("\n")
    kept: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    # A header with nothing under it is worse than nothing.
    if len(kept) <= 1:
        return "", True
    return "\n".join(kept), True


async def build(
    request: str,
    *,
    application: str = "",
    include_knowledge: bool = True,
    task_id: str | None = None,
) -> TaskContext:
    """Assemble the context for one task. Selective, budgeted, labelled."""
    context = TaskContext(application=application)
    sections: list[str] = []
    used = 0

    def add(name: str, body: str, budget: int) -> None:
        nonlocal used
        if not body:
            context.empty.append(name)
            return
        remaining = min(budget, TOTAL_BUDGET - used)
        if remaining <= 0:
            context.dropped_for_budget.append(name)
            return
        fitted, trimmed = _fit(body, remaining)
        if not fitted:
            context.dropped_for_budget.append(name)
            return
        if trimmed:
            context.dropped_for_budget.append(f"{name} (partial)")
        sections.append(fitted)
        used += len(fitted)

    # -- personal ---------------------------------------------------------
    records = _relevant_personal(request, application)
    context.personal = [r.to_dict() for r in records]
    # Anything SENSITIVE never reaches a prompt; note that it was withheld so
    # the operator can see the system knows something it is not using.
    context.withheld = [
        r.key
        for r in store.records(type=MemoryType.USER_APPROVED)
        if r.permission is Permission.SENSITIVE
    ]
    add("personal", _personal_block(records), PERSONAL_BUDGET)

    # -- application -------------------------------------------------------
    if application:
        from knowledge.applications import context_for

        add("application", context_for(application), APPLICATION_BUDGET)
    else:
        context.empty.append("application")

    # -- project ------------------------------------------------------------
    project = _relevant_project(request, application)
    if project is not None:
        context.project = project.project_id
    add("project", _project_block(project), PROJECT_BUDGET)

    # -- knowledge (through the existing RAG, fenced there) -----------------
    if include_knowledge:
        try:
            from memory.retrieval import build as build_knowledge

            retrieved = await build_knowledge(request, task_id=task_id)
            context.knowledge_hits = retrieved.hits
            context.withheld.extend(retrieved.dropped)
            add("knowledge", retrieved.text, max(0, TOTAL_BUDGET - used))
        except Exception as exc:  # noqa: BLE001 - retrieval never fails a task
            log.warning("knowledge retrieval failed: %s", exc)
            context.empty.append("knowledge")
    else:
        context.empty.append("knowledge")

    context.text = "\n\n".join(sections)
    return context


async def context_for(
    request: str, *, application: str = "", task_id: str | None = None
) -> str:
    """The planner-facing shorthand: just the context string."""
    return (await build(request, application=application, task_id=task_id)).text
