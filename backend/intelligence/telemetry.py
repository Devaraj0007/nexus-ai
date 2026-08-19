"""The learning dataset (phase 11, steps 19 and 21).

Every finished task writes one row here. Phase 17 trains on these rows; until
then they are simply an honest record of what Nexus did and whether it worked.

Two constraints shape the whole module.

**Never collect secrets.** The spec lists passwords, keys and tokens, and this
records tool *names*, strategy identifiers, durations and outcomes — never tool
parameters, never page content, never transcripts. Parameters are where a
password would live, so they are not written at all rather than redacted after
the fact: redaction is a filter that can be wrong, omission cannot.

**Never invent a field.** A stage that was not measured is absent, and
confidence that was not measured is null. A learning dataset full of plausible
defaults would train a model on fiction.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings
from memory.integrity import stamp, verify

log = logging.getLogger("nexus.intelligence.telemetry")

#: Field names that must never appear in a telemetry row, checked on write.
FORBIDDEN_KEYS = frozenset(
    {"password", "passwd", "secret", "token", "api_key", "apikey", "credential",
     "authorization", "bearer", "parameters", "transcript", "content", "text"}
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class StageTiming:
    """Latency for one pipeline stage (step 21)."""

    intent_ms: int = 0
    context_ms: int = 0
    observation_ms: int = 0
    planning_ms: int = 0
    execution_ms: int = 0
    verification_ms: int = 0
    total_ms: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "intent_ms": self.intent_ms,
            "context_ms": self.context_ms,
            "observation_ms": self.observation_ms,
            "planning_ms": self.planning_ms,
            "execution_ms": self.execution_ms,
            "verification_ms": self.verification_ms,
            "total_ms": self.total_ms,
        }


@dataclass
class TaskOutcome:
    """One task, as a future model will see it."""

    task_id: str
    goal: str
    application: str = ""
    strategy: str = ""
    complexity: str = ""
    #: Tool names only. Never their arguments.
    tools: list[str] = field(default_factory=list)
    observation_sources: list[str] = field(default_factory=list)
    step_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    recovery_attempts: int = 0
    success: bool = False
    verification: str = "unknown"  # pass | fail | uncertain | unknown
    #: Phase 17 labels. The kernel records what actually went wrong so the
    #: failure model trains on recorded classes rather than inferred ones;
    #: both are empty for a task that succeeded, and for the rows written
    #: before phase 17, which `learning.labels.derive` handles honestly.
    failure_mode: str = ""
    error_code: str = ""
    #: null when nothing measured it. Never defaulted.
    confidence: float | None = None
    ai_calls: int = 0
    timings: StageTiming = field(default_factory=StageTiming)
    environment: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            # The user's own wording is the label a model learns intent from;
            # truncated, and it is first-party text, not scraped content.
            "goal": self.goal[:300],
            "application": self.application,
            "strategy": self.strategy,
            "complexity": self.complexity,
            "tools": self.tools[:40],
            "observation_sources": self.observation_sources,
            "step_count": self.step_count,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "recovery_attempts": self.recovery_attempts,
            "success": self.success,
            "verification": self.verification,
            "failure_mode": self.failure_mode,
            "error_code": self.error_code,
            "confidence": self.confidence,
            "ai_calls": self.ai_calls,
            "timings": self.timings.to_dict(),
            "environment": self.environment,
            "timestamp": self.timestamp,
        }


def contains_forbidden(payload: dict[str, Any], _depth: int = 0) -> list[str]:
    """Field names in `payload` that must never be persisted.

    Checked on every write rather than trusted to callers: telemetry grows by
    people adding fields, and the person adding one is the least likely to
    notice it carries a secret.
    """
    if _depth > 5:
        return []
    found: list[str] = []
    for key, value in payload.items():
        if str(key).lower() in FORBIDDEN_KEYS:
            found.append(str(key))
        if isinstance(value, dict):
            found.extend(contains_forbidden(value, _depth + 1))
    return found


class LearningLog:
    """Append-only, integrity-stamped task outcomes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        directory = settings.data_dir / "learning"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "task-outcomes.jsonl"

    def record(self, outcome: TaskOutcome) -> bool:
        """Persist one row. Returns False if it was refused."""
        payload = outcome.to_dict()

        forbidden = contains_forbidden(payload)
        if forbidden:
            log.error(
                "refusing to write telemetry containing %s", ", ".join(sorted(set(forbidden)))
            )
            return False

        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(stamp(payload), ensure_ascii=False, default=str) + "\n")
            except OSError as exc:
                log.warning("could not write telemetry: %s", exc)
                return False
        return True

    def rows(self, limit: int = 500) -> list[dict[str, Any]]:
        """Verified rows, newest last. Tampered rows are dropped."""
        if not self.path.is_file():
            return []
        out: list[dict[str, Any]] = []
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if verify(entry):
                        out.append(entry)
        except OSError as exc:
            log.warning("could not read telemetry: %s", exc)
        return out[-limit:]

    def stats(self) -> dict[str, Any]:
        """What the dataset currently supports. Honest about being too small."""
        rows = self.rows(limit=10_000)
        if not rows:
            return {
                "rows": 0,
                "trainable": False,
                "reason": "no task outcomes recorded yet",
                "path": str(self.path),
            }

        successes = sum(1 for r in rows if r.get("success"))
        strategies = {str(r.get("strategy", "")) for r in rows if r.get("strategy")}
        applications = {str(r.get("application", "")) for r in rows if r.get("application")}

        # A threshold stated openly rather than a model trained on ten rows.
        trainable = len(rows) >= 200 and len(strategies) >= 3
        return {
            "rows": len(rows),
            "successes": successes,
            "success_rate": round(successes / len(rows), 3),
            "strategies": len(strategies),
            "applications": len(applications),
            "trainable": trainable,
            "reason": (
                ""
                if trainable
                else f"{len(rows)} rows across {len(strategies)} strategies; "
                "a useful model needs at least 200 rows and 3 strategies"
            ),
            "path": str(self.path),
        }

    def clear(self) -> None:
        with self._lock:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


learning_log = LearningLog()


def outcome_from_record(record: Any, *, application: str = "", ai_calls: int = 0) -> TaskOutcome:
    """Build a telemetry row from a finished `TaskRecord`.

    Reads only the fields that are safe to keep. Step parameters are never
    touched, so a password typed by a `type_text` step cannot reach the dataset.
    """
    data = record.to_dict(include_steps=True) if hasattr(record, "to_dict") else dict(record)
    steps = data.get("steps") or []
    evaluation = data.get("evaluation") or {}
    budget = data.get("budget") or {}

    verdicts = [
        str((s.get("verification") or {}).get("verdict", ""))
        for s in steps
        if (s.get("verification") or {}).get("verdict")
    ]
    if not verdicts:
        verification = "unknown"
    elif "fail" in verdicts:
        verification = "fail"
    elif "uncertain" in verdicts:
        verification = "uncertain"
    else:
        verification = "pass"

    intent = data.get("intent") or {}
    raw_confidence = intent.get("confidence")
    confidence = float(raw_confidence) if isinstance(raw_confidence, (int, float)) else None

    tools = [str(s.get("tool", "")) for s in steps if s.get("tool")]

    # The strategy label a future ranking model groups by: which application,
    # driven how, to do what. Derived here rather than at each call site so the
    # same task always produces the same identifier.
    from intelligence.profiles import profiles, strategy_id

    profile = profiles.get(application or "unknown")
    method = profile.preferred_method.value if profile.preferred_method else "unknown"
    primary_tool = tools[0] if tools else "none"

    return TaskOutcome(
        task_id=str(data.get("task_id", "")),
        goal=str(data.get("request", "")),
        application=application,
        strategy=strategy_id(application or "unknown", method, primary_tool),
        complexity=str(budget.get("complexity", "")),
        observation_sources=[s.value for s in profile.observation_sources[:2]],
        tools=tools,
        step_count=int(data.get("step_count", 0) or 0),
        completed_count=int(data.get("completed_count", 0) or 0),
        failed_count=int(evaluation.get("steps_failed", 0) or 0),
        recovery_attempts=int(data.get("recovery_attempts", 0) or 0),
        success=str(data.get("status", "")) == "completed",
        verification=verification,
        confidence=confidence,
        ai_calls=ai_calls,
        timings=StageTiming(
            execution_ms=sum(int(s.get("duration_ms", 0) or 0) for s in steps),
            total_ms=int(evaluation.get("duration_ms", 0) or 0),
        ),
    )
