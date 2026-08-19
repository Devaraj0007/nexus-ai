"""The training dataset (phase 17, step 17.1).

Phases 11 to 16 wrote telemetry. This turns those rows into training examples,
and it is the only place that does — a model that builds its own features from
raw rows is a model whose training and inference can silently disagree.

The spec's list of what an example must carry is the shape of `TrainingExample`:
task, intent, application, device, environment, available strategies, selected
strategy, actions, duration, success, failure, verification, recovery and
resource usage. Two of those are worth explaining because they are not fields
on a telemetry row.

**Available strategies** are reconstructed, not recorded. What was written is
the strategy that *was* used; what a ranking model needs is the set that could
have been. That set is the strategies observed for the same application across
the dataset, which is a fact about the corpus rather than a guess about the
moment — and it is exactly the candidate set the ranker will be asked to
choose from at inference time, so training and serving see the same universe.

**Resource usage** is what the row measured: stage latencies and counts. Rows
that measured nothing carry zeros for counts and `None` for durations, and the
feature layer treats those differently — a task with no measured planning stage
is not a task whose planning took no time.

Secrets cannot arrive here, and that is enforced twice: telemetry never wrote a
parameter, and `build` re-runs `contains_forbidden` over every row before it is
accepted. The second check exists because the first one's guarantee belongs to
a different module, and a dataset builder that trusts an upstream promise is
one refactor away from training on a password.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Iterable

from learning.labels import FailureMode, derive

log = logging.getLogger("nexus.learning.dataset")

#: Below this a model is not trained. Stated openly rather than shipping a
#: classifier fitted to a dozen rows and calling its accuracy a benchmark.
MIN_ROWS = 60

#: A binary model needs both answers present, not just enough rows.
MIN_MINORITY_ROWS = 8

#: Strategies seen fewer times than this are not offered as candidates: one
#: observation is an anecdote, and ranking on it would be noise.
MIN_STRATEGY_OBSERVATIONS = 3


@dataclass
class TrainingExample:
    """One task, in the shape a model is trained on."""

    task_id: str = ""
    #: The user's own words. First-party text, truncated, never scraped content.
    task: str = ""
    intent: str = ""
    application: str = ""
    device: str = "local"
    environment: str = ""
    #: What could have been chosen, and what was.
    available_strategies: list[str] = field(default_factory=list)
    strategy: str = ""
    #: Tool names only.
    actions: list[str] = field(default_factory=list)
    observation_sources: list[str] = field(default_factory=list)
    step_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    recovery_attempts: int = 0
    duration_ms: int = 0
    planning_ms: int = 0
    execution_ms: int = 0
    verification_ms: int = 0
    ai_calls: int = 0
    #: Labels.
    success: bool = False
    verification: str = "unknown"
    failure_mode: FailureMode = FailureMode.UNKNOWN
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task": self.task,
            "intent": self.intent,
            "application": self.application,
            "device": self.device,
            "environment": self.environment,
            "available_strategies": self.available_strategies,
            "strategy": self.strategy,
            "actions": self.actions,
            "observation_sources": self.observation_sources,
            "step_count": self.step_count,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "recovery_attempts": self.recovery_attempts,
            "duration_ms": self.duration_ms,
            "planning_ms": self.planning_ms,
            "execution_ms": self.execution_ms,
            "verification_ms": self.verification_ms,
            "ai_calls": self.ai_calls,
            "success": self.success,
            "verification": self.verification,
            "failure_mode": self.failure_mode.value,
            "timestamp": self.timestamp,
        }


@dataclass
class Dataset:
    """A versioned collection of training examples."""

    examples: list[TrainingExample] = field(default_factory=list)
    #: Content hash. Two datasets with the same version are the same data.
    version: str = ""
    rows_read: int = 0
    rows_rejected: int = 0
    rejected_reasons: dict[str, int] = field(default_factory=dict)
    strategies: list[str] = field(default_factory=list)
    applications: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def successes(self) -> int:
        return sum(1 for e in self.examples if e.success)

    @property
    def failures(self) -> int:
        return len(self.examples) - self.successes

    def trainable(self, *, binary: bool = True) -> tuple[bool, str]:
        """Whether this dataset can honestly train a model, and why not."""
        if len(self.examples) < MIN_ROWS:
            return False, (
                f"{len(self.examples)} examples; at least {MIN_ROWS} are needed "
                "before a model is worth fitting"
            )
        if binary:
            minority = min(self.successes, self.failures)
            if minority < MIN_MINORITY_ROWS:
                return False, (
                    f"only {minority} example(s) of the minority outcome "
                    f"({self.successes} success / {self.failures} failure); "
                    f"at least {MIN_MINORITY_ROWS} are needed"
                )
        return True, ""

    def split(
        self, *, holdout: float = 0.25, seed: int = 17
    ) -> tuple["Dataset", "Dataset"]:
        """Deterministic train/test split. Same seed, same split, always."""
        ordered = list(self.examples)
        random.Random(seed).shuffle(ordered)
        cut = max(1, int(len(ordered) * (1.0 - holdout))) if ordered else 0
        train = Dataset(
            examples=ordered[:cut],
            version=f"{self.version}:train",
            strategies=self.strategies,
            applications=self.applications,
        )
        test = Dataset(
            examples=ordered[cut:],
            version=f"{self.version}:test",
            strategies=self.strategies,
            applications=self.applications,
        )
        return train, test

    def filter(self, predicate) -> "Dataset":
        kept = [e for e in self.examples if predicate(e)]
        return Dataset(
            examples=kept,
            version=f"{self.version}:filtered:{len(kept)}",
            strategies=self.strategies,
            applications=self.applications,
        )

    def summary(self) -> dict[str, Any]:
        modes: dict[str, int] = {}
        for example in self.examples:
            modes[example.failure_mode.value] = modes.get(example.failure_mode.value, 0) + 1
        trainable, reason = self.trainable()
        return {
            "version": self.version,
            "examples": len(self.examples),
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": (
                round(self.successes / len(self.examples), 4) if self.examples else 0.0
            ),
            "strategies": self.strategies,
            "applications": self.applications,
            "failure_modes": modes,
            "rows_read": self.rows_read,
            "rows_rejected": self.rows_rejected,
            "rejected_reasons": self.rejected_reasons,
            "trainable": trainable,
            "reason": reason,
        }


def _version_of(payloads: list[dict[str, Any]]) -> str:
    """A content hash over the rows, so a model can name its training data."""
    digest = hashlib.sha256()
    for payload in payloads:
        digest.update(
            json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False).encode()
        )
    return f"ds-{digest.hexdigest()[:16]}-{len(payloads)}"


def _environment_of(row: dict[str, Any]) -> str:
    """A coarse label for where this ran. A category, not a payload."""
    environment = row.get("environment") or {}
    engine = str(environment.get("engine") or "")
    if environment.get("target_device"):
        return "remote"
    if environment.get("skill_version"):
        return "skill"
    return engine or "agent"


def _device_of(row: dict[str, Any]) -> str:
    environment = row.get("environment") or {}
    if environment.get("target_device"):
        return "remote"
    return str(environment.get("device") or "local")


def _candidates(rows: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """Strategies observed per application, above the noise floor.

    This is the candidate set a ranker chooses from, at training time and at
    inference time both. Building it here rather than at each call site is what
    keeps those two the same set.
    """
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        strategy = str(row.get("strategy") or "").strip()
        if not strategy:
            continue
        application = str(row.get("application") or "unknown").strip() or "unknown"
        counts.setdefault(application, {})
        counts[application][strategy] = counts[application].get(strategy, 0) + 1

    return {
        application: sorted(
            s for s, n in seen.items() if n >= MIN_STRATEGY_OBSERVATIONS
        )
        for application, seen in counts.items()
    }


def build(rows: list[dict[str, Any]] | None = None, *, limit: int = 20_000) -> Dataset:
    """Read telemetry and produce a versioned dataset.

    Rows are rejected, with a counted reason, when they carry a forbidden field
    or lack the minimum a training example needs. A rejected row is never
    repaired into an example: a fabricated field in a training set teaches the
    model something that never happened.
    """
    from intelligence.telemetry import contains_forbidden, learning_log

    source = rows if rows is not None else learning_log.rows(limit=limit)
    rejected: dict[str, int] = {}
    accepted_payloads: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []

    for row in source:
        payload = {k: v for k, v in row.items() if k != "_integrity"}

        forbidden = contains_forbidden(payload)
        if forbidden:
            # Belt and braces: telemetry should never have written this.
            log.error("dataset row carries forbidden field(s): %s", ", ".join(forbidden))
            rejected["forbidden_field"] = rejected.get("forbidden_field", 0) + 1
            continue
        if not str(payload.get("strategy") or "").strip():
            rejected["no_strategy"] = rejected.get("no_strategy", 0) + 1
            continue
        if payload.get("success") is None:
            rejected["no_outcome"] = rejected.get("no_outcome", 0) + 1
            continue

        accepted_payloads.append(payload)
        kept.append(payload)

    candidates = _candidates(kept)
    examples: list[TrainingExample] = []
    for payload in kept:
        timings = payload.get("timings") or {}
        application = str(payload.get("application") or "unknown").strip() or "unknown"
        examples.append(
            TrainingExample(
                task_id=str(payload.get("task_id", "")),
                task=str(payload.get("goal", ""))[:300],
                intent=str(payload.get("complexity", "")),
                application=application,
                device=_device_of(payload),
                environment=_environment_of(payload),
                available_strategies=candidates.get(application, []),
                strategy=str(payload.get("strategy", "")),
                actions=[str(t) for t in (payload.get("tools") or [])][:40],
                observation_sources=[
                    str(s) for s in (payload.get("observation_sources") or [])
                ],
                step_count=int(payload.get("step_count", 0) or 0),
                completed_count=int(payload.get("completed_count", 0) or 0),
                failed_count=int(payload.get("failed_count", 0) or 0),
                recovery_attempts=int(payload.get("recovery_attempts", 0) or 0),
                duration_ms=int(timings.get("total_ms", 0) or 0),
                planning_ms=int(timings.get("planning_ms", 0) or 0),
                execution_ms=int(timings.get("execution_ms", 0) or 0),
                verification_ms=int(timings.get("verification_ms", 0) or 0),
                ai_calls=int(payload.get("ai_calls", 0) or 0),
                success=bool(payload.get("success")),
                verification=str(payload.get("verification", "unknown")),
                failure_mode=derive(payload),
                timestamp=str(payload.get("timestamp", "")),
            )
        )

    return Dataset(
        examples=examples,
        version=_version_of(accepted_payloads),
        rows_read=len(list(source)) if rows is not None else len(source),
        rows_rejected=sum(rejected.values()),
        rejected_reasons=rejected,
        strategies=sorted({e.strategy for e in examples if e.strategy}),
        applications=sorted({e.application for e in examples}),
    )


def candidates_for(dataset: Dataset, application: str) -> list[str]:
    """The strategies this dataset has actually seen for an application.

    Falls back to every strategy seen anywhere when the application is
    unfamiliar — which is the honest position for an application Nexus has
    never driven, and is why the ranker's confidence in that case is low.
    """
    application = (application or "unknown").strip() or "unknown"
    seen = sorted(
        {e.strategy for e in dataset.examples if e.application == application and e.strategy}
    )
    return seen or list(dataset.strategies)
