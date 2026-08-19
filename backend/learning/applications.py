"""Application-specific learning (phase 17, step 17.8).

Phase 11 seeded `intelligence.profiles` with a documented starting ordering —
Chrome exposes a DOM, Notepad answers to the keyboard, Electron's accessibility
tree is thin — and said plainly that those were *not* measurements, marking each
profile `seeded=True`. This module is what replaces them with measurements.

What is learned is a table, not a rule: per application, per strategy, how many
times it was tried, how often it succeeded, how often verification passed, and
how long it took. From that table an ordering falls out, and the ordering is
written back into the profile as data with `seeded=False`, so anyone reading a
profile can tell whether they are looking at a starting assumption or at
evidence.

Two guards make the difference between learning and superstition:

**A minimum sample.** A strategy tried twice has no measured success rate, it
has an anecdote. Below `MIN_OBSERVATIONS` the strategy is recorded but is not
allowed to move the ordering.

**A minimum margin.** Reordering an application's methods on a 2% difference
would make Nexus thrash between approaches that are, as far as the data can
tell, the same. A learned ordering has to be meaningfully better than the one
it replaces.

Nothing here is hardcoded per application, and nothing is written unless it was
measured. An application with no evidence keeps its seeded ordering, and says
so.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from intelligence.profiles import ActionMethod, ObservationSource, profiles
from learning.dataset import Dataset, build

log = logging.getLogger("nexus.learning.applications")

#: Times a strategy must have been tried before its success rate is a number
#: anyone should act on.
MIN_OBSERVATIONS = 5

#: How much better one method must be than another to reorder the profile.
MIN_MARGIN = 0.10

#: The method embedded in a strategy id: `chrome_dom_search` -> `dom`.
_METHOD_BY_NAME = {m.value: m for m in ActionMethod}
_SOURCE_BY_NAME = {s.value: s for s in ObservationSource}


@dataclass
class StrategyStats:
    """What was measured for one strategy in one application."""

    strategy: str
    method: str = ""
    attempts: int = 0
    successes: int = 0
    verified: int = 0
    total_ms: int = 0

    @property
    def success_rate(self) -> float | None:
        """None below the minimum sample. Never a rate computed from two rows."""
        if self.attempts < MIN_OBSERVATIONS:
            return None
        return round(self.successes / self.attempts, 4)

    @property
    def verification_rate(self) -> float | None:
        if self.attempts < MIN_OBSERVATIONS:
            return None
        return round(self.verified / self.attempts, 4)

    @property
    def average_ms(self) -> int | None:
        if not self.attempts or not self.total_ms:
            return None
        return int(self.total_ms / self.attempts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "method": self.method,
            "attempts": self.attempts,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "verification_rate": self.verification_rate,
            "average_ms": self.average_ms,
            "sufficient_sample": self.attempts >= MIN_OBSERVATIONS,
        }


@dataclass
class ApplicationLearning:
    """Everything measured about driving one application."""

    application: str
    strategies: dict[str, StrategyStats] = field(default_factory=dict)
    observation_sources: dict[str, int] = field(default_factory=dict)

    @property
    def attempts(self) -> int:
        return sum(s.attempts for s in self.strategies.values())

    def ranked(self) -> list[StrategyStats]:
        """Strategies with a sufficient sample, best measured first."""
        usable = [s for s in self.strategies.values() if s.success_rate is not None]
        return sorted(
            usable,
            key=lambda s: (s.success_rate or 0.0, s.attempts, -(s.average_ms or 0)),
            reverse=True,
        )

    def method_order(self) -> list[str]:
        """Action methods ordered by their measured success rate.

        Aggregated across strategies, because "does the keyboard work in this
        application" is a question about the method, and each strategy is only
        one use of one.
        """
        by_method: dict[str, list[tuple[int, int]]] = {}
        for stats in self.strategies.values():
            if not stats.method:
                continue
            by_method.setdefault(stats.method, []).append((stats.successes, stats.attempts))

        scored: list[tuple[str, float, int]] = []
        for method, pairs in by_method.items():
            successes = sum(s for s, _ in pairs)
            attempts = sum(a for _, a in pairs)
            if attempts < MIN_OBSERVATIONS:
                continue
            scored.append((method, successes / attempts, attempts))

        scored.sort(key=lambda item: (item[1], item[2]), reverse=True)
        return [method for method, _, _ in scored]

    def to_dict(self) -> dict[str, Any]:
        return {
            "application": self.application,
            "attempts": self.attempts,
            "strategies": [s.to_dict() for s in self.ranked()]
            + [s.to_dict() for s in self.strategies.values() if s.success_rate is None],
            "method_order": self.method_order(),
            "observation_sources": self.observation_sources,
        }


def _method_of(strategy: str, application: str) -> str:
    """Pull the method out of a strategy id, if it names one.

    `strategy_id` builds `<application>_<method>_<intent>`, so the method is the
    segment after the application slug. Anything that does not resolve to a
    known method returns empty rather than a guess — an unparsed id must not
    become a vote for whichever method it happens to resemble.
    """
    slug = "".join(c if c.isalnum() else "_" for c in application.lower().removesuffix(".exe"))
    remainder = strategy[len(slug) + 1 :] if strategy.startswith(slug + "_") else strategy
    for name in _METHOD_BY_NAME:
        if remainder.startswith(name + "_") or remainder == name:
            return name
    return ""


def measure(dataset: Dataset | None = None) -> dict[str, ApplicationLearning]:
    """Build the per-application table from the dataset. Pure measurement."""
    dataset = dataset if dataset is not None else build()
    learned: dict[str, ApplicationLearning] = {}

    for example in dataset.examples:
        application = example.application or "unknown"
        entry = learned.setdefault(application, ApplicationLearning(application=application))
        stats = entry.strategies.setdefault(
            example.strategy,
            StrategyStats(
                strategy=example.strategy, method=_method_of(example.strategy, application)
            ),
        )
        stats.attempts += 1
        if example.success:
            stats.successes += 1
        if example.verification == "pass":
            stats.verified += 1
        stats.total_ms += max(0, example.duration_ms)

        for source in example.observation_sources:
            entry.observation_sources[source] = entry.observation_sources.get(source, 0) + 1

    return learned


def apply_to_profiles(
    learned: dict[str, ApplicationLearning] | None = None, *, save: bool = True
) -> dict[str, Any]:
    """Write measured orderings into the application profiles.

    Returns what changed and what did not, with the reason. A profile is only
    reordered when the evidence clears both guards; otherwise the seeded
    ordering stands and the measurement is attached alongside it, which is
    still useful and is honest about being insufficient.
    """
    learned = learned if learned is not None else measure()
    changes: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []

    for application, entry in learned.items():
        if application in {"", "unknown"}:
            continue
        profile = profiles.get(application)
        order = entry.method_order()

        # The measurement is always attached: knowing that a profile is backed
        # by 40 observations is useful even when it changes nothing.
        profile.strategy_metadata["learned"] = {
            "attempts": entry.attempts,
            "strategies": [s.to_dict() for s in entry.ranked()][:10],
            "method_order": order,
        }

        if len(order) < 2:
            unchanged.append(
                {
                    "application": application,
                    "reason": (
                        "fewer than two methods have a sufficient sample; the "
                        "seeded ordering stands"
                    ),
                }
            )
            profiles.upsert(profile)
            continue

        current = [m.value for m in profile.action_methods]
        if current[:1] == order[:1]:
            unchanged.append(
                {
                    "application": application,
                    "reason": "the measured best method is already preferred",
                }
            )
            profiles.upsert(profile)
            continue

        # Only reorder on a real margin.
        rates = {
            method: (
                sum(
                    s.successes for s in entry.strategies.values() if s.method == method
                )
                / max(
                    1,
                    sum(
                        s.attempts for s in entry.strategies.values() if s.method == method
                    ),
                )
            )
            for method in order
        }
        best, runner_up = order[0], order[1]
        if rates[best] - rates[runner_up] < MIN_MARGIN:
            unchanged.append(
                {
                    "application": application,
                    "reason": (
                        f"'{best}' beats '{runner_up}' by "
                        f"{rates[best] - rates[runner_up]:.2f}, below the {MIN_MARGIN} "
                        "margin needed to reorder"
                    ),
                }
            )
            profiles.upsert(profile)
            continue

        reordered = [
            _METHOD_BY_NAME[m] for m in order if m in _METHOD_BY_NAME
        ]
        for method in profile.action_methods:
            if method not in reordered:
                reordered.append(method)
        previous = current
        profile.action_methods = reordered
        #: The flag that tells a reader this is evidence, not an assumption.
        profile.seeded = False
        profiles.upsert(profile)
        changes.append(
            {
                "application": application,
                "from": previous,
                "to": [m.value for m in reordered],
                "attempts": entry.attempts,
                "rates": {k: round(v, 4) for k, v in rates.items()},
            }
        )

    if save:
        profiles.save()

    return {
        "changed": changes,
        "unchanged": unchanged,
        "applications": len(learned),
    }


def report(dataset: Dataset | None = None) -> dict[str, Any]:
    """The measured picture, without writing anything."""
    learned = measure(dataset)
    return {
        "applications": [entry.to_dict() for entry in learned.values()],
        "minimum_observations": MIN_OBSERVATIONS,
        "minimum_margin": MIN_MARGIN,
    }
