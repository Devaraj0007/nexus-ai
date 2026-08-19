"""Application intelligence (phase 18, step 18.2).

What Nexus knows about driving one particular application on this particular
machine — assembled, not stored twice.

Three sources already exist and none of them is duplicated here:

    intelligence.profiles     the automation profile: observation sources,
                              action methods, known UI and failure patterns
    learning.applications     measured per-strategy success, from telemetry
    automation.applications   whether it is installed, and where

What this module adds is the fourth part that had no home: **observed facts
about this installation** — the version seen running, UI patterns noticed,
tools that turned out to work, verification methods that proved reliable. Those
are `APPLICATION`-scoped memory records, so they carry a source, a retention
and a permission like every other remembered fact, and the operator can delete
them one by one.

The assembled view is what callers use. `intelligence()` returns profile plus
measurement plus observation in one object, and each field says where it came
from — a seeded assumption, a measured rate, or an observation of this machine.
Blending those into one confident-looking number is how a system ends up
asserting things it never checked.

The link to phase 17 is deliberate and one-directional: this module *reads*
`learning.applications`. Nothing here trains anything, and nothing here writes
into the ML dataset.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from knowledge.models import (
    MemoryRecord,
    MemoryScope,
    MemorySource,
    MemoryType,
    Permission,
    Retention,
)
from knowledge.store import store

log = logging.getLogger("nexus.knowledge.applications")

#: Observation keys this module records. A fixed vocabulary, so application
#: memory cannot become a dumping ground for arbitrary strings.
OBSERVATION_KEYS = (
    "version",
    "ui_pattern",
    "working_tool",
    "failure_pattern",
    "verification_method",
)


def _normalise(application: str) -> str:
    return (application or "").strip().lower().removesuffix(".exe") or "unknown"


@dataclass
class ApplicationIntelligence:
    """Everything known about one application, with each part's provenance."""

    application: str
    display: str = ""
    #: From `intelligence.profiles` — seeded assumption or learned ordering.
    observation_sources: list[str] = field(default_factory=list)
    action_methods: list[str] = field(default_factory=list)
    known_ui_patterns: list[str] = field(default_factory=list)
    known_failure_patterns: list[str] = field(default_factory=list)
    profile_is_seeded: bool = True
    #: From `learning.applications` — measured, or absent.
    measured: dict[str, Any] = field(default_factory=dict)
    #: From this machine, recorded as memory records.
    observed: dict[str, list[Any]] = field(default_factory=dict)
    installed: bool | None = None
    executable: str = ""

    @property
    def known(self) -> bool:
        """Whether anything beyond the generic profile is known."""
        return bool(self.measured or self.observed or not self.profile_is_seeded)

    def to_dict(self) -> dict[str, Any]:
        return {
            "application": self.application,
            "display": self.display or self.application,
            "profile": {
                "observation_sources": self.observation_sources,
                "action_methods": self.action_methods,
                "known_ui_patterns": self.known_ui_patterns,
                "known_failure_patterns": self.known_failure_patterns,
                # The flag that separates an assumption from evidence.
                "seeded": self.profile_is_seeded,
            },
            "measured": self.measured,
            "observed": self.observed,
            "installed": self.installed,
            "executable": self.executable,
            "known": self.known,
        }


def observe(
    application: str,
    key: str,
    value: Any,
    *,
    note: str = "",
) -> MemoryRecord:
    """Record something noticed about an application on this machine.

    `OBSERVATION` source, so it is `UNTRUSTED` — it is something Nexus worked
    out, not something the operator declared, and the trust ladder reflects
    that however useful the observation is.
    """
    key = (key or "").strip().lower()
    if key not in OBSERVATION_KEYS:
        raise ValueError(
            f"'{key}' is not an application observation; expected one of "
            + ", ".join(OBSERVATION_KEYS)
        )
    name = _normalise(application)
    return store.put(
        MemoryRecord(
            key=f"{key}:{str(value)[:120]}",
            value=value,
            type=MemoryType.APPLICATION,
            source=MemorySource.OBSERVATION,
            scope=MemoryScope.APPLICATION,
            scope_ref=name,
            # Applications change under you: an observation from six months ago
            # about a version that has since updated is misinformation.
            retention=Retention.LONG,
            permission=Permission.LOCAL_ONLY,
            note=note,
        )
    )


def observations(application: str) -> dict[str, list[Any]]:
    """What has been noticed about this application, grouped by kind."""
    name = _normalise(application)
    grouped: dict[str, list[Any]] = {}
    for record in store.usable(type=MemoryType.APPLICATION, scope_ref=name):
        kind = record.key.split(":", 1)[0]
        grouped.setdefault(kind, []).append(record.value)
    return grouped


def forget(application: str) -> int:
    """Delete everything observed about one application."""
    return store.delete_where(
        type=MemoryType.APPLICATION, scope_ref=_normalise(application)
    )


def intelligence(application: str, *, check_installed: bool = False) -> ApplicationIntelligence:
    """Assemble everything known about an application from its three sources."""
    from intelligence.profiles import profiles

    name = _normalise(application)
    profile = profiles.get(application)

    view = ApplicationIntelligence(
        application=name,
        display=profile.display or name,
        observation_sources=[s.value for s in profile.observation_sources],
        action_methods=[m.value for m in profile.action_methods],
        known_ui_patterns=list(profile.known_ui_patterns),
        known_failure_patterns=list(profile.known_failure_patterns),
        profile_is_seeded=profile.seeded,
        # Phase 17 attaches its measurement here; absent means nothing measured.
        measured=dict(profile.strategy_metadata.get("learned") or {}),
        observed=observations(name),
    )

    if check_installed:
        view.installed, view.executable = _installed(application)
    return view


def _installed(application: str) -> tuple[bool | None, str]:
    """Whether this application resolves to something on this machine."""
    try:
        from automation.applications import resolve_application

        resolved = resolve_application(application)
        if resolved is None:
            return None, ""
        return True, str(getattr(resolved, "executable", "") or "")
    except Exception as exc:  # noqa: BLE001 - a lookup failure is not knowledge
        log.debug("could not resolve '%s': %s", application, exc)
        return None, ""


def catalogue() -> list[dict[str, Any]]:
    """Every application Nexus has a profile, a measurement or a note about."""
    from intelligence.profiles import profiles

    names = {_normalise(p.name) for p in profiles.all()}
    names |= {
        record.scope_ref
        for record in store.records(type=MemoryType.APPLICATION)
        if record.scope_ref
    }
    names.discard("unknown")
    return [intelligence(name).to_dict() for name in sorted(names)]


def context_for(application: str) -> str:
    """A short, factual block about an application for the planner.

    Only what is known, each line labelled with where it came from. Returns ""
    when nothing is known, so a plan for an unfamiliar application is not
    padded with a generic profile pretending to be knowledge.
    """
    view = intelligence(application)
    if not view.known:
        return ""

    lines = [f"APPLICATION INTELLIGENCE — {view.display}:"]
    if not view.profile_is_seeded:
        lines.append(f"- measured method order: {', '.join(view.action_methods)}")
    else:
        lines.append(
            f"- assumed method order (not yet measured): {', '.join(view.action_methods)}"
        )

    strategies = view.measured.get("strategies") or []
    for entry in strategies[:3]:
        rate = entry.get("success_rate")
        if rate is not None:
            lines.append(
                f"- measured: '{entry.get('strategy')}' succeeded "
                f"{rate:.0%} of {entry.get('attempts')} attempt(s)"
            )

    for kind, values in view.observed.items():
        unique = list(dict.fromkeys(str(v)[:80] for v in values))[:3]
        lines.append(f"- observed {kind}: {', '.join(unique)}")

    for pattern in view.known_failure_patterns[:2]:
        lines.append(f"- known failure pattern: {pattern}")

    return "\n".join(lines)
