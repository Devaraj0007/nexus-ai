"""Approved personal context (phase 18, steps 18.1, 18.6 and 18.7).

What Nexus is allowed to know about the person using it, and — more
importantly — what it is not allowed to work out on its own.

The distinction this module is built around: **preferences are declared, not
inferred.** Nexus can observe that a browser was opened forty times and it
still does not write "preferred browser: Edge". It can *offer* that as a
suggestion, from measured counts, and the operator accepts or ignores it. The
difference matters because an inferred preference is a claim about a person
made by a machine that watched them, and the operator never agreed to it.

Six kinds of approved context, all optional and all deletable:

    preferred applications   what to use for a job, by role
    preferred workflows      named routines the operator wants offered
    approved folders         where Nexus may work
    projects                 a named piece of work: root, applications, notes
    automation preferences   how much to confirm, how far to go alone
    interaction preferences  how to answer: spoken, terse, verbose

Approved folders are the one entry with teeth: they are *proposed* here, and
the filesystem layer remains the authority on what may actually be read or
written. This module never widens the workspace on its own — it records a
request the operator made, and `automation.filesystem` still decides.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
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

log = logging.getLogger("nexus.knowledge.personal")

#: Roles an application can be preferred *for*. A person has a browser and a
#: terminal, not one preferred application.
ROLES = (
    "browser",
    "editor",
    "terminal",
    "notes",
    "mail",
    "chat",
    "files",
    "music",
)

#: Automation preference keys and their validators. Anything else is refused,
#: exactly as `memory.preferences` does — an unvalidated preference store is a
#: place for arbitrary data to accumulate.
AUTOMATION_PREFERENCES: dict[str, Any] = {
    "confirm_before_moderate": bool,
    "confirm_before_sensitive": bool,
    "allow_background_tasks": bool,
    "max_unattended_steps": int,
    "speak_results": bool,
    "verbosity": ("terse", "normal", "detailed"),
}

_PROJECT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,48}$")


@dataclass
class Project:
    """A named piece of work, as the operator described it."""

    project_id: str
    name: str = ""
    root: str = ""
    applications: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "name": self.name or self.project_id,
            "root": self.root,
            "applications": self.applications,
            "notes": self.notes[:500],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Project":
        return cls(
            project_id=str(payload.get("project_id", "")),
            name=str(payload.get("name", "")),
            root=str(payload.get("root", "")),
            applications=[str(a) for a in (payload.get("applications") or [])][:20],
            notes=str(payload.get("notes", ""))[:500],
        )


class PersonalContext:
    """The operator's declared context. Every write is theirs."""

    # -- preferred applications -----------------------------------------
    def set_preferred_application(
        self, role: str, application: str, *, note: str = ""
    ) -> MemoryRecord:
        role = (role or "").strip().lower()
        if role not in ROLES:
            raise ValueError(f"'{role}' is not a role; expected one of {', '.join(ROLES)}")
        return store.put(
            MemoryRecord(
                key=f"preferred_application:{role}",
                value=str(application).strip(),
                type=MemoryType.USER_APPROVED,
                source=MemorySource.USER,
                scope=MemoryScope.GLOBAL,
                retention=Retention.PERMANENT,
                permission=Permission.LOCAL_ONLY,
                note=note,
            )
        )

    def preferred_applications(self) -> dict[str, str]:
        return {
            record.key.split(":", 1)[1]: str(record.value)
            for record in store.usable(type=MemoryType.USER_APPROVED)
            if record.key.startswith("preferred_application:")
        }

    def suggest_preferred_applications(self, *, limit: int = 5) -> list[dict[str, Any]]:
        """What the telemetry suggests — as a suggestion, never a stored fact.

        Returned for the operator to accept or ignore. Nothing here writes.
        """
        from learning.dataset import build

        counts: dict[str, int] = {}
        for example in build().examples:
            application = (example.application or "").strip()
            if application and application != "unknown":
                counts[application] = counts.get(application, 0) + 1

        ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:limit]
        declared = set(self.preferred_applications().values())
        return [
            {
                "application": application,
                "observed_uses": uses,
                "already_declared": application in declared,
                "action": "offer to the operator; never stored without their approval",
            }
            for application, uses in ranked
        ]

    # -- approved folders -------------------------------------------------
    def approve_folder(self, path: str, *, note: str = "") -> MemoryRecord:
        """Record that the operator considers a folder in scope.

        A record, not a grant. `automation.filesystem` remains the authority on
        what can be read and written, and it does not consult this — so a
        malicious write here widens nothing.
        """
        resolved = str(Path(path).expanduser())
        return store.put(
            MemoryRecord(
                key=f"approved_folder:{resolved.lower()}",
                value=resolved,
                type=MemoryType.USER_APPROVED,
                source=MemorySource.USER,
                scope=MemoryScope.GLOBAL,
                retention=Retention.PERMANENT,
                permission=Permission.LOCAL_ONLY,
                note=note or "recorded preference; the filesystem layer still decides",
            )
        )

    def approved_folders(self) -> list[str]:
        return [
            str(record.value)
            for record in store.usable(type=MemoryType.USER_APPROVED)
            if record.key.startswith("approved_folder:")
        ]

    # -- projects ----------------------------------------------------------
    def set_project(self, project: Project) -> MemoryRecord:
        if not _PROJECT_ID.match(project.project_id or ""):
            raise ValueError(
                "a project id must be lowercase letters, digits, '-' or '_'"
            )
        return store.put(
            MemoryRecord(
                key=f"project:{project.project_id}",
                value=project.to_dict(),
                type=MemoryType.PROJECT,
                source=MemorySource.USER,
                scope=MemoryScope.PROJECT,
                scope_ref=project.project_id,
                retention=Retention.PERMANENT,
                permission=Permission.LOCAL_ONLY,
            )
        )

    def projects(self) -> list[Project]:
        return [
            Project.from_dict(record.value)
            for record in store.usable(type=MemoryType.PROJECT)
            if isinstance(record.value, dict)
        ]

    def project(self, project_id: str) -> Project | None:
        return next((p for p in self.projects() if p.project_id == project_id), None)

    # -- automation and interaction preferences ---------------------------
    def set_automation_preference(self, key: str, value: Any) -> MemoryRecord:
        key = (key or "").strip().lower()
        expected = AUTOMATION_PREFERENCES.get(key)
        if expected is None:
            raise ValueError(
                f"'{key}' is not an automation preference; expected one of "
                + ", ".join(sorted(AUTOMATION_PREFERENCES))
            )
        if isinstance(expected, tuple):
            if value not in expected:
                raise ValueError(f"'{key}' must be one of {', '.join(expected)}")
        elif expected is bool:
            if not isinstance(value, bool):
                raise ValueError(f"'{key}' must be true or false")
        elif expected is int:
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 100:
                raise ValueError(f"'{key}' must be a whole number between 0 and 100")

        return store.put(
            MemoryRecord(
                key=f"automation:{key}",
                value=value,
                type=MemoryType.USER_APPROVED,
                source=MemorySource.USER,
                scope=MemoryScope.GLOBAL,
                retention=Retention.PERMANENT,
                permission=Permission.LOCAL_ONLY,
            )
        )

    def automation_preferences(self) -> dict[str, Any]:
        return {
            record.key.split(":", 1)[1]: record.value
            for record in store.usable(type=MemoryType.USER_APPROVED)
            if record.key.startswith("automation:")
        }

    # -- the whole picture -------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Everything the operator has declared. The 'what do you know about me'."""
        return {
            "preferred_applications": self.preferred_applications(),
            "approved_folders": self.approved_folders(),
            "projects": [p.to_dict() for p in self.projects()],
            "automation_preferences": self.automation_preferences(),
            "legacy_preferences": _legacy_preferences(),
        }

    def forget_all(self) -> int:
        """Delete every declared personal record. Projects included."""
        removed = store.delete_where(type=MemoryType.USER_APPROVED)
        removed += store.delete_where(type=MemoryType.PROJECT)
        return removed


def _legacy_preferences() -> dict[str, Any]:
    """The phase 5 preference store, shown alongside rather than duplicated.

    `memory.preferences` already owns browser, voice and theme settings. Phase
    18 does not move them — two preference stores would be one too many — but
    an operator asking what Nexus knows should see both in one answer.
    """
    try:
        from memory.preferences import preferences

        return preferences.all()
    except Exception as exc:  # noqa: BLE001 - advisory
        log.debug("legacy preferences unavailable: %s", exc)
        return {}


personal = PersonalContext()
