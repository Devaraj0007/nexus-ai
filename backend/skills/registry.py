"""The one authoritative skill registry (phase 13, step 3).

One registry, not several. It holds `SkillRecord`s — metadata, lifecycle state,
trust, grants — and, for skills whose code is loadable, the live object.

It deliberately does **not** duplicate `automation.registry`. That one owns
tools: what they are, what they accept, what they cost in risk. This one owns
packages: which are installed, which are enabled, what they are allowed to call.
A skill's tools are looked up in the tool registry every time rather than copied
here, so a tool removed from Nexus immediately makes the skills naming it
invalid instead of leaving a stale duplicate that says otherwise.

The `search` implementation is deliberately dull — substring matching over name,
description and declared tools. Ranking skills by relevance is exactly the
ML-flavoured feature the spec defers to a later phase, so this returns matches
in a stable order and lets the caller decide.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from skills.models import SkillRecord, SkillStatus, SkillTrust

log = logging.getLogger("nexus.skills.registry")


class SkillRegistry:
    """Installed skills and their live objects."""

    def __init__(self) -> None:
        self._records: dict[str, SkillRecord] = {}
        #: skill_id -> the loaded `Skill` instance, for PYTHON skills only.
        self._loaded: dict[str, Any] = {}
        self._lock = threading.Lock()

    # -- registration ----------------------------------------------------

    def register(self, record: SkillRecord, *, instance: Any = None) -> bool:
        """Add or replace a record. Returns False if it may not be registered."""
        if not record.skill_id:
            return False
        if record.trust is SkillTrust.BLOCKED:
            log.warning("refusing to register blocked skill '%s'", record.skill_id)
            return False

        with self._lock:
            self._records[record.skill_id] = record
            if instance is not None:
                self._loaded[record.skill_id] = instance
            elif record.skill_id in self._loaded and record.kind.value == "declarative":
                # A skill that changed kind must not keep a stale Python body.
                self._loaded.pop(record.skill_id, None)
        return True

    def unregister(self, skill_id: str) -> bool:
        with self._lock:
            self._loaded.pop(skill_id, None)
            return self._records.pop(skill_id, None) is not None

    def unload(self, skill_id: str) -> bool:
        """Drop a skill's live Python object, keeping its record.

        Used when trust is withdrawn: the record stays so the user can see the
        skill and re-trust it, but nothing of its code remains reachable.
        """
        with self._lock:
            return self._loaded.pop((skill_id or "").strip().lower(), None) is not None

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._loaded.clear()

    # -- lookup ------------------------------------------------------------

    def get(self, skill_id: str) -> SkillRecord | None:
        return self._records.get((skill_id or "").strip().lower())

    def instance(self, skill_id: str) -> Any:
        return self._loaded.get((skill_id or "").strip().lower())

    def has(self, skill_id: str) -> bool:
        return (skill_id or "").strip().lower() in self._records

    def list(self, *, status: SkillStatus | None = None) -> list[SkillRecord]:
        records = sorted(self._records.values(), key=lambda r: r.skill_id)
        if status is not None:
            records = [r for r in records if r.status is status]
        return records

    def enabled(self) -> list[SkillRecord]:
        return self.list(status=SkillStatus.ENABLED)

    def versions(self) -> dict[str, str]:
        """skill_id -> installed version, for dependency validation."""
        return {r.skill_id: r.version for r in self._records.values()}

    def enabled_ids(self) -> set[str]:
        return {r.skill_id for r in self._records.values() if r.status is SkillStatus.ENABLED}

    def search(self, query: str, *, enabled_only: bool = False) -> list[SkillRecord]:
        """Substring match over name, description and declared tools."""
        needle = (query or "").strip().lower()
        candidates = self.enabled() if enabled_only else self.list()
        if not needle:
            return candidates

        matches: list[SkillRecord] = []
        for record in candidates:
            haystack = " ".join(
                [record.skill_id, record.name, record.description, *record.declared_tools]
            ).lower()
            if needle in haystack:
                matches.append(record)
        return matches

    # -- state -------------------------------------------------------------

    def set_status(self, skill_id: str, status: SkillStatus) -> bool:
        record = self.get(skill_id)
        if record is None:
            return False
        record.status = status
        return True

    def dependents_of(self, skill_id: str) -> list[str]:
        """Enabled skills that declare a dependency on `skill_id`.

        Consulted before disabling or removing something, so a skill is not
        pulled out from under another one that is running on it.
        """
        out: list[str] = []
        for record in self._records.values():
            if record.status is not SkillStatus.ENABLED:
                continue
            for dependency in record.manifest.get("dependencies", []) or []:
                name = (
                    dependency.get("skill")
                    if isinstance(dependency, dict)
                    else str(dependency)
                )
                if str(name or "").strip().lower() == skill_id:
                    out.append(record.skill_id)
                    break
        return out

    def snapshot(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.list()]


registry = SkillRegistry()
