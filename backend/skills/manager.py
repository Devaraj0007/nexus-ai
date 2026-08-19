"""Skill subsystem startup and status (phase 13, steps 9, 16).

Two jobs: bring the subsystem up in the right order, and answer "what is
installed and what state is it in".

Startup order matters and is not arbitrary:

1. **Built-ins are registered from code**, as TRUSTED, and then reconciled with
   any persisted record so a built-in the user disabled *stays* disabled. A
   built-in that silently re-enabled itself on every restart would make the
   disable button a suggestion.
2. **Persisted external skills are restored** from disk. Their trust comes from
   the signed record; a record that fails its integrity check is dropped by the
   store, so a tampered one restores as nothing rather than as trusted.
3. **New packages on disk are discovered** and installed as INSTALLED/UNKNOWN —
   present, visible, and unable to run until the user acts.

No skill is ever auto-enabled at startup except one the user had already
enabled. There is no path here by which putting a folder on disk causes code to
run.
"""

from __future__ import annotations

import logging
from typing import Any

from skills.lifecycle import discover, install
from skills.models import SkillRecord, SkillStatus, SkillTrust
from skills.registry import registry
from skills.store import skills as skill_store

log = logging.getLogger("nexus.skills.manager")


class SkillManager:
    async def startup(self) -> dict[str, Any]:
        """Register built-ins, restore persisted skills, discover new packages."""
        summary = {
            "builtin": 0,
            "restored": 0,
            "discovered": 0,
            "rejected": [],
            "enabled": 0,
        }

        persisted = {r.skill_id: r for r in skill_store.list()}

        # ---- 1. built-ins ------------------------------------------------
        from skills.builtin import BUILTIN_SKILLS

        for skill_class in BUILTIN_SKILLS:
            try:
                instance = skill_class()
            except Exception as exc:  # noqa: BLE001 - a broken built-in is a bug,
                # but must not stop the rest of the subsystem from coming up.
                log.exception("built-in skill %s failed to construct", skill_class.__name__)
                summary["rejected"].append(f"{skill_class.__name__}: {exc}"[:200])
                continue

            record, report = await install(
                dict(instance.MANIFEST),
                location="builtin",
                trust=SkillTrust.TRUSTED,
                instance=instance,
            )
            if record is None:
                log.error(
                    "built-in skill %s is invalid: %s", skill_class.__name__, report.summary()
                )
                summary["rejected"].append(f"{skill_class.__name__}: {report.summary()}"[:200])
                continue

            summary["builtin"] += 1

            # Reconcile with what the user last decided about this skill.
            previous = persisted.get(record.skill_id)
            if previous is not None:
                record.granted = list(previous.granted)
                record.history = list(previous.history)
                if previous.status is SkillStatus.DISABLED:
                    record.status = SkillStatus.DISABLED
                elif previous.status is SkillStatus.ENABLED and not record.ungranted_permissions:
                    record.status = SkillStatus.ENABLED
                registry.register(record, instance=instance)
                skill_store.save(record)

            # A built-in that needs nothing granted is enabled on first sight.
            # One that needs a permission waits for the user, like any other.
            elif not record.declared_permissions:
                record.status = SkillStatus.ENABLED
                registry.register(record, instance=instance)
                skill_store.save(record)

        # ---- 2. persisted external skills ---------------------------------
        for skill_id, record in persisted.items():
            if registry.has(skill_id):
                continue  # a built-in, already reconciled above
            if record.trust is SkillTrust.BLOCKED:
                continue

            instance = None
            if record.kind.value == "python" and record.trust.may_import_python:
                from skills.lifecycle import _load_python

                instance, error = _load_python(record)
                if instance is None:
                    record.status = SkillStatus.DISABLED
                    record.last_error = error
                    log.warning("skill %s did not load: %s", skill_id, error)

            registry.register(record, instance=instance)
            summary["restored"] += 1

        # ---- 3. new packages on disk --------------------------------------
        for directory, raw, error in discover():
            if error:
                log.info("skipping %s: %s", directory.name, error)
                summary["rejected"].append(f"{directory.name}: {error}"[:200])
                continue

            skill_id = str(raw.get("name", "")).strip().lower()
            if not skill_id or registry.has(skill_id):
                continue

            record, report = await install(
                raw,
                location=directory.name,
                # Nothing about being on disk establishes trust.
                trust=SkillTrust.UNKNOWN,
            )
            if record is None:
                summary["rejected"].append(f"{directory.name}: {report.summary()}"[:200])
                continue
            summary["discovered"] += 1

        summary["enabled"] = len(registry.enabled())
        log.info(
            "skills ready — %d built-in, %d restored, %d discovered, %d enabled",
            summary["builtin"], summary["restored"], summary["discovered"], summary["enabled"],
        )
        return summary

    async def shutdown(self) -> None:
        """Nothing to stop: skills hold no background tasks of their own.

        A skill runs only inside `run_skill`, which is awaited by whoever called
        it. There is no scheduler here and no watcher — a skill that wanted to
        run on a schedule would be invoked by a Phase 12 workflow, which owns
        that machinery.
        """
        return None

    def status(self) -> dict[str, Any]:
        from skills.discovery import catalogue

        records = registry.list()
        return {
            "skills": [r.to_dict() for r in records],
            "count": len(records),
            "enabled": len(registry.enabled()),
            "awaiting_permission": [
                r.skill_id for r in records if r.ungranted_permissions
            ],
            "untrusted": [
                r.skill_id for r in records if r.trust is not SkillTrust.TRUSTED
            ],
            "capabilities": catalogue()["available_skills"],
        }

    def get(self, skill_id: str) -> SkillRecord | None:
        return registry.get(skill_id)


manager = SkillManager()
