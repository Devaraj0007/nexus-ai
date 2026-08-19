"""Install, enable, update, rollback, remove (phase 13, steps 9, 10, 11, 18).

The installation pipeline the spec asks for, in order:

    discover -> read manifest -> validate -> security check -> dependency check
             -> install -> register -> DISABLED unless trust is established

The last clause is the one that matters. A newly installed skill is `INSTALLED`,
not `ENABLED`, and a skill whose trust is not TRUSTED cannot be enabled at all
until the user says so explicitly. So the default outcome of installing
something you know nothing about is a package that sits there doing nothing.

**Loading Python is the security decision, and it happens here.** `_load_python`
refuses to import a module unless the record's trust is TRUSTED. Everything
after import is cooperative — an imported module owns the process — so this is
the point where refusal is still meaningful, and it is enforced before
`importlib` is touched rather than after.

Update and rollback keep the previous version's full record in `history`, so a
failed update restores the exact record that was working rather than
re-deriving one. New permissions introduced by an update are **not** carried
over from the old grant: an update that starts asking for `filesystem.write`
gets an ungranted permission and stops, which is the whole point of granting
per-permission rather than per-skill.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.events import Event, bus
from app.config import settings
from security.audit import AuditEvent, audit
from skills.manifest import ValidationReport, validate_manifest
from skills.models import (
    Permission,
    PermissionGrant,
    SkillKind,
    SkillRecord,
    SkillStatus,
    SkillTrust,
)
from skills.registry import registry
from skills.store import executions as execution_store
from skills.store import skills as skill_store

log = logging.getLogger("nexus.skills.lifecycle")

MANIFEST_NAME = "manifest.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def skills_directory() -> Path:
    """Where external and development skills live. Confined by construction."""
    path = settings.data_dir / "skills" / "packages"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _nexus_version() -> str:
    from app import version

    return version.VERSION


def _validate(raw: dict[str, Any], *, fresh: bool, skill_id: str = "") -> ValidationReport:
    existing = set(registry.versions()) if fresh else set()
    existing.discard(skill_id)
    return validate_manifest(
        raw,
        nexus_version=_nexus_version(),
        known_skills=registry.versions(),
        enabled_skills=registry.enabled_ids(),
        existing_ids=existing,
    )


# ---------------------------------------------------------------------------
# Discovery (step 9)
# ---------------------------------------------------------------------------


def discover() -> list[tuple[Path, dict[str, Any], str]]:
    """Find skill packages on disk. Returns (directory, manifest, error)."""
    found: list[tuple[Path, dict[str, Any], str]] = []
    root = skills_directory()

    for entry in sorted(root.iterdir()) if root.is_dir() else []:
        if not entry.is_dir():
            continue
        manifest_path = entry / MANIFEST_NAME
        if not manifest_path.is_file():
            found.append((entry, {}, f"no {MANIFEST_NAME}"))
            continue
        try:
            # A manifest is data. Size-capped so a huge file cannot be used to
            # exhaust memory before validation gets a chance to reject it.
            if manifest_path.stat().st_size > 256_000:
                found.append((entry, {}, "manifest is implausibly large"))
                continue
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            found.append((entry, {}, f"unreadable manifest: {exc}"))
            continue
        found.append((entry, raw if isinstance(raw, dict) else {}, ""))
    return found


# ---------------------------------------------------------------------------
# Install (step 9)
# ---------------------------------------------------------------------------


async def install(
    raw_manifest: dict[str, Any],
    *,
    location: str = "",
    trust: SkillTrust = SkillTrust.UNKNOWN,
    instance: Any = None,
) -> tuple[SkillRecord | None, ValidationReport]:
    """Validate and install a skill. Installed skills are never auto-enabled."""
    report = _validate(raw_manifest, fresh=True)

    if not report.valid or report.manifest is None:
        audit.record(
            AuditEvent.SKILL_REJECTED,
            message=f"rejected a skill: {report.summary()}",
            detail={"location": location, "errors": [i.to_dict() for i in report.errors]},
        )
        return None, report

    manifest = report.manifest

    if trust is SkillTrust.BLOCKED:
        audit.record(
            AuditEvent.SKILL_REJECTED,
            message=f"'{manifest.skill_id}' is blocked",
            detail={"location": location},
        )
        return None, report

    record = SkillRecord(
        skill_id=manifest.skill_id,
        name=manifest.name,
        version=manifest.version,
        description=manifest.description,
        kind=manifest.kind,
        status=SkillStatus.INSTALLED,
        trust=trust,
        manifest=manifest.to_dict(),
        location=location or "builtin",
    )

    loaded = instance
    if manifest.kind is SkillKind.PYTHON and loaded is None:
        loaded, error = _load_python(record)
        if loaded is None and trust.may_import_python:
            # Only a *trusted* skill failing to load is an install failure. An
            # untrusted one not loading is the intended outcome, not an error:
            # it installs as a package that cannot run until trust is granted.
            record.last_error = error
            report.issues.append(_issue("load_failed", error))
            audit.record(
                AuditEvent.SKILL_REJECTED,
                message=f"'{record.skill_id}' could not be loaded: {error}",
            )
            return None, report

    registry.register(record, instance=loaded)
    skill_store.save(record)
    execution_store.record_event(record.skill_id, "installed", f"v{record.version}")

    audit.record(
        AuditEvent.SKILL_INSTALLED,
        message=f"installed {record.skill_id} v{record.version}",
        detail={
            "trust": record.trust.value,
            "kind": record.kind.value,
            "permissions": [p.value for p in record.declared_permissions],
            "tools": record.declared_tools,
            "location": record.location,
        },
    )
    await bus.emit(
        Event.SKILL_INSTALLED,
        message=f"{record.name} installed",
        skill_id=record.skill_id,
        version=record.version,
        trust=record.trust.value,
    )
    return record, report


def _issue(code: str, message: str):  # noqa: ANN202
    from skills.manifest import Issue

    return Issue(code, message)


def _load_python(record: SkillRecord) -> tuple[Any, str]:
    """Import a Python skill's module. **The trust gate.**

    Refuses before touching `importlib`, because an import is the arbitrary code
    execution — there is no "load it and see" that is safer than not loading it.
    """
    if not record.trust.may_import_python:
        return None, (
            f"'{record.skill_id}' is {record.trust.value}; its Python is not imported. "
            "Mark it trusted explicitly if you have reviewed it."
        )

    entry_point = str(record.manifest.get("entry_point", "")).strip()
    if not entry_point:
        return None, "no entry_point"

    module_name, _, attribute = entry_point.rpartition(":")
    if not module_name or not attribute:
        return None, f"'{entry_point}' is not module:Attribute"

    try:
        if record.location and record.location != "builtin":
            directory = (skills_directory() / Path(record.location).name).resolve()
            # Confinement re-checked after resolution: a location of "../../.."
            # must not become an import from anywhere on disk.
            directory.relative_to(skills_directory().resolve())
            module_path = directory / f"{module_name}.py"
            if not module_path.is_file():
                return None, f"{module_name}.py not found in {directory.name}"
            spec = importlib.util.spec_from_file_location(
                f"nexus_skill_{record.skill_id}", module_path
            )
            if spec is None or spec.loader is None:
                return None, "the module could not be prepared for import"
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(module_name)

        target = getattr(module, attribute, None)
        if target is None:
            return None, f"'{attribute}' is not defined in {module_name}"

        from skills.base import Skill

        if not (isinstance(target, type) and issubclass(target, Skill)):
            return None, f"'{attribute}' is not a Skill subclass"
        return target(), ""

    except (ValueError, OSError) as exc:
        return None, f"could not load: {exc}"[:200]
    except Exception as exc:  # noqa: BLE001 - a skill's import-time crash is its own
        log.warning("skill %s failed to import: %s", record.skill_id, exc)
        return None, f"{type(exc).__name__} while importing: {exc}"[:200]


# ---------------------------------------------------------------------------
# Enable / disable (step 9)
# ---------------------------------------------------------------------------


async def enable(skill_id: str) -> tuple[bool, str]:
    """Enable a skill. Requires trust, validity and every declared permission."""
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    if record.trust is SkillTrust.BLOCKED:
        return False, "this skill is blocked"

    report = _validate(record.manifest, fresh=False, skill_id=record.skill_id)
    if not report.valid:
        return False, f"cannot enable an invalid skill: {report.summary()}"

    if record.kind is SkillKind.PYTHON and registry.instance(record.skill_id) is None:
        loaded, error = _load_python(record)
        if loaded is None:
            return False, error
        registry.register(record, instance=loaded)

    if record.ungranted_permissions:
        missing = ", ".join(p.value for p in record.ungranted_permissions)
        await bus.emit(
            Event.SKILL_PERMISSION_REQUIRED,
            message=f"{record.name} needs {missing}",
            skill_id=record.skill_id,
            permissions=missing.split(", "),
        )
        return False, f"needs permission: {missing}"

    record.status = SkillStatus.ENABLED
    record.updated_at = _now()
    skill_store.save(record)
    execution_store.record_event(record.skill_id, "enabled", f"v{record.version}")
    await bus.emit(
        Event.SKILL_ENABLED, message=f"{record.name} enabled", skill_id=record.skill_id
    )
    return True, "enabled"


async def disable(skill_id: str) -> tuple[bool, str]:
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    dependents = registry.dependents_of(record.skill_id)
    if dependents:
        return False, (
            f"{', '.join(dependents)} depend(s) on this skill; disable those first"
        )

    record.status = SkillStatus.DISABLED
    record.updated_at = _now()
    skill_store.save(record)
    execution_store.record_event(record.skill_id, "disabled")
    await bus.emit(
        Event.SKILL_DISABLED, message=f"{record.name} disabled", skill_id=record.skill_id
    )
    return True, "disabled"


async def set_trust(skill_id: str, trust: SkillTrust) -> tuple[bool, str]:
    """Change a skill's trust. The user's decision, and always audited.

    Lowering trust below TRUSTED unloads any Python body and disables the skill:
    withdrawing trust from something already running would otherwise change
    nothing until the next restart.
    """
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    previous = record.trust
    record.trust = trust
    record.updated_at = _now()

    audit.record(
        AuditEvent.SKILL_TRUST_CHANGED,
        message=f"{record.skill_id}: {previous.value} -> {trust.value}",
        detail={"skill_id": record.skill_id, "kind": record.kind.value},
    )

    if not trust.may_import_python:
        registry.register(record, instance=None)
        registry.unload(record.skill_id)
        if record.status is SkillStatus.ENABLED:
            record.status = SkillStatus.DISABLED
    elif record.kind is SkillKind.PYTHON:
        loaded, error = _load_python(record)
        if loaded is None:
            record.trust = previous
            return False, error
        registry.register(record, instance=loaded)

    skill_store.save(record)
    execution_store.record_event(record.skill_id, "trust_changed", trust.value)
    return True, f"trust is now {trust.value}"


# ---------------------------------------------------------------------------
# Permissions (step 6)
# ---------------------------------------------------------------------------


async def grant(
    skill_id: str, permission: Permission, *, scope: str = "", persistent: bool = True
) -> tuple[bool, str]:
    """Record a permission grant against a skill.

    A permission the manifest does not declare is refused rather than stored:
    granting something a skill never asked for is either a UI bug or an attempt
    to pre-authorise a future version, and neither should silently succeed.
    """
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    if permission not in record.declared_permissions:
        return False, f"'{record.skill_id}' does not ask for {permission.value}"

    record.granted = [g for g in record.granted if g.permission is not permission]
    record.granted.append(
        PermissionGrant(permission=permission, scope=scope, persistent=persistent)
    )
    record.updated_at = _now()
    skill_store.save(record)
    execution_store.record_event(
        record.skill_id, "permission_granted", f"{permission.value} scope={scope or '(none)'}"
    )
    return True, f"granted {permission.value}" + (f" scoped to {scope}" if scope else "")


async def revoke(skill_id: str, permission: Permission) -> tuple[bool, str]:
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    record.granted = [g for g in record.granted if g.permission is not permission]
    # A skill missing a permission it declares cannot run, so disable it rather
    # than leaving it enabled and failing at execution time.
    if record.status is SkillStatus.ENABLED and record.ungranted_permissions:
        record.status = SkillStatus.DISABLED
    record.updated_at = _now()
    skill_store.save(record)
    execution_store.record_event(record.skill_id, "permission_revoked", permission.value)
    return True, f"revoked {permission.value}"


# ---------------------------------------------------------------------------
# Update / rollback (step 10)
# ---------------------------------------------------------------------------


async def update(skill_id: str, raw_manifest: dict[str, Any]) -> tuple[bool, str]:
    """Install a new version, keeping the old one for rollback.

    New permissions are **not** inherited. An update that starts asking for
    something new arrives ungranted and disabled, which is the behaviour that
    makes per-permission granting worth anything.
    """
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    report = _validate(raw_manifest, fresh=False, skill_id=record.skill_id)
    if not report.valid or report.manifest is None:
        return False, f"the update is invalid: {report.summary()}"

    manifest = report.manifest
    if manifest.skill_id != record.skill_id:
        return False, (
            f"the update is for '{manifest.skill_id}', not '{record.skill_id}'"
        )

    from skills.manifest import parse_version

    old, new = parse_version(record.version), parse_version(manifest.version)
    if old is not None and new is not None and new <= old:
        return False, f"v{manifest.version} does not supersede the installed v{record.version}"

    # Back up the working version before touching anything.
    backup = record.to_dict()
    was_enabled = record.status is SkillStatus.ENABLED
    previous_instance = registry.instance(record.skill_id)

    record.history.append(backup)
    record.manifest = manifest.to_dict()
    record.version = manifest.version
    record.name = manifest.name
    record.description = manifest.description
    record.kind = manifest.kind
    record.status = SkillStatus.UPDATED
    record.updated_at = _now()
    record.last_error = ""

    # Grants for permissions the new version no longer declares are dropped;
    # ones it still declares are kept. Anything new stays ungranted.
    declared = set(record.declared_permissions)
    record.granted = [g for g in record.granted if g.permission in declared]

    loaded = previous_instance
    if manifest.kind is SkillKind.PYTHON:
        loaded, error = _load_python(record)
        if loaded is None:
            await rollback(record.skill_id, reason=f"the update failed to load: {error}")
            return False, f"update failed and was rolled back: {error}"

    registry.register(record, instance=loaded)
    skill_store.save(record)
    execution_store.record_event(record.skill_id, "updated", f"-> v{record.version}")
    await bus.emit(
        Event.SKILL_UPDATED,
        message=f"{record.name} updated to v{record.version}",
        skill_id=record.skill_id,
        version=record.version,
    )

    if was_enabled:
        ok, message = await enable(record.skill_id)
        if not ok:
            # The update is installed and valid but cannot run yet — usually a
            # new permission. Left disabled, and said so plainly.
            return True, f"updated to v{record.version}, but not re-enabled: {message}"

    return True, f"updated to v{record.version}"


async def rollback(skill_id: str, *, reason: str = "") -> tuple[bool, str]:
    """Restore the previous version from the record's own history."""
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"
    if not record.history:
        return False, "there is no previous version to roll back to"

    previous = SkillRecord.from_dict(record.history[-1])
    previous.history = record.history[:-1]
    previous.updated_at = _now()
    previous.last_error = reason[:300]
    # A rolled-back skill is left disabled. The version that was running failed;
    # restarting it automatically would hide that from the user.
    previous.status = SkillStatus.DISABLED

    loaded = None
    if previous.kind is SkillKind.PYTHON:
        loaded, error = _load_python(previous)
        if loaded is None:
            return False, f"the previous version could not be loaded either: {error}"

    registry.register(previous, instance=loaded)
    skill_store.save(previous)
    execution_store.record_event(
        previous.skill_id, "rolled_back", f"-> v{previous.version} ({reason})"
    )
    await bus.emit(
        Event.SKILL_ROLLED_BACK,
        message=f"{previous.name} rolled back to v{previous.version}",
        skill_id=previous.skill_id,
        version=previous.version,
        reason=reason,
    )
    return True, f"rolled back to v{previous.version}"


# ---------------------------------------------------------------------------
# Remove (step 9)
# ---------------------------------------------------------------------------


async def remove(skill_id: str) -> tuple[bool, str]:
    record = registry.get(skill_id)
    if record is None:
        return False, "no such skill"

    dependents = registry.dependents_of(record.skill_id)
    if dependents:
        return False, f"{', '.join(dependents)} depend(s) on this skill"

    registry.unregister(record.skill_id)
    skill_store.delete(record.skill_id)
    execution_store.record_event(record.skill_id, "removed", f"v{record.version}")
    await bus.emit(
        Event.SKILL_REMOVED, message=f"{record.name} removed", skill_id=record.skill_id
    )
    return True, "removed"
