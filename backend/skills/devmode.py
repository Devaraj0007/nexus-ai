"""Local skill development (phase 13, step 18).

    my-skill/
      manifest.json
      skill.py
      README.md
      tests/

Four operations: `validate`, `test`, `reload`, `inspect`.

The rule that shapes all of them: **a development skill does not become a
trusted production skill by being developed.** `validate` and `inspect` read the
manifest and the directory and never import anything, so they work on a package
you have not read yet. `reload` and `test` need the code, so they refuse unless
the skill's trust is already TRUSTED — set deliberately by the user, never as a
side effect of putting a folder in the skills directory.

That means the first thing a developer does with their own skill is trust it
explicitly. That is one extra step, and it is the step where someone reviews
what they are about to run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from skills.lifecycle import MANIFEST_NAME, _load_python, skills_directory
from skills.manifest import validate_manifest
from skills.models import SkillError, SkillRecord, SkillStatus, SkillTrust
from skills.registry import registry

log = logging.getLogger("nexus.skills.devmode")

EXPECTED_LAYOUT = (MANIFEST_NAME, "skill.py", "README.md", "tests")


def _package_dir(name: str) -> Path | None:
    """Resolve a package directory inside the skills root, or None.

    Confinement is re-checked after resolution, so a name of `../../backend`
    cannot be inspected, reloaded or tested.
    """
    root = skills_directory().resolve()
    try:
        target = (root / Path(name).name).resolve()
        target.relative_to(root)
    except (OSError, ValueError):
        return None
    return target if target.is_dir() else None


def read_manifest(directory: Path) -> tuple[dict[str, Any], str]:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        return {}, f"no {MANIFEST_NAME} in {directory.name}"
    try:
        if path.stat().st_size > 256_000:
            return {}, "the manifest is implausibly large"
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"unreadable manifest: {exc}"
    return (raw, "") if isinstance(raw, dict) else ({}, "the manifest is not an object")


def inspect(name: str) -> dict[str, Any]:
    """Describe a development package. Imports nothing."""
    directory = _package_dir(name)
    if directory is None:
        return {"found": False, "detail": f"no package '{name}' in the skills directory"}

    raw, error = read_manifest(directory)
    files = sorted(p.name for p in directory.iterdir())[:100]
    readme = ""
    readme_path = directory / "README.md"
    if readme_path.is_file():
        try:
            readme = readme_path.read_text(encoding="utf-8")[:2000]
        except OSError:
            readme = ""

    record = registry.get(str(raw.get("name", "")).strip().lower()) if raw else None

    return {
        "found": True,
        "package": directory.name,
        "files": files,
        "missing_from_layout": [f for f in EXPECTED_LAYOUT if f not in files],
        "manifest": raw,
        "manifest_error": error,
        "readme": readme,
        "installed": record is not None,
        "status": record.status.value if record else "",
        "trust": record.trust.value if record else "",
        # Said plainly so a developer knows why `reload` may refuse.
        "code_loadable": bool(record and record.trust.may_import_python),
    }


def validate(name: str) -> dict[str, Any]:
    """Validate a development package's manifest. Imports nothing."""
    directory = _package_dir(name)
    if directory is None:
        return {"valid": False, "summary": f"no package '{name}' in the skills directory"}

    raw, error = read_manifest(directory)
    if error:
        return {"valid": False, "summary": error, "errors": [], "warnings": []}

    from app import version

    report = validate_manifest(
        raw,
        nexus_version=version.VERSION,
        known_skills=registry.versions(),
        enabled_skills=registry.enabled_ids(),
    )
    payload = report.to_dict()

    layout_gaps = [f for f in EXPECTED_LAYOUT if not (directory / f).exists()]
    if layout_gaps:
        payload["warnings"] = payload.get("warnings", []) + [
            {
                "code": "layout",
                "message": f"the package has no {', '.join(layout_gaps)}",
                "severity": "warning",
            }
        ]
    return payload


async def reload(name: str) -> tuple[bool, str]:
    """Re-read the manifest and re-import the code of a development skill.

    Refuses unless the skill is already installed and TRUSTED. Reloading is an
    import, and an import of code you have not chosen to trust is the thing this
    whole design refuses to do quietly.
    """
    directory = _package_dir(name)
    if directory is None:
        return False, f"no package '{name}' in the skills directory"

    raw, error = read_manifest(directory)
    if error:
        return False, error

    skill_id = str(raw.get("name", "")).strip().lower()
    record = registry.get(skill_id)
    if record is None:
        return False, (
            f"'{skill_id}' is not installed. Install it first — reload only refreshes "
            "a skill you have already reviewed."
        )

    if record.trust is not SkillTrust.TRUSTED:
        return False, (
            f"'{skill_id}' is {record.trust.value}; reloading would import its code. "
            "Mark it trusted first if you have reviewed it."
        )

    from app import version

    report = validate_manifest(
        raw,
        nexus_version=version.VERSION,
        known_skills=registry.versions(),
        enabled_skills=registry.enabled_ids(),
        existing_ids=set(),
    )
    if not report.valid or report.manifest is None:
        return False, f"the manifest is invalid: {report.summary()}"

    was_enabled = record.status is SkillStatus.ENABLED
    updated = SkillRecord.from_dict(record.to_dict())
    updated.manifest = report.manifest.to_dict()
    updated.version = report.manifest.version
    updated.name = report.manifest.name
    updated.description = report.manifest.description
    updated.kind = report.manifest.kind

    instance = None
    if updated.kind.value == "python":
        instance, load_error = _load_python(updated)
        if instance is None:
            return False, f"the code did not load: {load_error}"

    # A reload may have introduced a new permission; drop grants it no longer
    # declares and let `enable` re-check the rest.
    declared = set(updated.declared_permissions)
    updated.granted = [g for g in updated.granted if g.permission in declared]
    updated.status = SkillStatus.INSTALLED

    registry.register(updated, instance=instance)

    from skills.store import skills as skill_store

    skill_store.save(updated)

    if was_enabled:
        from skills.lifecycle import enable

        ok, message = await enable(updated.skill_id)
        if not ok:
            return True, f"reloaded v{updated.version}, but not re-enabled: {message}"

    return True, f"reloaded v{updated.version}"


async def test(name: str, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a development skill once, without enabling it permanently.

    Still requires trust and still requires its permissions — a test run reaches
    the real machine through the real executor, so exempting it from the gates
    would make "test" the way around them.
    """
    directory = _package_dir(name)
    if directory is None:
        return {
            "ran": False,
            "error_code": SkillError.SKILL_NOT_FOUND.value,
            "detail": f"no package '{name}' in the skills directory",
        }

    raw, error = read_manifest(directory)
    if error:
        return {"ran": False, "error_code": SkillError.SKILL_INVALID.value, "detail": error}

    skill_id = str(raw.get("name", "")).strip().lower()
    record = registry.get(skill_id)
    if record is None:
        return {
            "ran": False,
            "error_code": SkillError.SKILL_NOT_FOUND.value,
            "detail": f"'{skill_id}' is not installed",
        }
    if record.trust is not SkillTrust.TRUSTED:
        return {
            "ran": False,
            "error_code": SkillError.TRUST_REFUSED.value,
            "detail": f"'{skill_id}' is {record.trust.value}; its code is not run",
        }

    from skills.lifecycle import disable, enable
    from skills.runner import run_skill

    restore_to = record.status
    if record.status is not SkillStatus.ENABLED:
        ok, message = await enable(skill_id)
        if not ok:
            return {
                "ran": False,
                "error_code": SkillError.PERMISSION_DENIED.value,
                "detail": message,
            }

    try:
        result = await run_skill(skill_id, inputs or {}, parent_id="devmode")
    finally:
        # A test must not leave a skill enabled that was not.
        if restore_to is not SkillStatus.ENABLED:
            await disable(skill_id)

    return {"ran": True, "result": result.to_dict()}


def list_packages() -> list[dict[str, Any]]:
    """Every development package on disk, installed or not."""
    root = skills_directory()
    out: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()) if root.is_dir() else []:
        if not entry.is_dir():
            continue
        raw, error = read_manifest(entry)
        skill_id = str(raw.get("name", "")).strip().lower()
        record = registry.get(skill_id) if skill_id else None
        out.append(
            {
                "package": entry.name,
                "skill_id": skill_id,
                "version": str(raw.get("version", "")),
                "manifest_error": error,
                "installed": record is not None,
                "status": record.status.value if record else "",
                "trust": record.trust.value if record else "",
            }
        )
    return out
