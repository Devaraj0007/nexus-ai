"""Skills API (phase 13, step 20).

Every endpoint the spec lists. All of them go through `skills.lifecycle` and
`skills.runner` rather than touching the registry directly, so the validation,
trust and permission gates cannot be bypassed by calling the layer underneath.

Authorisation follows the existing Nexus architecture, as instructed: Nexus
binds to localhost with no user accounts, and the real controls — the policy
engine, the permission broker, the audit log — sit *below* this router and see
skill traffic identically to any other. A second authorisation layer here that
could disagree with those would be a way around them.

What this router does enforce, because it is specific to skills:

* **Trust is never set implicitly.** `POST /trust` is its own endpoint, audited,
  and it is the only way a skill's code becomes importable.
* **Installing never enables.** A freshly installed skill is INSTALLED; running
  it takes a separate grant and a separate enable.
* **Execution goes through `run_skill`,** which re-checks everything. The API
  cannot hand a skill a permission it was not granted — `once_grants` is
  validated against the skill's declared permissions before it is honoured.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from skills import devmode, discovery, lifecycle
from skills.manifest import validate_manifest
from skills.models import (
    Permission,
    PermissionGrant,
    SkillRecord,
    SkillTrust,
)
from skills.registry import registry
from skills.runner import run_skill
from skills.store import executions as execution_store

router = APIRouter(prefix="/api/skills", tags=["skills"])


def _load(skill_id: str) -> SkillRecord:
    record = registry.get(skill_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown skill '{skill_id}'")
    return record


def _permission(raw: str) -> Permission:
    try:
        return Permission(raw)
    except ValueError:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"'{raw}' is not a Nexus permission"
        ) from None


def _nexus_version() -> str:
    from app import version

    return version.VERSION


# ---------------------------------------------------------------------------
# Listing and inspection
# ---------------------------------------------------------------------------


@router.get("")
async def list_skills(enabled_only: bool = False) -> dict[str, Any]:
    from skills.manager import manager

    records = registry.enabled() if enabled_only else registry.list()
    return {
        "skills": [r.to_dict() for r in records],
        "count": len(records),
        "status": manager.status(),
    }


@router.get("/capabilities")
async def get_capabilities() -> dict[str, Any]:
    """What a planner may choose from (step 5)."""
    return discovery.catalogue()


@router.get("/search")
async def search_skills(q: str = Query(default=""), enabled_only: bool = False) -> dict[str, Any]:
    matches = registry.search(q, enabled_only=enabled_only)
    return {"query": q, "skills": [r.to_dict() for r in matches], "count": len(matches)}


@router.get("/executions")
async def list_executions(
    limit: int = Query(default=50, ge=1, le=500), skill_id: str = ""
) -> dict[str, Any]:
    rows = execution_store.history(limit=limit, skill_id=skill_id)
    return {"executions": rows, "count": len(rows)}


@router.get("/events")
async def list_events(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    return {"events": execution_store.events(limit=limit)}


# ---------------------------------------------------------------------------
# Developer mode (step 18)
# ---------------------------------------------------------------------------


@router.get("/dev/packages")
async def dev_packages() -> dict[str, Any]:
    return {"packages": devmode.list_packages(), "directory": str(lifecycle.skills_directory())}


@router.get("/dev/{name}/inspect")
async def dev_inspect(name: str) -> dict[str, Any]:
    result = devmode.inspect(name)
    if not result.get("found"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, result.get("detail", "not found"))
    return result


@router.post("/dev/{name}/validate")
async def dev_validate(name: str) -> dict[str, Any]:
    return devmode.validate(name)


@router.post("/dev/{name}/reload")
async def dev_reload(name: str) -> dict[str, Any]:
    ok, message = await devmode.reload(name)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"package": name, "reloaded": True, "message": message}


class DevTestBody(BaseModel):
    inputs: dict[str, Any] = Field(default_factory=dict)


@router.post("/dev/{name}/test")
async def dev_test(name: str, body: DevTestBody | None = None) -> dict[str, Any]:
    result = await devmode.test(name, body.inputs if body else {})
    if not result.get("ran"):
        raise HTTPException(status.HTTP_409_CONFLICT, detail=result)
    return result


# ---------------------------------------------------------------------------
# Install / validate
# ---------------------------------------------------------------------------


class ManifestBody(BaseModel):
    manifest: dict[str, Any] = Field(description="The skill manifest")
    trust: str = Field(
        default="unknown",
        description="Initial trust. Anything but 'trusted' leaves Python unimported.",
    )
    location: str = ""


@router.post("/validate")
async def validate_skill(body: ManifestBody) -> dict[str, Any]:
    """Validate a manifest without installing it. Imports nothing."""
    report = validate_manifest(
        body.manifest,
        nexus_version=_nexus_version(),
        known_skills=registry.versions(),
        enabled_skills=registry.enabled_ids(),
        existing_ids=set(registry.versions()),
    )
    return report.to_dict()


@router.post("/install")
async def install_skill(body: ManifestBody) -> dict[str, Any]:
    """Install a skill. It arrives INSTALLED, never ENABLED."""
    try:
        trust = SkillTrust(body.trust)
    except ValueError:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"'{body.trust}' is not a trust level"
        ) from None

    record, report = await lifecycle.install(
        body.manifest, location=body.location, trust=trust
    )
    if record is None:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, detail=report.to_dict()
        )
    return {"skill": record.to_dict(), "validation": report.to_dict()}


@router.get("/{skill_id}")
async def get_skill(skill_id: str) -> dict[str, Any]:
    record = _load(skill_id)
    report = validate_manifest(
        record.manifest,
        nexus_version=_nexus_version(),
        known_skills=registry.versions(),
        enabled_skills=registry.enabled_ids(),
    )
    return {
        **record.to_dict(),
        "validation": report.to_dict(),
        "history": [
            {"version": h.get("version"), "updated_at": h.get("updated_at")}
            for h in record.history[-10:]
        ],
        "executions": execution_store.history(limit=20, skill_id=record.skill_id),
    }


# ---------------------------------------------------------------------------
# Trust and permissions (steps 6, 7)
# ---------------------------------------------------------------------------


class TrustBody(BaseModel):
    trust: str = Field(description="trusted | untrusted | unknown | blocked")


@router.post("/{skill_id}/trust")
async def set_trust(skill_id: str, body: TrustBody) -> dict[str, Any]:
    """Change a skill's trust. The only way its Python becomes importable."""
    _load(skill_id)
    try:
        trust = SkillTrust(body.trust)
    except ValueError:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"'{body.trust}' is not a trust level"
        ) from None

    ok, message = await lifecycle.set_trust(skill_id, trust)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"skill_id": skill_id, "trust": trust.value, "message": message}


class GrantBody(BaseModel):
    permission: str
    scope: str = ""
    persistent: bool = Field(
        default=True, description="False for ALLOW ONCE — held for one run, never stored"
    )


@router.post("/{skill_id}/permissions")
async def grant_permission(skill_id: str, body: GrantBody) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.grant(
        skill_id, _permission(body.permission), scope=body.scope, persistent=body.persistent
    )
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    record = _load(skill_id)
    return {
        "skill_id": skill_id,
        "message": message,
        "granted": [g.to_dict() for g in record.granted],
        "outstanding": [p.value for p in record.ungranted_permissions],
    }


@router.delete("/{skill_id}/permissions/{permission}")
async def revoke_permission(skill_id: str, permission: str) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.revoke(skill_id, _permission(permission))
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    record = _load(skill_id)
    return {"skill_id": skill_id, "message": message, "status": record.status.value}


# ---------------------------------------------------------------------------
# Lifecycle (steps 9, 10)
# ---------------------------------------------------------------------------


@router.post("/{skill_id}/enable")
async def enable_skill(skill_id: str) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.enable(skill_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"skill_id": skill_id, "enabled": True, "message": message}


@router.post("/{skill_id}/disable")
async def disable_skill(skill_id: str) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.disable(skill_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"skill_id": skill_id, "enabled": False, "message": message}


@router.post("/{skill_id}/update")
async def update_skill(skill_id: str, body: ManifestBody) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.update(skill_id, body.manifest)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"skill_id": skill_id, "updated": True, "message": message,
            "skill": _load(skill_id).to_dict()}


@router.post("/{skill_id}/rollback")
async def rollback_skill(skill_id: str) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.rollback(skill_id, reason="requested by the operator")
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"skill_id": skill_id, "rolled_back": True, "message": message,
            "skill": _load(skill_id).to_dict()}


@router.delete("/{skill_id}")
async def remove_skill(skill_id: str) -> dict[str, Any]:
    _load(skill_id)
    ok, message = await lifecycle.remove(skill_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"skill_id": skill_id, "removed": True}


# ---------------------------------------------------------------------------
# Execution (steps 12, 15, 17)
# ---------------------------------------------------------------------------


class ExecuteBody(BaseModel):
    inputs: dict[str, Any] = Field(default_factory=dict)
    #: ALLOW ONCE grants for this run only. Validated against the manifest.
    once_permissions: list[GrantBody] = Field(default_factory=list)


@router.post("/{skill_id}/execute")
async def execute_skill(skill_id: str, body: ExecuteBody | None = None) -> dict[str, Any]:
    record = _load(skill_id)
    payload = body or ExecuteBody()

    once: list[PermissionGrant] = []
    for entry in payload.once_permissions:
        permission = _permission(entry.permission)
        # A one-off grant cannot exceed what the skill declared, or the API
        # would be a way to hand a skill something it never asked for.
        if permission not in record.declared_permissions:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"'{skill_id}' does not ask for {permission.value}",
            )
        once.append(
            PermissionGrant(permission=permission, scope=entry.scope, persistent=False)
        )

    result = await run_skill(skill_id, payload.inputs, once_grants=once)
    return result.to_dict()


class SelectBody(BaseModel):
    request: str = Field(min_length=1, max_length=2000)
    allow_ai: bool = True


@router.post("/select")
async def select_for_request(body: SelectBody) -> dict[str, Any]:
    """Choose a skill for a request. Resolves against the registry (step 15)."""
    selection = await discovery.choose(body.request, allow_ai=body.allow_ai)
    return selection.to_dict()


class ChainStepBody(BaseModel):
    skill_id: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    from_previous: dict[str, str] = Field(default_factory=dict)


class ComposeBody(BaseModel):
    steps: list[ChainStepBody] = Field(min_length=1)


@router.post("/compose")
async def compose_skills(body: ComposeBody) -> dict[str, Any]:
    """Run skills in sequence, passing structured output forward (step 17)."""
    chain = await discovery.compose(
        [
            discovery.ChainStep(
                skill_id=s.skill_id, inputs=s.inputs, from_previous=s.from_previous
            )
            for s in body.steps
        ]
    )
    return chain.to_dict()
