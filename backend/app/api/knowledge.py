"""Knowledge and personal-context endpoints (phase 18).

The operator's control surface over what Nexus remembers: see it, change it,
disable it, delete it, export it. Every one of those verbs has an endpoint,
because a memory system that can only be added to is not one the person it is
about can control.

Writes here are the operator's. There is no endpoint that lets a model store a
belief about the person using Nexus.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


# ---------------------------------------------------------------------------
# what is stored
# ---------------------------------------------------------------------------


@router.get("/status")
async def knowledge_status() -> dict[str, Any]:
    from knowledge.manager import manager

    return manager.status()


@router.get("/everything")
async def everything() -> dict[str, Any]:
    """Everything Nexus has stored about this operator and their machine."""
    from knowledge.manager import manager

    return manager.everything_known()


@router.get("/export")
async def export() -> dict[str, Any]:
    from knowledge.manager import manager

    return manager.export()


@router.get("/records")
async def records(
    type: str = "", scope: str = "", scope_ref: str = ""
) -> dict[str, Any]:
    from knowledge.models import MemoryScope, MemoryType
    from knowledge.store import store

    def _enum(enum_cls, value):
        if not value:
            return None
        try:
            return enum_cls(value)
        except ValueError:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, f"'{value}' is not a valid {enum_cls.__name__}"
            ) from None

    found = store.records(
        type=_enum(MemoryType, type),
        scope=_enum(MemoryScope, scope),
        scope_ref=scope_ref,
        include_expired=True,
    )
    return {"count": len(found), "records": [r.to_dict() for r in found]}


class EditRequest(BaseModel):
    value: Any = None
    note: str | None = None
    enabled: bool | None = None
    permission: str | None = None
    retention: str | None = None


@router.patch("/records/{record_id}")
async def edit(record_id: str, payload: EditRequest) -> dict[str, Any]:
    from knowledge.models import MemoryRejected
    from knowledge.store import store

    changes = {k: v for k, v in payload.model_dump().items() if v is not None}
    if not changes:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "nothing to change")
    try:
        record = store.edit(record_id, **changes)
    except (MemoryRejected, ValueError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no record '{record_id}'")
    return record.to_dict()


@router.delete("/records/{record_id}")
async def delete_record(record_id: str) -> dict[str, Any]:
    from knowledge.manager import manager

    if not manager.forget(record_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no record '{record_id}'")
    return {"deleted": record_id}


@router.delete("/records")
async def delete_everything() -> dict[str, Any]:
    """Forget all of it. Irreversible, and says exactly what it did not touch."""
    from knowledge.manager import manager

    return manager.forget_everything()


# ---------------------------------------------------------------------------
# personal context
# ---------------------------------------------------------------------------


@router.get("/personal")
async def personal_context() -> dict[str, Any]:
    from knowledge.personal import personal

    return personal.snapshot()


class PreferredApplicationRequest(BaseModel):
    role: str = Field(min_length=1, max_length=40)
    application: str = Field(min_length=1, max_length=120)
    note: str = Field(default="", max_length=200)


@router.post("/personal/applications")
async def set_preferred_application(payload: PreferredApplicationRequest) -> dict[str, Any]:
    from knowledge.models import MemoryRejected
    from knowledge.personal import personal

    try:
        record = personal.set_preferred_application(
            payload.role, payload.application, note=payload.note
        )
    except (ValueError, MemoryRejected) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    return record.to_dict()


@router.get("/personal/suggestions")
async def suggestions() -> dict[str, Any]:
    """What the telemetry suggests. Suggestions only — nothing is stored."""
    from knowledge.personal import personal

    return {
        "applications": personal.suggest_preferred_applications(),
        "note": "suggestions are never stored without the operator accepting them",
    }


class FolderRequest(BaseModel):
    path: str = Field(min_length=1, max_length=400)
    note: str = Field(default="", max_length=200)


@router.post("/personal/folders")
async def approve_folder(payload: FolderRequest) -> dict[str, Any]:
    from knowledge.models import MemoryRejected
    from knowledge.personal import personal

    try:
        record = personal.approve_folder(payload.path, note=payload.note)
    except (ValueError, MemoryRejected) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    return record.to_dict()


class PreferenceRequest(BaseModel):
    key: str = Field(min_length=1, max_length=60)
    value: Any


@router.post("/personal/preferences")
async def set_preference(payload: PreferenceRequest) -> dict[str, Any]:
    from knowledge.models import MemoryRejected
    from knowledge.personal import personal

    try:
        record = personal.set_automation_preference(payload.key, payload.value)
    except (ValueError, MemoryRejected) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    return record.to_dict()


class ProjectRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=48)
    name: str = Field(default="", max_length=120)
    root: str = Field(default="", max_length=400)
    applications: list[str] = Field(default_factory=list)
    notes: str = Field(default="", max_length=500)


@router.post("/projects")
async def set_project(payload: ProjectRequest) -> dict[str, Any]:
    from knowledge.models import MemoryRejected
    from knowledge.personal import Project, personal

    try:
        record = personal.set_project(Project(**payload.model_dump()))
    except (ValueError, MemoryRejected) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    return record.to_dict()


@router.get("/projects")
async def projects() -> dict[str, Any]:
    from knowledge.personal import personal

    return {"projects": [p.to_dict() for p in personal.projects()]}


# ---------------------------------------------------------------------------
# applications
# ---------------------------------------------------------------------------


@router.get("/applications")
async def applications() -> dict[str, Any]:
    from knowledge.applications import catalogue

    return {"applications": catalogue()}


@router.get("/applications/{application}")
async def application(application: str) -> dict[str, Any]:
    from knowledge.applications import intelligence

    return intelligence(application, check_installed=True).to_dict()


@router.delete("/applications/{application}")
async def forget_application(application: str) -> dict[str, Any]:
    from knowledge.applications import forget

    return {"application": application, "removed": forget(application)}


# ---------------------------------------------------------------------------
# environments
# ---------------------------------------------------------------------------


class EnvironmentRequest(BaseModel):
    environment_id: str = Field(min_length=1, max_length=32)
    name: str = Field(default="", max_length=80)
    applications: list[str] = Field(default_factory=list)
    project_id: str = Field(default="", max_length=48)
    note: str = Field(default="", max_length=300)


@router.get("/environments")
async def environments() -> dict[str, Any]:
    from knowledge.environments import all_environments

    return {"environments": [e.to_dict() for e in all_environments()]}


@router.post("/environments")
async def define_environment(payload: EnvironmentRequest) -> dict[str, Any]:
    from knowledge.environments import Environment, define
    from knowledge.models import MemoryRejected

    try:
        record = define(Environment(**payload.model_dump()))
    except (ValueError, MemoryRejected) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    return record.to_dict()


@router.delete("/environments/{environment_id}")
async def delete_environment(environment_id: str) -> dict[str, Any]:
    from knowledge.environments import delete

    if not delete(environment_id):
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"no environment '{environment_id}'"
        )
    return {"deleted": environment_id}


@router.post("/environments/{environment_id}/start")
async def start_environment(environment_id: str) -> dict[str, Any]:
    """Open an environment. Every application goes through the kernel."""
    from knowledge.environments import start

    outcome = await start(environment_id)
    if not outcome.get("started") and not outcome.get("partial"):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, str(outcome.get("reason", "could not start"))
        )
    return outcome


# ---------------------------------------------------------------------------
# retrieval
# ---------------------------------------------------------------------------


class ContextRequest(BaseModel):
    request: str = Field(min_length=1, max_length=300)
    application: str = Field(default="", max_length=120)
    include_knowledge: bool = True


@router.post("/context")
async def context(payload: ContextRequest) -> dict[str, Any]:
    """Show exactly what would be retrieved for a request, without planning."""
    from knowledge.retrieval import build

    result = await build(
        payload.request,
        application=payload.application,
        include_knowledge=payload.include_knowledge,
    )
    return result.to_dict()
