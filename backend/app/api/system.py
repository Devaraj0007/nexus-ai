"""System status, health, applications and settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.graph import runtime
from ai.nvidia_client import get_ai
from app.config import settings
from automation.applications import KNOWN_APPS, resolve_application
from automation.browser import session as browser_session
from automation.processes import collect_system_stats, top_processes
from automation.registry import registry
from automation.screen import observer
from app.websocket.manager import manager
from memory.preferences import preferences

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": settings.automation_mode.value,
        "security_level": settings.security_level.value,
        "ai_configured": settings.ai_configured,
        "tools": len(registry),
        "websocket_clients": manager.count,
        "active_task": runtime.active_task_id,
        "capabilities": observer.capabilities,
    }


@router.get("/health/ai")
async def ai_health() -> dict[str, Any]:
    """Live probe of the NVIDIA endpoint. Never returns the key."""
    return await get_ai().health()


@router.get("/diagnostics")
async def diagnostics_endpoint(only: str = "") -> dict[str, Any]:
    """Run the real system diagnostic. Slow by design — it opens the devices and
    calls the endpoints rather than reporting what it assumes."""
    from app import diagnostics

    names = [s.strip() for s in only.split(",") if s.strip()] or None
    report = await diagnostics.run(names)
    return report.to_dict()


@router.get("/intelligence")
async def intelligence_status() -> dict[str, Any]:
    """The phase-11 intelligence layer: models, routing, profiles, dataset.

    Deliberately honest about being unbuilt: models report
    MODEL_NOT_AVAILABLE and the dataset says whether it is large enough to
    train on. Nothing here fabricates a capability.
    """
    from intelligence.contracts import registry as model_registry
    from intelligence.profiles import profiles
    from intelligence.routing import DataClass, router, usage
    from intelligence.telemetry import learning_log

    return {
        "models": model_registry.catalogue(),
        "models_available": model_registry.available(),
        "routing": {
            "local_available": router.local_available,
            "user_request": router.route(DataClass.USER_REQUEST).to_dict(),
            "screen": router.route(DataClass.SCREEN).to_dict(),
        },
        "provider_usage": usage.snapshot(),
        "applications": [p.to_dict() for p in profiles.all()],
        "learning": learning_log.stats(),
    }


@router.get("/errors")
async def error_catalog() -> dict[str, Any]:
    """The error taxonomy, so the UI can map a code to a recovery affordance."""
    from app.errors import catalog

    return {"errors": catalog()}


@router.get("/system")
async def system_status() -> dict[str, Any]:
    stats = collect_system_stats(include_gpu=True)
    window = await observer.active_window()
    return {
        "stats": stats,
        "active_window": window.to_dict(),
        "browser": await browser_session.status(),
        "ai": get_ai().status,
        "agent": {
            "active_task": runtime.active_task_id,
            "mode": settings.automation_mode.value,
            "security_level": settings.security_level.value,
        },
        "capabilities": observer.capabilities,
    }


@router.get("/system/processes")
async def processes(
    limit: int = Query(default=15, ge=1, le=50),
    sort_by: str = Query(default="memory", pattern="^(memory|cpu)$"),
) -> dict[str, Any]:
    return {"processes": top_processes(limit=limit, sort_by=sort_by)}


@router.get("/apps")
async def apps() -> dict[str, Any]:
    windows = await observer.list_windows()
    known = []
    for definition in KNOWN_APPS:
        resolved = resolve_application(definition.key)
        known.append(
            {
                "key": definition.key,
                "display": definition.display,
                "installed": resolved is not None,
                "aliases": list(definition.aliases),
            }
        )
    return {
        "known": known,
        "open_windows": [w.to_dict() for w in windows],
    }


@router.get("/screenshot/latest")
async def latest_screenshot() -> FileResponse:
    shots = sorted(
        settings.screenshot_dir.glob("shot-*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not shots:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No screenshot has been taken yet")
    return FileResponse(shots[0], media_type="image/jpeg")


@router.get("/screenshot/{name}")
async def screenshot_by_name(name: str) -> FileResponse:
    # Only ever serve from the screenshot directory, never an arbitrary path.
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid screenshot name")
    path: Path = settings.screenshot_dir / name
    if not path.is_file() or path.suffix.lower() != ".jpg":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Screenshot not found")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/settings")
async def get_settings_endpoint() -> dict[str, Any]:
    """Configuration plus preferences. Secrets are never included."""
    return {"config": settings.public_dict(), "preferences": preferences.all()}


class PreferenceUpdate(BaseModel):
    values: dict[str, Any]


@router.patch("/settings/preferences")
async def update_preferences(payload: PreferenceUpdate) -> dict[str, Any]:
    applied, errors = preferences.update(payload.values)
    if errors and not applied:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "; ".join(errors))
    return {"applied": applied, "errors": errors, "preferences": preferences.all()}


@router.get("/memory/conversation")
async def conversation_memory(request: str = "") -> dict[str, Any]:
    """Inspect cross-turn memory: the turns held and the context a request
    would receive. Exposes what the planner sees, for debugging references."""
    from memory.conversation import conversation, is_referential

    return {
        "turns": [t.to_dict() for t in conversation.turns()],
        "facts": conversation.latest_facts(),
        "referential": is_referential(request),
        "context_block": conversation.context_block(request),
    }


@router.delete("/memory/conversation")
async def clear_conversation_memory() -> dict[str, Any]:
    from memory.conversation import conversation

    conversation.clear()
    return {"cleared": True}


@router.get("/memory/knowledge")
async def knowledge() -> dict[str, Any]:
    """The RAG store: what is indexed and whether it is searchable."""
    from memory.semantic_memory import semantic_memory

    return {"stats": semantic_memory.stats(), "documents": semantic_memory.documents()}


class IngestRequest(BaseModel):
    text: str = Field(default="", max_length=200_000)
    path: str = Field(default="", max_length=1000)
    title: str = Field(default="", max_length=200)
    source: str = Field(default="", max_length=300)


@router.post("/memory/knowledge")
async def ingest_knowledge(payload: IngestRequest) -> dict[str, Any]:
    """Index a document. Content arriving here is the operator's own, so it is
    stored USER_APPROVED — never higher, and never as a runtime observation."""
    from memory.semantic_memory import semantic_memory
    from memory.trust import Origin, TrustLevel, WriteRejected

    if not payload.text.strip() and not payload.path.strip():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Provide either text or path")

    try:
        if payload.path.strip():
            return await semantic_memory.ingest_path(
                payload.path.strip(), trust=TrustLevel.USER_APPROVED, origin=Origin.USER
            )
        return await semantic_memory.ingest(
            payload.text,
            source=payload.source or payload.title or "operator input",
            title=payload.title,
            trust=TrustLevel.USER_APPROVED,
            origin=Origin.USER,
        )
    except WriteRejected as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except (PermissionError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.delete("/memory/knowledge/{doc_id}")
async def forget_knowledge(doc_id: str) -> dict[str, Any]:
    from memory.semantic_memory import semantic_memory

    removed = semantic_memory.forget(doc_id)
    if not removed:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such document")
    return {"doc_id": doc_id, "chunks_removed": removed}


@router.get("/memory/context")
async def planning_context(request: str = "") -> dict[str, Any]:
    """Exactly what the planner would receive for this request, and why.

    The point of exposing it is that retrieval failures are otherwise invisible:
    a plan is simply worse, with nothing to inspect.
    """
    from memory import retrieval

    if not request.strip():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "A request is required")
    result = await retrieval.build(request)
    return {
        **result.to_dict(),
        "knowledge_considered": retrieval.wants_knowledge(request),
    }
