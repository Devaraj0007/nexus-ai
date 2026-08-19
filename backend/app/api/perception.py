"""Perception endpoints (phase 16).

Read-only, with two exceptions that are marked as such: indexing a document
writes to the knowledge store, and clearing the conversational context deletes
what follow-up commands can refer back to.

Nothing here executes anything against the machine. Targeting returns *where*
something is and whether the evidence verifies it; acting on that remains the
kernel's path, through policy and permission.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/perception", tags=["perception"])


@router.get("/providers")
async def providers() -> dict[str, Any]:
    """Every perception provider, available or not, with the reason."""
    from perception.contracts import registry

    catalogue = registry.catalogue()
    return {
        "providers": catalogue,
        "available": [entry["name"] for entry in catalogue if entry["available"]],
        "count": len(catalogue),
    }


@router.get("/gpu")
async def gpu() -> dict[str, Any]:
    """Measured GPU, VRAM and inference latency. Nothing estimated."""
    from perception.gpu import report

    return await report()


class VRAMQuery(BaseModel):
    required_mb: int = Field(ge=1, le=1_000_000, description="Model weights, in MB")


@router.post("/gpu/vram")
async def vram(payload: VRAMQuery) -> dict[str, Any]:
    from perception.gpu import can_host

    return can_host(payload.required_mb).to_dict()


class ScreenQuery(BaseModel):
    include_ocr: bool | None = None
    include_vision: bool = False


@router.post("/screen")
async def screen(payload: ScreenQuery) -> dict[str, Any]:
    from perception.screen import understand

    state = await understand(
        include_ocr=payload.include_ocr, include_vision=payload.include_vision
    )
    return state.to_dict()


class OCRQuery(BaseModel):
    region: list[int] | None = Field(
        default=None, description="Optional [left, top, right, bottom] in screen coordinates"
    )


@router.post("/ocr")
async def ocr(payload: OCRQuery) -> dict[str, Any]:
    from perception.ocr import read_screen

    region = (
        (int(payload.region[0]), int(payload.region[1]),
         int(payload.region[2]), int(payload.region[3]))
        if payload.region and len(payload.region) == 4
        else None
    )
    result = await read_screen(region)
    return result.to_dict()


class TargetQuery(BaseModel):
    query: str = Field(min_length=1, max_length=200)


@router.post("/target")
async def target(payload: TargetQuery) -> dict[str, Any]:
    """Resolve a described target. An ambiguous answer is still a 200 — the
    caller needs the candidates in order to ask the user which one."""
    from perception.fusion import fuse_target

    fused = await fuse_target(payload.query)
    return fused.to_dict()


class DocumentQuery(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    question: str = Field(default="", max_length=300)


@router.post("/document")
async def document(payload: DocumentQuery) -> dict[str, Any]:
    from perception.documents import answer_about, read_document

    result = (
        await answer_about(payload.path, payload.question)
        if payload.question
        else await read_document(payload.path)
    )
    if not result.available:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, result.reason)
    return result.to_dict()


class IndexQuery(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    title: str = Field(default="", max_length=200)


@router.post("/document/index")
async def index(payload: IndexQuery) -> dict[str, Any]:
    """Index a document as EXTERNAL, untrusted knowledge."""
    from perception.documents import ingest_document

    outcome = await ingest_document(payload.path, title=payload.title)
    if not outcome.get("indexed"):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, str(outcome.get("reason", "nothing was indexed"))
        )
    return outcome


@router.get("/context")
async def voice_context() -> dict[str, Any]:
    """What a spoken follow-up can currently refer back to."""
    from perception.voice_context import context

    return {"turns": context.turns()}


@router.delete("/context")
async def clear_voice_context() -> dict[str, Any]:
    from perception.voice_context import context

    context.clear()
    return {"cleared": True, "turns": []}


class ResolveQuery(BaseModel):
    command: str = Field(min_length=1, max_length=400)


@router.post("/context/resolve")
async def resolve_command(payload: ResolveQuery) -> dict[str, Any]:
    """Show what a follow-up would resolve to, without running it."""
    from perception.voice_context import context

    return context.resolve(payload.command).to_dict()
