"""Perception tools (phase 16).

Registered like every other tool, which is the point: perception reaches the
planner through the same registry, the same risk floors and the same policy
gate as anything else. There is no perception side-channel into execution.

None of these act. They observe, read and resolve. The one that comes closest —
`locate_target` — returns *where* something is and whether the evidence
verifies it, and deliberately refuses to answer when two candidates match
equally well. Clicking remains `mouse_click`'s job, which re-checks the
foreground window at the moment it acts.

Everything returned carries `untrusted: True`. Screen text, document text and a
vision model's description of an image are all content, and the agent fences
them before a model sees them.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from automation.registry import ToolResult, registry, timed
from security.risk_classifier import RiskLevel


class UnderstandScreenParams(BaseModel):
    include_ocr: bool | None = Field(
        default=None,
        description="Force OCR on or off; omit to decide from how thin the tree is",
    )
    include_vision: bool = Field(
        default=False, description="Also propose regions from the pixels"
    )


@registry.register(
    "understand_screen",
    description=(
        "Full screen understanding: windows, buttons, text, inputs, menus, "
        "dialogs, tabs, icons, tables and application regions"
    ),
    params_model=UnderstandScreenParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='understand_screen({})',
)
async def _understand_screen(params: UnderstandScreenParams) -> ToolResult:
    async def run() -> ToolResult:
        from perception.screen import understand

        state = await understand(
            include_ocr=params.include_ocr, include_vision=params.include_vision
        )
        return ToolResult(
            success=True,
            message=state.summary(),
            data=state.to_dict(),
            evidence=state.screenshot or None,
        )

    return await timed(run)


class LocateTargetParams(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=200,
        description="What to find, e.g. 'the blue Login button'",
    )


@registry.register(
    "locate_target",
    description=(
        "Resolve a described on-screen target using text, appearance, bounds "
        "and the accessibility tree; refuses when the evidence is ambiguous"
    ),
    params_model=LocateTargetParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='locate_target({"query": "the blue Login button"})',
)
async def _locate_target(params: LocateTargetParams) -> ToolResult:
    async def run() -> ToolResult:
        from perception.fusion import fuse_target

        fused = await fuse_target(params.query)
        payload: dict[str, Any] = fused.to_dict()

        if fused.actionable and fused.target is not None:
            return ToolResult(
                success=True,
                message=(
                    f"Found {fused.target.kind.value} '{fused.target.text}' at "
                    f"{fused.target.center} — {fused.reason}"
                ),
                data=payload,
            )

        # An unresolved target is a refusal, not an empty success. The caller
        # must not be able to read "no target" as "any target".
        return ToolResult(
            success=False,
            error=fused.reason or fused.resolution.reason or "the target could not be resolved",
            message=fused.reason or fused.resolution.reason,
            data=payload,
        )

    return await timed(run)


class ReadDocumentParams(BaseModel):
    path: str = Field(min_length=1, max_length=500, description="Document or image to read")


@registry.register(
    "read_document",
    description="Extract text from a document, PDF, scan or image (untrusted data)",
    params_model=ReadDocumentParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='read_document({"path": "D:\\\\nexus\\\\data\\\\sandbox\\\\notes.pdf"})',
)
async def _read_document(params: ReadDocumentParams) -> ToolResult:
    async def run() -> ToolResult:
        from perception.documents import read_document

        result = await read_document(params.path)
        if not result.available:
            return ToolResult.fail(result.reason, **result.to_dict())
        content = result.content
        return ToolResult(
            success=True,
            message=(
                f"Read {content.get('characters', 0)} characters from "
                f"{content.get('pages', 0)} page(s) via {content.get('method', 'unknown')}"
            ),
            data=result.to_dict(),
        )

    return await timed(run)


class AskDocumentParams(BaseModel):
    path: str = Field(min_length=1, max_length=500, description="Document to consult")
    question: str = Field(min_length=1, max_length=300, description="What to look for")


@registry.register(
    "ask_document",
    description="Find the passages of a document that answer a question (untrusted data)",
    params_model=AskDocumentParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='ask_document({"path": "report.pdf", "question": "what is the total"})',
)
async def _ask_document(params: AskDocumentParams) -> ToolResult:
    async def run() -> ToolResult:
        from perception.documents import answer_about

        result = await answer_about(params.path, params.question)
        if not result.available:
            return ToolResult.fail(result.reason, **result.to_dict())
        found = bool(result.content.get("found"))
        return ToolResult(
            success=True,
            message=(
                f"{len(result.content.get('passages', []))} passage(s) mention this"
                if found
                else "no passage in this document mentions the question"
            ),
            data=result.to_dict(),
        )

    return await timed(run)


class IndexDocumentParams(BaseModel):
    path: str = Field(min_length=1, max_length=500, description="Document to index")
    title: str = Field(default="", max_length=200, description="Optional title")


@registry.register(
    "index_document",
    description="Read a document and add it to the Nexus knowledge store as external content",
    params_model=IndexDocumentParams,
    #: Writes to durable memory, so it is not SAFE — it creates state the user
    #: would have to go and delete.
    permission_level=RiskLevel.MODERATE,
    category="observation",
    example='index_document({"path": "D:\\\\nexus\\\\data\\\\sandbox\\\\notes.md"})',
)
async def _index_document(params: IndexDocumentParams) -> ToolResult:
    async def run() -> ToolResult:
        from perception.documents import ingest_document

        outcome = await ingest_document(params.path, title=params.title)
        if not outcome.get("indexed"):
            return ToolResult.fail(str(outcome.get("reason", "nothing was indexed")), **outcome)
        return ToolResult(
            success=True,
            message=(
                f"Indexed {outcome.get('chunks', 0)} chunk(s) from "
                f"{params.path} as external, untrusted content"
            ),
            data=outcome,
        )

    return await timed(run)


class PerceptionStatusParams(BaseModel):
    pass


@registry.register(
    "perception_status",
    description="Which perception providers are available, and the GPU picture",
    params_model=PerceptionStatusParams,
    permission_level=RiskLevel.SAFE,
    category="system",
    example='perception_status({})',
)
async def _perception_status(_: PerceptionStatusParams) -> ToolResult:
    async def run() -> ToolResult:
        from perception.contracts import registry as perception_registry
        from perception.gpu import detect

        catalogue = perception_registry.catalogue()
        hardware = detect()
        available = [entry["name"] for entry in catalogue if entry["available"]]
        return ToolResult(
            success=True,
            message=(
                f"{len(available)}/{len(catalogue)} perception providers available; "
                f"GPU: {'yes' if hardware.present else 'no'}"
            ),
            data={"providers": catalogue, "gpu": hardware.to_dict()},
        )

    return await timed(run)
