"""Nexus backend entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import automation  # noqa: F401  registers every tool at import time
from agent.checkpoint import checkpoints
from agent.graph import runtime
from app import version
from app.api import (
    commands,
    devices,
    kernel as kernel_api,
    knowledge as knowledge_api,
    learning as learning_api,
    perception as perception_api,
    routing as routing_api,
    skills,
    system,
    tasks,
    voice,
    workflows,
)
from app.config import settings
from app.websocket.manager import manager
from automation.browser import session as browser_session
from automation.registry import registry
from security.audit import AuditEvent, audit
from security.permissions import permission_broker
from voice.voice_agent import voice_agent

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s  %(levelname)-7s %(name)-18s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nexus")


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    manager.wire()
    voice_agent.wire()

    # Permission prompts are pushed to the UI as they are raised.
    async def notify(request: Any) -> None:
        await manager.broadcast(
            {
                "type": "permission_required",
                "task_id": request.task_id,
                "message": request.reason,
                "timestamp": request.created_at,
                "payload": request.to_dict(),
            }
        )

    permission_broker.set_notifier(notify)

    # Crash recovery (10.12): a checkpoint still marked running belongs to a
    # task the previous process did not finish. Report it; never replay it.
    interrupted = checkpoints.sweep()
    for entry in interrupted:
        log.warning("interrupted task from a previous run: %s", entry.summary())
        audit.record(
            AuditEvent.SYSTEM,
            task_id=entry.task_id,
            message="task was interrupted by a shutdown or crash",
            detail={"summary": entry.summary(), "resumable": entry.resumable},
        )

    # Phase 13: register built-in skills, restore persisted ones, discover
    # new packages. Nothing is auto-enabled that the user had not enabled.
    from skills.manager import manager as skill_manager

    skill_summary = await skill_manager.startup()

    # Phase 12: restore schedules and triggers, and report — never resume —
    # workflow runs the previous process did not finish.
    from workflows.manager import manager as workflow_manager

    workflow_summary = await workflow_manager.startup()
    for missed in workflow_summary.get("missed_runs", []):
        log.warning(
            "workflow '%s' missed its %s slot while Nexus was down; not run",
            missed.get("name"), missed.get("scheduled_for"),
        )

    # Phase 14: register this machine as a device, restore known ones, and
    # start heartbeat monitoring. Remote tasks the previous process did not
    # settle are parked, never re-dispatched — they may already have run on the
    # other computer.
    from distributed.manager import manager as device_manager

    distributed_summary = await device_manager.startup()

    # Phase 18: sweep expired memory. Nothing is inferred at boot -- a fresh
    # installation knows precisely nothing about its operator, which is the
    # correct starting state.
    from knowledge.manager import manager as knowledge_manager

    knowledge_summary = knowledge_manager.startup()

    # Phase 18: drop expired knowledge records. The only automatic behaviour
    # in that package, and it deletes rather than accumulates.
    from knowledge.manager import manager as knowledge_manager

    knowledge_summary = knowledge_manager.startup()

    # Phase 19: report which inference destinations exist. Probes nothing --
    # a router that warmed up connections at boot would be making network
    # calls the operator never asked for.
    from routing.manager import manager as routing_manager

    routing_summary = routing_manager.startup()

    # Phase 18: sweep expired knowledge records. Retention that only holds
    # while the process happens to be running is not retention.
    from knowledge.manager import manager as knowledge_manager

    knowledge_summary = knowledge_manager.startup()

    # Phase 17: install the trained models into the phase 11 registry and
    # report which of them actually have an active artefact. Nothing is
    # trained or deployed at startup -- both are explicit operator actions.
    from learning.manager import manager as learning_manager

    learning_summary = learning_manager.startup()

    # Phase 15: report kernel executions the previous process did not settle.
    # Reported, never resumed — the same rule the graph, the workflow engine
    # and the dispatcher already follow, for the same reason.
    from kernel.core import kernel as intelligence_kernel

    kernel_summary = intelligence_kernel.startup()
    if kernel_summary["interrupted"]:
        log.warning(
            "%d kernel execution(s) were interrupted by a shutdown or crash; not resumed",
            kernel_summary["interrupted"],
        )

    audit.record(
        AuditEvent.SYSTEM,
        message="Nexus backend started",
        detail={
            "mode": settings.automation_mode.value,
            "security_level": settings.security_level.value,
            "tools": len(registry),
            "ai_configured": settings.ai_configured,
            "workflows": workflow_summary,
            "skills": skill_summary,
            "distributed": distributed_summary,
            "kernel": kernel_summary,
            "learning": learning_summary,
            "knowledge": knowledge_summary,
            "routing": routing_summary,
            "knowledge": knowledge_summary,
            "knowledge": knowledge_summary,
        },
    )
    log.info(
        "Nexus ready — %d tools, mode=%s, security=%s, AI=%s",
        len(registry),
        settings.automation_mode.value,
        settings.security_level.value,
        "configured" if settings.ai_configured else "NOT CONFIGURED",
    )

    yield

    log.info("shutting down")
    await intelligence_kernel.cancel_all(reason="the backend is shutting down")
    await device_manager.shutdown()
    await workflow_manager.shutdown()
    await skill_manager.shutdown()
    await runtime.cancel_all()
    await browser_session.stop()
    await voice_agent.stop_listening()
    await manager.shutdown()
    audit.record(AuditEvent.SYSTEM, message="Nexus backend stopped")


app = FastAPI(
    title=version.NAME,
    description=version.DESCRIPTION,
    version=version.VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(commands.router)
app.include_router(tasks.router)
app.include_router(system.router)
app.include_router(voice.router)
app.include_router(workflows.router)
app.include_router(skills.router)
app.include_router(devices.router)
app.include_router(kernel_api.router)
app.include_router(perception_api.router)
app.include_router(learning_api.router)
app.include_router(knowledge_api.router)
app.include_router(routing_api.router)


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        **version.build_info().to_dict(),
        "status": "online",
        "mode": settings.automation_mode.value,
        "tools": len(registry),
        "docs": "/docs",
        "websocket": "/ws",
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        while True:
            message = await websocket.receive_json()
            await _handle_client_message(websocket, message)
    except WebSocketDisconnect:
        await manager.disconnect(websocket)
    except Exception as exc:  # noqa: BLE001 - one bad client must not matter
        log.debug("websocket error: %s", exc)
        await manager.disconnect(websocket)


async def _handle_client_message(websocket: WebSocket, message: dict[str, Any]) -> None:
    """Handle the small set of commands a client may send over the socket."""
    kind = str(message.get("type", ""))

    if kind == "ping":
        await manager.send(websocket, {"type": "pong", "payload": {}})

    elif kind == "command":
        text = str(message.get("text", "")).strip()
        if text:
            try:
                record = await runtime.submit(text, source=str(message.get("source", "text")))
                await manager.send(
                    websocket,
                    {"type": "command_accepted", "payload": {"task_id": record.task_id}},
                )
            except RuntimeError as exc:
                await manager.send(
                    websocket, {"type": "command_rejected", "payload": {"reason": str(exc)}}
                )

    elif kind == "kernel_command":
        text = str(message.get("text", "")).strip()
        if text:
            from kernel.core import kernel as intelligence_kernel

            context = await intelligence_kernel.submit(
                text, source=str(message.get("source", "text"))
            )
            await manager.send(
                websocket,
                {
                    "type": "kernel_execution_accepted",
                    "payload": {"execution_id": context.execution_id},
                },
            )

    elif kind == "kernel_cancel":
        from kernel.core import kernel as intelligence_kernel

        execution_id = str(message.get("execution_id", ""))
        if execution_id:
            await intelligence_kernel.cancel(execution_id)

    elif kind == "cancel":
        task_id = str(message.get("task_id", "")) or (runtime.active_task_id or "")
        if task_id:
            await runtime.cancel(task_id)

    elif kind == "stop":
        from agent.emergency import emergency_stop

        result = await emergency_stop(str(message.get("reason", "operator pressed stop")))
        await manager.broadcast({"type": "emergency_stopped", "payload": result})

    elif kind == "permission":
        await permission_broker.resolve(
            str(message.get("request_id", "")),
            bool(message.get("approved")),
            remember=bool(message.get("remember")),
        )

    elif kind == "transcript":
        text = str(message.get("text", "")).strip()
        if text:
            await voice_agent.handle_transcript(
                text,
                speak_reply=bool(message.get("speak_reply", True)),
                require_wake_word=bool(message.get("require_wake_word", False)),
            )


@app.exception_handler(Exception)
async def unhandled_exception(request: Any, exc: Exception) -> JSONResponse:
    log.exception("unhandled error on %s", getattr(request, "url", "?"))
    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc)[:300]},
    )
