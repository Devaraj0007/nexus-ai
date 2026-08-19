"""Trigger matching and event sources (phase 12, steps 5, 7, 30).

A trigger is the difference between automation you invoke and automation that
watches. That is the whole value of the feature and also its whole danger, so
the rule from the spec is enforced structurally here: **only explicitly
registered workflows can respond to an event.**

`TriggerRouter` holds registrations. Nothing is matched by scanning every
workflow on disk; a workflow that is not registered is not considered, and
registration happens only when the user enables it. There is no path by which a
draft, a disabled workflow, or one whose permissions were never granted gets
woken up by a file appearing.

The event sources poll. `watchdog` is not a dependency of this project and
adding one for this would be a poor trade: polling a confined directory every
few seconds is cheap, has no native hooks to fail on, and cannot itself become
a way to observe paths the filesystem layer would refuse to read — the watcher
resolves its directories through `automation.filesystem.named_location`, so a
trigger cannot watch somewhere a tool could not go.

What a trigger does when it fires is *not* decided here. The router reports
matches to a callback; `manager` applies permissions, conflict checks and
concurrency limits before anything runs. A trigger firing is a request, never an
execution.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from workflows.models import Trigger, TriggerType, Workflow, WorkflowStatus

log = logging.getLogger("nexus.workflows.triggers")

#: How often the pollers look. Slow enough to be invisible in a task manager,
#: fast enough that "when a CSV appears" feels immediate.
FILE_POLL_SECONDS = 4.0
APPLICATION_POLL_SECONDS = 6.0

#: A directory is never watched with more than this many files tracked, so a
#: watcher pointed at something enormous degrades instead of eating memory.
MAX_TRACKED_FILES = 5000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class TriggerEvent:
    """Something happened that a workflow might care about."""

    type: TriggerType
    #: A path, an application name, a task id, or a workflow id.
    subject: str = ""
    #: Lower-case, no dot. Only set for file events.
    extension: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "subject": self.subject[:300],
            "extension": self.extension,
            "detail": self.detail,
            "at": self.at,
        }


def matches(trigger: Trigger, event: TriggerEvent) -> tuple[bool, str]:
    """Whether `event` satisfies `trigger`, and why.

    Returns the reason either way. A trigger that quietly does not fire is one
    of the hardest things to debug in an automation system, so the near-miss is
    reported rather than dropped.
    """
    if trigger.type is not event.type:
        return False, f"trigger listens for {trigger.type.value}, event was {event.type.value}"

    if event.type is TriggerType.FILE_EVENT:
        if trigger.event_name and trigger.event_name != event.detail.get("event", "file_created"):
            return False, "a different kind of file event"

        if trigger.extensions:
            if event.extension not in trigger.extensions:
                return False, (
                    f"'.{event.extension}' is not one of "
                    + ", ".join(f".{e}" for e in trigger.extensions)
                )

        if trigger.path_prefix:
            wanted = _resolve_watch_path(trigger.path_prefix)
            if wanted is None:
                return False, f"'{trigger.path_prefix}' is not a watchable location"
            try:
                Path(event.subject).resolve().relative_to(wanted)
            except (ValueError, OSError):
                return False, f"'{event.subject}' is not under {wanted}"

        return True, f"a .{event.extension} file appeared in {trigger.path_prefix or 'a watched folder'}"

    if event.type is TriggerType.APPLICATION_EVENT:
        wanted = trigger.application.strip().lower().removesuffix(".exe")
        seen = event.subject.strip().lower().removesuffix(".exe")
        if not wanted:
            return False, "the trigger names no application"
        if wanted != seen and wanted not in seen:
            return False, f"'{seen}' is not '{wanted}'"
        return True, f"{seen} started"

    if event.type in {TriggerType.TASK_COMPLETED, TriggerType.WORKFLOW_COMPLETED}:
        # An empty subject on the trigger means "any". A named one must match,
        # which is what stops a workflow chaining off every task on the machine.
        if trigger.event_name and trigger.event_name != event.subject:
            return False, f"waiting for '{trigger.event_name}', not '{event.subject}'"
        return True, f"{event.type.value} for {event.subject or 'any'}"

    if event.type is TriggerType.SYSTEM_EVENT:
        if trigger.event_name and trigger.event_name != event.subject:
            return False, f"waiting for '{trigger.event_name}'"
        return True, f"system event {event.subject}"

    if event.type is TriggerType.USER_COMMAND:
        wanted = (trigger.event_name or "").strip().lower()
        if not wanted:
            return False, "the trigger names no command phrase"
        if wanted not in event.subject.strip().lower():
            return False, f"'{event.subject}' does not mention '{wanted}'"
        return True, f"the phrase '{wanted}' was used"

    if event.type is TriggerType.MANUAL:
        return True, "started by hand"

    if event.type is TriggerType.SCHEDULE:
        # Schedule matching is the scheduler's job — it owns the clock and the
        # persisted last-run times, and duplicating that here would give two
        # answers to "is it due".
        return False, "schedule triggers are evaluated by the scheduler"

    return False, "unrecognised event type"


def _resolve_watch_path(prefix: str) -> Path | None:
    """A watchable directory, resolved through the filesystem layer's rules.

    Going through `named_location` rather than accepting a raw path is what
    stops a trigger being a way to watch somewhere a read would be refused.
    """
    from automation.filesystem import NAMED_LOCATIONS, named_location

    cleaned = (prefix or "").strip().lower()
    if not cleaned:
        return None

    root_name = cleaned.split("/")[0].split("\\")[0]
    if root_name not in NAMED_LOCATIONS:
        return None

    try:
        base = named_location(root_name)
    except Exception as exc:  # noqa: BLE001 - a bad location is not watchable
        log.debug("cannot resolve watch location '%s': %s", prefix, exc)
        return None

    remainder = cleaned[len(root_name):].strip("/\\")
    target = (base / remainder) if remainder else base
    try:
        resolved = target.resolve()
        resolved.relative_to(base)
    except (ValueError, OSError):
        return None
    return resolved


Handler = Callable[[str, TriggerEvent, str], Awaitable[None]]


class TriggerRouter:
    """Which enabled workflows respond to which events."""

    def __init__(self) -> None:
        self._registered: dict[str, Trigger] = {}
        self._names: dict[str, str] = {}
        self._handler: Handler | None = None
        self._lock = asyncio.Lock()

    def set_handler(self, handler: Handler) -> None:
        """Called as `handler(workflow_id, event, reason)` on every match."""
        self._handler = handler

    def register(self, workflow: Workflow) -> bool:
        """Listen for this workflow's trigger. Only enabled workflows qualify."""
        if workflow.status is not WorkflowStatus.ENABLED:
            return False
        if workflow.trigger.type in {TriggerType.MANUAL, TriggerType.SCHEDULE}:
            # Manual needs no listener; schedules belong to the scheduler.
            return False
        self._registered[workflow.workflow_id] = workflow.trigger
        self._names[workflow.workflow_id] = workflow.name
        return True

    def unregister(self, workflow_id: str) -> None:
        self._registered.pop(workflow_id, None)
        self._names.pop(workflow_id, None)

    def clear(self) -> None:
        self._registered.clear()
        self._names.clear()

    @property
    def registrations(self) -> list[dict[str, Any]]:
        return [
            {"workflow_id": wid, "name": self._names.get(wid, ""), "trigger": t.to_dict()}
            for wid, t in self._registered.items()
        ]

    def watched_paths(self) -> list[Path]:
        """Directories any registered file trigger cares about."""
        found: list[Path] = []
        for trigger in self._registered.values():
            if trigger.type is not TriggerType.FILE_EVENT:
                continue
            path = _resolve_watch_path(trigger.path_prefix or "downloads")
            if path is not None and path not in found:
                found.append(path)
        return found

    def watched_applications(self) -> list[str]:
        return list(
            dict.fromkeys(
                t.application.strip().lower().removesuffix(".exe")
                for t in self._registered.values()
                if t.type is TriggerType.APPLICATION_EVENT and t.application.strip()
            )
        )

    async def dispatch(self, event: TriggerEvent) -> list[str]:
        """Report the event to every registered workflow that matches."""
        fired: list[str] = []
        async with self._lock:
            candidates = list(self._registered.items())

        for workflow_id, trigger in candidates:
            ok, reason = matches(trigger, event)
            if not ok:
                continue
            fired.append(workflow_id)
            log.info(
                "trigger fired for workflow %s: %s", self._names.get(workflow_id, workflow_id), reason
            )
            if self._handler is not None:
                try:
                    await self._handler(workflow_id, event, reason)
                except Exception as exc:  # noqa: BLE001 - one bad handler must not
                    # stop the others, and must never take the watcher down.
                    log.warning("trigger handler failed for %s: %s", workflow_id, exc)
        return fired


router = TriggerRouter()


# ---------------------------------------------------------------------------
# Event sources
# ---------------------------------------------------------------------------


class FileWatcher:
    """Polls the directories registered file triggers care about (step 30).

    Only reports files that appear *after* the first sweep. The first sweep
    establishes a baseline and fires nothing, so enabling a "when a CSV appears"
    workflow does not immediately fire once for every CSV already sitting in
    Downloads.
    """

    def __init__(self) -> None:
        self._seen: dict[Path, set[str]] = {}
        self._task: asyncio.Task[None] | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def _scan(self, directory: Path) -> set[str]:
        try:
            names = set()
            for index, entry in enumerate(directory.iterdir()):
                if index >= MAX_TRACKED_FILES:
                    log.warning("watch directory %s has too many files to track", directory)
                    break
                if entry.is_file():
                    names.add(entry.name)
            return names
        except OSError as exc:
            log.debug("cannot scan %s: %s", directory, exc)
            return set()

    async def sweep(self) -> list[TriggerEvent]:
        """One pass. Returns the events it dispatched."""
        events: list[TriggerEvent] = []

        for directory in router.watched_paths():
            current = await asyncio.to_thread(self._scan, directory)
            baseline = self._seen.get(directory)
            self._seen[directory] = current

            if baseline is None:
                continue  # first sight of this directory: establish, do not fire

            for name in sorted(current - baseline):
                path = directory / name
                event = TriggerEvent(
                    type=TriggerType.FILE_EVENT,
                    subject=str(path),
                    extension=path.suffix.lower().lstrip("."),
                    detail={"event": "file_created", "directory": str(directory), "name": name},
                )
                events.append(event)
                await router.dispatch(event)

        return events

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.sweep()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the watcher must not die
                log.warning("file watcher sweep failed: %s", exc)
            await asyncio.sleep(FILE_POLL_SECONDS)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        self._seen.clear()


class ApplicationWatcher:
    """Polls for applications starting (step 7). Same baseline rule as files."""

    def __init__(self) -> None:
        self._seen: set[str] | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    async def sweep(self) -> list[TriggerEvent]:
        wanted = router.watched_applications()
        if not wanted:
            self._seen = None
            return []

        from automation.processes import top_processes

        try:
            processes = await asyncio.to_thread(top_processes, 120, "memory")
        except Exception as exc:  # noqa: BLE001
            log.debug("cannot list processes: %s", exc)
            return []

        running = {
            str(p.get("name", "")).lower().removesuffix(".exe")
            for p in processes
            if p.get("name")
        }
        baseline = self._seen
        self._seen = running

        if baseline is None:
            return []

        events: list[TriggerEvent] = []
        for name in sorted(running - baseline):
            if not any(w == name or w in name for w in wanted):
                continue
            event = TriggerEvent(
                type=TriggerType.APPLICATION_EVENT,
                subject=name,
                detail={"event": "application_started"},
            )
            events.append(event)
            await router.dispatch(event)
        return events

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.sweep()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("application watcher sweep failed: %s", exc)
            await asyncio.sleep(APPLICATION_POLL_SECONDS)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        self._seen = None


file_watcher = FileWatcher()
application_watcher = ApplicationWatcher()


async def on_task_completed(task_id: str) -> list[str]:
    """Bridge from the existing task pipeline to workflow triggers."""
    return await router.dispatch(
        TriggerEvent(type=TriggerType.TASK_COMPLETED, subject=task_id)
    )


async def on_workflow_completed(workflow_id: str) -> list[str]:
    """A workflow finishing can start another one.

    The chain is one hop per completion and each hop still passes through the
    manager's conflict and permission checks, so a cycle of two workflows
    triggering each other cannot run away — the second is refused as already
    running before it can re-trigger the first.
    """
    return await router.dispatch(
        TriggerEvent(type=TriggerType.WORKFLOW_COMPLETED, subject=workflow_id)
    )


async def on_user_command(text: str) -> list[str]:
    return await router.dispatch(
        TriggerEvent(type=TriggerType.USER_COMMAND, subject=text[:300])
    )
