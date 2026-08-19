"""`nexus doctor` — system diagnostics (phase 10.2).

The rule this module is written against is the one the phase states twice: **do
not report PASS without actually checking**. So every check here does real work
— imports the module, opens the device, calls the endpoint, writes the file —
and a check that cannot be performed reports `unknown`, never `ok`.

Three outcomes, and the middle one carries the weight:

``ok``
    Verified working, just now.
``warn``
    Absent or degraded, and Nexus still works without it. OCR and the GPU live
    here: missing Tesseract is a smaller screen-reading capability, not a fault.
``fail``
    Nexus cannot do its job. Only for things that are genuinely required.

The distinction matters because a diagnostic that reports everything optional
as a failure trains people to ignore it.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from app.config import settings

CheckFn = Callable[[], Awaitable["CheckResult"]]


class Level(str, Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass
class CheckResult:
    name: str
    level: Level = Level.UNKNOWN
    detail: str = ""
    #: How long the check itself took — a slow check is a finding too.
    duration_ms: int = 0
    #: Only ever non-secret facts. Never a key, token or transcript.
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def symbol(self) -> str:
        return {Level.OK: "OK  ", Level.WARN: "WARN", Level.FAIL: "FAIL", Level.UNKNOWN: "????"}[
            self.level
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "level": self.level.value,
            "detail": self.detail,
            "duration_ms": self.duration_ms,
            "facts": self.facts,
        }


@dataclass
class Report:
    results: list[CheckResult] = field(default_factory=list)
    started_at: float = 0.0
    duration_ms: int = 0

    @property
    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if r.level is Level.FAIL]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if r.level is Level.WARN]

    @property
    def ready(self) -> bool:
        return not self.failures

    @property
    def status(self) -> str:
        if self.failures:
            return "NOT READY"
        if self.warnings:
            return "READY (with warnings)"
        return "READY"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ready": self.ready,
            "checks": [r.to_dict() for r in self.results],
            "failures": len(self.failures),
            "warnings": len(self.warnings),
            "duration_ms": self.duration_ms,
        }

    def render(self) -> str:
        lines = ["", "NEXUS SYSTEM DIAGNOSTIC", "=" * 58]
        for result in self.results:
            lines.append(f"  {result.symbol}  {result.name:<22} {result.detail}")
        lines.append("=" * 58)
        lines.append(f"  System status: {self.status}   ({self.duration_ms} ms)")
        if self.failures:
            lines.append("")
            lines.append("  Blocking problems:")
            lines.extend(f"    - {r.name}: {r.detail}" for r in self.failures)
        lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Individual checks. Each one does real work.
# ---------------------------------------------------------------------------


async def check_python() -> CheckResult:
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = sys.version_info >= (3, 11)
    return CheckResult(
        name="Python",
        level=Level.OK if ok else Level.FAIL,
        detail=f"{version}" + ("" if ok else " — 3.11+ is required"),
        facts={"version": version, "executable": sys.executable},
    )


async def check_node() -> CheckResult:
    node = shutil.which("node")
    if not node:
        return CheckResult("Node.js", Level.WARN, "not on PATH — the frontend cannot be built")
    try:
        proc = await asyncio.create_subprocess_exec(
            node, "--version", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
        version = out.decode().strip()
    except (OSError, asyncio.TimeoutError) as exc:
        return CheckResult("Node.js", Level.WARN, f"found but not runnable: {exc}")
    return CheckResult("Node.js", Level.OK, version, facts={"path": node})


async def _import_ok(module: str) -> tuple[bool, str]:
    try:
        await asyncio.to_thread(importlib.import_module, module)
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:160]


async def check_dependencies() -> CheckResult:
    """Import the packages Nexus cannot run without."""
    required = ["fastapi", "pydantic", "langgraph", "openai", "psutil", "mss", "PIL"]
    missing: list[str] = []
    for module in required:
        ok, _ = await _import_ok(module)
        if not ok:
            missing.append(module)
    if missing:
        return CheckResult(
            "Dependencies", Level.FAIL, f"missing: {', '.join(missing)}",
            facts={"missing": missing},
        )
    return CheckResult("Dependencies", Level.OK, f"{len(required)} core packages import cleanly")


async def check_tool_registry() -> CheckResult:
    try:
        import automation  # noqa: F401  registers every tool
        from automation.registry import registry

        count = len(registry)
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Tool registry", Level.FAIL, f"failed to load: {exc}"[:160])

    if count == 0:
        return CheckResult("Tool registry", Level.FAIL, "no tools registered")
    return CheckResult(
        "Tool registry", Level.OK, f"{count} tools registered",
        facts={"tools": count, "categories": sorted(registry.by_category())},
    )


async def check_nvidia() -> CheckResult:
    """A live call, not a key-is-present check. Those are different facts."""
    if not settings.ai_configured:
        return CheckResult(
            "NVIDIA API", Level.WARN,
            "no API key — the deterministic fast path still works",
            facts={"configured": False},
        )
    from ai.nvidia_client import get_ai

    health = await get_ai().health()
    if health.get("healthy"):
        return CheckResult(
            "NVIDIA API", Level.OK,
            f"{health.get('model')} responded in {health.get('latency_ms', 0)}ms",
            facts={"model": health.get("model"), "latency_ms": health.get("latency_ms")},
        )
    return CheckResult(
        "NVIDIA API", Level.FAIL, str(health.get("error", "unreachable"))[:160],
        facts={"configured": True},
    )


async def check_screen_capture() -> CheckResult:
    """Actually take a screenshot and confirm the file has pixels in it."""
    try:
        from automation.screen import observer

        shot = await observer.capture()
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Screen capture", Level.FAIL, f"capture failed: {exc}"[:160])

    from pathlib import Path

    path = Path(shot.path)
    size = path.stat().st_size if path.is_file() else 0
    if size <= 0:
        return CheckResult("Screen capture", Level.FAIL, "capture produced an empty file")
    return CheckResult(
        "Screen capture", Level.OK, f"{shot.width}x{shot.height}, {size // 1024} KB",
        facts={"width": shot.width, "height": shot.height},
    )


async def check_ui_automation() -> CheckResult:
    try:
        from automation.screen import observer

        capabilities = observer.capabilities
    except Exception as exc:  # noqa: BLE001
        return CheckResult("UI Automation", Level.FAIL, str(exc)[:160])

    if capabilities.get("ui_automation"):
        window = await observer.active_window()
        return CheckResult(
            "UI Automation", Level.OK,
            f"available — foreground is {window.process_name or 'unknown'}",
            facts=capabilities,
        )
    return CheckResult(
        "UI Automation", Level.WARN,
        "unavailable — element targeting falls back to pixels", facts=capabilities,
    )


async def check_ocr() -> CheckResult:
    from vision.ocr import get_ocr

    provider = get_ocr()
    if provider.available:
        return CheckResult("OCR", Level.OK, f"{provider.name} is installed")
    return CheckResult(
        "OCR", Level.WARN,
        "no engine — UI Automation covers most of what OCR would do",
        facts={"provider": provider.name},
    )


async def check_playwright() -> CheckResult:
    ok, error = await _import_ok("playwright")
    if not ok:
        return CheckResult("Playwright", Level.WARN, f"not installed: {error}")

    # The package can be present while the browser binary is not, which fails
    # only at the moment a task needs it. Check for the browsers directory.
    from pathlib import Path

    root = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")) if os.environ.get(
        "PLAYWRIGHT_BROWSERS_PATH"
    ) else Path.home() / "AppData" / "Local" / "ms-playwright"
    installed = root.is_dir() and any(root.iterdir())
    if not installed:
        return CheckResult(
            "Playwright", Level.WARN,
            "package present but no browser engine — run: playwright install chromium",
        )
    return CheckResult("Playwright", Level.OK, "package and browser engine present")


async def check_voice() -> CheckResult:
    from voice.speech_to_text import get_stt
    from voice.text_to_speech import get_tts

    try:
        stt = get_stt()
        tts = get_tts()
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Voice", Level.WARN, f"providers unavailable: {exc}"[:160])

    speaking = getattr(tts, "available", False)
    listening = getattr(stt, "available", False)
    if speaking and listening:
        return CheckResult("Voice", Level.OK, f"in: {stt.name}, out: {tts.name}")
    return CheckResult(
        "Voice", Level.WARN,
        f"partial — in: {stt.name} ({'ok' if listening else 'unavailable'}), "
        f"out: {tts.name} ({'ok' if speaking else 'unavailable'}); text still works",
    )


async def check_memory() -> CheckResult:
    """Write, read back and verify a signed record on the real store."""
    from memory.integrity import stamp, verify

    probe = {"diagnostic": "doctor", "at": time.time()}
    stamped = stamp(probe)
    if not verify(stamped):
        return CheckResult(
            "Memory integrity", Level.FAIL,
            "a freshly signed record failed its own verification",
        )

    directory = settings.memory_dir
    probe_file = directory / ".doctor-probe"
    try:
        probe_file.write_text("ok", encoding="utf-8")
        readable = probe_file.read_text(encoding="utf-8") == "ok"
        probe_file.unlink(missing_ok=True)
    except OSError as exc:
        return CheckResult("Memory integrity", Level.FAIL, f"{directory} is not writable: {exc}")

    if not readable:
        return CheckResult("Memory integrity", Level.FAIL, "wrote a probe file but read it back wrong")
    return CheckResult("Memory integrity", Level.OK, f"signing and {directory} both work")


async def check_knowledge_store() -> CheckResult:
    from memory.semantic_memory import semantic_memory

    stats = semantic_memory.stats()
    if not stats["enabled"]:
        return CheckResult("Knowledge store", Level.WARN, "retrieval is disabled")
    if stats["stale"]:
        return CheckResult(
            "Knowledge store", Level.WARN,
            f"{stats['stale']} chunk(s) were embedded by a different provider and "
            f"cannot be searched; re-ingest them",
            facts=stats,
        )
    return CheckResult(
        "Knowledge store", Level.OK,
        f"{stats['documents']} document(s), {stats['searchable']} searchable "
        f"via {stats['embedder']}",
        facts=stats,
    )


async def check_workspace() -> CheckResult:
    """Every configured workspace root must actually be writable."""
    problems: list[str] = []
    roots = settings.workspace_roots
    for root in roots:
        probe = root / ".nexus-write-probe"
        try:
            probe.write_text("x", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError as exc:
            problems.append(f"{root} ({exc.strerror or exc})")

    if problems:
        return CheckResult(
            "Workspace", Level.FAIL, "not writable: " + "; ".join(problems),
        )
    return CheckResult(
        "Workspace", Level.OK, f"{len(roots)} writable root(s)",
        facts={"roots": [str(r) for r in roots]},
    )


async def check_configuration() -> CheckResult:
    """Config sanity, and a hard check that no secret leaks to the frontend."""
    public = settings.public_dict()
    leaked = [k for k, v in public.items() if isinstance(v, str) and v.startswith("nvapi-")]
    if leaked:
        return CheckResult(
            "Configuration", Level.FAIL,
            f"the public settings payload contains a secret: {', '.join(leaked)}",
        )
    return CheckResult(
        "Configuration", Level.OK,
        f"mode={settings.automation_mode.value}, security={settings.security_level.value}",
        facts={"public_keys": sorted(public)},
    )


async def check_kernel() -> CheckResult:
    """The kernel's two structural guarantees, checked rather than assumed.

    A doctor check earns its place by doing real work. This one asserts the
    property the whole orchestration layer rests on — that `EXECUTING` is
    reachable only through the policy gate — and proves every capability alias
    still points at a registered tool. Both are the kind of thing that breaks
    silently when a tool is renamed, and both would be found by a user rather
    than by a test if nothing looked.
    """
    from kernel.capabilities import ALIASES, unknown_aliases
    from kernel.models import KernelState, may_transition

    into_executing = {s for s in KernelState if may_transition(s, KernelState.EXECUTING)}
    if into_executing != {KernelState.READY}:
        return CheckResult(
            "Intelligence kernel", Level.FAIL,
            "the state machine has a path into EXECUTING that skips the policy gate: "
            + ", ".join(sorted(s.value for s in into_executing)),
        )

    into_ready = {s for s in KernelState if may_transition(s, KernelState.READY)}
    if into_ready != {KernelState.POLICY_CHECK, KernelState.WAITING_FOR_PERMISSION}:
        return CheckResult(
            "Intelligence kernel", Level.FAIL,
            "READY is reachable without a policy decision: "
            + ", ".join(sorted(s.value for s in into_ready)),
        )

    broken = unknown_aliases()
    if broken:
        return CheckResult(
            "Intelligence kernel", Level.FAIL,
            f"capability aliases point at tools that no longer exist: {', '.join(broken)}",
        )

    return CheckResult(
        "Intelligence kernel", Level.OK,
        f"{len(KernelState)} states, gate enforced, {len(ALIASES)} aliases resolve",
        facts={"states": len(KernelState), "aliases": len(ALIASES)},
    )


CHECKS: list[tuple[str, CheckFn]] = [
    ("python", check_python),
    ("node", check_node),
    ("dependencies", check_dependencies),
    ("configuration", check_configuration),
    ("tools", check_tool_registry),
    ("kernel", check_kernel),
    ("nvidia", check_nvidia),
    ("screen", check_screen_capture),
    ("uia", check_ui_automation),
    ("ocr", check_ocr),
    ("playwright", check_playwright),
    ("voice", check_voice),
    ("memory", check_memory),
    ("knowledge", check_knowledge_store),
    ("workspace", check_workspace),
]


async def run(only: list[str] | None = None) -> Report:
    """Run the diagnostics. A check that raises becomes a failure, not a crash."""
    report = Report(started_at=time.perf_counter())
    wanted = set(only) if only else None

    for key, check in CHECKS:
        if wanted is not None and key not in wanted:
            continue
        started = time.perf_counter()
        try:
            result = await check()
        except Exception as exc:  # noqa: BLE001 - a broken check is itself a finding
            result = CheckResult(
                name=key, level=Level.FAIL, detail=f"the check itself failed: {exc}"[:160]
            )
        result.duration_ms = int((time.perf_counter() - started) * 1000)
        report.results.append(result)

    report.duration_ms = int((time.perf_counter() - report.started_at) * 1000)
    return report
