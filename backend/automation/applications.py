"""Application launching, focusing, closing and discovery.

Security note: the model only ever supplies a *name*. This module resolves that
name to an executable through trusted sources (a curated table, the Windows
`App Paths` registry, the Start Menu, and PATH). A model-supplied string is
never passed to a shell.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from automation.registry import ToolResult, registry, timed
from automation.screen import observer
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.apps")

try:
    import psutil  # type: ignore

    _PSUTIL_OK = True
except Exception:  # noqa: BLE001
    _PSUTIL_OK = False

try:
    import win32api  # type: ignore
    import win32con  # type: ignore
    import win32gui  # type: ignore
    import win32process  # type: ignore

    _WIN32_OK = True
except Exception:  # noqa: BLE001
    _WIN32_OK = False

try:
    import winreg  # type: ignore

    _REG_OK = True
except Exception:  # noqa: BLE001
    _REG_OK = False


@dataclass(frozen=True)
class AppDefinition:
    """A known application and how to recognise it once it is running."""

    key: str
    display: str
    aliases: tuple[str, ...]
    #: Candidate executables, tried in order.
    executables: tuple[str, ...]
    #: Substrings that identify its window title.
    window_hints: tuple[str, ...] = ()
    #: Process names to match when verifying.
    process_hints: tuple[str, ...] = ()
    #: `shell:` or ms-settings style URIs for modern apps.
    uri: str = ""


KNOWN_APPS: tuple[AppDefinition, ...] = (
    AppDefinition(
        key="notepad",
        display="Notepad",
        aliases=("notepad", "note pad", "text editor"),
        executables=("notepad.exe",),
        window_hints=("notepad",),
        process_hints=("notepad.exe",),
    ),
    AppDefinition(
        key="calculator",
        display="Calculator",
        aliases=("calculator", "calc"),
        executables=("calc.exe",),
        window_hints=("calculator",),
        process_hints=("calculatorapp.exe", "calculator.exe", "applicationframehost.exe"),
        uri="calculator:",
    ),
    AppDefinition(
        key="chrome",
        display="Google Chrome",
        aliases=("chrome", "google chrome", "browser"),
        executables=("chrome.exe",),
        window_hints=("chrome",),
        process_hints=("chrome.exe",),
    ),
    AppDefinition(
        key="edge",
        display="Microsoft Edge",
        aliases=("edge", "microsoft edge", "msedge"),
        executables=("msedge.exe",),
        window_hints=("edge",),
        process_hints=("msedge.exe",),
    ),
    AppDefinition(
        key="firefox",
        display="Mozilla Firefox",
        aliases=("firefox", "mozilla", "mozilla firefox"),
        executables=("firefox.exe",),
        window_hints=("firefox",),
        process_hints=("firefox.exe",),
    ),
    AppDefinition(
        key="vscode",
        display="Visual Studio Code",
        aliases=("vscode", "vs code", "visual studio code", "code"),
        executables=("code.cmd", "code.exe", "Code.exe"),
        window_hints=("visual studio code",),
        process_hints=("code.exe",),
    ),
    AppDefinition(
        key="explorer",
        display="File Explorer",
        aliases=("explorer", "file explorer", "files", "windows explorer"),
        executables=("explorer.exe",),
        window_hints=("file explorer", "explorer"),
        process_hints=("explorer.exe",),
    ),
    AppDefinition(
        key="paint",
        display="Paint",
        aliases=("paint", "ms paint", "mspaint"),
        executables=("mspaint.exe",),
        window_hints=("paint",),
        process_hints=("mspaint.exe", "paintapp.exe"),
    ),
    AppDefinition(
        key="wordpad",
        display="WordPad",
        aliases=("wordpad", "word pad"),
        executables=("write.exe", "wordpad.exe"),
        window_hints=("wordpad",),
        process_hints=("wordpad.exe",),
    ),
    AppDefinition(
        key="settings",
        display="Windows Settings",
        aliases=("settings", "windows settings", "system settings"),
        executables=(),
        window_hints=("settings",),
        process_hints=("systemsettings.exe",),
        uri="ms-settings:",
    ),
    AppDefinition(
        key="taskmanager",
        display="Task Manager",
        aliases=("task manager", "taskmgr"),
        executables=("taskmgr.exe",),
        window_hints=("task manager",),
        process_hints=("taskmgr.exe",),
    ),
    AppDefinition(
        key="terminal",
        display="Windows Terminal",
        aliases=("terminal", "windows terminal", "wt"),
        executables=("wt.exe",),
        window_hints=("terminal",),
        process_hints=("windowsterminal.exe",),
    ),
)

_ALIAS_INDEX: dict[str, AppDefinition] = {}
for _app in KNOWN_APPS:
    for _alias in (_app.key, *_app.aliases):
        _ALIAS_INDEX[_alias.lower()] = _app


@dataclass
class ResolvedApp:
    key: str
    display: str
    launch_target: str
    kind: str  # "exe" | "uri" | "shortcut"
    definition: AppDefinition | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "display": self.display,
            "launch_target": self.launch_target,
            "kind": self.kind,
        }


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def _app_paths_lookup(executable: str) -> str | None:
    """Query HKLM/HKCU App Paths, the registry Windows itself uses for Run."""
    if not _REG_OK:
        return None
    sub = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{executable}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, sub) as key:
                value, _ = winreg.QueryValueEx(key, "")
                path = str(value).strip('"')
                if path and Path(path).exists():
                    return path
        except OSError:
            continue
    return None


@lru_cache(maxsize=1)
def _start_menu_index() -> dict[str, str]:
    """Map lowercased shortcut names to their .lnk paths."""
    index: dict[str, str] = {}
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
    ]
    for root in roots:
        if not root.exists():
            continue
        try:
            for lnk in root.rglob("*.lnk"):
                index.setdefault(lnk.stem.lower(), str(lnk))
        except OSError:
            continue
    return index


def resolve_application(name: str) -> ResolvedApp | None:
    """Turn a human name into something launchable, or None."""
    query = (name or "").strip().lower()
    if not query:
        return None

    definition = _ALIAS_INDEX.get(query)

    # 1. Curated executables.
    if definition is not None:
        for exe in definition.executables:
            found = shutil.which(exe) or _app_paths_lookup(exe)
            if found:
                return ResolvedApp(
                    key=definition.key,
                    display=definition.display,
                    launch_target=found,
                    kind="exe",
                    definition=definition,
                )
        if definition.uri:
            return ResolvedApp(
                key=definition.key,
                display=definition.display,
                launch_target=definition.uri,
                kind="uri",
                definition=definition,
            )

    # 2. Start Menu shortcut, exact then prefix match.
    index = _start_menu_index()
    if query in index:
        return ResolvedApp(
            key=query,
            display=name.strip(),
            launch_target=index[query],
            kind="shortcut",
            definition=definition,
        )
    for stem, path in index.items():
        if stem.startswith(query) or query in stem:
            return ResolvedApp(
                key=stem,
                display=stem.title(),
                launch_target=path,
                kind="shortcut",
                definition=definition,
            )

    # 3. Bare executable already on PATH / App Paths.
    candidate = query if query.endswith(".exe") else f"{query}.exe"
    found = shutil.which(candidate) or _app_paths_lookup(candidate)
    if found:
        return ResolvedApp(key=query, display=name.strip(), launch_target=found, kind="exe")

    return None


# --------------------------------------------------------------------------
# Process / window helpers
# --------------------------------------------------------------------------


def _running_processes() -> list[dict[str, Any]]:
    if not _PSUTIL_OK:
        return []
    out: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "exe"]):
        try:
            out.append(
                {
                    "pid": proc.info["pid"],
                    "name": (proc.info["name"] or "").lower(),
                    "exe": proc.info.get("exe") or "",
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def _matches(app: ResolvedApp, process_name: str, window_title: str) -> bool:
    process_name = process_name.lower()
    window_title = window_title.lower()
    definition = app.definition
    if definition is not None:
        if any(h in process_name for h in definition.process_hints):
            return True
        if any(h in window_title for h in definition.window_hints):
            return True
    stem = Path(app.launch_target).stem.lower()
    if stem and stem in process_name:
        return True
    return bool(app.key) and app.key in window_title


async def find_windows(app: ResolvedApp) -> list[Any]:
    """Visible top-level windows belonging to this application."""
    return [
        w
        for w in await observer.list_windows()
        if _matches(app, w.process_name, w.title)
    ]


async def is_running(app: ResolvedApp) -> tuple[bool, dict[str, Any]]:
    """Check the window list first, then the process table.

    Window evidence is stronger: a packaged app's process exists for several
    seconds before it paints anything, and "running" should mean usable.
    """
    windows = await find_windows(app)
    if windows:
        window = windows[0]
        return True, {
            "via": "window",
            "title": window.title,
            "process": window.process_name,
            "handle": window.handle,
            "window_count": len(windows),
        }

    for proc in await asyncio.to_thread(_running_processes):
        if _matches(app, proc["name"], ""):
            return True, {"via": "process", "pid": proc["pid"], "process": proc["name"]}
    return False, {}


def _focus_sync(handle: int) -> bool:
    """Bring a window forward.

    Windows blocks `SetForegroundWindow` from a process that is not already in
    the foreground. Attaching our input thread to the current foreground
    window's thread lifts that restriction, which is the documented approach —
    no privilege escalation and no injection involved.
    """
    if not _WIN32_OK:
        return False
    try:
        if win32gui.IsIconic(handle):
            win32gui.ShowWindow(handle, win32con.SW_RESTORE)

        foreground = win32gui.GetForegroundWindow()
        if foreground == handle:
            return True

        current_thread = win32api.GetCurrentThreadId()
        fg_thread, _ = win32process.GetWindowThreadProcessId(foreground) if foreground else (0, 0)

        attached = False
        if fg_thread and fg_thread != current_thread:
            try:
                win32process.AttachThreadInput(fg_thread, current_thread, True)
                attached = True
            except Exception:  # noqa: BLE001 - attachment is best-effort
                attached = False
        try:
            win32gui.ShowWindow(handle, win32con.SW_SHOW)
            win32gui.BringWindowToTop(handle)
            win32gui.SetForegroundWindow(handle)
        finally:
            if attached:
                try:
                    win32process.AttachThreadInput(fg_thread, current_thread, False)
                except Exception:  # noqa: BLE001
                    pass

        return win32gui.GetForegroundWindow() == handle
    except Exception as exc:  # noqa: BLE001 - Windows can still refuse
        log.debug("focus attempt failed: %s", exc)
        return False


def _launch_sync(app: ResolvedApp) -> None:
    """Launch without a shell. No model-supplied string reaches a command line."""
    if app.kind == "uri":
        os.startfile(app.launch_target)  # noqa: S606 - curated URI, not user input
        return
    target = Path(app.launch_target)
    if app.kind == "shortcut" or target.suffix.lower() in {".lnk", ".url"}:
        os.startfile(str(target))  # noqa: S606 - resolved Start Menu shortcut
        return
    if target.suffix.lower() == ".cmd":
        subprocess.Popen(  # noqa: S603 - resolved absolute path, list form, no shell
            [str(target)],
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return
    subprocess.Popen([str(target)], shell=False)  # noqa: S603 - resolved absolute path


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


class OpenAppParams(BaseModel):
    name: str = Field(description="Application name, e.g. 'notepad', 'chrome', 'vs code'")
    wait_seconds: float = Field(default=12.0, ge=0.5, le=60.0)

    @field_validator("name")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("application name is required")
        if len(v) > 60:
            raise ValueError("application name is unreasonably long")
        # A name is a name — never a command line.
        for bad in ("&", "|", ";", ">", "<", "`", "$(", "\n"):
            if bad in v:
                raise ValueError(f"illegal character in application name: {bad!r}")
        return v


@registry.register(
    "open_application",
    description="Launch a desktop application by name and confirm it started",
    params_model=OpenAppParams,
    permission_level=RiskLevel.SAFE,
    category="applications",
    example='open_application({"name": "notepad"})',
)
async def _open_application(params: OpenAppParams) -> ToolResult:
    async def run() -> ToolResult:
        app = resolve_application(params.name)
        if app is None:
            available = ", ".join(sorted({a.display for a in KNOWN_APPS}))
            return ToolResult.fail(
                f"Could not find an application called '{params.name}'. "
                f"Known applications include: {available}",
                searched=params.name,
            )

        already, evidence = await is_running(app)

        try:
            await asyncio.to_thread(_launch_sync, app)
        except OSError as exc:
            return ToolResult.fail(f"Failed to launch {app.display}: {exc}", app=app.to_dict())

        # Poll for a *window*, not just a process: packaged apps register a
        # process seconds before they paint anything.
        deadline = time.time() + params.wait_seconds
        running = False
        windows: list[Any] = []
        while time.time() < deadline:
            windows = await find_windows(app)
            if windows:
                running = True
                evidence = {
                    "via": "window",
                    "title": windows[0].title,
                    "process": windows[0].process_name,
                    "window_count": len(windows),
                }
                break
            await asyncio.sleep(0.4)

        if not running:
            # Fall back to process evidence for apps that never show a window.
            running, evidence = await is_running(app)

        if not running:
            return ToolResult.fail(
                f"{app.display} was launched but did not appear within "
                f"{params.wait_seconds:.0f}s",
                app=app.to_dict(),
            )

        # Bring it forward so subsequent steps act on the right window.
        focused = False
        if windows:
            focused = await asyncio.to_thread(_focus_sync, windows[0].handle)

        await asyncio.sleep(0.4)
        shot = await observer.capture()
        return ToolResult(
            success=True,
            message=f"{app.display} is running" + ("" if focused else " (could not focus)"),
            data={
                "app": app.to_dict(),
                "evidence": evidence,
                "was_already_running": already,
                "focused": focused,
            },
            evidence=shot.path,
        )

    return await timed(run)


class CloseAppParams(BaseModel):
    name: str = Field(description="Application name to close")
    force: bool = Field(default=False, description="Terminate instead of asking it to close")


@registry.register(
    "close_application",
    description="Close an application. Graceful by default; force terminates it",
    params_model=CloseAppParams,
    permission_level=RiskLevel.MODERATE,
    category="applications",
    example='close_application({"name": "notepad"})',
)
async def _close_application(params: CloseAppParams) -> ToolResult:
    async def run() -> ToolResult:
        app = resolve_application(params.name)
        if app is None:
            return ToolResult.fail(f"Unknown application '{params.name}'")

        running, _ = await is_running(app)
        if not running:
            return ToolResult(
                success=True,
                message=f"{app.display} was not running",
                data={"app": app.to_dict(), "already_closed": True},
            )

        closed_windows = 0
        if _WIN32_OK:
            for window in await find_windows(app):
                try:
                    await asyncio.to_thread(
                        win32gui.PostMessage, window.handle, win32con.WM_CLOSE, 0, 0
                    )
                    closed_windows += 1
                except Exception:  # noqa: BLE001 - window may already be gone
                    continue

        # Give the application time to tear its windows down.
        for _ in range(8):
            await asyncio.sleep(0.4)
            if not await find_windows(app):
                break

        still_running = bool(await find_windows(app))

        terminated = 0
        if still_running and params.force and _PSUTIL_OK:
            for proc in await asyncio.to_thread(_running_processes):
                if _matches(app, proc["name"], ""):
                    try:
                        psutil.Process(proc["pid"]).terminate()
                        terminated += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            await asyncio.sleep(1.0)
            still_running, _ = await is_running(app)
            still_running = bool(still_running)

        if still_running:
            return ToolResult.fail(
                f"{app.display} is still running"
                + (" (it may be prompting to save)" if not params.force else ""),
                app=app.to_dict(),
                windows_closed=closed_windows,
            )

        return ToolResult(
            success=True,
            message=f"{app.display} closed",
            data={
                "app": app.to_dict(),
                "windows_closed": closed_windows,
                "terminated": terminated,
            },
        )

    return await timed(run)


class FocusAppParams(BaseModel):
    name: str = Field(description="Application name to bring to the foreground")


@registry.register(
    "focus_application",
    description="Bring an already-running application to the foreground",
    params_model=FocusAppParams,
    permission_level=RiskLevel.SAFE,
    category="applications",
    example='focus_application({"name": "chrome"})',
)
async def _focus_application(params: FocusAppParams) -> ToolResult:
    async def run() -> ToolResult:
        app = resolve_application(params.name)
        if app is None:
            return ToolResult.fail(f"Unknown application '{params.name}'")
        windows = await find_windows(app)
        if not windows:
            return ToolResult.fail(f"{app.display} does not have an open window")

        target = windows[0]
        ok = await asyncio.to_thread(_focus_sync, target.handle)
        await asyncio.sleep(0.4)

        # Windows refuses focus changes from a background process far more often
        # than SetForegroundWindow admits, so its return value is not evidence.
        # The foreground window itself is. Reporting success here without
        # checking is how the agent ends up typing into the wrong application.
        active = await observer.active_window()
        focused = bool(active.handle == target.handle) or (
            bool(active.pid) and active.pid == target.pid
        )

        if not focused:
            return ToolResult(
                success=False,
                message=(
                    f"Could not bring {app.display} to the foreground — "
                    f"'{active.title or active.process_name or 'another window'}' still has focus"
                ),
                data={
                    "active_window": active.to_dict(),
                    "target_window": target.to_dict(),
                    "api_reported": ok,
                    "window_count": len(windows),
                },
            )

        return ToolResult(
            success=True,
            message=f"{app.display} focused",
            data={
                "active_window": active.to_dict(),
                "verified": True,
                "window_count": len(windows),
            },
        )

    return await timed(run)


class ListAppsParams(BaseModel):
    include_background: bool = Field(default=False)


@registry.register(
    "list_applications",
    description="List applications that currently have visible windows",
    params_model=ListAppsParams,
    permission_level=RiskLevel.SAFE,
    category="applications",
    example='list_applications({})',
)
async def _list_applications(params: ListAppsParams) -> ToolResult:
    async def run() -> ToolResult:
        windows = await observer.list_windows()
        apps: dict[str, dict[str, Any]] = {}
        for window in windows:
            key = window.process_name or f"pid-{window.pid}"
            entry = apps.setdefault(
                key, {"process": window.process_name, "pid": window.pid, "windows": []}
            )
            entry["windows"].append(window.title)

        data: dict[str, Any] = {"applications": list(apps.values()), "count": len(apps)}

        if params.include_background and _PSUTIL_OK:
            procs = await asyncio.to_thread(_running_processes)
            data["background_process_count"] = len(procs)

        names = ", ".join(sorted(apps)) or "none"
        return ToolResult(success=True, message=f"{len(apps)} applications: {names}", data=data)

    return await timed(run)
