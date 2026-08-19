"""Desktop observation.

Strategy, in priority order:

1. **UI Automation** — the Windows accessibility tree gives real control names,
   states and exact rectangles. This is the primary source of truth.
2. **Win32 window queries** — foreground window, title, owning process.
3. **Screenshots** — always captured as evidence for the user and as the input
   for the vision fallback.
4. **OCR** — optional; only used when Tesseract is actually installed.

Nothing here decides policy; it only reports what is true right now.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from app.config import settings
from automation.registry import ToolResult, registry, timed
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.screen")

# --- optional / platform-specific imports -----------------------------------
try:
    import mss  # type: ignore

    _MSS_OK = True
except Exception:  # noqa: BLE001
    _MSS_OK = False

try:
    import win32gui  # type: ignore
    import win32process  # type: ignore

    _WIN32_OK = True
except Exception:  # noqa: BLE001
    _WIN32_OK = False

try:
    import psutil  # type: ignore

    _PSUTIL_OK = True
except Exception:  # noqa: BLE001
    _PSUTIL_OK = False

try:
    import uiautomation as auto  # type: ignore

    _UIA_OK = True
except Exception:  # noqa: BLE001
    _UIA_OK = False

_OCR_CHECKED = False
_OCR_OK = False


def _ocr_available() -> bool:
    global _OCR_CHECKED, _OCR_OK
    if _OCR_CHECKED:
        return _OCR_OK
    _OCR_CHECKED = True
    if not settings.ocr_enabled:
        _OCR_OK = False
        return False
    try:
        import pytesseract  # type: ignore

        pytesseract.get_tesseract_version()
        _OCR_OK = True
    except Exception:  # noqa: BLE001 - Tesseract binary usually absent
        _OCR_OK = False
    return _OCR_OK


# --------------------------------------------------------------------------


@dataclass
class WindowInfo:
    handle: int = 0
    title: str = ""
    process_name: str = ""
    pid: int = 0
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    class_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "handle": self.handle,
            "title": self.title,
            "process_name": self.process_name,
            "pid": self.pid,
            "rect": list(self.rect),
            "class_name": self.class_name,
        }


@dataclass
class Screenshot:
    path: str
    width: int
    height: int
    taken_at: str
    b64: str = field(default="", repr=False)

    def to_dict(self, include_b64: bool = False) -> dict[str, Any]:
        out = {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "taken_at": self.taken_at,
        }
        if include_b64:
            out["b64"] = self.b64
        return out


@dataclass
class Observation:
    """A single snapshot of desktop state."""

    active_window: WindowInfo
    windows: list[WindowInfo]
    screenshot: Screenshot | None = None
    ui_elements: list[dict[str, Any]] = field(default_factory=list)
    ocr_text: str = ""
    source: str = "uia"
    captured_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_window": self.active_window.to_dict(),
            "window_count": len(self.windows),
            "windows": [w.to_dict() for w in self.windows[:20]],
            "screenshot": self.screenshot.to_dict() if self.screenshot else None,
            "ui_elements": self.ui_elements[:40],
            "ocr_text": self.ocr_text[:2000],
            "source": self.source,
        }

    def summary(self) -> str:
        aw = self.active_window
        parts = [f"Foreground: {aw.process_name or 'unknown'} — '{aw.title or 'untitled'}'"]
        if self.ui_elements:
            names = [e.get("name", "") for e in self.ui_elements[:8] if e.get("name")]
            if names:
                parts.append("Visible controls: " + ", ".join(names))
        if self.ocr_text:
            parts.append("Screen text: " + self.ocr_text[:300].replace("\n", " "))
        return " | ".join(parts)


class ScreenObserver:
    """Thread-safe-ish facade; all blocking work is pushed to a worker thread."""

    def __init__(self) -> None:
        self._last: Observation | None = None
        self._shot_count = 0

    # -- screenshots ----------------------------------------------------
    def _capture_sync(
        self, region: tuple[int, int, int, int] | None = None, *, save: bool = True
    ) -> Screenshot:
        if not _MSS_OK:
            raise RuntimeError("mss is not available; cannot capture the screen")

        try:
            with mss.mss() as sct:
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                if region:
                    left, top, right, bottom = region
                    monitor = {
                        "left": int(left),
                        "top": int(top),
                        "width": max(1, int(right - left)),
                        "height": max(1, int(bottom - top)),
                    }
                raw = sct.grab(monitor)
                image = Image.frombytes("RGB", raw.size, raw.rgb)
        except (PermissionError, OSError) as exc:
            log.warning("Screen capture denied (BitBlt): %s. "
                        "Try running Nexus as Administrator.", exc)
            raise

        full_w, full_h = image.size
        scale = max(0.1, min(1.0, settings.screenshot_scale))
        if scale < 1.0:
            image = image.resize(
                (max(1, int(full_w * scale)), max(1, int(full_h * scale))),
                Image.Resampling.LANCZOS,
            )

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        path = settings.screenshot_dir / f"shot-{stamp}.jpg"

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=72, optimize=True)
        data = buffer.getvalue()

        if save:
            path.write_bytes(data)
            self._shot_count += 1
            if self._shot_count % 20 == 0:
                self._prune()

        return Screenshot(
            path=str(path) if save else "",
            width=full_w,
            height=full_h,
            taken_at=datetime.now().isoformat(timespec="seconds"),
            b64=base64.b64encode(data).decode("ascii"),
        )

    def _prune(self) -> None:
        """Keep the screenshot directory bounded."""
        try:
            shots = sorted(
                settings.screenshot_dir.glob("shot-*.jpg"), key=lambda p: p.stat().st_mtime
            )
            for old in shots[: max(0, len(shots) - settings.screenshot_retention)]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    async def capture(
        self, region: tuple[int, int, int, int] | None = None, *, save: bool = True
    ) -> Screenshot:
        return await asyncio.to_thread(self._capture_sync, region, save=save)

    # -- windows --------------------------------------------------------
    def _window_from_handle(self, hwnd: int) -> WindowInfo:
        info = WindowInfo(handle=int(hwnd))
        if not _WIN32_OK:
            return info
        try:
            info.title = win32gui.GetWindowText(hwnd) or ""
            info.class_name = win32gui.GetClassName(hwnd) or ""
            info.rect = tuple(win32gui.GetWindowRect(hwnd))  # type: ignore[assignment]
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            info.pid = int(pid)
            if _PSUTIL_OK and pid:
                try:
                    info.process_name = psutil.Process(pid).name()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    info.process_name = ""
        except Exception:  # noqa: BLE001 - window may vanish mid-query
            pass
        return info

    def _active_window_sync(self) -> WindowInfo:
        if not _WIN32_OK:
            return WindowInfo()
        try:
            return self._window_from_handle(win32gui.GetForegroundWindow())
        except Exception:  # noqa: BLE001
            return WindowInfo()

    async def active_window(self) -> WindowInfo:
        return await asyncio.to_thread(self._active_window_sync)

    def _list_windows_sync(self, visible_only: bool = True) -> list[WindowInfo]:
        if not _WIN32_OK:
            return []
        found: list[WindowInfo] = []

        def callback(hwnd: int, _: Any) -> bool:
            try:
                if visible_only and not win32gui.IsWindowVisible(hwnd):
                    return True
                title = win32gui.GetWindowText(hwnd)
                if not title or not title.strip():
                    return True
                found.append(self._window_from_handle(hwnd))
            except Exception:  # noqa: BLE001
                pass
            return True

        try:
            win32gui.EnumWindows(callback, None)
        except Exception:  # noqa: BLE001
            pass
        return found

    async def list_windows(self, visible_only: bool = True) -> list[WindowInfo]:
        return await asyncio.to_thread(self._list_windows_sync, visible_only)

    # -- UI Automation ---------------------------------------------------
    def _ui_tree_sync(self, max_elements: int = 40, max_depth: int = 4) -> list[dict[str, Any]]:
        """Walk the accessibility tree of the foreground window."""
        if not _UIA_OK:
            return []
        elements: list[dict[str, Any]] = []
        try:
            with auto.UIAutomationInitializerInThread(debug=False):
                window = auto.GetForegroundControl()
                if window is None:
                    return []

                def walk(node: Any, depth: int) -> None:
                    if len(elements) >= max_elements or depth > max_depth:
                        return
                    try:
                        children = node.GetChildren()
                    except Exception:  # noqa: BLE001
                        return
                    for child in children:
                        if len(elements) >= max_elements:
                            return
                        try:
                            name = (child.Name or "").strip()
                            ctype = child.ControlTypeName
                            rect = child.BoundingRectangle
                            if name or ctype in {"EditControl", "ButtonControl"}:
                                elements.append(
                                    {
                                        "name": name[:120],
                                        "type": ctype,
                                        "automation_id": (child.AutomationId or "")[:60],
                                        "enabled": bool(child.IsEnabled),
                                        "rect": [
                                            int(rect.left),
                                            int(rect.top),
                                            int(rect.right),
                                            int(rect.bottom),
                                        ],
                                        "center": [
                                            int((rect.left + rect.right) / 2),
                                            int((rect.top + rect.bottom) / 2),
                                        ],
                                        "depth": depth,
                                    }
                                )
                        except Exception:  # noqa: BLE001
                            continue
                        walk(child, depth + 1)

                walk(window, 1)
        except Exception as exc:  # noqa: BLE001 - UIA is flaky on some apps
            log.debug("UIA walk failed: %s", exc)
        return elements

    async def ui_tree(self, max_elements: int = 40) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._ui_tree_sync, max_elements)

    def _find_element_sync(
        self, name: str, control_type: str = "", timeout: float = 3.0
    ) -> dict[str, Any] | None:
        if not _UIA_OK:
            return None
        target = name.strip().lower()
        deadline = time.time() + timeout
        while time.time() < deadline:
            for element in self._ui_tree_sync(max_elements=200, max_depth=8):
                if control_type and element["type"].lower() != control_type.lower():
                    continue
                if target and target in element["name"].lower():
                    return element
            time.sleep(0.3)
        return None

    async def find_element(
        self, name: str, control_type: str = "", timeout: float = 3.0
    ) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._find_element_sync, name, control_type, timeout)

    # -- OCR ---------------------------------------------------------------
    def _ocr_sync(self, image_path: str) -> str:
        if not _ocr_available():
            return ""
        try:
            import pytesseract  # type: ignore

            with Image.open(image_path) as img:
                return pytesseract.image_to_string(img)[:4000]
        except Exception as exc:  # noqa: BLE001
            log.debug("OCR failed: %s", exc)
            return ""

    async def ocr(self, image_path: str) -> str:
        return await asyncio.to_thread(self._ocr_sync, image_path)

    # -- composite ----------------------------------------------------------
    async def observe(
        self,
        *,
        with_screenshot: bool = True,
        with_ui_tree: bool = True,
        with_ocr: bool = False,
    ) -> Observation:
        active = await self.active_window()
        windows = await self.list_windows()

        shot: Screenshot | None = None
        if with_screenshot:
            try:
                shot = await self.capture()
            except Exception:  # noqa: BLE001 - degrade gracefully
                log.warning(
                    "Screenshot capture failed (permission denied?). "
                    "Observation continues without a screenshot. "
                    "Restart Nexus as Administrator to enable screen capture."
                )

        elements = await self.ui_tree() if with_ui_tree else []
        text = ""
        if with_ocr and shot is not None:
            text = await self.ocr(shot.path)

        obs = Observation(
            active_window=active,
            windows=windows,
            screenshot=shot,
            ui_elements=elements,
            ocr_text=text,
            source="uia" if elements else "win32",
        )
        self._last = obs
        return obs

    @property
    def last(self) -> Observation | None:
        return self._last

    @property
    def capabilities(self) -> dict[str, bool]:
        return {
            "screenshot": _MSS_OK,
            "win32": _WIN32_OK,
            "ui_automation": _UIA_OK,
            "process_info": _PSUTIL_OK,
            "ocr": _ocr_available(),
        }


observer = ScreenObserver()


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


class ScreenshotParams(BaseModel):
    region: list[int] | None = Field(
        default=None, description="Optional [left, top, right, bottom] crop"
    )


@registry.register(
    "take_screenshot",
    description="Capture the current screen and save it as evidence",
    params_model=ScreenshotParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='take_screenshot({})',
)
async def _take_screenshot(params: ScreenshotParams) -> ToolResult:
    async def run() -> ToolResult:
        region = tuple(params.region) if params.region and len(params.region) == 4 else None
        try:
            shot = await observer.capture(region)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(
                f"Screen capture failed: {exc}. "
                "Try restarting Nexus as Administrator (right-click start_nexus.bat → Run as administrator)."
            )
        return ToolResult(
            success=True,
            message=f"Screenshot captured ({shot.width}x{shot.height})",
            data=shot.to_dict(),
            evidence=shot.path,
        )

    return await timed(run)


class ObserveParams(BaseModel):
    include_ocr: bool = Field(default=False, description="Also run OCR over the screen")


@registry.register(
    "observe_screen",
    description="Read the desktop state: foreground window, open windows and visible UI controls",
    params_model=ObserveParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='observe_screen({"include_ocr": false})',
)
async def _observe_screen(params: ObserveParams) -> ToolResult:
    async def run() -> ToolResult:
        obs = await observer.observe(with_ocr=params.include_ocr)
        return ToolResult(
            success=True,
            message=obs.summary(),
            data=obs.to_dict(),
            evidence=obs.screenshot.path if obs.screenshot else None,
        )

    return await timed(run)


class FindElementParams(BaseModel):
    name: str = Field(description="Visible text or accessible name of the control")
    control_type: str = Field(default="", description="e.g. ButtonControl, EditControl")
    timeout: float = Field(default=3.0, ge=0.1, le=30.0)


@registry.register(
    "find_ui_element",
    description="Locate a control in the foreground window via the accessibility tree",
    params_model=FindElementParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='find_ui_element({"name": "Save", "control_type": "ButtonControl"})',
)
async def _find_ui_element(params: FindElementParams) -> ToolResult:
    """Kept as the exact-control lookup, but resolved through the shared
    detector so there is one matching implementation rather than two that
    disagree. `find_text` / `find_button` / `find_input` are the friendlier
    shapes over the same code."""

    async def run() -> ToolResult:
        # Imported here: vision imports automation.screen, so a module-level
        # import would be circular.
        from vision.element_detector import detector
        from vision.schemas import kind_for

        kind = kind_for(params.control_type) if params.control_type else None
        element = await detector.find(params.name, kind=kind)
        if element is None:
            return ToolResult.fail(
                f"No control matching '{params.name}' was found in the foreground window"
            )
        return ToolResult(
            success=True,
            message=f"Found {element.kind.value} '{element.text}' at {element.center}",
            data=element.to_dict(),
        )

    return await timed(run)


class WaitWindowParams(BaseModel):
    title_contains: str = Field(description="Substring to look for in the window title")
    timeout: float = Field(default=10.0, ge=0.5, le=120.0)


@registry.register(
    "wait_for_window",
    description="Wait until a window whose title contains the given text appears",
    params_model=WaitWindowParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='wait_for_window({"title_contains": "Notepad", "timeout": 10})',
)
async def _wait_for_window(params: WaitWindowParams) -> ToolResult:
    async def run() -> ToolResult:
        needle = params.title_contains.lower()
        deadline = time.time() + params.timeout
        while time.time() < deadline:
            for window in await observer.list_windows():
                if needle in window.title.lower():
                    return ToolResult(
                        success=True,
                        message=f"Window '{window.title}' is present",
                        data=window.to_dict(),
                    )
            await asyncio.sleep(0.4)
        return ToolResult.fail(
            f"No window containing '{params.title_contains}' appeared within {params.timeout}s"
        )

    return await timed(run)
