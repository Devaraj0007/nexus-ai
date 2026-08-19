"""Browser automation via Playwright.

Kept strictly separate from desktop automation: anything happening inside a web
page goes through the DOM, not through blind pixel clicks. PyAutoGUI is never
used to drive the browser.

Everything read out of a page is returned with `untrusted: True` so the agent
fences it before it reaches the model.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any
from urllib.parse import quote_plus, urlparse

from pydantic import BaseModel, Field, field_validator

from automation.registry import ToolResult, registry, timed
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.browser")

try:
    from playwright.async_api import Browser, BrowserContext, Page, async_playwright

    _PLAYWRIGHT_OK = True
except Exception:  # noqa: BLE001
    _PLAYWRIGHT_OK = False
    Browser = BrowserContext = Page = Any  # type: ignore[misc,assignment]

ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Hosts that must never be automated — local admin surfaces and metadata APIs.
BLOCKED_HOSTS = frozenset(
    {
        "localhost", "127.0.0.1", "0.0.0.0", "::1",
        "169.254.169.254",  # cloud metadata
        "metadata.google.internal",
    }
)

SEARCH_ENGINES = {
    "google": "https://www.google.com/search?q={q}",
    "bing": "https://www.bing.com/search?q={q}",
    "duckduckgo": "https://duckduckgo.com/?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
}


def validate_url(url: str) -> str:
    """Reject anything that is not a plain outbound http(s) URL."""
    candidate = (url or "").strip()
    if not candidate:
        raise ValueError("a URL is required")

    # A scheme without "//" — `javascript:`, `data:`, `vbscript:` — used to be
    # treated as a bare hostname and silently rewritten to
    # `https://javascript:alert(1)`. That did not execute anything, because the
    # bogus host simply failed to resolve, but it turned a hostile input into a
    # confusing DNS error instead of a refusal. Reject the scheme by name.
    scheme_match = re.match(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):", candidate)
    if scheme_match and not candidate.lower().startswith(("http://", "https://")):
        raise ValueError(
            f"scheme '{scheme_match.group(1)}' is not allowed; use http or https"
        )

    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError(f"scheme '{parsed.scheme}' is not allowed; use http or https")

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("URL has no host")
    if host in BLOCKED_HOSTS or host.endswith(".local"):
        raise ValueError(f"'{host}' is a local address and may not be automated")
    if host.startswith(("10.", "192.168.", "172.16.", "172.17.", "172.18.", "172.19.")):
        raise ValueError(f"'{host}' is a private network address and may not be automated")
    return candidate


class BrowserSession:
    """One managed browser for the whole backend."""

    def __init__(self) -> None:
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._pages: list[Any] = []
        self._active: int = 0
        self._lock = asyncio.Lock()
        self._channel: str = ""

    @property
    def running(self) -> bool:
        return self._browser is not None and self._context is not None

    @property
    def page(self) -> Any:
        live = [p for p in self._pages if not p.is_closed()]
        if not live:
            raise RuntimeError("no browser page is open")
        if len(live) != len(self._pages):
            self._pages = live
            self._active = min(self._active, len(live) - 1)
        return self._pages[min(self._active, len(self._pages) - 1)]

    async def start(self, headless: bool = False) -> dict[str, Any]:
        if not _PLAYWRIGHT_OK:
            raise RuntimeError(
                "Playwright is not installed. Run: python -m playwright install chromium"
            )
        async with self._lock:
            if self.running:
                return {"already_running": True, "channel": self._channel}

            self._playwright = await async_playwright().start()
            launch_args = {
                "headless": headless,
                "args": ["--disable-blink-features=AutomationControlled", "--start-maximized"],
            }

            # Prefer the user's real Chrome so "open Chrome" means Chrome.
            for channel in ("chrome", "msedge", ""):
                try:
                    if channel:
                        self._browser = await self._playwright.chromium.launch(
                            channel=channel, **launch_args
                        )
                    else:
                        self._browser = await self._playwright.chromium.launch(**launch_args)
                    self._channel = channel or "chromium"
                    break
                except Exception as exc:  # noqa: BLE001 - try the next channel
                    log.debug("browser channel '%s' unavailable: %s", channel or "chromium", exc)
                    continue

            if self._browser is None:
                await self._playwright.stop()
                self._playwright = None
                raise RuntimeError("no usable browser could be launched")

            self._context = await self._browser.new_context(
                viewport=None,
                accept_downloads=False,  # no drive-by downloads
            )
            self._context.set_default_timeout(20_000)
            page = await self._context.new_page()
            self._pages = [page]
            self._active = 0
            return {"already_running": False, "channel": self._channel}

    async def _alive(self) -> bool:
        """Is the handle we are holding backed by a browser that still exists?

        `running` only says we once launched one. The operator can close the
        window, Chrome can crash, and the emergency stop tears the browser down
        — in all three cases the handle survives and every later call fails with
        'context closed'. Checking liveness turns that into a clean relaunch.
        """
        if self._browser is None or self._context is None:
            return False
        try:
            if not self._browser.is_connected():
                return False
            live = [p for p in self._pages if not p.is_closed()]
            if not live:
                live = [await self._context.new_page()]
            self._pages = live
            self._active = min(self._active, len(self._pages) - 1)
            return True
        except Exception:  # noqa: BLE001 - any failure here means "not usable"
            return False

    async def require_page(self) -> Any:
        """A live page for a tool that operates on the *current* page.

        Deliberately does not launch a browser: silently opening a blank page
        and typing into it would be a confident wrong answer. Callers that
        legitimately start browsing use `ensure()` instead.
        """
        if not self.running or not await self._alive():
            raise RuntimeError(
                "the browser is not open, or it was closed — open a page first"
            )
        return self.page

    async def ensure(self) -> None:
        if self.running and await self._alive():
            return
        if self._browser is not None or self._playwright is not None:
            log.info("browser handle is stale; relaunching")
            await self.stop()  # clean up the corpse before starting again
        await self.start()

    async def new_tab(self, url: str = "") -> int:
        await self.ensure()
        page = await self._context.new_page()
        self._pages.append(page)
        self._active = len(self._pages) - 1
        if url:
            await page.goto(url, wait_until="domcontentloaded")
        return self._active

    async def switch_tab(self, index: int) -> None:
        if not 0 <= index < len(self._pages):
            raise ValueError(f"tab {index} does not exist (0-{len(self._pages) - 1})")
        self._active = index
        await self._pages[index].bring_to_front()

    async def close_tab(self, index: int | None = None) -> None:
        idx = self._active if index is None else index
        if not 0 <= idx < len(self._pages):
            raise ValueError(f"tab {idx} does not exist")
        await self._pages[idx].close()
        self._pages.pop(idx)
        self._active = max(0, min(self._active, len(self._pages) - 1))

    async def tabs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, page in enumerate(self._pages):
            try:
                out.append(
                    {"index": i, "title": await page.title(), "url": page.url, "active": i == self._active}
                )
            except Exception:  # noqa: BLE001 - page may be closing
                continue
        return out

    async def stop(self) -> None:
        async with self._lock:
            for page in self._pages:
                try:
                    await page.close()
                except Exception:  # noqa: BLE001
                    pass
            self._pages = []
            for closer in (self._context, self._browser):
                try:
                    if closer is not None:
                        await closer.close()
                except Exception:  # noqa: BLE001
                    pass
            if self._playwright is not None:
                try:
                    await self._playwright.stop()
                except Exception:  # noqa: BLE001
                    pass
            self._context = self._browser = self._playwright = None

    async def status(self) -> dict[str, Any]:
        if not self.running:
            return {"running": False, "tabs": [], "channel": ""}
        return {"running": True, "channel": self._channel, "tabs": await self.tabs()}


session = BrowserSession()


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


class OpenBrowserParams(BaseModel):
    headless: bool = Field(default=False, description="Run without a visible window")


@registry.register(
    "browser_open",
    description="Start the managed browser session",
    params_model=OpenBrowserParams,
    permission_level=RiskLevel.SAFE,
    category="browser",
    example="browser_open({})",
)
async def _browser_open(params: OpenBrowserParams) -> ToolResult:
    async def run() -> ToolResult:
        try:
            info = await session.start(headless=params.headless)
        except RuntimeError as exc:
            return ToolResult.fail(str(exc))
        return ToolResult(
            success=True,
            message=(
                f"Browser already running ({info['channel']})"
                if info["already_running"]
                else f"Launched {info['channel']}"
            ),
            data=info,
        )

    return await timed(run)


class NavigateParams(BaseModel):
    url: str = Field(description="Absolute http(s) URL")
    wait_until: str = Field(default="domcontentloaded")

    @field_validator("url")
    @classmethod
    def _valid(cls, v: str) -> str:
        return validate_url(v)


@registry.register(
    "browser_navigate",
    description="Navigate the active tab to a URL",
    params_model=NavigateParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    external=True,
    example='browser_navigate({"url": "https://www.google.com"})',
)
async def _browser_navigate(params: NavigateParams) -> ToolResult:
    async def run() -> ToolResult:
        await session.ensure()
        page = session.page
        try:
            response = await page.goto(params.url, wait_until=params.wait_until, timeout=25_000)
        except Exception as exc:  # noqa: BLE001 - network errors are recoverable
            return ToolResult.fail(f"Navigation failed: {str(exc)[:200]}")

        await asyncio.sleep(0.6)
        title = await page.title()
        return ToolResult(
            success=True,
            message=f"Loaded '{title}'",
            data={
                "url": page.url,
                "title": title,
                "status": response.status if response else None,
            },
        )

    return await timed(run)


class SearchParams(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    engine: str = Field(default="google")

    @field_validator("engine")
    @classmethod
    def _known(cls, v: str) -> str:
        engine = (v or "google").strip().lower()
        if engine not in SEARCH_ENGINES:
            raise ValueError(f"engine must be one of {', '.join(SEARCH_ENGINES)}")
        return engine


@registry.register(
    "browser_search",
    description="Run a web search and load the results page",
    params_model=SearchParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    external=True,
    example='browser_search({"query": "python interview questions", "engine": "google"})',
)
async def _browser_search(params: SearchParams) -> ToolResult:
    async def run() -> ToolResult:
        await session.ensure()
        url = SEARCH_ENGINES[params.engine].format(q=quote_plus(params.query))
        page = session.page
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=25_000)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Search navigation failed: {str(exc)[:200]}")

        await asyncio.sleep(1.0)
        title = await page.title()
        return ToolResult(
            success=True,
            message=f"Searched {params.engine} for '{params.query}'",
            data={"url": page.url, "title": title, "query": params.query, "engine": params.engine},
        )

    return await timed(run)


class ExtractResultsParams(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


@registry.register(
    "browser_extract_results",
    description="Extract the titles, links and snippets from a search results page",
    params_model=ExtractResultsParams,
    permission_level=RiskLevel.SAFE,
    category="browser",
    example='browser_extract_results({"limit": 5})',
)
async def _browser_extract_results(params: ExtractResultsParams) -> ToolResult:
    async def run() -> ToolResult:
        try:
            page = await session.require_page()
        except RuntimeError as exc:
            return ToolResult.fail(str(exc))

        # Two passes. The container selectors are tried first because they carry
        # snippets, but they are the engine's private class names and they do
        # change: measured live, every one of `div.g`, `div.MjjYud` and friends
        # matched zero nodes on a Google results page that was showing nine
        # results perfectly well. So the fallback harvests structurally —
        # heading, then the nearest outbound link — which survives a re-skin
        # because a result is a heading pointing somewhere no matter how it is
        # marked up.
        script = """
        (limit) => {
          const out = [];
          const seen = new Set();
          const internal = /google\\.[a-z.]+\\/(search|url|imgres)|bing\\.com\\/search|duckduckgo\\.com\\/\\?/i;

          const push = (title, href, snippet) => {
            if (!title || !href || out.length >= limit) return;
            if (seen.has(href) || internal.test(href)) return;
            seen.add(href);
            out.push({
              title: title.trim().slice(0, 200),
              url: href,
              snippet: (snippet || '').trim().slice(0, 400)
            });
          };

          // Pass 1: known result containers, which give us snippets too.
          const containers = [
            'div.g', 'div.MjjYud', 'li.b_algo', 'article[data-testid="result"]',
            'ytd-video-renderer', 'div[data-testid="result"]'
          ];
          for (const sel of containers) {
            for (const node of document.querySelectorAll(sel)) {
              if (out.length >= limit) break;
              const a = node.querySelector('a[href^="http"]');
              const h = node.querySelector('h1,h2,h3,#video-title');
              if (!a || !h) continue;
              push(h.innerText || h.getAttribute('title'), a.href,
                   (node.innerText || '').split('\\n').slice(1, 4).join(' '));
            }
            if (out.length >= limit) break;
          }

          // Pass 2: structural. Every engine renders a result as a heading
          // inside or beside an outbound anchor.
          if (out.length === 0) {
            for (const h of document.querySelectorAll('h1, h2, h3')) {
              if (out.length >= limit) break;
              const a = h.closest('a[href^="http"]')
                    || h.parentElement?.querySelector('a[href^="http"]')
                    || h.parentElement?.parentElement?.querySelector('a[href^="http"]');
              if (!a) continue;
              const block = h.closest('div, li, article');
              const snippet = block ? (block.innerText || '').split('\\n').slice(1, 4).join(' ') : '';
              push(h.innerText, a.href, snippet);
            }
          }

          return out;
        }
        """
        try:
            results = await page.evaluate(script, params.limit)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Could not read results: {str(exc)[:200]}")

        if not results:
            # "No results" has several very different causes, and the recovery
            # engine can only act sensibly if it is told which one.
            try:
                diagnosis = await page.evaluate(
                    """() => ({
                      consent: !!document.querySelector('form[action*="consent"], [aria-label*="Accept"], #L2AGLb'),
                      captcha: !!document.querySelector('#captcha, iframe[src*="recaptcha"], form#captcha-form'),
                      empty: document.body.innerText.trim().length < 200,
                      title: document.title.slice(0, 120)
                    })"""
                )
            except Exception:  # noqa: BLE001
                diagnosis = {}

            if diagnosis.get("consent"):
                reason = "the page is showing a cookie or consent prompt, not results"
            elif diagnosis.get("captcha"):
                reason = "the search engine is showing a CAPTCHA"
            elif diagnosis.get("empty"):
                reason = "the page has not loaded any content yet"
            else:
                reason = (
                    f"no headings with outbound links were found on '{diagnosis.get('title', '')}'"
                )
            return ToolResult.fail(f"No search results were found: {reason}", **diagnosis)

        return ToolResult(
            success=True,
            message=f"Extracted {len(results)} results",
            data={
                "results": results,
                "count": len(results),
                "source_url": page.url,
                "untrusted": True,
            },
        )

    return await timed(run)


class ExtractTextParams(BaseModel):
    selector: str = Field(default="body", max_length=200)
    max_chars: int = Field(default=6000, ge=100, le=20000)


@registry.register(
    "browser_extract_text",
    description="Read the visible text of the current page",
    params_model=ExtractTextParams,
    permission_level=RiskLevel.SAFE,
    category="browser",
    example='browser_extract_text({"selector": "body"})',
)
async def _browser_extract_text(params: ExtractTextParams) -> ToolResult:
    async def run() -> ToolResult:
        try:
            page = await session.require_page()
        except RuntimeError as exc:
            return ToolResult.fail(str(exc))
        try:
            text = await page.evaluate(
                "(sel) => { const el = document.querySelector(sel); return el ? el.innerText : ''; }",
                params.selector,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Could not read the page: {str(exc)[:200]}")

        text = (text or "").strip()
        if not text:
            return ToolResult.fail(f"No text found for selector '{params.selector}'")

        truncated = len(text) > params.max_chars
        return ToolResult(
            success=True,
            message=f"Read {min(len(text), params.max_chars)} characters from the page",
            data={
                "text": text[: params.max_chars],
                "truncated": truncated,
                "url": page.url,
                "title": await page.title(),
                "untrusted": True,
            },
        )

    return await timed(run)


class BrowserClickParams(BaseModel):
    selector: str = Field(default="", max_length=300)
    text: str = Field(default="", max_length=200, description="Click the first link/button with this text")
    index: int = Field(default=0, ge=0, le=50)


@registry.register(
    "browser_click",
    description="Click an element in the page by CSS selector or by its visible text",
    params_model=BrowserClickParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    example='browser_click({"text": "Next page"})',
)
async def _browser_click(params: BrowserClickParams) -> ToolResult:
    async def run() -> ToolResult:
        if not session.running:
            return ToolResult.fail("the browser is not open")
        if not params.selector and not params.text:
            return ToolResult.fail("provide either a selector or the visible text to click")

        page = session.page
        try:
            locator = (
                page.locator(params.selector)
                if params.selector
                else page.get_by_text(params.text, exact=False)
            )
            await locator.nth(params.index).click(timeout=10_000)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Click failed: {str(exc)[:200]}")

        await asyncio.sleep(0.8)
        return ToolResult(
            success=True,
            message=f"Clicked {'selector ' + params.selector if params.selector else repr(params.text)}",
            data={"url": page.url, "title": await page.title()},
        )

    return await timed(run)


class BrowserTypeParams(BaseModel):
    selector: str = Field(default="", max_length=300)
    text: str = Field(max_length=2000)
    press_enter: bool = Field(default=False)


@registry.register(
    "browser_type",
    description="Type into a field on the page",
    params_model=BrowserTypeParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    example='browser_type({"selector": "textarea[name=q]", "text": "hello", "press_enter": true})',
)
async def _browser_type(params: BrowserTypeParams) -> ToolResult:
    async def run() -> ToolResult:
        try:
            page = await session.require_page()
        except RuntimeError as exc:
            return ToolResult.fail(str(exc))
        selector = params.selector or "input[type=search], input[name=q], textarea[name=q], input[type=text]"
        try:
            locator = page.locator(selector).first
            await locator.fill(params.text, timeout=10_000)
            if params.press_enter:
                await locator.press("Enter")
                await page.wait_for_load_state("domcontentloaded", timeout=20_000)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Typing failed: {str(exc)[:200]}")

        await asyncio.sleep(0.6)
        return ToolResult(
            success=True,
            message=f"Typed {len(params.text)} characters into the page",
            data={"url": page.url, "title": await page.title()},
        )

    return await timed(run)


class BrowserScrollParams(BaseModel):
    amount: int = Field(default=600, ge=-5000, le=5000, description="Pixels; negative scrolls up")


@registry.register(
    "browser_scroll",
    description="Scroll the current page",
    params_model=BrowserScrollParams,
    permission_level=RiskLevel.SAFE,
    category="browser",
    example='browser_scroll({"amount": 800})',
)
async def _browser_scroll(params: BrowserScrollParams) -> ToolResult:
    async def run() -> ToolResult:
        try:
            page = await session.require_page()
        except RuntimeError as exc:
            return ToolResult.fail(str(exc))
        await page.evaluate("(y) => window.scrollBy(0, y)", params.amount)
        await asyncio.sleep(0.4)
        return ToolResult.ok(f"Scrolled {params.amount}px", amount=params.amount)

    return await timed(run)


class TabParams(BaseModel):
    index: int | None = Field(default=None, ge=0, le=50)
    url: str = Field(default="")

    @field_validator("url")
    @classmethod
    def _valid(cls, v: str) -> str:
        return validate_url(v) if v.strip() else ""


@registry.register(
    "browser_new_tab",
    description="Open a new browser tab, optionally at a URL",
    params_model=TabParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    external=True,
    example='browser_new_tab({"url": "https://example.com"})',
)
async def _browser_new_tab(params: TabParams) -> ToolResult:
    async def run() -> ToolResult:
        index = await session.new_tab(params.url)
        return ToolResult.ok(f"Opened tab {index}", index=index, tabs=await session.tabs())

    return await timed(run)


@registry.register(
    "browser_switch_tab",
    description="Switch to another browser tab by index",
    params_model=TabParams,
    permission_level=RiskLevel.SAFE,
    category="browser",
    example='browser_switch_tab({"index": 0})',
)
async def _browser_switch_tab(params: TabParams) -> ToolResult:
    async def run() -> ToolResult:
        if params.index is None:
            return ToolResult.fail("a tab index is required")
        try:
            await session.switch_tab(params.index)
        except (ValueError, RuntimeError) as exc:
            return ToolResult.fail(str(exc))
        return ToolResult.ok(f"Switched to tab {params.index}", tabs=await session.tabs())

    return await timed(run)


@registry.register(
    "browser_close_tab",
    description="Close a browser tab",
    params_model=TabParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    example='browser_close_tab({"index": 1})',
)
async def _browser_close_tab(params: TabParams) -> ToolResult:
    async def run() -> ToolResult:
        try:
            await session.close_tab(params.index)
        except (ValueError, RuntimeError) as exc:
            return ToolResult.fail(str(exc))
        return ToolResult.ok("Tab closed", tabs=await session.tabs())

    return await timed(run)


class CloseBrowserParams(BaseModel):
    pass


@registry.register(
    "browser_close",
    description="Close the managed browser session",
    params_model=CloseBrowserParams,
    permission_level=RiskLevel.MODERATE,
    category="browser",
    example="browser_close({})",
)
async def _browser_close(params: CloseBrowserParams) -> ToolResult:
    async def run() -> ToolResult:
        if not session.running:
            return ToolResult.ok("The browser was not running")
        await session.stop()
        return ToolResult.ok("Browser closed")

    return await timed(run)
