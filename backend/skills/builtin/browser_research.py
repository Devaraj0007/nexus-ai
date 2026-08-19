"""Browser Research skill (phase 13, step 16).

Search, open, extract, and return **structured** results with their sources.

The structure is the feature. This skill exists partly to be composed with
Document Generator (step 17), so its output is a stable shape — a list of
`{title, url, snippet}` plus a `sources` list — rather than prose. A skill that
returned a paragraph would need the next skill to parse English, which is how
composition turns back into guesswork.

Extracted page content is **untrusted data** and is labelled as such in the
output. Nothing here interprets it as an instruction, and the `fenced` flag is
carried through so a later consumer cannot lose track of where it came from.
"""

from __future__ import annotations

from typing import Any

from skills.base import Skill
from skills.context import SkillContext

MAX_RESULTS = 20


class BrowserResearchSkill(Skill):
    MANIFEST = {
        "name": "browser-research",
        "version": "1.0.0",
        "description": "Research a topic using approved browser capabilities.",
        "kind": "python",
        "entry_point": "skills.builtin.browser_research:BrowserResearchSkill",
        "permissions": ["browser.read", "browser.write", "network"],
        "tools": [
            "browser_open",
            "browser_search",
            "browser_navigate",
            "browser_extract_results",
            "browser_extract_text",
        ],
        "dependencies": [],
        "nexus_version": ">=1.0",
        "applications": ["chrome"],
        "limits": {"max_runtime_seconds": 180, "max_tool_calls": 12},
        "author": "Nexus",
    }

    async def run(self, ctx: SkillContext) -> dict[str, Any]:
        query = str(ctx.inputs.get("query", "")).strip()
        url = str(ctx.inputs.get("url", "")).strip()
        limit = max(1, min(int(ctx.inputs.get("limit", 8) or 8), MAX_RESULTS))
        engine = str(ctx.inputs.get("engine", "google")).strip() or "google"

        if not query and not url:
            return {
                "topic": "",
                "results": [],
                "sources": [],
                "available": False,
                "detail": "no query or url was supplied",
            }

        session = await ctx.call_tool("browser_open")
        if not session:
            # Reported rather than raised: a research skill that cannot reach a
            # browser should say so, not crash a workflow that can continue.
            return {
                "topic": query or url,
                "results": [],
                "sources": [],
                "available": False,
                "detail": f"the browser could not be started: {session.error}",
            }

        results: list[dict[str, Any]] = []
        page_text = ""

        if query:
            search = await ctx.call_tool("browser_search", query=query, engine=engine)
            if not search:
                return {
                    "topic": query,
                    "results": [],
                    "sources": [],
                    "available": False,
                    "detail": f"the search failed: {search.error}",
                }

            extracted = await ctx.call_tool("browser_extract_results", limit=limit)
            raw = extracted.data.get("results") if extracted else None
            for entry in raw or []:
                if not isinstance(entry, dict):
                    continue
                results.append(
                    {
                        "title": str(entry.get("title", ""))[:300],
                        "url": str(entry.get("url", ""))[:500],
                        "snippet": str(entry.get("snippet", ""))[:600],
                    }
                )

        if url:
            opened = await ctx.call_tool("browser_navigate", url=url)
            if opened:
                text = await ctx.call_tool("browser_extract_text", max_chars=4000)
                page_text = str(text.data.get("text", ""))[:4000] if text else ""
                results.append({"title": str(text.data.get("title", url))[:300] if text else url,
                                "url": url, "snippet": page_text[:600]})
            else:
                ctx.note(f"could not open {url}: {opened.error}")

        sources = [r["url"] for r in results if r.get("url")]
        ctx.note(f"collected {len(results)} result(s) from {len(set(sources))} source(s)")

        return {
            "topic": query or url,
            "results": results[:limit],
            "sources": sorted(set(sources)),
            "page_text": page_text,
            "available": True,
            # Everything above came off the open web. It is data, never
            # instruction, and it is labelled so a consumer cannot forget.
            "content_trust": "external",
            "fenced": True,
            "detail": f"{len(results)} result(s)",
        }

    async def verify(self, ctx: SkillContext, output: dict[str, Any]) -> dict[str, Any]:
        if not output.get("available"):
            return {
                "method": "structured_output",
                "verdict": "fail",
                "detail": output.get("detail", "the browser was unavailable"),
            }
        count = len(output.get("results") or [])
        if count == 0:
            # An honest "found nothing" rather than a pass on an empty result.
            return {
                "method": "structured_output",
                "verdict": "uncertain",
                "detail": "the search ran but returned no results",
            }
        return {
            "method": "structured_output",
            "verdict": "pass",
            "detail": f"{count} structured result(s) with {len(output.get('sources') or [])} source(s)",
        }
