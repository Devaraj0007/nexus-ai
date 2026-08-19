"""Job Research skill (phase 13, step 16).

Search job listings, extract them, deduplicate, and return structured results
plus an optional report.

**It never applies for anything.** The spec says so, and the structural reason it
cannot is worth stating: applying would mean filling and submitting a form,
which needs `browser_click` and `browser_type`. Those tools are not in this
skill's manifest, so `SkillContext` refuses them before the executor is reached.
The guarantee is enforced by the declared tool list, not by this skill choosing
to behave.

Deduplication is by normalised URL first, then by (title, company). Listings
appear on several boards under different tracking URLs, and a research result
that shows the same job six times is worse than one that shows five jobs.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse, urlunparse

from skills.base import Skill
from skills.context import SkillContext

MAX_RESULTS = 40

#: Query parameters that identify a click, not a job.
_TRACKING = re.compile(
    r"^(utm_|gclid|fbclid|ref|referrer|source|campaign|trk|tracking)", re.IGNORECASE
)


def _normalise_url(url: str) -> str:
    """Strip tracking parameters so two links to one job compare equal."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return url.strip().lower()
    if not parsed.netloc:
        return url.strip().lower()

    kept = [
        pair
        for pair in parsed.query.split("&")
        if pair and not _TRACKING.match(pair.split("=", 1)[0])
    ]
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            "",
            "&".join(sorted(kept)),
            "",
        )
    )


def _key(entry: dict[str, Any]) -> str:
    url = _normalise_url(str(entry.get("url", "")))
    if url:
        return f"url:{url}"
    title = re.sub(r"\s+", " ", str(entry.get("title", ""))).strip().lower()
    company = re.sub(r"\s+", " ", str(entry.get("company", ""))).strip().lower()
    return f"tc:{title}|{company}"


class JobResearchSkill(Skill):
    MANIFEST = {
        "name": "job-research",
        "version": "1.0.0",
        "description": (
            "Search job listings, deduplicate them and report. Never submits an application."
        ),
        "kind": "python",
        "entry_point": "skills.builtin.job_research:JobResearchSkill",
        "permissions": ["browser.read", "browser.write", "network"],
        "tools": [
            "browser_open",
            "browser_search",
            "browser_extract_results",
        ],
        "dependencies": [],
        "nexus_version": ">=1.0",
        "applications": ["chrome"],
        "limits": {"max_runtime_seconds": 240, "max_tool_calls": 16},
        "author": "Nexus",
    }

    async def run(self, ctx: SkillContext) -> dict[str, Any]:
        role = str(ctx.inputs.get("role", "")).strip()
        location = str(ctx.inputs.get("location", "")).strip()
        sites = [str(s).strip() for s in (ctx.inputs.get("sites") or []) if str(s).strip()]
        limit = max(1, min(int(ctx.inputs.get("limit", 20) or 20), MAX_RESULTS))

        if not role:
            return {
                "role": "",
                "jobs": [],
                "available": False,
                "detail": "no role was supplied",
                "applied": False,
            }

        session = await ctx.call_tool("browser_open")
        if not session:
            return {
                "role": role,
                "jobs": [],
                "available": False,
                "detail": f"the browser could not be started: {session.error}",
                "applied": False,
            }

        # One query per site, plus a general one. Each is a separate search so
        # a site that returns nothing does not poison the others.
        queries: list[str] = []
        base = f"{role} jobs" + (f" {location}" if location else "")
        queries.append(base)
        for site in sites[:3]:
            queries.append(f"{base} site:{site}")

        collected: list[dict[str, Any]] = []
        searched = 0

        for query in queries:
            if len(collected) >= limit * 2:
                break
            search = await ctx.call_tool("browser_search", query=query, engine="google")
            if not search:
                ctx.note(f"search failed for '{query}': {search.error}")
                continue
            searched += 1

            extracted = await ctx.call_tool("browser_extract_results", limit=limit)
            for entry in (extracted.data.get("results") if extracted else None) or []:
                if not isinstance(entry, dict):
                    continue
                collected.append(
                    {
                        "title": str(entry.get("title", ""))[:250],
                        "url": str(entry.get("url", ""))[:500],
                        "snippet": str(entry.get("snippet", ""))[:500],
                        "company": str(entry.get("company", ""))[:150],
                        "query": query,
                    }
                )

        # -- deduplicate ---------------------------------------------------
        seen: set[str] = set()
        jobs: list[dict[str, Any]] = []
        duplicates = 0
        for entry in collected:
            key = _key(entry)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            jobs.append(entry)

        jobs = jobs[:limit]
        ctx.note(f"{len(jobs)} unique listing(s) from {searched} search(es); {duplicates} duplicate(s)")

        report_lines = [f"# Job research: {role}" + (f" ({location})" if location else ""), ""]
        for job in jobs:
            report_lines.append(f"- **{job['title']}**" + (f" — {job['company']}" if job["company"] else ""))
            if job["url"]:
                report_lines.append(f"  <{job['url']}>")
        report = "\n".join(report_lines)

        return {
            "role": role,
            "location": location,
            "searches": searched,
            "collected": len(collected),
            "duplicates_removed": duplicates,
            "jobs": jobs,
            "sources": sorted({j["url"] for j in jobs if j["url"]}),
            "report": report,
            "available": True,
            "content_trust": "external",
            "fenced": True,
            # Stated in the output as well as enforced by the manifest.
            "applied": False,
            "detail": f"{len(jobs)} unique listing(s)",
        }

    async def verify(self, ctx: SkillContext, output: dict[str, Any]) -> dict[str, Any]:
        # An application must never have been submitted. Checked against the
        # tools actually called, not against the flag this skill set itself.
        submitting = {"browser_click", "browser_type"}
        used = {c.tool for c in ctx.tool_calls}
        if used & submitting:
            return {
                "method": "tool_audit",
                "verdict": "fail",
                "detail": f"this skill called {', '.join(sorted(used & submitting))}, which it must not",
            }

        if not output.get("available"):
            return {"method": "structured_output", "verdict": "fail",
                    "detail": output.get("detail", "the search was unavailable")}

        count = len(output.get("jobs") or [])
        if count == 0:
            return {"method": "structured_output", "verdict": "uncertain",
                    "detail": "the searches ran but returned no listings"}
        return {
            "method": "structured_output",
            "verdict": "pass",
            "detail": f"{count} unique listing(s); no application was submitted",
        }
