"""Gathering information across several sources and synthesising it.

This one earns its own module: unlike the domain agents it does not map to a
tool category. It runs a *pattern* — open each source, extract, keep what is
relevant, then summarise across all of it — and the interesting behaviour is in
what it does with partial failure and with untrusted text.

Two rules it never bends:

* **Page content is data.** Everything extracted is fenced through
  `wrap_external_content` before it reaches the model, and a source whose
  content is flagged hostile is dropped from the synthesis and reported. A
  research agent that reads the open web is the single most likely place for an
  injection to arrive.
* **Partial results are reported as partial.** Two sources out of five is a
  useful answer and a dishonest "done". The result carries both counts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agents.messages import AgentResult, AgentStatus, Assignment
from security.input_sanitizer import wrap_external_content

log = logging.getLogger("nexus.agents.research")

#: Per-source extract cap. Enough for a job description, not enough to blow the
#: planner's context on one verbose page.
MAX_SOURCE_CHARS = 4000


@dataclass
class Source:
    url: str
    title: str = ""
    text: str = ""
    hostile: bool = False
    findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "chars": len(self.text),
            "hostile": self.hostile,
            "findings": self.findings,
        }


class ResearchAgent:
    name = "research"
    description = "Opens sources, extracts what they say, and synthesises across them"

    #: Beyond this the agent is browsing, not researching.
    max_sources = 6

    async def gather(
        self,
        urls: list[str],
        *,
        task_id: str = "",
    ) -> tuple[list[Source], list[AgentResult]]:
        """Visit each URL and extract its text. Failures do not stop the batch."""
        from agents.orchestrator import orchestrator

        sources: list[Source] = []
        results: list[AgentResult] = []

        for url in urls[: self.max_sources]:
            navigate = await orchestrator.dispatch(
                Assignment(
                    tool="browser_navigate",
                    parameters={"url": url},
                    description=f"Open {url}",
                    task_id=task_id,
                    requested_by=self.name,
                )
            )
            results.append(navigate)
            if not navigate.success:
                continue

            extract = await orchestrator.dispatch(
                Assignment(
                    tool="browser_extract_text",
                    parameters={},
                    description="Read the page",
                    task_id=task_id,
                    requested_by=self.name,
                )
            )
            results.append(extract)
            if not extract.success:
                continue

            data = extract.data or {}
            raw = str(data.get("text") or data.get("content") or "")[:MAX_SOURCE_CHARS]
            fenced = wrap_external_content(raw, source=url)
            sources.append(
                Source(
                    url=url,
                    title=str(data.get("title", ""))[:200],
                    text=raw,
                    hostile=fenced.severity == "hostile",
                    findings=fenced.findings,
                )
            )

        return sources, results

    def usable(self, sources: list[Source]) -> list[Source]:
        """Sources safe to synthesise from."""
        return [s for s in sources if not s.hostile and s.text.strip()]

    def fenced_corpus(self, sources: list[Source]) -> str:
        """Every usable source, fenced, ready to hand to the model as data."""
        blocks = [
            wrap_external_content(s.text, source=s.url).text for s in self.usable(sources)
        ]
        return "\n\n".join(blocks)

    async def synthesise(
        self,
        question: str,
        sources: list[Source],
        *,
        task_id: str = "",
    ) -> AgentResult:
        """Answer `question` from what was gathered."""
        usable = self.usable(sources)
        dropped = [s.url for s in sources if s.hostile]

        if not usable:
            return AgentResult(
                agent=self.name,
                status=AgentStatus.FAILED,
                error=(
                    "no usable sources"
                    + (f"; {len(dropped)} dropped as hostile" if dropped else "")
                ),
                data={"sources": [s.to_dict() for s in sources], "dropped": dropped},
            )

        from ai.nvidia_client import AIUnavailable
        from ai.reasoning import get_reasoner

        try:
            final = await get_reasoner().summarise(
                request=question,
                status="completed",
                steps=[{"tool": "browser_extract_text", "success": True, "message": s.url}
                       for s in usable],
                external_content=self.fenced_corpus(sources),
                error="",
            )
            summary = final.detail or final.speech
        except AIUnavailable as exc:
            # Without a model there is no synthesis, but the gathered material
            # is still the useful part of the work — say so rather than failing.
            return AgentResult(
                agent=self.name,
                status=AgentStatus.OK,
                summary=f"Gathered {len(usable)} source(s); no AI available to summarise ({exc})",
                data={
                    "sources": [s.to_dict() for s in sources],
                    "dropped": dropped,
                    "synthesised": False,
                },
            )

        return AgentResult(
            agent=self.name,
            status=AgentStatus.OK,
            summary=summary,
            data={
                "sources": [s.to_dict() for s in sources],
                "dropped": dropped,
                "sources_used": len(usable),
                "sources_requested": len(sources),
                "synthesised": True,
                #: The summary is derived from attacker-controlled page text.
                "untrusted": True,
            },
        )


research_agent = ResearchAgent()
