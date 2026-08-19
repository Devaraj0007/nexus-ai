"""The knowledge lifecycle (phase 18).

One object the API and the kernel talk to, so no caller has to know which of
the five sub-modules owns a given fact.

`startup` sweeps expired records — retention that only applies while the
process happens to be running is not retention — and reports what is stored.
Nothing is inferred, learned or written at startup.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("nexus.knowledge")


class KnowledgeManager:
    """Personal context, application intelligence, memory control."""

    # -- inspection -----------------------------------------------------
    def status(self) -> dict[str, Any]:
        from knowledge.environments import all_environments
        from knowledge.personal import personal
        from knowledge.store import store

        return {
            "memory": store.summary(),
            "personal": personal.snapshot(),
            "environments": [e.to_dict() for e in all_environments()],
        }

    def everything_known(self) -> dict[str, Any]:
        """The operator's "what do you know about me", in full."""
        from knowledge.applications import catalogue
        from knowledge.personal import personal
        from knowledge.store import store

        return {
            "personal": personal.snapshot(),
            "applications": catalogue(),
            "records": store.export(),
        }

    # -- control ---------------------------------------------------------
    def forget(self, record_id: str) -> bool:
        from knowledge.store import store

        return store.delete(record_id)

    def forget_everything(self) -> dict[str, Any]:
        """Delete every phase 18 record. Does not touch the RAG store, which
        has its own deletion path, or the audit log, which is a security record
        rather than knowledge about the operator."""
        from knowledge.store import store

        removed = store.clear()
        return {
            "removed": removed,
            "note": (
                "indexed documents are deleted through the knowledge store's own "
                "endpoint; the audit log is a security record and is not memory "
                "about you"
            ),
        }

    def export(self) -> dict[str, Any]:
        from knowledge.store import store

        return store.export()

    # -- lifecycle -------------------------------------------------------
    def startup(self) -> dict[str, Any]:
        from knowledge.store import store

        swept = store.sweep()
        summary = store.summary()
        if swept:
            log.info("swept %d expired knowledge record(s)", swept)
        return {"swept": swept, "records": summary["total"], "summary": summary}


manager = KnowledgeManager()
