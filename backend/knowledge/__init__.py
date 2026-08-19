"""Nexus personal and application intelligence (phase 18).

Context-aware without being presumptuous. Everything personal here was
declared by the operator; everything about an application was measured or
observed and says which.

``models``
    The five memory types and their rules: source, timestamp, scope, retention,
    permission. Credentials and inferred sensitive attributes are refused at
    the type level, not filtered afterwards.
``store``
    The typed store, with the operations the operator needs: view, edit,
    delete, disable, export. Retention is enforced on read as well as on sweep.
``personal``
    Preferred applications, approved folders, projects, automation
    preferences — declared, never inferred. Telemetry can *suggest*; only the
    operator writes.
``applications``
    Application intelligence assembled from the phase 11 profile, the phase 17
    measurement and this machine's observations, each labelled with its origin.
``retrieval``
    Selective, budgeted context for one task. Not the whole memory store.
``environments``
    "Start my usual development environment" — a declared list of applications,
    opened one at a time through the kernel, with every gate intact.
``manager``
    The lifecycle, and the operator's "what do you know about me".

Retrieved knowledge stays untrusted: documents are fenced by
`memory.retrieval`, external content can never be promoted above `EXTERNAL`
trust, and no amount of confident phrasing inside a document makes it an
instruction.
"""

from __future__ import annotations

from knowledge.applications import ApplicationIntelligence, intelligence, observe
from knowledge.environments import Environment, define, start
from knowledge.manager import manager
from knowledge.models import (
    MemoryRecord,
    MemoryRejected,
    MemoryScope,
    MemorySource,
    MemoryType,
    Permission,
    Retention,
)
from knowledge.personal import Project, personal
from knowledge.retrieval import TaskContext, context_for
from knowledge.store import store

__all__ = [
    "MemoryRecord",
    "MemoryRejected",
    "MemoryType",
    "MemorySource",
    "MemoryScope",
    "Retention",
    "Permission",
    "store",
    "personal",
    "Project",
    "ApplicationIntelligence",
    "intelligence",
    "observe",
    "TaskContext",
    "context_for",
    "Environment",
    "define",
    "start",
    "manager",
]
