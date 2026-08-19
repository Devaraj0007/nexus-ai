"""Automation engine.

Importing this package registers every tool. Nothing else in the codebase may
add tools at runtime — the registry is fixed at import time so the security
layer always knows the complete surface.
"""

from __future__ import annotations

from automation.registry import ToolError, ToolNotFound, ToolResult, ToolSpec, registry

# Each import registers its tools as a side effect.
from automation import screen  # noqa: F401,E402
from automation import applications  # noqa: F401,E402
from automation import filesystem  # noqa: F401,E402
from automation import mouse  # noqa: F401,E402
from automation import keyboard  # noqa: F401,E402
from automation import processes  # noqa: F401,E402
from automation import browser  # noqa: F401,E402
from automation import vision_tools  # noqa: F401,E402

# Phase 16 perception tools register the same way: through the one registry,
# with the same risk floors and the same policy gate.
from perception import tools as perception_tools  # noqa: F401,E402

# Phase 18 knowledge tools: reading stored context, and starting an approved
# environment -- which opens each application through the kernel, not here.
from knowledge import tools as knowledge_tools  # noqa: F401,E402

# Phase 18 knowledge tools. Read-only by design: nothing here writes to memory,
# so a planner cannot put durable facts into the operator's context.
from knowledge import tools as knowledge_tools  # noqa: F401,E402

# Phase 18 knowledge tools: retrieval and environment resolution, read-only.
from knowledge import tools as knowledge_tools  # noqa: F401,E402

__all__ = [
    "registry",
    "ToolResult",
    "ToolError",
    "ToolNotFound",
    "ToolSpec",
    "screen",
    "applications",
    "filesystem",
    "mouse",
    "keyboard",
    "processes",
    "browser",
    "vision_tools",
    "perception_tools",
    "knowledge_tools",
]
