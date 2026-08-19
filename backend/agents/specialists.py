"""The specialists, defined as domains rather than as classes.

Phase 8.1 lists a file per agent. Four of them — desktop, browser, vision, file
— would have been the same class with a different tool set and a different
timeout, so they are configurations here instead. A `browser_agent.py`
containing nothing but a tool list is a file that has to be kept in sync with
the registry without ever earning its own behaviour.

The two that *do* differ in behaviour keep their own modules:
`research_agent` synthesises across sources, `verification_agent` judges an
outcome rather than producing one.

Domains are derived from the registry's own categories where possible, so
registering a new tool puts it in a specialist's hands automatically instead of
silently belonging to nobody.
"""

from __future__ import annotations

from agents.base import ToolAgent

#: Browser work is slow: a page load plus extraction can legitimately take a
#: while, so this domain gets a longer clock than the desktop one.
BROWSER_TIMEOUT = 120.0
DESKTOP_TIMEOUT = 60.0
VISION_TIMEOUT = 45.0
FILE_TIMEOUT = 30.0


def _tools_in(*categories: str) -> set[str]:
    """Every registered tool in these categories."""
    from automation.registry import registry

    wanted = set(categories)
    return {spec.name for spec in registry.all() if spec.category in wanted}


def _tools_named(*names: str) -> set[str]:
    from automation.registry import registry

    return {n for n in names if registry.has(n)}


def build_specialists() -> dict[str, ToolAgent]:
    """Construct the specialists against the live registry.

    A function rather than module-level constants: the registry is populated by
    importing `automation`, and building at import time would race that.
    """
    browser = ToolAgent(
        name="browser",
        description="Navigation, search and extraction in the managed browser",
        tools=_tools_in("browser"),
        timeout_seconds=BROWSER_TIMEOUT,
    )
    desktop = ToolAgent(
        name="desktop",
        description="Applications, windows, keyboard and mouse",
        tools=_tools_in("applications", "input", "system", "processes"),
        timeout_seconds=DESKTOP_TIMEOUT,
    )
    vision = ToolAgent(
        name="vision",
        description="Screen capture, element detection and OCR",
        tools=_tools_in("observation", "screen", "vision"),
        timeout_seconds=VISION_TIMEOUT,
    )
    files = ToolAgent(
        name="file",
        description="Safe filesystem operations",
        tools=_tools_in("filesystem"),
        timeout_seconds=FILE_TIMEOUT,
    )

    agents = {a.name: a for a in (browser, desktop, vision, files)}

    # Anything the categories missed still needs an owner, or the orchestrator
    # would refuse a perfectly valid registered tool.
    from automation.registry import registry

    claimed = {tool for agent in agents.values() for tool in agent.tools}
    unclaimed = {spec.name for spec in registry.all()} - claimed
    if unclaimed:
        agents["general"] = ToolAgent(
            name="general",
            description="Registered tools outside any specialist domain",
            tools=unclaimed,
            timeout_seconds=DESKTOP_TIMEOUT,
        )

    return agents


SPECIALISTS: dict[str, ToolAgent] = {}


def load() -> dict[str, ToolAgent]:
    """Build the specialists once, on first use."""
    global SPECIALISTS
    if not SPECIALISTS:
        SPECIALISTS = build_specialists()
    return SPECIALISTS


def reload() -> dict[str, ToolAgent]:
    """Rebuild against the current registry (tests, and tool changes)."""
    global SPECIALISTS
    SPECIALISTS = {}
    return load()


def specialist_for(tool: str) -> ToolAgent | None:
    """Which specialist owns this tool, if any."""
    for agent in load().values():
        if agent.owns(tool):
            return agent
    return None


def coverage() -> dict[str, list[str]]:
    """Tool names per specialist. Used by the API and by the coverage test that
    proves no registered tool is orphaned."""
    return {name: sorted(agent.tools) for name, agent in load().items()}
