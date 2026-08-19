"""Specialist agents.

A "specialist" here is a bounded router, not an autonomous process. It knows a
domain (the browser, the filesystem, the screen), it knows which registered
tools belong to that domain, and it knows what to try when its first approach
fails. That is the whole of its authority.

What a specialist explicitly does **not** have:

* its own path to the operating system — every action goes through
  `agent.executor`, the same one the single-agent runtime uses, so the policy
  engine, permission broker and audit log see identical traffic;
* the ability to invent a tool, or to call one outside its domain;
* free-form conversation with another agent. Agents exchange
  `Assignment` and `AgentResult` (see `agents.messages`) and nothing else.

The orchestrator picks a specialist and, if it fails, picks the next one. That
is the extent of the "multi-agent" behaviour, deliberately: a mesh of agents
negotiating with each other would put an unreviewable planner between the user
and the executor.
"""

from __future__ import annotations

from agents.messages import Assignment, AgentResult, AgentStatus
from agents.base import Agent, ToolAgent
from agents.orchestrator import orchestrator
from agents.specialists import SPECIALISTS, specialist_for

__all__ = [
    "Agent",
    "ToolAgent",
    "Assignment",
    "AgentResult",
    "AgentStatus",
    "orchestrator",
    "SPECIALISTS",
    "specialist_for",
]
