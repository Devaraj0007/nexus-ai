"""Nexus workflows (phase 12).

Repeatable, verified automation built on the Phase 11 foundation rather than
beside it: steps name tools from the existing registry, risk comes from
`intelligence.actions`, and execution will go through the same executor,
policy engine and verifier that a one-off task uses.

Phase 12 is being built in slices. What is present so far:

``models``
    The domain model — workflows, steps, triggers, conditions, executions,
    artifacts, and the execution state machine with explicit transitions.
``validator``
    Structural and safety validation, plus dependency-wave ordering.
``store``
    Signed definitions with every version kept, execution checkpoints, and an
    append-only history. A definition that fails its integrity check is refused.
``toolmap``
    Derives a step's risk, permissions and verification from the tool registry,
    so a definition cannot under-declare what it will do.
``engine``
    Step-at-a-time execution through `agent.executor`, checkpointing after each
    step. Dry run executes nothing; refusals are never retried; approval pauses.
``recovery``
    Deterministic failure classification. Unattended runs must not need a model
    to decide whether a retry is safe.
``concurrency``
    Which workflows may run at the same time, from declared resources.
``planner``
    Natural language to a validated definition, and natural-language edits.
    Creates; never executes.
``triggers`` / ``scheduler``
    Event sources and persistent schedules. Only registered workflows respond,
    and a missed occurrence is reported rather than fired late.
``templates``
    Seven working templates, validated against the live registry.
``notifications``
    What an unattended run needs to tell you about.
``manager``
    The lifecycle: enable, run, pause, resume, cancel, approve — plus the
    conflict, permission and concurrency gates every run passes through.

The property that holds across all of it: **no field in this model can carry
code.** A step names a registered tool and supplies typed parameters; a
condition selects from a closed set of checks. There is nowhere for an AI to
put something that gets evaluated.
"""

from __future__ import annotations

from workflows.models import (
    Artifact,
    Condition,
    ConditionCheck,
    ConditionOperator,
    ExecutionState,
    Permission,
    ResourceLimits,
    RetryPolicy,
    ScheduleKind,
    StepKind,
    StepResult,
    Trigger,
    TriggerType,
    Verification,
    Workflow,
    WorkflowExecution,
    WorkflowStatus,
    WorkflowStep,
    can_transition,
)
from workflows.concurrency import ConflictReport, Disposition, resources_of, step_resources
from workflows.engine import StepPlan, WorkflowEngine, engine, evaluate_condition
from workflows.manager import StartResult, WorkflowManager, manager
from workflows.notifications import Notification, NotificationKind, notifications
from workflows.planner import DraftResult, WorkflowDraft, explain, explain_step, planner
from workflows.recovery import Diagnosis, FailureClass, RecoveryAction, diagnose
from workflows.scheduler import ScheduleEntry, next_occurrence, scheduler
from workflows.store import ExecutionStore, WorkflowStore
from workflows.store import executions as execution_store
from workflows.store import workflows as workflow_store
from workflows.templates import TEMPLATES, Template
from workflows.toolmap import apply_contract, permissions_for, risk_for
from workflows.triggers import TriggerEvent, router
from workflows.validator import Issue, ValidationReport, execution_order, validate

__all__ = [
    "Artifact",
    "Condition",
    "ConditionCheck",
    "ConditionOperator",
    "ExecutionState",
    "Permission",
    "ResourceLimits",
    "RetryPolicy",
    "ScheduleKind",
    "StepKind",
    "StepResult",
    "Trigger",
    "TriggerType",
    "Verification",
    "Workflow",
    "WorkflowExecution",
    "WorkflowStatus",
    "WorkflowStep",
    "can_transition",
    "Issue",
    "ValidationReport",
    "execution_order",
    "validate",
    "ExecutionStore",
    "WorkflowStore",
    "execution_store",
    "workflow_store",
    "StepPlan",
    "WorkflowEngine",
    "engine",
    "evaluate_condition",
    "apply_contract",
    "permissions_for",
    "risk_for",
    "Diagnosis",
    "FailureClass",
    "RecoveryAction",
    "diagnose",
    "ConflictReport",
    "Disposition",
    "resources_of",
    "step_resources",
    "DraftResult",
    "WorkflowDraft",
    "explain",
    "explain_step",
    "planner",
    "TriggerEvent",
    "router",
    "ScheduleEntry",
    "next_occurrence",
    "scheduler",
    "TEMPLATES",
    "Template",
    "Notification",
    "NotificationKind",
    "notifications",
    "StartResult",
    "WorkflowManager",
    "manager",
]
