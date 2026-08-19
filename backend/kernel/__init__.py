"""The Nexus Intelligence Kernel (phase 15).

The one orchestration layer every execution goes through. Import `kernel` and
call `execute()` or `submit()`; everything else in this package is the pipeline
it runs.
"""

from __future__ import annotations

from kernel.core import NexusKernel, kernel
from kernel.models import (
    ActionResult,
    ActionStatus,
    CapabilityResolution,
    ExecutionKind,
    ExecutionStatus,
    InvalidTransition,
    KernelError,
    KernelExecutionContext,
    KernelLimits,
    KernelPlan,
    KernelPlanStep,
    KernelResult,
    KernelState,
    Provider,
    VerificationState,
    may_transition,
)

__all__ = [
    "ActionResult",
    "ActionStatus",
    "CapabilityResolution",
    "ExecutionKind",
    "ExecutionStatus",
    "InvalidTransition",
    "KernelError",
    "KernelExecutionContext",
    "KernelLimits",
    "KernelPlan",
    "KernelPlanStep",
    "KernelResult",
    "KernelState",
    "NexusKernel",
    "Provider",
    "VerificationState",
    "kernel",
    "may_transition",
]
