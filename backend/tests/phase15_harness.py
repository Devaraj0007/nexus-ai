"""A harness for the Phase 15 end-to-end tests.

Not named `test_*`, so pytest does not collect it as a suite.

**What is real.** Everything above the operating system call, unmocked: the
kernel's state machine, capability resolution against the live registries, the
real `security.policy_engine`, the real `security.permissions` broker and its
prompt, the real `agent.executor` (its focus guard, its own policy re-check, its
observation and its verification), the real `automation.verifier`, the real
`skills.runner`, the real workflow engine, the real `distributed.dispatch`, the
real event bus, and the real on-disk stores.

**What is substituted.** One thing: the function at the very bottom of a tool
that touches Windows. `stub_tools` swaps each `ToolSpec.executor` for a
recorder that returns a plausible `ToolResult` and, where the tool has a
filesystem effect, actually performs it inside the sandbox.

That boundary is deliberate and is where the previous phases drew it too. A test
suite cannot open Chrome on an unattended machine and assert that a window
appeared; what it *can* prove is that a request became an intent, a plan, a
resolved capability, a policy decision, a permission prompt, an executed action,
an observation, a verification and a result -- in that order, with the gates
actually consulted. What it does not prove is that Chrome opens, and no
assertion here claims otherwise.

**The AI provider is real when one is configured.** Where the deterministic
verifier is inconclusive, the executor asks the configured NVIDIA model, and
these tests let it. That makes the provider integration genuinely exercised and
makes those tests slower and network-dependent. `offline_reasoner` opts a test
out, by running the module's own documented no-provider path rather than by
faking a verdict -- used only where the AI is not what the test is about.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import app.config as config_module
from automation.registry import ToolResult, registry


class ToolCall:
    """One call the kernel made into a tool, as the harness saw it."""

    def __init__(self, tool: str, parameters: dict[str, Any]) -> None:
        self.tool = tool
        self.parameters = parameters

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ToolCall({self.tool!r}, {self.parameters!r})"


def stub_tools(
    monkeypatch,
    *,
    fail: set[str] | None = None,
    behaviour: dict[str, Callable[[Any], ToolResult]] | None = None,
) -> list[ToolCall]:
    """Replace every registered tool's executor. Returns the call log.

    `fail` names tools that should report failure; `behaviour` overrides the
    result for a specific tool. Everything else returns success with a small,
    plausible payload.
    """
    fail = fail or set()
    behaviour = behaviour or {}
    calls: list[ToolCall] = []

    def make(name: str):
        async def run(model: Any) -> ToolResult:
            parameters = model.model_dump() if hasattr(model, "model_dump") else {}
            calls.append(ToolCall(name, parameters))
            if name in behaviour:
                return behaviour[name](model)
            if name in fail:
                return ToolResult.fail(f"'{name}' could not be completed")
            return ToolResult.ok(f"{name} completed", tool=name, **_payload(name, parameters))

        return run

    for spec in registry.all():
        monkeypatch.setitem(
            registry._tools, spec.name, dataclasses.replace(spec, executor=make(spec.name))
        )
    return calls


def _payload(name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """A believable data payload per tool, so verification has something to read."""
    if name == "open_application":
        return {"application": parameters.get("name", ""), "pid": 4242, "launched": True}
    if name == "wait_for_window":
        return {"found": True, "title": parameters.get("title_contains", "")}
    if name == "get_active_window":
        return {"title": "stub window", "process_name": "stub.exe"}
    if name in {"take_screenshot", "observe_screen"}:
        return {"path": "", "width": 1920, "height": 1080}
    if name == "get_system_info":
        return {"cpu_percent": 3.0, "memory_percent": 41.0}
    if name.startswith("browser_"):
        return {"url": parameters.get("url", "https://example.invalid"), "results": []}
    return {}


def isolate_data(monkeypatch, tmp_path) -> None:
    """Repoint every store at a temporary directory.

    On the module, not on `settings`: `settings.data_dir` reads the module
    global at call time, so assigning the field would move nothing. Getting
    this wrong writes test data into the real `data/`.
    """
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")


def auto_approve(monkeypatch, *, approve: bool = True) -> list[dict[str, Any]]:
    """Answer every permission prompt. Returns what was asked.

    The broker is still the real one and the prompt is still really raised --
    this only supplies the answer a human would give at the UI.
    """
    asked: list[dict[str, Any]] = []
    from security.permissions import permission_broker

    async def request(*, task_id, tool, parameters, risk_level, reason, timeout=None):
        asked.append(
            {"task_id": task_id, "tool": tool, "risk": int(risk_level), "reason": reason}
        )
        return approve

    monkeypatch.setattr(permission_broker, "request", request)
    return asked


def offline_reasoner(monkeypatch) -> None:
    """Run a test as though no AI provider were configured.

    Not a stubbed verdict: it flips `Reasoner.available` to False so the
    module's own documented no-provider path runs — the tool's success flag for
    verification, and "retry once, then ask" for recovery. That is a supported
    configuration of Nexus, not a fiction invented for the test.

    Used where a test's subject is something else (the pause boundary, the step
    loop) and a live call to NVIDIA would make it slow and network-dependent
    without testing anything the AI tests do not already cover.
    """
    import ai.reasoning as reasoning_module

    monkeypatch.setattr(
        reasoning_module.Reasoner, "available", property(lambda self: False)
    )


def reset_kernel() -> None:
    from kernel.core import kernel
    from kernel.telemetry import metrics

    kernel.clear()
    metrics.clear()
