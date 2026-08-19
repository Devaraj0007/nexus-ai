"""Remote permission composition and safe transfer (phase 14, steps 15, 19, 20, 21).

Section 19 of the spec is one sentence with a lot inside it: effective
permission is controller AND target-device AND skill AND workflow, and any deny
blocks. This module is that conjunction, written once, so no caller can
accidentally implement three of the four.

The asymmetry that makes it safe is deliberate and worth being explicit about:

    The controller's checks are a **courtesy**. The device's are the **decision**.

A controller runs `evaluate` before dispatching so it can refuse early and tell
the user why, rather than sending work across the network to be rejected. But
the worker on the receiving side runs its own `evaluate` again — against *its*
policy engine, *its* granted skill permissions, *its* workspace roots — and its
answer is what happens. Nothing in a `TASK_REQUEST` can raise a permission on
the target: the request carries what the task *needs*, and the target decides
whether it has it. A hostile controller with a valid credential can therefore
ask for anything and still receive only what that machine's own user allowed.

Two more things live here because they are refusals rather than policies:

``assert_transferable``  a task payload carrying anything credential-shaped is
                         refused rather than redacted. Redaction is right for a
                         log; for a transfer it would mean sending a mangled
                         value and pretending that was the request (step 15).

``resolve_reference``    named locations resolved on the *target* through the
                         target's own filesystem confinement. A controller path
                         never becomes a device path (step 21).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from distributed.models import DeviceError, RemoteTask, ResourceRef

log = logging.getLogger("nexus.distributed.permissions")

#: Parameter names that must never cross a device boundary (step 15). Reuses
#: the telemetry vocabulary, minus the keys that are only forbidden in a
#: learning row — `parameters`, `text` and `content` are ordinary tool inputs
#: and refusing them would refuse most of the tool surface.
_SECRET_KEYS = frozenset(
    {"password", "passwd", "secret", "token", "api_key", "apikey", "credential",
     "credentials", "authorization", "bearer", "private_key", "access_token",
     "refresh_token", "session_token", "cookie"}
)

#: Risk levels above which a remote action needs the user's explicit yes
#: (step 20). Remote work gets a lower bar than local work on purpose: the
#: person approving is not sitting in front of the machine it will happen to.
_APPROVAL_RISK = {"MEDIUM", "HIGH", "CRITICAL", "SENSITIVE", "HIGH_RISK"}


class TransferRefused(Exception):
    """A payload that must not be sent to another computer."""

    def __init__(self, message: str, keys: list[str]) -> None:
        super().__init__(message)
        self.message = message
        self.keys = keys


@dataclass
class PermissionDecision:
    """The composed answer. A refusal carries who refused and why."""

    allowed: bool = False
    reason: str = ""
    #: Which layer said no: controller | device | skill | workflow | capability
    denied_by: str = ""
    error_code: DeviceError | None = None
    requires_approval: bool = False
    risk: str = "LOW"
    missing_capabilities: list[str] = field(default_factory=list)
    missing_permissions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "denied_by": self.denied_by,
            "error_code": self.error_code.value if self.error_code else None,
            "requires_approval": self.requires_approval,
            "risk": self.risk,
            "missing_capabilities": self.missing_capabilities,
            "missing_permissions": self.missing_permissions,
            "warnings": self.warnings,
        }

    @classmethod
    def deny(
        cls, reason: str, *, by: str, code: DeviceError, **kwargs: Any
    ) -> "PermissionDecision":
        return cls(allowed=False, reason=reason, denied_by=by, error_code=code, **kwargs)


# ---------------------------------------------------------------------------
# Transfer safety (step 15)
# ---------------------------------------------------------------------------


def find_secrets(payload: Any, _depth: int = 0) -> list[str]:
    """Key names in `payload` that look like credentials."""
    if _depth > 6:
        return []
    found: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            if str(key).strip().lower() in _SECRET_KEYS:
                found.append(str(key))
            found.extend(find_secrets(value, _depth + 1))
    elif isinstance(payload, (list, tuple)):
        for item in payload[:50]:
            found.extend(find_secrets(item, _depth + 1))
    return found


def assert_transferable(payload: dict[str, Any], *, allow_secrets: bool = False) -> None:
    """Refuse a payload carrying credentials (step 15).

    `allow_secrets` exists because the spec says "unless explicitly authorized
    by policy" — but there is no code path in Phase 14 that passes True. It is
    the seam a later phase would use, not an escape hatch this one uses.
    """
    if allow_secrets:
        return
    keys = find_secrets(payload)
    if keys:
        raise TransferRefused(
            "this task carries "
            + ", ".join(sorted(set(keys))[:5])
            + ", which must not be sent to another device",
            sorted(set(keys)),
        )


def payload_size(payload: dict[str, Any]) -> int:
    import json

    try:
        return len(json.dumps(payload, default=str).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Device-specific resources (step 21)
# ---------------------------------------------------------------------------


def resolve_reference(ref: ResourceRef) -> Path:
    """Turn a named location into a path **on this machine**.

    Runs on the target device, never on the controller. It goes through
    `automation.filesystem.named_location`, so the confinement that applies to
    a local task applies identically here, and the join is re-checked after
    resolution so a `relative` of `../../Windows` cannot escape.
    """
    from automation.filesystem import named_location

    location = (ref.location or "").strip().lower()
    if not location:
        raise ValueError("a remote resource must name a location")

    base = named_location(location).resolve()
    remainder = (ref.relative or "").strip().strip("/\\")
    if not remainder:
        return base

    if Path(remainder).is_absolute():
        raise ValueError(
            f"'{remainder}' is an absolute path; a remote task addresses locations by name"
        )

    target = (base / remainder).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(
            f"'{remainder}' resolves outside the '{location}' location on this device"
        ) from exc
    return target


def contains_absolute_path(parameters: dict[str, Any]) -> list[str]:
    """Parameter keys holding what looks like another machine's absolute path.

    Checked before dispatch: `C:\\Projects\\Nexus` is meaningful on the
    controller and meaningless — or worse, meaningful and wrong — on a device
    that keeps its work elsewhere (step 21).
    """
    offenders: list[str] = []
    for key, value in (parameters or {}).items():
        if not isinstance(value, str) or not value.strip():
            continue
        text = value.strip()
        looks_absolute = (
            (len(text) > 2 and text[1] == ":" and text[2] in "\\/")
            or text.startswith("\\\\")
            or text.startswith("/")
        )
        if looks_absolute:
            offenders.append(str(key))
    return offenders


# ---------------------------------------------------------------------------
# The conjunction (step 19)
# ---------------------------------------------------------------------------


#: Parameter names that carry *this screen's* geometry. A remote task using
#: them is describing a display it cannot see (step 21's principle, applied to
#: pixels instead of paths).
_COORDINATE_KEYS = frozenset({"x", "y", "from_x", "from_y", "to_x", "to_y"})


def check_tool_scope(task: RemoteTask) -> PermissionDecision | None:
    """Refuse a tool that must not leave this machine (step 12).

    Two refusals, both about the target device being a different physical
    computer rather than about trust:

    * the tool is registered ``LOCAL`` — coordinates on this screen, or state
      held between calls on this keyboard;
    * the tool *can* run remotely but this call addresses it by coordinates,
      which is the same mistake as sending an absolute path.
    """
    from automation.registry import registry as tool_registry

    if not task.tool or not tool_registry.has(task.tool):
        return None

    spec = tool_registry.get(task.tool)
    if not spec.scope.remotable:
        return PermissionDecision.deny(
            f"'{task.tool}' is a local-only tool: it addresses this machine's own "
            "screen or input state, which does not transfer to another computer",
            by="controller",
            code=DeviceError.REMOTE_CAPABILITY_UNAVAILABLE,
        )

    coordinates = [
        key
        for key, value in (task.parameters or {}).items()
        if key in _COORDINATE_KEYS and isinstance(value, (int, float))
    ]
    if coordinates and not str(task.parameters.get("element_name", "")).strip():
        return PermissionDecision.deny(
            f"'{task.tool}' was addressed by screen coordinates ("
            + ", ".join(sorted(coordinates))
            + "), which describe this display and not the target device's; "
            "name the element instead",
            by="controller",
            code=DeviceError.EXECUTION_FAILED,
        )
    return None


def _risk_of(task: RemoteTask) -> str:
    """The task's risk, from the registry rather than from the request.

    A `RemoteTask` arriving over the wire carries a `risk` field. It is not
    believed: it is recomputed from the local tool registry, exactly as
    `workflows.toolmap` overwrites a step's claimed risk. A controller that
    labels `delete_file` LOW achieves nothing.
    """
    if task.skill_id:
        return "MEDIUM"
    try:
        from workflows.toolmap import risk_for

        return risk_for(task.tool).value
    except Exception:  # noqa: BLE001 - an unknown tool is not low risk
        return "HIGH"


def requires_approval(task: RemoteTask, risk: str) -> bool:
    """Whether this remote action needs the user's explicit yes (step 20)."""
    if task.approved:
        return False
    return str(risk).upper() in _APPROVAL_RISK


def evaluate_controller(task: RemoteTask, device: Any) -> PermissionDecision:
    """The sending side's pre-flight. Refuses early; grants nothing.

    Order is cheapest-and-most-fatal first, matching `skills.runner`:

        target exists -> trusted -> reachable -> action known -> payload safe
                      -> capability advertised -> local policy -> approval
    """
    from distributed.capabilities import missing_on, required_for_skill, required_for_tool
    from distributed.models import TrustState

    if device is None:
        return PermissionDecision.deny(
            "no such device", by="controller", code=DeviceError.DEVICE_NOT_FOUND
        )

    if device.trust_state is TrustState.BLOCKED:
        return PermissionDecision.deny(
            f"'{device.name}' is blocked", by="controller", code=DeviceError.DEVICE_BLOCKED
        )
    if device.trust_state is TrustState.REVOKED:
        return PermissionDecision.deny(
            f"'{device.name}' has been revoked",
            by="controller", code=DeviceError.DEVICE_REVOKED,
        )
    if not device.trust_state.may_execute:
        return PermissionDecision.deny(
            f"'{device.name}' is {device.trust_state.value}, not trusted",
            by="controller", code=DeviceError.DEVICE_UNTRUSTED,
        )

    if task.tool and task.skill_id:
        return PermissionDecision.deny(
            "a remote task names both a tool and a skill; it must name exactly one",
            by="controller", code=DeviceError.EXECUTION_FAILED,
        )
    if not task.action:
        return PermissionDecision.deny(
            "a remote task must name a tool or a skill",
            by="controller", code=DeviceError.EXECUTION_FAILED,
        )

    try:
        assert_transferable(task.parameters)
    except TransferRefused as exc:
        return PermissionDecision.deny(
            exc.message, by="controller", code=DeviceError.UNSAFE_PAYLOAD
        )

    from distributed.models import MAX_PAYLOAD_BYTES

    if payload_size(task.parameters) > MAX_PAYLOAD_BYTES:
        return PermissionDecision.deny(
            "the task payload is too large to send; put large data in storage and "
            "reference it instead",
            by="controller", code=DeviceError.RESOURCE_LIMIT,
        )

    offenders = contains_absolute_path(task.parameters)
    if offenders:
        return PermissionDecision.deny(
            "the parameters "
            + ", ".join(sorted(offenders)[:4])
            + " hold absolute paths from this computer; remote tasks address "
            "locations by name so the target resolves them for itself",
            by="controller", code=DeviceError.EXECUTION_FAILED,
        )

    # What the action needs, derived rather than declared.
    if task.skill_id:
        manifest = _skill_manifest(task.skill_id)
        if manifest is None:
            # The controller does not know this skill. That is not fatal — the
            # target might have it — but the requirement cannot be derived, so
            # only what the request declared is checked, and it is flagged.
            required = list(task.requested_capabilities)
            warnings = [
                f"'{task.skill_id}' is not installed here, so its capability "
                "requirements could not be derived; the target device will check them"
            ]
        else:
            required = required_for_skill(manifest)
            warnings = []
    else:
        required = required_for_tool(task.tool)
        warnings = []
        if required == ["unknown.tool"]:
            return PermissionDecision.deny(
                f"'{task.tool}' is not a registered tool",
                by="controller", code=DeviceError.EXECUTION_FAILED,
            )
        refusal = check_tool_scope(task)
        if refusal is not None:
            return refusal

    for declared in task.requested_capabilities:
        if declared not in required:
            required.append(declared)

    missing = missing_on(device, required)
    if missing:
        return PermissionDecision.deny(
            f"'{device.name}' does not offer " + ", ".join(missing[:4]),
            by="capability",
            code=DeviceError.REMOTE_CAPABILITY_UNAVAILABLE,
            missing_capabilities=missing,
        )

    risk = _risk_of(task)

    # The controller's own policy engine, on the controller's own registry. A
    # tool this machine refuses outright is not one it should be asking another
    # machine to run on its behalf.
    if task.tool:
        try:
            from security.policy_engine import policy_engine

            decision = policy_engine.evaluate(task.tool, task.parameters, task_id=task.task_id)
            if not decision.allowed:
                return PermissionDecision.deny(
                    f"this controller's policy refuses {task.tool}: {decision.reason}",
                    by="controller", code=DeviceError.POLICY_BLOCKED, risk=risk,
                )
        except Exception as exc:  # noqa: BLE001 - an unevaluable policy is a refusal
            return PermissionDecision.deny(
                f"the controller policy could not evaluate {task.tool}: {exc}"[:200],
                by="controller", code=DeviceError.POLICY_BLOCKED, risk=risk,
            )

    return PermissionDecision(
        allowed=True,
        reason="the controller's checks passed; the target device decides",
        risk=risk,
        requires_approval=requires_approval(task, risk),
        warnings=warnings,
        missing_capabilities=[],
    )


def evaluate_device(task: RemoteTask, *, source_device: str) -> PermissionDecision:
    """The receiving side's decision. This is the one that counts.

    Runs on the target. Re-derives everything from *this* machine's registries
    and policy, and never consults what the request claimed about risk,
    permissions or capability.
    """
    from distributed.capabilities import missing_on, required_for_skill, required_for_tool
    from distributed.models import TrustState
    from distributed.registry import registry

    # 1. Is the asking controller one this device trusts? Trust is not
    #    transitive and not implied by holding a credential: a device may hold a
    #    valid secret for a controller it has since revoked.
    controller = registry.get(source_device)
    if controller is None:
        return PermissionDecision.deny(
            f"this device does not know controller '{source_device}'",
            by="device", code=DeviceError.DEVICE_UNTRUSTED,
        )
    if not controller.trust_state.may_execute:
        return PermissionDecision.deny(
            f"this device does not trust controller '{source_device}' "
            f"({controller.trust_state.value})",
            by="device",
            code=(
                DeviceError.DEVICE_REVOKED
                if controller.trust_state is TrustState.REVOKED
                else DeviceError.DEVICE_UNTRUSTED
            ),
        )

    # 2. Payload safety, again. The controller checked; this device does not
    #    take its word for it.
    try:
        assert_transferable(task.parameters)
    except TransferRefused as exc:
        return PermissionDecision.deny(
            exc.message, by="device", code=DeviceError.UNSAFE_PAYLOAD
        )

    # 3. Does this device actually have what the task needs?
    local = registry.local()
    if task.skill_id:
        manifest = _skill_manifest(task.skill_id)
        if manifest is None:
            return PermissionDecision.deny(
                f"'{task.skill_id}' is not installed on this device",
                by="device",
                code=DeviceError.REMOTE_CAPABILITY_UNAVAILABLE,
            )
        required = required_for_skill(manifest)
    else:
        required = required_for_tool(task.tool)
        if required == ["unknown.tool"]:
            return PermissionDecision.deny(
                f"'{task.tool}' is not a registered tool on this device",
                by="device", code=DeviceError.REMOTE_CAPABILITY_UNAVAILABLE,
            )
        refusal = check_tool_scope(task)
        if refusal is not None:
            # Re-checked here rather than trusted from the controller: this
            # device's registry is the one that says what its own tools are.
            refusal.denied_by = "device"
            return refusal

    if local is not None:
        missing = missing_on(local, required)
        if missing:
            return PermissionDecision.deny(
                "this device does not offer " + ", ".join(missing[:4]),
                by="device",
                code=DeviceError.REMOTE_CAPABILITY_UNAVAILABLE,
                missing_capabilities=missing,
            )

    # 4. Skill permissions, from this device's own grants (step 13).
    if task.skill_id:
        outstanding = _ungranted_permissions(task.skill_id)
        if outstanding:
            return PermissionDecision.deny(
                f"'{task.skill_id}' has not been granted "
                + ", ".join(outstanding[:4])
                + " on this device",
                by="skill",
                code=DeviceError.PERMISSION_DENIED,
                missing_permissions=outstanding,
            )

    risk = _risk_of(task)

    # 5. This device's policy engine, on this device's workspace roots. The
    #    single most important line in the module: a path the controller
    #    considers approved means nothing here.
    if task.tool:
        try:
            from security.policy_engine import policy_engine

            decision = policy_engine.evaluate(task.tool, task.parameters, task_id=task.task_id)
            if not decision.allowed:
                return PermissionDecision.deny(
                    f"this device's policy refuses {task.tool}: {decision.reason}",
                    by="device", code=DeviceError.POLICY_BLOCKED, risk=risk,
                )
        except Exception as exc:  # noqa: BLE001
            return PermissionDecision.deny(
                f"this device could not evaluate {task.tool}: {exc}"[:200],
                by="device", code=DeviceError.POLICY_BLOCKED, risk=risk,
            )

    return PermissionDecision(
        allowed=True, reason="accepted by this device", risk=risk
    )


def evaluate_workflow_step(
    workflow: Any, step: Any
) -> PermissionDecision:
    """The workflow layer of the conjunction (step 19).

    A distributed step cannot carry a permission its workflow was not granted.
    Checked separately from the engine's own gate because a remote step's
    permissions are enforced on two machines and the workflow's grant is the
    controller-side half.
    """
    unapproved = [
        p.value for p in step.permissions if p not in (workflow.approved_permissions or [])
    ]
    if unapproved:
        return PermissionDecision.deny(
            f"'{workflow.name}' has not been granted " + ", ".join(unapproved[:4]),
            by="workflow",
            code=DeviceError.PERMISSION_DENIED,
            missing_permissions=unapproved,
        )
    return PermissionDecision(allowed=True, reason="the workflow grants this step")


def _skill_manifest(skill_id: str) -> dict[str, Any] | None:
    try:
        from skills.registry import registry as skill_registry

        record = skill_registry.get(skill_id)
        return record.manifest if record is not None else None
    except Exception:  # noqa: BLE001
        return None


def _ungranted_permissions(skill_id: str) -> list[str]:
    try:
        from skills.registry import registry as skill_registry

        record = skill_registry.get(skill_id)
        if record is None:
            return []
        return [p.value for p in record.ungranted_permissions]
    except Exception:  # noqa: BLE001
        return []
