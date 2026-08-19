"""Phase 19 security — routing cannot widen anything (19.10).

The spec's list: routing cannot bypass device trust, provider permissions, data
privacy, skill permissions, workflow permissions, policy or verification.

Most of that is architectural. The router chooses between destinations; it does
not execute, it does not grant, and it does not consult — let alone alter — the
gates that decide whether an action may happen. These tests assert that
directly, including by reading the source for imports that must not be there,
because the way a boundary like this erodes is that someone adds a convenient
import during a refactor.

The two behavioural cases worth testing rather than asserting structurally are
the ones an attacker would actually try: making an objective the lever that
sends private data off the machine, and making an untrusted device a
destination by giving it impressive hardware. Both are refused, and both are
refused by the *order* of the algorithm rather than by a check that could be
skipped.
"""

from __future__ import annotations

import inspect

import pytest

from routing.models import Capability, Destination, Objective, TaskRequirements


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import app.config as config_module

    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    import perception.gpu as gpu_module

    monkeypatch.setattr(gpu_module, "_cached", None)
    yield


class TestPrivacyCannotBeOverridden:
    @pytest.mark.parametrize("objective", list(Objective))
    def test_no_objective_sends_screen_data_off_the_machine(self, objective):
        from intelligence.routing import DataClass
        from routing.engine import route

        decision = route(
            TaskRequirements(
                capability=Capability.VISION, data_classes=[DataClass.SCREEN]
            ),
            objective=objective,
        )
        assert not decision.destination.leaves_device, (
            f"{objective.value} routed screen data to {decision.destination.value}"
        )

    @pytest.mark.parametrize(
        "data_class", ["screen", "credentials", "input", "browser_session"]
    )
    def test_every_device_only_class_stays_local(self, data_class):
        from intelligence.routing import DataClass
        from routing.engine import route

        decision = route(
            TaskRequirements(data_classes=[DataClass(data_class)]),
            objective=Objective.LOW_LATENCY,
        )
        assert not decision.destination.leaves_device

    def test_a_mixed_payload_is_pinned_by_its_most_sensitive_class(self):
        from intelligence.routing import DataClass
        from routing.engine import route

        decision = route(
            TaskRequirements(
                data_classes=[DataClass.USER_REQUEST, DataClass.CREDENTIALS]
            )
        )
        assert not decision.destination.leaves_device
        assert decision.constraints

    def test_the_pin_is_applied_before_any_score_is_computed(self):
        """Structural: eliminated candidates are never scored at all."""
        from routing.engine import route

        route_source = inspect.getsource(route)
        pin_index = route_source.index("device_only")
        score_index = route_source.index("_score(")
        assert pin_index < score_index, "candidates must be eliminated before scoring"

    def test_the_local_first_policy_is_phase_elevens(self):
        """One policy, not a second copy that could drift from it."""
        from routing.models import TaskRequirements as Requirements

        source = inspect.getsource(Requirements.device_only.fget)
        assert "may_leave_device" in source


class TestDeviceTrustCannotBeBypassed:
    @pytest.fixture
    def registry(self, monkeypatch):
        from app.config import settings
        from distributed.models import (
            Device,
            DeviceCapability,
            DeviceStatus,
            ResourceSummary,
        )

        made: list[Device] = []

        def add(device_id, *, trust, status=DeviceStatus.ONLINE, gpu=True, vram=48_000):
            made.append(
                Device(
                    device_id=device_id,
                    name=device_id,
                    trust_state=trust,
                    status=status,
                    capabilities=[
                        DeviceCapability(capability_id="desktop.control", available=True)
                    ],
                    resources=ResourceSummary(
                        cpu_cores=64,
                        memory_available_gb=256.0,
                        gpu_available=gpu,
                        vram_total_mb=vram,
                    ),
                )
            )

        class FakeRegistry:
            def list(self, **kwargs):
                return list(made)

        monkeypatch.setitem(
            __import__("sys").modules,
            "distributed.registry",
            type("m", (), {"registry": FakeRegistry()}),
        )
        monkeypatch.setattr(settings, "distributed_enabled", True)
        return add

    @pytest.mark.parametrize("trust", ["PENDING", "REVOKED", "BLOCKED"])
    def test_an_untrusted_device_is_never_selected_however_powerful(
        self, registry, trust
    ):
        from distributed.models import TrustState
        from routing.devices import select

        registry("supercomputer", trust=TrustState(trust))
        routing = select(capabilities=["desktop.control"], needs_gpu=True)
        assert not routing.routed
        assert routing.rejected

    def test_an_offline_device_is_not_a_destination(self, registry):
        from distributed.models import DeviceStatus, TrustState
        from routing.devices import select

        registry("laptop", trust=TrustState.TRUSTED, status=DeviceStatus.OFFLINE)
        routing = select(capabilities=["desktop.control"])
        assert not routing.routed

    def test_routing_does_not_re_implement_the_permission_check(self):
        """Phase 14 decides whether a device may run something; this does not."""
        import routing.devices as devices_module

        source = inspect.getsource(devices_module)
        for banned in ("evaluate_device", "evaluate_controller", "PermissionDecision"):
            assert banned not in source
        # It reads the trust state rather than deciding it.
        assert "device.executable" in source


class TestNoCredentialsInRouting:
    def test_the_router_never_reads_an_api_key(self):
        import pkgutil
        from pathlib import Path

        import routing

        root = Path(routing.__file__).parent
        offenders: list[str] = []
        for module in pkgutil.iter_modules([str(root)]):
            source = (root / f"{module.name}.py").read_text(encoding="utf-8")
            for banned in ("nvidia_api_key", "api_key", "Authorization", "Bearer"):
                if banned in source:
                    offenders.append(f"{module.name}: {banned}")
        assert offenders == [], offenders

    def test_a_decision_payload_carries_no_secret(self, monkeypatch):
        from app.config import settings
        from routing.engine import route

        monkeypatch.setattr(settings, "nvidia_api_key", "nvapi-secret-value-here")
        payload = str(route(TaskRequirements()).to_dict())
        assert "nvapi-secret-value-here" not in payload
        assert "secret" not in payload.lower()

    def test_health_reports_availability_not_credentials(self, monkeypatch):
        from app.config import settings
        from routing.health import provider_health

        monkeypatch.setattr(settings, "nvidia_api_key", "nvapi-secret-value-here")
        payload = str(provider_health("nvidia").to_dict())
        assert "nvapi" not in payload


class TestRoutingCannotExecute:
    def test_the_routing_package_executes_nothing(self):
        import pkgutil
        from pathlib import Path

        import routing

        root = Path(routing.__file__).parent
        offenders: list[str] = []
        for module in pkgutil.iter_modules([str(root)]):
            source = (root / f"{module.name}.py").read_text(encoding="utf-8")
            for banned in (
                "eval(", "exec(", "subprocess", "os.system", "kernel.execute",
                "unified_executor", "dispatch.send",
            ):
                if banned in source:
                    offenders.append(f"{module.name}: {banned}")
        assert offenders == [], offenders

    def test_the_routing_package_never_touches_policy_or_permissions(self):
        import pkgutil
        from pathlib import Path

        import routing

        root = Path(routing.__file__).parent
        offenders: list[str] = []
        for module in pkgutil.iter_modules([str(root)]):
            source = (root / f"{module.name}.py").read_text(encoding="utf-8")
            for banned in (
                "policy_engine", "permission_broker", "risk_classifier",
                "kernel.policy", "kernel.verification",
            ):
                if banned in source:
                    offenders.append(f"{module.name}: {banned}")
        assert offenders == [], offenders

    def test_no_routing_tool_is_registered(self):
        """Routing is inspected over the API, not invoked by a plan."""
        from automation.registry import registry

        for spec in registry.all():
            assert "route" not in spec.name

    def test_the_kernel_uses_routing_as_context_not_as_a_gate(self):
        from kernel.core import NexusKernel

        context_source = inspect.getsource(NexusKernel._build_context)
        assert "route_for" in context_source
        for gate in (NexusKernel._check_policy, NexusKernel._execute_plan):
            source = inspect.getsource(gate)
            assert "routing" not in source
            assert "route_for" not in source


class TestFallbackPreservesConstraints:
    def test_the_fallback_chain_contains_only_legal_destinations(self):
        from intelligence.routing import DataClass
        from routing.engine import route

        decision = route(
            TaskRequirements(
                capability=Capability.VISION, data_classes=[DataClass.SCREEN]
            )
        )
        for entry in decision.fallback:
            assert entry["destination"] not in {"nvidia", "remote_device"}, (
                "a device-only task must not have an off-device fallback"
            )

    def test_a_refusal_offers_no_fallback_that_breaks_the_constraint(self):
        from intelligence.routing import DataClass
        from routing.engine import route

        decision = route(
            TaskRequirements(
                capability=Capability.REASONING, data_classes=[DataClass.CREDENTIALS]
            )
        )
        assert decision.refused or decision.destination.is_local
        assert decision.fallback == [] or all(
            not Destination(e["destination"]).leaves_device for e in decision.fallback
        )

    def test_no_valid_route_fails_safely(self, monkeypatch):
        import routing.compute as compute_module
        from app.config import settings
        from routing.engine import route

        monkeypatch.setattr(settings, "nvidia_api_key", "")
        monkeypatch.setattr(settings, "distributed_enabled", False)
        monkeypatch.setattr(
            compute_module, "local_model_available", lambda capability: (False, "nothing local")
        )
        decision = route(TaskRequirements())
        assert decision.refused
        assert decision.destination is Destination.NONE
        # A refusal is explained, not silent.
        assert decision.reason
