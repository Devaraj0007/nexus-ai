"""Phase 19 — model, device and compute routing.

The routing engine is exercised for real: real health assembly, real compute
snapshot, real scoring. What the tests control is the *world* — provider
availability, measured latency, registered devices — because the assertion is
always "given this world, the router chose that, for this reason", and a world
that depends on whether this machine happens to have a GPU today proves
nothing.

`_world` is the fixture that does it: it patches provider health, device
health and the compute snapshot, and every test that cares states what it
patched.
"""

from __future__ import annotations

import pytest

from routing.health import Health, HealthReport
from routing.models import (
    Candidate,
    Capability,
    CostClass,
    Destination,
    Objective,
    TaskRequirements,
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import app.config as config_module

    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    import perception.gpu as gpu_module

    monkeypatch.setattr(gpu_module, "_cached", None)
    yield
    monkeypatch.setattr(gpu_module, "_cached", None)


def world(
    monkeypatch,
    *,
    nvidia: Health | None = None,
    devices: dict[str, Health] | None = None,
    local_available: bool = True,
    gpu_present: bool = False,
    vram_free_mb: int = 0,
    busy: bool = False,
):
    """Install a known world: providers, devices, local capability and hardware."""
    import routing.compute as compute_module
    import routing.engine as engine_module
    import routing.health as health_module
    from routing.compute import ComputeDecision, ComputeSnapshot

    report = HealthReport(
        providers={"nvidia": nvidia or Health(name="nvidia", available=False,
                                              detail="no API key is configured")},
        devices=devices or {},
        local=Health(name="local", available=True),
        gpu={"present": gpu_present},
    )
    monkeypatch.setattr(engine_module, "report", lambda: report, raising=False)
    monkeypatch.setattr(health_module, "report", lambda: report)

    snapshot = ComputeSnapshot(
        cpu_cores=8,
        cpu_percent=95.0 if busy else 10.0,
        memory_total_mb=32_000,
        memory_available_mb=1_000 if busy else 16_000,
        gpu_present=gpu_present,
        gpu_name="Test GPU" if gpu_present else "",
        vram_total_mb=vram_free_mb + 2_000 if gpu_present else 0,
        vram_free_mb=vram_free_mb if gpu_present else None,
        measured=True,
    )
    monkeypatch.setattr(compute_module, "snapshot", lambda: snapshot)

    def fake_can_run(*, vram_mb=0, ram_mb=0, require_gpu=False):
        decision = ComputeDecision(snapshot=snapshot.to_dict())
        if require_gpu or vram_mb:
            if not gpu_present:
                decision.reason = "no GPU is present on this machine"
                decision.missing = ["gpu"]
                return decision
            if vram_mb and vram_free_mb < vram_mb + 512:
                decision.reason = (
                    f"only {vram_free_mb} MB free against {vram_mb + 512} MB required"
                )
                decision.missing = ["vram"]
                return decision
            decision.on_gpu = True
        if busy:
            decision.reason = "this machine is busy (cpu 95.0%)"
            decision.missing = ["headroom"]
            return decision
        decision.fits = True
        decision.reason = "fits on the GPU" if decision.on_gpu else "fits on the CPU"
        return decision

    monkeypatch.setattr(compute_module, "can_run", fake_can_run)
    monkeypatch.setattr(
        compute_module,
        "local_model_available",
        lambda capability: (local_available, "" if local_available else "nothing local"),
    )
    return report


# ---------------------------------------------------------------------------
# 19.1 / 19.5 the engine and its objectives
# ---------------------------------------------------------------------------


class TestRoutingEngine:
    def test_a_decision_reports_everything_the_spec_names(self, monkeypatch):
        world(monkeypatch)
        from routing.engine import route

        payload = route(TaskRequirements()).to_dict()
        for field in (
            "destination", "device", "model", "confidence", "constraints",
            "fallback", "rejected", "explanation",
        ):
            assert field in payload, f"{field} missing from the routing decision"

    def test_local_is_chosen_when_it_can_do_the_work(self, monkeypatch):
        world(monkeypatch, local_available=True)
        from routing.engine import route

        decision = route(TaskRequirements(capability=Capability.OCR))
        assert decision.destination.is_local
        assert decision.routed

    def test_nvidia_is_chosen_when_there_is_no_local_model(self, monkeypatch):
        world(
            monkeypatch,
            local_available=False,
            nvidia=Health(name="nvidia", available=True, latency_ms=800, calls=10,
                          error_rate=0.0),
        )
        from routing.engine import route

        decision = route(TaskRequirements())
        assert decision.destination is Destination.NVIDIA
        assert decision.model
        assert any(r["destination"] == "local" for r in decision.rejected)

    def test_no_destination_at_all_is_a_refusal_not_a_guess(self, monkeypatch):
        world(monkeypatch, local_available=False)
        from routing.engine import route

        decision = route(TaskRequirements())
        assert decision.refused
        assert decision.destination is Destination.NONE
        assert not decision.routed
        assert decision.reason

    def test_the_objectives_are_all_configurable(self, monkeypatch):
        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=2000, calls=10,
                          error_rate=0.0),
        )
        from routing.engine import route

        for objective in Objective:
            decision = route(TaskRequirements(), objective=objective)
            assert decision.objective is objective

    def test_quality_first_prefers_the_larger_remote_model(self, monkeypatch):
        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=3000, calls=10,
                          error_rate=0.0),
        )
        from routing.engine import route

        quality = route(TaskRequirements(), objective=Objective.QUALITY_FIRST)
        assert quality.destination is Destination.NVIDIA

    def test_low_cost_prefers_the_free_local_path(self, monkeypatch):
        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=100, calls=10,
                          error_rate=0.0),
        )
        from routing.engine import route

        decision = route(TaskRequirements(), objective=Objective.LOW_COST)
        assert decision.destination.is_local

    def test_a_latency_budget_penalises_a_slow_destination(self, monkeypatch):
        world(
            monkeypatch,
            local_available=False,
            nvidia=Health(name="nvidia", available=True, latency_ms=15_000, calls=10,
                          error_rate=0.0),
        )
        from routing.engine import route

        decision = route(
            TaskRequirements(latency_budget_ms=1000), objective=Objective.LOW_LATENCY
        )
        # Still the only destination, but the score reflects the breach.
        assert decision.destination is Destination.NVIDIA
        assert decision.considered[0]["score"] < 0.5


# ---------------------------------------------------------------------------
# 19.2 model routing and privacy
# ---------------------------------------------------------------------------


class TestPrivacyRouting:
    def test_screen_work_never_leaves_the_machine(self, monkeypatch):
        from intelligence.routing import DataClass

        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=10, calls=50,
                          error_rate=0.0),
        )
        from routing.engine import route

        decision = route(
            TaskRequirements(
                capability=Capability.VISION, data_classes=[DataClass.SCREEN]
            ),
            # The objective that would most want the fast remote path.
            objective=Objective.LOW_LATENCY,
        )
        assert decision.destination.is_local
        assert any(
            r["destination"] == "nvidia" and "device-only" in r["reason"]
            for r in decision.rejected
        )

    def test_privacy_sensitive_work_is_pinned_even_with_a_permissive_class(
        self, monkeypatch
    ):
        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=10, calls=50),
        )
        from routing.engine import route

        decision = route(TaskRequirements(privacy_sensitive=True))
        assert decision.destination.is_local
        assert decision.constraints

    def test_privacy_first_is_a_constraint_not_a_preference(self, monkeypatch):
        world(
            monkeypatch,
            local_available=False,
            nvidia=Health(name="nvidia", available=True, latency_ms=10, calls=50),
        )
        from routing.engine import route

        decision = route(TaskRequirements(), objective=Objective.PRIVACY_FIRST)
        # Nothing local can do it and remote is forbidden by the objective, so
        # the honest answer is no route rather than a quiet downgrade.
        assert decision.refused
        assert "PRIVACY_FIRST" in " ".join(decision.constraints)

    def test_pinned_work_with_no_local_path_refuses(self, monkeypatch):
        from intelligence.routing import DataClass

        world(monkeypatch, local_available=False)
        from routing.engine import route

        decision = route(
            TaskRequirements(capability=Capability.OCR, data_classes=[DataClass.SCREEN])
        )
        assert decision.refused
        assert "device-only" in decision.reason or "constraints" in decision.reason


# ---------------------------------------------------------------------------
# 19.3 device routing
# ---------------------------------------------------------------------------


class TestDeviceRouting:
    @pytest.fixture
    def registry(self, monkeypatch):
        from distributed.models import (
            Device,
            DeviceCapability,
            DeviceStatus,
            ResourceSummary,
            TrustState,
        )

        made: list[Device] = []

        def device(
            device_id,
            *,
            trust=TrustState.TRUSTED,
            status=DeviceStatus.ONLINE,
            capabilities=("desktop.control",),
            gpu=False,
            vram=0,
            cores=8,
            missed=0,
            cpu_percent=10.0,
        ):
            made.append(
                Device(
                    device_id=device_id,
                    name=device_id,
                    trust_state=trust,
                    status=status,
                    missed_heartbeats=missed,
                    capabilities=[
                        DeviceCapability(capability_id=c, available=True)
                        for c in capabilities
                    ],
                    resources=ResourceSummary(
                        cpu_cores=cores,
                        cpu_percent=cpu_percent,
                        memory_available_gb=16.0,
                        gpu_available=gpu,
                        vram_total_mb=vram,
                    ),
                )
            )
            return made[-1]

        import routing.devices as devices_module

        class FakeRegistry:
            def list(self, **kwargs):
                return list(made)

        monkeypatch.setattr(
            devices_module, "select", devices_module.select
        )  # keep the real function
        monkeypatch.setitem(
            __import__("sys").modules, "distributed.registry",
            type("m", (), {"registry": FakeRegistry()}),
        )
        from app.config import settings

        monkeypatch.setattr(settings, "distributed_enabled", True)
        return device

    def test_an_untrusted_device_is_never_a_candidate(self, registry):
        from distributed.models import TrustState
        from routing.devices import select

        registry("laptop", trust=TrustState.PENDING)
        routing = select(capabilities=["desktop.control"])
        assert not routing.routed
        assert any("trust" in r["reason"] for r in routing.rejected)

    def test_a_device_without_the_capability_is_never_a_candidate(self, registry):
        from routing.devices import select

        registry("laptop", capabilities=("browser",))
        routing = select(capabilities=["desktop.control"])
        assert not routing.routed
        assert any("does not advertise" in r["reason"] for r in routing.rejected)

    def test_the_most_gpu_does_not_win_on_its_own(self, registry):
        """The spec's explicit anti-pattern."""
        from routing.devices import select

        registry("workstation", capabilities=("browser",), gpu=True, vram=48_000)
        registry("laptop", capabilities=("desktop.control",), gpu=False)

        routing = select(capabilities=["desktop.control"])
        assert routing.routed
        assert routing.selected.device_id == "laptop"

    def test_liveness_beats_raw_resources_between_equals(self, registry):
        from routing.devices import select

        registry("flaky", cores=32, missed=3)
        registry("steady", cores=8, missed=0)
        routing = select(capabilities=["desktop.control"])
        assert routing.selected.device_id == "steady"

    def test_a_busy_device_scores_below_an_idle_one(self, registry):
        from routing.devices import select

        registry("busy", cpu_percent=95.0)
        registry("idle", cpu_percent=5.0)
        routing = select(capabilities=["desktop.control"])
        assert routing.selected.device_id == "idle"

    def test_distributed_disabled_means_no_device_routing(self, monkeypatch):
        from app.config import settings
        from routing.devices import select

        monkeypatch.setattr(settings, "distributed_enabled", False)
        routing = select()
        assert not routing.routed
        assert "disabled" in routing.reason

    def test_a_named_device_that_is_unavailable_is_a_refusal(self, monkeypatch):
        world(monkeypatch, local_available=True)
        from routing.engine import route

        decision = route(TaskRequirements(target_device="nonexistent-device"))
        assert decision.refused
        assert "nonexistent-device" in decision.reason


# ---------------------------------------------------------------------------
# 19.4 compute routing
# ---------------------------------------------------------------------------


class TestComputeRouting:
    def test_a_snapshot_reports_what_it_could_not_read(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def no_psutil(name, *args, **kwargs):
            if name == "psutil":
                raise ImportError("no psutil")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_psutil)
        from routing.compute import snapshot

        state = snapshot()
        assert state.cpu_percent is None
        assert state.busy is None  # unmeasured, not idle
        assert "could not be read" in state.detail

    def test_no_gpu_means_a_gpu_workload_does_not_fit(self, monkeypatch):
        import perception.gpu as gpu_module
        from perception.gpu import GPUReport
        from routing.compute import can_run

        monkeypatch.setattr(gpu_module, "_cached", GPUReport(present=False, reason="none"))
        decision = can_run(vram_mb=4000)
        assert not decision.fits
        assert "gpu" in decision.missing

    def test_insufficient_vram_is_refused_with_the_numbers(self, monkeypatch):
        import perception.gpu as gpu_module
        from perception.gpu import GPUDevice, GPUReport
        from routing.compute import can_run

        monkeypatch.setattr(
            gpu_module,
            "_cached",
            GPUReport(
                present=True,
                detected_via="nvml",
                devices=[GPUDevice(name="Test", total_vram_mb=4096, free_vram_mb=1024)],
            ),
        )
        decision = can_run(vram_mb=8000)
        assert not decision.fits
        assert "vram" in decision.missing
        assert "1024" in decision.reason

    def test_a_busy_machine_declines_more_work(self, monkeypatch):
        import routing.compute as compute_module
        from routing.compute import ComputeSnapshot, can_run

        monkeypatch.setattr(
            compute_module,
            "snapshot",
            lambda: ComputeSnapshot(
                cpu_cores=8, cpu_percent=99.0, memory_total_mb=16_000,
                memory_available_mb=8_000, measured=True
            ),
        )
        decision = can_run()
        assert not decision.fits
        assert "headroom" in decision.missing

    def test_low_vram_removes_the_local_gpu_candidate(self, monkeypatch):
        world(monkeypatch, local_available=True, gpu_present=True, vram_free_mb=512)
        from routing.engine import route

        decision = route(TaskRequirements(vram_mb=8000))
        assert decision.refused or decision.destination is not Destination.LOCAL_GPU
        assert any("MB" in r["reason"] for r in decision.rejected)

    def test_there_is_no_workload_migration(self):
        """19.4: no unsafe arbitrary migration, asserted structurally."""
        import inspect

        import routing.compute as compute_module

        source = inspect.getsource(compute_module)
        for banned in ("migrate", "transfer_process", "checkpoint_process"):
            assert banned not in source


# ---------------------------------------------------------------------------
# 19.7 confidence and fallback, 19.8 health, 19.9 fallback chain
# ---------------------------------------------------------------------------


class TestConfidenceAndFallback:
    def test_a_single_candidate_is_reported_as_such(self, monkeypatch):
        world(monkeypatch, local_available=True)
        from routing.engine import route

        decision = route(TaskRequirements(capability=Capability.OCR))
        assert "only destination" in decision.reason

    def test_close_candidates_fall_back_to_the_deterministic_order(self, monkeypatch):
        import routing.engine as engine_module

        world(monkeypatch, local_available=True)

        # Two candidates that score identically -- same cost class, same
        # quality, both off-device, neither measured. The tie must resolve to
        # the documented order, not to whichever was appended first.
        monkeypatch.setattr(
            engine_module,
            "_local_candidates",
            lambda r, h: ([], [{"destination": "local", "reason": "nothing local"}]),
        )
        monkeypatch.setattr(
            engine_module,
            "_provider_candidates",
            lambda r, h: (
                [
                    Candidate(
                        destination=Destination.NVIDIA, name="NVIDIA", reference="m",
                        cost=CostClass.METERED, quality=0.6,
                    )
                ],
                [],
            ),
        )
        monkeypatch.setattr(
            engine_module,
            "_device_candidates",
            lambda r: (
                [
                    Candidate(
                        destination=Destination.REMOTE_DEVICE, name="laptop",
                        reference="laptop", cost=CostClass.METERED, quality=0.6,
                    )
                ],
                [],
            ),
        )
        decision = engine_module.route(TaskRequirements())
        assert decision.destination is Destination.NVIDIA
        assert "deterministic" in decision.reason

    def test_the_fallback_chain_lists_the_alternatives(self, monkeypatch):
        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=500, calls=10,
                          error_rate=0.0),
        )
        from routing.engine import route

        decision = route(TaskRequirements(), objective=Objective.QUALITY_FIRST)
        assert decision.fallback
        assert decision.fallback[0]["destination"] != decision.destination.value

    def test_an_unhealthy_provider_is_not_routed_to(self, monkeypatch):
        world(
            monkeypatch,
            local_available=True,
            nvidia=Health(name="nvidia", available=True, latency_ms=100, calls=20,
                          error_rate=0.9),
        )
        from routing.engine import route

        decision = route(TaskRequirements(), objective=Objective.LOW_LATENCY)
        assert decision.destination is not Destination.NVIDIA
        assert any("unhealthy" in r["reason"] for r in decision.rejected)

    def test_the_explanation_is_a_summary_not_reasoning(self, monkeypatch):
        world(monkeypatch, local_available=True)
        from routing.engine import route

        explanation = route(TaskRequirements(capability=Capability.OCR)).explanation()
        assert len(explanation) < 300
        for leak in ("I think", "step 1", "chain of thought", "let me"):
            assert leak.lower() not in explanation.lower()


class TestHealth:
    def test_an_unconfigured_provider_is_unavailable_with_a_reason(self, monkeypatch):
        from app.config import settings
        from routing.health import provider_health

        monkeypatch.setattr(settings, "nvidia_api_key", "")
        health = provider_health("nvidia")
        assert not health.available
        assert "API key" in health.detail

    def test_unmeasured_is_not_reported_as_fast_and_reliable(self, monkeypatch):
        from app.config import settings
        from intelligence.routing import usage
        from routing.health import provider_health

        monkeypatch.setattr(settings, "nvidia_api_key", "configured")
        usage.reset()
        health = provider_health("nvidia")
        assert health.available
        assert health.latency_ms is None
        assert health.error_rate is None
        usage.reset()

    def test_measured_latency_comes_from_real_calls(self, monkeypatch):
        from app.config import settings
        from intelligence.routing import usage
        from routing.health import provider_health

        monkeypatch.setattr(settings, "nvidia_api_key", "configured")
        usage.reset()
        for _ in range(4):
            usage.record("nvidia", latency_ms=1200, model="test")
        health = provider_health("nvidia")
        assert health.latency_ms == 1200
        assert health.error_rate == 0.0
        assert health.healthy
        usage.reset()

    def test_a_failing_provider_is_unhealthy(self, monkeypatch):
        from app.config import settings
        from intelligence.routing import usage
        from routing.health import provider_health

        monkeypatch.setattr(settings, "nvidia_api_key", "configured")
        usage.reset()
        for _ in range(4):
            usage.record("nvidia", latency_ms=1200, error="boom")
        health = provider_health("nvidia")
        assert not health.healthy
        assert health.error_rate == 1.0
        usage.reset()

    def test_the_report_covers_providers_local_and_gpu(self):
        from routing.health import report

        snapshot = report().to_dict()
        assert "providers" in snapshot and "local" in snapshot and "gpu" in snapshot


# ---------------------------------------------------------------------------
# surfaces
# ---------------------------------------------------------------------------


class TestRoutingAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from app.main import app

        return TestClient(app)

    def test_status_and_health_answer(self, client):
        assert client.get("/api/routing/status").status_code == 200
        assert client.get("/api/routing/health").status_code == 200

    def test_decide_returns_the_full_decision(self, client):
        body = client.post(
            "/api/routing/decide",
            json={"capability": "vision", "data_classes": ["screen"]},
        ).json()
        assert "rejected" in body and "considered" in body
        assert body["requirements"]["device_only"] is True

    def test_an_unknown_capability_is_a_400(self, client):
        assert (
            client.post("/api/routing/decide", json={"capability": "telepathy"}).status_code
            == 400
        )

    def test_objectives_are_listed_with_their_weights(self, client):
        body = client.get("/api/routing/objectives").json()
        names = {entry["objective"] for entry in body["objectives"]}
        assert names == {o.value for o in Objective}
        privacy = next(e for e in body["objectives"] if e["objective"] == "privacy_first")
        assert "hard constraint" in privacy["note"]

    def test_compute_fits_answers_with_numbers(self, client):
        body = client.post("/api/routing/compute/fits", json={"vram_mb": 8000}).json()
        assert "fits" in body and "reason" in body

    def test_the_kernel_records_the_routing_decision(self, monkeypatch, tmp_path):
        """19.6: the operator can see where their request went."""
        import inspect

        from kernel.core import NexusKernel

        source = inspect.getsource(NexusKernel._build_context)
        assert "routing" in source
        assert "route_for" in source
