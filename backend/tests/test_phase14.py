"""Phase 14 distributed intelligence: model, registry, identity, pairing,
heartbeat, capability discovery, protocol, transport and permission composition.

The load-bearing tests here are the refusals, as in Phase 13 — but the stakes
moved. A skill system decides what code runs on *your* computer; a device system
decides what runs on *someone else's*. So the tests that matter most are the
ones proving a device does not become trusted by accident, does not stay trusted
after revocation, and does not accept an instruction it cannot authenticate.
"""

from __future__ import annotations

import pytest

import app.config as config_module
from distributed.capabilities import Capability, required_for_skill, required_for_tool
from distributed.identity import CredentialStore, credentials, local
from distributed.models import (
    Device,
    DeviceCapability,
    DeviceStatus,
    Heartbeat,
    PairingRequest,
    RemoteTask,
    RemoteTaskStatus,
    ResourceRef,
    TrustState,
    can_transition,
)
from distributed.protocol import (
    PROTOCOL_VERSION,
    Message,
    MessageType,
    ReplayGuard,
    compatible,
)
from distributed.transport import TransportError, assert_secure


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """A fresh data dir, an empty device registry, and no cached identity.

    `DATA_DIR` is repointed on the module rather than on `settings`, for the
    reason phase 13's tests already documented: `settings.data_dir` reads the
    module global at call time, so assigning the field would leave the stores
    writing into the real `data/`. `local.reset_cache()` matters for the same
    reason — the identity is memoised against the path it was read from.
    """
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    local.reset_cache()

    from distributed.dispatch import dispatcher
    from distributed.observability import metrics
    from distributed.pairing import broker
    from distributed.protocol import guard
    from distributed.registry import registry
    from distributed.transport import transports

    registry.clear()
    broker.clear()
    dispatcher.clear()
    transports.clear()
    guard.forget_all()
    metrics.clear()

    yield tmp_path

    registry.clear()
    broker.clear()
    dispatcher.clear()
    transports.clear()
    guard.forget_all()
    metrics.clear()
    local.reset_cache()


# ---------------------------------------------------------------------------
# Step 2: the device model
# ---------------------------------------------------------------------------


class TestDeviceModel:
    def test_a_device_round_trips_through_a_dict(self):
        device = Device(
            device_id="device-001",
            name="Development PC",
            platform="windows",
            architecture="x64",
            status=DeviceStatus.ONLINE,
            trust_state=TrustState.TRUSTED,
            capabilities=[DeviceCapability(capability_id="gpu.nvidia", available=True)],
        )
        restored = Device.from_dict(device.to_dict())
        assert restored.device_id == "device-001"
        assert restored.status is DeviceStatus.ONLINE
        assert restored.trust_state is TrustState.TRUSTED
        assert restored.has_capability("gpu.nvidia")

    def test_an_unreadable_trust_value_degrades_to_pending_not_trusted(self):
        # A corrupted or hand-edited record must not promote itself.
        device = Device.from_dict({"device_id": "x", "trust_state": "SUPER_TRUSTED"})
        assert device.trust_state is TrustState.PENDING

    def test_an_unreadable_status_degrades_to_offline_not_online(self):
        device = Device.from_dict({"device_id": "x", "status": "DEFINITELY_UP"})
        assert device.status is DeviceStatus.OFFLINE

    def test_only_trusted_and_online_devices_are_executable(self):
        device = Device(device_id="d", trust_state=TrustState.TRUSTED,
                        status=DeviceStatus.ONLINE)
        assert device.executable

        device.status = DeviceStatus.OFFLINE
        assert not device.executable

        device.status = DeviceStatus.ONLINE
        device.trust_state = TrustState.PENDING
        assert not device.executable

    def test_an_advertised_but_unavailable_capability_does_not_count(self):
        device = Device(
            device_id="d",
            capabilities=[DeviceCapability(capability_id="gpu.nvidia", available=False)],
        )
        assert device.capability("gpu.nvidia") is not None
        assert not device.has_capability("gpu.nvidia")


class TestRemoteTaskModel:
    def test_a_task_cannot_jump_from_queued_to_completed(self):
        assert not can_transition(RemoteTaskStatus.QUEUED, RemoteTaskStatus.COMPLETED)
        assert can_transition(RemoteTaskStatus.QUEUED, RemoteTaskStatus.DISPATCHING)

    def test_waiting_for_device_resumes_through_dispatching_not_running(self):
        # Resuming means re-authenticating and re-authorising, so it cannot
        # short-cut back into RUNNING.
        assert can_transition(
            RemoteTaskStatus.WAITING_FOR_DEVICE, RemoteTaskStatus.DISPATCHING
        )
        assert not can_transition(
            RemoteTaskStatus.WAITING_FOR_DEVICE, RemoteTaskStatus.RUNNING
        )

    def test_terminal_states_go_nowhere(self):
        for state in (
            RemoteTaskStatus.COMPLETED,
            RemoteTaskStatus.FAILED,
            RemoteTaskStatus.CANCELLED,
            RemoteTaskStatus.TIMEOUT,
        ):
            assert state.terminal
            assert not can_transition(state, RemoteTaskStatus.RUNNING)

    def test_a_refused_transition_leaves_the_status_alone(self):
        task = RemoteTask(target_device="d", tool="take_screenshot")
        moved, reason = task.transition(RemoteTaskStatus.COMPLETED)
        assert not moved
        assert "cannot go from" in reason
        assert task.status is RemoteTaskStatus.QUEUED

    def test_a_task_round_trips(self):
        task = RemoteTask(
            target_device="d",
            skill_id="system-monitor",
            resources={"path": ResourceRef(location="documents", relative="reports")},
        )
        restored = RemoteTask.from_dict(task.to_dict())
        assert restored.kind == "skill"
        assert restored.action == "system-monitor"
        assert restored.resources["path"].location == "documents"


# ---------------------------------------------------------------------------
# Steps 3, 5: the registry and the trust model
# ---------------------------------------------------------------------------


class TestRegistry:
    @pytest.mark.asyncio
    async def test_a_new_device_is_pending_not_trusted(self, isolated):
        from distributed.registry import registry

        device, _ = await registry.register(device_id="pc-2", name="Laptop")
        assert device.trust_state is TrustState.PENDING
        assert not device.executable

    @pytest.mark.asyncio
    async def test_this_machine_registers_as_trusted_and_local(self, isolated):
        from distributed.registry import registry

        device, _ = await registry.register(device_id="me", name="Me", is_local=True)
        assert device.is_local
        assert device.trust_state is TrustState.TRUSTED

    @pytest.mark.asyncio
    async def test_trusting_a_device_without_a_credential_is_refused(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        ok, message = await registry.trust("pc-2")
        assert not ok
        assert "pair it" in message

    @pytest.mark.asyncio
    async def test_trust_requires_a_credential_and_then_grants_execution(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        credentials.mint("pc-2")

        ok, _ = await registry.trust("pc-2")
        assert ok
        assert registry.get("pc-2").trust_state is TrustState.TRUSTED

    @pytest.mark.asyncio
    async def test_revoking_destroys_the_credential(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        credentials.mint("pc-2")
        await registry.trust("pc-2")

        ok, _ = await registry.revoke("pc-2")
        assert ok
        # Without this, revocation would be a label with a working key behind it.
        assert not credentials.has("pc-2")
        assert not registry.get("pc-2").executable

    @pytest.mark.asyncio
    async def test_re_registering_does_not_reset_a_revoked_state(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        credentials.mint("pc-2")
        await registry.trust("pc-2")
        await registry.revoke("pc-2")

        # A machine that reboots and says hello again is still revoked.
        device, message = await registry.register(device_id="pc-2", name="Laptop v2")
        assert device.trust_state is TrustState.REVOKED
        assert "already registered" in message

    @pytest.mark.asyncio
    async def test_a_blocked_device_cannot_be_trusted(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        await registry.block("pc-2")

        ok, message = await registry.trust("pc-2")
        assert not ok
        assert "blocked" in message

    @pytest.mark.asyncio
    async def test_unblocking_returns_to_pending_and_requires_pairing_again(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        await registry.block("pc-2")
        ok, _ = await registry.unblock("pc-2")

        assert ok
        assert registry.get("pc-2").trust_state is TrustState.PENDING

    @pytest.mark.asyncio
    async def test_the_local_device_cannot_revoke_or_remove_itself(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="me", is_local=True)
        assert (await registry.revoke("me"))[0] is False
        assert (await registry.remove("me"))[0] is False

    @pytest.mark.asyncio
    async def test_update_refuses_to_edit_trust_or_status(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        ok, message = await registry.update(
            "pc-2", name="Renamed", trust_state="TRUSTED", status="ONLINE"
        )
        assert ok
        assert "ignored" in message
        assert registry.get("pc-2").name == "Renamed"
        assert registry.get("pc-2").trust_state is TrustState.PENDING

    @pytest.mark.asyncio
    async def test_devices_survive_a_restart_but_come_back_offline(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2", name="Laptop")
        credentials.mint("pc-2")
        await registry.trust("pc-2")
        await registry.heartbeat(Heartbeat(device_id="pc-2"))
        assert registry.get("pc-2").status is DeviceStatus.ONLINE

        registry.clear()
        loaded = registry.load()

        assert loaded == 1
        restored = registry.get("pc-2")
        # Trust survives; reachability does not. Believing a persisted ONLINE
        # would mean dispatching into a machine that has been off for a week.
        assert restored.trust_state is TrustState.TRUSTED
        assert restored.status is DeviceStatus.OFFLINE

    @pytest.mark.asyncio
    async def test_unknown_capability_ids_are_dropped_not_stored(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        ok, message = await registry.set_capabilities(
            "pc-2",
            [
                DeviceCapability(capability_id="browser"),
                DeviceCapability(capability_id="filesystem.write.everywhere"),
            ],
        )
        assert ok
        assert "ignored unknown" in message
        assert [c.capability_id for c in registry.get("pc-2").capabilities] == ["browser"]


# ---------------------------------------------------------------------------
# Step 7: heartbeat
# ---------------------------------------------------------------------------


class TestHeartbeat:
    @pytest.mark.asyncio
    async def test_a_heartbeat_brings_a_device_online_and_clears_misses(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        registry.get("pc-2").missed_heartbeats = 2

        ok, _ = await registry.heartbeat(
            Heartbeat(device_id="pc-2", nexus_version="1.4.0")
        )
        assert ok
        device = registry.get("pc-2")
        assert device.status is DeviceStatus.ONLINE
        assert device.missed_heartbeats == 0
        assert device.nexus_version == "1.4.0"

    @pytest.mark.asyncio
    async def test_one_missed_heartbeat_does_not_mark_a_device_offline(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        credentials.mint("pc-2")
        await registry.trust("pc-2")
        await registry.heartbeat(Heartbeat(device_id="pc-2"))

        registry.heartbeat_timeout = 0.0  # everything is instantly stale
        went_offline = await registry.sweep_liveness()

        assert went_offline == []
        assert registry.get("pc-2").status is DeviceStatus.ONLINE
        assert registry.get("pc-2").missed_heartbeats == 1

    @pytest.mark.asyncio
    async def test_repeated_misses_do_mark_it_offline(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        credentials.mint("pc-2")
        await registry.trust("pc-2")
        await registry.heartbeat(Heartbeat(device_id="pc-2"))

        registry.heartbeat_timeout = 0.0
        registry.missed_limit = 3
        for _ in range(3):
            went_offline = await registry.sweep_liveness()

        assert went_offline == ["pc-2"]
        assert registry.get("pc-2").status is DeviceStatus.OFFLINE

    @pytest.mark.asyncio
    async def test_a_blocked_device_heartbeat_is_refused(self, isolated):
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        await registry.block("pc-2")

        ok, message = await registry.heartbeat(Heartbeat(device_id="pc-2"))
        assert not ok
        assert "blocked" in message

    @pytest.mark.asyncio
    async def test_heartbeats_are_persisted(self, isolated):
        from distributed.registry import registry
        from distributed.store import heartbeats

        await registry.register(device_id="pc-2")
        await registry.heartbeat(Heartbeat(device_id="pc-2"))

        rows = heartbeats.history(device_id="pc-2")
        assert len(rows) == 1
        assert rows[0]["device_id"] == "pc-2"


# ---------------------------------------------------------------------------
# Steps 4, 18: identity and the protocol
# ---------------------------------------------------------------------------


class TestIdentity:
    def test_a_minted_credential_is_long_random_and_returned_once(self, isolated):
        first = credentials.mint("pc-2")
        second = credentials.mint("pc-3")

        assert len(first) >= 64  # 32+ bytes, hex encoded
        assert first != second
        # There is no getter. The fingerprint is all that comes back afterwards.
        assert not hasattr(credentials, "reveal")
        assert credentials.fingerprint("pc-2") != first

    def test_a_fingerprint_identifies_a_credential_without_revealing_it(self, isolated):
        secret = credentials.mint("pc-2")
        fingerprint = credentials.fingerprint("pc-2")

        assert fingerprint
        assert fingerprint not in secret
        assert secret not in fingerprint
        assert credentials.fingerprint("pc-2") == fingerprint  # stable

    def test_signing_and_verifying_a_message(self, isolated):
        # The credential is filed under the peer's id on both sides, so signing
        # a message *from* pc-2 uses the key this machine holds for pc-2.
        credentials.mint("pc-2")
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2", payload={"a": 1})
        credentials.sign(message, "pc-2")

        ok, reason = credentials.verify(message)
        assert ok, reason

    def test_a_tampered_payload_fails_verification(self, isolated):
        credentials.mint("pc-2")
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2", payload={"a": 1})
        credentials.sign(message, "pc-2")

        message.payload["a"] = 2
        ok, reason = credentials.verify(message)
        assert not ok
        assert "signature" in reason

    def test_a_re_dated_message_fails_verification(self, isolated):
        # The signature covers the timestamp, so a captured message cannot be
        # replayed with a fresh clock.
        credentials.mint("pc-2")
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2")
        credentials.sign(message, "pc-2")

        message.timestamp = "2030-01-01T00:00:00.000+00:00"
        assert credentials.verify(message)[0] is False

    def test_an_unsigned_message_is_refused(self, isolated):
        credentials.mint("pc-2")
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2")

        ok, reason = credentials.verify(message)
        assert not ok
        assert "unsigned" in reason

    def test_a_message_from_a_device_we_hold_no_key_for_is_refused(self, isolated):
        message = Message(type=MessageType.TASK_REQUEST, device_id="stranger")
        message.signature = "a" * 64

        ok, reason = credentials.verify(message)
        assert not ok
        assert "no credential" in reason

    def test_a_credential_written_with_whitespace_bytes_still_verifies(self, isolated, tmp_path):
        # `memory.integrity` documents this trap: stripping a random key that
        # begins or ends with an ASCII whitespace byte corrupts it silently.
        store = CredentialStore()
        path = store.directory / "pc-9.key"
        path.write_bytes(b"\x20" + b"k" * 46 + b"\x0d")

        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-9")
        store.sign(message, "pc-9")
        assert store.verify(message)[0] is True

    def test_this_machine_has_a_stable_identity(self, isolated):
        first = local.device_id
        local.reset_cache()
        assert local.device_id == first
        assert first.startswith("device_")


class TestProtocol:
    def test_the_envelope_carries_everything_the_spec_lists(self):
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2", payload={"x": 1})
        body = message.to_dict()
        for field in ("message_id", "device_id", "timestamp", "type", "payload",
                      "protocol_version"):
            assert field in body
        assert body["protocol_version"] == PROTOCOL_VERSION

    def test_only_the_same_major_protocol_version_is_accepted(self):
        assert compatible("1.0")
        assert compatible("1.7")
        assert not compatible("2.0")
        assert not compatible("")

    def test_an_unknown_message_type_is_a_protocol_error(self):
        from distributed.protocol import ProtocolError

        with pytest.raises(ProtocolError):
            Message.from_dict({"type": "DELETE_EVERYTHING"})

    def test_a_repeated_message_id_is_refused_not_silently_dropped(self):
        guard = ReplayGuard()
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2")

        assert guard.check(message)[0] is True
        ok, reason = guard.check(message)
        assert not ok
        assert "already been processed" in reason

    def test_a_stale_message_is_refused(self):
        guard = ReplayGuard(window=1.0)
        message = Message(type=MessageType.TASK_REQUEST, device_id="pc-2")
        message.timestamp = "2020-01-01T00:00:00.000+00:00"

        ok, reason = guard.check(message)
        assert not ok
        assert "out of date" in reason

    def test_two_distinct_messages_both_pass(self):
        guard = ReplayGuard()
        assert guard.check(Message(type=MessageType.TASK_REQUEST, device_id="a"))[0]
        assert guard.check(Message(type=MessageType.TASK_REQUEST, device_id="a"))[0]


# ---------------------------------------------------------------------------
# Step 6: pairing
# ---------------------------------------------------------------------------


class TestPairing:
    @pytest.mark.asyncio
    async def test_a_pairing_request_grants_nothing_on_its_own(self, isolated):
        from distributed.pairing import broker
        from distributed.registry import registry

        request, _ = await broker.request(device_id="pc-2", name="Laptop")
        assert request is not None
        assert request.verification_code.isdigit()
        assert len(request.verification_code) == 6
        # Nothing is registered and nothing is trusted until a human approves.
        assert registry.get("pc-2") is None

    @pytest.mark.asyncio
    async def test_approving_registers_mints_and_trusts(self, isolated):
        from distributed.pairing import broker
        from distributed.registry import registry

        request, _ = await broker.request(device_id="pc-2", name="Laptop")
        result, error = await broker.approve(request.request_id)

        assert error == ""
        assert result["credential"]
        assert result["trusted"] is True
        assert registry.get("pc-2").trust_state is TrustState.TRUSTED
        assert credentials.has("pc-2")

    @pytest.mark.asyncio
    async def test_an_expired_request_cannot_be_approved(self, isolated):
        from distributed.pairing import broker

        request, _ = await broker.request(device_id="pc-2", ttl=30.0)
        request.expires_at = "2020-01-01T00:00:00.000+00:00"

        result, error = await broker.approve(request.request_id)
        assert result is None
        assert error == "PAIRING_EXPIRED"

    @pytest.mark.asyncio
    async def test_expired_requests_are_swept_away(self, isolated):
        from distributed.pairing import broker

        request, _ = await broker.request(device_id="pc-2")
        request.expires_at = "2020-01-01T00:00:00.000+00:00"

        assert broker.sweep() == 1
        assert broker.pending() == []

    @pytest.mark.asyncio
    async def test_denying_leaves_the_device_unregistered(self, isolated):
        from distributed.pairing import broker
        from distributed.registry import registry

        request, _ = await broker.request(device_id="pc-2")
        ok, _ = await broker.deny(request.request_id)

        assert ok
        assert registry.get("pc-2") is None
        assert broker.get(request.request_id) is None

    @pytest.mark.asyncio
    async def test_a_blocked_device_cannot_reopen_the_conversation(self, isolated):
        from distributed.pairing import broker
        from distributed.registry import registry

        await registry.register(device_id="pc-2")
        await registry.block("pc-2")

        request, error = await broker.request(device_id="pc-2")
        assert request is None
        assert "blocked" in error

    @pytest.mark.asyncio
    async def test_asking_twice_replaces_the_request_rather_than_queueing_two(self, isolated):
        from distributed.pairing import broker

        first, _ = await broker.request(device_id="pc-2")
        second, _ = await broker.request(device_id="pc-2")

        pending = broker.pending()
        assert len(pending) == 1
        assert pending[0].request_id == second.request_id
        assert broker.get(first.request_id) is None

    def test_an_expired_request_reports_itself_expired(self):
        request = PairingRequest(
            device_id="pc-2", expires_at="2020-01-01T00:00:00.000+00:00"
        )
        assert request.expired


# ---------------------------------------------------------------------------
# Steps 8, 9, 22, 23: capability and resource discovery
# ---------------------------------------------------------------------------


class TestCapabilities:
    def test_the_capability_vocabulary_is_closed(self):
        assert Capability.valid("gpu.nvidia")
        assert Capability.valid("application.chrome")
        assert not Capability.valid("filesystem.write.everywhere")
        assert not Capability.valid("application.")
        assert not Capability.valid("")

    def test_a_tools_requirements_come_from_the_registry(self):
        assert Capability.FILESYSTEM_READ in required_for_tool("read_file")
        assert Capability.FILESYSTEM_WRITE in required_for_tool("delete_file")
        assert Capability.BROWSER in required_for_tool("browser_open")
        assert Capability.DESKTOP_CONTROL in required_for_tool("open_application")

    def test_an_unregistered_tool_needs_something_impossible(self):
        # "We know of no such tool" must not read as "it needs nothing".
        assert required_for_tool("rm_minus_rf") == ["unknown.tool"]

    def test_a_skills_requirements_come_from_its_manifest(self):
        required = required_for_skill(
            {
                "permissions": ["filesystem.write", "browser.read"],
                "tools": ["create_folder"],
                "applications": ["chrome"],
            }
        )
        assert Capability.SKILLS in required
        assert Capability.FILESYSTEM_WRITE in required
        assert Capability.BROWSER in required
        assert "application.chrome" in required

    def test_this_machine_advertises_a_readable_description(self, isolated):
        from distributed.capabilities import advertisement

        payload = advertisement()
        assert payload["device_id"] == local.device_id
        assert payload["capabilities"]
        assert all(
            Capability.valid(c["capability_id"]) for c in payload["capabilities"]
        )

    def test_the_advertisement_carries_no_secrets(self, isolated):
        import json

        from distributed.capabilities import advertisement

        blob = json.dumps(advertisement()).lower()
        for forbidden in ("api_key", "nvidia_api_key", "password", "token", "secret"):
            assert forbidden not in blob

    def test_resource_discovery_reports_totals_not_process_lists(self, isolated):
        from distributed.capabilities import discover_resources

        resources = discover_resources()
        payload = resources.to_dict()
        # Coarse hardware facts and approved application keys, nothing else.
        assert set(payload) == {
            "cpu_cores", "cpu_percent", "memory_total_gb", "memory_available_gb",
            "disk_total_gb", "disk_free_gb", "gpu_available", "gpu_vendor",
            "gpu_model", "vram_total_mb", "vram_used_mb", "cuda_available",
            "applications", "collected_at",
        }

    def test_a_camera_is_advertised_as_unavailable_rather_than_omitted(self, isolated):
        from distributed.capabilities import discover

        camera = next(
            (c for c in discover() if c.capability_id == Capability.CAMERA), None
        )
        assert camera is not None
        assert camera.available is False

    def test_advertised_write_locations_match_what_policy_would_allow(self, isolated):
        from distributed.capabilities import discover

        write = next(
            c for c in discover() if c.capability_id == Capability.FILESYSTEM_WRITE
        )
        assert "sandbox" in write.constraints["locations"]


# ---------------------------------------------------------------------------
# Step 12: tool execution scope
# ---------------------------------------------------------------------------


class TestExecutionScope:
    def test_coordinate_and_stateful_input_tools_are_local_only(self):
        from automation.registry import registry as tools

        for name in ("mouse_move", "mouse_drag", "mouse_scroll", "get_pointer_state",
                     "key_down", "key_up"):
            assert not tools.remotable(name), name

    def test_ordinary_tools_may_be_dispatched(self):
        from automation.registry import registry as tools

        for name in ("create_folder", "read_file", "browser_open", "open_application",
                     "take_screenshot"):
            assert tools.remotable(name), name

    def test_the_scope_appears_in_the_catalogue(self):
        from automation.registry import registry as tools

        entry = next(t for t in tools.catalogue() if t["name"] == "mouse_move")
        assert entry["scope"] == "local"


# ---------------------------------------------------------------------------
# Steps 15, 17, 21: transfer safety, transport, device-specific resources
# ---------------------------------------------------------------------------


class TestTransferSafety:
    def test_a_payload_carrying_a_credential_is_refused(self):
        from distributed.permissions import TransferRefused, assert_transferable

        with pytest.raises(TransferRefused) as caught:
            assert_transferable({"url": "https://x", "api_key": "sk-123"})
        assert "api_key" in caught.value.keys

    def test_nested_credentials_are_found_too(self):
        from distributed.permissions import find_secrets

        found = find_secrets({"auth": {"headers": {"authorization": "Bearer x"}}})
        assert "authorization" in found

    def test_ordinary_parameters_pass(self):
        from distributed.permissions import assert_transferable

        assert_transferable({"path": "reports", "text": "hello", "name": "notepad"})

    def test_controller_absolute_paths_are_detected(self):
        from distributed.permissions import contains_absolute_path

        offenders = contains_absolute_path(
            {"path": "C:\\Projects\\Nexus", "name": "notepad", "other": "reports/q1"}
        )
        assert offenders == ["path"]


class TestTransportSecurity:
    def test_https_and_wss_are_accepted(self):
        assert_secure("https://pc-2.local:8443")
        assert_secure("wss://pc-2.local:8443")

    def test_plain_http_to_another_host_is_refused(self, production_mode):
        with pytest.raises(TransportError) as caught:
            assert_secure("http://192.168.1.50:8000")
        assert caught.value.code.value == "TRANSPORT_INSECURE"

    def test_plain_http_to_loopback_is_refused_in_production(self, production_mode):
        with pytest.raises(TransportError):
            assert_secure("http://127.0.0.1:8000")

    def test_loopback_http_is_allowed_only_in_test_mode(self, test_mode):
        assert_secure("http://127.0.0.1:8000")

    def test_a_device_with_no_address_has_no_channel(self, isolated):
        from distributed.transport import transports

        device = Device(device_id="pc-2", name="Laptop")
        with pytest.raises(TransportError) as caught:
            transports.resolve(device)
        assert "no address" in caught.value.message


class TestDeviceSpecificResources:
    def test_a_named_location_resolves_through_this_devices_own_confinement(self, isolated):
        from distributed.permissions import resolve_reference

        path = resolve_reference(ResourceRef(location="sandbox", relative="reports"))
        assert path.name == "reports"
        assert "sandbox" in str(path).lower()

    def test_a_traversal_out_of_the_location_is_refused(self, isolated):
        from distributed.permissions import resolve_reference

        with pytest.raises(ValueError) as caught:
            resolve_reference(ResourceRef(location="sandbox", relative="../../Windows"))
        assert "outside" in str(caught.value)

    def test_an_absolute_remainder_is_refused(self, isolated):
        from distributed.permissions import resolve_reference

        with pytest.raises(ValueError) as caught:
            resolve_reference(ResourceRef(location="sandbox", relative="C:\\Windows"))
        assert "absolute" in str(caught.value)

    def test_the_same_reference_resolves_differently_on_different_devices(self, isolated,
                                                                         tmp_path,
                                                                         monkeypatch):
        # The point of step 21: "documents" is not one place in the world.
        from distributed.permissions import resolve_reference

        first = resolve_reference(ResourceRef(location="sandbox", relative="work"))

        monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "other-machine")
        second = resolve_reference(ResourceRef(location="sandbox", relative="work"))

        assert first != second


# ---------------------------------------------------------------------------
# Step 36: observability
# ---------------------------------------------------------------------------


class TestObservability:
    def test_a_timing_record_has_nowhere_to_put_a_payload(self):
        from distributed.observability import TaskTiming

        timing = TaskTiming(task_id="t", target_device="d")
        fields = set(timing.to_dict())
        for forbidden in ("parameters", "output", "payload", "content", "text"):
            assert forbidden not in fields

    def test_network_latency_is_derived_and_never_negative(self):
        from distributed.observability import TaskTiming

        honest = TaskTiming(task_id="t", target_device="d", round_trip_ms=500,
                            execution_ms=300)
        assert honest.network_ms == 200

        over_reported = TaskTiming(task_id="t", target_device="d", round_trip_ms=100,
                                   execution_ms=900)
        assert over_reported.network_ms == 0

    def test_failure_rate_and_availability_are_computed_from_counters(self):
        from distributed.observability import DistributedMetrics, TaskTiming

        metrics = DistributedMetrics()
        metrics.record(TaskTiming(task_id="1", target_device="d", success=True, total_ms=10))
        metrics.record(TaskTiming(task_id="2", target_device="d", success=False, total_ms=20))
        metrics.heartbeat_window("d", answered=True)
        metrics.heartbeat_window("d", answered=False)

        snapshot = metrics.snapshot()
        device = snapshot["devices"][0]
        assert device["failure_rate"] == 0.5
        assert device["availability"] == 0.5
        assert snapshot["totals"]["completed"] == 1


# ---------------------------------------------------------------------------
# Step 35: persistence
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_a_tampered_device_record_is_refused(self, isolated):
        import json

        from distributed.store import devices as device_store

        device = Device(device_id="pc-2", trust_state=TrustState.PENDING)
        device_store.save(device)

        path = device_store.directory / "pc-2.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["trust_state"] = "TRUSTED"  # the attack this check exists for
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert device_store.load("pc-2") is None

    def test_remote_task_output_is_not_written_to_history(self, isolated):
        from distributed.store import tasks as task_store

        task = RemoteTask(target_device="pc-2", tool="read_file")
        task.status = RemoteTaskStatus.COMPLETED
        task.output = {"data": {"content": "the contents of somebody's private file"}}
        task_store.finish(task)

        rows = task_store.history()
        assert rows[0]["output"] == {}
        assert rows[0]["output_keys"] == ["data"]

    def test_interrupted_tasks_are_parked_never_replayed(self, isolated):
        from distributed.store import tasks as task_store

        task = RemoteTask(target_device="pc-2", tool="create_folder")
        task.status = RemoteTaskStatus.RUNNING
        task_store.save(task)

        interrupted = task_store.sweep()
        assert len(interrupted) == 1
        assert interrupted[0].status is RemoteTaskStatus.WAITING_FOR_DEVICE
        assert "your decision" in interrupted[0].error
