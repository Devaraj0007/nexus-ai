"""Phase 14 devices API: step 34.

Driven through the real FastAPI app, so the wiring is tested along with the
handlers. `DATA_DIR` is repointed before the TestClient enters its lifespan,
because startup now registers this machine as a device and reads the device
store.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.config as config_module
from app.main import app
from distributed.identity import local


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    local.reset_cache()

    from distributed.dispatch import dispatcher
    from distributed.observability import metrics
    from distributed.pairing import broker
    from distributed.protocol import guard
    from distributed.registry import registry as device_registry
    from distributed.transport import transports
    from skills.registry import registry as skill_registry
    from workflows.notifications import notifications
    from workflows.scheduler import scheduler
    from workflows.triggers import router

    for reset in (
        skill_registry.clear, router.clear, scheduler.clear, notifications.clear,
        device_registry.clear, broker.clear, dispatcher.clear, transports.clear,
        guard.forget_all, metrics.clear,
    ):
        reset()

    with TestClient(app) as test_client:
        yield test_client

    for reset in (
        skill_registry.clear, router.clear, scheduler.clear, notifications.clear,
        device_registry.clear, broker.clear, dispatcher.clear, transports.clear,
        guard.forget_all, metrics.clear,
    ):
        reset()
    local.reset_cache()


class TestListingAndStatus:
    def test_this_machine_is_registered_at_startup(self, client):
        response = client.get("/api/devices")
        assert response.status_code == 200

        body = response.json()
        assert body["count"] >= 1
        local_devices = [d for d in body["devices"] if d["is_local"]]
        assert len(local_devices) == 1
        assert local_devices[0]["trust_state"] == "TRUSTED"
        assert local_devices[0]["capabilities"]

    def test_status_reports_the_protocol_and_the_heartbeat_settings(self, client):
        body = client.get("/api/devices/status").json()
        assert body["protocol_version"] == "1.0"
        assert body["heartbeat_timeout"] > 0
        assert body["missed_limit"] >= 2

    def test_metrics_start_empty_and_carry_no_payload_fields(self, client):
        body = client.get("/api/devices/metrics").json()
        assert body["totals"]["dispatched"] == 0
        assert body["recent"] == []

    def test_an_unknown_device_is_404(self, client):
        assert client.get("/api/devices/nope").status_code == 404


class TestRegistrationAndTrust:
    def test_a_registered_device_arrives_pending(self, client):
        body = client.post(
            "/api/devices",
            json={"device_id": "pc-2", "name": "Laptop", "platform": "windows"},
        ).json()

        assert body["device"]["trust_state"] == "PENDING"
        assert body["device"]["executable"] is False

    def test_trusting_without_a_credential_is_refused(self, client):
        client.post("/api/devices", json={"device_id": "pc-2"})
        response = client.post("/api/devices/pc-2/trust")

        assert response.status_code == 409
        assert "pair it" in response.json()["detail"]

    def test_blocking_then_unblocking_returns_it_to_pending(self, client):
        client.post("/api/devices", json={"device_id": "pc-2"})

        assert client.post("/api/devices/pc-2/block").json()["trust_state"] == "BLOCKED"
        assert client.post("/api/devices/pc-2/unblock").json()["trust_state"] == "PENDING"

    def test_a_device_can_be_renamed_but_not_re_trusted_by_patch(self, client):
        client.post("/api/devices", json={"device_id": "pc-2", "name": "Old"})
        body = client.patch("/api/devices/pc-2", json={"name": "New"}).json()

        assert body["device"]["name"] == "New"
        assert body["device"]["trust_state"] == "PENDING"

    def test_removing_a_device_forgets_it(self, client):
        client.post("/api/devices", json={"device_id": "pc-2"})
        assert client.delete("/api/devices/pc-2").json()["removed"] is True
        assert client.get("/api/devices/pc-2").status_code == 404

    def test_the_local_device_cannot_be_removed(self, client):
        response = client.delete(f"/api/devices/{local.device_id}")
        assert response.status_code == 409


class TestPairingEndpoints:
    def test_the_full_pairing_flow(self, client):
        raised = client.post(
            "/api/devices/pair",
            json={"device_id": "pc-2", "name": "Laptop", "platform": "windows"},
        ).json()

        assert len(raised["pairing"]["verification_code"]) == 6
        assert client.get("/api/devices/pairings").json()["count"] == 1

        approved = client.post(
            f"/api/devices/pairings/{raised['pairing']['request_id']}/approve"
        ).json()

        assert approved["trusted"] is True
        assert len(approved["credential"]) >= 64
        assert client.get("/api/devices/pc-2").json()["trust_state"] == "TRUSTED"

    def test_the_credential_is_never_returned_again(self, client):
        raised = client.post("/api/devices/pair", json={"device_id": "pc-2"}).json()
        approved = client.post(
            f"/api/devices/pairings/{raised['pairing']['request_id']}/approve"
        ).json()
        secret = approved["credential"]

        detail = client.get("/api/devices/pc-2").json()
        assert "credential" not in detail
        assert secret not in str(detail)
        # Only a fingerprint, which identifies it without revealing it.
        assert detail["credential_fingerprint"]
        assert detail["has_credential"] is True

    def test_denying_leaves_nothing_behind(self, client):
        raised = client.post("/api/devices/pair", json={"device_id": "pc-2"}).json()
        client.post(f"/api/devices/pairings/{raised['pairing']['request_id']}/deny")

        assert client.get("/api/devices/pairings").json()["count"] == 0
        assert client.get("/api/devices/pc-2").status_code == 404

    def test_approving_an_unknown_request_is_409(self, client):
        assert client.post("/api/devices/pairings/nope/approve").status_code == 409


class TestTaskEndpoints:
    def test_a_task_naming_both_a_tool_and_a_skill_is_refused(self, client):
        response = client.post(
            "/api/devices/tasks",
            json={"target_device": "pc-2", "tool": "create_folder", "skill_id": "x"},
        )
        assert response.status_code == 400
        assert "exactly one" in response.json()["detail"]

    def test_a_task_naming_neither_is_refused(self, client):
        response = client.post("/api/devices/tasks", json={"target_device": "pc-2"})
        assert response.status_code == 400

    def test_a_task_for_an_untrusted_device_is_refused_with_a_reason(self, client):
        client.post("/api/devices", json={"device_id": "pc-2", "name": "Laptop"})
        body = client.post(
            "/api/devices/tasks",
            json={
                "target_device": "pc-2",
                "tool": "create_folder",
                "parameters": {"name": "x", "location": "sandbox"},
            },
        ).json()

        assert body["dispatched"] is False
        assert body["error_code"] == "DEVICE_UNTRUSTED"

    def test_a_queued_task_can_be_created_without_dispatching(self, client):
        client.post("/api/devices", json={"device_id": "pc-2"})
        body = client.post(
            "/api/devices/tasks",
            json={
                "target_device": "pc-2",
                "tool": "create_folder",
                "parameters": {"name": "x", "location": "sandbox"},
                "dispatch": False,
            },
        ).json()

        assert body["dispatched"] is False
        assert body["task"]["status"] == "QUEUED"

        task_id = body["task"]["task_id"]
        assert client.get(f"/api/devices/tasks/{task_id}").json()["status"] == "QUEUED"

        cancelled = client.post(f"/api/devices/tasks/{task_id}/cancel").json()
        assert cancelled["cancelled"] is True

    def test_an_unknown_task_is_404(self, client):
        assert client.get("/api/devices/tasks/nope").status_code == 404

    def test_history_is_readable(self, client):
        body = client.get("/api/devices/tasks/history").json()
        assert body["history"] == []


class TestMessageEndpoint:
    def test_an_unauthenticated_message_is_rejected_not_executed(self, client):
        response = client.post(
            "/api/devices/messages",
            json={
                "type": "TASK_REQUEST",
                "device_id": "stranger",
                "message_id": "m1",
                "timestamp": "2026-08-17T00:00:00.000+00:00",
                "protocol_version": "1.0",
                "payload": {"task": {"task_id": "t1", "tool": "create_folder"}},
                "signature": "0" * 64,
            },
        )

        assert response.status_code == 200  # a refusal is an answer, not an error
        body = response.json()
        assert body["type"] == "TASK_REJECTED"
        assert body["payload"]["error_code"] in {
            "AUTHENTICATION_FAILED", "REPLAY_DETECTED"
        }

    def test_a_malformed_body_is_a_400(self, client):
        response = client.post(
            "/api/devices/messages", content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 400

    def test_an_unknown_message_type_is_refused(self, client):
        body = client.post(
            "/api/devices/messages",
            json={"type": "DROP_TABLES", "device_id": "x", "payload": {}},
        ).json()
        assert body["payload"]["error_code"] == "PROTOCOL_MISMATCH"

    def test_a_future_protocol_version_is_refused(self, client):
        body = client.post(
            "/api/devices/messages",
            json={
                "type": "TASK_REQUEST",
                "device_id": "x",
                "message_id": "m2",
                "timestamp": "2026-08-17T00:00:00.000+00:00",
                "protocol_version": "9.0",
                "payload": {},
                "signature": "",
            },
        ).json()
        assert body["payload"]["error_code"] == "PROTOCOL_MISMATCH"
