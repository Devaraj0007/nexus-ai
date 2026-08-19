"""Phase 13 skills API: step 20.

Driven through the real FastAPI app, so the wiring is tested along with the
handlers.

`DATA_DIR` is repointed before the TestClient enters its lifespan: startup now
registers built-in skills and restores persisted ones, which reads and writes the
data directory.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.config as config_module
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")

    from skills.registry import registry as skill_registry
    from workflows.notifications import notifications
    from workflows.scheduler import scheduler
    from workflows.triggers import router

    skill_registry.clear()
    router.clear()
    scheduler.clear()
    notifications.clear()

    with TestClient(app) as test_client:
        yield test_client

    skill_registry.clear()
    router.clear()
    scheduler.clear()
    notifications.clear()


@pytest.fixture
def fake_executor(monkeypatch):
    class FakeOutcome:
        success = True
        error = ""
        policy_blocked = False
        permission_denied = False
        hijacked = False
        result = {"message": "done", "data": {"cpu_percent": 10.0, "gpu": {"available": False},
                                              "memory": {}, "disk": {}, "static": {}}, "evidence": None}
        verification = None
        observation = None

    async def run(plan_step, task_id=""):
        return FakeOutcome()

    from agent import executor as executor_module

    monkeypatch.setattr(executor_module.executor, "run", run)


def declarative(name: str, **overrides) -> dict:
    base = {
        "name": name,
        "version": "1.0.0",
        "description": f"{name} skill",
        "kind": "declarative",
        "permissions": [],
        "tools": ["take_screenshot"],
        "steps": [{"tool": "take_screenshot", "output_key": "shot"}],
        "nexus_version": ">=1.0",
    }
    base.update(overrides)
    return base


class TestListing:
    def test_the_six_builtins_are_listed(self, client):
        body = client.get("/api/skills").json()
        assert body["count"] == 6
        names = {s["skill_id"] for s in body["skills"]}
        assert names == {
            "system-monitor", "browser-research", "document-generator",
            "file-organizer", "developer-assistant", "job-research",
        }

    def test_capabilities_only_offer_enabled_skills(self, client):
        body = client.get("/api/skills/capabilities").json()
        # Only System Monitor needs no permission, so only it is available.
        assert body["available_skills"] == ["system-monitor"]
        assert body["tool_count"] > 0

    def test_search_matches_by_tool(self, client):
        body = client.get("/api/skills/search?q=browser_search").json()
        assert {s["skill_id"] for s in body["skills"]} >= {"browser-research", "job-research"}

    def test_an_unknown_skill_is_404(self, client):
        assert client.get("/api/skills/ghost").status_code == 404

    def test_a_skill_detail_includes_validation(self, client):
        body = client.get("/api/skills/system-monitor").json()
        assert body["validation"]["valid"] is True
        assert body["trust"] == "trusted"


class TestValidateAndInstall:
    def test_validating_does_not_install(self, client):
        body = client.post("/api/skills/validate", json={"manifest": declarative("probe")}).json()
        assert body["valid"] is True
        assert client.get("/api/skills/probe").status_code == 404

    def test_an_invalid_manifest_is_422(self, client):
        response = client.post(
            "/api/skills/install",
            json={"manifest": declarative("bad", tools=["run_shell"],
                                          steps=[{"tool": "run_shell"}])},
        )
        assert response.status_code == 422
        assert any(
            i["code"] == "unknown_tool" for i in response.json()["detail"]["errors"]
        )

    def test_installing_never_enables(self, client):
        body = client.post(
            "/api/skills/install", json={"manifest": declarative("fresh")}
        ).json()
        assert body["skill"]["status"] == "installed"

    def test_an_installed_skill_defaults_to_unknown_trust(self, client):
        body = client.post(
            "/api/skills/install", json={"manifest": declarative("stranger")}
        ).json()
        assert body["skill"]["trust"] == "unknown"

    def test_a_manifest_with_a_code_field_is_refused(self, client):
        response = client.post(
            "/api/skills/install",
            json={"manifest": declarative("evil", code="import os")},
        )
        assert response.status_code == 422
        assert any(
            i["code"] == "forbidden_field" for i in response.json()["detail"]["errors"]
        )

    def test_an_unknown_trust_level_is_400(self, client):
        response = client.post(
            "/api/skills/install",
            json={"manifest": declarative("x"), "trust": "super-trusted"},
        )
        assert response.status_code == 400


class TestPermissionsAndEnabling:
    def test_enabling_without_permission_is_409(self, client):
        response = client.post("/api/skills/document-generator/enable")
        assert response.status_code == 409
        assert "filesystem.write" in response.json()["detail"]

    def test_granting_then_enabling(self, client):
        client.post(
            "/api/skills/document-generator/permissions",
            json={"permission": "filesystem.write"},
        )
        assert client.post("/api/skills/document-generator/enable").status_code == 200

    def test_a_scoped_grant_is_recorded(self, client):
        body = client.post(
            "/api/skills/document-generator/permissions",
            json={"permission": "filesystem.write", "scope": "documents/Reports"},
        ).json()
        assert body["granted"][0]["scope"] == "documents/Reports"

    def test_granting_an_undeclared_permission_is_409(self, client):
        response = client.post(
            "/api/skills/system-monitor/permissions", json={"permission": "camera"}
        )
        assert response.status_code == 409
        assert "does not ask for" in response.json()["detail"]

    def test_an_unknown_permission_is_400(self, client):
        response = client.post(
            "/api/skills/system-monitor/permissions", json={"permission": "root.all"}
        )
        assert response.status_code == 400

    def test_revoking_disables_the_skill(self, client):
        client.post(
            "/api/skills/document-generator/permissions",
            json={"permission": "filesystem.write"},
        )
        client.post("/api/skills/document-generator/enable")
        body = client.delete(
            "/api/skills/document-generator/permissions/filesystem.write"
        ).json()
        assert body["status"] == "disabled"

    def test_disabling_and_re_enabling(self, client):
        assert client.post("/api/skills/system-monitor/disable").status_code == 200
        assert client.get("/api/skills/system-monitor").json()["status"] == "disabled"
        assert client.post("/api/skills/system-monitor/enable").status_code == 200


class TestTrust:
    def test_setting_trust_is_its_own_endpoint(self, client):
        client.post("/api/skills/install", json={"manifest": declarative("stranger")})
        body = client.post(
            "/api/skills/stranger/trust", json={"trust": "trusted"}
        ).json()
        assert body["trust"] == "trusted"

    def test_an_unknown_trust_value_is_400(self, client):
        response = client.post(
            "/api/skills/system-monitor/trust", json={"trust": "very-trusted"}
        )
        assert response.status_code == 400

    def test_withdrawing_trust_disables_a_python_skill(self, client):
        client.post("/api/skills/system-monitor/trust", json={"trust": "untrusted"})
        assert client.get("/api/skills/system-monitor").json()["status"] == "disabled"

    def test_a_blocked_skill_cannot_be_enabled(self, client):
        client.post("/api/skills/system-monitor/trust", json={"trust": "blocked"})
        response = client.post("/api/skills/system-monitor/enable")
        assert response.status_code == 409
        assert "blocked" in response.json()["detail"]


class TestExecution:
    def test_executing_an_enabled_skill(self, client, fake_executor):
        body = client.post(
            "/api/skills/system-monitor/execute", json={"inputs": {"include_processes": False}}
        ).json()
        assert body["status"] == "success"
        assert body["output"]["available"] is True

    def test_executing_a_disabled_skill_reports_the_standard_code(self, client, fake_executor):
        client.post("/api/skills/system-monitor/disable")
        body = client.post("/api/skills/system-monitor/execute", json={"inputs": {}}).json()
        assert body["status"] == "failed"
        assert body["error_code"] == "SKILL_DISABLED"

    def test_a_once_grant_cannot_exceed_the_manifest(self, client, fake_executor):
        """The API must not hand a skill something it never asked for."""
        response = client.post(
            "/api/skills/system-monitor/execute",
            json={"inputs": {}, "once_permissions": [{"permission": "filesystem.write"}]},
        )
        assert response.status_code == 409
        assert "does not ask for" in response.json()["detail"]

    def test_an_execution_appears_in_history(self, client, fake_executor):
        client.post("/api/skills/system-monitor/execute", json={"inputs": {}})
        body = client.get("/api/skills/executions?skill_id=system-monitor").json()
        assert body["count"] == 1
        assert body["executions"][0]["status"] == "success"

    def test_lifecycle_events_are_recorded(self, client):
        client.post("/api/skills/system-monitor/disable")
        events = client.get("/api/skills/events").json()["events"]
        assert any(e["event"] == "disabled" for e in events)


class TestSelectionAndComposition:
    def test_selecting_by_name_needs_no_model(self, client):
        body = client.post(
            "/api/skills/select", json={"request": "run system-monitor", "allow_ai": False}
        ).json()
        assert body["ok"] is True
        assert body["skill_id"] == "system-monitor"

    def test_an_invented_name_is_refused_with_alternatives(self, client):
        body = client.post(
            "/api/skills/select", json={"request": "use the mind-reader skill", "allow_ai": False}
        ).json()
        assert body["ok"] is False
        assert body["error_code"] == "CAPABILITY_UNAVAILABLE"
        assert "system-monitor" in body["alternatives"]

    def test_composing_two_skills(self, client, fake_executor):
        client.post(
            "/api/skills/document-generator/permissions",
            json={"permission": "filesystem.write"},
        )
        client.post("/api/skills/document-generator/enable")

        body = client.post(
            "/api/skills/compose",
            json={
                "steps": [
                    {"skill_id": "system-monitor", "inputs": {"include_processes": False}},
                    {
                        "skill_id": "document-generator",
                        "inputs": {"title": "System", "path": "documents/system.md"},
                    },
                ]
            },
        ).json()
        assert body["ok"] is True, body["reason"]
        assert len(body["results"]) == 2

    def test_a_chain_naming_a_disabled_skill_fails_at_that_step(self, client, fake_executor):
        body = client.post(
            "/api/skills/compose",
            json={"steps": [{"skill_id": "browser-research", "inputs": {"query": "x"}}]},
        ).json()
        assert body["ok"] is False
        assert body["failed_at"] == "browser-research"


class TestUpdateAndRollback:
    def test_update_then_rollback(self, client):
        client.post("/api/skills/install", json={"manifest": declarative("versioned")})
        updated = client.post(
            "/api/skills/versioned/update",
            json={"manifest": declarative("versioned", version="2.0.0")},
        )
        assert updated.status_code == 200
        assert client.get("/api/skills/versioned").json()["version"] == "2.0.0"

        rolled = client.post("/api/skills/versioned/rollback")
        assert rolled.status_code == 200
        assert client.get("/api/skills/versioned").json()["version"] == "1.0.0"

    def test_rollback_without_history_is_409(self, client):
        client.post("/api/skills/install", json={"manifest": declarative("fresh")})
        assert client.post("/api/skills/fresh/rollback").status_code == 409

    def test_removing(self, client):
        client.post("/api/skills/install", json={"manifest": declarative("temp")})
        assert client.delete("/api/skills/temp").status_code == 200
        assert client.get("/api/skills/temp").status_code == 404


class TestDeveloperMode:
    def test_listing_packages_when_there_are_none(self, client):
        body = client.get("/api/skills/dev/packages").json()
        assert body["packages"] == []
        assert "packages" in body["directory"]

    def test_inspecting_a_missing_package_is_404(self, client):
        assert client.get("/api/skills/dev/nothing/inspect").status_code == 404

    def test_reloading_an_unknown_package_is_409(self, client):
        assert client.post("/api/skills/dev/nothing/reload").status_code == 409

    def test_a_traversal_package_name_is_refused(self, client):
        assert client.get("/api/skills/dev/..%2F..%2Fbackend/inspect").status_code in {404, 400}
