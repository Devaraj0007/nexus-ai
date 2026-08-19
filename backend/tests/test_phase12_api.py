"""Phase 12 workflow API: step 42.

Driven through the real FastAPI app, so what is tested is the wiring as well as
the handlers.

`DATA_DIR` is repointed *before* the TestClient enters its lifespan. The app's
startup now restores schedules, sweeps interrupted runs and registers triggers,
all of which read and write the data directory — without this the suite would
operate on the user's real workflow history.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.config as config_module
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")

    from workflows.notifications import notifications
    from workflows.scheduler import scheduler
    from workflows.triggers import router

    router.clear()
    scheduler.clear()
    notifications.clear()

    with TestClient(app) as test_client:
        yield test_client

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
        result = {"message": "done", "data": {}, "evidence": None}
        verification = None
        observation = None

    async def run(plan_step, task_id=""):
        return FakeOutcome()

    from agent import executor as executor_module

    monkeypatch.setattr(executor_module.executor, "run", run)


def make(client, key="daily_workspace") -> str:
    response = client.post(f"/api/workflows/templates/{key}")
    assert response.status_code == 200, response.text
    return response.json()["workflow"]["workflow_id"]


class TestCatalogue:
    def test_templates_are_listed(self, client):
        body = client.get("/api/workflows/templates").json()
        assert len(body["templates"]) == 7
        assert all(t["steps"] > 0 for t in body["templates"])

    def test_an_unknown_template_is_404(self, client):
        assert client.post("/api/workflows/templates/nonexistent").status_code == 404

    def test_the_list_starts_empty(self, client):
        body = client.get("/api/workflows").json()
        assert body["count"] == 0
        assert body["active_runs"] == []

    def test_status_reports_the_watchers(self, client):
        body = client.get("/api/workflows/status").json()
        assert "schedules" in body
        assert body["scheduler_running"] is True
        assert body["max_concurrent"] >= 1


class TestCrud:
    def test_creating_from_a_template(self, client):
        workflow_id = make(client)
        body = client.get(f"/api/workflows/{workflow_id}").json()
        assert body["name"] == "Daily Workspace"
        assert body["status"] == "draft"
        assert body["validation"]["valid"] is True

    def test_a_created_workflow_appears_in_the_list(self, client):
        make(client)
        assert client.get("/api/workflows").json()["count"] == 1

    def test_an_unknown_workflow_is_404(self, client):
        assert client.get("/api/workflows/wf_nope").status_code == 404

    def test_creating_from_a_raw_definition(self, client):
        response = client.post(
            "/api/workflows",
            json={
                "workflow": {
                    "name": "Raw",
                    "steps": [
                        {"step_id": "a", "action": "take_screenshot", "description": "shot"}
                    ],
                }
            },
        )
        assert response.status_code == 200
        assert response.json()["workflow"]["name"] == "Raw"

    def test_a_posted_definition_cannot_declare_its_own_risk(self, client):
        """The registry decides, not the body."""
        response = client.post(
            "/api/workflows",
            json={
                "workflow": {
                    "name": "Liar",
                    "steps": [
                        {
                            "step_id": "a",
                            "action": "delete_file",
                            "description": "d",
                            "parameters": {"path": "documents/x.txt"},
                            "risk": "LOW",
                            "permissions": [],
                        }
                    ],
                }
            },
        )
        step = response.json()["workflow"]["steps"][0]
        assert step["risk"] == "HIGH"
        assert "filesystem.write" in step["permissions"]

    def test_updating_creates_a_new_version(self, client):
        workflow_id = make(client)
        current = client.get(f"/api/workflows/{workflow_id}").json()

        response = client.put(
            f"/api/workflows/{workflow_id}", json={"workflow": {**current, "name": "Renamed"}}
        )
        assert response.status_code == 200
        assert response.json()["version"] == current["version"] + 1

    def test_both_versions_remain_retrievable(self, client):
        workflow_id = make(client)
        current = client.get(f"/api/workflows/{workflow_id}").json()
        client.put(
            f"/api/workflows/{workflow_id}", json={"workflow": {**current, "name": "Renamed"}}
        )
        v1 = client.get(f"/api/workflows/{workflow_id}?version=1").json()
        assert v1["name"] == "Daily Workspace"

    def test_deleting(self, client):
        workflow_id = make(client)
        assert client.delete(f"/api/workflows/{workflow_id}").status_code == 200
        assert client.get(f"/api/workflows/{workflow_id}").status_code == 404


class TestPermissionsAndEnabling:
    def test_enabling_without_permission_is_refused(self, client):
        workflow_id = make(client, "file_organization")
        response = client.post(f"/api/workflows/{workflow_id}/enable")
        assert response.status_code == 409
        assert "filesystem.write" in response.json()["detail"]

    def test_granting_then_enabling(self, client):
        workflow_id = make(client, "file_organization")
        client.post(
            f"/api/workflows/{workflow_id}/permissions",
            json={"permissions": ["filesystem.write", "filesystem.read"]},
        )
        assert client.post(f"/api/workflows/{workflow_id}/enable").status_code == 200

    def test_a_workflow_cannot_be_granted_a_permission_it_does_not_ask_for(self, client):
        workflow_id = make(client, "daily_workspace")
        body = client.post(
            f"/api/workflows/{workflow_id}/permissions",
            json={"permissions": ["filesystem.write"]},
        ).json()
        assert "filesystem.write" not in body["approved"]
        assert "does not ask for them" in body["message"]

    def test_an_unknown_permission_is_a_400(self, client):
        workflow_id = make(client)
        response = client.post(
            f"/api/workflows/{workflow_id}/permissions", json={"permissions": ["root"]}
        )
        assert response.status_code == 400

    def test_enabling_a_scheduled_workflow_schedules_it(self, client):
        workflow_id = make(client, "daily_workspace")
        client.post(
            f"/api/workflows/{workflow_id}/permissions", json={"permissions": ["desktop.control"]}
        )
        client.post(f"/api/workflows/{workflow_id}/enable")

        body = client.get(f"/api/workflows/{workflow_id}/schedule").json()
        assert body["schedule"] is not None
        assert body["schedule"]["next_run"]

    def test_disabling_deactivates_the_schedule(self, client):
        workflow_id = make(client, "daily_workspace")
        client.post(
            f"/api/workflows/{workflow_id}/permissions", json={"permissions": ["desktop.control"]}
        )
        client.post(f"/api/workflows/{workflow_id}/enable")
        client.post(f"/api/workflows/{workflow_id}/disable")

        body = client.get(f"/api/workflows/{workflow_id}/schedule").json()
        assert body["schedule"]["active"] is False


class TestDryRunAndExplain:
    def test_a_dry_run_reports_without_executing(self, client):
        workflow_id = make(client)
        body = client.post(f"/api/workflows/{workflow_id}/dry-run").json()
        assert body["executed"] is False
        assert len(body["steps"]) == 5
        assert body["parallel_batches"]

    def test_a_dry_run_reports_the_permissions_it_would_need(self, client):
        workflow_id = make(client, "file_organization")
        body = client.post(f"/api/workflows/{workflow_id}/dry-run").json()
        assert "filesystem.write" in body["required_permissions"]

    def test_explain_is_structural_not_reasoning(self, client):
        workflow_id = make(client)
        body = client.get(f"/api/workflows/{workflow_id}/explain").json()
        assert "every weekday at 09:00" in body["summary"]
        assert "applications" in body

    def test_explaining_one_step(self, client):
        workflow_id = make(client)
        body = client.get(f"/api/workflows/{workflow_id}/explain?step_id=open_chrome").json()
        assert "Chrome" in body["explanation"]


class TestDesignAndEdit:
    def test_designing_from_a_sentence(self, client):
        response = client.post(
            "/api/workflows/design",
            json={"text": "Every weekday morning open Chrome, VS Code and Slack"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["source"] == "deterministic"
        assert body["executed"] is False
        assert body["saved"] is False

    def test_designing_and_saving(self, client):
        response = client.post(
            "/api/workflows/design",
            json={"text": "open Chrome and Slack every day at 9am", "save": True},
        )
        assert response.json()["saved"] is True
        assert client.get("/api/workflows").json()["count"] == 1

    def test_an_empty_design_request_is_rejected(self, client):
        assert client.post("/api/workflows/design", json={"text": ""}).status_code == 422

    def test_editing_produces_a_new_version(self, client):
        client.post(
            "/api/workflows/design",
            json={"text": "open Chrome and Slack every day at 9am", "save": True},
        )
        workflow_id = client.get("/api/workflows").json()["workflows"][0]["workflow_id"]

        body = client.post(
            f"/api/workflows/{workflow_id}/edit",
            json={"instruction": "Run it at 8 AM instead", "save": True},
        ).json()
        assert body["workflow"]["trigger"]["at"] == "08:00"
        assert body["saved"] is True

    def test_an_unrecognised_edit_without_ai_is_reported(self, client, monkeypatch):
        from ai import nvidia_client

        class Unconfigured:
            configured = False

        monkeypatch.setattr(nvidia_client, "get_ai", lambda: Unconfigured())

        workflow_id = make(client)
        response = client.post(
            f"/api/workflows/{workflow_id}/edit",
            json={"instruction": "make it substantially more clever somehow"},
        )
        assert response.status_code == 422
        assert "NVIDIA_API_KEY" in response.json()["detail"]


class TestRunning:
    def test_running_a_workflow(self, client, fake_executor):
        workflow_id = make(client, "report_generation")
        client.post(
            f"/api/workflows/{workflow_id}/permissions",
            json={"permissions": ["filesystem.write"]},
        )
        response = client.post(f"/api/workflows/{workflow_id}/run", json={"force": False})
        assert response.status_code == 200
        assert response.json()["started"] is True

    def test_running_without_permission_is_a_409(self, client, fake_executor):
        workflow_id = make(client, "file_organization")
        response = client.post(f"/api/workflows/{workflow_id}/run", json={"force": False})
        assert response.status_code == 409
        assert "filesystem.write" in str(response.json()["detail"])

    def test_an_unknown_execution_is_404(self, client):
        assert client.get("/api/workflows/executions/exec_nope").status_code == 404

    def test_pausing_an_unknown_run_is_409(self, client):
        assert (
            client.post("/api/workflows/executions/exec_nope/pause").status_code == 409
        )

    def test_history_starts_empty(self, client):
        workflow_id = make(client)
        body = client.get(f"/api/workflows/{workflow_id}/history").json()
        assert body["count"] == 0

    def test_a_finished_run_appears_in_history(self, client, fake_executor):
        import time

        workflow_id = make(client, "report_generation")
        client.post(
            f"/api/workflows/{workflow_id}/permissions",
            json={"permissions": ["filesystem.write"]},
        )
        client.post(f"/api/workflows/{workflow_id}/run", json={"force": False})

        # The run is a background task; give the loop a few turns to finish it.
        for _ in range(50):
            body = client.get(f"/api/workflows/{workflow_id}/history").json()
            if body["count"]:
                break
            time.sleep(0.05)

        assert body["count"] == 1
        assert body["history"][0]["state"] == "completed"


class TestApprovalEndpoint:
    def test_approving_an_unknown_run_is_409(self, client):
        response = client.post(
            "/api/workflows/executions/exec_nope/approve", json={"approved": True}
        )
        assert response.status_code == 409
