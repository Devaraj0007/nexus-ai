"""Phase 18 — personal and application intelligence.

Real stores, real retrieval, real budgets. Every test repoints
`app.config.DATA_DIR`: this phase's whole subject is what Nexus remembers about
the operator, and a test that wrote into the real memory directory would be
storing test fixtures as facts about a person.

The environment tests stub the tool executors rather than the kernel, so a
"start my development environment" test exercises the actual kernel path —
capability resolution, policy, permission, verification — without opening four
applications on an unattended machine.
"""

from __future__ import annotations

import pytest

from knowledge.models import (
    MemoryRecord,
    MemoryRejected,
    MemoryScope,
    MemorySource,
    MemoryType,
    Permission,
    Retention,
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import app.config as config_module

    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    from knowledge.store import store

    store._loaded_from = None
    yield
    store._loaded_from = None


def record(**kwargs) -> MemoryRecord:
    base = dict(
        key="preferred_application:editor",
        value="code",
        type=MemoryType.USER_APPROVED,
        source=MemorySource.USER,
        scope=MemoryScope.GLOBAL,
        retention=Retention.PERMANENT,
        permission=Permission.LOCAL_ONLY,
    )
    base.update(kwargs)
    return MemoryRecord(**base)


# ---------------------------------------------------------------------------
# 18.5 memory types
# ---------------------------------------------------------------------------


class TestMemoryTypes:
    def test_the_five_types_exist_and_are_distinct(self):
        assert {t.value for t in MemoryType} == {
            "task", "workflow", "application", "project", "user_approved"
        }

    def test_every_record_carries_the_five_required_fields(self):
        payload = record().to_dict()
        for field in ("source", "created_at", "scope", "retention", "permission"):
            assert field in payload, f"{field} missing from the memory record"

    def test_trust_follows_the_source_and_cannot_be_set(self):
        from memory.trust import TrustLevel

        assert record(source=MemorySource.USER).trust is TrustLevel.USER_APPROVED
        assert record(source=MemorySource.OBSERVATION).trust is TrustLevel.UNTRUSTED
        assert record(source=MemorySource.EXTERNAL).trust is TrustLevel.EXTERNAL

    def test_the_same_fact_in_the_same_scope_is_one_record(self):
        assert record().record_id == record().record_id
        assert record().record_id != record(scope_ref="chrome", scope=MemoryScope.APPLICATION).record_id

    def test_retention_produces_a_real_expiry(self):
        from datetime import datetime, timedelta, timezone

        stale = record(
            retention=Retention.SHORT,
            created_at=(datetime.now(timezone.utc) - timedelta(days=30)).isoformat(
                timespec="seconds"
            ),
        )
        assert stale.expired
        assert not stale.usable_in_context

    def test_a_permanent_record_never_expires(self):
        assert record(retention=Retention.PERMANENT).expires_at == ""
        assert not record(retention=Retention.PERMANENT).expired

    def test_a_sensitive_record_is_never_usable_in_context(self):
        sensitive = record(permission=Permission.SENSITIVE)
        assert not sensitive.usable_in_context
        assert not sensitive.may_leave_device

    def test_only_a_shareable_record_may_leave_the_device(self):
        assert record(permission=Permission.SHAREABLE).may_leave_device
        assert not record(permission=Permission.LOCAL_ONLY).may_leave_device

    def test_a_scoped_record_must_say_what_it_is_scoped_to(self):
        with pytest.raises(MemoryRejected):
            record(scope=MemoryScope.PROJECT, scope_ref="").validate()


# ---------------------------------------------------------------------------
# 18.6 user control
# ---------------------------------------------------------------------------


class TestMemoryControl:
    def test_a_record_can_be_stored_and_read_back(self):
        from knowledge.store import store

        stored = store.put(record())
        assert store.get(stored.record_id) is not None
        assert store.summary()["total"] == 1

    def test_records_survive_a_reload(self):
        from knowledge.store import store

        stored = store.put(record())
        store._loaded_from = None  # simulate a restart
        assert store.get(stored.record_id) is not None

    def test_a_session_record_does_not_survive_a_restart(self):
        from knowledge.store import store

        stored = store.put(record(retention=Retention.SESSION))
        assert store.get(stored.record_id) is not None
        store._loaded_from = None
        assert store.get(stored.record_id) is None

    def test_editing_changes_the_value_but_not_the_identity(self):
        from knowledge.store import store

        stored = store.put(record())
        edited = store.edit(stored.record_id, value="notepad", note="changed my mind")
        assert edited.value == "notepad"
        assert edited.record_id == stored.record_id

    def test_disabling_keeps_the_record_and_takes_it_out_of_use(self):
        from knowledge.store import store

        stored = store.put(record())
        store.disable(stored.record_id)
        assert store.get(stored.record_id) is not None
        assert store.usable() == []
        store.enable(stored.record_id)
        assert len(store.usable()) == 1

    def test_deleting_removes_it(self):
        from knowledge.store import store

        stored = store.put(record())
        assert store.delete(stored.record_id)
        assert store.get(stored.record_id) is None
        assert not store.delete(stored.record_id)

    def test_export_includes_disabled_and_expired_records(self):
        from datetime import datetime, timedelta, timezone

        from knowledge.store import store

        store.put(record())
        stale = store.put(
            record(
                key="preferred_application:browser",
                retention=Retention.SHORT,
                created_at=(datetime.now(timezone.utc) - timedelta(days=40)).isoformat(
                    timespec="seconds"
                ),
            )
        )
        exported = store.export()
        assert exported["count"] == 2
        assert any(r["record_id"] == stale.record_id for r in exported["records"])

    def test_expired_records_are_filtered_on_read_even_without_a_sweep(self):
        from datetime import datetime, timedelta, timezone

        from knowledge.store import store

        store.put(
            record(
                retention=Retention.SHORT,
                created_at=(datetime.now(timezone.utc) - timedelta(days=40)).isoformat(
                    timespec="seconds"
                ),
            )
        )
        assert store.records() == []
        assert store.sweep() == 1

    def test_forget_everything_actually_empties_the_store(self):
        from knowledge.manager import manager
        from knowledge.store import store

        store.put(record())
        store.put(record(key="approved_folder:d:/work"))
        assert manager.forget_everything()["removed"] == 2
        assert store.summary()["total"] == 0


# ---------------------------------------------------------------------------
# 18.1 personal context
# ---------------------------------------------------------------------------


class TestPersonalContext:
    def test_a_preferred_application_is_stored_per_role(self):
        from knowledge.personal import personal

        personal.set_preferred_application("browser", "chrome")
        personal.set_preferred_application("editor", "code")
        assert personal.preferred_applications() == {"browser": "chrome", "editor": "code"}

    def test_an_unknown_role_is_refused(self):
        from knowledge.personal import personal

        with pytest.raises(ValueError):
            personal.set_preferred_application("spaceship", "chrome")

    def test_an_unknown_automation_preference_is_refused(self):
        from knowledge.personal import personal

        with pytest.raises(ValueError):
            personal.set_automation_preference("do_whatever_you_like", True)

    def test_a_preference_is_type_checked(self):
        from knowledge.personal import personal

        with pytest.raises(ValueError):
            personal.set_automation_preference("confirm_before_sensitive", "yes please")
        personal.set_automation_preference("confirm_before_sensitive", True)
        assert personal.automation_preferences()["confirm_before_sensitive"] is True

    def test_a_verbosity_preference_must_be_one_of_the_options(self):
        from knowledge.personal import personal

        with pytest.raises(ValueError):
            personal.set_automation_preference("verbosity", "shouty")
        personal.set_automation_preference("verbosity", "terse")

    def test_approving_a_folder_records_a_preference_not_a_grant(self):
        from knowledge.personal import personal

        stored = personal.approve_folder("D:/work/project")
        assert "filesystem layer still decides" in stored.note
        assert personal.approved_folders() == [stored.value]

    def test_an_approved_folder_does_not_widen_the_workspace(self):
        """The filesystem layer is the authority, and does not consult this."""
        from app.config import settings
        from knowledge.personal import personal

        before = {str(p) for p in settings.workspace_roots}
        personal.approve_folder("D:/somewhere/else")
        after = {str(p) for p in settings.workspace_roots}
        assert before == after

    def test_a_project_round_trips(self):
        from knowledge.personal import Project, personal

        personal.set_project(
            Project(
                project_id="nexus",
                name="Nexus",
                root="D:/nexus",
                applications=["code", "chrome"],
                notes="the automation project",
            )
        )
        project = personal.project("nexus")
        assert project is not None
        assert project.applications == ["code", "chrome"]

    def test_a_bad_project_id_is_refused(self):
        from knowledge.personal import Project, personal

        with pytest.raises(ValueError):
            personal.set_project(Project(project_id="Not A Valid Id!"))

    def test_suggestions_are_offered_and_never_stored(self):
        from knowledge.personal import personal

        suggestions = personal.suggest_preferred_applications()
        assert isinstance(suggestions, list)
        for entry in suggestions:
            assert "never stored without their approval" in entry["action"]
        # Nothing was written by asking for suggestions.
        assert personal.preferred_applications() == {}

    def test_the_snapshot_answers_what_do_you_know_about_me(self):
        from knowledge.personal import personal

        personal.set_preferred_application("browser", "chrome")
        snapshot = personal.snapshot()
        for section in (
            "preferred_applications", "approved_folders", "projects",
            "automation_preferences", "legacy_preferences",
        ):
            assert section in snapshot


# ---------------------------------------------------------------------------
# 18.2 application intelligence
# ---------------------------------------------------------------------------


class TestApplicationIntelligence:
    def test_the_profile_measurement_and_observation_are_kept_apart(self):
        from knowledge.applications import intelligence, observe

        observe("chrome", "version", "127.0.1")
        view = intelligence("chrome")
        payload = view.to_dict()
        assert payload["profile"]["seeded"] is True  # not yet measured
        assert payload["observed"]["version"] == ["127.0.1"]
        assert payload["measured"] == {}

    def test_an_unknown_observation_key_is_refused(self):
        from knowledge.applications import observe

        with pytest.raises(ValueError):
            observe("chrome", "favourite_colour", "blue")

    def test_observations_are_scoped_to_their_application(self):
        from knowledge.applications import observations, observe

        observe("chrome", "ui_pattern", "omnibox")
        observe("notepad", "ui_pattern", "single edit control")
        assert observations("chrome")["ui_pattern"] == ["omnibox"]
        assert observations("notepad")["ui_pattern"] == ["single edit control"]

    def test_forgetting_an_application_removes_only_its_records(self):
        from knowledge.applications import forget, observations, observe

        observe("chrome", "ui_pattern", "omnibox")
        observe("notepad", "ui_pattern", "single edit control")
        assert forget("chrome") == 1
        assert observations("chrome") == {}
        assert observations("notepad")

    def test_an_application_with_nothing_known_produces_no_context_block(self):
        from knowledge.applications import context_for

        assert context_for("something-nobody-has") == ""

    def test_a_known_application_produces_a_labelled_context_block(self):
        from knowledge.applications import context_for, observe

        observe("chrome", "working_tool", "browser_search")
        block = context_for("chrome")
        assert "APPLICATION INTELLIGENCE" in block
        # The block says whether the ordering was measured or assumed.
        assert "assumed method order" in block or "measured method order" in block

    def test_the_catalogue_covers_profiles_and_observations(self):
        from knowledge.applications import catalogue, observe

        observe("obscureapp", "version", "1.2")
        names = {entry["application"] for entry in catalogue()}
        assert "chrome" in names and "obscureapp" in names

    def test_phase_17_measurements_appear_as_measured(self):
        from intelligence.profiles import profiles
        from knowledge.applications import intelligence

        profile = profiles.get("chrome")
        profile.strategy_metadata["learned"] = {"attempts": 40, "strategies": []}
        profiles.upsert(profile)
        assert intelligence("chrome").measured["attempts"] == 40


# ---------------------------------------------------------------------------
# 18.4 context retrieval
# ---------------------------------------------------------------------------


class TestContextRetrieval:
    @pytest.mark.asyncio
    async def test_only_relevant_personal_records_are_retrieved(self):
        from knowledge.personal import personal
        from knowledge.retrieval import build

        personal.set_preferred_application("browser", "chrome")
        personal.set_preferred_application("music", "spotify")

        context = await build("open chrome and search", include_knowledge=False)
        keys = {entry["key"] for entry in context.personal}
        assert "preferred_application:browser" in keys
        assert "preferred_application:music" not in keys

    @pytest.mark.asyncio
    async def test_automation_preferences_always_apply(self):
        from knowledge.personal import personal
        from knowledge.retrieval import build

        personal.set_automation_preference("verbosity", "terse")
        context = await build("do something unrelated", include_knowledge=False)
        assert any(e["key"] == "automation:verbosity" for e in context.personal)

    @pytest.mark.asyncio
    async def test_a_sensitive_record_is_withheld_from_context(self):
        from knowledge.models import MemoryRecord
        from knowledge.retrieval import build
        from knowledge.store import store

        store.put(
            MemoryRecord(
                key="preferred_application:browser",
                value="chrome",
                type=MemoryType.USER_APPROVED,
                source=MemorySource.USER,
                permission=Permission.SENSITIVE,
                retention=Retention.PERMANENT,
            )
        )
        context = await build("open chrome", include_knowledge=False)
        assert context.personal == []
        assert "preferred_application:browser" in context.withheld
        assert "chrome" not in context.text

    @pytest.mark.asyncio
    async def test_the_relevant_project_is_included_and_others_are_not(self):
        from knowledge.personal import Project, personal
        from knowledge.retrieval import build

        personal.set_project(Project(project_id="nexus", name="Nexus", root="D:/nexus"))
        personal.set_project(Project(project_id="garden", name="Garden", root="D:/garden"))

        context = await build("work on nexus", include_knowledge=False)
        assert context.project == "nexus"
        assert "garden" not in context.text.lower()

    @pytest.mark.asyncio
    async def test_the_whole_store_is_never_injected(self):
        from knowledge.models import MemoryRecord
        from knowledge.retrieval import build
        from knowledge.store import store

        for i in range(200):
            store.put(
                MemoryRecord(
                    key=f"automation:filler{i}" if i % 2 else f"preferred_application:browser{i}",
                    value="x" * 200,
                    type=MemoryType.USER_APPROVED,
                    source=MemorySource.USER,
                    retention=Retention.PERMANENT,
                )
            )
        context = await build("open a browser", include_knowledge=False)
        from knowledge.retrieval import TOTAL_BUDGET

        assert len(context.text) <= TOTAL_BUDGET
        assert context.dropped_for_budget

    @pytest.mark.asyncio
    async def test_nothing_relevant_produces_no_context_at_all(self):
        from knowledge.retrieval import build

        context = await build("some entirely novel request", include_knowledge=False)
        assert context.text == ""
        assert not context.used

    @pytest.mark.asyncio
    async def test_application_context_is_included_when_an_application_is_named(self):
        from knowledge.applications import observe
        from knowledge.retrieval import build

        observe("chrome", "ui_pattern", "omnibox")
        context = await build("search for something", application="chrome",
                              include_knowledge=False)
        assert "APPLICATION INTELLIGENCE" in context.text

    @pytest.mark.asyncio
    async def test_knowledge_retrieval_goes_through_the_existing_rag(self, monkeypatch):
        """18.3: one RAG, extended — not a second one."""
        import inspect

        import knowledge.retrieval as retrieval_module

        source = inspect.getsource(retrieval_module.build)
        assert "memory.retrieval" in source
        # No embedding, chunking or vector search of its own.
        module_source = inspect.getsource(retrieval_module)
        for banned in ("embed(", "cosine(", "chunk_text"):
            assert banned not in module_source


# ---------------------------------------------------------------------------
# 18.8 context-aware automation
# ---------------------------------------------------------------------------


class TestEnvironments:
    def test_an_environment_is_declared_and_read_back(self):
        from knowledge.environments import Environment, all_environments, define

        define(
            Environment(
                environment_id="development",
                name="Development",
                applications=["code", "chrome"],
            )
        )
        environments = all_environments()
        assert len(environments) == 1
        assert environments[0].applications == ["code", "chrome"]

    def test_an_empty_environment_is_refused(self):
        from knowledge.environments import Environment, define

        with pytest.raises(ValueError):
            define(Environment(environment_id="empty"))

    def test_too_many_applications_is_refused(self):
        from knowledge.environments import MAX_APPLICATIONS, Environment, define

        with pytest.raises(ValueError):
            define(
                Environment(
                    environment_id="everything",
                    applications=[f"app{i}" for i in range(MAX_APPLICATIONS + 1)],
                )
            )

    def test_a_project_contributes_its_applications(self):
        from knowledge.environments import Environment, define, resolve
        from knowledge.personal import Project, personal

        personal.set_project(
            Project(project_id="nexus", applications=["code", "terminal"])
        )
        define(
            Environment(
                environment_id="development",
                applications=["chrome"],
                project_id="nexus",
            )
        )
        _, applications, problem = resolve("development")
        assert applications == ["chrome", "code", "terminal"]
        assert problem == ""

    def test_a_missing_project_is_reported_rather_than_ignored(self):
        from knowledge.environments import Environment, define, resolve

        define(
            Environment(
                environment_id="development",
                applications=["chrome"],
                project_id="vanished",
            )
        )
        _, applications, problem = resolve("development")
        assert applications == ["chrome"]
        assert "no longer exists" in problem

    def test_an_unknown_environment_says_so(self):
        from knowledge.environments import resolve

        environment, applications, problem = resolve("nope")
        assert environment is None and applications == []
        assert "no environment named" in problem

    @pytest.mark.asyncio
    async def test_starting_an_environment_goes_through_the_kernel(
        self, monkeypatch, tmp_path
    ):
        from tests.phase15_harness import auto_approve, stub_tools

        calls = stub_tools(monkeypatch)
        auto_approve(monkeypatch)

        from knowledge.environments import Environment, define, start

        define(Environment(environment_id="development", applications=["code", "chrome"]))
        outcome = await start("development")

        assert outcome["started"], outcome
        assert outcome["opened"] == ["code", "chrome"]
        opened = [c.parameters.get("name") for c in calls if c.tool == "open_application"]
        assert opened == ["code", "chrome"]
        # Each application was a separate kernel execution.
        assert len({r["execution_id"] for r in outcome["results"]}) == 2

    @pytest.mark.asyncio
    async def test_a_partial_start_is_reported_as_partial(self, monkeypatch):
        from tests.phase15_harness import auto_approve, stub_tools

        stub_tools(monkeypatch, fail={"open_application"})
        auto_approve(monkeypatch)

        from knowledge.environments import Environment, define, start

        define(Environment(environment_id="development", applications=["code"]))
        outcome = await start("development")
        assert not outcome["started"]
        assert outcome["failed"]


# ---------------------------------------------------------------------------
# tools, manager and API
# ---------------------------------------------------------------------------


class TestToolsAndAPI:
    def test_the_knowledge_tools_are_registered_with_sane_risk(self):
        from automation.registry import registry
        from security.risk_classifier import RiskLevel

        assert registry.get("recall_context").permission_level is RiskLevel.SAFE
        assert registry.get("application_intelligence").permission_level is RiskLevel.SAFE
        assert registry.get("start_environment").permission_level >= RiskLevel.MODERATE

    def test_there_is_no_tool_that_writes_personal_context(self):
        from automation.registry import registry

        for spec in registry.all():
            assert spec.name not in {"remember", "store_preference", "learn_about_user"}

    @pytest.mark.asyncio
    async def test_recall_context_returns_what_would_be_retrieved(self):
        from automation.registry import registry
        from knowledge.personal import personal

        personal.set_preferred_application("browser", "chrome")
        spec = registry.get("recall_context")
        result = await spec.executor(spec.parse({"request": "open chrome"}))
        assert result.success
        assert result.data["personal"]

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from app.main import app

        return TestClient(app)

    def test_the_status_endpoint_answers(self, client):
        response = client.get("/api/knowledge/status")
        assert response.status_code == 200
        assert "memory" in response.json()

    def test_a_preference_can_be_set_and_deleted_over_the_api(self, client):
        created = client.post(
            "/api/knowledge/personal/applications",
            json={"role": "browser", "application": "chrome"},
        )
        assert created.status_code == 200
        record_id = created.json()["record_id"]

        assert client.get("/api/knowledge/personal").json()["preferred_applications"]
        assert client.delete(f"/api/knowledge/records/{record_id}").status_code == 200
        assert client.get("/api/knowledge/personal").json()["preferred_applications"] == {}

    def test_an_invalid_role_is_a_400(self, client):
        response = client.post(
            "/api/knowledge/personal/applications",
            json={"role": "teleporter", "application": "chrome"},
        )
        assert response.status_code == 400

    def test_the_export_endpoint_returns_everything(self, client):
        client.post(
            "/api/knowledge/personal/applications",
            json={"role": "browser", "application": "chrome"},
        )
        body = client.get("/api/knowledge/export").json()
        assert body["count"] == 1
        assert body["records"][0]["key"] == "preferred_application:browser"

    def test_the_context_endpoint_shows_retrieval_without_planning(self, client):
        client.post(
            "/api/knowledge/personal/applications",
            json={"role": "browser", "application": "chrome"},
        )
        body = client.post(
            "/api/knowledge/context",
            json={"request": "open chrome", "include_knowledge": False},
        ).json()
        assert body["used"] is True
        assert body["personal"]
