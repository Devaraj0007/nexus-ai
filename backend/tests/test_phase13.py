"""Phase 13 skills: manifest, registry, lifecycle, execution, discovery.

The load-bearing tests are the refusals. A skill system's value is that it lets
strangers' capabilities into your computer; its correctness is entirely about
what it declines to do with them.
"""

from __future__ import annotations

import pytest

import app.config as config_module
from skills.manifest import parse_version, satisfies, validate_manifest
from skills.models import (
    Permission,
    PermissionGrant,
    ResourceLimits,
    SkillError,
    SkillKind,
    SkillRecord,
    SkillStatus,
    SkillTrust,
)
from skills.registry import SkillRegistry


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """A fresh data dir and an empty registry.

    `DATA_DIR` is repointed on the module, not on `settings`: `settings.data_dir`
    reads the module global at call time, so assigning the field would leave the
    stores writing into the real `data/`.
    """
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")

    from skills.registry import registry

    registry.clear()
    yield tmp_path
    registry.clear()


def manifest(**overrides) -> dict:
    base = {
        "name": "test-skill",
        "version": "1.0.0",
        "description": "A test skill",
        "kind": "declarative",
        "permissions": [],
        "tools": ["take_screenshot"],
        "dependencies": [],
        "nexus_version": ">=1.0",
        "steps": [{"tool": "take_screenshot", "description": "shot", "output_key": "shot"}],
    }
    base.update(overrides)
    return base


class TestVersions:
    @pytest.mark.parametrize(
        "version,requirement,expected",
        [
            ("1.2.0", ">=1.0", True),
            ("1.2.0", ">=2.0", False),
            ("1.0.0", "==1.0.0", True),
            ("1.0.1", "==1.0.0", False),
            ("2.0.0", "<3.0", True),
            ("1.2.0", "*", True),
            ("1.2.0", "", True),
        ],
    )
    def test_requirements(self, version, requirement, expected):
        assert satisfies(version, requirement) is expected

    def test_an_unparseable_version_satisfies_nothing_specific(self):
        assert satisfies("not-a-version", ">=1.0") is False

    def test_a_two_part_version_parses(self):
        assert parse_version("1.2") == (1, 2, 0)


class TestManifestValidation:
    def test_a_good_manifest_validates(self, isolated):
        assert validate_manifest(manifest(), nexus_version="1.2.0").valid

    def test_an_unknown_permission_is_refused(self, isolated):
        report = validate_manifest(manifest(permissions=["root.everything"]))
        assert not report.valid
        assert any(i.code == "unknown_permission" for i in report.errors)

    def test_an_unknown_tool_is_refused(self, isolated):
        report = validate_manifest(
            manifest(tools=["run_shell"], steps=[{"tool": "run_shell"}])
        )
        assert any(i.code == "unknown_tool" for i in report.errors)

    def test_an_incompatible_nexus_version_is_refused(self, isolated):
        report = validate_manifest(manifest(nexus_version=">=99.0"), nexus_version="1.2.0")
        assert any(i.code == "incompatible" for i in report.errors)

    def test_a_duplicate_id_is_refused(self, isolated):
        report = validate_manifest(manifest(), existing_ids={"test-skill"})
        assert any(i.code == "duplicate_id" for i in report.errors)

    def test_a_missing_dependency_is_refused_not_installed(self, isolated):
        """Step 11: dependencies are never silently installed."""
        report = validate_manifest(
            manifest(dependencies=[{"skill": "absent-skill", "version": ">=1.0"}])
        )
        assert any(i.code == "missing_dependency" for i in report.errors)

    def test_an_incompatible_dependency_is_refused(self, isolated):
        report = validate_manifest(
            manifest(dependencies=[{"skill": "other", "version": ">=2.0"}]),
            known_skills={"other": "1.0.0"},
        )
        assert any(i.code == "incompatible_dependency" for i in report.errors)

    def test_a_disabled_dependency_is_a_warning(self, isolated):
        report = validate_manifest(
            manifest(dependencies=[{"skill": "other", "version": ">=1.0"}]),
            known_skills={"other": "1.0.0"},
            enabled_skills=set(),
        )
        assert report.valid
        assert any(i.code == "dependency_disabled" for i in report.warnings)

    def test_a_self_dependency_is_refused(self, isolated):
        report = validate_manifest(
            manifest(dependencies=[{"skill": "test-skill"}]), known_skills={"test-skill": "1.0.0"}
        )
        assert any(i.code == "self_dependency" for i in report.errors)

    def test_a_declared_tool_needing_an_undeclared_permission_is_refused(self, isolated):
        """The manifest is what the user is shown; it must be complete."""
        report = validate_manifest(
            manifest(
                tools=["write_file"],
                permissions=[],
                steps=[{"tool": "write_file", "parameters": {"path": "x", "content": "y"}}],
            )
        )
        assert any(i.code == "undeclared_permission" for i in report.errors)

    def test_an_unused_permission_is_only_a_warning(self, isolated):
        report = validate_manifest(manifest(permissions=["camera"]))
        assert report.valid
        assert any(i.code == "unused_permission" for i in report.warnings)

    def test_a_declarative_skill_needs_steps(self, isolated):
        report = validate_manifest(manifest(steps=[]))
        assert any(i.code == "no_steps" for i in report.errors)

    def test_a_step_calling_an_undeclared_tool_is_refused(self, isolated):
        report = validate_manifest(
            manifest(tools=["take_screenshot"], steps=[{"tool": "get_system_info"}])
        )
        assert any(i.code == "undeclared_tool" for i in report.errors)

    def test_a_python_skill_needs_an_entry_point(self, isolated):
        report = validate_manifest(manifest(kind="python", steps=[], entry_point=""))
        assert any(i.code == "no_entry_point" for i in report.errors)

    def test_a_bad_id_is_refused(self, isolated):
        report = validate_manifest(manifest(name="Not A Valid Id!"))
        assert any(i.code == "bad_id" for i in report.errors)

    def test_a_non_object_manifest_is_refused(self, isolated):
        assert not validate_manifest(["not", "an", "object"]).valid  # type: ignore[arg-type]


class TestRegistry:
    def test_register_and_get(self, isolated):
        registry = SkillRegistry()
        record = SkillRecord(skill_id="a", name="A", manifest=manifest())
        assert registry.register(record)
        assert registry.get("a") is record

    def test_a_blocked_skill_is_never_registered(self, isolated):
        registry = SkillRegistry()
        record = SkillRecord(skill_id="a", trust=SkillTrust.BLOCKED, manifest=manifest())
        assert not registry.register(record)
        assert registry.get("a") is None

    def test_lookup_is_case_insensitive(self, isolated):
        registry = SkillRegistry()
        registry.register(SkillRecord(skill_id="a", manifest=manifest()))
        assert registry.get("A") is not None

    def test_search_matches_name_and_tools(self, isolated):
        registry = SkillRegistry()
        registry.register(
            SkillRecord(skill_id="shooter", name="Shooter", manifest=manifest())
        )
        assert registry.search("screenshot")  # matches the declared tool
        assert registry.search("shoot")
        assert not registry.search("nonexistent-thing")

    def test_enabled_only_lists_enabled(self, isolated):
        registry = SkillRegistry()
        registry.register(SkillRecord(skill_id="a", status=SkillStatus.ENABLED))
        registry.register(SkillRecord(skill_id="b", status=SkillStatus.INSTALLED))
        assert [r.skill_id for r in registry.enabled()] == ["a"]

    def test_dependents_are_found(self, isolated):
        registry = SkillRegistry()
        registry.register(SkillRecord(skill_id="base", status=SkillStatus.ENABLED))
        registry.register(
            SkillRecord(
                skill_id="dependent",
                status=SkillStatus.ENABLED,
                manifest={"dependencies": [{"skill": "base"}]},
            )
        )
        assert registry.dependents_of("base") == ["dependent"]

    def test_unload_keeps_the_record(self, isolated):
        registry = SkillRegistry()
        registry.register(SkillRecord(skill_id="a"), instance=object())
        assert registry.unload("a")
        assert registry.get("a") is not None
        assert registry.instance("a") is None


class TestRecord:
    def test_an_unknown_trust_string_degrades_to_unknown_not_trusted(self):
        """A corrupted record must not promote itself into being importable."""
        record = SkillRecord.from_dict({"skill_id": "a", "trust": "super-trusted"})
        assert record.trust is SkillTrust.UNKNOWN

    def test_ungranted_permissions_are_derived_from_the_manifest(self):
        record = SkillRecord(
            skill_id="a", manifest={"permissions": ["filesystem.write", "network"]}
        )
        assert set(record.ungranted_permissions) == {
            Permission.FILESYSTEM_WRITE,
            Permission.NETWORK,
        }

    def test_a_once_grant_does_not_satisfy_a_declared_permission(self):
        """ALLOW ONCE is for one run; it must not read as permanently held."""
        record = SkillRecord(skill_id="a", manifest={"permissions": ["network"]})
        record.granted = [PermissionGrant(Permission.NETWORK, persistent=False)]
        assert Permission.NETWORK in record.ungranted_permissions

    def test_limits_are_clamped_from_the_manifest(self):
        record = SkillRecord(
            skill_id="a", manifest={"limits": {"max_tool_calls": 9999, "max_runtime_seconds": 1e9}}
        )
        assert record.limits.max_tool_calls <= ResourceLimits().max_tool_calls
        assert record.limits.max_runtime_seconds <= ResourceLimits().max_runtime_seconds

    def test_a_round_trip_preserves_state(self):
        record = SkillRecord(
            skill_id="a", name="A", version="1.2.3", kind=SkillKind.PYTHON,
            status=SkillStatus.ENABLED, trust=SkillTrust.TRUSTED, manifest=manifest(),
        )
        restored = SkillRecord.from_dict(record.to_dict())
        assert restored.status is SkillStatus.ENABLED
        assert restored.trust is SkillTrust.TRUSTED
        assert restored.kind is SkillKind.PYTHON


class TestPermissionScopes:
    def test_an_unscoped_grant_covers_any_path(self, isolated, test_mode):
        from pathlib import Path

        grant = PermissionGrant(Permission.FILESYSTEM_WRITE)
        assert grant.covers(Permission.FILESYSTEM_WRITE, Path("anything"))[0]

    def test_a_scoped_grant_refuses_outside_its_scope(self, isolated, test_mode):
        from automation.filesystem import named_location

        grant = PermissionGrant(Permission.FILESYSTEM_WRITE, scope="documents")
        inside = named_location("documents") / "report.md"
        outside = named_location("downloads") / "report.md"

        assert grant.covers(Permission.FILESYSTEM_WRITE, inside)[0]
        assert not grant.covers(Permission.FILESYSTEM_WRITE, outside)[0]

    def test_a_grant_never_covers_a_different_permission(self):
        grant = PermissionGrant(Permission.FILESYSTEM_READ)
        assert not grant.covers(Permission.FILESYSTEM_WRITE)[0]


class TestLifecycle:
    async def test_installing_never_enables(self, isolated):
        """A freshly installed skill must not be able to run."""
        from skills.lifecycle import install

        record, report = await install(manifest())
        assert record is not None, report.summary()
        assert record.status is SkillStatus.INSTALLED
        assert record.status is not SkillStatus.ENABLED

    async def test_an_invalid_skill_does_not_install(self, isolated):
        from skills.lifecycle import install

        record, report = await install(manifest(tools=["run_shell"], steps=[{"tool": "run_shell"}]))
        assert record is None
        assert not report.valid

    async def test_a_skill_needing_a_permission_cannot_be_enabled_until_granted(self, isolated):
        from skills.lifecycle import enable, grant, install

        await install(
            manifest(
                tools=["write_file"],
                permissions=["filesystem.write"],
                steps=[{"tool": "write_file", "parameters": {"path": "documents/x.md",
                                                             "content": "hi"}}],
            )
        )
        ok, message = await enable("test-skill")
        assert not ok and "filesystem.write" in message

        await grant("test-skill", Permission.FILESYSTEM_WRITE)
        ok, message = await enable("test-skill")
        assert ok, message

    async def test_granting_a_permission_the_skill_never_asked_for_is_refused(self, isolated):
        from skills.lifecycle import grant, install

        await install(manifest())
        ok, message = await grant("test-skill", Permission.CAMERA)
        assert not ok
        assert "does not ask for" in message

    async def test_revoking_disables_a_running_skill(self, isolated):
        from skills.lifecycle import enable, grant, install, revoke
        from skills.registry import registry

        await install(
            manifest(
                tools=["write_file"],
                permissions=["filesystem.write"],
                steps=[{"tool": "write_file", "parameters": {"path": "documents/x.md",
                                                             "content": "hi"}}],
            )
        )
        await grant("test-skill", Permission.FILESYSTEM_WRITE)
        await enable("test-skill")

        await revoke("test-skill", Permission.FILESYSTEM_WRITE)
        assert registry.get("test-skill").status is SkillStatus.DISABLED

    async def test_disabling_is_refused_while_something_depends_on_it(self, isolated):
        from skills.lifecycle import disable, enable, install
        from skills.registry import registry

        await install(manifest(name="base"))
        await enable("base")
        await install(
            manifest(name="dependent", dependencies=[{"skill": "base", "version": ">=1.0"}])
        )
        await enable("dependent")

        ok, message = await disable("base")
        assert not ok
        assert "dependent" in message
        assert registry.get("base").status is SkillStatus.ENABLED

    async def test_removing_is_refused_while_something_depends_on_it(self, isolated):
        from skills.lifecycle import enable, install, remove

        await install(manifest(name="base"))
        await enable("base")
        await install(manifest(name="dependent", dependencies=[{"skill": "base"}]))
        await enable("dependent")

        ok, _ = await remove("base")
        assert not ok

    async def test_a_record_survives_a_restart(self, isolated):
        from skills.lifecycle import enable, install
        from skills.store import skills as store

        await install(manifest())
        await enable("test-skill")

        restored = store.load("test-skill")
        assert restored is not None
        assert restored.status is SkillStatus.ENABLED


class TestDiscovery:
    async def test_only_enabled_skills_are_offered_as_capabilities(self, isolated):
        from skills.discovery import capabilities
        from skills.lifecycle import enable, install

        await install(manifest())
        assert capabilities() == []

        await enable("test-skill")
        assert [c.skill_id for c in capabilities()] == ["test-skill"]

    async def test_an_invented_skill_never_becomes_an_execution(self, isolated):
        """Step 5: AI must never invent a skill."""
        from skills.discovery import select_skill

        selection = select_skill("definitely-not-a-real-skill")
        assert not selection.ok
        assert selection.error_code is SkillError.CAPABILITY_UNAVAILABLE

    async def test_an_unavailable_selection_reports_real_alternatives(self, isolated):
        from skills.discovery import select_skill
        from skills.lifecycle import enable, install

        await install(manifest())
        await enable("test-skill")

        selection = select_skill("imaginary")
        assert selection.alternatives == ["test-skill"]

    async def test_a_disabled_skill_cannot_be_selected(self, isolated):
        from skills.discovery import select_skill
        from skills.lifecycle import install

        await install(manifest())
        selection = select_skill("test-skill")
        assert not selection.ok
        assert "not enabled" in selection.reason

    async def test_name_matching_needs_no_model(self, isolated):
        from skills.discovery import choose
        from skills.lifecycle import enable, install

        await install(manifest())
        await enable("test-skill")

        selection = await choose("please run test-skill for me", allow_ai=False)
        assert selection.ok and selection.skill_id == "test-skill"

    async def test_no_match_and_no_ai_refuses_rather_than_guessing(self, isolated):
        from skills.discovery import choose
        from skills.lifecycle import enable, install

        await install(manifest())
        await enable("test-skill")

        selection = await choose("do something entirely unrelated", allow_ai=False)
        assert not selection.ok


class TestExecution:
    async def test_a_declarative_skill_runs_its_steps(self, isolated, monkeypatch):
        from skills.lifecycle import enable, install
        from skills.runner import run_skill

        _fake_executor(monkeypatch)
        await install(manifest())
        await enable("test-skill")

        result = await run_skill("test-skill")
        assert result.ok, result.errors
        assert "shot" in result.output
        assert [c.tool for c in result.tool_calls] == ["take_screenshot"]

    async def test_a_disabled_skill_will_not_run(self, isolated, monkeypatch):
        from skills.lifecycle import install
        from skills.runner import run_skill

        _fake_executor(monkeypatch)
        await install(manifest())

        result = await run_skill("test-skill")
        assert not result.ok
        assert result.error_code is SkillError.SKILL_DISABLED

    async def test_an_unknown_skill_reports_not_found(self, isolated):
        from skills.runner import run_skill

        result = await run_skill("ghost")
        assert result.error_code is SkillError.SKILL_NOT_FOUND

    async def test_inputs_reach_a_step_by_assignment(self, isolated, monkeypatch):
        from skills.lifecycle import enable, install
        from skills.runner import run_skill

        calls = _fake_executor(monkeypatch)
        await install(
            manifest(
                tools=["find_text"],
                steps=[{"tool": "find_text", "from_input": {"query": "needle"},
                        "output_key": "found"}],
            )
        )
        await enable("test-skill")

        await run_skill("test-skill", {"needle": "hello world"})
        assert calls[0].parameters["query"] == "hello world"

    async def test_the_tool_call_limit_is_enforced(self, isolated, monkeypatch):
        from skills.lifecycle import enable, install
        from skills.runner import run_skill

        _fake_executor(monkeypatch)
        await install(
            manifest(
                steps=[{"tool": "take_screenshot"} for _ in range(5)],
                limits={"max_tool_calls": 2},
            )
        )
        await enable("test-skill")

        result = await run_skill("test-skill")
        assert not result.ok
        assert result.error_code is SkillError.LIMIT_EXCEEDED
        assert len(result.tool_calls) == 2

    async def test_a_failing_step_fails_the_skill(self, isolated, monkeypatch):
        from skills.lifecycle import enable, install
        from skills.runner import run_skill

        _fake_executor(monkeypatch, success=False, error="the tool failed")
        await install(manifest())
        await enable("test-skill")

        result = await run_skill("test-skill")
        assert not result.ok
        assert result.error_code is SkillError.EXECUTION_FAILED

    async def test_an_optional_step_failing_does_not_fail_the_skill(self, isolated, monkeypatch):
        from skills.lifecycle import enable, install
        from skills.runner import run_skill

        _fake_executor(monkeypatch, success=False)
        await install(
            manifest(steps=[{"tool": "take_screenshot", "optional": True, "output_key": "s"}])
        )
        await enable("test-skill")

        result = await run_skill("test-skill")
        assert result.ok

    async def test_verification_reports_what_the_tools_verified(self, isolated, monkeypatch):
        from skills.lifecycle import enable, install
        from skills.runner import run_skill

        _fake_executor(monkeypatch)
        await install(manifest())
        await enable("test-skill")

        result = await run_skill("test-skill")
        assert result.verification["verdict"] in {"pass", "uncertain", "unknown"}

    async def test_an_execution_is_recorded_without_its_output(self, isolated, monkeypatch):
        """Skill output is author-controlled; only its shape is persisted."""
        from skills.lifecycle import enable, install
        from skills.runner import run_skill
        from skills.store import executions

        _fake_executor(monkeypatch)
        await install(manifest())
        await enable("test-skill")
        await run_skill("test-skill")

        rows = executions.history(skill_id="test-skill")
        assert len(rows) == 1
        assert "output" not in rows[0]
        assert rows[0]["output_keys"] == ["shot"]


def _fake_executor(monkeypatch, *, success: bool = True, error: str = ""):
    """Replace the real executor, recording the PlanSteps it received."""
    calls: list = []

    class FakeVerification:
        class verdict:  # noqa: N801
            value = "pass"

    class FakeOutcome:
        def __init__(self) -> None:
            self.success = success
            self.error = error
            self.policy_blocked = False
            self.permission_denied = False
            self.hijacked = False
            self.result = {"message": "done", "data": {"ok": True}, "evidence": None}
            self.verification = FakeVerification() if success else None
            self.observation = None

    async def run(plan_step, task_id=""):
        calls.append(plan_step)
        return FakeOutcome()

    from agent import executor as executor_module

    monkeypatch.setattr(executor_module.executor, "run", run)
    return calls


class TestWorkspacePathResolution:
    """The `location`-prefixed path convention, shared by policy and tools.

    Found by running the Document Generator against the real machine: the
    filesystem tools accept "documents/report.md", but `policy_engine`
    resolved it relative to the backend's working directory and blocked it
    before the tool ran. Both now resolve through one function.
    """

    def test_a_named_location_prefix_resolves(self, isolated, test_mode):
        from automation.filesystem import named_location, resolve_workspace_path

        resolved = resolve_workspace_path("documents/report.md")
        assert resolved.parent == named_location("documents")
        assert resolved.name == "report.md"

    def test_an_absolute_path_is_untouched(self, isolated):
        from pathlib import Path

        from automation.filesystem import resolve_workspace_path

        absolute = Path.home() / "Documents" / "x.md"
        assert resolve_workspace_path(absolute) == absolute

    def test_an_unknown_prefix_is_not_treated_as_a_location(self, isolated):
        from automation.filesystem import resolve_workspace_path

        assert resolve_workspace_path("somewhere/else.md").name == "else.md"
        assert "somewhere" in str(resolve_workspace_path("somewhere/else.md"))

    def test_the_policy_engine_agrees_with_the_tool(self, isolated, test_mode):
        """The two used to disagree, which is what caused the block."""
        from security.policy_engine import policy_engine

        decision = policy_engine.evaluate(
            "write_file", {"path": "sandbox/agreed.md", "content": "hi"}
        )
        assert decision.allowed, decision.reason

    def test_traversal_is_still_refused(self, isolated, test_mode):
        from security.policy_engine import policy_engine

        decision = policy_engine.evaluate(
            "write_file",
            {"path": "documents/../../../Windows/System32/x.md", "content": "hi"},
        )
        assert not decision.allowed

    def test_a_bad_location_value_is_refused_by_the_schema(self, isolated):
        from automation.registry import ToolError, registry

        with pytest.raises(ToolError):
            registry.get("write_file").parse(
                {"path": "x.md", "location": "C:/Windows", "content": "hi"}
            )
