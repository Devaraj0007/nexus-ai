"""Automation engine: real filesystem, screen and registry behaviour."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from automation.registry import ToolError, ToolResult, registry
from security.policy_engine import policy_engine


async def run_tool(tool: str, params: dict) -> ToolResult:
    """Execute through the policy engine, as the agent does."""
    decision = policy_engine.evaluate(tool, params)
    assert decision.allowed, f"blocked: {decision.reason}"
    assert decision.spec is not None and decision.validated is not None
    return await decision.spec.executor(decision.validated)


class TestRegistry:
    def test_every_tool_is_complete(self):
        for spec in registry.all():
            assert spec.name and spec.description
            assert spec.params_model is not None
            assert spec.executor is not None
            assert spec.category
            assert 0 <= int(spec.permission_level) <= 3

    def test_tool_names_are_unique(self):
        names = registry.names()
        assert len(names) == len(set(names))

    def test_schemas_are_serialisable(self):
        for spec in registry.all():
            schema = spec.schema()
            assert isinstance(schema, dict)
            assert "properties" in schema or schema.get("type") == "object"

    def test_prompt_manifest_lists_every_tool(self):
        manifest = registry.prompt_manifest()
        for spec in registry.all():
            assert spec.name in manifest

    def test_destructive_tools_are_marked_sensitive(self):
        for spec in registry.all():
            if spec.destructive:
                assert int(spec.permission_level) >= 2, spec.name


class TestFilesystem:
    async def test_create_and_verify_folder(self, test_mode):
        result = await run_tool("create_folder", {"name": "pytest-folder", "location": "sandbox"})
        assert result.success
        assert result.data["verified"] is True

        from pathlib import Path

        assert Path(result.data["path"]).is_dir()

    async def test_create_read_roundtrip(self, test_mode):
        created = await run_tool(
            "create_file",
            {"name": "pytest-notes.txt", "content": "nexus test content", "overwrite": True},
        )
        assert created.success

        read = await run_tool("read_file", {"path": created.data["path"]})
        assert read.success
        assert read.data["content"] == "nexus test content"
        # page/file content must be flagged so the agent fences it
        assert read.data["untrusted"] is True

    async def test_duplicate_file_needs_overwrite(self, test_mode):
        await run_tool("create_file", {"name": "dupe.txt", "content": "a", "overwrite": True})
        second = await run_tool("create_file", {"name": "dupe.txt", "content": "b"})
        assert second.success is False
        assert "already exists" in (second.error or "")

    async def test_reserved_device_names_rejected(self, test_mode):
        with pytest.raises(ToolError):
            await run_tool("create_file", {"name": "CON.txt", "content": "x"})

    async def test_list_directory(self, test_mode):
        result = await run_tool("list_directory", {"location": "sandbox"})
        assert result.success
        assert isinstance(result.data["entries"], list)

    async def test_rename_and_verify(self, test_mode, sandbox):
        # Unique names keep the test idempotent across repeated runs.
        stamp = uuid.uuid4().hex[:8]
        created = await run_tool(
            "create_file", {"name": f"before-{stamp}.txt", "content": "x", "overwrite": True}
        )
        renamed = await run_tool(
            "rename_item", {"path": created.data["path"], "new_name": f"after-{stamp}.txt"}
        )
        assert renamed.success
        assert renamed.data["verified"] is True

        Path(renamed.data["to"]).unlink(missing_ok=True)


class TestScreenObservation:
    async def test_screenshot_is_captured(self):
        result = await run_tool("take_screenshot", {})
        assert result.success
        assert result.data["width"] > 0 and result.data["height"] > 0

        from pathlib import Path

        assert Path(result.data["path"]).is_file()

    async def test_observation_reports_the_foreground(self):
        result = await run_tool("observe_screen", {})
        assert result.success
        assert "active_window" in result.data
        assert isinstance(result.data["windows"], list)

    async def test_active_window_query(self):
        result = await run_tool("get_active_window", {})
        assert result.success
        assert "title" in result.data

    async def test_missing_element_fails_cleanly(self):
        result = await run_tool(
            "find_ui_element", {"name": "a-control-that-does-not-exist-xyz", "timeout": 0.5}
        )
        assert result.success is False
        assert "No control" in (result.error or "")


class TestSystemInfo:
    async def test_system_metrics_are_real(self):
        result = await run_tool("get_system_info", {})
        assert result.success
        assert 0 <= result.data["cpu_percent"] <= 100
        assert result.data["memory"]["total_gb"] > 0

    async def test_process_list(self):
        result = await run_tool("list_processes", {"limit": 5})
        assert result.success
        assert len(result.data["processes"]) <= 5

    async def test_process_running_check(self):
        result = await run_tool("is_process_running", {"name": "explorer.exe"})
        assert result.success
        assert isinstance(result.data["running"], bool)


class TestApplicationResolution:
    def test_known_applications_resolve(self):
        from automation.applications import resolve_application

        for name in ("notepad", "calculator", "explorer"):
            assert resolve_application(name) is not None, name

    def test_aliases_resolve_to_the_same_app(self):
        from automation.applications import resolve_application

        assert resolve_application("vs code").key == resolve_application("vscode").key

    def test_unknown_application_returns_none(self):
        from automation.applications import resolve_application

        assert resolve_application("definitely-not-an-app-xyz-123") is None

    def test_resolution_never_returns_a_shell_string(self):
        from automation.applications import resolve_application

        app = resolve_application("notepad")
        assert app is not None
        assert "&" not in app.launch_target and "|" not in app.launch_target


class TestInputGuards:
    async def test_click_refuses_wrong_foreground_window(self):
        result = await run_tool(
            "mouse_click",
            {"element_name": "Save", "expected_window": "SomeApplicationThatIsNotOpen"},
        )
        assert result.success is False
        assert "expected" in (result.error or "").lower()

    async def test_typing_refuses_wrong_foreground_window(self):
        result = await run_tool(
            "type_text", {"text": "hello", "expected_window": "SomeApplicationThatIsNotOpen"}
        )
        assert result.success is False

    async def test_off_screen_coordinates_rejected(self):
        result = await run_tool("mouse_move", {"x": 999_999, "y": 999_999})
        assert result.success is False

    def test_disallowed_key_rejected_by_schema(self):
        decision = policy_engine.evaluate("press_key", {"key": "printscreen_and_upload"})
        assert decision.allowed is False
