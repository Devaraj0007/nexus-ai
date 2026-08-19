"""Planner: the deterministic fast path must cover common commands without AI."""

from __future__ import annotations

import pytest

from ai.planner import Planner
from ai.schemas import IntentKind


@pytest.fixture
def planner() -> Planner:
    return Planner()


class TestFastPath:
    @pytest.mark.parametrize(
        "text,tool",
        [
            ("open notepad", "open_application"),
            ("Open Chrome", "open_application"),
            ("launch calculator", "open_application"),
            ("start vs code", "open_application"),
            ("please open the application paint", "open_application"),
            ("close notepad", "close_application"),
            ("take a screenshot", "take_screenshot"),
            ("what is on my screen", "observe_screen"),
            ("describe my screen", "observe_screen"),
            ("show me cpu and memory", "get_system_info"),
            ("what are the running apps", "list_applications"),
        ],
    )
    def test_common_commands_need_no_model(self, planner, text, tool):
        plan, intent = planner.fast_path(text)
        assert plan is not None, f"{text!r} should match a fast-path rule"
        assert plan.steps[0].tool == tool
        assert plan.source == "fastpath"
        assert intent is not None and intent.confidence > 0.9

    def test_create_folder_extracts_name_and_location(self, planner):
        plan, _ = planner.fast_path("create a folder called Nexus Test on my desktop")
        assert plan is not None
        step = plan.steps[0]
        assert step.tool == "create_folder"
        assert step.parameters["name"] == "Nexus Test"
        assert step.parameters["location"] == "desktop"

    def test_quoted_folder_name(self, planner):
        plan, _ = planner.fast_path('create folder named "Q3 Reports" in documents')
        assert plan is not None
        assert plan.steps[0].parameters["name"] == "Q3 Reports"
        assert plan.steps[0].parameters["location"] == "documents"

    def test_search_builds_a_browser_plan(self, planner):
        plan, intent = planner.fast_path("search google for python interview questions")
        assert plan is not None
        assert plan.tool_names() == ["browser_open", "browser_navigate", "browser_extract_results"]
        assert "python+interview+questions" in plan.steps[1].parameters["url"]
        assert intent is not None and intent.requires_browser

    def test_youtube_search_uses_youtube(self, planner):
        plan, _ = planner.fast_path("open youtube and search for machine learning tutorials")
        assert plan is not None
        assert "youtube.com/results" in plan.steps[1].parameters["url"]

    def test_query_intent_for_screen_questions(self, planner):
        _plan, intent = planner.fast_path("what is on my screen")
        assert intent is not None
        assert intent.kind is IntentKind.QUERY

    @pytest.mark.parametrize(
        "text",
        [
            "open my project, check if the backend is running and start it if not",
            "find three react jobs and summarise the required skills",
            "why is my computer slow today",
        ],
    )
    def test_open_ended_requests_fall_through_to_the_model(self, planner, text):
        plan, intent = planner.fast_path(text)
        assert plan is None and intent is None

    def test_every_fast_path_tool_actually_exists(self, planner):
        from automation.registry import registry

        samples = [
            "open notepad",
            "close notepad",
            "take a screenshot",
            "what is on my screen",
            "create a folder called X on my desktop",
            "search google for cats",
            "show me cpu and memory",
            "list running applications",
        ]
        for text in samples:
            plan, _ = planner.fast_path(text)
            assert plan is not None, text
            for step in plan.steps:
                assert registry.has(step.tool), f"{text}: unknown tool {step.tool}"

    def test_urls_are_percent_encoded(self, planner):
        plan, _ = planner.fast_path("search google for c++ & rust")
        assert plan is not None
        url = plan.steps[1].parameters["url"]
        assert " " not in url
        assert "&" not in url.split("?q=")[1]
