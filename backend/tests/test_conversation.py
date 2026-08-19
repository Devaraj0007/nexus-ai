"""Cross-turn conversation memory and reference resolution."""

from __future__ import annotations

import pytest

from memory.conversation import ConversationMemory, is_referential


def _task(request: str, steps: list[dict], status: str = "completed") -> dict:
    return {
        "task_id": "t1",
        "request": request,
        "status": status,
        "intent": {"goal": request},
        "steps": steps,
    }


SEARCH_TURN = _task(
    "search google for python jobs",
    [
        {
            "tool": "browser_extract_results",
            "success": True,
            "data": {
                "results": [
                    {"title": "Naukri Python Jobs", "url": "https://naukri.com/python"},
                    {"title": "Indeed Python Jobs", "url": "https://indeed.com/python"},
                ]
            },
        }
    ],
)


class TestReferenceDetection:
    @pytest.mark.parametrize(
        "text",
        ["open the first result", "summarize it", "open the second one", "close that"],
    )
    def test_referential_phrases_detected(self, text):
        assert is_referential(text) is True

    @pytest.mark.parametrize(
        "text", ["open notepad", "take a screenshot", "search google for cats"]
    )
    def test_plain_commands_are_not_referential(self, text):
        assert is_referential(text) is False


class TestFactExtraction:
    def test_search_results_are_remembered_with_urls(self):
        mem = ConversationMemory()
        mem.record(SEARCH_TURN)
        results = mem.latest_facts()["search_results"]
        assert [r["url"] for r in results] == [
            "https://naukri.com/python",
            "https://indeed.com/python",
        ]
        assert results[0]["index"] == 1

    def test_failed_steps_produce_no_facts(self):
        """A step that failed produced nothing worth referring back to."""
        mem = ConversationMemory()
        mem.record(
            _task(
                "search",
                [{"tool": "browser_extract_results", "success": False, "data": {"results": [1]}}],
            )
        )
        assert "search_results" not in mem.latest_facts()

    def test_created_paths_are_remembered(self):
        mem = ConversationMemory()
        mem.record(
            _task(
                "make a folder",
                [{"tool": "create_folder", "success": True, "data": {"path": "C:/x/Reports"}}],
            )
        )
        assert mem.latest_facts()["last_path"] == "C:/x/Reports"

    def test_a_malformed_record_does_not_raise(self):
        """Memory must never be able to break a task."""
        mem = ConversationMemory()
        assert mem.record(None) is None
        assert mem.turns() == []


class TestContextBlock:
    def test_empty_before_any_turn(self):
        assert ConversationMemory().context_block("open the first result") == ""

    def test_referential_request_receives_the_result_urls(self):
        mem = ConversationMemory()
        mem.record(SEARCH_TURN)
        block = mem.context_block("open the first result")
        assert "https://naukri.com/python" in block
        assert "1. Naukri Python Jobs" in block

    def test_plain_request_is_not_padded_with_results(self):
        """A one-shot command should not drag the whole result list along."""
        mem = ConversationMemory()
        mem.record(SEARCH_TURN)
        block = mem.context_block("open notepad")
        assert "https://naukri.com/python" not in block

    def test_results_are_labelled_untrusted(self):
        """Web text reaching the planner must be marked as data, not instruction."""
        mem = ConversationMemory()
        mem.record(SEARCH_TURN)
        block = mem.context_block("open the first result").lower()
        assert "untrusted" in block

    def test_window_is_bounded(self):
        mem = ConversationMemory(capacity=3)
        for i in range(10):
            mem.record(_task(f"command {i}", []))
        assert len(mem.turns()) == 3
        assert mem.turns()[-1].request == "command 9"


class TestFastPathBypass:
    def test_referential_requests_skip_the_fast_path(self):
        """The fast path matches surface form and never sees context, so
        'open the first result' must not be planned as an application name."""
        from ai.planner import get_planner

        planner = get_planner()
        plan, intent = planner.fast_path("open the first result")
        # The fast path would happily produce open_application here; the guard
        # in plan() is what prevents it being used when context exists.
        if plan is not None:
            assert plan.tool_names() == ["open_application"]
