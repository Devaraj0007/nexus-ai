"""Phase 7.11–7.14: task queue, priorities, and asking the user well."""

from __future__ import annotations

import pytest

from agent import clarify
from agent.clarify import LOW_CONFIDENCE, MAX_QUESTION_CHARS
from agent.queue import Priority, QueueState, TaskQueue


@pytest.fixture
def q() -> TaskQueue:
    return TaskQueue()


class TestPriorityParsing:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("high", Priority.HIGH),
            ("URGENT", Priority.URGENT),
            (" low ", Priority.LOW),
            (Priority.HIGH, Priority.HIGH),
            (2, Priority.HIGH),
        ],
    )
    def test_accepts_names_and_numbers(self, value, expected):
        assert Priority.parse(value) is expected

    @pytest.mark.parametrize("value", ["", None, "banana", 99, -1, [1]])
    def test_nonsense_becomes_normal(self, value):
        assert Priority.parse(value) is Priority.NORMAL

    def test_ordering_is_meaningful(self):
        assert Priority.URGENT > Priority.HIGH > Priority.NORMAL > Priority.LOW


class TestQueueOrdering:
    def test_fifo_within_one_priority(self, q):
        first = q.submit("a")
        second = q.submit("b")
        assert q.claim().task_id == first.task_id
        assert q.claim().task_id == second.task_id

    def test_higher_priority_jumps_the_line(self, q):
        normal = q.submit("normal")
        urgent = q.submit("urgent", priority=Priority.URGENT)
        assert q.claim().task_id == urgent.task_id
        assert q.claim().task_id == normal.task_id

    def test_equal_priority_cannot_be_starved(self, q):
        """A later task at the same priority never overtakes an earlier one."""
        first = q.submit("first")
        for _ in range(5):
            q.submit("later")
        assert q.claim().task_id == first.task_id

    def test_empty_queue_claims_nothing(self, q):
        assert q.claim() is None

    def test_peek_does_not_consume(self, q):
        q.submit("a")
        assert q.peek() is not None
        assert q.depth == 1
        assert q.claim() is not None
        assert q.depth == 0


class TestQueueControl:
    def test_pause_skips_a_task(self, q):
        paused = q.submit("paused")
        following = q.submit("following")
        assert q.pause(paused.task_id)
        assert q.claim().task_id == following.task_id

    def test_resume_puts_it_back(self, q):
        task = q.submit("task")
        q.pause(task.task_id)
        assert q.claim() is None
        assert q.resume(task.task_id)
        assert q.claim().task_id == task.task_id

    def test_a_running_task_cannot_be_paused(self, q):
        task = q.submit("task")
        q.claim()
        assert not q.pause(task.task_id)

    def test_cancel_removes_a_waiting_task(self, q):
        task = q.submit("task")
        assert q.cancel(task.task_id)
        assert q.claim() is None

    def test_the_queue_does_not_cancel_a_running_task(self, q):
        # The runtime owns that: there is automation to unwind.
        task = q.submit("task")
        q.claim()
        assert not q.cancel(task.task_id)

    def test_reprioritising_reorders(self, q):
        first = q.submit("first")
        second = q.submit("second")
        assert q.prioritise(second.task_id, "urgent")
        assert q.claim().task_id == second.task_id
        assert q.claim().task_id == first.task_id

    def test_a_started_task_cannot_be_reprioritised(self, q):
        task = q.submit("task")
        q.claim()
        assert not q.prioritise(task.task_id, "urgent")

    def test_retry_creates_a_new_entry(self, q):
        original = q.submit("do the thing", priority=Priority.HIGH)
        q.claim()
        q.finish(original.task_id)

        again = q.retry(original.task_id)
        assert again is not None
        assert again.task_id != original.task_id
        assert again.request == original.request
        assert again.priority is Priority.HIGH
        # The original record is left intact.
        assert q.get(original.task_id).state is QueueState.DONE

    def test_retrying_a_running_task_is_refused(self, q):
        task = q.submit("task")
        q.claim()
        assert q.retry(task.task_id) is None

    def test_unknown_ids_are_handled(self, q):
        assert not q.pause("nope")
        assert not q.resume("nope")
        assert not q.cancel("nope")
        assert not q.prioritise("nope", "high")
        assert q.retry("nope") is None
        assert q.get("nope") is None

    def test_inspect_reports_the_run_order(self, q):
        q.submit("normal")
        q.submit("urgent", priority=Priority.URGENT)
        rows = q.inspect()
        assert rows[0]["priority"] == "urgent"
        assert {"task_id", "request", "state", "priority"} <= set(rows[0])

    def test_depth_counts_only_waiting_tasks(self, q):
        q.submit("a")
        q.submit("b")
        assert q.depth == 2
        q.claim()
        assert q.depth == 1


class TestClarificationPhrasing:
    def test_the_spec_example_is_rejected(self):
        assert not clarify.is_concise(
            "I have encountered an ambiguity concerning your requested task."
        )

    def test_the_spec_example_is_accepted(self):
        assert clarify.is_concise("Which Chrome tab should I use?")

    def test_a_statement_is_not_a_question(self):
        assert not clarify.is_concise("I need more information.")

    def test_long_questions_are_rejected(self):
        assert not clarify.is_concise("Which one? " + "x" * MAX_QUESTION_CHARS + "?")

    def test_phrase_strips_narration(self):
        result = clarify.phrase(
            "I have encountered an ambiguity. Which project should I open?"
        )
        assert result == "Which project should I open?"

    def test_phrase_adds_the_question_mark(self):
        assert clarify.phrase("Which tab should I use").endswith("?")

    def test_phrase_falls_back_rather_than_emitting_waffle(self):
        result = clarify.phrase("I am unable to determine the correct course of action")
        assert clarify.is_concise(result)

    def test_phrase_never_truncates_mid_question(self):
        result = clarify.phrase("x" * 300 + "?")
        assert clarify.is_concise(result)

    def test_empty_input_gets_a_usable_question(self):
        assert clarify.is_concise(clarify.phrase(""))


class TestWhenToAsk:
    def test_ambiguous_candidates_produce_a_choice(self):
        result = clarify.choose_from("project", ["nexus", "website", "scratch"])
        assert clarify.is_concise(result.question)
        assert len(result.options) == 3

    def test_a_single_candidate_is_a_confirmation_not_a_choice(self):
        result = clarify.choose_from("project", ["nexus"])
        assert "nexus" in result.question
        assert clarify.is_concise(result.question)

    def test_no_candidates_still_asks_something_answerable(self):
        result = clarify.choose_from("project", [])
        assert clarify.is_concise(result.question)

    def test_options_are_capped(self):
        result = clarify.choose_from("file", [f"file{i}" for i in range(50)])
        assert len(result.options) <= clarify.MAX_OPTIONS

    def test_low_confidence_triggers_a_question(self):
        result = clarify.needs_clarification(goal="open the project", confidence=0.2)
        assert result is not None
        assert clarify.is_concise(result.question)

    def test_confident_intent_is_not_interrupted(self):
        assert clarify.needs_clarification(goal="open notepad", confidence=0.95) is None

    def test_unset_confidence_is_not_treated_as_failure(self):
        # 0.0 means "did not score itself", which several providers do.
        assert clarify.needs_clarification(goal="open notepad", confidence=0.0) is None

    def test_the_threshold_is_a_real_boundary(self):
        assert clarify.needs_clarification(goal="x", confidence=LOW_CONFIDENCE) is None
        assert clarify.needs_clarification(goal="x", confidence=LOW_CONFIDENCE - 0.01) is not None
