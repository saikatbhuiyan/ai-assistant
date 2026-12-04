import unittest
from unittest import mock

import httpx2
from openai import APIConnectionError, InternalServerError, NotFoundError

from multi_agent import llm
from multi_agent.workers.coding_agent import write_code
from multi_agent.config import positive_number
from multi_agent.llm import LLMError
from multi_agent.llm import ask as ask_model
from multi_agent.main import format_review, main, verdict
from multi_agent.agent.manager import (
    MAX_REVISIONS,
    MAX_STEPS,
    choose_worker,
    parse_choice,
    run_manager,
)
from multi_agent.permissions import is_tool_allowed
from multi_agent.workers.research_agent import research
from multi_agent.workers.reviewer_agent import parse_review, review
from multi_agent.agent.state import create_state, latest_code_reviewed
from multi_agent.validation import MAX_TASK_LENGTH, validate_task

APPROVED = {"status": "approved", "feedback": "Fine."}
REJECTED = {"status": "needs_revision", "feedback": "Validate the input."}


def sent_prompt(module, call, *args):
    """Runs a worker with a fake model and returns the prompt it sent."""

    with mock.patch(f"multi_agent.workers.{module}.ask", return_value="REPLY") as ask:
        result = call(*args)

    return ask.call_args.args[0], result


class TestWorkers(unittest.TestCase):

    def test_each_worker_sends_its_inputs_and_returns_the_reply(self):
        for module, worker, args, role in [
            ("research_agent", research, ["TASK"], "research agent"),
            ("coding_agent", write_code, ["TASK", "FACTS", "FIX"], "coding agent"),
        ]:
            with self.subTest(role=role):
                prompt, result = sent_prompt(module, worker, *args)

                self.assertEqual(result, "REPLY")
                self.assertIn(f"You are a {role}.", prompt)
                for value in args:
                    self.assertIn(value, prompt)

    def test_first_code_is_written_without_feedback(self):
        prompt, _ = sent_prompt("coding_agent", write_code, "TASK", "FACTS")

        self.assertIn("Previous reviewer feedback:\n\n", prompt)

    def test_reviewer_asks_for_json_and_returns_a_dictionary(self):
        reply = '{"status": "approved", "feedback": "Fine."}'

        with mock.patch(
            "multi_agent.workers.reviewer_agent.ask", return_value=reply
        ) as ask:
            self.assertEqual(review("TASK", "SOURCE"), APPROVED)

        prompt = ask.call_args.args[0]

        self.assertTrue(ask.call_args.kwargs["json_reply"])
        for text in [
            "You are a reviewer agent.",
            "TASK",
            "SOURCE",
            # The doubled braces in the f-string reach the model as single ones
            '{"status": "approved", "feedback": "The solution is correct."}',
        ]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)

    def test_empty_code_is_rejected_without_asking_the_model(self):
        for code in ["", "  \n"]:
            with self.subTest(code=code):
                with mock.patch("multi_agent.workers.reviewer_agent.ask") as ask:
                    result = review("TASK", code)

                ask.assert_not_called()
                self.assertEqual(result["status"], "needs_revision")


REQUEST = httpx2.Request("POST", "http://localhost/v1/chat/completions")


def connection_error():
    return APIConnectionError(request=REQUEST)


def status_error(error_class, status):
    response = httpx2.Response(status, request=REQUEST)
    return error_class("failed", response=response, body=None)


def reply(content):
    response = mock.MagicMock()
    response.choices[0].message.content = content
    return response


# time.sleep is replaced, so retries don't make the tests wait
@mock.patch("multi_agent.llm.time.sleep")
@mock.patch("multi_agent.llm.client.chat.completions.create")
class TestAsk(unittest.TestCase):

    def setUp(self):
        # Every call logs, so this also keeps the log lines out of the output
        self.logs = self.enterContext(self.assertLogs("agent", "INFO"))

    def test_json_is_only_requested_when_asked_for(self, create, _sleep):
        create.return_value = reply("reply")

        ask_model("prompt")
        self.assertNotIn("response_format", create.call_args.kwargs)

        ask_model("prompt", json_reply=True)
        self.assertEqual(
            create.call_args.kwargs["response_format"], {"type": "json_object"}
        )

    def test_a_temporary_failure_is_retried_after_a_wait(self, create, sleep):
        for error in [connection_error(), status_error(InternalServerError, 500)]:
            with self.subTest(error=type(error).__name__):
                create.reset_mock()
                sleep.reset_mock()
                create.side_effect = [error, reply("reply")]

                self.assertEqual(ask_model("prompt"), "reply")
                self.assertEqual(create.call_count, 2)
                sleep.assert_called_once_with(2)

    def test_it_stops_after_the_last_attempt_and_the_wait_doubles(self, create, sleep):
        create.side_effect = connection_error()

        with mock.patch("multi_agent.llm.LLM_MAX_ATTEMPTS", 4):
            with self.assertRaisesRegex(LLMError, "after 4 attempts"):
                ask_model("prompt")

        self.assertEqual(create.call_count, 4)
        # No wait after the last attempt
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4, 8])
        self.assertIn("ERROR:agent:No attempts left", self.logs.output)

    def test_a_failure_that_would_repeat_is_not_retried(self, create, sleep):
        # For example, a model that isn't installed
        create.side_effect = status_error(NotFoundError, 404)

        with self.assertRaises(LLMError) as raised:
            ask_model("prompt")

        create.assert_called_once()
        sleep.assert_not_called()
        self.assertIsInstance(raised.exception.__cause__, NotFoundError)



class TestClient(unittest.TestCase):

    def test_llm_error_is_a_runtime_error(self):
        self.assertTrue(issubclass(LLMError, RuntimeError))

    def test_the_client_has_a_timeout_and_no_retries_of_its_own(self):
        # Its own retries would multiply ours
        self.assertEqual(llm.client.max_retries, 0)
        self.assertEqual(llm.client.timeout, llm.LLM_TIMEOUT)


class TestPositiveNumber(unittest.TestCase):

    def read(self, value, kind=int):
        env = {} if value is None else {"SETTING": value}
        with mock.patch.dict("os.environ", env, clear=True):
            return positive_number("SETTING", 3, kind)

    def test_uses_the_value_or_the_default(self):
        self.assertEqual(self.read("5"), 5)
        self.assertEqual(self.read("2.5", float), 2.5)
        self.assertEqual(self.read(None), 3)
        self.assertEqual(self.read(""), 3)

    def test_rejects_a_value_that_isnt_a_positive_number(self):
        for value in ["abc", "2.5", "0", "-1"]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "SETTING"):
                    self.read(value)


class TestValidateTask(unittest.TestCase):

    def test_returns_the_task_without_surrounding_spaces(self):
        self.assertEqual(validate_task("  Write a sort  \n"), "Write a sort")

    def test_rejects_an_empty_task(self):
        for task in ["", "   ", "\n\t"]:
            with self.subTest(task=task):
                with self.assertRaisesRegex(ValueError, "empty"):
                    validate_task(task)

    def test_rejects_a_task_over_the_limit(self):
        self.assertEqual(len(validate_task("x" * MAX_TASK_LENGTH)), MAX_TASK_LENGTH)

        with self.assertRaisesRegex(ValueError, "too long"):
            validate_task("x" * (MAX_TASK_LENGTH + 1))

    def test_spaces_dont_count_toward_the_limit(self):
        task = " " * 10 + "x" * MAX_TASK_LENGTH + " " * 10

        self.assertEqual(len(validate_task(task)), MAX_TASK_LENGTH)


class TestPermissions(unittest.TestCase):

    def test_an_agent_may_use_only_its_listed_tools(self):
        self.assertTrue(is_tool_allowed("research", "get_weather"))
        self.assertTrue(is_tool_allowed("coding", "read_text_file"))
        self.assertFalse(is_tool_allowed("coding", "get_weather"))
        self.assertFalse(is_tool_allowed("manager", "read_text_file"))

    def test_unknown_agents_and_tools_are_refused(self):
        self.assertFalse(is_tool_allowed("research", "delete_file"))
        self.assertFalse(is_tool_allowed("intruder", "read_text_file"))


@mock.patch("multi_agent.main.setup_logging")
@mock.patch("multi_agent.main.MODEL", "test-model")
class TestMain(unittest.TestCase):

    def run_main(self, task):
        with (
            mock.patch("builtins.input", return_value=task),
            mock.patch("builtins.print"),
            self.assertRaises(SystemExit) as raised,
        ):
            main()

        return str(raised.exception.code)

    @mock.patch("multi_agent.main.run_manager")
    def test_an_invalid_task_stops_before_any_agent_runs(self, run_manager, _setup):
        self.assertIn("Task cannot be empty", self.run_main("   "))
        run_manager.assert_not_called()

    @mock.patch("multi_agent.main.run_manager", side_effect=LLMError("down"))
    def test_a_model_failure_ends_with_a_message(self, _run_manager, _setup):
        self.assertIn("could not get a reply from the model. down", self.run_main("T"))


@mock.patch("multi_agent.workers.reviewer_agent.logger")
class TestParseReview(unittest.TestCase):

    def test_accepts_both_statuses_and_common_spellings(self, _logger):
        for status, expected in [
            ("approved", "approved"),
            ("Approved ", "approved"),
            ("needs_revision", "needs_revision"),
            ("Needs revision", "needs_revision"),
            ("needs-revision", "needs_revision"),
        ]:
            with self.subTest(status=status):
                result = parse_review(f'{{"status": "{status}", "feedback": "x"}}')
                self.assertEqual(result, {"status": expected, "feedback": "x"})

    def test_missing_or_non_text_feedback_becomes_text(self, _logger):
        for reply, expected in [
            ('{"status": "approved"}', ""),
            ('{"status": "approved", "feedback": null}', ""),
            ('{"status": "needs_revision", "feedback": ["a", "b"]}', '["a", "b"]'),
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(parse_review(reply)["feedback"], expected)

    def test_a_reply_without_a_clear_status_is_never_an_approval(self, fake_logger):
        for reply in [
            "",
            "The code looks approved to me.",
            '["approved"]',
            '{"feedback": "approved"}',
            '{"status": true}',
            '{"status": "not approved"}',
            '{"status": "approved or needs_revision"}',
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(
                    parse_review(reply),
                    {"status": "needs_revision", "feedback": reply},
                )
                self.assertIn("no clear status", fake_logger.warning.call_args.args[0])


class TestLatestCodeReviewed(unittest.TestCase):

    def test_only_a_review_after_the_latest_code_counts(self):
        for history, expected in [
            ([], False),
            (["review"], False),
            (["coding"], False),
            (["coding", "review"], True),
            (["coding", "review", "coding"], False),
            (["coding", "review", "coding", "review", "research"], True),
        ]:
            with self.subTest(history=history):
                self.assertIs(latest_code_reviewed({"history": history}), expected)


class TestResult(unittest.TestCase):

    def state(self, history, review_result="", code="SOURCE"):
        return {"history": history, "review": review_result, "code": code}

    def test_verdict(self):
        for state, expected in [
            (self.state([], code=""), "No code was written."),
            (self.state(["coding"]), "never reviewed"),
            (self.state(["coding", "review"], APPROVED), "Approved by the reviewer."),
            (self.state(["coding", "review"], REJECTED), "still wants changes"),
            # An approval of earlier code says nothing about the rewrite
            (self.state(["coding", "review", "coding"], APPROVED), "never reviewed"),
        ]:
            with self.subTest(expected=expected, history=state["history"]):
                self.assertIn(expected, verdict(state))

    def test_review_of_earlier_code_is_labelled(self):
        stale = self.state(["coding", "review", "coding"], APPROVED)
        current = self.state(["coding", "review"], APPROVED)

        self.assertIn("not of the final code", format_review(stale))
        self.assertEqual(format_review(current), "Status: approved\nFeedback: Fine.")
        self.assertEqual(format_review(self.state([])), "")


class TestParseChoice(unittest.TestCase):

    def test_accepts_one_word_replies_and_common_variations(self):
        for reply, expected in [
            ("research", "research"),
            (" Review.\n", "review"),
            ("**coding**", "coding"),
            ("`finish`", "finish"),
            ("The next worker is: review", "review"),
            ("coding, now that research is done", "coding"),
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(parse_choice(reply), expected)

    def test_rejects_replies_without_one_clear_choice(self):
        for reply in ["", "tester", "reviewer", "I'd run coding then review"]:
            with self.subTest(reply=reply):
                with self.assertRaisesRegex(ValueError, "Unknown worker"):
                    parse_choice(reply)


class TestChooseWorker(unittest.TestCase):

    def sent_prompt(self, state):
        with mock.patch("multi_agent.agent.manager.ask", return_value="finish") as ask:
            self.assertEqual(choose_worker(state), "finish")

        return ask.call_args.args[0]

    def test_prompt_shows_what_has_been_done_but_not_the_outputs(self):
        state = create_state("TASK")
        state.update(research="FACTS", code="SOURCE", review=REJECTED)
        state["history"] = ["research", "coding", "review"]
        state["revision_count"] = 2

        prompt = self.sent_prompt(state)

        for text in [
            "TASK",
            "Research available: yes\n",
            "Code available: yes\n",
            "Latest code reviewed: yes\n",
            "Review status: needs_revision\n",
            "Workers that have already run: ['research', 'coding', 'review']\n",
            "Revision count: 2\n",
            f"Maximum revisions: {MAX_REVISIONS}\n",
        ]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)

        # Worker output stays out, however long it gets
        for text in ["FACTS", "SOURCE", "Validate the input."]:
            with self.subTest(text=text):
                self.assertNotIn(text, prompt)

    def test_prompt_before_any_worker_has_run(self):
        prompt = self.sent_prompt(create_state("TASK"))

        for text in [
            "Research available: no\n",
            "Code available: no\n",
            "Latest code reviewed: no\n",
            "Review status: none\n",
            "Workers that have already run: []\n",
        ]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)

    def test_the_prompt_size_doesnt_grow_with_the_outputs(self):
        short, long = create_state("TASK"), create_state("TASK")
        short.update(research="r", code="c")
        long.update(research="r" * 10_000, code="c" * 10_000)

        self.assertEqual(len(self.sent_prompt(short)), len(self.sent_prompt(long)))


@mock.patch("multi_agent.agent.manager.logger")
@mock.patch("multi_agent.agent.manager.review", return_value=APPROVED)
@mock.patch("multi_agent.agent.manager.write_code", return_value="SOURCE")
@mock.patch("multi_agent.agent.manager.research", return_value="FACTS")
class TestRunManager(unittest.TestCase):

    def run_with(self, *choices):
        with mock.patch("multi_agent.agent.manager.choose_worker", side_effect=choices):
            return run_manager("TASK")

    def test_each_worker_gets_the_earlier_output(
        self, fake_research, fake_code, fake_review, _logger
    ):
        state = self.run_with("research", "coding", "review", "finish")

        fake_research.assert_called_once_with("TASK")
        fake_code.assert_called_once_with("TASK", "FACTS", "")
        fake_review.assert_called_once_with("TASK", "SOURCE")
        self.assertEqual(
            state,
            {
                "task": "TASK",
                "research": "FACTS",
                "code": "SOURCE",
                "review": APPROVED,
                "history": ["research", "coding", "review"],
                "revision_count": 0,
            },
        )

    def test_a_revision_gets_the_reviewers_feedback(
        self, _research, fake_code, fake_review, _logger
    ):
        fake_code.side_effect = ["first", "second"]
        fake_review.side_effect = [REJECTED, APPROVED]

        state = self.run_with("coding", "review", "coding", "review", "finish")

        self.assertEqual(fake_code.call_args.args, ("TASK", "", "Validate the input."))
        self.assertEqual(fake_review.call_args.args, ("TASK", "second"))
        self.assertEqual(state["revision_count"], 1)
        self.assertEqual(state["review"], APPROVED)

    def test_revisions_stop_at_the_limit_and_the_last_one_is_reviewed(
        self, _research, fake_code, fake_review, fake_logger
    ):
        fake_review.return_value = REJECTED

        # A manager that always wants another revision
        state = self.run_with(*["coding", "review"] * 5)

        # The first version plus MAX_REVISIONS rewrites
        self.assertEqual(MAX_REVISIONS, 3)
        self.assertEqual(fake_code.call_count, 4)
        self.assertEqual(fake_review.call_count, 4)
        self.assertEqual(state["revision_count"], 3)
        self.assertTrue(latest_code_reviewed(state))
        fake_logger.warning.assert_called_with("Maximum revisions (3) reached.")

    def test_rewriting_without_a_review_also_counts(
        self, _research, fake_code, _review, _logger
    ):
        state = self.run_with(*["coding"] * 10)

        self.assertEqual(fake_code.call_count, 4)
        self.assertEqual(state["history"], ["coding"] * 4)

    def test_the_longest_normal_run_fits_within_the_step_limit(
        self, _research, _code, fake_review, fake_logger
    ):
        fake_review.return_value = REJECTED

        state = self.run_with("research", *["coding", "review"] * 4, "finish")

        self.assertEqual(len(state["history"]), 9)
        self.assertNotIn(
            "without choosing finish", str(fake_logger.warning.call_args_list)
        )

    def test_the_manager_decides_the_order_and_can_repeat_a_worker(
        self, _research, _code, fake_review, _logger
    ):
        fake_review.side_effect = [REJECTED, APPROVED]

        state = self.run_with("coding", "review", "review", "finish")

        self.assertEqual(state["history"], ["coding", "review", "review"])
        self.assertEqual(state["review"], APPROVED)

    def test_repeated_reviews_are_stopped(
        self, _research, _code, fake_review, fake_logger
    ):
        # No new code, so the revision limit never applies
        with mock.patch(
            "multi_agent.agent.manager.choose_worker", return_value="review"
        ):
            state = run_manager("TASK")

        self.assertEqual(fake_review.call_count, MAX_STEPS)
        self.assertEqual(state["review"], APPROVED)
        self.assertIn(
            "without choosing finish", fake_logger.warning.call_args.args[0]
        )

    def test_unknown_worker_raises(self, *_):
        with mock.patch("multi_agent.agent.manager.ask", return_value="tester"):
            with self.assertRaisesRegex(ValueError, "tester"):
                run_manager("TASK")


if __name__ == "__main__":
    unittest.main()
