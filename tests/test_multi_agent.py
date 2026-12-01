import os
import unittest
from unittest import mock

# multi_agent.llm creates an OpenAI client on import, which needs some API key
os.environ.setdefault("API_KEY", "test")

from multi_agent.coding_agent import write_code
from multi_agent.llm import ask as ask_model
from multi_agent.main import format_review, verdict
from multi_agent.manager import (
    MAX_REVISIONS,
    MAX_STEPS,
    choose_worker,
    parse_choice,
    run_manager,
)
from multi_agent.research_agent import research
from multi_agent.reviewer_agent import parse_review, review
from multi_agent.state import create_state, latest_code_reviewed

APPROVED = {"status": "approved", "feedback": "Fine."}
REJECTED = {"status": "needs_revision", "feedback": "Validate the input."}


def sent_prompt(module, call, *args):
    """Runs a worker with a fake model and returns the prompt it sent."""

    with mock.patch(f"multi_agent.{module}.ask", return_value="REPLY") as ask:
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

        with mock.patch("multi_agent.reviewer_agent.ask", return_value=reply) as ask:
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
                with mock.patch("multi_agent.reviewer_agent.ask") as ask:
                    result = review("TASK", code)

                ask.assert_not_called()
                self.assertEqual(result["status"], "needs_revision")


class TestAsk(unittest.TestCase):

    def test_json_is_only_requested_when_asked_for(self):
        with mock.patch("multi_agent.llm.client.chat.completions.create") as create:
            create.return_value.choices[0].message.content = "reply"

            ask_model("prompt")
            self.assertNotIn("response_format", create.call_args.kwargs)

            ask_model("prompt", json_reply=True)
            self.assertEqual(
                create.call_args.kwargs["response_format"], {"type": "json_object"}
            )


@mock.patch("builtins.print")
class TestParseReview(unittest.TestCase):

    def test_accepts_both_statuses_and_common_spellings(self, _print):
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

    def test_missing_or_non_text_feedback_becomes_text(self, _print):
        for reply, expected in [
            ('{"status": "approved"}', ""),
            ('{"status": "approved", "feedback": null}', ""),
            ('{"status": "needs_revision", "feedback": ["a", "b"]}', '["a", "b"]'),
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(parse_review(reply)["feedback"], expected)

    def test_a_reply_without_a_clear_status_is_never_an_approval(self, _print):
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

    def test_prompt_shows_the_manager_everything_done_so_far(self):
        state = create_state("TASK")
        state.update(research="FACTS", code="SOURCE", review=REJECTED)
        state["history"] = ["research", "coding", "review"]
        state["revision_count"] = 2

        with mock.patch("multi_agent.manager.ask", return_value="finish") as ask:
            self.assertEqual(choose_worker(state), "finish")

        prompt = ask.call_args.args[0]

        for text in [
            "TASK",
            "FACTS",
            "SOURCE",
            "Validate the input.",
            "['research', 'coding', 'review']",
            "Revision count:\n2\n",
            f"Maximum revisions:\n{MAX_REVISIONS}\n",
            "Has the latest code been reviewed:\nyes\n",
        ]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)


@mock.patch("builtins.print")
@mock.patch("multi_agent.manager.review", return_value=APPROVED)
@mock.patch("multi_agent.manager.write_code", return_value="SOURCE")
@mock.patch("multi_agent.manager.research", return_value="FACTS")
class TestRunManager(unittest.TestCase):

    def run_with(self, *choices):
        with mock.patch("multi_agent.manager.choose_worker", side_effect=choices):
            return run_manager("TASK")

    def test_each_worker_gets_the_earlier_output(
        self, fake_research, fake_code, fake_review, _print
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
        self, _research, fake_code, fake_review, _print
    ):
        fake_code.side_effect = ["first", "second"]
        fake_review.side_effect = [REJECTED, APPROVED]

        state = self.run_with("coding", "review", "coding", "review", "finish")

        self.assertEqual(fake_code.call_args.args, ("TASK", "", "Validate the input."))
        self.assertEqual(fake_review.call_args.args, ("TASK", "second"))
        self.assertEqual(state["revision_count"], 1)
        self.assertEqual(state["review"], APPROVED)

    def test_revisions_stop_at_the_limit_and_the_last_one_is_reviewed(
        self, _research, fake_code, fake_review, fake_print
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
        fake_print.assert_called_with("Maximum revisions (3) reached.")

    def test_rewriting_without_a_review_also_counts(
        self, _research, fake_code, _review, _print
    ):
        state = self.run_with(*["coding"] * 10)

        self.assertEqual(fake_code.call_count, 4)
        self.assertEqual(state["history"], ["coding"] * 4)

    def test_the_longest_normal_run_fits_within_the_step_limit(
        self, _research, _code, fake_review, fake_print
    ):
        fake_review.return_value = REJECTED

        state = self.run_with("research", *["coding", "review"] * 4, "finish")

        self.assertEqual(len(state["history"]), 9)
        self.assertNotIn(
            "without choosing finish", str(fake_print.call_args_list)
        )

    def test_the_manager_decides_the_order_and_can_repeat_a_worker(
        self, _research, _code, fake_review, _print
    ):
        fake_review.side_effect = [REJECTED, APPROVED]

        state = self.run_with("coding", "review", "review", "finish")

        self.assertEqual(state["history"], ["coding", "review", "review"])
        self.assertEqual(state["review"], APPROVED)

    def test_repeated_reviews_are_stopped(
        self, _research, _code, fake_review, fake_print
    ):
        # No new code, so the revision limit never applies
        with mock.patch("multi_agent.manager.choose_worker", return_value="review"):
            state = run_manager("TASK")

        self.assertEqual(fake_review.call_count, MAX_STEPS)
        self.assertEqual(state["review"], APPROVED)
        self.assertIn("without choosing finish", fake_print.call_args.args[0])

    def test_unknown_worker_raises(self, *_):
        with mock.patch("multi_agent.manager.ask", return_value="tester"):
            with self.assertRaisesRegex(ValueError, "tester"):
                run_manager("TASK")


if __name__ == "__main__":
    unittest.main()
