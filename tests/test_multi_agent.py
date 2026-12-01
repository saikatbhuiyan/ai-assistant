import os
import unittest
from unittest import mock

# multi_agent.llm creates an OpenAI client on import, which needs some API key
os.environ.setdefault("API_KEY", "test")

from multi_agent.coding_agent import write_code
from multi_agent.manager import choose_worker, parse_choice, run_manager
from multi_agent.research_agent import research
from multi_agent.reviewer_agent import review
from multi_agent.state import create_state


def sent_prompt(module, call, *args):
    """Runs a worker with a fake model and returns the prompt it sent."""

    with mock.patch(f"multi_agent.{module}.ask", return_value="REPLY") as ask:
        result = call(*args)

    return ask.call_args.args[0], result


class TestWorkers(unittest.TestCase):

    def test_each_worker_sends_its_inputs_and_returns_the_reply(self):
        for module, worker, args, role in [
            ("research_agent", research, ["TASK"], "research agent"),
            ("coding_agent", write_code, ["TASK", "FACTS"], "coding agent"),
            ("reviewer_agent", review, ["TASK", "SOURCE"], "reviewer agent"),
        ]:
            with self.subTest(role=role):
                prompt, result = sent_prompt(module, worker, *args)

                self.assertEqual(result, "REPLY")
                self.assertIn(f"You are a {role}.", prompt)
                for value in args:
                    self.assertIn(value, prompt)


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
        state.update(research="FACTS", code="SOURCE", review="VERDICT")
        state["history"] = ["research", "coding", "review"]

        with mock.patch("multi_agent.manager.ask", return_value="finish") as ask:
            self.assertEqual(choose_worker(state), "finish")

        prompt = ask.call_args.args[0]

        for text in ["TASK", "FACTS", "SOURCE", "VERDICT", "['research', 'coding', 'review']"]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)


@mock.patch("builtins.print")
@mock.patch("multi_agent.manager.review", return_value="VERDICT")
@mock.patch("multi_agent.manager.write_code", return_value="SOURCE")
@mock.patch("multi_agent.manager.research", return_value="FACTS")
class TestRunManager(unittest.TestCase):

    def run_with(self, *choices, **kwargs):
        with mock.patch("multi_agent.manager.choose_worker", side_effect=choices):
            return run_manager("TASK", **kwargs)

    def test_each_worker_gets_the_earlier_output(
        self, fake_research, fake_code, fake_review, _print
    ):
        state = self.run_with("research", "coding", "review", "finish")

        fake_research.assert_called_once_with("TASK")
        fake_code.assert_called_once_with("TASK", "FACTS")
        fake_review.assert_called_once_with("TASK", "SOURCE")
        self.assertEqual(
            state,
            {
                "task": "TASK",
                "research": "FACTS",
                "code": "SOURCE",
                "review": "VERDICT",
                "history": ["research", "coding", "review"],
            },
        )

    def test_the_manager_decides_the_order_and_can_repeat_a_worker(
        self, _research, _code, fake_review, _print
    ):
        fake_review.side_effect = ["first", "second"]

        state = self.run_with("coding", "review", "review", "finish")

        self.assertEqual(state["history"], ["coding", "review", "review"])
        self.assertEqual(state["review"], "second")

    def test_a_manager_that_never_finishes_is_stopped(
        self, _research, _code, fake_review, fake_print
    ):
        with mock.patch("multi_agent.manager.choose_worker", return_value="review"):
            state = run_manager("TASK")

        self.assertEqual(fake_review.call_count, 10)
        self.assertEqual(state["review"], "VERDICT")
        self.assertIn("without choosing finish", fake_print.call_args.args[0])

    def test_unknown_worker_raises(self, *_):
        with mock.patch("multi_agent.manager.ask", return_value="tester"):
            with self.assertRaisesRegex(ValueError, "tester"):
                run_manager("TASK")


if __name__ == "__main__":
    unittest.main()
