"""
Tests for evaluation/: that it notices what an agent does wrong. The program is
run in its own process against a fake model server.
"""

import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

# langchain_agent.model stops the program if MODEL isn't set
os.environ.setdefault("MODEL", "test-model")

from evaluation.cases import CASES
from evaluation.checks import find_tool_problems
from evaluation.judge import judge
from tests.fake_server import FakeServerTest, text_reply


def run_with(*calls):
    """The messages of a run that made these (name, arguments) tool calls."""

    messages: list[BaseMessage] = [HumanMessage("Q")]

    for number, (name, args) in enumerate(calls):
        call_id = str(number)
        messages.append(AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}]))
        messages.append(ToolMessage("result", tool_call_id=call_id))

    return messages + [AIMessage("Done.")]


class TestToolProblems(unittest.TestCase):

    def test_the_expected_calls_have_no_problems(self):
        for calls, expected in [
            ([], {}),
            ([("roll_dice", {"sides": 6})], {"roll_dice": {}}),
            ([("password", {"length": 16})], {"password": {"length": 16}}),
            # In either order
            ([("weather", {}), ("time", {})], {"time": {}, "weather": {}}),
        ]:
            with self.subTest(calls=calls):
                self.assertEqual(find_tool_problems(run_with(*calls), expected), [])

    def test_each_mistake_is_found(self):
        dice, time = ("roll_dice", {}), ("time", {})

        for calls, expected, problem in [
            ([], {"time": {}}, "time called 0 times, expected 1"),
            ([dice, dice], {"roll_dice": {}}, "roll_dice called 2 times, expected 1"),
            ([time, dice], {"time": {}}, "roll_dice called, but not needed"),
            ([time], {}, "time called, but not needed"),
            (
                [("password", {"length": 8})],
                {"password": {"length": 16}},
                "password called with length=8, expected 16",
            ),
            (
                [("password", {})],
                {"password": {"length": 16}},
                "password called with length=None, expected 16",
            ),
        ]:
            with self.subTest(problem=problem):
                self.assertEqual(find_tool_problems(run_with(*calls), expected), [problem])


class TestJudge(unittest.TestCase):

    def judge(self, reply):
        with mock.patch("evaluation.judge.ask", return_value=reply) as ask:
            result = judge("QUESTION", "ANSWER {braces}", "REFERENCE")

        for text in ["QUESTION", "ANSWER {braces}", "REFERENCE"]:
            self.assertIn(text, ask.call_args.args[0])

        return result

    def test_only_a_clear_yes_is_correct(self):
        self.assertEqual(self.judge('{"reason": "Fine.", "correct": true}'), "")

        for reply in [
            '{"reason": "Prompts are missing.", "correct": false}',
            # Text, which would count as true
            '{"reason": "No.", "correct": "false"}',
            '{"reason": "No verdict."}',
            "[]",
            "null",
            "It's correct.",
            "",
        ]:
            with self.subTest(reply=reply):
                self.assertNotEqual(self.judge(reply), "")

    def test_the_reason_is_kept(self):
        result = self.judge(json.dumps({"reason": "Prompts are missing.", "correct": False}))

        self.assertEqual(result, "judged wrong: Prompts are missing.")


class TestProgram(FakeServerTest):

    def evaluate(self, server, *args):
        return subprocess.run(
            [sys.executable, "-m", "evaluation.main", *args],
            env={
                **os.environ,
                "MODEL": "test-model",
                "BASE_URL": server.url,
                "API_KEY": "test-key",
                "WEATHER_SERVER_URL": "",
                "NO_PROXY": "127.0.0.1",
            },
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_an_agent_that_never_uses_a_tool_fails(self):
        result = self.evaluate(self.start_server(text_reply("Sure!")), "--runs", "2")

        # It's right only where no tool is needed
        passes = 2 * sum(not case.tools for case in CASES)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout.count("PASS"), passes)
        self.assertIn(f"{passes} of {2 * len(CASES)} passed", result.stdout)
        self.assertIn("roll_dice called 0 times, expected 1", result.stdout)

    def test_without_the_model_nothing_is_scored(self):
        server = self.start_server(text_reply("Sure!"))
        server.models = []

        result = self.evaluate(server)

        self.assertEqual(result.returncode, 1)
        self.assertIn("The model test-model isn't installed.", result.stderr)
        self.assertNotIn("FAIL", result.stdout)
        self.assertEqual(server.chat_requests(), [])


if __name__ == "__main__":
    unittest.main()
