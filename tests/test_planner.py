import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

# planner.py creates an OpenAI client on import, which needs some API key
os.environ.setdefault("API_KEY", "test")

from planner import build_tool_descriptions, choose_tool, planner


def make_tool(name, description, input_schema=None):
    """A stand-in for a tool from discover_tools(), with the fields the planner uses."""

    return SimpleNamespace(
        name=name, description=description, input_schema=input_schema or {}
    )


TOOLS = [
    make_tool("get_current_time", "Returns the current date and time."),
    make_tool("get_weather", "Returns the weather for a city."),
]


def fake_reply(content):
    """A stand-in for client.chat.completions.create() that always replies with content."""

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    return mock.patch("planner.client.chat.completions.create", return_value=response)


class TestBuildToolDescriptions(unittest.TestCase):

    def test_lists_every_tool_with_its_description(self):
        text = build_tool_descriptions(TOOLS)

        self.assertIn("Tool: get_current_time\nDescription: Returns the current date and time.", text)
        self.assertIn("Tool: get_weather\nDescription: Returns the weather for a city.", text)

    def test_tool_without_description(self):
        text = build_tool_descriptions([make_tool("roll_dice", None)])

        self.assertIn("Description: No description.", text)
        self.assertNotIn("None", text)

    def test_includes_the_arguments_a_tool_expects(self):
        schema = {"properties": {"city": {"type": "string"}}, "required": ["city"]}

        text = build_tool_descriptions([make_tool("get_weather", "Weather.", schema)])

        self.assertIn(f"Arguments: {json.dumps(schema)}", text)

    def test_no_tools_gives_empty_text(self):
        self.assertEqual(build_tool_descriptions([]), "")


class TestChooseTool(unittest.TestCase):

    def test_prompt_lists_the_discovered_tools(self):
        with fake_reply("get_weather") as create:
            choose_tool("Is it raining?", TOOLS)

        prompt = create.call_args.kwargs["messages"][-1]["content"]

        self.assertIn("get_weather", prompt)
        self.assertIn("Is it raining?", prompt)

    def test_prompt_has_no_hard_coded_tools(self):
        with fake_reply("none") as create:
            choose_tool("Hello", [make_tool("get_weather", "Weather.")])

        prompt = create.call_args.kwargs["messages"][-1]["content"]

        for name in ["roll_dice", "generate_password", "get_current_time"]:
            with self.subTest(name=name):
                self.assertNotIn(name, prompt)

    def test_reply_is_cleaned(self):
        for reply, expected in [
            (" get_weather\n", "get_weather"),
            ("None", "none"),
            ("GET_CURRENT_TIME", "get_current_time"),
        ]:
            with self.subTest(reply=reply), fake_reply(reply):
                self.assertEqual(choose_tool("anything", TOOLS), expected)

    def test_empty_reply_means_no_tool(self):
        with fake_reply(None):
            self.assertEqual(choose_tool("anything", TOOLS), "none")

STATE = {
    "user_request": "Weather in Delhi and London?",
    "actions": [{"tool": "get_weather", "arguments": {"city": "Delhi"}}],
    "observations": ["Sunny, 32°C"],
}


class TestPlanner(unittest.TestCase):

    def test_reply_becomes_a_dictionary(self):
        reply = '{"tool": "get_weather", "arguments": {"city": "London"}}'

        with fake_reply(reply):
            self.assertEqual(
                planner(STATE, TOOLS),
                {"tool": "get_weather", "arguments": {"city": "London"}},
            )

    def test_prompt_has_the_request_progress_and_json_format(self):
        with fake_reply('{"tool": "finish", "arguments": {}}') as create:
            planner(STATE, TOOLS)

        prompt = create.call_args.kwargs["messages"][-1]["content"]

        for text in [
            "Weather in Delhi and London?",
            "'city': 'Delhi'",
            "Sunny, 32°C",
            "Tool: get_weather",
            # The doubled braces in the f-string reach the model as single ones
            '{"tool": "finish", "arguments": {}}',
        ]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)

    def test_asks_the_api_for_json(self):
        with fake_reply('{"tool": "finish", "arguments": {}}') as create:
            planner(STATE, TOOLS)

        self.assertEqual(
            create.call_args.kwargs["response_format"], {"type": "json_object"}
        )

    def test_json_that_does_not_name_a_tool_raises_value_error(self):
        for reply in ['["get_weather"]', '{"name": "get_weather"}', '{"tool": 1}']:
            with self.subTest(reply=reply), fake_reply(reply):
                with self.assertRaises(ValueError):
                    planner(STATE, TOOLS)

    def test_reply_that_is_not_json_raises_value_error(self):
        for reply in ["get_weather", "", None]:
            with self.subTest(reply=reply), fake_reply(reply):
                with self.assertRaises(ValueError):
                    planner(STATE, TOOLS)


if __name__ == "__main__":
    unittest.main()
