import unittest
from unittest import mock

from loop import run_agent_loop

FINISH = {"tool": "finish", "arguments": {}}
DELHI = {"tool": "get_weather", "arguments": {"city": "Delhi"}}


def scripted_planner(*replies):
    """A fake planner that gives the replies in order. Exceptions are raised."""

    return mock.Mock(side_effect=replies)


class TestAgentLoop(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        # The loop prints its progress, which would clutter the test output
        patcher = mock.patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)

        self.execute = mock.AsyncMock(return_value="Sunny, 32°C")
        self.format_answer = mock.Mock(return_value="ANSWER")

    async def run_loop(self, planner):
        return await run_agent_loop(
            "Weather?", planner, self.execute, self.format_answer, ["TOOLS"], "REGISTRY"
        )

    async def test_runs_an_action_then_finishes(self):
        state = await self.run_loop(scripted_planner(DELHI, FINISH))

        self.execute.assert_awaited_once_with(DELHI, state, "REGISTRY")
        self.assertEqual(state["actions"], [DELHI])
        self.assertEqual(
            state["observations"],
            [{"step": 0, "action": DELHI, "observation": "Sunny, 32°C"}],
        )
        self.assertTrue(state["finished"])
        self.assertEqual(state["final_answer"], "ANSWER")

    async def test_finishing_at_once_runs_no_tool(self):
        state = await self.run_loop(scripted_planner(FINISH))

        self.execute.assert_not_awaited()
        self.assertEqual(state["final_answer"], "ANSWER")

    async def test_step_limit_still_gives_an_answer(self):
        state = await self.run_loop(mock.Mock(return_value=DELHI))

        self.assertEqual(self.execute.await_count, 5)
        self.assertFalse(state["finished"])
        self.assertIn("I stopped after 5 steps", state["final_answer"])
        self.assertTrue(state["final_answer"].endswith("ANSWER"))

    async def test_tool_error_becomes_an_observation(self):
        self.execute.side_effect = [ValueError("Unknown tool: send_email"), "ok"]

        state = await self.run_loop(scripted_planner(DELHI, DELHI, FINISH))

        self.assertEqual(
            [entry["observation"] for entry in state["observations"]],
            ["Error: Unknown tool: send_email", "ok"],
        )
        self.assertTrue(state["finished"])

    async def test_unusable_planner_reply_is_asked_again(self):
        planner = scripted_planner(ValueError("not JSON"), FINISH)

        state = await self.run_loop(planner)

        self.assertEqual(planner.call_count, 2)
        self.assertEqual(state["current_step"], 1)
        self.assertTrue(state["finished"])

    async def test_planner_that_never_replies_properly_stops_at_the_limit(self):
        planner = mock.Mock(side_effect=ValueError("not JSON"))

        state = await self.run_loop(planner)

        self.assertEqual(planner.call_count, 5)
        self.assertFalse(state["finished"])


if __name__ == "__main__":
    unittest.main()
