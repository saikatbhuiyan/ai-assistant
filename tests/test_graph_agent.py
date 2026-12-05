import asyncio
import unittest
from typing import get_type_hints
from unittest import mock

from graph_agent.graph import build_graph, run_graph
from graph_agent.state import AgentState, create_graph_state
from loop import run_agent_loop
from state import create_state

DELHI = {"tool": "get_weather", "arguments": {"city": "Delhi"}}
FINISH = {"tool": "finish", "arguments": {}}
NOT_JSON = ValueError("not JSON")

# What the planner replies in each scenario, in order. A ValueError is an
# unusable reply. The last reply repeats, so a planner can keep going
SCENARIOS = {
    "one tool, then finish": [DELHI, FINISH],
    "finish at once": [FINISH],
    "never finishes": [DELHI],
    "unusable reply, then finish": [NOT_JSON, FINISH],
    "never replies usefully": [NOT_JSON],
    "unusable reply between tools": [DELHI, NOT_JSON, DELHI, FINISH],
}


def scripted(replies):
    """A fake planner that gives the replies in order, then repeats the last."""

    replies = list(replies)

    def planner(state, tools):
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return mock.Mock(side_effect=planner)


class GraphTestCase(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        # The nodes print their progress, which would clutter the test output
        self.enterContext(mock.patch("builtins.print"))
        self.execute = mock.AsyncMock(return_value="Sunny, 32°C")
        self.format_answer = mock.Mock(return_value="ANSWER")
        # The person approving each tool. Says yes unless a test changes it
        self.approve = mock.AsyncMock(return_value="yes")

    async def run_graph(self, planner, max_steps=5):
        with (
            mock.patch("graph_agent.graph.planner", planner),
            mock.patch("graph_agent.graph.execute_action", self.execute),
            mock.patch("graph_agent.graph.format_answer", self.format_answer),
        ):
            graph = build_graph(["TOOLS"], "REGISTRY")
            state = create_graph_state("Weather?", max_steps)
            return await run_graph(graph, state, self.approve)


class TestSameAsTheLoop(GraphTestCase):
    """The graph is the Day 9 loop in another form, so it must end the same way."""

    async def test_every_scenario_ends_in_the_same_state(self):
        for name, replies in SCENARIOS.items():
            with self.subTest(scenario=name):
                self.execute.reset_mock()
                loop_state = await run_agent_loop(
                    "Weather?",
                    scripted(replies),
                    self.execute,
                    self.format_answer,
                    ["TOOLS"],
                    "REGISTRY",
                )
                loop_tool_runs = self.execute.await_count

                self.execute.reset_mock()
                graph_state = await self.run_graph(scripted(replies))

                # The only keys the loop doesn't have
                graph_state.pop("action")
                graph_state.pop("approval")
                self.assertEqual(graph_state, loop_state)
                self.assertEqual(self.execute.await_count, loop_tool_runs)

    async def test_a_tool_error_ends_the_same_way(self):
        states = []

        for run in [self.run_with_loop, self.run_graph]:
            self.execute.side_effect = [ValueError("Unknown tool"), "ok"]
            states.append(await run(scripted([DELHI, DELHI, FINISH])))

        states[1].pop("action")
        states[1].pop("approval")
        self.assertEqual(states[1], states[0])

    async def run_with_loop(self, planner):
        return await run_agent_loop(
            "Weather?", planner, self.execute, self.format_answer, ["TOOLS"], "REGISTRY"
        )


class TestGraphBehaviour(GraphTestCase):

    async def test_a_tool_runs_with_the_registry_and_is_recorded(self):
        state = await self.run_graph(scripted([DELHI, FINISH]))

        self.execute.assert_awaited_once()
        action, _, registry = self.execute.await_args.args
        self.assertEqual((action, registry), (DELHI, "REGISTRY"))
        self.assertEqual(state["actions"], [DELHI])
        self.assertEqual(
            state["observations"],
            [{"step": 0, "action": DELHI, "observation": "Sunny, 32°C"}],
        )
        self.assertEqual(state["current_step"], 1)
        self.assertTrue(state["finished"])
        self.assertEqual(state["final_answer"], "ANSWER")
        self.assertEqual(state["action"], FINISH)

    async def test_the_step_limit_runs_at_most_max_steps_tools(self):
        for max_steps in [1, 2, 5]:
            with self.subTest(max_steps=max_steps):
                self.execute.reset_mock()

                state = await self.run_graph(scripted([DELHI]), max_steps)

                self.assertEqual(self.execute.await_count, max_steps)
                self.assertFalse(state["finished"])
                self.assertTrue(
                    state["final_answer"].startswith(
                        f"I stopped after {max_steps} steps"
                    )
                )

    async def test_a_tool_error_becomes_an_observation(self):
        self.execute.side_effect = [ValueError("Unknown tool: send_email"), "ok"]

        state = await self.run_graph(scripted([DELHI, DELHI, FINISH]))

        self.assertEqual(
            [entry["observation"] for entry in state["observations"]],
            ["Error: Unknown tool: send_email", "ok"],
        )
        self.assertTrue(state["finished"])

    async def test_an_unusable_reply_uses_a_step_and_is_asked_again(self):
        planner = scripted([NOT_JSON, FINISH])

        state = await self.run_graph(planner)

        self.assertEqual(planner.call_count, 2)
        self.assertEqual(state["current_step"], 1)
        self.assertTrue(state["finished"])
        self.execute.assert_not_awaited()

    async def test_the_answer_is_written_once(self):
        for replies in SCENARIOS.values():
            with self.subTest(replies=replies):
                self.format_answer.reset_mock()

                await self.run_graph(scripted(replies))

                self.format_answer.assert_called_once()


class TestApproval(GraphTestCase):

    async def test_every_tool_is_approved_before_it_runs(self):
        order = []
        self.approve.side_effect = lambda request: order.append("approve") or "yes"
        self.execute.side_effect = lambda *args: order.append("run") or "ok"

        await self.run_graph(scripted([DELHI, DELHI, FINISH]))

        # Two tools, so two pauses: the loop in run_graph handles both
        self.assertEqual(order, ["approve", "run", "approve", "run"])
        self.approve.assert_awaited_with(
            {"message": "Approve this tool call?", "action": DELHI}
        )

    async def test_finishing_asks_for_no_approval(self):
        await self.run_graph(scripted([FINISH]))

        self.approve.assert_not_awaited()

    async def test_a_rejected_tool_doesnt_run_and_the_answer_says_why(self):
        self.approve.return_value = "no"
        planner = scripted([DELHI, FINISH])

        state = await self.run_graph(planner)

        self.execute.assert_not_awaited()
        # A rejection ends the run: the planner isn't asked again
        planner.assert_called_once()
        self.assertEqual(state["actions"], [])
        self.assertEqual(
            state["observations"],
            [
                {
                    "step": 0,
                    "action": DELHI,
                    "observation": "Not run: the user didn't approve it.",
                }
            ],
        )
        self.assertFalse(state["finished"])
        self.assertEqual(state["approval"], "no")
        # Not the step limit's "I stopped after 5 steps"
        self.assertEqual(state["final_answer"], "ANSWER")
        self.format_answer.assert_called_once()

    async def test_a_later_rejection_keeps_the_earlier_results(self):
        self.approve.side_effect = ["yes", "no"]

        state = await self.run_graph(scripted([DELHI, DELHI, FINISH]))

        self.execute.assert_awaited_once()
        self.assertEqual(
            [entry["observation"] for entry in state["observations"]],
            ["Sunny, 32°C", "Not run: the user didn't approve it."],
        )

    async def test_only_a_clear_yes_approves(self):
        for reply, runs in [
            ("yes", True),
            ("Y", True),
            ("  Yes \n", True),
            ("no", False),
            ("", False),
            ("yse", False),
            ("yes please", False),
            (None, False),
        ]:
            with self.subTest(reply=reply):
                self.execute.reset_mock()
                self.approve.return_value = reply

                await self.run_graph(scripted([DELHI, FINISH]))

                self.assertEqual(self.execute.await_count, int(runs))

    async def test_runs_paused_at_the_same_time_resume_their_own_state(self):
        # Two requests waiting for approval at once, as with two users. With a
        # shared thread id, resuming one would continue the other's state
        async def approve_later(request):
            await asyncio.sleep(0.05)
            return "yes"

        def planner(state, tools):
            if state["actions"]:
                return FINISH
            return {"tool": "get_weather", "arguments": {"city": state["user_request"]}}

        with (
            mock.patch("graph_agent.graph.planner", planner),
            mock.patch("graph_agent.graph.execute_action", self.execute),
            mock.patch("graph_agent.graph.format_answer", self.format_answer),
        ):
            graph = build_graph(["TOOLS"], "REGISTRY")
            delhi, paris = await asyncio.gather(
                run_graph(graph, create_graph_state("Delhi"), approve_later),
                run_graph(graph, create_graph_state("Paris"), approve_later),
            )

        for state, city in [(delhi, "Delhi"), (paris, "Paris")]:
            with self.subTest(city=city):
                self.assertEqual(state["user_request"], city)
                self.assertEqual(state["actions"][0]["arguments"], {"city": city})
                self.assertTrue(state["finished"])


class TestShape(unittest.TestCase):

    def test_the_state_is_the_loops_state_plus_action_and_approval(self):
        self.assertEqual(
            list(get_type_hints(AgentState)),
            [*create_state("request"), "action", "approval"],
        )
        self.assertEqual(
            create_graph_state("request", 3),
            {**create_state("request", 3), "action": None, "approval": None},
        )

    def test_the_graph_has_the_loops_routes_plus_approval(self):
        graph = build_graph(["TOOLS"], "REGISTRY").get_graph()

        self.assertEqual(
            set(graph.nodes),
            {"__start__", "planner", "approval", "tool", "answer", "__end__"},
        )
        self.assertEqual(
            {(edge.source, edge.target) for edge in graph.edges},
            {
                ("__start__", "planner"),
                ("planner", "approval"),
                ("approval", "tool"),
                ("approval", "answer"),
                ("planner", "answer"),
                ("planner", "planner"),
                ("tool", "planner"),
                ("tool", "answer"),
                ("answer", "__end__"),
            },
        )


if __name__ == "__main__":
    unittest.main()
