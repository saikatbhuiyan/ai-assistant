"""
The agent state as LangGraph sees it: the keys of create_state() in the
project's state.py, plus "action" and "approval", with the type of each value.

LangGraph passes this dictionary from node to node. Each node reads it and
returns the keys it changes.
"""

from typing import TypedDict

from state import create_state


class AgentState(TypedDict):
    user_request: str
    current_step: int
    max_steps: int
    actions: list[dict]
    observations: list[dict]
    finished: bool
    final_answer: str
    # The planner's latest choice, such as {"tool": "roll_dice", "arguments":
    # {}}. The loop kept it in a variable; a graph has only the state, so the
    # routing and the tool node read it here. None before the planner runs,
    # and after a reply it couldn't use
    action: dict | None
    # The person's reply to the latest action: "yes" or "no". None until asked
    approval: str | None


def create_graph_state(user_request, max_steps=5) -> AgentState:
    """The starting state: the loop's, with no action or approval yet."""

    return {**create_state(user_request, max_steps), "action": None, "approval": None}
