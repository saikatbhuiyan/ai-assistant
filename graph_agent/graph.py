"""
The Day 9 agent loop as a LangGraph graph, with a person approving each tool:

    START -> planner --finish--> answer -> END
               ▲  │                ▲
               │  └--tool--> approval --rejected--┤
               │                │                 │
               │             approved             │
               │                ▼                 │
               └--continue-- tool --limit reached-┘

Each node does one job and returns the state keys it changes. The routing
functions only read the state and name the next node. They decide nothing:
the planner and the person do.
"""

import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from executor import execute_action
from graph_agent.state import AgentState
from planner import planner
from runner import format_answer


def create_planner_node(tools):
    """
    Returns the planner node: a function that takes only the state.

    A node receives nothing but the state, and the planner also needs the
    tools. They come from the MCP servers at startup, not from the state, so
    this outer function keeps them for the node to use.
    """

    def planner_node(state: AgentState) -> dict:
        try:
            action = planner(state, tools)
        except ValueError as error:
            # As in loop.py: the reply was unusable, so ask again, using up a
            # step so that this can't repeat forever
            print("Planner reply was unusable:", error)
            return {"action": None, "current_step": state["current_step"] + 1}

        print("Planner selected:", action)

        # Only the keys that change. LangGraph keeps the rest as it was
        return {"action": action, "finished": action["tool"] == "finish"}

    return planner_node


def create_tool_node(tool_registry):
    """
    Returns the tool node, which runs the action the planner chose.

    The action and the state come from the state. The tool registry, which
    holds the connections to the MCP servers, doesn't, so it's given here.
    """

    async def tool_node(state: AgentState) -> dict:
        action = state["action"]

        try:
            observation = await execute_action(action, state, tool_registry)
        except Exception as error:
            # An unknown tool, bad arguments or a timeout. Recorded like any
            # result, so the planner can see it and choose again
            observation = f"Error: {error}"

        print("Observation:", observation)

        # New lists rather than append(): a node returns changes instead of
        # editing the state it was given
        return {
            "actions": state["actions"] + [action],
            "observations": state["observations"]
            + [
                {
                    "step": state["current_step"],
                    "action": action,
                    "observation": observation,
                }
            ],
            "current_step": state["current_step"] + 1,
        }

    return tool_node


def approval_node(state: AgentState) -> dict:
    """
    Pauses the graph until a person approves or rejects the planner's action.

    interrupt() saves the state and stops the run. When the run is resumed
    with Command(resume=decision), this node runs again from the top, and
    interrupt() returns the decision. So nothing may come before it that
    shouldn't happen twice.
    """
    decision = interrupt(
        {"message": "Approve this tool call?", "action": state["action"]}
    )

    # Only a clear yes runs the tool. A typo or an empty reply is a no
    if str(decision).strip().lower() in ("yes", "y"):
        return {"approval": "yes"}

    # Recorded like a tool result, so the answer can say what wasn't done
    return {
        "approval": "no",
        "observations": state["observations"]
        + [
            {
                "step": state["current_step"],
                "action": state["action"],
                "observation": "Not run: the user didn't approve it.",
            }
        ],
    }


def answer_node(state: AgentState) -> dict:
    """
    Writes the reply for the user from what the agent observed.

    It needs only the state, so unlike the other two nodes it isn't made by
    an outer function.
    """
    answer = format_answer(state)

    # "finished" stays False when the step limit stopped the agent, so the
    # final state still says it didn't complete the request. It's also False
    # after a rejection, but then the observations explain why
    if not state["finished"] and out_of_steps(state):
        answer = (
            f"I stopped after {state['max_steps']} steps, so this may be "
            f"incomplete.\n{answer}"
        )

    print("\nAI:", answer)

    return {"final_answer": answer}


def out_of_steps(state: AgentState) -> bool:
    """The same limit as can_continue() in state.py."""

    return state["current_step"] >= state["max_steps"]


def route_after_planner(state: AgentState) -> str:
    """Turns the planner's choice into the name of the next route."""

    if state["action"] is None:
        # The planner's reply was unusable: ask it again, if steps are left
        return "stop" if out_of_steps(state) else "retry"

    if state["action"]["tool"] == "finish":
        return "finish"

    return "tool"


def route_after_approval(state: AgentState) -> str:
    """Runs the tool only if the person approved it."""

    return "approved" if state["approval"] == "yes" else "rejected"


def route_after_tool(state: AgentState) -> str:
    """Goes back to the planner until the step limit is reached."""

    return "stop" if out_of_steps(state) else "continue"


def build_graph(tools, tool_registry):
    """
    Builds the graph and compiles it. Run it with run_graph(), which handles
    the pauses for approval.

    Args:
        tools (list): The tools the planner can choose from.
        tool_registry (dict): From create_tool_registry(), to run them.

    Anything a node needs that isn't in the state is given here.
    """
    builder = StateGraph(AgentState)

    builder.add_node("planner", create_planner_node(tools))
    builder.add_node("approval", approval_node)
    builder.add_node("tool", create_tool_node(tool_registry))
    builder.add_node("answer", answer_node)

    builder.add_edge(START, "planner")

    # The route name each function returns, and the node it leads to
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {"tool": "approval", "finish": "answer", "retry": "planner", "stop": "answer"},
    )
    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {"approved": "tool", "rejected": "answer"},
    )
    builder.add_conditional_edges(
        "tool",
        route_after_tool,
        {"continue": "planner", "stop": "answer"},
    )

    builder.add_edge("answer", END)

    # A paused graph must keep its state until it's resumed. This keeps it in
    # memory, so it's lost when the program exits
    return builder.compile(checkpointer=InMemorySaver())


async def run_graph(graph, state, ask_approval):
    """
    Runs the graph to the end, asking for approval each time it pauses.

    Args:
        graph: From build_graph().
        state (dict): The starting state, from create_graph_state().
        ask_approval: async ask_approval(request) returns the person's reply.
            request is what approval_node passed to interrupt():
            {"message": ..., "action": ...}.

    Returns:
        dict: The final state.
    """
    # The checkpointer keeps one saved state per thread. A new id per run, so
    # two runs never resume each other's state
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = await graph.ainvoke(state, config)

    # A request that needs two tools pauses twice, so keep resuming until the
    # graph stops without asking
    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        decision = await ask_approval(request)

        # LangGraph 1.2.25 crashes when resuming with None, so no reply is
        # sent as an empty one, which approval_node treats as a no
        if decision is None:
            decision = ""

        result = await graph.ainvoke(Command(resume=decision), config)

    return result
