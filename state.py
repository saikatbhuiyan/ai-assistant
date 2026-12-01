"""
The agent's working memory while it answers one request. This isn't the chat
history: a new state is created for every request and then thrown away.
"""


def create_state(user_request, max_steps=5):
    """
    Creates the state for a new request.

    A function rather than a shared template, so two requests never share lists.
    """
    return {
        "user_request": user_request,
        "current_step": 0,
        "max_steps": max_steps,
        "actions": [],
        "observations": [],
        "finished": False,
        "final_answer": "",
    }


def add_action(state, action):
    """Records an action chosen by the planner."""
    state["actions"].append(action)


def record_observation(state, action, observation):
    """Records what happened when an action ran."""
    state["observations"].append(
        {
            "step": state["current_step"],
            "action": action,
            "observation": observation,
        }
    )


def next_step(state):
    """Moves to the next step."""
    state["current_step"] += 1


def can_continue(state):
    """True while the request is unfinished and under the step limit."""
    return not state["finished"] and state["current_step"] < state["max_steps"]


def finish(state, answer):
    """Stores the final answer and marks the request as finished."""
    state["final_answer"] = answer
    state["finished"] = True
