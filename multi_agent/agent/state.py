"""
The manager's working memory for one task. It's one level above the agent state
in the project's state.py: it tracks which workers have run and what each
produced.
"""


def create_state(task):
    """Creates the state for a new task."""

    return {
        "task": task,
        "research": "",
        "code": "",
        "review": "",
        "history": [],  # the workers that have run, in order
        "revision_count": 0,  # times the code has been rewritten
    }


def latest_code_reviewed(state) -> bool:
    """
    True if a review ran after the code was last written.

    state["review"] keeps the last review even after the code is rewritten, so
    its status alone doesn't say whether the current code has been checked.
    """
    history = state["history"]

    if "coding" not in history:
        return False

    last_coding = max(i for i, worker in enumerate(history) if worker == "coding")

    return "review" in history[last_coding + 1 :]
