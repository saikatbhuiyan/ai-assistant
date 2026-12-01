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
    }
