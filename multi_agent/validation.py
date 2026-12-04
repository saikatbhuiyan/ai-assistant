"""Checks on what the user types, before it reaches an agent."""

# About 1,000 words. A longer task makes every prompt longer, and every worker
# and manager prompt includes it
MAX_TASK_LENGTH = 5000


def validate_task(task) -> str:
    """
    Returns the task without spaces at either end.

    Raises:
        ValueError: If the task is empty, only spaces, or too long.
    """
    # Strip first, or "   " would pass as a task
    task = task.strip()

    if not task:
        raise ValueError("Task cannot be empty.")

    if len(task) > MAX_TASK_LENGTH:
        raise ValueError(
            f"Task is too long: {len(task)} characters, "
            f"the limit is {MAX_TASK_LENGTH}."
        )

    return task
