from multi_agent.llm import ask


def review(task, code) -> str:
    """The reviewer worker: checks the code written for the task."""

    return ask(f"""
You are a reviewer agent.

Review the following solution.

Task:
{task}

Solution:
{code}

Check it for:
- Correctness
- Python syntax
- Logic
- Missing issues
- Possible improvements

Return a concise review.
""")
