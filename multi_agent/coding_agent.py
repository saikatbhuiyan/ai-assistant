from multi_agent.llm import ask


def write_code(task, research_result, feedback="") -> str:
    """
    The coding worker: writes code for the task, using the research.

    feedback is the reviewer's, and is empty until there has been a review.
    """

    return ask(f"""
You are a coding agent.

Write Python code based on the task and the research.

Task:
{task}

Research:
{research_result}

Previous reviewer feedback:
{feedback}

If reviewer feedback is provided, correct the identified problems.

Return a short explanation and the complete Python code.
""")
