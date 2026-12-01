from multi_agent.llm import ask


def write_code(task, research_result) -> str:
    """The coding worker: writes code for the task, using the research."""

    return ask(f"""
You are a coding agent.

Write Python code based on the task and the research.

Task:
{task}

Research:
{research_result}

Return a short explanation and the complete Python code.
""")
