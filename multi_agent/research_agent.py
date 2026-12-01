from multi_agent.llm import ask


def research(task) -> str:
    """The research worker: collects what's needed to do the task."""

    return ask(f"""
You are a research agent.

Your job is to research the following task:
{task}

Provide:
- Important concepts
- Key facts
- Relevant examples

Keep the response concise and useful for another AI agent.
""")
