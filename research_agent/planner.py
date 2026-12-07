"""Turns a research request into a short plan the agent follows."""

from research_agent.llm import ask

PLANNER_PROMPT = """You are a research planner. Break the user's research request
into 4 to 6 short, numbered steps that a research agent can follow with web
searches and reading web pages. Reply with only the numbered steps."""


def create_research_plan(user_request) -> str:
    """Returns the plan as numbered lines of text."""

    message = ask(
        [
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": user_request},
        ]
    )

    return (message.content or "").strip()
