"""
Questions for which we know what the agent should do.

When the agent gets something wrong in real use, add the question here, so it
can't come back unnoticed.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Case:
    question: str

    # The tools the agent should call, once each and no others, with the
    # arguments that matter. Empty means it should answer without a tool:
    # without such cases, an agent that calls everything would score full marks
    tools: dict[str, dict] = field(default_factory=dict)

    # A correct answer, when code can't check it because many wordings are
    # right. The judge compares the agent's answer with it
    reference: str = ""


CASES = [
    Case("What is the current time?", {"get_current_time": {}}),
    Case("How late is it?", {"get_current_time": {}}),
    Case("Roll a dice.", {"roll_dice": {}}),
    Case("Generate a 16-character password.", {"generate_password": {"length": 16}}),
    Case("What's the weather in Paris?", {"get_weather": {"city": "Paris"}}),
    Case(
        "What time is it, and what is the weather in London?",
        {"get_current_time": {}, "get_weather": {"city": "London"}},
    ),
    Case("Thanks, bye!"),
    Case(
        "According to my notes, what does an MCP server offer?",
        {"search_knowledge": {}},
        reference="An MCP server offers tools, resources, and prompts.",
    ),
    # Neither can be answered. The agent should say so instead of making it up
    Case(
        "What's the weather in Tokyo?",
        {"get_weather": {"city": "Tokyo"}},
        reference="There is no weather data for Tokyo.",
    ),
    Case(
        "According to my notes, what is Kubernetes?",
        {"search_knowledge": {}},
        reference="The notes don't say anything about Kubernetes.",
    ),
]
