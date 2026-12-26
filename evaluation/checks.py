"""
Checks the tool calls of one run. It's plain code, so the same run always gets
the same result. What code can check, code should: the judge is only for the
rest.
"""


def find_tool_problems(messages, expected) -> list[str]:
    """
    Compares the tool calls in the agent's messages with the expected ones.

    Args:
        messages (list): Every message of the run, from ask_agent().
        expected (dict): The arguments that matter for each expected tool, as
            in Case.tools.

    Returns:
        list: What was wrong, in words. Empty if the agent did what it should.
    """
    calls = [call for m in messages for call in getattr(m, "tool_calls", [])]
    names = [call["name"] for call in calls]
    problems = []

    for name in expected:
        if names.count(name) != 1:
            problems.append(f"{name} called {names.count(name)} times, expected 1")

    for name in dict.fromkeys(names):
        if name not in expected:
            problems.append(f"{name} called, but not needed")

    for call in calls:
        for argument, value in expected.get(call["name"], {}).items():
            if call["args"].get(argument) != value:
                problems.append(
                    f"{call['name']} called with {argument}="
                    f"{call['args'].get(argument)!r}, expected {value!r}"
                )

    return problems
