"""
The tasks: what work is done, and from whose results.

The crew's tasks don't name an agent, so its manager chooses who does each.
CrewAI's manager can only hand a task to the agent the task names, so naming
one would leave it nothing to choose.
"""

from crewai import Task

from crew_agent.agents import researcher

# A made-up person, for the memory demo: the memory crew is asked this name
DEMO_NAME = "Nadia Rahman"

research_task = Task(
    description=(
        f"Hi, I am {DEMO_NAME}. Remember my name for future interactions. "
        "Research the concept of autonomous AI agents. Explain the agent loop, "
        "tools, state and observation. Before completing the task, use the "
        "mcp_current_time tool and include the time it returns in the result."
    ),
    expected_output=(
        "A concise technical explanation of autonomous AI agents, including the "
        "current time obtained from the MCP tool."
    ),
)

coding_task = Task(
    description=(
        "Using the research provided by the researcher, create a simple Python "
        "example of an AI agent loop."
    ),
    expected_output="A complete Python code example with a short explanation.",
    # The research task's result is given to this task
    context=[research_task],
)

review_task = Task(
    description=(
        "Review the Python code produced by the developer. Identify errors and "
        "suggest improvements."
    ),
    expected_output=(
        "A code review containing identified problems and recommended improvements."
    ),
    context=[coding_task],
)

# Run by a second crew, after the first. Nothing passes the name between them
# except the memory
memory_task = Task(
    description="What is the name of the person who introduced themselves earlier?",
    expected_output="The name of the person.",
    agent=researcher,
)
