"""
The agent: create_agent() runs the loop that the project's other agents write
by hand. The model asks for tools, they run, their results go back to it, and
it continues until it answers without asking for one.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware

from langchain_agent.model import model

# Model replies per question. Without a limit, a model that keeps asking for
# tools would run about 5,000 replies before LangGraph's own limit stops it
MAX_MODEL_CALLS = 10


def build_agent(tools):
    """An agent that uses the model from .env and these tools."""

    return create_agent(
        model=model,
        tools=tools,
        # "end" stops with the messages so far, rather than an exception
        middleware=[
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end")
        ],
    )


async def ask_agent(agent, question) -> list:
    """Runs the agent on one question and returns every message in the run."""

    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    return result["messages"]
