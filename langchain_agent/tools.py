"""
The time, dice, and password functions from tools/tools.py as LangChain tools.

@tool reads each function's name, docstring, and argument types, so the model
is told what the tool does and what to send. The function is still called
normally when the tool runs.
"""

from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from tools import tools as functions


@tool
def current_time() -> str:
    """Returns the current date and time."""

    return functions.get_current_time()


@tool
def roll_dice() -> int:
    """Rolls a six-sided die and returns the result, from 1 to 6."""

    return functions.roll_dice()


@tool
def generate_password(
    length: Annotated[int, Field(ge=8, le=128, description="Number of characters")] = 12,
) -> str:
    """Generates a random password of letters, digits, and punctuation."""

    # The limits are checked before this runs. Without them, a request for a
    # billion characters would stall the program
    return functions.generate_password(length)


LOCAL_TOOLS = [current_time, roll_dice, generate_password]
