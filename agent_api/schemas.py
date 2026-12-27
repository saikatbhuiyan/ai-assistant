"""
What the API accepts and returns. FastAPI checks each request against these
before the agent sees it, answers 422 if it doesn't fit, and shows them in /docs.
"""

from typing import Annotated

from pydantic import BaseModel, StringConstraints

from multi_agent.validation import MAX_TASK_LENGTH


# The spaces go first, so "   " is empty. A model given an empty question
# doesn't refuse it: it makes up something to answer
Question = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TASK_LENGTH),
]


class ChatRequest(BaseModel):
    message: Question


class ChatResponse(BaseModel):
    answer: str


class ResearchRequest(BaseModel):
    topic: Question
