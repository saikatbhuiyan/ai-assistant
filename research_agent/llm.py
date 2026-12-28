"""The model call the agent, planner, verifier and report writer share."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from multi_agent.config import LLM_MAX_ATTEMPTS, positive_number

load_dotenv()

# Seconds to wait for each try. More than LLM_TIMEOUT, because the prompts here
# contain whole web pages: with qwen3.8:27b, one normal reply took 158 seconds.
# A limit below that would end the reply and start it again
RESEARCH_LLM_TIMEOUT = positive_number("RESEARCH_LLM_TIMEOUT", 600, float)

# The client retries a failed request itself, so LLM_MAX_ATTEMPTS tries means
# one fewer retry
client = OpenAI(
    base_url=os.getenv("BASE_URL") or "http://localhost:11434/v1",
    api_key=os.getenv("API_KEY") or "ollama",
    timeout=RESEARCH_LLM_TIMEOUT,
    max_retries=LLM_MAX_ATTEMPTS - 1,
)


@dataclass
class Usage:
    """What the model calls in one measure_usage() block needed."""

    calls: int = 0
    # Added up over all calls. The conversation is sent again with each one, so
    # the same text counts many times
    tokens_read: int = 0
    tokens_written: int = 0
    # The most tokens in one call. Above the model's context length, Ollama
    # leaves out the oldest messages without an error
    largest_prompt: int = 0


# A ContextVar, so researches in different threads don't count each other's calls
_usage: ContextVar[Usage | None] = ContextVar("usage", default=None)


@contextmanager
def measure_usage() -> Iterator[Usage]:
    """Counts the calls and tokens of every ask() inside the with block."""

    usage = Usage()
    token = _usage.set(usage)

    try:
        yield usage
    finally:
        _usage.reset(token)


def ask(messages, **options):
    """One request to the model. Returns its message."""

    response = client.chat.completions.create(
        model=os.getenv("MODEL") or "", messages=messages, **options
    )

    if usage := _usage.get():
        usage.calls += 1
        # Not every server reports the tokens
        if tokens := response.usage:
            usage.tokens_read += tokens.prompt_tokens
            usage.tokens_written += tokens.completion_tokens
            usage.largest_prompt = max(usage.largest_prompt, tokens.prompt_tokens)

    return response.choices[0].message
