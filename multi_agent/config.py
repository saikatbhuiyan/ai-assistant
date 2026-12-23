"""
Settings for the multi-agent system, read once from .env or the environment.

Change a setting in .env, not in the code. Each one has a default except MODEL,
because a guessed model name that isn't installed would only fail later, with a
less helpful error.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def positive_number(name, default, kind):
    """
    Reads a setting that must be a number greater than zero.

    Raises:
        ValueError: If the value isn't a number of that kind, or is 0 or less,
        so a typo in .env stops the program at startup.
    """
    text = os.getenv(name) or str(default)

    try:
        value = kind(text)
    except ValueError:
        raise ValueError(f"{name} must be a number, not {text!r}") from None

    if value <= 0:
        raise ValueError(f"{name} must be greater than 0, not {text!r}")

    return value


MODEL = os.getenv("MODEL") or ""

# Ollama's OpenAI-compatible endpoint. Ollama ignores the key, but the OpenAI
# client refuses to start without one
BASE_URL = os.getenv("BASE_URL") or "http://localhost:11434/v1"
API_KEY = os.getenv("API_KEY") or "ollama"

# Tries per model call, counting the first one, so 3 means up to 2 retries
LLM_MAX_ATTEMPTS = positive_number("LLM_MAX_ATTEMPTS", 3, int)

# Seconds to wait for each try before giving up on it. It must be longer than a
# normal reply, or every try times out: on qwen3.8:27b, writing code took 95
# seconds. It exists to stop a request that hangs, not one that's slow
LLM_TIMEOUT = positive_number("LLM_TIMEOUT", 180, float)
