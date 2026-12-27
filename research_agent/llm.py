"""The model call the agent, planner, verifier and report writer share."""

import os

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


def ask(messages, **options):
    """One request to the model. Returns its message."""

    response = client.chat.completions.create(
        model=os.getenv("MODEL") or "", messages=messages, **options
    )

    return response.choices[0].message
