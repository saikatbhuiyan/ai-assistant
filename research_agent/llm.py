"""The model call the agent, planner, verifier and report writer share."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL") or "http://localhost:11434/v1",
    api_key=os.getenv("API_KEY") or "ollama",
)


def ask(messages, **options):
    """One request to the model. Returns its message."""

    response = client.chat.completions.create(
        model=os.getenv("MODEL") or "", messages=messages, **options
    )

    return response.choices[0].message
