"""
The model call shared by the manager and every worker. What makes each of them
different is only the prompt it sends.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


def ask(prompt) -> str:
    """Sends one prompt to the model and returns its reply."""

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content or ""
