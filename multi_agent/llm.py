"""
The model call shared by the manager and every worker. What makes each of them
different is only the prompt it sends.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


def ask(prompt, json_reply=False) -> str:
    """
    Sends one prompt to the model and returns its reply.

    With json_reply, the API is asked for JSON, so the model doesn't wrap it in
    a code block or add a sentence. The prompt must still describe the format.
    """
    options = {"response_format": {"type": "json_object"}} if json_reply else {}

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[{"role": "user", "content": prompt}],
        **options,
    )

    return response.choices[0].message.content or ""
