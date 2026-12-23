"""
The model call shared by the manager and every worker. What makes each of them
different is only the prompt it sends.

Every model call goes through ask(), so retries, the timeout and logging are
handled here once, not in each agent.
"""

import time
from typing import Any

from openai import (
    APIConnectionError,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from multi_agent.config import API_KEY, BASE_URL, LLM_MAX_ATTEMPTS, LLM_TIMEOUT, MODEL
from multi_agent.logger import logger

# max_retries=0: the client would otherwise retry twice by itself, so each of
# our tries would really be up to three requests
client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    timeout=LLM_TIMEOUT,
    max_retries=0,
)

# Failures that may pass if we wait: the server can't be reached or didn't
# answer in time (APITimeoutError is an APIConnectionError), is too busy, or had
# an error of its own. Others, such as a model that isn't installed, would only
# fail again
TEMPORARY_ERRORS = (APIConnectionError, RateLimitError, InternalServerError)


class LLMError(RuntimeError):
    """The model couldn't give a reply."""


def ask(prompt, json_reply=False) -> str:
    """
    Sends one prompt to the model and returns its reply.

    With json_reply, the API is asked for JSON, so the model doesn't wrap it in
    a code block or add a sentence. The prompt must still describe the format.

    A temporary failure is tried again, up to LLM_MAX_ATTEMPTS tries in all.
    The wait before each retry doubles: 2 seconds, then 4, then 8.

    Raises:
        LLMError: If there's no reply after the last try, or the failure isn't
        one that trying again would fix.
    """
    options: dict[str, Any] = (
        {"response_format": {"type": "json_object"}} if json_reply else {}
    )

    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        logger.info(f"LLM request, attempt {attempt}/{LLM_MAX_ATTEMPTS}")
        start = time.perf_counter()

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                **options,
            )
        except TEMPORARY_ERRORS as error:
            logger.warning(f"LLM request failed: {error}")

            if attempt == LLM_MAX_ATTEMPTS:
                logger.error("No attempts left")
                tries = "1 attempt" if attempt == 1 else f"{attempt} attempts"
                raise LLMError(f"LLM request failed after {tries}: {error}") from error

            # Backing off gives a struggling server time to recover, instead of
            # hitting it again straight away
            wait = 2**attempt
            logger.info(f"Retrying in {wait} seconds")
            time.sleep(wait)
        except OpenAIError as error:
            logger.error(f"LLM request failed, and retrying won't help: {error}")
            raise LLMError(f"LLM request failed: {error}") from error
        else:
            logger.info(f"LLM reply in {time.perf_counter() - start:.1f}s")
            return response.choices[0].message.content or ""
