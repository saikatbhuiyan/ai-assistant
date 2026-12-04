import json
import re

from multi_agent.llm import ask
from multi_agent.logger import logger

STATUSES = ("approved", "needs_revision")


def parse_review(reply) -> dict:
    """
    Turns the reviewer's reply into {"status": ..., "feedback": ...}.

    A reply without a clear status counts as "needs_revision", so code is never
    approved by accident. The whole reply is kept as the feedback.
    """
    try:
        result = json.loads(reply)
        # Also accept "Approved" and "needs revision"
        status = re.sub(r"[\s-]+", "_", result["status"].strip().lower())
    except (ValueError, TypeError, KeyError, AttributeError):
        status = None

    if status not in STATUSES:
        logger.warning("The review had no clear status, so it counts as needs_revision")
        return {"status": "needs_revision", "feedback": reply}

    feedback = result.get("feedback") or ""

    # A model may send a list of problems instead of one string
    if not isinstance(feedback, str):
        feedback = json.dumps(feedback)

    return {"status": status, "feedback": feedback}


def review(task, code) -> dict:
    """
    The reviewer worker: checks the code written for the task.

    Returns:
        dict: "status" is "approved" or "needs_revision", and "feedback" says why.
    """

    # The manager may ask for a review before any code is written, and a model
    # can "approve" an empty solution
    if not code.strip():
        return {"status": "needs_revision", "feedback": "There is no code to review."}

    # {{ and }} are literal braces in an f-string
    reply = ask(
        f"""
You are a reviewer agent.

Review the following Python solution.

Task:
{task}

Solution:
{code}

Check it for:
- Correctness
- Python syntax
- Logic
- Missing issues
- Possible improvements

Return only valid JSON.
Use exactly one of these two formats:
{{"status": "approved", "feedback": "The solution is correct."}}
{{"status": "needs_revision", "feedback": "Explain what needs to be changed."}}

Rules:
- Use "approved" only when the solution is acceptable.
- Use "needs_revision" when the solution requires a correction.
""",
        json_reply=True,
    )

    return parse_review(reply)
