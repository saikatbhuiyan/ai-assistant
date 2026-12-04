import re

from multi_agent.workers.coding_agent import write_code
from multi_agent.llm import ask
from multi_agent.logger import logger
from multi_agent.workers.research_agent import research
from multi_agent.workers.reviewer_agent import review
from multi_agent.agent.state import create_state, latest_code_reviewed

CHOICES = ("research", "coding", "review", "finish")

# How many times the code may be rewritten after the first version
MAX_REVISIONS = 3

# The revision limit doesn't stop a worker such as review from repeating, so
# this limits all workers. Research, code, review and 3 revisions need 9
MAX_STEPS = 15


def parse_choice(reply) -> str:
    """
    Gets the manager's choice out of the model's reply.

    The prompt asks for one word, but a model may reply with "Review.",
    "**coding**" or a short sentence.

    Raises:
        ValueError: If the reply doesn't clearly name one choice.
    """
    words = re.findall(r"[a-z]+", reply.lower())

    # "coding, now that research is done": the answer comes first
    if words and words[0] in CHOICES:
        return words[0]

    # "The next worker is review": accept it if only one choice is named
    named = set(words) & set(CHOICES)

    if len(named) == 1:
        return named.pop()

    # Guessing between several could run the wrong worker
    raise ValueError(f"Unknown worker: {reply!r}")


def build_manager_context(state) -> dict:
    """
    What the manager needs to choose the next worker: which outputs exist, not
    the outputs themselves.

    The research and code can be thousands of characters, and the manager is
    asked before every worker, so sending them would make each choice slower.
    It also keeps text written by the workers out of the manager's decision.
    """
    review = state["review"]

    return {
        "research_available": bool(state["research"]),
        "code_available": bool(state["code"]),
        "latest_code_reviewed": latest_code_reviewed(state),
        "review_status": review["status"] if review else "none",
        "history": state["history"],
        "revision_count": state["revision_count"],
    }


def choose_worker(state) -> str:
    """
    Asks the model which worker should act next.

    Returns:
        str: "research", "coding", "review" or "finish".
    """
    context = build_manager_context(state)

    reply = ask(f"""
You are the manager agent.

Your job is to decide which worker should act next.

Original task:
{state["task"]}

Research available: {"yes" if context["research_available"] else "no"}
Code available: {"yes" if context["code_available"] else "no"}
Latest code reviewed: {"yes" if context["latest_code_reviewed"] else "no"}
Review status: {context["review_status"]}
Workers that have already run: {context["history"]}
Revision count: {context["revision_count"]}
Maximum revisions: {MAX_REVISIONS}

Available workers:
- research
- coding
- review

Rules:
- Choose research if research is needed and has not been completed.
- Choose coding when research is available but code is not.
- Choose review when code is available and the latest code has not been reviewed.
  This includes new code written after a review asked for a revision.
- If the latest code has been reviewed and the review status is needs_revision,
  choose coding so the code can be revised.
- If the latest code has been reviewed and the review status is approved,
  choose finish.
- If the maximum revision count has been reached and the latest code has been
  reviewed, choose finish.

Return only one of these words: research, coding, review, finish
Do not return explanations, sentences, markdown, backticks, punctuation or
additional words.
For example: review
""")

    return parse_choice(reply)


def run_manager(task, max_steps=MAX_STEPS):
    """
    Runs whichever worker the manager chooses until it chooses finish.

    Returns:
        dict: The final state, with each worker's latest output. If a limit
        stops the loop, it holds the work done so far.

    Raises:
        ValueError: If the manager's reply doesn't name a worker.
    """
    state = create_state(task)

    for _ in range(max_steps):
        worker = choose_worker(state)
        logger.info(f"Manager selected: {worker}")

        if worker == "research":
            state["research"] = research(state["task"])
        elif worker == "coding":
            # Writing over existing code is a revision. The prompt asks the
            # manager to respect the limit, but only this check guarantees it
            if state["code"]:
                if state["revision_count"] >= MAX_REVISIONS:
                    logger.warning(f"Maximum revisions ({MAX_REVISIONS}) reached.")
                    return state
                state["revision_count"] += 1

            feedback = ""
            if state["review"]:
                feedback = state["review"].get("feedback", "")

            state["code"] = write_code(state["task"], state["research"], feedback)
        elif worker == "review":
            state["review"] = review(state["task"], state["code"])
            logger.info(f"Review status: {state['review']['status']}")
        else:
            return state

        state["history"].append(worker)

    logger.warning(
        f"Manager stopped after {max_steps} workers without choosing finish."
    )
    return state
