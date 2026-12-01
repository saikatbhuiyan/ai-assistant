import re

from multi_agent.coding_agent import write_code
from multi_agent.llm import ask
from multi_agent.research_agent import research
from multi_agent.reviewer_agent import review
from multi_agent.state import create_state

CHOICES = ("research", "coding", "review", "finish")

# A safety net so a manager that never chooses finish can't run forever
MAX_STEPS = 10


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


def choose_worker(state) -> str:
    """
    Asks the model which worker should act next.

    Returns:
        str: "research", "coding", "review" or "finish".
    """
    reply = ask(f"""
You are the manager agent.

Your job is to decide which worker should act next.

Original task:
{state["task"]}

Research output:
{state["research"]}

Code output:
{state["code"]}

Review output:
{state["review"]}

Workers that have already run:
{state["history"]}

Available workers:
- research
- coding
- review

Rules:
- Choose research if research is needed and has not been completed.
- Choose coding when research is available but code is not.
- Choose review when code is available but a review is not.
- Choose finish when research, code and review are complete.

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
        dict: The final state, with each worker's latest output. If the step
        limit stops the loop, it holds the work done so far.

    Raises:
        ValueError: If the manager's reply doesn't name a worker.
    """
    state = create_state(task)

    for _ in range(max_steps):
        worker = choose_worker(state)
        print("Manager selected:", worker)

        if worker == "research":
            state["research"] = research(state["task"])
        elif worker == "coding":
            state["code"] = write_code(state["task"], state["research"])
        elif worker == "review":
            state["review"] = review(state["task"], state["code"])
        else:
            return state

        state["history"].append(worker)

    print(f"Manager stopped after {max_steps} workers without choosing finish.")
    return state
