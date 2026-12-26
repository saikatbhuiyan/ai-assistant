"""
Checks that the agent does the right thing, not only that it answers. Run it
after every change of model, prompt, or tools.
"""

import argparse
import asyncio
import time

from agent_api.agent import running_agent
from agent_api.config import CHAT_TIMEOUT
from agent_api.readiness import find_problems
from evaluation.cases import CASES
from evaluation.checks import find_tool_problems
from evaluation.judge import judge
from langchain_agent.agent import ask_agent
from langchain_agent.model import MODEL
from multi_agent.llm import LLMError

# Share of runs that must pass. Below it, the command fails, so a script can
# stop a release
REQUIRED_SCORE = 0.95


async def run_case(agent, case) -> list[str]:
    """Asks the agent the case's question and returns what was wrong."""

    # The API's limit: an answer that comes later is one no client would get
    try:
        async with asyncio.timeout(CHAT_TIMEOUT):
            messages = await ask_agent(agent, case.question)
    except TimeoutError:
        return [f"no answer after {CHAT_TIMEOUT:g} seconds"]

    problems = find_tool_problems(messages, case.tools)
    answer = messages[-1].text

    if not answer.strip():
        problems.append("the answer is empty")
    elif case.reference:
        verdict = await asyncio.to_thread(judge, case.question, answer, case.reference)
        problems += [verdict] if verdict else []

    return problems


async def evaluate(runs) -> float:
    """Runs every case that many times, prints each result, and returns the score."""

    passed = 0

    async with running_agent() as (agent, clients):

        # Without this, a stopped Ollama would look like an agent that fails
        if problems := await find_problems(clients):
            raise SystemExit("The agent can't be evaluated. " + " ".join(problems))

        print(f"Model: {MODEL}\n")

        for case in CASES:
            for _ in range(runs):
                start = time.perf_counter()
                problems = await run_case(agent, case)
                seconds = time.perf_counter() - start

                passed += not problems
                print(f"{'FAIL' if problems else 'PASS'} {seconds:5.1f}s  {case.question}")

                for problem in problems:
                    print(f"             {problem}")

    total = len(CASES) * runs
    score = passed / total
    print(f"\n{passed} of {total} passed ({score:.0%}). Required: {REQUIRED_SCORE:.0%}")

    return score


def positive(text) -> int:

    if (number := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return number


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=positive,
        default=1,
        help="times to ask each question; a model can be right once by chance",
    )
    args = parser.parse_args()

    try:
        score = asyncio.run(evaluate(args.runs))
    except LLMError as error:
        raise SystemExit(f"The judge could not get a reply from the model. {error}")

    if score < REQUIRED_SCORE:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
