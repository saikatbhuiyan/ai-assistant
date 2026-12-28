"""
Checks that the research agent finds the right facts, and measures what that
took. Run it before and after a change of model, prompt, or agent, and compare.
"""

import argparse
import asyncio
import textwrap
import time
from dataclasses import dataclass, field

from openai import APIConnectionError, APITimeoutError, OpenAIError

from agent_api.config import RESEARCH_TIMEOUT
from agent_api.readiness import check_model
from evaluation.judge import judge
from evaluation.main import REQUIRED_SCORE, positive
from evaluation.research.cases import CASES
from evaluation.research.checks import find_report_problems
from evaluation.research.web import SavedWeb
from langchain_agent.model import MODEL
from multi_agent.llm import LLMError
from research_agent.agent import research_agent
from research_agent.llm import Usage, measure_usage
from research_agent.report import generate_report


@dataclass
class Run:
    """One research: what was wrong with it, and what it took."""

    problems: list = field(default_factory=list)
    # What the user would read
    text: str = ""
    seconds: float = 0
    usage: Usage = field(default_factory=Usage)
    stored: int = 0
    verified: int = 0


def run_case(case, web) -> Run:
    """Researches the case's request in the saved web, and checks the report."""

    run = Run()
    start = time.perf_counter()

    def stop_when_too_late(event):
        # The API's limit: a report that comes later is one nobody would get
        if time.perf_counter() - start > RESEARCH_TIMEOUT:
            raise TimeoutError

    try:
        with measure_usage() as run.usage:
            result = research_agent(case.request, on_event=stop_when_too_late, web=web)
            run.stored, run.verified = len(result.notes), len(result.verified_notes)
            # As on the web page: without a verified finding, there's no report,
            # and the user gets the agent's answer
            run.text = (
                generate_report(case.request, result.verified_notes)
                if run.verified
                else result.answer
            )
    except (TimeoutError, APITimeoutError):
        run.problems.append("it took too long")
        return run
    except APIConnectionError:
        # The model server is gone. That isn't the agent's mistake
        raise
    except OpenAIError as error:
        # Such as a tool call that the server can't read
        run.problems.append(f"the model call failed: {error}")
        return run
    finally:
        run.seconds = time.perf_counter() - start

    if not run.text.strip():
        run.problems.append("the report is empty")
        return run

    if case.facts and not run.verified:
        run.problems.append("no finding was verified")

    run.problems += find_report_problems(run.text, case.facts, case.forbidden)

    if case.reference and (verdict := judge(case.request, run.text, case.reference)):
        run.problems.append(verdict)

    return run


def evaluate(numbers, runs) -> float:
    """
    Runs the cases with these numbers, prints each result, and returns the score.

    Args:
        numbers (list): Which of CASES, counting from 1.
        runs (int): How many times to run each.
    """

    # Without this, a stopped Ollama would look like an agent that fails
    if problem := asyncio.run(check_model()):
        raise SystemExit(f"The agent can't be evaluated. {problem}")

    print(f"Model: {MODEL}")

    web = SavedWeb()
    done = []

    for number in numbers:
        case = CASES[number - 1]
        print(f"\n{number}. {case.request}", flush=True)

        for _ in range(runs):
            run = run_case(case, web)
            done.append(run)
            print(
                f"  {'FAIL' if run.problems else 'PASS'} {run.seconds:6.1f}s"
                f"  {run.usage.calls} model calls"
                f"  {run.usage.tokens_read + run.usage.tokens_written:,} tokens"
                f"  {run.verified} of {run.stored} findings verified",
                flush=True,
            )
            for problem in run.problems:
                print(f"       {problem}", flush=True)
            # Repeating it to see the report would take minutes
            if run.problems and run.text:
                print(textwrap.indent(run.text.strip(), "       | "), flush=True)

    print_averages(done)

    passed = sum(not run.problems for run in done)
    score = passed / len(done)
    print(f"\n{passed} of {len(done)} passed ({score:.0%}). Required: {REQUIRED_SCORE:.0%}")

    return score


def print_averages(done):
    """The numbers to compare before and after a change."""

    def average(value):
        return sum(value(run) for run in done) / len(done)

    print(
        "\nAverage of each research\n"
        f"  Time               {average(lambda run: run.seconds):10,.1f} s\n"
        f"  Model calls        {average(lambda run: run.usage.calls):10,.1f}\n"
        f"  Tokens read        {average(lambda run: run.usage.tokens_read):10,.0f}\n"
        f"  Tokens written     {average(lambda run: run.usage.tokens_written):10,.0f}\n"
        f"  Findings stored    {average(lambda run: run.stored):10,.1f}\n"
        f"  Findings verified  {average(lambda run: run.verified):10,.1f}\n"
        f"Largest prompt       {max(run.usage.largest_prompt for run in done):10,} tokens"
    )


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=positive,
        default=1,
        help="times to research each request; a model can be right once by chance",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        choices=range(1, len(CASES) + 1),
        default=range(1, len(CASES) + 1),
        metavar="NUMBER",
        help="only these requests, by number, to try one again",
    )
    args = parser.parse_args()

    try:
        score = evaluate(args.only, args.runs)
    except APIConnectionError as error:
        raise SystemExit(f"The model server stopped answering. {error}")
    except LLMError as error:
        raise SystemExit(f"The judge could not get a reply from the model. {error}")

    if score < REQUIRED_SCORE:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
