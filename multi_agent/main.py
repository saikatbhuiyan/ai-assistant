from multi_agent.config import MODEL
from multi_agent.llm import LLMError
from multi_agent.logger import setup_logging
from multi_agent.agent.manager import run_manager
from multi_agent.agent.state import latest_code_reviewed
from multi_agent.validation import validate_task


def verdict(state) -> str:
    """Says whether the final code was approved."""

    if not state["code"]:
        return "No code was written."

    if not latest_code_reviewed(state):
        return "Not approved: the final code was never reviewed."

    if state["review"]["status"] == "approved":
        return "Approved by the reviewer."

    return "Not approved: the reviewer still wants changes."


def format_review(state) -> str:
    """The last review as text, noting if the code has changed since."""

    if not state["review"]:
        return ""

    text = (
        f"Status: {state['review']['status']}\n"
        f"Feedback: {state['review']['feedback']}"
    )

    if state["code"] and not latest_code_reviewed(state):
        text = "This review is not of the final code.\n" + text

    return text


def main():

    if not MODEL:
        raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

    setup_logging()

    print("=" * 50)
    print("    Intelligent Multi-Agent System")
    print("=" * 50)

    try:
        task = validate_task(input("\nEnter your task: "))
    except ValueError as error:
        raise SystemExit(f"Invalid task: {error}")

    try:
        state = run_manager(task)
    except LLMError as error:
        raise SystemExit(f"The agents could not get a reply from the model. {error}")

    for title, text in [
        ("Research", state["research"]),
        ("Code", state["code"]),
        ("Review", format_review(state)),
    ]:
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)
        # The manager decides what runs, so a worker may never have been chosen
        print(text or "(this worker didn't run)")

    print("\n" + "=" * 50)
    print(verdict(state))
    print(f"Revisions: {state['revision_count']}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
