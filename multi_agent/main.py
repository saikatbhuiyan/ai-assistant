import os

# Importing the manager also loads .env
from multi_agent.manager import run_manager
from multi_agent.state import latest_code_reviewed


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

    if not os.getenv("MODEL"):
        raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

    print("=" * 50)
    print("    Intelligent Multi-Agent System")
    print("=" * 50)

    task = input("\nEnter your task: ").strip()

    if not task:
        return

    state = run_manager(task)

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
