import os

from dotenv import load_dotenv

from research_agent.agent import research_agent
from research_agent.report import generate_report

load_dotenv()


def print_event(event):
    """Shows what the agent is doing while it works."""

    if event["type"] == "plan":
        print("Research plan:\n" + event["plan"] + "\n")
    elif event["type"] == "step":
        print(f"Agent step {event['step']}")
    elif event["type"] == "tool":
        print(f"Calling tool: {event['name']} {event['arguments']}")


def show(title, text):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    print(text)


def main():

    if not os.getenv("MODEL"):
        raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

    request = input("Research request: ").strip()

    if not request:
        return

    result = research_agent(request, on_event=print_event)
    show("Agent's answer", result.answer)

    verified = result.verified_notes
    print(f"\nFindings: {len(result.notes)} stored, {len(verified)} verified")
    for note in result.notes:
        mark = "verified" if note["verified"] else "not verified"
        print(f"- [{mark}] {note['finding']}\n  {note['explanation']}")

    show("Research report", generate_report(request, verified))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
