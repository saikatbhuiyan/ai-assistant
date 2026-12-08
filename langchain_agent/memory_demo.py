"""
A model call has no memory of the ones before it. The same two messages are
sent twice: first each on its own, then with the conversation so far, which is
what lets the model answer the second.
"""

from langchain_agent.model import model

INTRODUCTION = "My name is Nadia."
QUESTION = "What is my name?"


def without_history() -> str:
    """Sends each message on its own. Returns the reply to the question."""

    model.invoke(INTRODUCTION)

    # Only the question is sent, so the name is nowhere in it
    return model.invoke(QUESTION).content


def with_history() -> str:
    """Sends the question with the conversation before it. Returns the reply."""

    messages = [{"role": "user", "content": INTRODUCTION}]
    first = model.invoke(messages)

    messages.append({"role": "assistant", "content": first.content})
    messages.append({"role": "user", "content": QUESTION})

    return model.invoke(messages).content


def main():

    print(f"You: {INTRODUCTION}\nYou: {QUESTION}\n")
    print(f"Without history: {without_history()}\n")
    print(f"With history: {with_history()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
