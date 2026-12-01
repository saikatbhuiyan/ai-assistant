import os

# Importing the manager also loads .env
from multi_agent.manager import run_manager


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

    for title, key in [("Research", "research"), ("Code", "code"), ("Review", "review")]:
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)
        # The manager decides what runs, so a worker may never have been chosen
        print(state[key] or "(this worker didn't run)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
