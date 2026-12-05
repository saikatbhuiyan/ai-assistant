from crew_agent.crew import crew, memory_crew


def show(title, result):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    print(result)


def main():

    # Returns the last task's result: the review
    show("Final result", crew.kickoff())

    # A separate crew, which can know the name only from memory
    show("Memory check", memory_crew.kickoff())


if __name__ == "__main__":
    main()
