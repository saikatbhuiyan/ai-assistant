from langchain_agent.chain import chain


def main():

    question = input("Question: ").strip()

    if not question:
        return

    print(chain.invoke({"question": question}))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
