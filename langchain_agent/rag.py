"""
RAG with LangChain: the retriever finds the context, the prompt puts it with
the question, and the model answers from it.

    question -> {"context": retriever -> joined chunks, "question": question}
             -> prompt -> model -> parser -> answer
"""

from functools import cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import ToolException, tool

from langchain_agent.model import model
from langchain_agent.retriever import build_retriever

NOT_FOUND = "I couldn't find that information in the knowledge base."

prompt = ChatPromptTemplate.from_template(
    "Answer the question using only the provided context.\n"
    f"If the answer is not in the context, say: '{NOT_FOUND}'\n\n"
    "Context:\n{context}\n\n"
    "Question:\n{question}"
)


def join_chunks(documents) -> str:
    """The retrieved chunks' text, separated by blank lines."""

    return "\n\n".join(document.page_content for document in documents)


def build_rag_chain(retriever):
    """
    A chain that takes a question and returns the answer.

    The dict runs both of its entries on the question: the retriever's chunks
    become the context, and RunnablePassthrough passes the question on as it is.
    """

    return (
        {"context": retriever | join_chunks, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )


def create_search_knowledge(build=build_retriever):
    """
    The retriever as a tool, so the agent decides when to search the notes.

    The retriever is built the first time the tool runs, so a request that
    doesn't need the notes doesn't need the embedding model either.
    """

    retriever = cache(build)

    @tool
    def search_knowledge(question: str) -> str:
        """Searches the user's notes and returns the passages most related to the question."""

        try:
            return join_chunks(retriever().invoke(question))
        except Exception as error:
            # Such as nomic-embed-text not being installed. Goes back to the
            # model as the tool's result, instead of ending the run
            raise ToolException(f"{type(error).__name__}: {error}") from error

    search_knowledge.handle_tool_error = True

    return search_knowledge


def main():

    question = input("Question: ").strip()

    if not question:
        return

    print(build_rag_chain(build_retriever()).invoke(question))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
