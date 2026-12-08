"""
The retriever: finds the chunks of the knowledge documents that mean the most
like a question. It doesn't answer anything; rag.py does that with what it finds.

    knowledge/*.txt -> load -> split into chunks -> embed -> vector store -> retriever

The lesson loads files with langchain-community's TextLoader and stores the
vectors in its FAISS store. langchain-community was archived in June 2026, so
it gets no more fixes. Loading a text file is only reading it, and
langchain-core's InMemoryVectorStore does the search. FAISS is for millions of
vectors, not a folder of notes.
"""

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

KNOWLEDGE_FOLDER = Path(__file__).parent.parent / "knowledge"

EMBEDDING_MODEL = "nomic-embed-text"

# Characters per chunk, and how many each chunk repeats from the one before,
# so a sentence cut at a boundary is still whole in one of them
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

# Chunks given to the model per question
RETRIEVED_CHUNKS = 2


def create_embeddings():
    """Embeddings from nomic-embed-text, through BASE_URL like the chat model."""

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=os.getenv("BASE_URL") or "http://localhost:11434/v1",
        api_key=os.getenv("API_KEY") or "ollama",
        # On by default: it splits text into OpenAI's tokens first, sending
        # token numbers, which Ollama doesn't accept, and downloads the token
        # list from the internet the first time
        check_embedding_ctx_length=False,
    )


def load_chunks(folder=KNOWLEDGE_FOLDER):
    """
    Reads every .txt file in the folder and splits them into chunks.

    Raises:
        FileNotFoundError: If the folder has no .txt files.
    """

    paths = sorted(Path(folder).glob("*.txt"))

    if not paths:
        raise FileNotFoundError(f"No .txt files in {folder}")

    documents = [
        Document(path.read_text(encoding="utf-8"), metadata={"source": str(path)})
        for path in paths
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_documents(documents)


def build_retriever(folder=KNOWLEDGE_FOLDER, embeddings=None):
    """Embeds the folder's chunks into a vector store and returns its retriever."""

    vector_store = InMemoryVectorStore.from_documents(
        load_chunks(folder), embeddings or create_embeddings()
    )

    return vector_store.as_retriever(search_kwargs={"k": RETRIEVED_CHUNKS})


def main():
    """Prints the chunks found for a question: the context, not an answer."""

    question = input("Question: ").strip()

    if not question:
        return

    for document in build_retriever().invoke(question):
        print(f"\n[{Path(document.metadata['source']).name}]\n{document.page_content}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
