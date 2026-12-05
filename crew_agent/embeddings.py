"""
Turns text into embeddings with Ollama, for the crew's memory.

CrewAI's own Ollama embedder needs chromadb, a large package, only to make
this one request. This uses the OpenAI client CrewAI already installs, with
the same BASE_URL and API_KEY as the agents, so it follows .env too.
"""

import os

import numpy as np
from crewai.rag.embeddings.providers.custom.embedding_callable import (
    CustomEmbeddingFunction,
)
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# The model embedding.py uses for the RAG assistant
EMBEDDING_MODEL = "nomic-embed-text"


class OllamaEmbeddings(CustomEmbeddingFunction):
    """Called by CrewAI with a list of texts. Returns one vector per text."""

    def __init__(self, model=EMBEDDING_MODEL):
        self.model = model
        self.client = OpenAI(
            base_url=os.getenv("BASE_URL") or "http://localhost:11434/v1",
            api_key=os.getenv("API_KEY") or "ollama",
        )

    def __call__(self, input):
        response = self.client.embeddings.create(model=self.model, input=list(input))

        return [np.array(item.embedding, dtype=np.float32) for item in response.data]


# The crew's embedder setting. CrewAI creates OllamaEmbeddings() from it. A
# Crew drops config keys CrewAI doesn't know, such as "model", so the model
# is set in the class instead
EMBEDDER = {
    "provider": "custom",
    "config": {"embedding_callable": OllamaEmbeddings},
}
