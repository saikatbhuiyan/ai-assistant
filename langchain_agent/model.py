"""The chat model every chain in this package uses, from the same .env as the rest."""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from multi_agent.config import LLM_MAX_ATTEMPTS, LLM_TIMEOUT

load_dotenv()

MODEL = os.getenv("MODEL")

if not MODEL:
    raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

# ChatOpenAI talks to any OpenAI-compatible server, so with BASE_URL this is
# Ollama, as everywhere else in the project. LangChain's own Ollama package,
# langchain-ollama, would ignore BASE_URL and always use localhost:11434
#
# LangChain leaves the timeout unset, which the OpenAI client takes as "wait
# forever", so a server that stops answering would hang the program. The
# client retries a failed request itself, so LLM_MAX_ATTEMPTS tries means
# one fewer retry
model = ChatOpenAI(
    model=MODEL,
    base_url=os.getenv("BASE_URL") or "http://localhost:11434/v1",
    api_key=os.getenv("API_KEY") or "ollama",
    timeout=LLM_TIMEOUT,
    max_retries=LLM_MAX_ATTEMPTS - 1,
)
