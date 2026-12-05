"""The model every agent in the crew uses, from the same .env as the rest."""

import os

from crewai import LLM
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("MODEL")

if not MODEL:
    raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

# "openai/" makes CrewAI use its OpenAI client with BASE_URL, so this works
# with Ollama, or any OpenAI-compatible server, like the rest of the project
BASE_URL = os.getenv("BASE_URL") or "http://localhost:11434/v1"
API_KEY = os.getenv("API_KEY") or "ollama"

# Qwen3 models think before they answer, and Ollama returns the thinking
# separately. With tools to choose from, qwen3:1.7b often stopped after
# thinking, with no answer or tool call, and CrewAI ends the run when a reply
# is empty: 6 times in 10 on the manager's first request. "none" turns
# thinking off: 0 in 10. Set REASONING_EFFORT to another level, or to nothing
# to leave it out for a model that doesn't accept it
REASONING = {}
if effort := os.getenv("REASONING_EFFORT", "none"):
    REASONING["reasoning_effort"] = effort

llm = LLM(model=f"openai/{MODEL}", base_url=BASE_URL, api_key=API_KEY, **REASONING)

# The manager can use a different model, such as a stronger one, because it
# decides who does each task. The same one unless MANAGER_MODEL is set
manager_llm = LLM(
    model=f"openai/{os.getenv('MANAGER_MODEL') or MODEL}",
    base_url=BASE_URL,
    api_key=API_KEY,
    **REASONING,
)
