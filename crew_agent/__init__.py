"""
The Day 14 research, coding and review workflow, written with CrewAI.

CrewAI needs Python 3.10 to 3.13 and openai below 3, so it has its own virtual
environment, .venv-crew, and requirements-crew.txt. See the README.
"""

import os
from pathlib import Path

# CrewAI sends usage data to its servers by default, and on a first run it
# collects execution traces, which include prompts and replies. Off unless
# these are set otherwise in the environment. They must be set before crewai
# is imported, which is why they're here: every module in this package
# imports this file first
for name, value in [
    ("CREWAI_DISABLE_TELEMETRY", "true"),
    ("OTEL_SDK_DISABLED", "true"),
    ("CREWAI_TRACING_ENABLED", "false"),
    ("CREWAI_DISABLE_VERSION_CHECK", "true"),
]:
    os.environ.setdefault(name, value)

# Where CrewAI keeps its memory between runs. In the project, rather than a
# hidden system folder, so it's easy to find, or delete to start afresh
os.environ.setdefault(
    "CREWAI_STORAGE_DIR", str(Path(__file__).parent.parent / ".crew-memory")
)
