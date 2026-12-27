"""Settings for the API, read once from .env or the environment."""

from multi_agent.config import positive_number

# Seconds a client waits for an answer, including every model call and tool.
# Without a limit, a request that hangs would keep its connection forever
CHAT_TIMEOUT = positive_number("CHAT_TIMEOUT", 180, float)

# Seconds one research may take, with its report. It needs many model calls:
# with qwen3.8:27b, one took more than 17 minutes
RESEARCH_TIMEOUT = positive_number("RESEARCH_TIMEOUT", 3600, float)

# How many researches may run at once, for all clients together. They share one
# model, so each makes the others slower
MAX_RESEARCH_RUNS = positive_number("MAX_RESEARCH_RUNS", 2, int)

# Questions and researches one client may start per minute. The model answers one
# at a time, so a single client could otherwise keep it busy for everyone
RATE_LIMIT_PER_MINUTE = positive_number("RATE_LIMIT_PER_MINUTE", 10, int)
