"""Settings for the API, read once from .env or the environment."""

from multi_agent.config import positive_number

# Seconds a client waits for an answer, including every model call and tool.
# Without a limit, a request that hangs would keep its connection forever
CHAT_TIMEOUT = positive_number("CHAT_TIMEOUT", 180, float)

# Questions one client may ask per minute. The model answers one at a time, so
# a single client could otherwise keep it busy for everyone
RATE_LIMIT_PER_MINUTE = positive_number("RATE_LIMIT_PER_MINUTE", 10, int)
