"""
Limits how often each client may ask.

It's a sliding window: what counts is the last 60 seconds, not the current
minute on the clock, which would allow a full set of requests just before the
minute changes and another just after.

The counts are in this process's memory. They're lost on a restart, and several
API processes would each count for themselves. Sharing them needs something
like Redis.
"""

import time
from collections import deque

WINDOW_SECONDS = 60


class RateLimiter:

    def __init__(self, limit, window=WINDOW_SECONDS, clock=time.monotonic):
        self.limit = limit
        self.window = window
        # monotonic, not time.time(), which jumps when the computer's clock is
        # corrected
        self.clock = clock
        self.requests = {}

    def seconds_to_wait(self, client) -> float:
        """
        Counts a request from this client and returns 0, or, if the client is
        at the limit, returns the seconds until its next request is allowed.
        A refused request isn't counted.
        """
        now = self.clock()
        self._forget_old(now)

        times = self.requests.setdefault(client, deque())

        if len(times) >= self.limit:
            return times[0] + self.window - now

        times.append(now)
        return 0

    def _forget_old(self, now):
        """Drops requests outside the window, and clients with none left."""

        for client, times in list(self.requests.items()):
            while times and now - times[0] >= self.window:
                times.popleft()

            # Otherwise every address that ever asked would stay in memory
            if not times:
                del self.requests[client]
