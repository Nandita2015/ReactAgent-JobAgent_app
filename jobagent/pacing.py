"""Keeps the agent under Groq's free-tier tokens-per-minute limit by waiting between model calls when needed."""
import os
import time
from collections import deque


class TokenPacer:
    """Remembers how many tokens were used in the last 60 seconds and says how long to wait before the next model call."""

    def __init__(self, tokens_per_minute=8000, headroom=0.85, clock=time.monotonic, sleep=time.sleep):
        self.limit = tokens_per_minute * headroom      # headroom: token estimates for the next call are not exact
        self.clock, self.sleep = clock, sleep
        self.log = deque()                             # (time, tokens), oldest first
        self.first_call_estimate = 2000

    def _prune(self, now):
        while self.log and now - self.log[0][0] >= 60:
            self.log.popleft()

    def used(self):
        self._prune(self.clock())
        return sum(k for _, k in self.log)

    def seconds_to_wait(self, estimate):
        now = self.clock()
        self._prune(now)
        used = sum(k for _, k in self.log)
        if used + estimate <= self.limit:
            return 0.0
        need, freed = used + estimate - self.limit, 0
        for t, k in self.log:                          # wait until enough of the oldest usage leaves the 60 s window
            freed += k
            if freed >= need:
                return max(0.0, t + 60 - now)
        return max(0.0, self.log[-1][0] + 60 - now) if self.log else 0.0

    def wait(self, estimate, on_wait=None):
        s = self.seconds_to_wait(estimate)
        if s > 0:
            if on_wait:
                on_wait(s)
            self.sleep(s)
        return s

    def record(self, tokens):
        if tokens:
            self.log.append((self.clock(), int(tokens)))


PACER = TokenPacer(tokens_per_minute=int(os.environ.get("GROQ_TPM", "8000")))
