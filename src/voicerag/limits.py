"""Per-session request limits, so one visitor can't easily use up the shared free quota."""

from __future__ import annotations

import time
from collections import deque


class RateLimit:
    """At most `limit` events in any `window_s` seconds."""

    def __init__(self, limit: int, window_s: float = 3600, clock=time.monotonic) -> None:
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._events: deque[float] = deque()

    def allow(self) -> bool:
        """Record an event and return True, or return False if the limit is reached."""
        now = self._clock()
        while self._events and now - self._events[0] >= self.window_s:
            self._events.popleft()
        if len(self._events) >= self.limit:
            return False
        self._events.append(now)
        return True
