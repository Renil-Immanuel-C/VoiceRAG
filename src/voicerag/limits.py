"""Limits that protect the free quotas the app runs on. They are soft: see docs/SECURITY.md.

RateLimit and DailyAllowance are per visitor; AppBudget counts the requests of every visitor together.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone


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


class DailyAllowance:
    """Questions one visitor may ask per UTC day. Knows nothing about other visitors or the providers' quotas."""

    WARN_AT = 0.8  # share used

    def __init__(self, limit: int, clock=lambda: datetime.now(timezone.utc)) -> None:
        self.limit, self._clock = limit, clock
        self._day, self._used = self.day, 0

    @property
    def day(self) -> str:
        return self._clock().date().isoformat()

    @property
    def used(self) -> int:
        if self._day != self.day:  # midnight UTC has passed
            self._day, self._used = self.day, 0
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def low(self) -> bool:
        return self.used >= self.WARN_AT * self.limit

    def spend(self) -> bool:
        """Count one question and return True, or return False if none are left."""
        if not self.remaining:
            return False
        self._used += 1
        return True

    def refund(self) -> None:
        """Give back a question that a service failure left unanswered."""
        self._used = max(0, self.used - 1)

    def merge(self, record: object) -> None:
        """Take over the count the visitor's browser kept, for example after a reload.

        The record is untrusted, so it can only raise the count. One from another day is ignored.
        """
        if not isinstance(record, dict) or record.get("day") != self.day:
            return
        used = record.get("used")
        if isinstance(used, (int, float)) and used == used:  # not NaN
            self._used = max(self.used, int(min(used, self.limit)))

    def resets_in(self) -> str:
        return resets_in(self._clock())


APP_LIMIT_MESSAGE = (
    "VoiceRAG has reached its usage limit for today, which protects the free services it runs on. "
    "Please try again after midnight UTC."
)


class AppBudget:
    """Requests to the AI provider that the whole app may make per UTC day, for all visitors together.

    Kept in this process's memory only: it starts again from zero when the server restarts, and two servers would each
    count their own. It stops this app from using up the owner's free quota; it is not a security control.
    A limit of 0 means no limit.
    """

    def __init__(self, limit: int, clock=lambda: datetime.now(timezone.utc)) -> None:
        self.limit, self._clock = limit, clock
        self._lock = threading.Lock()  # visitors' sessions run in different threads
        self._day, self._used = self._today(), 0

    def _today(self) -> str:
        return self._clock().date().isoformat()

    def _roll(self) -> None:
        if self._day != self._today():
            self._day, self._used = self._today(), 0

    @property
    def exhausted(self) -> bool:
        with self._lock:
            self._roll()
            return bool(self.limit) and self._used >= self.limit

    def take(self) -> bool:
        """Count one request and return True, or return False if today's requests are used up."""
        with self._lock:
            self._roll()
            if self.limit and self._used >= self.limit:
                return False
            self._used += 1
            return True

    def resets_in(self) -> str:
        return resets_in(self._clock())


def resets_in(now: datetime) -> str:
    """How long until midnight UTC, in words."""
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    minutes = int((midnight - now).total_seconds() // 60) + 1
    if minutes < 60:
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    hours = round(minutes / 60)
    return f"about {hours} hour{'' if hours == 1 else 's'}"
