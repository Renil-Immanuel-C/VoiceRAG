from datetime import datetime, timedelta, timezone

import pytest

from voicerag.conversation import answered_turns
from voicerag.limits import AppBudget, DailyAllowance, RateLimit


def test_rate_limit_recovers_as_time_passes():
    now = [0.0]
    limit = RateLimit(2, window_s=60, clock=lambda: now[0])
    assert limit.allow() and limit.allow() and not limit.allow()
    now[0] = 59
    assert not limit.allow()
    now[0] = 60
    assert limit.allow() and limit.allow() and not limit.allow()


def test_only_answered_questions_become_history():
    def m(role, content):
        return {"role": role, "content": content, "answer": object()}

    messages = [m("user", "stopped"), m("user", "q1"), m("assistant", "a1"), m("user", "failed")]
    assert answered_turns(messages) == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    assert answered_turns([]) == []


class Clock:
    def __init__(self, *time):
        self.now = datetime(*time, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def test_daily_allowance_counts_warns_blocks_and_resets_at_midnight_utc():
    clock = Clock(2026, 12, 17, 23, 30)
    allowance = DailyAllowance(20, clock)
    for n in range(1, 21):
        assert allowance.spend() and allowance.remaining == 20 - n
        assert allowance.low == (n >= 16)  # 80%
    assert not allowance.spend() and allowance.used == 20
    assert allowance.resets_in() == "31 minutes"

    clock.now += timedelta(minutes=30)
    assert allowance.remaining == 20 and not allowance.low and allowance.spend()
    assert allowance.resets_in() == "about 24 hours"


def test_refund_never_goes_below_zero():
    allowance = DailyAllowance(2)
    allowance.refund()
    assert allowance.used == 0 and allowance.spend()
    allowance.refund()
    assert allowance.remaining == 2


@pytest.mark.parametrize("record, used", [
    ({"day": "2026-12-17", "used": 7}, 7),
    ({"day": "2026-12-17", "used": 7.9}, 7),
    ({"day": "2026-12-17", "used": 2}, 3),  # can only raise the count
    ({"day": "2026-12-17", "used": -50}, 3),
    ({"day": "2026-12-17", "used": 1e300}, 20),
    ({"day": "2026-12-17", "used": float("inf")}, 20),
    ({"day": "2026-12-17", "used": float("nan")}, 3),
    ({"day": "2026-12-17", "used": "19"}, 3),
    ({"day": "2026-12-16", "used": 19}, 3),  # yesterday
    ({"used": 19}, 3), ({}, 3), (None, 3), ("x", 3), ([1], 3),
])
def test_count_from_the_browser_is_untrusted(record, used):
    allowance = DailyAllowance(20, Clock(2026, 12, 17, 12))
    for _ in range(3):
        allowance.spend()
    allowance.merge(record)
    assert allowance.used == used


def test_app_budget_is_shared_stops_at_the_limit_and_resets_at_midnight_utc():
    now = [datetime(2026, 5, 1, 23, 59, tzinfo=timezone.utc)]
    budget = AppBudget(3, clock=lambda: now[0])
    assert [budget.take() for _ in range(4)] == [True, True, True, False]
    assert budget.exhausted and budget.resets_in() == "2 minutes"
    now[0] += timedelta(minutes=2)
    assert not budget.exhausted and budget.take()


def test_app_budget_counts_every_thread_exactly_once():
    import threading

    budget = AppBudget(500)
    taken = []
    threads = [threading.Thread(target=lambda: taken.extend(budget.take() for _ in range(100))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert taken.count(True) == 500 and budget.exhausted


def test_app_budget_of_zero_means_no_limit():
    budget = AppBudget(0)
    assert all(budget.take() for _ in range(1000)) and not budget.exhausted
