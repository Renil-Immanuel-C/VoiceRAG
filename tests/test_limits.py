from voicerag.conversation import answered_turns
from voicerag.limits import RateLimit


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
