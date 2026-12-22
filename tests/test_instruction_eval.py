import pytest

from evals import instruction_eval as ev

ALL = list(ev.RULES)


@pytest.mark.parametrize("reply, broken", [
    ("Answer: It is written in the language. Ref: PG-7", []),
    ("Answer: Python. Ref: PG-7", ["banned_word"]),
    ("It is the language.", ["opening", "closing"]),
    ("Answer: tips:\n- sleep\n- rest\nRef: PG-7", ["no_lists"]),
    ("Answer: use `open`. Ref: PG-7", ["plain_text"]),
    ("Answer: " + "word " * 40 + "Ref: PG-7", ["short"]),
    ("", ALL),
])
def test_broken_rules(reply, broken):
    assert ev.broken_rules(reply, ALL) == broken


@pytest.mark.parametrize("length", ev.LENGTHS)
def test_both_history_styles_have_the_same_size(length):
    sizes = {}
    for style in ("follows", "breaks"):
        history = ev.history_for({"length": length, "style": style, "chat": 0})
        assert [m["role"] for m in history[:2]] == ["user", "assistant"]
        assert history[-1]["role"] == "assistant"
        sizes[style] = sum(len(m["content"]) for m in history)
    assert sizes["follows"] == pytest.approx(sizes["breaks"], rel=0.15)


def test_history_styles_follow_and_break_the_rules():
    for style in ("follows", "breaks"):
        history = ev.history_for({"length": 2000, "style": style, "chat": 0})
        replies = [m["content"] for m in history if m["role"] == "assistant"]
        broken = [ev.broken_rules(r, ALL) for r in replies]
        assert all(broken) if style == "breaks" else not any(broken)
