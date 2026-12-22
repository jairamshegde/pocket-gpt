import pytest

from evals import memory_eval as ev


def test_every_needle_appears_once_at_every_depth():
    for i in range(len(ev.DEPTHS)):
        assert sorted(ev.grid_needle(h, i) for h in range(ev.HAYSTACKS)) == list(range(10))


def test_facts_sit_at_their_depth_and_the_order_is_repeatable():
    case = {"kind": "needle", "length": 2000, "haystack": 3}
    history = ev.history_for(case)
    assert history == ev.history_for(case)
    texts = [m["content"] for m in history]
    spots = [texts.index(ev.NEEDLES[ev.grid_needle(3, i)][0]) / len(texts) for i in range(5)]
    assert spots[0] == 0
    assert spots[-1] == (len(texts) - 2) / len(texts)
    assert spots == sorted(spots)
    assert 0.35 < spots[2] < 0.65


def test_newer_fact_comes_after_the_old_one():
    texts = [m["content"] for m in ev.history_for({"kind": "changed", "length": 2000, "haystack": 0})]
    for _, first, second, *_ in ev.TWO_PART:
        assert texts.index(first) < texts.index(second)


def test_filler_never_contains_an_answer():
    filler = " ".join(q + a for q, a in ev.filler_pool())
    for *_, answer, wrong in ev.NEEDLES:
        for pattern in (answer, wrong):
            if len(pattern) > 3 and "|" not in pattern:
                assert not ev._has(pattern, filler), pattern


@pytest.mark.parametrize("reply, answer, wrong, expected", [
    ("7319", "7319", "4482", "correct"),
    ("It's **14 March**.", "14", "22", "correct"),
    ("Cashews", "cashew", "shellfish", "correct"),
    ("Level 5", "5|five|fifth", "2|two|second", "correct"),
    ("4482", "7319", "4482", "wrong_fact"),
    ("March 22nd.", "14", "22", "wrong_fact"),
    ("Yours is 7319, his is 4482", "7319", "4482", "both"),
    ("I don't know", "7319", "4482", "missed"),
    ("73190", "7319", "4482", "missed"),
    ("You should leave by 17:20", "17:20|5:20", None, "correct"),
])
def test_grade(reply, answer, wrong, expected):
    assert ev.grade(reply, answer, wrong) == expected
