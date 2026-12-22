import json

import pytest

from evals import title_eval as ev


@pytest.mark.parametrize("title, problems", [
    ("Reversing Python Lists", []),
    ("Chickpea Spinach Rice Recipe Ideas", []),
    ("Greeting", ["length"]),
    ("How to Reverse a Python List Safely", []),
    ("A Very Long Title About Reversing Python Lists", ["length"]),
    ("New Chat", []),
    ('"Reversing Python Lists"', ["quotes_or_markdown"]),
    ("**Reversing Python Lists**", ["quotes_or_markdown"]),
    ("Title: Reversing Python Lists", ["prefix"]),
    ("Reversing Python Lists.", ["full_stop"]),
    ("Reversing Python\nLists", ["line_break"]),
])
def test_format_problems(title, problems):
    assert ev.format_problems(title) == problems


def test_parse_verdict_accepts_a_code_fence():
    text = '```json\n{"reason": "Names the topic", "good": true}\n```'
    assert ev.parse_verdict(text) == {"good": True, "reason": "Names the topic"}


def test_parse_verdict_rejects_a_missing_verdict():
    with pytest.raises(ValueError, match="no verdict"):
        ev.parse_verdict('{"reason": "Not sure"}')


def test_cases_are_complete():
    cases = [json.loads(line) for line in ev.CASES.read_text().splitlines()]
    assert len(cases) == 30
    assert all(c["user"] and c["assistant"] and c["kind"] for c in cases)
