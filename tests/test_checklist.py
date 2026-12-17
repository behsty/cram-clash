"""Tests for the topic checklist: checking the AI's reply, retrying, and saving/reloading.

The AI is always a fake function, so no real API calls are made.
"""

import json

import pytest

from src.checklist import ChecklistError, Topic, build_checklist, load_or_build_checklist, parse_checklist
from src.lecture_loader import Lecture

LECTURE = Lecture("Week 2", [f"Page {n} about probability ideas." for n in range(1, 13)])

GOOD = {"topics": [
    {"name": "Bayes' Rule", "pages": [5, 7], "key_terms": ["prior", "posterior"]},
    {"name": "Conditional probability", "pages": [2, 4], "key_terms": ["given", "joint probability"]},
    {"name": "Independence", "pages": [8, 9], "key_terms": ["independent events", "product rule"]},
    {"name": "Random variables", "pages": [10, 12], "key_terms": ["PMF", "expected value"]},
]}


def reply(data=None):
    return json.dumps(GOOD if data is None else data)


def with_first(**edits):
    """A copy of the good checklist with the first topic changed."""
    data = json.loads(reply())
    data["topics"][0].update(edits)
    return data


class FakeAI:
    """Returns the given replies in order and counts the calls."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, system, user, **kwargs):
        self.calls += 1
        return self.replies.pop(0)


def test_good_checklist_accepted_in_lecture_order():
    topics = parse_checklist(reply(), LECTURE.page_count)
    assert [t.name for t in topics] == ["Conditional probability", "Bayes' Rule", "Independence", "Random variables"]
    assert topics[0] == Topic("Conditional probability", 2, 4, ("given", "joint probability"))


@pytest.mark.parametrize("data, message", [
    ({"topics": GOOD["topics"][:3]}, "4 to 12 topics"),
    (with_first(pages=[7, 5]), "pages"),
    (with_first(pages=[5, 99]), "pages"),
    (with_first(pages=[5]), "pages"),
    (with_first(pages=[True, 7]), "pages"),
    (with_first(name="independence"), "more than once"),
    (with_first(name=""), "name"),
    (with_first(key_terms=["prior"]), "at least 2 key terms"),
    (with_first(key_terms="prior"), "key_terms"),
])
def test_rule_breaking_checklists_rejected(data, message):
    with pytest.raises(ChecklistError, match=message):
        parse_checklist(reply(data), LECTURE.page_count)


def test_extra_key_terms_are_trimmed_to_six():
    topics = parse_checklist(reply(with_first(key_terms=[f"term {n}" for n in range(9)])), LECTURE.page_count)
    assert len(next(t for t in topics if t.name == "Bayes' Rule").key_terms) == 6


def test_pages_label():
    assert Topic("A", 3, 9).pages_label == "p. 3-9"
    assert Topic("A", 4, 4).pages_label == "p. 4"


def test_retry_with_reason_then_success():
    ai = FakeAI(reply(with_first(pages=[7, 5])), reply())
    assert len(build_checklist(LECTURE, ai).topics) == 4 and ai.calls == 2


def test_gives_up_after_two_bad_replies():
    with pytest.raises(ChecklistError, match="could not make a valid topic checklist"):
        build_checklist(LECTURE, FakeAI("no json", "still no json"))


def test_saved_checklist_is_reused_without_ai(tmp_path):
    first_ai = FakeAI(reply())
    load_or_build_checklist(LECTURE, first_ai, folder=tmp_path)
    assert first_ai.calls == 1 and len(list(tmp_path.glob("*.json"))) == 1

    no_ai = FakeAI()                                # would fail if it were called
    again = load_or_build_checklist(LECTURE, no_ai, folder=tmp_path)
    assert no_ai.calls == 0 and len(again.topics) == 4


def test_renamed_file_reuses_checklist_but_edited_lecture_does_not(tmp_path):
    load_or_build_checklist(LECTURE, FakeAI(reply()), folder=tmp_path)
    renamed = Lecture("Another name", list(LECTURE.pages))
    assert load_or_build_checklist(renamed, FakeAI(), folder=tmp_path).topics

    edited = Lecture("Week 2", LECTURE.pages[:-1] + ["A new last page."])
    ai = FakeAI(reply())
    load_or_build_checklist(edited, ai, folder=tmp_path)
    assert ai.calls == 1


def test_damaged_saved_file_is_rebuilt(tmp_path):
    load_or_build_checklist(LECTURE, FakeAI(reply()), folder=tmp_path)
    saved = next(tmp_path.glob("*.json"))
    saved.write_text("{ broken", encoding="utf-8")
    ai = FakeAI(reply())
    assert len(load_or_build_checklist(LECTURE, ai, folder=tmp_path).topics) == 4
    assert ai.calls == 1
