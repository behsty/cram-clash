"""Tests for checking the AI's board and for the retry when a board is rejected.

These tests use a FAKE AI (a plain Python function), so they never call the real API.
"""

import copy
import json

import pytest

from src.board import CLUE_MASK, BoardError, generate_board, mask_clue, normalise, parse_board
from src.lecture_loader import Lecture
from src.prompts import BOARD_SYSTEM_PROMPT

GOOD = {
    "topic": "Enzymes",
    "question": "Name factors that affect enzyme activity",
    "answers": [
        {"text": "pH", "points": 25, "aliases": ["acidity"], "page": 2, "explanation": "Each enzyme has an ideal pH.", "clue": "How acidic or basic the solution is."},
        {"text": "Temperature", "points": 35, "aliases": ["temp", "heat"], "page": 1, "explanation": "Heat changes the rate.", "clue": "How hot or cold the reaction is."},
        {"text": "Substrate concentration", "points": 20, "aliases": ["amount of substrate"], "page": 2, "explanation": "More substrate, faster, up to a limit.", "clue": "How much of the molecule the enzyme acts on is present."},
        {"text": "Inhibitors", "points": 20, "aliases": ["blockers"], "page": 3, "explanation": "Inhibitors slow enzymes down.", "clue": "Molecules that block the active site."},
    ],
    "distractors": ["Active site", "Activation energy", "Product"],
}


def reply(data=None, wrap=False):
    """Turn a board dict into an AI-style reply string, optionally wrapped in ```json fences."""
    text = json.dumps(GOOD if data is None else data)
    return f"Here is the board:\n```json\n{text}\n```" if wrap else text


def changed(**edits):
    """A copy of the good board with some fields of the first answer changed."""
    data = copy.deepcopy(GOOD)
    data["answers"][0].update(edits)
    return data


def test_good_board_accepted_and_sorted_by_points():
    """A valid board is accepted, with the highest-point answer first."""
    board = parse_board(reply(), page_count=3)
    assert [a.text for a in board.answers] == ["Temperature", "pH", "Substrate concentration", "Inhibitors"]
    assert sum(a.points for a in board.answers) == 100


def test_json_inside_code_fences_accepted():
    """The AI sometimes wraps JSON in ```json fences or adds a sentence; that is still fine."""
    assert parse_board(reply(wrap=True), page_count=3).topic == "Enzymes"


@pytest.mark.parametrize("data, message", [
    ({**GOOD, "answers": GOOD["answers"][:3]}, "4 to 6 answers"),
    (changed(points=30), "add up to 105"),
    (changed(points=25.5), "whole-number points"),
    (changed(points=True), "whole-number points"),
    (changed(page=9), "page 9"),
    (changed(text="temperature"), "more than once"),
    ({**GOOD, "question": ""}, "question"),
    (changed(aliases="temp"), "aliases"),
    ({**GOOD, "distractors": "Product"}, "distractors"),
    ({**GOOD, "distractors": ["Product", "Active site"]}, "at least 3 distractors"),
])
def test_rule_breaking_boards_rejected(data, message):
    """Each broken rule is rejected with a reason that can be sent back to the AI."""
    with pytest.raises(BoardError, match=message):
        parse_board(reply(data), page_count=3)


def test_non_json_reply_rejected():
    """A reply with no JSON at all is rejected."""
    with pytest.raises(BoardError, match="JSON"):
        parse_board("Sorry, I can't make a board.", page_count=3)


def test_alias_that_names_another_answer_is_dropped():
    """An alias equal to a different answer's text would make matching ambiguous, so it is removed."""
    board = parse_board(reply(changed(aliases=["acidity", "Temperature", "ACIDITY"])), page_count=3)
    ph = next(a for a in board.answers if a.text == "pH")
    assert ph.aliases == ("acidity",)


def test_normalise_ignores_case_spaces_and_punctuation():
    """'  Temp. ' and 'temp' are treated as the same text."""
    assert normalise("  Temp. ") == normalise("temp") == "temp"


LECTURE = Lecture("Enzymes", ["temperature page", "pH page", "inhibitor page"])


def test_generate_board_succeeds_first_time():
    """With a good AI reply, one call is made and the board is returned."""
    calls = []

    def fake_ask(system, user, **kwargs):
        calls.append(user)
        return reply()

    assert generate_board(LECTURE, ask=fake_ask).topic == "Enzymes"
    assert len(calls) == 1


def test_generate_board_retries_once_with_the_reason():
    """A bad first reply triggers one retry, and the retry prompt explains what was wrong."""
    replies = iter([reply(changed(points=30)), reply()])
    prompts = []

    def fake_ask(system, user, **kwargs):
        assert system == BOARD_SYSTEM_PROMPT
        prompts.append(user)
        return next(replies)

    board = generate_board(LECTURE, ask=fake_ask)
    assert board.topic == "Enzymes" and len(prompts) == 2
    assert "rejected because the points add up to 105" in prompts[1]


def test_generate_board_gives_up_after_two_bad_replies():
    """Two bad replies in a row end with a clear error instead of looping forever."""
    def fake_ask(system, user, **kwargs):
        return "not json"

    with pytest.raises(BoardError, match="could not make a valid board"):
        generate_board(LECTURE, ask=fake_ask)


def test_focus_topics_and_page_markers_reach_the_prompt():
    """Seasonal-mode topics and [Page N] markers are included in what the AI receives."""
    seen = {}

    def fake_ask(system, user, **kwargs):
        seen["prompt"] = user
        return reply()

    generate_board(LECTURE, focus_topics=["pH", "inhibitors"], ask=fake_ask)
    assert "pH; inhibitors" in seen["prompt"] and "[Page 3]" in seen["prompt"]


def test_clue_that_gives_away_the_answer_is_masked():
    """If the AI's clue names the answer or an alias, the code hides it."""
    board = parse_board(reply(changed(clue="The pH (or acidity) of the solution.")), page_count=3)
    ph = next(a for a in board.answers if a.text == "pH")
    assert ph.clue == f"The {CLUE_MASK} (or {CLUE_MASK}) of the solution."


def test_mask_clue_only_hides_whole_words():
    """'temp' inside 'contemplate' is not the answer, so it stays."""
    assert mask_clue("Contemplate the temp.", ["temp"]) == f"Contemplate the {CLUE_MASK}."


def test_distractor_that_secretly_matches_an_answer_is_dropped():
    """Wrong options must really be wrong: an answer, an alias or a typo of one is removed."""
    data = {**GOOD, "distractors": ["Temprature", "acidity", "PH", "Active site", "Product", "Cofactors"]}
    board = parse_board(reply(data), page_count=3)
    assert board.distractors == ["Active site", "Product", "Cofactors"]


def test_at_most_five_distractors_kept():
    data = {**GOOD, "distractors": ["Active site", "Product", "Cofactors", "Coenzymes", "Catalyst", "Lock and key"]}
    assert len(parse_board(reply(data), page_count=3).distractors) == 5


# ----- boards for one checklist topic --------------------------------------------

from src.checklist import Topic  # noqa: E402

SIX_PAGES = Lecture("Enzymes", ["temperature page", "pH page", "inhibitor page",
                                "substrate page", "unrelated page five", "far away page six"])


def test_topic_board_only_gets_its_pages_and_the_checklist_name():
    seen = {}

    def fake_ask(system, user, **kwargs):
        seen["prompt"] = user
        return reply()

    topic = Topic("Factors affecting enzymes", 2, 3, ("pH", "temperature"))
    board = generate_board(SIX_PAGES, ask=fake_ask, topic=topic)
    assert board.topic == "Factors affecting enzymes"          # not the AI's "Enzymes"
    for page in (1, 2, 3, 4):                                  # topic pages plus one either side
        assert f"[Page {page}]" in seen["prompt"]
    assert "[Page 5]" not in seen["prompt"] and "[Page 6]" not in seen["prompt"]
    assert "Key terms for this topic: pH; temperature" in seen["prompt"]


def test_topic_board_with_answers_from_other_pages_is_rejected():
    """Pages 5-6 (plus page 4) were sent, but the answers cite pages 1-3."""
    prompts = []

    def fake_ask(system, user, **kwargs):
        prompts.append(user)
        return reply()

    with pytest.raises(BoardError, match="only covers pages 4 to 6"):
        generate_board(SIX_PAGES, ask=fake_ask, topic=Topic("Later topic", 5, 6, ("a", "b")))
    assert len(prompts) == 2                                   # it did retry once


def test_previously_missed_answers_reach_the_topic_prompt():
    seen = {}

    def fake_ask(system, user, **kwargs):
        seen["prompt"] = user
        return reply()

    generate_board(SIX_PAGES, ask=fake_ask, topic=Topic("Factors", 1, 3, ("pH", "heat")), missed=["Inhibitors"])
    assert "missed these answers before" in seen["prompt"] and "Inhibitors" in seen["prompt"]


def test_missing_explanation_gets_a_page_fallback():
    """A forgotten explanation should not throw the board away; point the player to the page instead."""
    data = copy.deepcopy(GOOD)
    del data["answers"][0]["explanation"]
    board = parse_board(reply(data), page_count=3)
    ph = next(a for a in board.answers if a.text == "pH")
    assert ph.explanation == "Covered on page 2 of the lecture."


def test_missing_clue_is_allowed_and_long_text_is_shortened():
    board = parse_board(reply(changed(clue="", explanation="x" * 500)), page_count=3)
    ph = next(a for a in board.answers if a.text == "pH")
    assert ph.clue == "" and len(ph.explanation) == 300 and ph.explanation.endswith("…")


def test_rejected_attempts_are_printed_for_debugging(capsys):
    replies = iter([reply(changed(points=30)), reply()])
    generate_board(LECTURE, ask=lambda system, user, **kwargs: next(replies))
    assert "Board attempt 1 rejected: the points add up to 105" in capsys.readouterr().err
