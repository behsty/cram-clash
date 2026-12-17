"""Tests for the web page's logic (src/ui.py), without a browser.

A fake AI answers the checklist and board prompts, and all data goes into temporary folders.
"""

import json

import pytest

from src import ui
from src.prompts import BOARD_SYSTEM_PROMPT, CHECKLIST_SYSTEM_PROMPT

CHECKLIST = {"topics": [
    {"name": "Enzyme factors", "pages": [1, 3], "key_terms": ["pH", "temperature"]},
    {"name": "Inhibition", "pages": [4, 4], "key_terms": ["competitive", "non-competitive"]},
    {"name": "Kinetics", "pages": [5, 5], "key_terms": ["Vmax", "Km"]},
    {"name": "Uses of enzymes", "pages": [6, 6], "key_terms": ["detergents", "food"]},
]}


def board_json(question="Name factors that affect enzyme activity"):
    return json.dumps({
        "topic": "Enzymes", "question": question,
        "answers": [
            {"text": "Temperature", "points": 40, "aliases": ["temp"], "page": 1,
             "explanation": "Heat changes the rate.", "clue": "How hot or cold it is."},
            {"text": "pH", "points": 30, "aliases": ["acidity"], "page": 2,
             "explanation": "Each enzyme has an ideal pH.", "clue": "How acidic the solution is."},
            {"text": "Substrate concentration", "points": 20, "aliases": ["amount of substrate"], "page": 2,
             "explanation": "More substrate, faster.", "clue": "How much of the reactant there is."},
            {"text": "Inhibitors", "points": 10, "aliases": ["blockers"], "page": 3,
             "explanation": "They slow enzymes down.", "clue": "Molecules that get in the way."},
        ],
        "distractors": ["Active site", "Product", "Activation energy"]})


class FakeAI:
    """Answers checklist and board prompts; rejects every unclear guess. Remembers the prompts."""

    def __init__(self, question="Name factors that affect enzyme activity"):
        self.question, self.prompts = question, []

    def __call__(self, system, user, **kwargs):
        self.prompts.append(user)
        if system == CHECKLIST_SYSTEM_PROMPT:
            return json.dumps(CHECKLIST)
        if system == BOARD_SYSTEM_PROMPT:
            return board_json(self.question)
        return '{"match": null, "reason": "no"}'


@pytest.fixture
def services(tmp_path):
    return ui.Services(ask=FakeAI(), db_path=tmp_path / "test.db",
                       checklist_dir=tmp_path / "checklists", lectures_dir=tmp_path / "lectures")


@pytest.fixture
def lecture_file(tmp_path):
    pages = [f"Page {n}: enzymes are proteins that speed up reactions in living things." for n in range(1, 7)]
    path = tmp_path / "Enzymes_Week_3.txt"
    path.write_text("\f".join(pages), encoding="utf-8")
    return path


def loaded(services, lecture_file):
    return ui.upload_lecture(ui.Session(), str(lecture_file), services)


def lose(session, services):
    for word in ("zebra", "mountain", "violin"):
        ui.submit_guess(session, word, services)
    return session


# ----- lectures ---------------------------------------------------------------------

def test_upload_builds_checklist_and_saves_a_copy(services, lecture_file):
    session = loaded(services, lecture_file)
    assert not session.is_error and ui.topic_names(session)[0] == "Enzyme factors"
    assert ui.saved_lectures(services)[0][0] == "Enzymes Week 3"
    assert "Enzyme factors" in ui.render_progress(session, services)


def test_bad_uploads_give_a_message_not_a_crash(services, tmp_path):
    wrong_type = tmp_path / "notes.docx"
    wrong_type.write_text("hello")
    assert ui.upload_lecture(ui.Session(), str(wrong_type), services).is_error
    assert ui.upload_lecture(ui.Session(), None, services).is_error


def test_open_saved_lecture_only_accepts_listed_names(services, lecture_file):
    loaded(services, lecture_file)
    name = ui.saved_lectures(services)[0][1]
    assert not ui.open_saved_lecture(ui.Session(), name, services).is_error
    assert ui.open_saved_lecture(ui.Session(), "../../.env", services).is_error


def test_actions_without_a_lecture_or_game(services):
    assert ui.start_round(ui.Session(), "Enzyme factors", "open", services).is_error
    assert ui.submit_guess(ui.Session(), "pH", services).message == "Start a round first."


# ----- playing ----------------------------------------------------------------------

def test_open_round_flip_strike_and_save(services, lecture_file):
    session = ui.start_round(loaded(services, lecture_file), "Enzyme factors", "open", services)
    assert ui.is_playing(session) and "cc-hidden" in ui.render_board(session)

    ui.submit_guess(session, "temp", services)
    assert session.just_revealed == 0 and "cc-flip" in ui.render_board(session)
    assert "(matched by alias)" in session.message

    ui.submit_guess(session, "zebra", services)
    assert session.just_struck and "cc-bigx" in ui.render_board(session)
    ui.submit_guess(session, "zebra", services)                   # repeat: no new X
    assert not session.just_struck

    lose(session, services)
    assert not ui.is_playing(session) and session.recorded
    assert "mastery of Enzyme factors is now" in session.message
    assert "Review these" in ui.render_board(session) and "cc-missed" in ui.render_board(session)
    assert "Enzyme factors" in ui.render_progress(session, services) and "✗" in ui.render_progress(session, services)


def test_round_is_saved_only_once(services, lecture_file):
    import sqlite3
    session = lose(ui.start_round(loaded(services, lecture_file), "Enzyme factors", "open", services), services)
    ui.submit_guess(session, "pH", services)                       # after the round: ignored
    (count,) = sqlite3.connect(services.db_path).execute("SELECT COUNT(*) FROM rounds").fetchone()
    assert count == 1


def test_mcq_round(services, lecture_file):
    session = ui.start_round(loaded(services, lecture_file), "Enzyme factors", "mcq", services)
    assert sorted(ui.mcq_options(session)) == sorted(["Temperature", "pH", "Substrate concentration",
                                                      "Inhibitors", "Active site", "Product", "Activation energy"])
    ui.submit_pick(session, "pH", services)
    assert session.game.score == 30 and "pH" not in ui.mcq_options(session)
    assert ui.submit_pick(session, None, services).is_error


def test_clue_choices_and_cost(services, lecture_file):
    session = ui.start_round(loaded(services, lecture_file), "Enzyme factors", "open", services)
    assert ui.clue_tiles(session) == ["1", "2", "3", "4"]
    ui.ask_clue(session, "2", services)
    assert "How acidic the solution is." in session.message and ui.clue_tiles(session) == ["1", "3", "4"]
    ui.submit_guess(session, "pH", services)
    assert session.game.score == 15
    assert ui.ask_clue(session, "abc", services).is_error


# ----- Seasonal Quiz ----------------------------------------------------------------

def test_seasonal_needs_played_topics_first(services, lecture_file):
    session = ui.start_seasonal(loaded(services, lecture_file), "open", services)
    assert session.is_error and "Play a few topics first" in session.message


def test_seasonal_plays_weakest_topics_with_missed_answers(services, lecture_file):
    session = loaded(services, lecture_file)
    lose(ui.start_round(session, "Enzyme factors", "open", services), services)

    ui.start_seasonal(session, "mcq", services)
    assert session.game.board.topic == "Enzyme factors" and session.game.mode == "mcq"
    assert "missed these answers before" in services.ask.prompts[-1]
    assert "Seasonal Quiz: Enzyme factors" in session.message


# ----- safety -----------------------------------------------------------------------

def test_ai_and_player_text_is_escaped(tmp_path, lecture_file):
    evil = ui.Services(ask=FakeAI(question='Name <script>alert("x")</script> factors'),
                       db_path=tmp_path / "e.db", checklist_dir=tmp_path / "c", lectures_dir=tmp_path / "l")
    session = ui.start_round(ui.upload_lecture(ui.Session(), str(lecture_file), evil),
                             "Enzyme factors", "open", evil)
    board = ui.render_board(session)
    assert "<script>" not in board and "&lt;script&gt;" in board

    ui.submit_guess(session, "<img src=x onerror=alert(1)>", evil)
    assert "<img" not in ui.render_message(session)


def test_unexpected_bug_shows_exactly_what_failed(capsys):
    """A bug inside an action becomes a precise message, not a crash; the traceback goes to the terminal."""
    def submit_guess(session, text):
        raise KeyError("match")

    session = ui.run_safely(submit_guess, None, "pH")
    assert session.is_error
    assert "'submit guess'" in session.message and "KeyError" in session.message and "match" in session.message
    assert "Traceback" in capsys.readouterr().err
