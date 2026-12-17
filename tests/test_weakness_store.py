"""Tests for saving results and working out weak topics. Uses a temporary database, never the real one."""

import sqlite3

import pytest

from src.board import Answer, Board
from src.checklist import Topic
from src.game import Game
from src.weakness_store import WeaknessStore

TOPICS = [Topic("Bayes' Rule", 5, 7, ("prior", "posterior")),
          Topic("Independence", 8, 9, ("independent", "product rule")),
          Topic("Random variables", 10, 12, ("PMF", "expected value"))]
LECTURE = "lecture-abc"


def make_board(topic="Bayes' Rule"):
    return Board(topic, "Name the four terms in Bayes' Rule", [
        Answer("Prior", 30, 5, "Belief before evidence.", (), "What you believed before."),
        Answer("Likelihood", 30, 6, "Chance of evidence if A is true.", (), "How well A explains B."),
        Answer("Posterior", 25, 6, "Belief after evidence.", (), "Your updated belief."),
        Answer("Evidence", 15, 7, "Overall chance of B.", (), "The bottom of the fraction."),
    ], ["Variance", "Median", "Complement"])


def never_matches(system, user, **kwargs):
    return '{"match": null}'


def play(found=(), clued=(), mode="open", topic="Bayes' Rule"):
    """Play a round: find the answers in `found` (using a clue first for those in `clued`), then lose."""
    game = Game(make_board(topic), never_matches, mode=mode)
    for text in found:
        index = [a.text for a in game.board.answers].index(text)
        if text in clued:
            game.use_clue(index + 1)
        game.pick(text) if mode == "mcq" else game.guess(text)
    while not game.is_over:                    # use up the strikes
        game.pick("Variance") if mode == "mcq" else game.guess(f"wrong {game.strikes}")
        if mode == "mcq" and not game.is_over:
            game.pick("Median")
            game.pick("Complement")
    return game


@pytest.fixture
def store(tmp_path):
    with WeaknessStore(tmp_path / "test.db") as s:
        yield s


def test_tables_created_and_one_result_per_answer(store, tmp_path):
    store.record_round(LECTURE, play(found=["Prior"], clued=["Prior"]))
    rows = sqlite3.connect(tmp_path / "test.db").execute(
        "SELECT answer, result FROM answer_results ORDER BY id").fetchall()
    assert rows == [("Prior", "clued"), ("Likelihood", "missed"), ("Posterior", "missed"), ("Evidence", "missed")]


def test_mastery_scores_for_each_kind_of_result(store):
    store.record_round(LECTURE, play(found=["Prior", "Likelihood"]))               # 1 + 1 + 0 + 0
    assert store.mastery(LECTURE, "Bayes' Rule") == pytest.approx(0.5)
    store.record_round(LECTURE, play(found=["Prior", "Likelihood", "Posterior", "Evidence"],
                                     mode="mcq", topic="Independence"))           # all 0.7
    assert store.mastery(LECTURE, "Independence") == pytest.approx(0.7)


def test_unplayed_topic_has_no_mastery(store):
    assert store.mastery(LECTURE, "Random variables") is None


def test_statuses(store):
    store.record_round(LECTURE, play(found=["Prior"]))                             # 0.25 -> weak
    store.record_round(LECTURE, play(found=["Prior", "Likelihood", "Posterior", "Evidence"],
                                     topic="Independence"))                       # 1.0 -> mastered
    progress = {p.name: p for p in store.topic_progress(LECTURE, TOPICS)}
    assert progress["Bayes' Rule"].status == "weak" and progress["Bayes' Rule"].rounds == 1
    assert progress["Independence"].status == "mastered" and progress["Independence"].icon == "✓"
    assert progress["Random variables"].status == "new" and progress["Random variables"].label == "not played"


def test_only_the_last_ten_results_count(store):
    """Old mistakes fade: 3 perfect rounds (12 results) outweigh an earlier bad round."""
    store.record_round(LECTURE, play())                                            # all missed
    for _ in range(3):
        store.record_round(LECTURE, play(found=["Prior", "Likelihood", "Posterior", "Evidence"]))
    assert store.mastery(LECTURE, "Bayes' Rule") == pytest.approx(1.0)


def test_weakest_topics_skips_unplayed_and_sorts_weakest_first(store):
    store.record_round(LECTURE, play(found=["Prior", "Likelihood"], topic="Independence"))   # 0.5
    store.record_round(LECTURE, play(found=["Prior"]))                                     # 0.25
    weakest = store.weakest_topics(LECTURE, TOPICS, count=3)
    assert [t.name for t in weakest] == ["Bayes' Rule", "Independence"]
    assert [t.name for t in store.weakest_topics(LECTURE, TOPICS, count=1)] == ["Bayes' Rule"]


def test_missed_before_uses_the_latest_result(store):
    store.record_round(LECTURE, play(found=["Prior"]))
    store.record_round(LECTURE, play(found=["Prior", "Likelihood"], clued=["Likelihood"]))
    # Prior: found both times. Likelihood: found with a clue (still counts). Posterior/Evidence: missed.
    assert sorted(store.missed_before(LECTURE, "Bayes' Rule")) == ["Evidence", "Likelihood", "Posterior"]


def test_different_lectures_do_not_mix(store):
    store.record_round("other-lecture", play())
    assert store.mastery(LECTURE, "Bayes' Rule") is None


def test_results_survive_reopening(tmp_path):
    with WeaknessStore(tmp_path / "keep.db") as first:
        first.record_round(LECTURE, play(found=["Prior"]))
    with WeaknessStore(tmp_path / "keep.db") as second:
        assert second.mastery(LECTURE, "Bayes' Rule") == pytest.approx(0.25)


def test_odd_text_is_stored_safely(store):
    """Quotes and SQL-looking text are just data, thanks to ? placeholders."""
    store.record_round(LECTURE, play(topic="Bob's'); DROP TABLE rounds;--"))
    assert store.mastery(LECTURE, "Bob's'); DROP TABLE rounds;--") == 0.0
