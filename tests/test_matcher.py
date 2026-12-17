"""Tests for guess matching. The AI judge is always a fake, so no real API calls are made."""

import json

from src.ai_client import AIError
from src.board import Answer, Board
from src.matcher import is_typo, match_guess

BOARD = Board("Probability", "Name key ideas from conditional probability", [
    Answer("Bayes rule", 30, 10, "Updates a probability using new evidence.", ("Bayes theorem", "Bayes law")),
    Answer("Conditional probability", 25, 3, "Probability of A given B.", ("P(A|B)",)),
    Answer("Variance", 20, 40, "How spread out a random variable is.", ("var",)),
    Answer("Independence", 15, 20, "Knowing B does not change A.", ()),
    Answer("Probability mass function", 10, 30, "Gives P(X = x) for each x.", ("PMF",)),
])
ALL_HIDDEN = [0, 1, 2, 3, 4]


class FakeJudge:
    """Stands in for ask_ai: returns a fixed reply and remembers what it was asked."""

    def __init__(self, reply="", error=None):
        self.reply, self.error, self.prompts = reply, error, []

    def __call__(self, system, user, **kwargs):
        self.prompts.append(user)
        if self.error:
            raise self.error
        return self.reply


def test_exact_ignores_case_punctuation_and_articles():
    judge = FakeJudge()
    match = match_guess("The Bayes Rule!", BOARD, ALL_HIDDEN, judge)
    assert (match.index, match.how) == (0, "exact")
    assert judge.prompts == []                      # no AI call needed


def test_alias_matches():
    pmf = match_guess("pmf", BOARD, ALL_HIDDEN, FakeJudge())
    theorem = match_guess("Bayes theorem", BOARD, ALL_HIDDEN, FakeJudge())
    assert (pmf.index, pmf.how) == (4, "alias")
    assert (theorem.index, theorem.how) == (0, "alias")


def test_small_typo_accepted():
    match = match_guess("condtional probability", BOARD, ALL_HIDDEN, FakeJudge())
    assert (match.index, match.how) == (1, "typo")


def test_different_terms_are_not_typos():
    """Close spellings that are different ideas must not count as typos."""
    assert not is_typo("covariance", "variance")
    assert not is_typo("dependence", "independence")
    assert not is_typo("pdf", "pmf")
    assert is_typo("varience", "variance")


def test_unclear_guess_goes_to_judge_with_only_hidden_answers():
    judge = FakeJudge(json.dumps({"match": 4, "reason": "same idea"}))
    match = match_guess("events not affecting each other", BOARD, [2, 3, 4], judge)
    assert (match.index, match.how) == (3, "judge")
    assert "Independence" in judge.prompts[0]
    assert "Bayes rule" not in judge.prompts[0]     # revealed answers are not sent


def test_judge_saying_no_match():
    match = match_guess("covariance", BOARD, ALL_HIDDEN, FakeJudge('{"match": null, "reason": "different"}'))
    assert (match.index, match.how) == (None, "none")


def test_judge_choosing_unavailable_answer_is_ignored():
    """Answer 1 is already revealed, so the judge may not pick it."""
    match = match_guess("updating beliefs", BOARD, [1, 2, 3, 4], FakeJudge('{"match": 1, "reason": "x"}'))
    assert match.index is None


def test_judge_answer_must_be_a_whole_number():
    for bad in ('{"match": "2"}', '{"match": true}', '{"match": 2.0}'):
        assert match_guess("something vague", BOARD, ALL_HIDDEN, FakeJudge(bad)).index is None


def test_unreadable_judge_reply_is_an_error_not_a_miss():
    match = match_guess("something vague", BOARD, ALL_HIDDEN, FakeJudge("Sure! It matches."))
    assert match.how == "error"


def test_ai_failure_is_an_error_not_a_miss():
    match = match_guess("something vague", BOARD, ALL_HIDDEN, FakeJudge(error=AIError("offline")))
    assert match.how == "error"
