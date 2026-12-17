"""Tests for the round rules (score, strikes, game over). The AI judge is a fake."""

from src.ai_client import AIError
from src.board import Answer, Board
from src.game import MAX_STRIKES, Game

BOARD = Board("Probability", "Name key ideas from conditional probability", [
    Answer("Bayes rule", 40, 10, "Updates a probability using new evidence.", ("Bayes theorem",),
           "Flips P(B given A) into P(A given B)."),
    Answer("Variance", 35, 40, "How spread out a random variable is.", ("var",),
           "Average squared distance from the mean."),
    Answer("Independence", 25, 20, "Knowing B does not change A.", (),
           "When one event tells you nothing about another."),
], ["Median", "Sample space", "Complement"])


def never_matches(system, user, **kwargs):
    """Fake judge that rejects every unclear guess."""
    return '{"match": null, "reason": "no"}'


def broken_ai(system, user, **kwargs):
    raise AIError("offline")


def test_correct_guess_reveals_and_scores():
    game = Game(BOARD, never_matches)
    result = game.guess("bayes theorem")
    assert result.outcome == "correct" and result.how == "alias"
    assert game.score == 40 and game.revealed == {0}


def test_wrong_guess_is_a_strike():
    game = Game(BOARD, never_matches)
    assert game.guess("median").outcome == "wrong"
    assert game.strikes == 1 and game.wrong_guesses == ["median"]


def test_three_strikes_ends_the_round():
    game = Game(BOARD, never_matches)
    for guess in ("median", "mode", "range"):
        game.guess(guess)
    assert game.strikes == MAX_STRIKES and game.is_over and not game.won
    assert game.guess("variance").outcome == "game_over"
    assert [a.text for a in game.missed_answers()] == ["Bayes rule", "Variance", "Independence"]


def test_repeated_wrong_guess_costs_no_strike():
    game = Game(BOARD, never_matches)
    game.guess("median")
    assert game.guess("Median!").outcome == "repeat"
    assert game.strikes == 1


def test_already_revealed_costs_no_strike():
    game = Game(BOARD, never_matches)
    game.guess("variance")
    assert game.guess("var").outcome == "already_revealed"
    assert game.strikes == 0 and game.score == 35


def test_ai_problem_costs_no_strike():
    game = Game(BOARD, broken_ai)
    assert game.guess("something vague").outcome == "error"
    assert game.strikes == 0


def test_empty_or_too_long_guess_costs_no_strike():
    game = Game(BOARD, never_matches)
    assert game.guess("   ").outcome == "invalid"
    assert game.guess("x" * 200).outcome == "invalid"
    assert game.strikes == 0


def test_finding_everything_wins():
    game = Game(BOARD, never_matches)
    for guess in ("Bayes rule", "variance", "independence"):
        game.guess(guess)
    assert game.won and game.is_over and game.score == 100 and game.missed_answers() == []


# ----- clues ---------------------------------------------------------------------

def test_clue_halves_that_tiles_points_without_a_strike():
    game = Game(BOARD, never_matches)
    result = game.use_clue(2)
    assert result.outcome == "clue" and "Average squared distance" in result.message
    assert game.strikes == 0
    game.guess("variance")
    assert game.score == 17                         # 35 // 2


def test_same_clue_twice_does_not_halve_again():
    game = Game(BOARD, never_matches)
    game.use_clue(1)
    game.use_clue(1)
    game.guess("bayes rule")
    assert game.score == 20


def test_clue_for_bad_or_revealed_tile():
    game = Game(BOARD, never_matches)
    assert game.use_clue(9).outcome == "invalid"
    game.guess("variance")
    assert game.use_clue(2).outcome == "already_revealed"
    assert game.clued == set()


def test_clued_answers_are_tracked_for_weaknesses():
    game = Game(BOARD, never_matches)
    game.use_clue(3)
    game.guess("independence")
    game.guess("variance")
    assert [a.text for a in game.clued_answers()] == ["Independence"]


# ----- multiple-choice mode --------------------------------------------------------

def test_mcq_options_are_answers_plus_distractors():
    game = Game(BOARD, never_matches, mode="mcq")
    assert sorted(game.options) == sorted(["Bayes rule", "Variance", "Independence",
                                           "Median", "Sample space", "Complement"])


def test_mcq_right_pick_scores_wrong_pick_strikes():
    game = Game(BOARD, never_matches, mode="mcq")
    assert game.pick("Variance").outcome == "correct" and game.score == 35
    assert game.pick("Median").outcome == "wrong" and game.strikes == 1
    assert "Median" not in game.remaining_options() and "Variance" not in game.remaining_options()


def test_mcq_same_pick_twice_costs_nothing():
    game = Game(BOARD, never_matches, mode="mcq")
    game.pick("Median")
    assert game.pick("Median").outcome == "repeat"
    assert game.strikes == 1


def test_mcq_rejects_options_not_on_the_list_and_typing():
    game = Game(BOARD, never_matches, mode="mcq")
    assert game.pick("Mode").outcome == "invalid"
    assert game.guess("variance").outcome == "invalid"
    assert game.strikes == 0


def test_mcq_never_calls_the_ai():
    def must_not_be_called(system, user, **kwargs):
        raise AssertionError("MCQ mode should not ask the AI")

    game = Game(BOARD, must_not_be_called, mode="mcq")
    for option in ("Median", "Bayes rule", "Sample space", "Independence"):
        game.pick(option)
    assert game.score == 65 and game.strikes == 2
