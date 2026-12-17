"""Decide whether a player's guess matches one of the board's hidden answers.

Cheapest checks first; the AI is only asked when the code cannot decide:
    1. exact  - same words, ignoring capitals, punctuation and "the/a/an"
    2. alias  - same as one of the answer's aliases
    3. typo   - a small spelling mistake (counted as single-letter edits)
    4. judge  - the AI decides, and the code checks its reply before trusting it

Steps 1-3 compare against ALL answers, so the game can say "already revealed".
The judge only sees answers that are still hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.ai_client import AIError, ask_ai
from src.board import Board, BoardError, extract_json, normalise
from src.prompts import JUDGE_SYSTEM_PROMPT, make_judge_prompt

ARTICLES = {"the", "a", "an"}
TYPO_MIN_LENGTH = 4         # shorter words must be exact ("pdf" is not a typo of "pmf")


@dataclass(frozen=True)
class Match:
    """The result of checking one guess."""

    index: int | None       # position in board.answers, or None if nothing matched
    how: str                # "exact", "alias", "typo", "judge", "none" or "error"
    reason: str = ""


def guess_key(text: str) -> str:
    """The comparable form of a guess or answer: normalised, without "the/a/an"."""
    return " ".join(word for word in normalise(text).split() if word not in ARTICLES)


def edit_distance(a: str, b: str) -> int:
    """How many single-letter insertions, deletions or swaps turn a into b."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def is_typo(guess: str, target: str) -> bool:
    """True if guess looks like a misspelling of target.

    Allowed: 1 edit for words of 4-7 letters, 2 edits for 8+ letters, and the first letter
    must match. That keeps real different terms apart, e.g. "covariance" vs "variance"
    or "dependence" vs "independence".
    """
    if guess == target or min(len(guess), len(target)) < TYPO_MIN_LENGTH or guess[0] != target[0]:
        return False
    allowed = 1 if len(target) < 8 else 2
    return edit_distance(guess, target) <= allowed


def _code_match(key: str, board: Board) -> Match | None:
    """Steps 1-3 (no AI). Returns None if the code cannot decide."""
    for index, answer in enumerate(board.answers):
        if key == guess_key(answer.text):
            return Match(index, "exact")
    for index, answer in enumerate(board.answers):
        if any(key == guess_key(alias) for alias in answer.aliases):
            return Match(index, "alias")
    typo_hits = {index for index, answer in enumerate(board.answers)
                 for name in (answer.text, *answer.aliases) if is_typo(key, guess_key(name))}
    if len(typo_hits) == 1:                     # two possible answers = ambiguous, let the judge decide
        return Match(typo_hits.pop(), "typo")
    return None


def _ask_judge(guess: str, board: Board, hidden: list[int], ask: Callable[..., str]) -> Match:
    """Step 4: ask the AI, then check its reply. Answers are numbered 1, 2, ... by board position."""
    remaining = {index + 1: board.answers[index].text for index in hidden}
    try:
        reply = ask(JUDGE_SYSTEM_PROMPT, make_judge_prompt(board.question, remaining, guess),
                    effort="low", max_tokens=2000)
        data = extract_json(reply)
    except (AIError, BoardError):
        return Match(None, "error", "The guess could not be checked right now. Try again.")

    number = data.get("match")
    reason = str(data.get("reason", ""))[:200]
    if number is None:
        return Match(None, "none", reason)
    if not isinstance(number, int) or isinstance(number, bool) or number not in remaining:
        return Match(None, "none", "The judge picked an answer that is not available.")
    return Match(number - 1, "judge", reason)


def match_guess(guess: str, board: Board, hidden: list[int],
                ask: Callable[..., str] = ask_ai) -> Match:
    """Check a guess against the board. `hidden` lists the answer positions not yet revealed."""
    key = guess_key(guess)
    if not key:
        return Match(None, "none", "Empty guess.")
    found = _code_match(key, board)
    if found is not None:
        return found
    if not hidden:
        return Match(None, "none")
    return _ask_judge(guess, board, hidden, ask)
