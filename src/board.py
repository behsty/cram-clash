"""Create a game board with the AI, and check the AI's reply before the game uses it.

The AI only *proposes* a board. This module decides whether it is acceptable:
4-6 answers, whole-number points adding up to 100, no duplicates, real page numbers,
a clue for answers that have one (masked if it gives the answer away), and 3-5 wrong options
for multiple-choice mode that do not secretly match a real answer.
If the reply breaks a rule, the AI gets one retry with the reason it was rejected.

Command-line check (uses the real AI, costs a few cents):
    python -m src.board data/my_lecture.pdf
    python -m src.board data/my_lecture.pdf --focus "enzymes" "pH"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from src.ai_client import AIError, ask_ai
from src.lecture_loader import Lecture, LectureError
from src.prompts import BOARD_SYSTEM_PROMPT, make_board_prompt

if TYPE_CHECKING:                   # only for type hints; checklist.py imports this module
    from src.checklist import Topic

MIN_ANSWERS, MAX_ANSWERS = 4, 6
TOTAL_POINTS = 100
MIN_DISTRACTORS, MAX_DISTRACTORS = 3, 5
MAX_ATTEMPTS = 2            # first try + one retry
CLUE_MASK = "____"


class BoardError(ValueError):
    """The AI's board broke a rule (or could not be made after retrying)."""


@dataclass(frozen=True)
class Answer:
    """One hidden answer on the board."""

    text: str
    points: int
    page: int
    explanation: str
    aliases: tuple[str, ...] = ()
    clue: str = ""


@dataclass
class Board:
    """One question with its hidden answers, highest points first."""

    topic: str
    question: str
    answers: list[Answer] = field(default_factory=list)
    distractors: list[str] = field(default_factory=list)    # wrong options for multiple-choice mode


def normalise(text: str) -> str:
    """Lower-case, remove punctuation and extra spaces, so 'Temp.' and ' temp ' compare equal."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def extract_json(reply: str) -> dict:
    """Pull the JSON object out of the AI's reply, even if it is wrapped in ```json fences."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        raise BoardError("the reply did not contain a JSON object")
    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError as exc:
        raise BoardError(f"the reply was not valid JSON ({exc.msg})") from None
    if not isinstance(data, dict):
        raise BoardError("the reply must be a JSON object")
    return data


def _text_field(data: dict, key: str, where: str, max_len: int) -> str:
    """Read a required, non-empty string field of limited length."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BoardError(f"{where} needs a non-empty '{key}'")
    if len(value) > max_len:
        raise BoardError(f"{where} '{key}' is longer than {max_len} characters")
    return value.strip()


def mask_clue(clue: str, names: list[str]) -> str:
    """Hide the answer (and its aliases) if the clue gives it away: "The prior is..." -> "The ____ is..."."""
    for name in sorted((n for n in names if n.strip()), key=len, reverse=True):
        clue = re.sub(rf"(?<!\w){re.escape(name.strip())}(?!\w)", CLUE_MASK, clue, flags=re.IGNORECASE)
    return clue


def _parse_distractors(data: dict, answers: list[Answer]) -> list[str]:
    """Read the wrong options, dropping any that duplicate each other or secretly match a real answer."""
    from src.matcher import guess_key, is_typo     # imported here because matcher imports this module

    raw = data.get("distractors")
    if not isinstance(raw, list) or not all(isinstance(d, str) for d in raw):
        raise BoardError("the board needs 'distractors': a list of wrong options")
    real = [guess_key(name) for answer in answers for name in (answer.text, *answer.aliases)]
    kept, seen = [], set()
    for option in (d.strip() for d in raw):
        key = guess_key(option)
        if (not key or len(option) > 60 or key in seen
                or any(key == r or is_typo(key, r) or is_typo(r, key) for r in real)):
            continue
        kept.append(option)
        seen.add(key)
    if len(kept) < MIN_DISTRACTORS:
        raise BoardError(f"the board needs at least {MIN_DISTRACTORS} distractors that are clearly wrong "
                         "(different from every answer and alias)")
    return kept[:MAX_DISTRACTORS]


def _optional_text(data: dict, key: str, max_len: int) -> str:
    """Read a nice-to-have text field: missing or empty gives "", and very long text is shortened."""
    value = data.get(key)
    if not isinstance(value, str):
        return ""
    value = value.strip()
    return value if len(value) <= max_len else value[:max_len - 1].rstrip() + "…"


def parse_board(reply: str, page_count: int) -> Board:
    """Check the AI's reply against every board rule and return a Board, or raise BoardError."""
    data = extract_json(reply)
    topic = _text_field(data, "topic", "the board", 80)
    question = _text_field(data, "question", "the board", 200)

    raw_answers = data.get("answers")
    if not isinstance(raw_answers, list) or not MIN_ANSWERS <= len(raw_answers) <= MAX_ANSWERS:
        raise BoardError(f"the board must have {MIN_ANSWERS} to {MAX_ANSWERS} answers")

    answers, seen = [], set()
    for number, item in enumerate(raw_answers, start=1):
        where = f"answer {number}"
        if not isinstance(item, dict):
            raise BoardError(f"{where} must be a JSON object")
        text = _text_field(item, "text", where, 60)
        # Explanation and clue are nice to have: a missing one should not throw away a good board.
        explanation = _optional_text(item, "explanation", 300)
        clue = _optional_text(item, "clue", 200)

        points, page = item.get("points"), item.get("page")
        if not isinstance(points, int) or isinstance(points, bool) or points < 1:
            raise BoardError(f"{where} needs whole-number points of at least 1")
        if not isinstance(page, int) or isinstance(page, bool) or not 1 <= page <= page_count:
            raise BoardError(f"{where} has page {page!r}, but the lecture has pages 1 to {page_count}")
        explanation = explanation or f"Covered on page {page} of the lecture."

        key = normalise(text)
        if key in seen:
            raise BoardError(f"{where} ({text!r}) appears more than once")
        seen.add(key)

        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise BoardError(f"{where} 'aliases' must be a list of strings")
        answers.append(Answer(text, points, page, explanation,
                              tuple(a.strip() for a in aliases if a.strip()), clue))

    total = sum(answer.points for answer in answers)
    if total != TOTAL_POINTS:
        raise BoardError(f"the points add up to {total}, but they must add up to exactly {TOTAL_POINTS}")

    # An alias that also names a different answer would make matching ambiguous: drop it.
    answer_keys = {normalise(a.text) for a in answers}
    cleaned = []
    for answer in answers:
        own = normalise(answer.text)
        aliases, kept = [], set()
        for alias in answer.aliases:
            key = normalise(alias)
            if key and key != own and key not in answer_keys and key not in kept:
                aliases.append(alias)
                kept.add(key)
        clue = mask_clue(answer.clue, [answer.text, *aliases])
        cleaned.append(Answer(answer.text, answer.points, answer.page, answer.explanation, tuple(aliases), clue))

    cleaned.sort(key=lambda a: a.points, reverse=True)
    return Board(topic, question, cleaned, _parse_distractors(data, cleaned))


def _check_topic_pages(board: Board, first: int, last: int) -> None:
    """A topic board was only shown pages first..last, so its answers must come from there."""
    for answer in board.answers:
        if not first <= answer.page <= last:
            raise BoardError(f"{answer.text!r} is on page {answer.page}, but this topic only covers "
                             f"pages {first} to {last}")


def generate_board(lecture: Lecture, focus_topics: list[str] | None = None,
                   ask: Callable[..., str] = ask_ai, topic: Topic | None = None,
                   missed: list[str] | None = None) -> Board:
    """Ask the AI for a board and return it once it passes every check (one retry allowed).

    With a checklist `topic`, only that topic's pages (plus one page either side) are sent,
    which keeps requests small, and the board gets the checklist's topic name.
    `missed` (Seasonal Quiz) lists answers the player missed before, so they tend to come back.
    `ask` can be replaced in tests with a fake function, so tests never call the real AI.
    """
    if topic is None:
        first, last = 1, lecture.page_count
        prompt = make_board_prompt(lecture.title, lecture.to_prompt_text(), focus_topics)
    else:
        first, last = max(1, topic.first_page - 1), min(lecture.page_count, topic.last_page + 1)
        prompt = make_board_prompt(lecture.title, lecture.pages_text(first, last), focus_topics,
                                   topic=topic.name, key_terms=list(topic.key_terms), missed=missed)
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = ask(BOARD_SYSTEM_PROMPT, prompt, effort="medium", max_tokens=8000)
        try:
            board = parse_board(reply, lecture.page_count)
            _check_topic_pages(board, first, last)
        except BoardError as exc:
            print(f"Board attempt {attempt} rejected: {exc}", file=sys.stderr)   # for debugging in the terminal
            last_error = exc
            prompt = (prompt + f"\n\nYour previous board was rejected because {exc}. "
                      "Fix this and reply again with ONLY the JSON object.")
            continue
        if topic is not None:
            board.topic = topic.name
        return board
    raise BoardError(f"The AI could not make a valid board ({last_error}). Please try again.")


def main() -> None:
    """Command-line check: build one board from a real lecture and print it."""
    from src.lecture_loader import load_lecture

    parser = argparse.ArgumentParser(description="Generate one Cram Clash board from a lecture file.")
    parser.add_argument("lecture")
    parser.add_argument("--focus", nargs="*", help="weak topics to focus on")
    args = parser.parse_args()

    try:
        board = generate_board(load_lecture(args.lecture), args.focus)
    except (LectureError, BoardError, AIError) as exc:
        raise SystemExit(f"Error: {exc}")
    print(f"Topic: {board.topic}\nQ: {board.question}\n")
    for answer in board.answers:
        print(f"  {answer.points:>3} pts  {answer.text}  (p.{answer.page})  aliases: {', '.join(answer.aliases)}")
        print(f"          {answer.explanation}")


if __name__ == "__main__":
    main()
