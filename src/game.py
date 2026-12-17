"""The rules of one Cram Clash round. Everything here is plain code, never the AI.

Two modes on the same board:
- "open": type guesses (harder: recall).
- "mcq":  pick from a shuffled list of the real answers mixed with wrong options (easier: recognise).

In both modes:
- A correct answer reveals its tile and adds its points.
- A wrong answer is a strike. The round ends at 3 strikes or when every tile is revealed.
- Asking for a tile's clue costs no strike, but that tile is then worth half its points.
- Repeats, already-revealed answers and AI hiccups cost no strike.

Play in the terminal (uses the real AI for the board):
    python -m src.game data/my_lecture.pdf
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Callable

from src.ai_client import AIError, ask_ai
from src.board import Answer, Board, BoardError
from src.matcher import guess_key, match_guess

MAX_STRIKES = 3
MAX_GUESS_CHARS = 80
MODES = ("open", "mcq")


@dataclass(frozen=True)
class GuessResult:
    """What happened after one action, for the screen to show."""

    outcome: str    # "correct", "wrong", "repeat", "already_revealed", "clue", "error", "invalid", "game_over"
    message: str
    answer: Answer | None = None
    how: str = ""   # how a typed guess was matched: exact / alias / typo / judge (or "pick" in MCQ)


class Game:
    """One round on one board: revealed tiles, clues used, strikes and score."""

    def __init__(self, board: Board, ask: Callable[..., str] = ask_ai, mode: str = "open"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.board = board
        self.mode = mode
        self.revealed: set[int] = set()
        self.clued: set[int] = set()
        self.strikes = 0
        self.score = 0
        self.wrong_guesses: list[str] = []
        self._tried: set[str] = set()       # wrong guesses (open) or every pick (MCQ), to avoid double strikes
        self._ask = ask
        self.options: list[str] = []
        if mode == "mcq":
            self.options = [answer.text for answer in board.answers] + list(board.distractors)
            random.shuffle(self.options)

    # ----- state -----------------------------------------------------------------

    @property
    def hidden(self) -> list[int]:
        """Positions of tiles not revealed yet."""
        return [i for i in range(len(self.board.answers)) if i not in self.revealed]

    @property
    def won(self) -> bool:
        """True once every tile is revealed."""
        return not self.hidden

    @property
    def is_over(self) -> bool:
        """True when the player has won or has used all strikes."""
        return self.won or self.strikes >= MAX_STRIKES

    def tile_points(self, index: int) -> int:
        """Points a tile is worth now: half (at least 1) if its clue was used."""
        points = self.board.answers[index].points
        return max(1, points // 2) if index in self.clued else points

    def missed_answers(self) -> list[Answer]:
        """Answers the player did not find (highest points first). Step 4 saves these as weaknesses."""
        return [self.board.answers[i] for i in self.hidden]

    def clued_answers(self) -> list[Answer]:
        """Answers found only after using the clue: "half-known" topics for step 4."""
        return [self.board.answers[i] for i in sorted(self.revealed & self.clued)]

    def remaining_options(self) -> list[str]:
        """MCQ options not picked yet, in their shuffled order."""
        return [option for option in self.options if guess_key(option) not in self._tried]

    # ----- actions ---------------------------------------------------------------

    def use_clue(self, tile: int) -> GuessResult:
        """Show the clue for tile number `tile` (1 = top tile). Costs half that tile's points, no strike."""
        if self.is_over:
            return GuessResult("game_over", "This round is over.")
        index = tile - 1
        if not 0 <= index < len(self.board.answers):
            return GuessResult("invalid", f"There is no tile {tile}. Pick 1 to {len(self.board.answers)}.")
        if index in self.revealed:
            return GuessResult("already_revealed", f"Tile {tile} is already revealed.")
        answer = self.board.answers[index]
        if not answer.clue:
            return GuessResult("invalid", f"Tile {tile} has no clue.")
        self.clued.add(index)
        return GuessResult("clue", f"Clue for tile {tile}: {answer.clue} "
                                   f"(now worth {self.tile_points(index)} points)")

    def guess(self, text: str) -> GuessResult:
        """Open-ended mode: apply one typed guess."""
        if self.is_over:
            return GuessResult("game_over", "This round is over.")
        if self.mode != "open":
            return GuessResult("invalid", "In multiple-choice mode, pick one of the options.")
        text = text.strip()
        key = guess_key(text)
        if not key:
            return GuessResult("invalid", "Type a guess first.")
        if len(text) > MAX_GUESS_CHARS:
            return GuessResult("invalid", f"Keep guesses under {MAX_GUESS_CHARS} characters.")
        if key in self._tried:
            return GuessResult("repeat", f"You already tried {text!r}. No strike this time.")

        match = match_guess(text, self.board, self.hidden, self._ask)
        if match.how == "error":
            return GuessResult("error", match.reason)
        if match.index is None:
            return self._strike(text, key)
        if match.index in self.revealed:
            answer = self.board.answers[match.index]
            return GuessResult("already_revealed", f"{answer.text!r} is already revealed.", answer, match.how)
        return self._reveal(match.index, match.how)

    def pick(self, option: str) -> GuessResult:
        """Multiple-choice mode: pick one of the options."""
        if self.is_over:
            return GuessResult("game_over", "This round is over.")
        if self.mode != "mcq":
            return GuessResult("invalid", "Picking options only works in multiple-choice mode.")
        key = guess_key(option)
        if key not in {guess_key(o) for o in self.options}:
            return GuessResult("invalid", f"{option!r} is not one of the options.")
        if key in self._tried:
            return GuessResult("repeat", f"You already picked {option!r}.")
        self._tried.add(key)
        for index, answer in enumerate(self.board.answers):
            if guess_key(answer.text) == key:
                return self._reveal(index, "pick")
        return self._strike(option, key)

    # ----- helpers ---------------------------------------------------------------

    def _reveal(self, index: int, how: str) -> GuessResult:
        """Reveal a tile and add its (possibly halved) points."""
        self.revealed.add(index)
        points = self.tile_points(index)
        self.score += points
        answer = self.board.answers[index]
        note = " (clue used)" if index in self.clued else ""
        return GuessResult("correct", f"{answer.text}: +{points} points!{note}", answer, how)

    def _strike(self, text: str, key: str) -> GuessResult:
        """Record a wrong answer as a strike."""
        self.strikes += 1
        self._tried.add(key)
        self.wrong_guesses.append(text)
        return GuessResult("wrong", f"Not on the board. Strike {self.strikes} of {MAX_STRIKES}.")


# ----- terminal version ----------------------------------------------------------

def _show_board(game: Game) -> None:
    """Print the tiles: revealed answers with points, hidden ones as blanks (with their clue if used)."""
    print(f"\n{game.board.question}")
    for i, answer in enumerate(game.board.answers):
        if i in game.revealed:
            tile = f"{answer.text}  ({game.tile_points(i)})"
        elif i in game.clued:
            tile = f"????????  clue: {answer.clue}"
        else:
            tile = "????????"
        print(f"  [{i + 1}] {tile}")
    print(f"Score: {game.score}   Strikes: {'X ' * game.strikes}{'_ ' * (MAX_STRIKES - game.strikes)}")


def _play_turn(game: Game) -> GuessResult:
    """Read one command: '?N' for a clue on tile N, otherwise a guess (open) or option number (MCQ)."""
    if game.mode == "mcq":
        options = game.remaining_options()
        print("Options: " + "   ".join(f"{n}) {o}" for n, o in enumerate(options, start=1)))
        command = input("Pick a number (or ?N for a clue on tile N): ").strip()
    else:
        command = input("Your guess (or ?N for a clue on tile N): ").strip()

    if command.startswith("?") and command[1:].strip().isdigit():
        return game.use_clue(int(command[1:]))
    if game.mode == "mcq":
        if command.isdigit() and 1 <= int(command) <= len(options):
            return game.pick(options[int(command) - 1])
        return GuessResult("invalid", "Type the number of an option.")
    return game.guess(command)


def _choose_topic(topics: list) -> object:
    """Show the checklist and let the player pick a topic (Enter = random)."""
    print("\nTopics in this lecture:")
    for number, topic in enumerate(topics, start=1):
        print(f"  {number:>2}. {topic.name}  ({topic.pages_label})")
    choice = input("Pick a topic number (Enter = random): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(topics):
        return topics[int(choice) - 1]
    return random.choice(topics)


def main() -> None:
    """Play one round in the terminal."""
    from src.board import generate_board
    from src.checklist import ChecklistError, load_or_build_checklist
    from src.lecture_loader import LectureError, load_lecture

    parser = argparse.ArgumentParser(description="Play one Cram Clash round in the terminal.")
    parser.add_argument("lecture")
    args = parser.parse_args()
    try:
        lecture = load_lecture(args.lecture)
        checklist = load_or_build_checklist(lecture)
        topic = _choose_topic(checklist.topics)
        print(f"Making a board about {topic.name}...")
        board = generate_board(lecture, topic=topic)
        choice = input("Mode? [1] Multiple choice (easier)  [2] Open-ended (harder): ").strip()
    except (LectureError, ChecklistError, BoardError, AIError) as exc:
        raise SystemExit(f"Error: {exc}")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nStopped.")

    game = Game(board, mode="mcq" if choice == "1" else "open")
    print(f"\nTopic: {board.topic}")
    try:
        while not game.is_over:
            _show_board(game)
            result = _play_turn(game)
            extra = f"  (matched by {result.how})" if result.how not in ("", "pick") else ""
            print(f"-> {result.message}{extra}")
    except (KeyboardInterrupt, EOFError):
        print("\nRound stopped.")
        return

    _show_board(game)
    print("\nYou found every answer!" if game.won else "\nRound over. Answers you missed:")
    for answer in game.missed_answers():
        print(f"  {answer.text} ({answer.points} pts, page {answer.page}): {answer.explanation}")


if __name__ == "__main__":
    main()
