"""Remember how the player did on each checklist topic, so the Seasonal Quiz can target weak spots.

Saved in SQLite (data/cram_clash.db). After each finished round, every answer on the board is
stored as one result:
    found_open  - recalled by typing (open-ended mode)     score 1.0
    found_mcq   - recognised from the options (MCQ mode)   score 0.7
    clued       - found only after using the clue          score 0.4
    missed      - not found                                score 0.0

A topic's mastery is the average score of its last 10 results, so old mistakes fade as the
player improves. Everything here is plain code and SQL: the AI is never asked to judge progress.
All queries use ? placeholders, so text from the game can never change the SQL itself.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:                       # only for type hints
    from src.checklist import Topic
    from src.game import Game

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "cram_clash.db"
RECENT_RESULTS = 10
RESULT_SCORES = {"found_open": 1.0, "found_mcq": 0.7, "clued": 0.4, "missed": 0.0}
WEAK_BELOW, MASTERED_FROM = 0.5, 0.8
STATUS_ICONS = {"new": "○", "weak": "✗", "review": "~", "mastered": "✓"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    lecture_id TEXT    NOT NULL,
    topic      TEXT    NOT NULL,
    mode       TEXT    NOT NULL,
    score      INTEGER NOT NULL,
    strikes    INTEGER NOT NULL,
    won        INTEGER NOT NULL,
    played_at  TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS answer_results (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id   INTEGER NOT NULL REFERENCES rounds(id),
    lecture_id TEXT    NOT NULL,
    topic      TEXT    NOT NULL,
    answer     TEXT    NOT NULL,
    page       INTEGER NOT NULL,
    result     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS results_by_topic ON answer_results (lecture_id, topic);
"""


@dataclass(frozen=True)
class TopicProgress:
    """How the player is doing on one topic."""

    name: str
    status: str                 # "new", "weak", "review" or "mastered"
    mastery: float | None       # 0.0 to 1.0, or None if never played
    rounds: int

    @property
    def icon(self) -> str:
        """The symbol shown for this status on the checklist."""
        return STATUS_ICONS[self.status]

    @property
    def label(self) -> str:
        """'73%' or 'not played'."""
        return "not played" if self.mastery is None else f"{self.mastery:.0%}"


def _status(mastery: float | None) -> str:
    """Turn a mastery score into a status: new, weak, review or mastered."""
    if mastery is None:
        return "new"
    if mastery < WEAK_BELOW:
        return "weak"
    return "mastered" if mastery >= MASTERED_FROM else "review"


def answer_result(game: Game, index: int) -> str:
    """The result of one answer at the end of a round."""
    if index not in game.revealed:
        return "missed"
    if index in game.clued:
        return "clued"
    return "found_open" if game.mode == "open" else "found_mcq"


class WeaknessStore:
    """Read and write the player's results. Use `with WeaknessStore() as store:` to close it properly."""

    def __init__(self, path: str | Path = DB_PATH):
        """Open (or create) the database file and make sure the tables exist."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(SCHEMA)          # creates the tables the first time only

    def close(self) -> None:
        """Close the database connection."""
        self._db.close()

    def __enter__(self) -> WeaknessStore:
        """Let the store be used in a with-block."""
        return self

    def __exit__(self, *exc_info) -> None:
        """Close the database at the end of a with-block."""
        self.close()

    # ----- writing -----------------------------------------------------------------

    def record_round(self, lecture_id: str, game: Game) -> int:
        """Save a finished round and one result per answer. Returns the round's id."""
        board = game.board
        played_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._db:                          # one transaction: all saved, or nothing
            cursor = self._db.execute(
                "INSERT INTO rounds (lecture_id, topic, mode, score, strikes, won, played_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (lecture_id, board.topic, game.mode, game.score, game.strikes, int(game.won), played_at))
            round_id = cursor.lastrowid
            self._db.executemany(
                "INSERT INTO answer_results (round_id, lecture_id, topic, answer, page, result) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(round_id, lecture_id, board.topic, answer.text, answer.page, answer_result(game, i))
                 for i, answer in enumerate(board.answers)])
        return round_id

    # ----- reading -----------------------------------------------------------------

    def mastery(self, lecture_id: str, topic: str) -> float | None:
        """Average score of the topic's last 10 results, or None if never played."""
        rows = self._db.execute(
            "SELECT result FROM answer_results WHERE lecture_id = ? AND topic = ? "
            "ORDER BY id DESC LIMIT ?", (lecture_id, topic, RECENT_RESULTS)).fetchall()
        if not rows:
            return None
        return sum(RESULT_SCORES.get(result, 0.0) for (result,) in rows) / len(rows)

    def topic_progress(self, lecture_id: str, topics: list[Topic]) -> list[TopicProgress]:
        """Progress for every checklist topic, in checklist order."""
        progress = []
        for topic in topics:
            (rounds,) = self._db.execute(
                "SELECT COUNT(*) FROM rounds WHERE lecture_id = ? AND topic = ?",
                (lecture_id, topic.name)).fetchone()
            mastery = self.mastery(lecture_id, topic.name)
            progress.append(TopicProgress(topic.name, _status(mastery), mastery, rounds))
        return progress

    def weakest_topics(self, lecture_id: str, topics: list[Topic], count: int = 3) -> list[Topic]:
        """The played topics with the lowest mastery (weakest first). Unplayed topics are skipped."""
        scored = [(self.mastery(lecture_id, topic.name), position, topic)
                  for position, topic in enumerate(topics)]
        played = [item for item in scored if item[0] is not None]
        played.sort(key=lambda item: (item[0], item[1]))
        return [topic for _, _, topic in played[:count]]

    def missed_before(self, lecture_id: str, topic: str, limit: int = 5) -> list[str]:
        """Answers whose most recent result on this topic was missed or needed a clue."""
        rows = self._db.execute(
            "SELECT answer, result FROM answer_results WHERE lecture_id = ? AND topic = ? "
            "ORDER BY id DESC LIMIT 50", (lecture_id, topic)).fetchall()
        latest: dict[str, tuple[str, str]] = {}
        for answer, result in rows:             # newest first, so the first one seen is the latest
            latest.setdefault(answer.lower(), (answer, result))
        return [answer for answer, result in latest.values() if result in ("missed", "clued")][:limit]
