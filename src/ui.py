"""Everything the web page does, as plain Python functions (no Gradio in this file).

app.py only connects Gradio's buttons to these functions, so all of this can be tested
without a browser. The game rules stay in game.py; this file only:
    - handles uploads and opening saved lectures,
    - starts rounds (single topic or Seasonal Quiz) and passes actions to the Game,
    - saves finished rounds, and
    - draws the board, checklist and messages as HTML.

Every piece of text that comes from the AI, a lecture file or the player is passed through
html.escape() before it goes into the page, so it can never inject HTML or scripts.
"""

from __future__ import annotations

import html
import re
import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.ai_client import AIError, ask_ai
from src.board import BoardError, generate_board
from src.checklist import (CHECKLIST_DIR, Checklist, ChecklistError, Topic, fingerprint,
                           load_or_build_checklist)
from src.game import MAX_STRIKES, Game, GuessResult
from src.lecture_loader import SUPPORTED_TYPES, Lecture, LectureError, load_lecture
from src.weakness_store import DB_PATH, WeaknessStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SEASONAL_ROUNDS = 3
MODE_LABELS = {"mcq": "Multiple choice (easier)", "open": "Open-ended (harder)"}


@dataclass(frozen=True)
class Services:
    """Where data lives and which AI to call. Tests pass a fake AI and temporary folders."""

    ask: Callable[..., str] = ask_ai
    db_path: Path = DB_PATH
    checklist_dir: Path = CHECKLIST_DIR
    lectures_dir: Path = DATA_DIR / "lectures"


DEFAULT = Services()


@dataclass
class Session:
    """What one browser tab is doing. Kept in gr.State, so two tabs never share a game."""

    lecture: Lecture | None = None
    lecture_id: str = ""
    checklist: Checklist | None = None
    game: Game | None = None
    seasonal_queue: list[Topic] = field(default_factory=list)
    seasonal_mode: str = "open"
    message: str = "Upload a lecture to begin."
    is_error: bool = False
    just_revealed: int | None = None    # tile to flip on the next draw
    just_struck: bool = False           # show the big X on the next draw
    recorded: bool = False


# ----- small helpers ------------------------------------------------------------------

def _say(session: Session, message: str, error: bool = False) -> Session:
    """Set the message shown above the board (shown in red if it is an error)."""
    session.message, session.is_error = message, error
    return session


def _reset_effects(session: Session) -> None:
    """Clear the flip and strike animations from the previous turn."""
    session.just_revealed, session.just_struck = None, False


def _safe_name(title: str) -> str:
    """A file-name-safe version of a title: letters, digits, dashes and underscores only."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:60] or "lecture"


def _find_topic(session: Session, name: str) -> Topic | None:
    """Find a checklist topic by its name."""
    if session.checklist is None:
        return None
    return next((t for t in session.checklist.topics if t.name == name), None)


# ----- lectures -----------------------------------------------------------------------

def saved_lectures(services: Services = DEFAULT) -> list[tuple[str, str]]:
    """Lectures uploaded before, as (title, file name) pairs for a dropdown."""
    folder = Path(services.lectures_dir)
    if not folder.is_dir():
        return []
    found = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED_TYPES and "__" in path.stem:
            found.append((path.stem.rsplit("__", 1)[0].replace("_", " "), path.name))
    return found


def _open(session: Session, lecture: Lecture, services: Services) -> Session:
    """Make or load the checklist for a lecture and reset the tab to the topic list."""
    try:
        checklist = load_or_build_checklist(lecture, services.ask, folder=services.checklist_dir)
    except (ChecklistError, AIError) as exc:
        return _say(session, str(exc), error=True)
    session.lecture, session.lecture_id, session.checklist = lecture, fingerprint(lecture), checklist
    session.game, session.seasonal_queue = None, []
    _reset_effects(session)
    return _say(session, f"Loaded {lecture.title}: {len(checklist.topics)} topics. Pick one to play.")


def upload_lecture(session: Session, file_path: str | None, services: Services = DEFAULT) -> Session:
    """Check an uploaded file, keep a copy in data/lectures/, and open it."""
    if not file_path:
        return _say(session, "Choose a lecture file first.", error=True)
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_TYPES:
        return _say(session, "Please upload a PDF, .txt or .md file.", error=True)
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        return _say(session, "That file is larger than 20 MB. Please upload a smaller lecture.", error=True)
    try:
        lecture = load_lecture(path)
    except LectureError as exc:
        return _say(session, str(exc), error=True)

    folder = Path(services.lectures_dir)
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / f"{_safe_name(lecture.title)}__{fingerprint(lecture)}{path.suffix.lower()}"
    if not saved.exists():
        shutil.copyfile(path, saved)
    return _open(session, lecture, services)


def open_saved_lecture(session: Session, file_name: str | None, services: Services = DEFAULT) -> Session:
    """Open a lecture from the saved list. Only names from that list are accepted."""
    choices = dict((name, title) for title, name in saved_lectures(services))
    if file_name not in choices:
        return _say(session, "Pick a saved lecture from the list.", error=True)
    try:
        lecture = load_lecture(Path(services.lectures_dir) / file_name, title=choices[file_name])
    except LectureError as exc:
        return _say(session, str(exc), error=True)
    return _open(session, lecture, services)


# ----- starting rounds ----------------------------------------------------------------

def _start(session: Session, topic: Topic, mode: str, services: Services,
           missed: list[str] | None = None) -> Session:
    """Ask the AI for a board on this topic and start a new round with it."""
    try:
        board = generate_board(session.lecture, ask=services.ask, topic=topic, missed=missed)
    except (BoardError, AIError) as exc:
        return _say(session, str(exc), error=True)
    session.game, session.recorded = Game(board, services.ask, mode=mode), False
    _reset_effects(session)
    how = "Pick answers from the options" if mode == "mcq" else "Type your guesses"
    return _say(session, f"{how}. Three strikes and the round ends.")


def start_round(session: Session, topic_name: str | None, mode: str, services: Services = DEFAULT) -> Session:
    """Play one checklist topic."""
    if session.lecture is None:
        return _say(session, "Upload or open a lecture first.", error=True)
    topic = _find_topic(session, topic_name or "")
    if topic is None:
        return _say(session, "Pick a topic from the list.", error=True)
    session.seasonal_queue = []
    return _start(session, topic, mode, services)


def start_seasonal(session: Session, mode: str, services: Services = DEFAULT) -> Session:
    """Queue the weakest played topics and start the first one."""
    if session.lecture is None:
        return _say(session, "Upload or open a lecture first.", error=True)
    with WeaknessStore(services.db_path) as store:
        weakest = store.weakest_topics(session.lecture_id, session.checklist.topics, SEASONAL_ROUNDS)
    if not weakest:
        return _say(session, "Play a few topics first, so the Seasonal Quiz knows your weak spots.", error=True)
    session.seasonal_queue, session.seasonal_mode = weakest, mode
    return next_seasonal(session, services)


def next_seasonal(session: Session, services: Services = DEFAULT) -> Session:
    """Start the next topic in the Seasonal Quiz, telling the AI what was missed before."""
    if not session.seasonal_queue:
        return _say(session, "The Seasonal Quiz is finished. Check your progress on the left.")
    topic = session.seasonal_queue.pop(0)
    with WeaknessStore(services.db_path) as store:
        missed = store.missed_before(session.lecture_id, topic.name)
    _start(session, topic, session.seasonal_mode, services, missed=missed)
    if not session.is_error:
        left = len(session.seasonal_queue)
        _say(session, f"Seasonal Quiz: {topic.name}. {left} more topic{'s' if left != 1 else ''} after this. "
                      + session.message)
    return session


# ----- playing ------------------------------------------------------------------------

def _after(session: Session, result: GuessResult, services: Services) -> Session:
    """Turn a game result into screen effects and a message; save the round when it ends."""
    game = session.game
    if result.outcome == "correct" and result.answer is not None:
        session.just_revealed = game.board.answers.index(result.answer)
    session.just_struck = result.outcome == "wrong"
    how = f" (matched by {result.how})" if result.how in ("alias", "typo", "judge") else ""
    _say(session, result.message + how, error=result.outcome in ("error", "invalid"))

    if game.is_over and not session.recorded:
        with WeaknessStore(services.db_path) as store:
            store.record_round(session.lecture_id, game)
            mastery = store.mastery(session.lecture_id, game.board.topic)
        session.recorded = True
        ending = "You found every answer!" if game.won else "Round over."
        after = " Press Next for the next Seasonal round." if session.seasonal_queue else ""
        _say(session, f"{result.message} {ending} Final score {game.score}. "
                      f"Your mastery of {game.board.topic} is now {mastery:.0%}.{after}")
    return session


def _no_game(session: Session) -> Session | None:
    """Return an error message if no round has been started yet."""
    if session.game is None:
        return _say(session, "Start a round first.", error=True)
    return None


def submit_guess(session: Session, text: str, services: Services = DEFAULT) -> Session:
    """Open-ended mode: check a typed guess."""
    _reset_effects(session)
    return _no_game(session) or _after(session, session.game.guess(text or ""), services)


def submit_pick(session: Session, option: str | None, services: Services = DEFAULT) -> Session:
    """Multiple-choice mode: check a picked option."""
    _reset_effects(session)
    if _no_game(session):
        return session
    if not option:
        return _say(session, "Pick one of the options first.", error=True)
    return _after(session, session.game.pick(option), services)


def ask_clue(session: Session, tile: str | int | None, services: Services = DEFAULT) -> Session:
    """Show the clue for a tile, which halves that tile's points."""
    _reset_effects(session)
    if _no_game(session):
        return session
    if tile is None or not str(tile).strip().isdigit():
        return _say(session, "Choose which tile you want a clue for.", error=True)
    return _after(session, session.game.use_clue(int(tile)), services)


def run_safely(action: Callable[..., Session], session: Session | None, *args) -> Session:
    """Run a page action; if an unexpected bug happens, say exactly what failed instead of crashing.

    Expected problems (bad file, AI down, invalid board) are already handled inside each action.
    This is the last line of defence for bugs nobody has found yet: the page shows which action
    failed and the error, and the full traceback is printed in the terminal for debugging.
    """
    session = session or Session()
    try:
        return action(session, *args)
    except Exception as exc:                        # noqa: BLE001 - deliberate last-resort catch
        traceback.print_exc()
        name = action.__name__.strip("_").replace("_", " ")
        return _say(session, f"Something unexpected went wrong in '{name}': {type(exc).__name__}: {exc}. "
                             "The game is still running; please try again. Full details are in the terminal.",
                    error=True)


# ----- what the controls should offer ---------------------------------------------------

def topic_names(session: Session) -> list[str]:
    """Names of the checklist topics, for the topic dropdown."""
    return [t.name for t in session.checklist.topics] if session.checklist else []


def mcq_options(session: Session) -> list[str]:
    """Options still available to pick in multiple-choice mode."""
    game = session.game
    return game.remaining_options() if game and game.mode == "mcq" and not game.is_over else []


def clue_tiles(session: Session) -> list[str]:
    """Tile numbers that can still get a clue: hidden, not clued yet, and with a clue written."""
    game = session.game
    if game is None or game.is_over:
        return []
    return [str(i + 1) for i in game.hidden if i not in game.clued and game.board.answers[i].clue]


def is_playing(session: Session) -> bool:
    """True while a round is in progress."""
    return session.game is not None and not session.game.is_over


# ----- drawing ------------------------------------------------------------------------

e = html.escape


def render_message(session: Session) -> str:
    """Draw the message bar as HTML (the text is escaped)."""
    kind = "cc-msg cc-msg-error" if session.is_error else "cc-msg"
    return f'<div class="{kind}">{e(session.message)}</div>'


def render_progress(session: Session, services: Services = DEFAULT) -> str:
    """The checklist: status icon, topic, pages, mastery bar and rounds played."""
    if session.checklist is None:
        return '<div class="cc-empty">No lecture loaded yet.</div>'
    with WeaknessStore(services.db_path) as store:
        progress = store.topic_progress(session.lecture_id, session.checklist.topics)
    rows = []
    for topic, item in zip(session.checklist.topics, progress):
        width = 0 if item.mastery is None else round(item.mastery * 100)
        rows.append(
            f'<li class="cc-topic-row cc-status-{item.status}">'
            f'<span class="cc-icon">{e(item.icon)}</span>'
            f'<span class="cc-topic-name">{e(topic.name)}<small>{e(topic.pages_label)}</small></span>'
            f'<span class="cc-bar"><span style="width:{width}%"></span></span>'
            f'<span class="cc-pct">{e(item.label)}</span></li>')
    return (f'<div class="cc-progress"><div class="cc-lecture">{e(session.lecture.title)}</div>'
            f'<ul>{"".join(rows)}</ul>'
            '<div class="cc-legend">○ not played · ✗ weak · ~ needs review · ✓ mastered</div></div>')


def render_board(session: Session) -> str:
    """The game board: question, tiles, score and strikes, plus the answers you missed at the end."""
    game = session.game
    if game is None:
        return ('<div class="cc-stage cc-idle"><div class="cc-logo">CRAM<span>CLASH</span></div>'
                '<p>Pick a topic and a mode, then press Play.</p></div>')

    over = game.is_over
    tiles = []
    for i, answer in enumerate(game.board.answers):
        classes = ["cc-tile"]
        if i in game.revealed:
            classes.append("cc-revealed")
            body = (f'<span class="cc-text">{e(answer.text)}</span>'
                    f'<span class="cc-pts">{game.tile_points(i)}</span>')
        elif over:
            classes.append("cc-missed")
            body = (f'<span class="cc-text">{e(answer.text)}</span>'
                    f'<span class="cc-pts">{answer.points}</span>')
        elif i in game.clued:
            classes.append("cc-clued")
            body = f'<span class="cc-clue">{e(answer.clue)}</span><span class="cc-pts">½</span>'
        else:
            body = '<span class="cc-hidden"></span>'
        if i == session.just_revealed:
            classes.append("cc-flip")
        tiles.append(f'<div class="{" ".join(classes)}"><span class="cc-num">{i + 1}</span>{body}</div>')

    strikes = "".join(f'<span class="cc-x{" cc-on" if n < game.strikes else ""}">✕</span>'
                      for n in range(MAX_STRIKES))
    big_x = '<div class="cc-bigx">✕</div>' if session.just_struck else ""

    review = ""
    if over and game.missed_answers():
        items = "".join(f"<li><b>{e(a.text)}</b> <small>page {a.page}</small><br>{e(a.explanation)}</li>"
                        for a in game.missed_answers())
        review = f'<div class="cc-review"><h4>Review these</h4><ul>{items}</ul></div>'

    mode = "Multiple choice" if game.mode == "mcq" else "Open-ended"
    return (f'<div class="cc-stage">{big_x}'
            f'<div class="cc-topic">{e(game.board.topic)} · {mode}</div>'
            f'<div class="cc-question">{e(game.board.question)}</div>'
            f'<div class="cc-board" style="--rows:{(len(tiles) + 1) // 2}">{"".join(tiles)}</div>'
            f'<div class="cc-scorebar"><div class="cc-score">SCORE <b>{game.score}</b></div>'
            f'<div class="cc-strikes">{strikes}</div></div>{review}</div>')
