"""The topic checklist: what a lecture covers, made by the AI once and saved.

The AI proposes the topics; this module checks them (4-12 topics, real page ranges,
no duplicate names, key terms present) before the game uses them. A checklist is saved in
data/checklists/ under a fingerprint of the lecture's text, so the same lecture never
needs a second AI call, even if the file is renamed. An edited lecture gets a new checklist.

Boards are then made one topic at a time from that topic's pages only, and weaknesses
are saved under these fixed topic names (step 4).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.ai_client import ask_ai
from src.board import BoardError, extract_json, normalise
from src.lecture_loader import Lecture
from src.prompts import CHECKLIST_SYSTEM_PROMPT, make_checklist_prompt

MIN_TOPICS, MAX_TOPICS = 4, 12
MIN_TERMS, MAX_TERMS = 2, 6
MAX_ATTEMPTS = 2            # first try + one retry
CHECKLIST_DIR = Path(__file__).resolve().parent.parent / "data" / "checklists"


class ChecklistError(ValueError):
    """The AI's checklist broke a rule (or could not be made after retrying)."""


@dataclass(frozen=True)
class Topic:
    """One topic the lecture covers."""

    name: str
    first_page: int
    last_page: int
    key_terms: tuple[str, ...] = ()

    @property
    def pages_label(self) -> str:
        """'p. 3-9', or 'p. 3' for a single page."""
        if self.first_page == self.last_page:
            return f"p. {self.first_page}"
        return f"p. {self.first_page}-{self.last_page}"


@dataclass
class Checklist:
    """All topics of one lecture, in lecture order."""

    lecture_title: str
    topics: list[Topic] = field(default_factory=list)


def _whole_number(value: object) -> bool:
    """True for real integers (not True/False, which Python also counts as numbers)."""
    return isinstance(value, int) and not isinstance(value, bool)


def parse_checklist(reply: str, page_count: int) -> list[Topic]:
    """Check a checklist reply (or saved file) against every rule and return its topics."""
    try:
        data = extract_json(reply)
    except BoardError as exc:
        raise ChecklistError(str(exc)) from None

    raw_topics = data.get("topics")
    if not isinstance(raw_topics, list) or not MIN_TOPICS <= len(raw_topics) <= MAX_TOPICS:
        raise ChecklistError(f"the checklist must have {MIN_TOPICS} to {MAX_TOPICS} topics")

    topics, seen = [], set()
    for number, item in enumerate(raw_topics, start=1):
        where = f"topic {number}"
        if not isinstance(item, dict):
            raise ChecklistError(f"{where} must be a JSON object")

        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 60:
            raise ChecklistError(f"{where} needs a 'name' of 1 to 60 characters")
        name = name.strip()
        if normalise(name) in seen:
            raise ChecklistError(f"{where} ({name!r}) appears more than once")
        seen.add(normalise(name))

        pages = item.get("pages")
        if (not isinstance(pages, list) or len(pages) != 2 or not all(_whole_number(p) for p in pages)
                or not 1 <= pages[0] <= pages[1] <= page_count):
            raise ChecklistError(f"{where} has pages {pages!r}; it needs [first, last] "
                                 f"within pages 1 to {page_count}")

        raw_terms = item.get("key_terms")
        if not isinstance(raw_terms, list) or not all(isinstance(t, str) for t in raw_terms):
            raise ChecklistError(f"{where} 'key_terms' must be a list of strings")
        terms = [t.strip() for t in raw_terms if t.strip()][:MAX_TERMS]
        if len(terms) < MIN_TERMS:
            raise ChecklistError(f"{where} needs at least {MIN_TERMS} key terms")

        topics.append(Topic(name, pages[0], pages[1], tuple(terms)))

    topics.sort(key=lambda t: (t.first_page, t.last_page))
    return topics


def build_checklist(lecture: Lecture, ask: Callable[..., str] = ask_ai) -> Checklist:
    """Ask the AI for the checklist and return it once it passes every check (one retry allowed)."""
    prompt = make_checklist_prompt(lecture.title, lecture.to_prompt_text())
    last_error = None
    for _ in range(MAX_ATTEMPTS):
        reply = ask(CHECKLIST_SYSTEM_PROMPT, prompt, effort="medium", max_tokens=6000)
        try:
            return Checklist(lecture.title, parse_checklist(reply, lecture.page_count))
        except ChecklistError as exc:
            last_error = exc
            prompt = (prompt + f"\n\nYour previous checklist was rejected because {exc}. "
                      "Fix this and reply again with ONLY the JSON object.")
    raise ChecklistError(f"The AI could not make a valid topic checklist ({last_error}). Please try again.")


def fingerprint(lecture: Lecture) -> str:
    """A short ID made from the lecture's text: same text -> same ID, whatever the file is called."""
    return hashlib.sha256(json.dumps(lecture.pages).encode("utf-8")).hexdigest()[:16]


def _to_json(checklist: Checklist) -> str:
    """Save in the same format the AI uses, so loading can reuse the same checks."""
    return json.dumps({"lecture_title": checklist.lecture_title,
                       "topics": [{"name": t.name, "pages": [t.first_page, t.last_page],
                                   "key_terms": list(t.key_terms)} for t in checklist.topics]},
                      indent=2, ensure_ascii=False)


def load_or_build_checklist(lecture: Lecture, ask: Callable[..., str] = ask_ai,
                            folder: Path = CHECKLIST_DIR) -> Checklist:
    """Load this lecture's saved checklist, or make one with the AI and save it."""
    path = Path(folder) / f"{fingerprint(lecture)}.json"
    if path.is_file():
        try:
            return Checklist(lecture.title, parse_checklist(path.read_text(encoding="utf-8"),
                                                            lecture.page_count))
        except (ChecklistError, OSError, UnicodeDecodeError):
            pass                                    # damaged or outdated file: make a new one

    checklist = build_checklist(lecture, ask)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(_to_json(checklist), encoding="utf-8")
        os.replace(temp, path)                      # never leaves a half-written file
    except OSError:
        pass                                        # saving is a bonus; the game still works
    return checklist
