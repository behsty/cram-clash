"""Read a lecture file (PDF, .txt or .md) into text, page by page.

Page numbers are kept so the AI can point the player to where each answer comes from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}
MAX_CHARS = 400_000      # about 100,000 tokens: keeps each request fast and cheap
MIN_CHARS = 200          # less than this is not enough material for a board
REPEAT_SHARE = 0.6       # a line on 60%+ of pages is a header/footer, not content


class LectureError(ValueError):
    """A lecture file that cannot be used, with a message that is safe to show to the player."""


@dataclass
class Lecture:
    """The text of one lecture, split into pages (page 1 is pages[0])."""

    title: str
    pages: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        """Number of pages in the lecture."""
        return len(self.pages)

    def to_prompt_text(self) -> str:
        """The whole lecture, with [Page N] markers so the AI can cite page numbers."""
        return self.pages_text(1, self.page_count)

    def pages_text(self, first: int, last: int) -> str:
        """Only pages first..last (kept inside the lecture), with their real [Page N] numbers."""
        first, last = max(1, first), min(self.page_count, last)
        return "\n\n".join(f"[Page {number}]\n{self.pages[number - 1]}"
                           for number in range(first, last + 1) if self.pages[number - 1])


def _clean(text: str) -> str:
    """Tidy extracted text: remove repeated spaces and extra blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _remove_repeated_lines(pages: list[str]) -> list[str]:
    """Drop headers and footers: lines that appear on most pages (e.g. the lecturer's name or course title).

    They add nothing for the AI, make every request bigger, and could even end up as "answers".
    Only done for lectures with 3+ pages, so a short file is never stripped of real content.
    """
    if len(pages) < 3:
        return pages
    counts: dict[str, int] = {}
    for page in pages:
        for line in {line.strip() for line in page.splitlines() if line.strip()}:
            counts[line] = counts.get(line, 0) + 1
    repeated = {line for line, count in counts.items() if count >= REPEAT_SHARE * len(pages)}
    if not repeated:
        return pages
    return [_clean("\n".join(line for line in page.splitlines() if line.strip() not in repeated))
            for page in pages]

def _read_pdf(path: Path) -> list[str]:
    """Extract the text of every page in a PDF."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise LectureError("This PDF is password-protected. Please upload an unlocked copy.")
        return [_clean(page.extract_text() or "") for page in reader.pages]
    except LectureError:
        raise
    except (PdfReadError, ValueError, OSError):
        raise LectureError("This PDF could not be read. It may be damaged; try exporting it again.") from None


def _read_text(path: Path) -> list[str]:
    """Read a .txt or .md file. Form-feed characters (\\f), if present, separate pages."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise LectureError("This text file is not UTF-8 encoded. Please save it as UTF-8.") from None
    return [_clean(part) for part in raw.split("\f")]


def load_lecture(path: str | Path, title: str | None = None) -> Lecture:
    """Load and check a lecture file, raising LectureError with a clear message if it can't be used."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise LectureError(f"Unsupported file type {suffix or '(none)'!r}. Please upload a PDF, .txt or .md file.")
    if not path.is_file():
        raise LectureError("The lecture file could not be found.")

    pages = _remove_repeated_lines(_read_pdf(path) if suffix == ".pdf" else _read_text(path))
    total = sum(len(page) for page in pages)
    if total < MIN_CHARS:
        if suffix == ".pdf":
            raise LectureError("No readable text was found in this PDF. It may be scanned images; "
                               "try a PDF with selectable text.")
        raise LectureError("This file has too little text to make a quiz from.")
    if total > MAX_CHARS:
        raise LectureError(f"This lecture is too long ({total:,} characters; the limit is {MAX_CHARS:,}). "
                           "Please upload a shorter section.")
    return Lecture(title=title or path.stem.replace("_", " "), pages=pages)
