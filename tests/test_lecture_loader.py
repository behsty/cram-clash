"""Tests for reading lecture files (PDF, .txt, .md) and rejecting unusable ones."""

import pytest
from pypdf import PdfWriter

from src.lecture_loader import MAX_CHARS, Lecture, LectureError, load_lecture

LONG_TEXT = "Enzymes are proteins that speed up chemical reactions in living cells. " * 5


def make_pdf(path, page_texts):
    """Write a tiny PDF with one line of real, selectable text on each page."""
    n = len(page_texts)
    page_ids = [4 + 2 * i for i in range(n)]
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(page_texts):
        content = f"BT /F1 10 Tf 40 720 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>")
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out.encode("latin-1")))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(out.encode("latin-1"))


def test_pdf_pages_are_kept_separately(tmp_path):
    """Input: a 2-page PDF. Expected: 2 pages, each with its own text."""
    pdf = tmp_path / "Enzymes_Week_3.pdf"
    make_pdf(pdf, ["Page one about temperature. " * 6, "Page two about pH levels. " * 6])
    lecture = load_lecture(pdf)
    assert lecture.page_count == 2
    assert "temperature" in lecture.pages[0] and "pH" in lecture.pages[1]
    assert lecture.title == "Enzymes Week 3"


def test_prompt_text_has_page_markers():
    """Pages are labelled [Page N] so the AI can cite where answers come from."""
    text = Lecture("t", ["first", "second"]).to_prompt_text()
    assert "[Page 1]\nfirst" in text and "[Page 2]\nsecond" in text


def test_scanned_pdf_without_text_rejected(tmp_path):
    """Input: a PDF with only blank (image-like) pages. Expected: clear 'no readable text' error."""
    pdf = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(pdf, "wb") as handle:
        writer.write(handle)
    with pytest.raises(LectureError, match="No readable text"):
        load_lecture(pdf)


def test_text_file_loads_as_one_page(tmp_path):
    """Input: a .txt file. Expected: one page containing the text."""
    txt = tmp_path / "notes.txt"
    txt.write_text(LONG_TEXT, encoding="utf-8")
    lecture = load_lecture(txt)
    assert lecture.page_count == 1 and "Enzymes" in lecture.pages[0]


def test_form_feed_splits_text_into_pages(tmp_path):
    """A form-feed character in a text file starts a new page."""
    md = tmp_path / "notes.md"
    md.write_text(LONG_TEXT + "\f" + LONG_TEXT, encoding="utf-8")
    assert load_lecture(md).page_count == 2


@pytest.mark.parametrize("name, content, message", [
    ("slides.pptx", "x", "Unsupported file type"),
    ("tiny.txt", "too short", "too little text"),
    ("huge.txt", "a" * (MAX_CHARS + 1), "too long"),
])
def test_unusable_files_rejected(tmp_path, name, content, message):
    """Wrong type, too little text and too much text each give a clear message."""
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LectureError, match=message):
        load_lecture(path)


def test_damaged_pdf_rejected(tmp_path):
    """Input: a file named .pdf that is not really a PDF. Expected: clear error, no crash."""
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"this is not a pdf")
    with pytest.raises(LectureError):
        load_lecture(pdf)


def test_headers_and_footers_removed(tmp_path):
    """A line on most pages (lecturer name, course title) is dropped; real content stays."""
    pages = [f"Topic {n} explained with an example about dice and coins.\nDr Tan\nWeek 3: Sets"
             for n in range(1, 6)]
    pages[1] += "\nDefinition"          # only on 2 of 5 pages, so it is content and must stay
    pages[3] += "\nDefinition"
    file = tmp_path / "lecture.txt"
    file.write_text("\f".join(pages * 2), encoding="utf-8")
    lecture = load_lecture(file)
    text = lecture.to_prompt_text()
    assert "Dr Tan" not in text and "Week 3: Sets" not in text
    assert "Topic 1 explained" in text and "Definition" in text
    assert lecture.page_count == 10


def test_short_lecture_keeps_repeated_lines(tmp_path):
    """With fewer than 3 pages there is no real header/footer pattern, so nothing is removed."""
    body = "Bayes rule links conditional probabilities in both directions. " * 3
    file = tmp_path / "short.txt"
    file.write_text(f"{body}\nKey idea\f{body}\nKey idea", encoding="utf-8")
    assert "Key idea" in load_lecture(file).to_prompt_text()
