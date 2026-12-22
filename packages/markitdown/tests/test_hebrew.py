"""Hebrew text: right-to-left reading order and legacy charsets."""

import io
import os
import unicodedata

import pptx
import pytest
from pptx.util import Inches

from markitdown import MarkItDown, StreamInfo
from markitdown._charset import detect_charset
from markitdown.converter_utils._rtl import (
    bracket_score,
    is_mostly_hebrew,
    normalize_hebrew,
    visual_to_logical,
)

TEST_FILES_DIR = os.path.join(os.path.dirname(__file__), "test_files")

# The PDF fixtures and the .docx hold this content. Text in a PDF is stored as
# drawn, so the PDFs exercise what a producer does with it.
LEASE = 'הסכם שכירות מיום 15/03/2024 בין הצדדים (להלן: "ההסכם"), אשר נחתם בתל אביב.'
PROJECT = "הפרויקט משתמש ב-Microsoft Word וב-Python 3.12 לצורך עיבוד 25% מהקבצים (ראו סעיף 4.2)."
POINTED = "שָׁלוֹם עוֹלָם – טקסט מנוקד."
TABLE = [
    ["שם", "תפקיד", "עיר", "שכר"],
    ["דנה כהן", "מנהלת מוצר", "תל אביב", "12,500"],
    ["יוסי לוי", "מפתח Python", "חיפה", "9,800"],
    ["רות (רותי) מזרחי", "מעצבת", "ירושלים", "11,000"],
]


@pytest.fixture(scope="module")
def markitdown() -> MarkItDown:
    return MarkItDown()


def _convert(markitdown: MarkItDown, name: str) -> str:
    return markitdown.convert(os.path.join(TEST_FILES_DIR, name)).markdown


def _table_rows(markdown: str) -> list[list[str]]:
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in markdown.splitlines()
        if line.startswith("|")
    ]
    return [row for row in rows if any(cell.strip("- ") for cell in row)]


# --- Bidirectional text ---


@pytest.mark.parametrize(
    "visual, logical",
    [
        ("םולש", "שלום"),
        (".15/03/2024 םוימ םכסה", "הסכם מיום 15/03/2024."),
        ("Python 3.12-בו Microsoft Word-ב", "ב-Microsoft Word וב-Python 3.12"),
        ("(4.2 ףיעס) 25% החנה", "הנחה 25% (סעיף 4.2)"),
        ("שדח (AWS) תוריש", "שירות (AWS) חדש"),
        ("בוט Word (docx) ץבוק", "קובץ Word (docx) טוב"),
        ("2021 - 2020 םינש", "שנים 2020 - 2021"),
        ("050-1234567 ןופלט", "טלפון 050-1234567"),
        ('ח"ש 1,234.56 / ₪100', '₪100 / 1,234.56 ש"ח'),
        ("ןושאר טירפ .1", "1. פריט ראשון"),
        ("", ""),
    ],
)
def test_visual_to_logical(visual: str, logical: str) -> None:
    assert visual_to_logical(visual) == logical


def test_visual_to_logical_hebrew_phrase_in_english_line() -> None:
    assert (
        visual_to_logical("The words (םלוע םולש) mean hello world.", rtl=False)
        == "The words (שלום עולם) mean hello world."
    )


def test_visual_to_logical_keeps_marks_with_their_letter() -> None:
    assert visual_to_logical(["ם", "וֹ", "ל", "שָׁ"]) == "שָׁלוֹם"


def test_bracket_score_tells_shapes_from_characters() -> None:
    # The same line, "הערה (אם יש)", recorded in each of the two ways.
    assert bracket_score("(שי םא) הרעה") < 0
    assert bracket_score(")שי םא( הרעה") > 0
    # A list marker has no matching bracket.
    assert bracket_score("(שי םא) הרעה (א") < 0


def test_hebrew_helpers() -> None:
    assert normalize_hebrew("\ufb2a\ufb35") == "ש\u05c1ו\u05bc"
    assert is_mostly_hebrew("שלום AWS")
    assert not is_mostly_hebrew("Hello שלום")
    assert not is_mostly_hebrew("123")


# --- PDF ---


@pytest.mark.parametrize(
    "name", ["hebrew_ruled_table.pdf", "hebrew_borderless_table.pdf"]
)
def test_pdf_hebrew_text_and_table(markitdown: MarkItDown, name: str) -> None:
    markdown = _convert(markitdown, name)
    lines = markdown.splitlines()
    assert lines[0] == "דוח רבעוני"
    assert LEASE in lines
    assert PROJECT in lines
    assert _table_rows(markdown) == TABLE


def test_pdf_hebrew_points(markitdown: MarkItDown) -> None:
    # Points on one letter have no order on the page, so compare canonically.
    markdown = _convert(markitdown, "hebrew_ruled_table.pdf")
    lines = unicodedata.normalize("NFD", markdown).splitlines()
    assert unicodedata.normalize("NFD", POINTED) in lines


def test_pdf_hebrew_with_logical_brackets(markitdown: MarkItDown) -> None:
    """LibreOffice records brackets as characters instead of drawn shapes."""
    markdown = _convert(markitdown, "hebrew_libreoffice.pdf")
    assert LEASE in markdown.splitlines()
    # The final sentence wraps onto a second line.
    assert PROJECT in markdown.replace("\n", " ")
    assert _table_rows(markdown) == TABLE


def test_pdf_hebrew_columns_are_read_from_the_right(markitdown: MarkItDown) -> None:
    markdown = _convert(markitdown, "hebrew_columns.pdf")
    body = markdown.split("\n", 1)[1].replace("\n", " ")
    text = " ".join([LEASE, PROJECT] * 4)
    assert markdown.startswith("מאמר\n")
    assert " ".join(body.split()) == f"{text} {text}"


# --- Office ---


def test_docx_hebrew(markitdown: MarkItDown) -> None:
    markdown = _convert(markitdown, "hebrew.docx")
    lines = markdown.splitlines()
    assert "# דוח רבעוני" in lines
    assert {LEASE, PROJECT, POINTED, "* פריט ראשון"} <= set(lines)
    assert _table_rows(markdown) == TABLE


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("עמודה שנייה", "עמודה ראשונה", ["עמודה ראשונה", "עמודה שנייה"]),
        ("First column", "Second column", ["First column", "Second column"]),
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_pptx_side_by_side_shapes(
    markitdown: MarkItDown, left: str, right: str, expected: list[str], grouped: bool
) -> None:
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    shapes = slide.shapes.add_group_shape().shapes if grouped else slide.shapes
    for x, text in ((1, left), (6, right)):
        box = shapes.add_textbox(Inches(x), Inches(2), Inches(3), Inches(1))
        box.text_frame.text = text
    stream = io.BytesIO()
    presentation.save(stream)
    stream.seek(0)

    markdown = markitdown.convert(stream).markdown
    assert [
        line for line in markdown.splitlines() if "column" in line or "עמ" in line
    ] == expected


# --- Legacy charsets ---


@pytest.mark.parametrize("charset", ["cp1255", "iso8859_8", "utf-8"])
@pytest.mark.parametrize(
    "text",
    [
        "שלום עולם",
        "דנה כהן\nיוסי לוי",
        "רשימת קניות: חלב, לחם, ביצים",
        "פגישה עם הלקוח ביום ראשון בשעה 10:00",
    ],
)
def test_short_hebrew_text(markitdown: MarkItDown, text: str, charset: str) -> None:
    result = markitdown.convert_stream(
        io.BytesIO(text.encode(charset)), stream_info=StreamInfo(extension=".txt")
    )
    assert result.markdown == text


def test_short_hebrew_csv(markitdown: MarkItDown) -> None:
    result = markitdown.convert_stream(
        io.BytesIO("שם,תפקיד,עיר\nדנה,מנהלת,חיפה\n".encode("cp1255")),
        stream_info=StreamInfo(extension=".csv"),
    )
    assert _table_rows(result.markdown) == [
        ["שם", "תפקיד", "עיר"],
        ["דנה", "מנהלת", "חיפה"],
    ]


@pytest.mark.parametrize(
    "text, charset",
    [
        ("все люди рождаются свободными и равными", "cp1251"),
        ("привет мир, как дела", "cp1251"),
        ("όλοι οι άνθρωποι γεννιούνται ελεύθεροι", "cp1253"),
        ("un café très agréable à côté", "cp1252"),
        ("שלום עולם", "utf-16"),
    ],
)
def test_other_text_is_not_taken_for_legacy_hebrew(text: str, charset: str) -> None:
    assert detect_charset(text.encode(charset)) != "cp1255"
