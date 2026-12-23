"""Local OCR of images and scanned PDF pages with Tesseract."""

import io
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pypdfium2
import pytest
from PIL import Image, ImageDraw

import markitdown.converter_utils._ocr as ocr_module
from markitdown import (
    FileConversionException,
    MarkItDown,
    MissingDependencyException,
    StreamInfo,
    UnsupportedFormatException,
)
from markitdown.__main__ import main
from markitdown.converter_utils._ocr import (
    TesseractOCR,
    _add_missed,
    _find_tesseract,
    _join_words,
    _parse_tsv,
    _prefer_main_script,
    _prepare,
    _render_table,
    _render_text,
    _Word,
)

TEST_FILES_DIR = Path(__file__).parent / "test_files"
HEBREW_IMAGE = TEST_FILES_DIR / "hebrew_ocr.png"


def _has_tesseract() -> bool:
    try:
        TesseractOCR()
        return True
    except MissingDependencyException:
        return False


needs_tesseract = pytest.mark.skipif(
    not _has_tesseract(), reason="Tesseract with Hebrew and English is not installed"
)


def _word(text: str, x0: int, x1: int, top: int = 0, **kwargs: Any) -> _Word:
    line = kwargs.pop("line", (1, 1, 1))
    return _Word(
        text=text,
        confidence=kwargs.pop("confidence", 90),
        x0=x0,
        x1=x1,
        top=top,
        bottom=top + 20,
        block=line[0],
        paragraph=line[:2],
        line=line,
        number=kwargs.pop("number", 1),
    )


# --- Arranging recognized words (no Tesseract needed) ---


def test_parse_tsv_cleans_words() -> None:
    header = "level page_num block_num par_num line_num word_num left top width height conf text"
    rows = [
        "4 1 1 1 1 0 0 0 90 20 -1 ",
        "5 1 1 1 1 1 60 0 30 20 91.5 \u200eשלום\u200f",
        "5 1 1 1 1 2 40 0 10 20 80 4.2(",
        '5 1 1 1 1 3 30 0 10 20 80 ש"ח',
        "5 1 1 1 1 4 20 0 5 20 80 |",
        "5 1 1 1 1 5 10 0 5 20 3 noise",
    ]
    tsv = "\n".join(line.replace(" ", "\t") for line in [header, *rows])
    assert [w.text for w in _parse_tsv(tsv)] == ["שלום", "4.2)", 'ש"ח']


def test_prefer_main_script_only_replaces_confident_words() -> None:
    words = [
        _word("WR", 0, 20, confidence=77),
        _word("Python", 30, 80, confidence=93),
    ]
    alternatives = [
        _word("אשר", 0, 20, confidence=93),
        _word("חסועק", 30, 80, confidence=58),
    ]
    _prefer_main_script(words, alternatives, hebrew=True)
    assert [w.text for w in words] == ["אשר", "Python"]


def test_prefer_main_script_in_english_document() -> None:
    words = [_word("חו", 0, 20, confidence=70)]
    _prefer_main_script(words, [_word("in", 0, 20)], hebrew=False)
    assert words[0].text == "in"


def test_join_words_right_to_left() -> None:
    words = [
        _word("Python", 0, 50),
        _word("3.12", 60, 90),
        _word("של", 100, 120),
        _word("גרסה", 130, 170),
    ]
    assert _join_words(words, rtl=True) == "גרסה של Python 3.12"


def test_add_missed_only_adds_uncovered_words() -> None:
    words = [_word("שלום", 100, 150), _word("סוף", 100, 150, 80, line=(2, 1, 1))]
    sparse = [
        _word("שלום", 101, 149),
        _word("חדש", 100, 150, 40, line=(2, 1, 1)),
        _word("רעש", 100, 150, 120, confidence=30),
    ]
    _add_missed(words, sparse)
    assert _render_text(words, rtl=True) == "שלום\n\nחדש\n\nסוף"


def test_render_table_reads_columns_from_the_right() -> None:
    rows = [["שם", "עיר", "שכר"], ["דנה", "חיפה", "12,500"], ["רות", "לוד", "9,800"]]
    words = [
        _word(text, 700 - 200 * column, 760 - 200 * column, 40 * row, line=(row, 1, 1))
        for row, cells in enumerate(rows, 1)
        for column, text in enumerate(cells)
    ]
    table = _render_table(words, 800, rtl=True)
    assert table is not None
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in table.splitlines()]
    assert [cells[0], *cells[2:]] == rows


def test_prepare_removes_rulings_and_keeps_solid_areas() -> None:
    image = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.line((50, 100, 750, 100), fill="black", width=2)
    draw.line((400, 50, 400, 300), fill="black", width=2)
    draw.rectangle((100, 400, 700, 500), fill="black")
    prepared = _prepare(image)
    assert prepared.getpixel((200, 100)) == 255
    assert prepared.getpixel((400, 200)) == 255
    assert prepared.getpixel((400, 100)) == 255
    assert prepared.getpixel((400, 450)) == 0


# --- Configuration ---


def test_find_tesseract_ignores_current_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planted = tmp_path / ("tesseract.exe" if os.name == "nt" else "tesseract")
    planted.write_bytes(b"")
    planted.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", ".")
    assert _find_tesseract() != str(planted)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert _find_tesseract() == str(planted)


def test_missing_tesseract_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("TESSERACT_PATH", raising=False)
    monkeypatch.setattr(ocr_module, "_find_tesseract", lambda: None)
    with pytest.raises(MissingDependencyException, match="conda install"):
        MarkItDown(enable_ocr=True)
    monkeypatch.setattr("sys.argv", ["markitdown", "--ocr", str(HEBREW_IMAGE)])
    with pytest.raises(SystemExit):
        main()
    assert "conda install" in capsys.readouterr().out


class _FakeOCR:
    def __init__(self, text: str = "טקסט סרוק") -> None:
        self.text = text
        self.pages = 0

    def read_image(self, image: Any) -> str:
        self.pages += 1
        if not self.text:
            raise RuntimeError("engine failed")
        return self.text


def _scanned_pdf() -> bytes:
    with io.BytesIO() as output, Image.open(HEBREW_IMAGE) as image:
        image.convert("RGB").save(output, format="PDF", resolution=192)
        return output.getvalue()


def test_pdf_reads_only_scanned_pages() -> None:
    document = pypdfium2.PdfDocument.new()
    document.import_pages(
        pypdfium2.PdfDocument(TEST_FILES_DIR / "hebrew_ruled_table.pdf")
    )
    document.import_pages(pypdfium2.PdfDocument(_scanned_pdf()))
    stream = io.BytesIO()
    document.save(stream)
    stream.seek(0)

    ocr = _FakeOCR()
    markdown = MarkItDown().convert_stream(stream, local_ocr=ocr).markdown
    assert ocr.pages == 1
    assert "מנהלת מוצר" in markdown
    assert markdown.endswith("טקסט סרוק")


def test_pdf_ocr_failure_is_not_hidden() -> None:
    with pytest.raises(FileConversionException, match="OCR failed on page 1"):
        MarkItDown().convert_stream(io.BytesIO(_scanned_pdf()), local_ocr=_FakeOCR(""))


def test_more_image_formats_only_with_ocr() -> None:
    stream = io.BytesIO()
    Image.new("L", (50, 50), 255).save(stream, format="BMP")
    stream.seek(0)
    with pytest.raises(UnsupportedFormatException):
        MarkItDown().convert_stream(stream, stream_info=StreamInfo(extension=".bmp"))


# --- With Tesseract ---


def _assert_hebrew_content(markdown: str) -> None:
    text = " ".join(markdown.split())
    assert "חוזה שכירות" in text
    assert "הסכם שכירות מיום 15/03/2024 בין הצדדים" in text
    assert "050-1234567" in text
    assert "| דנה כהן | מנהלת מוצר | תל אביב | 12,500 |" in text
    assert "| רות מזרחי | מעצבת | ירושלים | 11,000 |" in text


@needs_tesseract
def test_ocr_image() -> None:
    _assert_hebrew_content(MarkItDown(enable_ocr=True).convert(HEBREW_IMAGE).markdown)


@needs_tesseract
def test_ocr_scanned_pdf() -> None:
    markitdown = MarkItDown(enable_ocr=True)
    result = markitdown.convert_stream(io.BytesIO(_scanned_pdf()))
    _assert_hebrew_content(result.markdown)


@needs_tesseract
def test_ocr_sideways_tiff_pages() -> None:
    stream = io.BytesIO()
    with Image.open(HEBREW_IMAGE) as image:
        page = image.convert("L")
    page.rotate(90, expand=True).save(
        stream, format="TIFF", save_all=True, append_images=[page]
    )
    stream.seek(0)
    markdown = MarkItDown(enable_ocr=True).convert_stream(stream).markdown
    assert markdown.count("חוזה שכירות") == 2


@needs_tesseract
def test_ocr_cli() -> None:
    command = shutil.which("markitdown")
    assert command is not None
    result = subprocess.run(
        [command, "--ocr", str(HEBREW_IMAGE)], capture_output=True, check=True
    )
    _assert_hebrew_content(result.stdout.decode("utf-8"))


@needs_tesseract
def test_ocr_missing_language() -> None:
    with pytest.raises(MissingDependencyException, match="no language data for: xyz"):
        TesseractOCR(languages="heb+xyz")
