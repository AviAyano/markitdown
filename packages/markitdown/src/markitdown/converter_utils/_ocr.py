"""Local OCR with the Tesseract command-line program, tuned for Hebrew.

Nothing is sent over the network. Images are cleaned up first, since Tesseract
drops table rows that touch ruling lines, and its words are then arranged with
the same table detection that is used for PDF text.
"""

import csv
import io
import os
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterator, Optional

from .._exceptions import MissingDependencyException, ResourceLimitExceeded
from ._rtl import has_hebrew, is_mostly_hebrew

_dependency_exc_info = None
try:
    import numpy as np
    from PIL import Image, ImageOps
except ImportError:
    _dependency_exc_info = sys.exc_info()

DEFAULT_OCR_LANGUAGES = "heb+eng"

# Larger images are scaled down. An A4 page at 300 DPI has 8.7 million pixels.
MAX_OCR_PIXELS = 25_000_000

# Tesseract misreads small text, as in screenshots. Enlarge words that are lower
# than the first height, in pixels, to about the second.
_SMALL_WORD_HEIGHT = 22
_GOOD_WORD_HEIGHT = 34

_INSTALL_MESSAGE = """OCR needs the Tesseract program, which was not found. To install it:

* conda (any system): conda install -c conda-forge tesseract
* Windows: https://github.com/UB-Mannheim/tesseract/wiki (select Hebrew under "Additional language data")
* Debian/Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-heb
* macOS: brew install tesseract tesseract-lang

If it is installed elsewhere, set the TESSERACT_PATH environment variable to the program's full path."""

_BIDI_CONTROLS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_OPENING = "([{"
_CLOSING = ")]}"


@dataclass
class _Word:
    text: str
    confidence: float
    x0: float
    x1: float
    top: float
    bottom: float
    block: int
    paragraph: tuple[int, int]
    line: tuple[int, int, int]
    number: int
    missed: bool = False

    @property
    def order(self) -> tuple:
        return (*self.line, self.number)

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    def overlap(self, other: "_Word") -> float:
        """The shared area, relative to the larger of the two words."""
        width = min(self.x1, other.x1) - max(self.x0, other.x0)
        height = min(self.bottom, other.bottom) - max(self.top, other.top)
        if width <= 0 or height <= 0:
            return 0.0
        return (width * height) / max(
            (w.x1 - w.x0) * (w.bottom - w.top) for w in (self, other)
        )


# --- Locating the program ---


def _find_tesseract() -> Optional[str]:
    name = "tesseract.exe" if os.name == "nt" else "tesseract"
    # Relative entries are skipped, and unlike shutil.which() on Windows the
    # current directory is not searched, so a downloaded file cannot be run.
    candidates = [Path(d) / name for d in os.get_exec_path() if os.path.isabs(d)]
    if os.name == "nt":
        # A conda environment that is used without being activated
        candidates.append(Path(sys.prefix) / "Library" / "bin" / name)
        for variable, *parts in (
            ("ProgramFiles", "Tesseract-OCR"),
            ("LOCALAPPDATA", "Programs", "Tesseract-OCR"),
        ):
            if root := os.environ.get(variable):
                candidates.append(Path(root, *parts, name))
    else:
        candidates.append(Path(sys.prefix) / "bin" / name)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _find_tessdata(executable: str) -> Optional[str]:
    """Find conda's language files, which only an activated environment points to."""
    if os.environ.get("TESSDATA_PREFIX"):
        return None
    for parent in list(Path(executable).parents)[1:3]:
        if (parent / "conda-meta").is_dir():
            tessdata = parent / "share" / "tessdata"
            return str(tessdata) if tessdata.is_dir() else None
    return None


# --- Preparing images ---


def _long_runs(dark: Any, length: int) -> Any:
    """Mark the pixels of horizontal dark runs of at least the given length."""
    height, width = dark.shape
    padded = np.zeros((height, width + 2), np.int8)
    padded[:, 1:-1] = dark
    steps = np.diff(padded, axis=1)
    rows, starts = np.nonzero(steps == 1)
    ends = np.nonzero(steps == -1)[1]
    keep = ends - starts >= length
    marks = np.zeros((height, width + 1), np.int8)
    marks[rows[keep], starts[keep]] = 1
    marks[rows[keep], ends[keep]] = -1
    return np.cumsum(marks, axis=1, dtype=np.int8)[:, :-1] > 0


def _remove_rulings(image: Any) -> Any:
    """Erase long thin lines, such as table borders, but not solid areas."""
    pixels = np.array(image)
    background = np.percentile(pixels[::4, ::4], 90)
    dark = pixels < 0.7 * background
    long_side = max(image.size)
    length = max(60, long_side // 20)
    thickness = max(6, long_side // 200)

    def vertical(mask: Any, run: int) -> Any:
        return _long_runs(mask.T, run).T

    # Widen lines by a pixel on each side before measuring them, since in a scan
    # they waver and have gaps.
    across = _long_runs(_widen(dark, axis=0), length)
    down = vertical(_widen(dark, axis=1), length)
    lines = across & ~vertical(across, thickness)
    lines |= down & ~_long_runs(down, thickness)
    if not lines.any():
        return image
    # Include the lighter pixels along the edges of each line.
    pixels[_widen(_widen(lines, axis=0), axis=1)] = background
    return Image.fromarray(pixels)


def _widen(mask: Any, axis: int) -> Any:
    return mask | np.roll(mask, 1, axis=axis) | np.roll(mask, -1, axis=axis)


def _skew_angle(image: Any) -> float:
    """Find the small rotation that best separates lines of text."""
    small = image.copy()
    small.thumbnail((1000, 1000))
    pixels = np.asarray(small)
    ink = Image.fromarray(
        np.where(pixels < 0.7 * np.percentile(pixels, 90), 255, 0).astype(np.uint8)
    )

    def score(angle: float) -> float:
        rows = np.asarray(ink.rotate(angle)).sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(rows)).sum())

    best = max((step / 2 for step in range(-10, 11)), key=score)
    best = max((best + step / 10 for step in range(-4, 5)), key=score)
    return best if abs(best) >= 0.2 and score(best) > 1.1 * score(0) else 0.0


def _prepare(image: Any) -> Any:
    """Return dark text on a white background, upright and without rulings."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGBA", rgba.size, "white")
        image.alpha_composite(rgba)
    if image.mode.startswith("I;16"):
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    image = image.convert("L")

    pixels = image.width * image.height
    if pixels > MAX_OCR_PIXELS:
        ratio = (MAX_OCR_PIXELS / pixels) ** 0.5
        image = image.resize(
            (max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))
        )
    if np.median(np.asarray(image)[::4, ::4]) < 110:
        image = ImageOps.invert(image)
    if angle := _skew_angle(image):
        background = int(np.percentile(np.asarray(image)[::4, ::4], 90))
        image = image.rotate(
            angle, Image.Resampling.BICUBIC, expand=True, fillcolor=background
        )
    return _remove_rulings(image)


# --- Arranging words ---


def _clean_word(text: str) -> str:
    text = _BIDI_CONTROLS.sub("", text).strip()
    # Brackets at the edge of a right-to-left line may come out mirrored. A word
    # cannot end with an opening bracket, nor begin with a closing one.
    if len(text) > 1 and text[-1] in _OPENING:
        text = text[:-1] + _CLOSING[_OPENING.index(text[-1])]
    if len(text) > 1 and text[0] in _CLOSING:
        text = _OPENING[_CLOSING.index(text[0])] + text[1:]
    return text


def _parse_tsv(tsv: str) -> list[_Word]:
    words = []
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5":
            continue
        text = _clean_word(row["text"] or "")
        # Specks and what is left of ruling lines are read as punctuation.
        if not text.strip("|.,:;'`_~") or (len(text) > 1 and not text.strip("-—=|~")):
            continue
        left, top = int(row["left"]), int(row["top"])
        # Drawings and photos turn into words that it is not confident about.
        if float(row["conf"]) < 20:
            continue
        block, par, line = (int(row[k]) for k in ("block_num", "par_num", "line_num"))
        words.append(
            _Word(
                text=text,
                confidence=float(row["conf"]),
                x0=left,
                x1=left + int(row["width"]),
                top=top,
                bottom=top + int(row["height"]),
                block=block,
                paragraph=(block, par),
                line=(block, par, line),
                number=int(row["word_num"]),
            )
        )
    return words


def _is_latin(text: str) -> bool:
    return not has_hebrew(text) and any(c.isalpha() for c in text)


def _prefer_main_script(
    words: list[_Word], main_words: list[_Word], hebrew: bool
) -> None:
    """Undo words that were read as similar letters of the document's other script.

    With several languages Tesseract sometimes returns "WR" for "אשר". When it
    reads only Hebrew it is confident about such words, but not about real Latin.
    The same goes for Hebrew letters in a document in English.
    """
    in_main, in_other = (has_hebrew, _is_latin) if hebrew else (_is_latin, has_hebrew)
    candidates = [w for w in main_words if in_main(w.text)]
    for word in words:
        if not in_other(word.text):
            continue
        match = max(candidates, key=word.overlap, default=None)
        if (
            match is not None
            and word.overlap(match) > 0.6
            and match.confidence >= max(60, word.confidence - 10)
        ):
            word.text, word.confidence = match.text, match.confidence


def _add_missed(words: list[_Word], sparse_words: list[_Word]) -> None:
    """Add text that page layout analysis skipped, such as part of a table.

    The sparse mode finds text anywhere, but in no particular order, so only take
    from it what is missing.
    """
    block = max(w.block for w in words) + 1
    for word in sparse_words:
        covered = any(
            w.x0 < word.x1 and word.x0 < w.x1 and w.top < word.middle < w.bottom
            for w in words
        )
        if word.confidence >= 60 and len(word.text) > 1 and not covered:
            word.block += block
            word.paragraph = (word.paragraph[0] + block, word.paragraph[1])
            word.line = (word.line[0] + block, *word.line[1:])
            word.missed = True
            words.append(word)


def _join_words(words: list[_Word], rtl: bool) -> str:
    """Join the words of one line, or of a piece of it, in reading order."""
    if not rtl:
        return " ".join(w.text for w in sorted(words, key=lambda w: w.order))
    # Tesseract orders words by its first reading of them, before any were
    # corrected, so use their positions: from the right, except within Latin.
    ordered: list[_Word] = []
    run: list[_Word] = []
    for word in sorted(words, key=lambda w: w.x1, reverse=True):
        if _is_latin(word.text):
            # A number to the right of Latin text follows it, as in "Python 3.12",
            # unless it opens the line, as a list number does.
            if not run and len(ordered) > 1 and _is_number(ordered[-1].text):
                run.append(ordered.pop())
            run.append(word)
        else:
            ordered += reversed(run)
            run = []
            ordered.append(word)
    ordered += reversed(run)
    return " ".join(w.text for w in ordered)


def _is_number(text: str) -> bool:
    return text[0].isdigit() and not any(c.isalpha() for c in text)


@dataclass
class _PageSize:
    width: float


def _render_table(words: list[_Word], width: float, rtl: bool) -> Optional[str]:
    """Render the page with Markdown tables, or return None if it has none."""
    from ..converters._pdf_converter import _extract_form_content_from_words

    height = median(w.bottom - w.top for w in words)
    # Table detection uses distances in points, for text of an ordinary size.
    scale = 10 / height

    rows: list[list[_Word]] = []
    middle = 0.0
    lines: dict[tuple, list[_Word]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    for line in sorted(lines.values(), key=lambda line: median(w.middle for w in line)):
        line_middle = median(w.middle for w in line)
        if not rows or line_middle - middle > 0.6 * height:
            rows.append([])
            middle = line_middle
        rows[-1].extend(line)

    cells = []
    table_cells = []
    for row in rows:
        segments: list[list[_Word]] = []
        end = 0.0
        for word in sorted(row, key=lambda w: w.x0):
            if not segments or word.x0 - end > 1.2 * height:
                segments.append([])
                end = word.x1
            segments[-1].append(word)
            end = max(end, word.x1)
        for segment in segments:
            x0, x1 = min(w.x0 for w in segment), max(w.x1 for w in segment)
            text = _join_words(segment, rtl)
            cells.append(
                {
                    "text": text.replace("|", "\\|"),
                    # Detection relies on where cells start, which is their right
                    # edge in a right-to-left table, so use the mirror image.
                    "x0": (width - x1 if rtl else x0) * scale,
                    "x1": (width - x0 if rtl else x1) * scale,
                    "top": median(w.middle for w in row) * scale,
                }
            )
            if len(segments) >= 3:
                table_cells.append(text)
    # Side-by-side columns of prose are also aligned, but hold longer text.
    if not table_cells or median(map(len, table_cells)) > 25:
        return None
    markdown = _extract_form_content_from_words(_PageSize(width * scale), cells)
    if markdown is None:
        return None
    grid = [
        re.split(r"(?<!\\)\|", line)[1:-1]
        for line in markdown.splitlines()
        if line.startswith("|") and line.strip("|- ")
    ]
    filled = [bool(cell.strip()) for row in grid for cell in row]
    # Labels scattered over a drawing leave most of the cells empty.
    if not filled or mean(filled) < 0.5:
        return None
    # Without blank lines around it, a table would absorb the next line of text.
    output: list[str] = []
    for text in markdown.split("\n"):
        if output and output[-1].startswith("|") != text.startswith("|"):
            output.append("")
        output.append(text)
    return "\n".join(output)


def _render_text(words: list[_Word], rtl: bool) -> str:
    """Join words in Tesseract's reading order, which handles text columns."""
    paragraphs: dict[tuple, list[_Word]] = {}
    for word in sorted(words, key=lambda w: w.order):
        paragraphs.setdefault(word.paragraph, []).append(word)

    ordered: list[list[_Word]] = []
    for paragraph in paragraphs.values():
        position = len(ordered)
        if paragraph[0].missed:
            top = min(w.top for w in paragraph)
            below = (i for i, p in enumerate(ordered) if min(w.top for w in p) > top)
            position = next(below, position)
        ordered.insert(position, paragraph)

    texts = []
    for paragraph in ordered:
        lines: dict[tuple, list[_Word]] = {}
        for word in paragraph:
            lines.setdefault(word.line, []).append(word)
        texts.append("\n".join(_join_words(line, rtl) for line in lines.values()))
    return "\n\n".join(texts)


class TesseractOCR:
    """Reads text from images with a locally installed Tesseract."""

    def __init__(
        self,
        languages: Optional[str] = None,
        tesseract_path: Optional[str] = None,
        *,
        timeout: float = 300,
    ) -> None:
        if _dependency_exc_info is not None:
            raise MissingDependencyException(
                "OCR needs additional packages. Install them with: "
                "pip install 'markitdown[ocr]'"
            ) from _dependency_exc_info[1]

        self.languages = languages or DEFAULT_OCR_LANGUAGES
        self.timeout = timeout
        executable = (
            tesseract_path or os.environ.get("TESSERACT_PATH") or _find_tesseract()
        )
        if executable is None:
            raise MissingDependencyException(_INSTALL_MESSAGE)
        self._executable = executable
        self._tessdata = _find_tessdata(executable)

        try:
            listing = self._run(["--list-langs"])
        except (OSError, RuntimeError) as exc:
            raise MissingDependencyException(
                f"Could not run Tesseract at {executable}: {exc}\n\n{_INSTALL_MESSAGE}"
            ) from exc
        self._installed = {line.strip() for line in listing.splitlines()[1:]}
        missing = [
            code for code in self.languages.split("+") if code not in self._installed
        ]
        if missing:
            raise MissingDependencyException(
                f"Tesseract at {executable} has no language data for: "
                f"{', '.join(missing)}. Download <language>.traineddata from "
                "https://github.com/tesseract-ocr/tessdata_fast into its tessdata folder."
            )

    def _run(self, arguments: list[str], data: Optional[bytes] = None) -> str:
        command = [self._executable, *arguments]
        if self._tessdata is not None:
            command += ["--tessdata-dir", self._tessdata]
        try:
            result = subprocess.run(
                command,
                input=data if data is not None else b"",
                capture_output=True,
                # Its threads barely help one page, and make it many times slower
                # when other programs are busy.
                env={"OMP_THREAD_LIMIT": "1", **os.environ},
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Tesseract did not finish within {self.timeout} seconds"
            ) from exc
        if result.returncode != 0:
            details = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Tesseract failed with exit code {result.returncode}: {details}"
            )
        return result.stdout.decode("utf-8", errors="replace")

    def _read_words(
        self, png: bytes, languages: str, *, sparse: bool = False
    ) -> list[_Word]:
        arguments = [
            "stdin",
            "stdout",
            "-l",
            languages,
            "--psm",
            "11" if sparse else "3",
        ]
        return _parse_tsv(self._run([*arguments, "-c", "tessedit_create_tsv=1"], png))

    def _rotation(self, png: bytes) -> int:
        """Detect a page that was scanned sideways or upside down."""
        if "osd" not in self._installed:
            return 0
        try:
            report = self._run(["stdin", "stdout", "--psm", "0", "-l", "osd"], png)
        except RuntimeError:  # Too little text to decide
            return 0
        match = re.search(r"^Rotate: (\d+)", report, re.MULTILINE)
        return int(match.group(1)) if match else 0

    def read_image(self, image: Any) -> str:
        """Return the text of a Pillow image as Markdown."""
        image = _prepare(image)
        png = _to_png(image)
        words = self._read_words(png, self.languages)

        if not words or mean(w.confidence for w in words) < 70:
            if rotation := self._rotation(png):
                turned = image.rotate(-rotation, expand=True)
                turned_png = _to_png(turned)
                turned_words = self._read_words(turned_png, self.languages)
                if _score(turned_words) > _score(words):
                    image, png, words = turned, turned_png, turned_words
        if not words:
            return ""

        height = median(w.bottom - w.top for w in words)
        room = (MAX_OCR_PIXELS / (image.width * image.height)) ** 0.5
        scale = min(_GOOD_WORD_HEIGHT / height, 4, room)
        if height < _SMALL_WORD_HEIGHT and scale > 1:
            larger = image.resize(
                (round(image.width * scale), round(image.height * scale)),
                Image.Resampling.BICUBIC,
            )
            larger_png = _to_png(larger)
            larger_words = self._read_words(larger_png, self.languages)
            if larger_words:
                image, png, words = larger, larger_png, larger_words

        _add_missed(words, self._read_words(png, self.languages, sparse=True))

        rtl = is_mostly_hebrew(" ".join(w.text for w in words))
        main = "heb" if rtl else "eng"
        mixed = any((_is_latin if rtl else has_hebrew)(w.text) for w in words)
        if mixed and main in self.languages.split("+") and main != self.languages:
            _prefer_main_script(words, self._read_words(png, main), hebrew=rtl)
            rtl = is_mostly_hebrew(" ".join(w.text for w in words))

        table = _render_table(words, image.width, rtl)
        return (table if table is not None else _render_text(words, rtl)).strip()

    def read_image_file(self, stream: Any) -> str:
        """Return the text of an image file, including every page of a TIFF."""
        with _bomb_guard(), Image.open(stream) as image:
            # Later frames of other formats are animations.
            frames = getattr(image, "n_frames", 1) if image.format == "TIFF" else 1
            return "\n\n".join(
                text for text in self._read_frames(image, frames) if text
            )

    def _read_frames(self, image: Any, frames: int) -> Iterator[str]:
        for frame in range(frames):
            image.seek(frame)
            yield self.read_image(image)


def _score(words: list[_Word]) -> float:
    return mean(w.confidence for w in words) if words else 0.0


def _to_png(image: Any) -> bytes:
    with io.BytesIO() as output:
        image.save(output, format="PNG", compress_level=1)
        return output.getvalue()


class _bomb_guard(warnings.catch_warnings):
    """Report images too large for Pillow to decode safely as a resource limit."""

    def __enter__(self) -> None:
        super().__enter__()
        warnings.simplefilter("error", Image.DecompressionBombWarning)

    def __exit__(self, *exc_info: Any) -> None:
        super().__exit__(*exc_info)
        if isinstance(
            exc_info[1],
            (Image.DecompressionBombWarning, Image.DecompressionBombError),
        ):
            raise ResourceLimitExceeded(
                f"Image is too large for OCR: {exc_info[1]}"
            ) from exc_info[1]
