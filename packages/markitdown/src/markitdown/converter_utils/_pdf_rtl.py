"""Reading order for PDF pages that contain Hebrew.

The generic extraction paths read glyphs from left to right, or in the order the
producer happened to draw them. Here lines are rebuilt from glyph positions, put
in logical order, and then arranged from right to left when the page is Hebrew.
"""

import unicodedata
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Callable, Optional

from .._pdf_limits import PdfTextParts
from ._rtl import (
    bracket_score,
    count_hebrew,
    has_hebrew,
    is_mostly_hebrew,
    normalize_hebrew,
    visual_to_logical,
)

# Finding ruled tables compares every pair of lines, so skip dense drawings.
_MAX_RULING_EDGES = 10_000

# Gaps relative to the font size: one that separates words, and a wider one that
# separates cells or columns.
_WORD_GAP = 0.2
_WORD_GAP_WITH_SPACES = 0.5  # On lines that also contain space characters
_SEGMENT_GAP = 1.0

# Distance between lines, relative to their height, that starts a paragraph.
_PARAGRAPH_PITCH = 1.8


@dataclass
class _Segment:
    """A piece of a line with no wide gap inside, from left to right."""

    x0: float
    x1: float
    top: float
    bottom: float
    clusters: list[str]
    text: str = ""

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class _Direction:
    rtl: bool
    mirror: bool

    def resolve(self, clusters: list[str]) -> str:
        visual = "".join(clusters)
        if has_hebrew(visual):
            # A line of a Hebrew page may hold mostly Latin text, such as names.
            rtl = is_mostly_hebrew(visual, 0.15 if self.rtl else 0.5)
        elif any(unicodedata.bidirectional(c) == "L" for c in visual):
            # A Latin line is left to right, unless its final punctuation is
            # on the left, as it is within a right-to-left paragraph.
            stripped = visual.strip()
            rtl = self.rtl and stripped[0] in ".,:;?!" and stripped[-1] not in ".,:;?!"
        else:
            rtl = self.rtl
        text = visual_to_logical(clusters, rtl=rtl, mirror=self.mirror)
        return " ".join(text.split())


@dataclass
class _Line:
    middle: float
    chars: list[dict] = field(default_factory=list)


def _build_lines(chars: list[dict]) -> list[list[_Segment]]:
    """Group glyphs into lines from top to bottom, split at wide gaps."""
    lines: list[_Line] = []
    for char in sorted(chars, key=lambda c: (c["top"] + c["bottom"]) / 2):
        middle = (char["top"] + char["bottom"]) / 2
        tolerance = 0.35 * (char["bottom"] - char["top"])
        if not lines or middle - lines[-1].middle > tolerance:
            lines.append(_Line(middle))
        lines[-1].chars.append(char)
    return [segments for line in lines if (segments := _split_line(line.chars))]


def _split_line(chars: list[dict]) -> list[_Segment]:
    marks: list[dict] = []
    spaces: list[float] = []
    bases: list[dict] = []
    for char in chars:
        text = char["text"]
        if not text.strip():
            spaces.append((char["x0"] + char["x1"]) / 2)
        elif all(unicodedata.combining(c) for c in text):
            marks.append(char)
        else:
            bases.append(char)
    if not bases:
        return []
    bases.sort(key=lambda c: (c["x0"], c["x1"]))
    spaces.sort()

    # Hebrew points are separate glyphs, drawn over the letter they belong to.
    clusters = [normalize_hebrew(char["text"]) for char in bases]
    # Attach them in canonical order, since their positions do not define one.
    for mark in sorted(marks, key=lambda c: unicodedata.combining(c["text"][0])):
        center = (mark["x0"] + mark["x1"]) / 2
        nearest = min(
            range(len(bases)),
            key=lambda i: (
                max(bases[i]["x0"] - center, center - bases[i]["x1"], 0),
                abs((bases[i]["x0"] + bases[i]["x1"]) / 2 - center),
            ),
        )
        clusters[nearest] += mark["text"]

    word_gap = _WORD_GAP_WITH_SPACES if spaces else _WORD_GAP
    segments: list[_Segment] = []
    space_index = 0
    for char, cluster in zip(bases, clusters):
        previous = segments[-1] if segments else None
        gap = char["x0"] - previous.x1 if previous else 0.0
        size = char["bottom"] - char["top"]
        has_space = False
        while space_index < len(spaces) and spaces[space_index] < char["x0"]:
            has_space = previous is not None and spaces[space_index] > previous.x0
            space_index += 1
        if previous is None or gap > _SEGMENT_GAP * size:
            segments.append(
                _Segment(char["x0"], char["x1"], char["top"], char["bottom"], [cluster])
            )
            continue
        if has_space or gap > word_gap * size:
            previous.clusters.append(" ")
        previous.clusters.append(cluster)
        previous.x1 = max(previous.x1, char["x1"])
        previous.top = min(previous.top, char["top"])
        previous.bottom = max(previous.bottom, char["bottom"])
    return segments


def _resolve(lines: list[list[_Segment]], direction: _Direction) -> None:
    for line in lines:
        for segment in line:
            segment.text = direction.resolve(segment.clusters)


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|")


def _chars_in(chars: list[dict], box: tuple) -> list[dict]:
    x0, top, x1, bottom = box
    return [
        char
        for char in chars
        if x0 <= (char["x0"] + char["x1"]) / 2 < x1
        and top <= (char["top"] + char["bottom"]) / 2 < bottom
    ]


@dataclass
class _RuledTable:
    """A table drawn with ruling lines, with the glyphs found in each cell."""

    bbox: tuple
    rows: list[list[list[dict]]]


def _ruled_tables(page: Any, chars: list[dict]) -> list[_RuledTable]:
    """Find tables drawn with ruling lines, from top to bottom."""
    if len(page.edges) > _MAX_RULING_EDGES:
        return []
    tables = []
    for table in page.find_tables():
        inside = _chars_in(chars, table.bbox)
        rows = []
        for row in table.rows:
            row_chars = _chars_in(inside, row.bbox)
            rows.append(
                [
                    _chars_in(row_chars, box) if box is not None else []
                    for box in row.cells
                ]
            )
        # A frame or a page decoration can also look like a grid of cells.
        filled_rows = sum(any(row) for row in rows)
        filled_columns = sum(any(column) for column in zip(*rows))
        if filled_rows >= 2 and filled_columns >= 2:
            tables.append(_RuledTable(table.bbox, rows))
    return sorted(tables, key=lambda table: table.bbox[1])


def _render_ruled_table(
    table: _RuledTable, direction: _Direction, output: PdfTextParts
) -> None:
    for number, row in enumerate(table.rows):
        cells = [
            _escape_cell(
                " ".join(_line_text(line, direction) for line in _build_lines(chars))
            )
            for chars in row
        ]
        if direction.rtl:
            cells.reverse()
        output.append("| " + " | ".join(cells) + " |")
        if number == 0:
            output.append("| " + " | ".join(["---"] * len(cells)) + " |")


def _line_text(line: list[_Segment], direction: _Direction) -> str:
    """Resolve a whole line at once, so that wide gaps do not split phrases."""
    clusters: list[str] = []
    for segment in line:
        if clusters:
            clusters.append(" ")
        clusters.extend(segment.clusters)
    return direction.resolve(clusters)


def _starts_paragraph(previous: list[_Segment], line: list[_Segment]) -> bool:
    """Whether the space above a line is wider than ordinary line spacing."""
    height = max(s.bottom - s.top for s in previous + line)
    return line[0].middle - previous[0].middle > _PARAGRAPH_PITCH * height


def _find_columns(
    lines: list[list[_Segment]],
) -> Optional[tuple[int, int, float]]:
    """Find the longest run of lines that a gutter divides into two columns."""
    edges = sorted({round(segment.x0) for line in lines for segment in line})
    best: Optional[tuple[int, int, float]] = None
    for edge in edges:
        start = 0
        for index in range(len(lines) + 1):
            crosses = index == len(lines) or any(
                segment.x0 < edge - 1 and segment.x1 > edge - 8
                for segment in lines[index]
            )
            if not crosses:
                continue
            run = _trim_columns(lines, start, index, edge)
            if run and (best is None or run[1] - run[0] > best[1] - best[0]):
                best = (run[0], run[1], edge)
            start = index + 1
    return best


def _trim_columns(
    lines: list[list[_Segment]], start: int, end: int, edge: float
) -> Optional[tuple[int, int]]:
    """Reduce a run to where both columns have text, and require prose in each."""
    left = [i for i in range(start, end) if any(s.x0 < edge - 1 for s in lines[i])]
    right = [i for i in range(start, end) if any(s.x0 >= edge - 1 for s in lines[i])]
    if len(left) < 3 or len(right) < 3:
        return None
    start = max(min(left[0], right[0]), max(left[0], right[0]) - 1)
    # The last column on a page may be shorter. Follow the longer one down while
    # its lines stay as close together as the rest.
    shared_end = min(left[-1], right[-1]) + 1
    heights = [lines[i][0].middle - lines[i - 1][0].middle for i in range(1, end)]
    limit = 2.5 * median(heights) if heights else 0
    while (
        shared_end < end
        and lines[shared_end][0].middle - lines[shared_end - 1][0].middle <= limit
    ):
        shared_end += 1
    for column in (left, right):
        lengths = [
            sum(
                len(s.clusters)
                for s in lines[i]
                if (s.x0 < edge - 1) == (column is left)
            )
            for i in column
            if start <= i < shared_end
        ]
        if len(lengths) < 3 or median(lengths) < 15:
            return None
    return start, shared_end


def _render_prose(
    lines: list[list[_Segment]], direction: _Direction, output: PdfTextParts
) -> None:
    """Write lines, reading side-by-side columns one after the other."""
    found = _find_columns(lines) if len(lines) >= 3 else None
    if found is None:
        for number, line in enumerate(lines):
            if number > 0 and _starts_paragraph(lines[number - 1], line):
                output.append("")
            output.append(_line_text(line, direction))
        return
    start, end, edge = found
    left, right = [], []
    for line in lines[start:end]:
        left.append([s for s in line if s.x0 < edge - 1])
        right.append([s for s in line if s.x0 >= edge - 1])
    columns = [right, left] if direction.rtl else [left, right]
    _render_prose(lines[:start], direction, output)
    for column in columns:
        _render_prose([line for line in column if line], direction, output)
    _render_prose(lines[end:], direction, output)


def _render_lines(
    page: Any,
    lines: list[list[_Segment]],
    direction: _Direction,
    extract_form: Callable[[Any, list[dict]], Optional[str]],
    output: PdfTextParts,
) -> None:
    """Write lines as borderless tables when they are aligned, or as prose."""
    if not lines:
        return
    _resolve(lines, direction)
    # Column detection relies on where cells start. In a right-to-left table that
    # is their right edge, so hand over the page's mirror image.
    words = [
        {
            "text": segment.text,
            "x0": page.width - segment.x1 if direction.rtl else segment.x0,
            "x1": page.width - segment.x0 if direction.rtl else segment.x1,
            "top": line[0].middle,
        }
        for line in lines
        for segment in line
    ]
    form = extract_form(page, words)
    if form is not None:
        output.append(form)
    else:
        _render_prose(lines, direction, output)


def extract_hebrew_page(
    page: Any, extract_form: Callable[[Any, list[dict]], Optional[str]]
) -> Optional[str]:
    """Extract a page in reading order, or return None if it has no Hebrew.

    ``extract_form`` renders positioned words as a borderless table, or returns
    None when they are not arranged as one.
    """
    if not any(has_hebrew(char["text"]) for char in page.chars):
        return None
    chars = [char for char in page.chars if char["upright"]]
    text = "".join(char["text"] for char in chars)
    if not count_hebrew(text):
        return None

    lines = _build_lines(chars)
    brackets = sum(
        bracket_score([c for segment in line for c in segment.clusters])
        for line in lines
        if any(has_hebrew(c) for segment in line for c in segment.clusters)
    )
    direction = _Direction(rtl=is_mostly_hebrew(text), mirror=brackets <= 0)

    output = PdfTextParts(separator="\n")
    remaining = chars
    for table in _ruled_tables(page, chars):
        # Text that a row's cells do not cover stays with the lines around it.
        inside = {id(char) for row in table.rows for cell in row for char in cell}
        above: list[dict] = []
        below: list[dict] = []
        for char in remaining:
            if id(char) not in inside:
                middle = (char["top"] + char["bottom"]) / 2
                (above if middle < table.bbox[1] else below).append(char)
        _render_lines(page, _build_lines(above), direction, extract_form, output)
        if output.parts:
            output.append("")
        _render_ruled_table(table, direction, output)
        output.append("")
        remaining = below
    _render_lines(page, _build_lines(remaining), direction, extract_form, output)

    # Keep rotated text, such as a stamp in the margin, as the parser reads it.
    if len(chars) < len(page.chars):
        rotated = page.filter(
            lambda item: item["object_type"] != "char" or not item["upright"]
        ).extract_text()
        if rotated and rotated.strip():
            output.append(rotated.strip())
    return output.join().strip()
