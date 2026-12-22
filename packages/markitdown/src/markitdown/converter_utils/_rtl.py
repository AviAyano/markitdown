"""Hebrew text direction helpers.

PDF pages store glyphs at positions, so reading them from left to right yields
Hebrew in *visual* order: reversed, with embedded numbers and Latin text the
right way round. ``visual_to_logical`` restores the order in which the text is
read and typed. It is a practical inverse of the Unicode Bidirectional Algorithm
(UAX #9) for lines that mix Hebrew, Latin text, and numbers.
"""

import re
import unicodedata
from typing import Sequence

_HEBREW = re.compile(r"[\u0590-\u05ff\ufb1d-\ufb4f]")
_HEBREW_PRESENTATION = re.compile(r"[\ufb1d-\ufb4f]+")

# UAX #9 number tokens: one separator joins digits, and signs such as % or a
# currency symbol stick to the number they touch.
_NUMBER_SEPARATORS = frozenset("+-/,.:\u00a0")
_NUMBER_TERMINATORS = frozenset("#$%°+-\u00a2\u00a3\u00a5\u20aa\u20ac\u2030")

_OPENING = "([{<«"
_CLOSING = ")]}>»"
_BRACKETS = frozenset(_OPENING + _CLOSING)
_MIRROR = str.maketrans(_OPENING + _CLOSING, _CLOSING + _OPENING)


def count_hebrew(text: str) -> int:
    """Count the Hebrew letters in text."""
    return sum(1 for c in text if _HEBREW.match(c) and c.isalpha())


def has_hebrew(text: str) -> bool:
    return _HEBREW.search(text) is not None


def is_mostly_hebrew(text: str, share: float = 0.5) -> bool:
    """Whether Hebrew makes up at least ``share`` of the letters in text."""
    hebrew = count_hebrew(text)
    return hebrew > 0 and hebrew >= share * sum(1 for c in text if c.isalpha())


def normalize_hebrew(text: str) -> str:
    """Replace Hebrew presentation forms with ordinary letters and points."""
    return _HEBREW_PRESENTATION.sub(
        lambda match: unicodedata.normalize("NFKC", match.group()), text
    )


def _kind(cluster: str) -> str:
    """Classify a cluster as R (Hebrew), L (other letters), N (digit), or -."""
    if has_hebrew(cluster):
        return "R"
    for char in cluster:
        direction = unicodedata.bidirectional(char)
        if direction == "L":
            return "L"
        if direction == "EN":
            return "N"
    return "-"


def _number_spans(
    clusters: Sequence[str], kinds: Sequence[str], start: int, end: int
) -> list[tuple[int, int]]:
    """Find the numbers in clusters[start:end], with their signs."""
    spans = []
    i = start
    while i < end:
        if kinds[i] != "N":
            i += 1
            continue
        first = i
        while i < end and (
            kinds[i] == "N"
            or (
                clusters[i] in _NUMBER_SEPARATORS
                and i + 1 < end
                and kinds[i + 1] == "N"
            )
        ):
            i += 1
        # "%" and currency symbols belong to the number. "+" and "-" are only
        # part of it between digits, which the loop above has handled.
        while (
            first > start
            and clusters[first - 1] in _NUMBER_TERMINATORS
            and clusters[first - 1] not in "+-"
        ):
            first -= 1
        while (
            i < end and clusters[i] in _NUMBER_TERMINATORS and clusters[i] not in "+-"
        ):
            i += 1
        spans.append((first, i))
    return spans


def _ltr_spans(clusters: Sequence[str], kinds: Sequence[str]) -> list[tuple[int, int]]:
    """Find the parts of a right-to-left line that read from left to right."""
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(clusters):
        if kinds[i] == "R":
            i += 1
            continue
        end = i
        while end < len(clusters) and kinds[end] != "R":
            end += 1
        strong = [j for j in range(i, end) if kinds[j] in "LN"]
        if any(kinds[j] == "L" for j in strong):
            # Latin text absorbs the numbers and punctuation inside it, and a
            # bracket that closes one opened inside it: "Word (docx)".
            first, last = strong[0], strong[-1] + 1
            depth = 0
            for cluster in clusters[first:last]:
                depth += (cluster in _OPENING) - (cluster in _CLOSING)
            while depth > 0 and last < end and clusters[last] in _CLOSING:
                last += 1
                depth -= 1
            while depth < 0 and first > i and clusters[first - 1] in _OPENING:
                first -= 1
                depth += 1
            spans.append((first, last))
        else:
            spans.extend(_number_spans(clusters, kinds, i, end))
        i = end
    return spans


def _reverse(clusters: Sequence[str]) -> tuple[list[str], list[bool]]:
    """Reorder a right-to-left line; also flag clusters read right to left."""
    kinds = [_kind(cluster) for cluster in clusters]
    result: list[str] = []
    is_rtl: list[bool] = []
    position = len(clusters)
    for start, end in reversed(_ltr_spans(clusters, kinds)):
        result.extend(reversed(clusters[end:position]))
        is_rtl.extend([True] * (position - end))
        result.extend(clusters[start:end])
        is_rtl.extend([False] * (end - start))
        position = start
    result.extend(reversed(clusters[:position]))
    is_rtl.extend([True] * position)
    return result, is_rtl


def bracket_score(clusters: Sequence[str]) -> int:
    """Score how well a line's brackets face the right way in logical order.

    Brackets are mirrored in right-to-left text. Some PDF producers record the
    shape that is drawn and others the logical character. A positive score over
    a page means the characters are already logical; a negative one, that they
    are shapes and must be mirrored.

    An opening bracket normally follows a space and touches the next word, and a
    closing one the reverse. Unlike matching pairs, this also holds for list
    markers such as "1)" and for brackets that continue on the next line.
    """
    result, is_rtl = _reverse(clusters)
    score = 0
    for i, (cluster, rtl) in enumerate(zip(result, is_rtl)):
        if not rtl or cluster not in _BRACKETS:
            continue
        open_before = i == 0 or result[i - 1].isspace()
        open_after = i + 1 == len(result) or result[i + 1].isspace()
        if open_before != open_after:
            score += 1 if open_before == (cluster in _OPENING) else -1
    return score


def visual_to_logical(
    clusters: Sequence[str], *, rtl: bool = True, mirror: bool = True
) -> str:
    """Convert one line from visual (left-to-right) to logical order.

    Args:
        clusters: The line's characters from left to right, each with any
            combining marks that belong to it. A plain string also works.
        rtl: Whether the line as a whole reads from right to left. Otherwise only
            the Hebrew phrases inside it are reordered.
        mirror: Whether brackets are recorded as drawn, and need mirroring.
    """
    if rtl:
        result, is_rtl = _reverse(clusters)
        if mirror:
            result = [
                cluster.translate(_MIRROR) if flag else cluster
                for cluster, flag in zip(result, is_rtl)
            ]
        return "".join(result)

    kinds = [_kind(cluster) for cluster in clusters]
    parts: list[str] = []
    i = 0
    while i < len(clusters):
        if kinds[i] != "R":
            parts.append(clusters[i])
            i += 1
            continue
        # A Hebrew phrase runs to the last Hebrew letter before any Latin one.
        end = i + 1
        j = end
        while j < len(clusters) and kinds[j] != "L":
            j += 1
            if kinds[j - 1] == "R":
                end = j
        parts.append(visual_to_logical(clusters[i:end], mirror=mirror))
        i = end
    return "".join(parts)
