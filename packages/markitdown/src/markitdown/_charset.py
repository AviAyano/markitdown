"""Charset detection, with a correction for short legacy Hebrew text."""

import re
from typing import Optional

from charset_normalizer import from_bytes

HEBREW_CHARSET = "cp1255"
_HEBREW_CODECS = {"cp1255", "iso8859_8", "cp424", "cp856", "cp862"}

# Windows-1255 and ISO-8859-8 share the same positions for the Hebrew letters.
_HEBREW_WORD = re.compile(rb"[\xe0-\xfa]{2,}")
_FINAL_LETTERS = "ךםןףץ".encode(HEBREW_CHARSET)
_FINAL_BEFORE_LETTER = re.compile(rb"[" + _FINAL_LETTERS + rb"][\xe0-\xfa]")
# Anything here is not plain Hebrew: control bytes (UTF-16, binary), the letters
# that Cyrillic, Greek, or Latin code pages keep outside the Hebrew range, or an
# accented letter within a Latin word.
_NOT_HEBREW = re.compile(
    rb"[\x00-\x08\x0e-\x1f\xc0-\xdf\xfb-\xff]"
    rb"|[A-Za-z][\xe0-\xfa]|[\xe0-\xfa][A-Za-z]"
)


def _is_legacy_hebrew(data: bytes) -> bool:
    """Recognize Hebrew written in Windows-1255 or ISO-8859-8.

    The Hebrew letters occupy the same bytes as lowercase Cyrillic letters. Five
    of them are final forms, which only end words, while the Cyrillic letters in
    those positions are common everywhere. That separates the two reliably
    even in text too short for a statistical detector.
    """
    if _NOT_HEBREW.search(data) or _FINAL_BEFORE_LETTER.search(data):
        return False
    words = _HEBREW_WORD.findall(data)
    finals = sum(word[-1] in _FINAL_LETTERS for word in words)
    return finals >= 2 or (finals == 1 and sum(map(len, words)) >= 12)


def detect_charset(data: bytes) -> Optional[str]:
    """Guess the charset of text, or return None when there is no good guess."""
    detected = from_bytes(data).best()
    encoding = None if detected is None else detected.encoding
    if encoding in _HEBREW_CODECS or encoding in ("ascii", "utf_8"):
        return encoding
    return HEBREW_CHARSET if _is_legacy_hebrew(data) else encoding


def decode_text(data: bytes) -> str:
    """Decode text whose charset is unknown."""
    if _is_legacy_hebrew(data):
        try:
            return data.decode(HEBREW_CHARSET)
        except UnicodeDecodeError:
            pass
    detected = from_bytes(data).best()
    return (
        str(detected) if detected is not None else data.decode("utf-8", errors="ignore")
    )
