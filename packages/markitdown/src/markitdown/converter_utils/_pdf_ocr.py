"""OCR for PDF pages that are scans."""

import io
from contextlib import closing
from typing import Any, Optional

import pypdfium2

from .._exceptions import MarkItDownException, ResourceLimitExceeded
from ._ocr import MAX_OCR_PIXELS, TesseractOCR

_RESOLUTION = 300

# A scan may carry a little real text, such as a page number or a fax header.
_MAX_SCAN_CHARACTERS = 100
_MIN_SCAN_COVERAGE = 0.6


class OcrError(MarkItDownException):
    """OCR of a page failed, so its text would be missing from the result."""


def _is_scan(page: Any) -> bool:
    characters = sum(1 for char in page.chars if char["text"].strip())
    if characters == 0:
        # Text may also be drawn as shapes. Skip pages that are simply blank.
        return any(
            page.objects.get(kind) for kind in ("image", "curve", "line", "rect")
        )
    if characters > _MAX_SCAN_CHARACTERS:
        return False
    # Scanners may split a page into strips, so add up the images.
    left, top, right, bottom = page.bbox
    covered = 0.0
    for image in page.images:
        width = min(image["x1"], right) - max(image["x0"], left)
        height = min(image["bottom"], bottom) - max(image["top"], top)
        covered += max(width, 0) * max(height, 0)
    return covered >= _MIN_SCAN_COVERAGE * (right - left) * (bottom - top)


def ocr_page(page: Any, pdf_bytes: io.BytesIO, ocr: TesseractOCR) -> Optional[str]:
    """Read a scanned page, or return None if it is not one or holds no text."""
    if not _is_scan(page):
        return None
    try:
        with closing(pypdfium2.PdfDocument(pdf_bytes.getvalue())) as document:
            with closing(document[page.page_number - 1]) as native_page:
                width, height = native_page.get_size()
                scale = min(
                    _RESOLUTION / 72, (MAX_OCR_PIXELS / (width * height)) ** 0.5
                )
                with closing(native_page.render(scale=scale)) as bitmap:
                    image = bitmap.to_pil().copy()
        return ocr.read_image(image) or None
    except ResourceLimitExceeded:
        raise
    except Exception as exc:
        raise OcrError(f"OCR failed on page {page.page_number}: {exc}") from exc
