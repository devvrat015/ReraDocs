"""PDF page probing: native text vs scanned detection, rendering, blank pages.

Uses PyMuPDF only (already available, already proven against this corpus
per DEV-3/DEV-4). No OCR happens here; this module decides whether OCR is
needed per page and hands back a rendered image when it is.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import pymupdf
from PIL import Image

from . import config
from .ocr import Word


@dataclass
class PageProbeResult:
    page_number: int  # 1-based, physical
    width: int
    height: int
    native_text: str
    native_char_count: int
    is_native_usable: bool
    is_blank: bool
    ink_ratio: float
    rotation: int


def _ink_ratio(pix: pymupdf.Pixmap) -> float:
    """Rough fraction of non-background pixels, used for blank-page detection."""
    img = Image.frombytes("RGB" if pix.n >= 3 else "L", (pix.width, pix.height), pix.samples)
    gray = img.convert("L")
    hist = gray.histogram()
    total = pix.width * pix.height
    if total == 0:
        return 0.0
    # Treat near-white pixels (>=245) as background/blank.
    background = sum(hist[245:256])
    ink_pixels = total - background
    return ink_pixels / total


def _render_dpi(page: pymupdf.Page) -> int:
    long_side = max(page.rect.width, page.rect.height)
    return min(config.RENDER_DPI, int(config.MAX_RENDER_LONG_SIDE * 72 / long_side))


def _is_scan(page: pymupdf.Page) -> bool:
    """True when the page is a picture of paper.

    Scanners often lay their own OCR text over the picture. That text is not
    the document's, so such a page is read like any other scan.
    """
    page_area = page.rect.get_area()
    pictured = sum(min(pymupdf.Rect(image["bbox"]).get_area(), page_area)
                   for image in page.get_image_info())
    return pictured >= 0.8 * page_area


def _is_scrambled(text: str) -> bool:
    """True when the page looks right but its built-in text is gibberish, as
    happens with a wrongly encoded font. Such a page is read by OCR."""
    marks = re.sub(r"\s", "", text)
    plain = len(re.findall(r"[A-Za-z0-9\u0900-\u097f,.]", marks))
    return plain < config.NATIVE_TEXT_MIN_PLAIN_SHARE * len(marks)


def probe_page(doc: pymupdf.Document, page_number: int) -> PageProbeResult:
    """Inspect one physical page (1-based) without OCR."""
    page = doc[page_number - 1]
    native_text = page.get_text("text") or ""
    native_char_count = len(native_text.strip())

    pix = page.get_pixmap(dpi=_render_dpi(page))
    ink_ratio = _ink_ratio(pix)
    is_blank = ink_ratio < config.BLANK_PAGE_INK_RATIO_THRESHOLD and native_char_count == 0

    return PageProbeResult(
        page_number=page_number,
        width=pix.width,
        height=pix.height,
        native_text=native_text,
        native_char_count=native_char_count,
        is_native_usable=native_char_count >= config.NATIVE_TEXT_MIN_CHARS
                         and not _is_scan(page) and not _is_scrambled(native_text),
        is_blank=is_blank,
        ink_ratio=ink_ratio,
        rotation=page.rotation,
    )


def render_page_image(doc: pymupdf.Document, page_number: int, dpi: Optional[int] = None) -> Image.Image:
    """Render a physical page (1-based) to a PIL image at the configured DPI."""
    page = doc[page_number - 1]
    pix = page.get_pixmap(dpi=dpi or _render_dpi(page))
    mode = "RGB" if pix.n >= 3 else "L"
    return Image.frombytes(mode, (pix.width, pix.height), pix.samples)


def render_scan(doc: pymupdf.Document, page_number: int) -> Image.Image:
    """A scanned page for OCR, at the configured DPI.

    A coarse scan (72 to 150 DPI is common) is taken at its own resolution and
    enlarged smoothly; rendering it straight to 300 DPI breaks up its digits."""
    page = doc[page_number - 1]
    dpi = _render_dpi(page)
    widths = [image["width"] / (pymupdf.Rect(image["bbox"]).width or 1) * 72 for image in page.get_image_info()
              if pymupdf.Rect(image["bbox"]).get_area() >= 0.8 * page.rect.get_area()]
    own = round(max(widths)) if widths else dpi
    if own >= 0.75 * dpi:
        return render_page_image(doc, page_number)
    small = render_page_image(doc, page_number, max(own, 60))
    scale = dpi / max(own, 60)
    return small.resize((round(small.width * scale), round(small.height * scale)), Image.LANCZOS)


def native_words(doc: pymupdf.Document, page_number: int) -> list[Word]:
    """The words of a computer-made page, placed where the rendered image has them."""
    page = doc[page_number - 1]
    to_pixels = page.rotation_matrix * pymupdf.Matrix(_render_dpi(page) / 72, _render_dpi(page) / 72)
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        box = pymupdf.Rect(x0, y0, x1, y1) * to_pixels
        words.append(Word(text=text, confidence=100.0, x0=round(box.x0), y0=round(box.y0),
                          x1=round(box.x1), y1=round(box.y1)))
    return words


def open_document(filepath: str) -> pymupdf.Document:
    return pymupdf.open(filepath)
