"""PDF page probing: native text vs scanned detection, rendering, blank pages.

Uses PyMuPDF only (already available, already proven against this corpus
per DEV-3/DEV-4). No OCR happens here; this module decides whether OCR is
needed per page and hands back a rendered image when it is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pymupdf
from PIL import Image

from . import config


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


def probe_page(doc: pymupdf.Document, page_number: int) -> PageProbeResult:
    """Inspect one physical page (1-based) without OCR."""
    page = doc[page_number - 1]
    native_text = page.get_text("text") or ""
    native_char_count = len(native_text.strip())

    pix = page.get_pixmap(dpi=config.RENDER_DPI)
    ink_ratio = _ink_ratio(pix)
    is_blank = ink_ratio < config.BLANK_PAGE_INK_RATIO_THRESHOLD and native_char_count == 0

    return PageProbeResult(
        page_number=page_number,
        width=pix.width,
        height=pix.height,
        native_text=native_text,
        native_char_count=native_char_count,
        is_native_usable=native_char_count >= config.NATIVE_TEXT_MIN_CHARS,
        is_blank=is_blank,
        ink_ratio=ink_ratio,
        rotation=page.rotation,
    )


def render_page_image(doc: pymupdf.Document, page_number: int, dpi: Optional[int] = None) -> Image.Image:
    """Render a physical page (1-based) to a PIL image at the configured DPI."""
    page = doc[page_number - 1]
    pix = page.get_pixmap(dpi=dpi or config.RENDER_DPI)
    mode = "RGB" if pix.n >= 3 else "L"
    return Image.frombytes(mode, (pix.width, pix.height), pix.samples)


def open_document(filepath: str) -> pymupdf.Document:
    return pymupdf.open(filepath)
