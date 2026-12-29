"""Tesseract OCR adapter (via the `tesserocr` bindings) with light preprocessing.

Why `tesserocr` instead of shelling out to a `tesseract.exe`: this sandbox
has no outbound access to github.com/sourceforge.net, where the official
Windows installer and language packs are hosted (see
evaluation/report.md, "Environment constraints"). `tesserocr`'s Windows
wheel statically links the real libtesseract + leptonica engine, so it IS
Tesseract OCR, just invoked through its C API instead of a CLI binary.
Trained language data (eng/osd) comes from the `tessdata` / `tessdata-eng`
PyPI packages, reachable because pip only needs pypi.org/files.pythonhosted.org.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import tesserocr
from PIL import Image
from tesserocr import RIL, iterate_level

from . import config

_API: Optional["tesserocr.PyTessBaseAPI"] = None
_CELL_API: Optional["tesserocr.PyTessBaseAPI"] = None
_NUMBER_API: Optional["tesserocr.PyTessBaseAPI"] = None


class OcrNotAvailable(RuntimeError):
    pass


def _tessdata_dir() -> str:
    if config.TESSDATA_PATH is None:
        raise OcrNotAvailable(
            "No TESSDATA_PATH configured. Install the 'tessdata' and "
            "'tessdata-eng' PyPI packages, or set TESSDATA_PREFIX."
        )
    path = str(config.TESSDATA_PATH)
    return path if path.endswith(("\\", "/")) else path + "\\"


def _get_api() -> "tesserocr.PyTessBaseAPI":
    global _API
    if _API is None:
        _API = tesserocr.PyTessBaseAPI(path=_tessdata_dir(), lang=config.OCR_LANGUAGE)
    return _API


def available_languages() -> list[str]:
    try:
        _, langs = tesserocr.get_languages(path=_tessdata_dir())
        return langs
    except Exception:
        return []


def preprocess(img: Image.Image) -> Image.Image:
    """Grayscale + Otsu binarization + bounded deskew (<= 5 degrees).

    The binarized page is what ruling-line detection works on. It is *not*
    what gets recognized: see `ocr_image`.
    """
    return Image.fromarray(_page_arrays(img)[1])


def _page_arrays(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """(grayscale, binarized) page, deskewed identically so coordinates match."""
    gray = np.array(img.convert("L"))
    _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    angle = _estimate_skew(binarized)
    if abs(angle) > 5.0:
        angle = 0.0
    # The estimate above comes from the outline of all the ink, which a stray
    # mark can swing by degrees on a straight page. Where the text lines
    # clearly disagree with it, believe the text lines.
    measured = _text_line_skew(binarized)
    if abs(angle - measured) > 0.5:
        angle = measured
    if abs(angle) > 0.1:
        h, w = binarized.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        gray, binarized = (
            cv2.warpAffine(a, matrix, (w, h), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
            for a in (gray, binarized)
        )
    return gray, binarized


# Full-page pass: anything lighter than this is paper, not ink.
_PAPER_LEVEL = 225
# Cells are recognized smaller than rendered (300 DPI -> ~210): the source
# scans are ~150 DPI, and the upscaled glyph edges cost digits.
_CELL_SCALE = 0.7
# A table in very small type (rows under 25 px) needs enlarging instead. No
# one size reads every such cell, so each is read as (scale, margin) below
# and the majority wins.
_SMALL_CELL_HEIGHT = 25
_SMALL_CELL_READINGS = ((1.25, 4), (1.5, 3), (1.75, 3))


def _rule_mask(binarized: np.ndarray) -> np.ndarray:
    """Pixels belonging to table rules (long straight runs only)."""
    ink = cv2.bitwise_not(binarized)
    runs = [
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, size))
        for size in ((60, 1), (1, 60))
    ]
    return cv2.dilate(cv2.bitwise_or(*runs), np.ones((3, 3), np.uint8))


def _table_cells(rules: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of every area fully enclosed by rules and cell-sized."""
    grid = cv2.dilate(rules, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(grid), connectivity=4)
    height, width = rules.shape
    # Rectangular areas only: an L-shaped or ragged region's bounding box
    # takes in its neighbours' text, which then gets read twice.
    return [
        (int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:count]
        if 16 <= h <= height // 3 and 25 <= w <= width * 0.9 and area >= 0.85 * w * h
    ]


def _get_cell_api() -> "tesserocr.PyTessBaseAPI":
    # English only: with `mar` loaded, table digits come back as Devanagari.
    global _CELL_API
    if _CELL_API is None:
        _CELL_API = tesserocr.PyTessBaseAPI(
            path=_tessdata_dir(), lang="eng", psm=tesserocr.PSM.SINGLE_BLOCK
        )
    return _CELL_API


def read_text(binary: np.ndarray, box: tuple[int, int, int, int]) -> str:
    """Re-read a block of English text; `mar` turns some of it into Devanagari."""
    x0, y0, x1, y1 = (max(0, int(v)) for v in box)
    crop = binary[y0:y1, x0:x1]
    if crop.size == 0:
        return ""
    api = _get_cell_api()
    api.SetImage(Image.fromarray(cv2.copyMakeBorder(
        crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)))
    return (api.GetUTF8Text() or "").strip()


def read_number(binary: np.ndarray, box: tuple[int, int, int, int]) -> list[str]:
    """Re-read one numeric cell at a few sizes; the distinct readings.

    For a caller that can tell a right answer from a wrong one (a row that
    has to add up): a digit misread at one size is often right at another.
    """
    global _NUMBER_API
    if _NUMBER_API is None:
        _NUMBER_API = tesserocr.PyTessBaseAPI(
            path=_tessdata_dir(), lang="eng", psm=tesserocr.PSM.SINGLE_LINE)
        _NUMBER_API.SetVariable("tessedit_char_whitelist", "0123456789,.-")
    x0, y0, x1, y1 = (max(0, int(v)) for v in box)
    crop = binary[y0:y1, x0:x1].copy()
    if crop.size == 0 or (crop < 128).sum() < 10:
        return []
    crop[_rule_mask(crop) > 0] = 255
    readings: list[str] = []
    for scale in (0.7, 1.0, 1.4, 2.0, 1.25, 1.75):
        sized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        sized = cv2.copyMakeBorder(sized, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        _NUMBER_API.SetImage(Image.fromarray(sized))
        text = (_NUMBER_API.GetUTF8Text() or "").strip().strip(".,")
        if text and text not in readings:
            readings.append(text)
    return readings


def _read_cells(clean: np.ndarray, cells: list[tuple[int, int, int, int]]) -> list["Word"]:
    """Recognize each table cell on its own, in page coordinates."""
    words: list[Word] = []
    for x, y, w, h in cells:
        if (clean[y:y + h, x:x + w] < 200).sum() < 30:
            continue  # blank cell
        if h >= _SMALL_CELL_HEIGHT:
            words.extend(_read_cell(clean, (x, y, w, h), _CELL_SCALE, 0))
            continue
        readings = [_read_cell(clean, (x, y, w, h), scale, margin)
                    for scale, margin in _SMALL_CELL_READINGS]
        texts = [" ".join(word.text for word in reading) for reading in readings]
        best = max(range(len(readings)), key=lambda i: (
            bool(texts[i]), texts.count(texts[i]),
            sum(word.confidence for word in readings[i]) / max(len(readings[i]), 1)))
        words.extend(readings[best])
    return words


def _read_cell(clean: np.ndarray, cell: tuple[int, int, int, int],
               scale: float, margin: int) -> list["Word"]:
    """One reading of one cell, with word boxes in page coordinates."""
    x, y, w, h = cell
    pad = 20
    left, top = max(0, x - margin), max(0, y - margin)
    crop = clean[top:y + h + margin, left:x + w + margin]
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    api = _get_cell_api()
    api.SetImage(Image.fromarray(crop))
    api.Recognize()
    words = [word for word in _extract_words(api) if word.confidence >= 10]
    for word in words:
        word.x0, word.x1 = (int((v - pad) / scale) + left for v in (word.x0, word.x1))
        word.y0, word.y1 = (int((v - pad) / scale) + top for v in (word.y0, word.y1))
    return words


def _overlaps(a: "Word", b: "Word") -> bool:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    if w <= 0 or h <= 0:
        return False
    smaller = min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0))
    return smaller > 0 and w * h > 0.3 * smaller


def text_from_words(words: list["Word"]) -> str:
    """Flat page text, one visual line per line, left to right."""
    if not words:
        return ""
    # The page's typical height, not the word's own: one tall stamp or
    # signature "word" would otherwise weld neighbouring lines together.
    reach = 0.6 * float(np.median([w.y1 - w.y0 for w in words]))
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.cy):
        if lines and abs(word.cy - sum(w.cy for w in lines[-1]) / len(lines[-1])) <= reach:
            lines[-1].append(word)
        else:
            lines.append([word])
    return "\n".join(" ".join(w.text for w in sorted(line, key=lambda w: w.x0)) for line in lines)


def _text_line_skew(binary_arr: np.ndarray) -> float:
    """Rotation (degrees, within +/-5) that makes rows of text and rules sharpest."""
    ink = cv2.resize(cv2.bitwise_not(binary_arr), None, fx=0.4, fy=0.4,
                     interpolation=cv2.INTER_AREA)
    h, w = ink.shape

    def sharpness(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        profile = cv2.warpAffine(ink, matrix, (w, h), flags=cv2.INTER_NEAREST).sum(
            axis=1, dtype=np.float64)
        return float((np.diff(profile) ** 2).sum())

    return max((round(float(a), 1) for a in np.arange(-5.0, 5.05, 0.1)), key=sharpness)


def _estimate_skew(binary_arr: np.ndarray) -> float:
    ink_coords = np.column_stack(np.where(binary_arr < 128))
    if ink_coords.shape[0] < 200:
        return 0.0
    rect = cv2.minAreaRect(ink_coords.astype(np.float32))
    angle = rect[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    return float(angle)


@dataclass
class Word:
    """One recognized word with its position on the preprocessed page image.

    Coordinates are in the *preprocessed* image's pixel space (after
    binarization/deskew), so anything comparing them against the page
    image — ruling-line detection, for instance — must use the same
    preprocessed image, not the raw render.
    """
    text: str
    confidence: float
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def as_dict(self) -> dict:
        return {"t": self.text, "c": round(self.confidence, 1),
                "b": [self.x0, self.y0, self.x1, self.y1]}

    @staticmethod
    def from_dict(d: dict) -> "Word":
        x0, y0, x1, y1 = d["b"]
        return Word(text=d["t"], confidence=d["c"], x0=x0, y0=y0, x1=x1, y1=y1)


@dataclass
class OcrResult:
    text: str
    mean_confidence: float
    word_confidences: list[int] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    processing_ms: float = 0.0
    preprocessed: bool = True


def ocr_image(img: Image.Image) -> OcrResult:
    """Run Tesseract OCR on a single rendered page image.

    Three things matter on these scans, each measured against values read
    off the page by eye (24K Atria: 126 of 187 found without them, 185
    with):
      * grayscale, not binarized -- one global threshold erases faint print;
      * table rules erased -- left in, they swallow whole cells;
      * each ruled cell also read on its own, so Tesseract's page layout
        analysis cannot skip it.
    Cell readings win; the full-page pass supplies everything outside the
    grid and anything a cell reading lacked.
    """
    t0 = time.perf_counter()
    gray, binarized = _page_arrays(img)
    rules = _rule_mask(binarized)
    clean = gray.copy()
    clean[rules > 0] = 255

    api = _get_api()
    api.SetImage(Image.fromarray(np.where(clean < _PAPER_LEVEL, clean, 255).astype(np.uint8)))
    api.Recognize()
    page_words = _extract_words(api)

    words = _read_cells(clean, _table_cells(rules))
    words += [w for w in page_words if not any(_overlaps(w, c) for c in words)]

    confidences = [int(w.confidence) for w in words]
    return OcrResult(
        text=text_from_words(words),
        mean_confidence=float(np.mean(confidences)) if confidences else 0.0,
        word_confidences=confidences,
        words=words,
        processing_ms=(time.perf_counter() - t0) * 1000,
    )


def ocr_upright(img: Image.Image) -> tuple[OcrResult, int]:
    """(reading, degrees the page was turned for it: 0 or 180).

    A page that reads badly may have been scanned upside down, so it is read
    that way too. Tesseract's own orientation detector is not used: it gets
    pages full of figures wrong. Sideways scans are not handled."""
    result = ocr_image(img)
    if result.mean_confidence < config.TURN_CHECK_THRESHOLD:
        turned = ocr_image(img.rotate(180))
        if turned.words and turned.mean_confidence > result.mean_confidence + 5:
            return turned, 180
    return result, 0


def read_page(img: Image.Image) -> tuple[list[str], float, int]:
    """(readings of the page, confidence, degrees it was turned: 0 or 180).

    Every reading is the whole page's text. No single way of preparing a scan
    reads every digit: each gets some right that the others miss, so the page
    is read several ways and whoever maps the text sees them all."""
    cleaned = _cleaned(img)
    text, confidence = _read_block(cleaned[0])
    turn = 0
    if confidence < config.TURN_CHECK_THRESHOLD:
        other = _cleaned(img.rotate(180))
        turned = _read_block(other[0])
        if turned[1] > confidence + 5:
            cleaned, (text, confidence), turn = other, turned, 180
    readings = [text] + [_read_block(page)[0] for page in cleaned[1:]]
    if confidence < config.MARATHI_CHECK_THRESHOLD and "mar" in config.OCR_LANGUAGE and _in_marathi(cleaned[3]):
        api = _get_api()
        api.SetImage(Image.fromarray(cleaned[0]))
        # A page in Marathi reads far better this way, so it comes first.
        readings.insert(0, api.GetUTF8Text() or "")
        confidence = max(confidence, api.MeanTextConf())
    return [reading.strip() for reading in readings if reading.strip()], float(confidence), turn


def _in_marathi(small: np.ndarray) -> bool:
    """Whether a page is in Marathi, judged by its middle part. An English page
    read as Marathi gives some Devanagari letters too, but not mostly."""
    height = small.shape[0]
    api = _get_api()
    api.SetImage(Image.fromarray(small[height // 3: 2 * height // 3]))
    text = api.GetUTF8Text() or ""
    marathi = len(re.findall(r"[\u0900-\u097f]", text))
    return marathi > len(re.findall(r"[A-Za-z]", text))


def _cleaned(img: Image.Image) -> list[np.ndarray]:
    """The page without its table rules, prepared in four ways."""
    gray, binarized = _page_arrays(img)
    clean = gray.copy()
    clean[_rule_mask(binarized) > 0] = 255
    # Long rules only: the usual mask can take the edge off digits touching a rule.
    ink = cv2.bitwise_not(binarized)
    long_rules = (cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 90), np.uint8))
                  | cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((90, 1), np.uint8)))
    spared = gray.copy()
    spared[long_rules > 0] = 255
    smaller = [cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for scale in (0.7, 0.5)]
    return [cv2.GaussianBlur(clean, (0, 0), 1.5), cv2.GaussianBlur(spared, (0, 0), 1.5), *smaller]


def _read_block(page: np.ndarray) -> tuple[str, float]:
    """English only: with `mar` loaded, table digits come back as Devanagari."""
    api = _get_cell_api()
    api.SetImage(Image.fromarray(page))
    return api.GetUTF8Text() or "", float(api.MeanTextConf())


def _extract_words(api: "tesserocr.PyTessBaseAPI") -> list[Word]:
    words: list[Word] = []
    try:
        iterator = api.GetIterator()
        if iterator is None:
            return words
        for item in iterate_level(iterator, RIL.WORD):
            text = item.GetUTF8Text(RIL.WORD)
            if not text or not text.strip():
                continue
            x0, y0, x1, y1 = item.BoundingBox(RIL.WORD)
            words.append(Word(
                text=text.strip(), confidence=float(item.Confidence(RIL.WORD)),
                x0=x0, y0=y0, x1=x1, y1=y1,
            ))
    except Exception:
        return words
    return words


def preprocessed_page_array(img: Image.Image) -> np.ndarray:
    """Grayscale array of the preprocessed page, for ruling-line detection.

    Shares `preprocess` with the OCR path so detected lines and stored
    word coordinates live in the same pixel space.
    """
    return np.array(preprocess(img).convert("L"))


def ocr_region(gray: np.ndarray, top: int, bottom: int,
               left: int = 0, right: Optional[int] = None) -> list[Word]:
    """Re-OCR one horizontal strip of an already-preprocessed page.

    Exists to recover table rows Tesseract's own page-level layout
    analysis drops entirely — confirmed on a real document: a ruled
    table row with perfectly legible text (confirmed by eye, confirmed
    unchanged by preprocessing) produced zero recognized words as part
    of the full page, but came back cleanly at 88% confidence when the
    identical pixels were cropped and OCR'd on their own. Full-page
    recognition apparently mis-segmented that row out of any text block;
    isolating it sidesteps whatever confused the segmentation.

    Returned word coordinates are translated back into the full page's
    coordinate space, so callers can merge them into the page's existing
    word list without any special-casing.
    """
    right = right if right is not None else gray.shape[1]
    top, bottom = max(0, int(top)), min(gray.shape[0], int(bottom))
    left, right = max(0, int(left)), min(gray.shape[1], int(right))
    # A sliver too thin to hold a glyph isn't worth asking Tesseract about,
    # and leptonica logs a (harmless but noisy) C-level warning for a
    # near-degenerate box rather than just returning nothing.
    if bottom - top < 8 or right - left < 8:
        return []
    crop = gray[top:bottom, left:right]
    if crop.size == 0:
        return []

    api = _get_api()
    api.SetImage(Image.fromarray(crop))
    api.Recognize()
    words = _extract_words(api)
    for w in words:
        w.x0 += left
        w.x1 += left
        w.y0 += top
        w.y1 += top
    return words
