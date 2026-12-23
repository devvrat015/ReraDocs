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

    Deliberately conservative: DEV-4's extraction-methods-and-risks.md
    warns that aggressive line removal/thresholding can erase Devanagari
    strokes, strikeouts and decimal points. This only binarizes and
    straightens near-upright scans; it does not attempt table-line
    removal, denoising or upscaling.
    """
    arr = np.array(img.convert("L"))
    _, binarized = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    angle = _estimate_skew(binarized)
    if 0.1 < abs(angle) <= 5.0:
        h, w = binarized.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        binarized = cv2.warpAffine(
            binarized, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return Image.fromarray(binarized)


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


def ocr_image(img: Image.Image, preprocess_image: bool = True) -> OcrResult:
    """Run Tesseract OCR on a single rendered page image.

    Word boxes come from the same single Recognize() pass as the flat
    text, so capturing geometry costs nothing extra. The flat text's
    reading order is unreliable on multi-column layouts (Tesseract can
    emit a two-column table's lines out of visual order); the word boxes
    are what the Form 3 analyser uses to rebuild rows correctly.
    """
    api = _get_api()
    t0 = time.perf_counter()
    work_img = preprocess(img) if preprocess_image else img
    api.SetImage(work_img)
    api.Recognize()
    text = api.GetUTF8Text() or ""
    mean_conf = float(api.MeanTextConf())
    try:
        word_confs = list(api.AllWordConfidences())
    except Exception:
        word_confs = []
    words = _extract_words(api)
    dt_ms = (time.perf_counter() - t0) * 1000
    return OcrResult(
        text=text,
        mean_confidence=mean_conf,
        word_confidences=word_confs,
        words=words,
        processing_ms=dt_ms,
        preprocessed=preprocess_image,
    )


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
