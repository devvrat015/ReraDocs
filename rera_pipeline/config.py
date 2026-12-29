"""Central configuration for the RERA OCR PoC pipeline.

Keep this module free of side effects besides resolving paths, so it is
safe to import from the CLI, the web app and the evaluation scripts.
"""
from __future__ import annotations

import os
import site
from pathlib import Path

try:
    import tessdata  # packaged eng.traineddata, installed from PyPI
except ImportError:
    tessdata = None


def _resolve_tessdata_path() -> Path | None:
    """Find the directory actually holding eng.traineddata.

    `tessdata.data_path()` computes `sys.prefix/share/tessdata`, which is
    only correct for an environment-wide (or venv) install. pip installed
    these packages with `--user` here (site-packages wasn't writable —
    pip said so at install time), so the real files live under
    `site.USER_BASE/share/tessdata` instead, a different path from
    `sys.prefix` on this machine. Trusting `data_path()` alone pointed at
    an empty directory and broke OCR the first time this ran outside a
    shell where TESSDATA_PREFIX happened to be set manually. Check both
    candidates and use whichever actually contains a .traineddata file.
    """
    candidates = []
    if tessdata is not None:
        candidates.append(Path(tessdata.data_path()))
    candidates.append(Path(site.USER_BASE) / "share" / "tessdata")
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.traineddata")):
            return candidate
    return candidates[0] if candidates else None

# --- Storage roots -----------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("RERA_DATA_ROOT", PROJECT_ROOT / "data"))
UPLOADS_DIR = DATA_ROOT / "uploads"
RENDERS_DIR = DATA_ROOT / "renders"
DB_PATH = DATA_ROOT / "rera.db"

for _d in (DATA_ROOT, UPLOADS_DIR, RENDERS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# On a shared test site: keep only the document uploaded last. Honoured only
# with a data folder of its own, so it can never clear the main one.
SINGLE_DOCUMENT = os.environ.get("SINGLE_DOCUMENT") == "1"
if SINGLE_DOCUMENT and DATA_ROOT.resolve() == (PROJECT_ROOT / "data").resolve():
    raise RuntimeError("SINGLE_DOCUMENT deletes earlier uploads: set RERA_DATA_ROOT to a separate folder.")

# "llm" reads Form 3 with the LLM; "rules" uses the older layout rules.
FORM3_EXTRACTOR = os.environ.get("FORM3_EXTRACTOR", "llm")

# Pages are read side by side, each on one core.
OCR_WORKERS = int(os.environ.get("OCR_WORKERS", max(1, min(6, (os.cpu_count() or 2) // 2))))
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

# --- OCR engine ----------------------------------------------------------
# tesserocr on Windows ships a statically-linked Tesseract engine but no
# trained language data. "eng.traineddata"/"osd.traineddata" are obtained
# from the `tessdata` / `tessdata-eng` PyPI packages (see README) because
# this environment has no outbound access to github.com/sourceforge.net
# to run the official Windows installer.
if os.environ.get("TESSDATA_PREFIX"):
    TESSDATA_PATH = Path(os.environ["TESSDATA_PREFIX"])
else:
    TESSDATA_PATH = _resolve_tessdata_path()

def _available_languages() -> set[str]:
    if TESSDATA_PATH is None or not TESSDATA_PATH.is_dir():
        return set()
    return {p.stem for p in TESSDATA_PATH.glob("*.traineddata")}


# Marathi plus English where the Marathi trained data is present, English
# alone otherwise. Two of the real certificates are Marathi-dominant and
# are close to unreadable without it (measured: 25 -> 82 and 28 -> 53 mean
# confidence). Adding "mar" costs roughly 2x OCR time and does not
# measurably degrade the English documents (within 1 confidence point on
# all four tested), so it is on whenever available.
#
# `mar.traineddata` is not on PyPI like eng/osd are — it has to be fetched
# from github.com/tesseract-ocr/tessdata into the TESSDATA_PATH directory.
_LANGS = _available_languages()
OCR_LANGUAGE = "eng+mar" if {"eng", "mar"} <= _LANGS else "eng"

# Trial setting from DEV-4's extraction-methods-and-risks.md: ~300 DPI,
# not a measured optimum.
RENDER_DPI = 300
# Some scanners declare a page several times the size of the paper, and 300 DPI
# then blows the scan up until its digits no longer read. No page is rendered
# longer than this: legal paper at 300 DPI (4200 px) still fits under it.
MAX_RENDER_LONG_SIDE = 4400

# A page whose rendered pixmap has fewer than this many non-white pixels
# (after a light threshold) is treated as a blank-page candidate and OCR
# is skipped, matching the "preserve blank pages, don't OCR them" rule
# from the architecture notes.
BLANK_PAGE_INK_RATIO_THRESHOLD = 0.0015

# A page is treated as "native text usable" when PyMuPDF's native text
# extraction yields at least this many characters; otherwise it is routed
# to OCR. All six real development PDFs are 100% image-based (0 native
# characters), so in practice this dataset is OCR-first.
NATIVE_TEXT_MIN_CHARS = 20
# Share of letters, digits, commas and points in a page's built-in text. Normal
# pages have over 0.9; one whose font is wrongly encoded had under 0.4.
NATIVE_TEXT_MIN_PLAIN_SHARE = 0.7

# Mean Tesseract confidence (0-100) below which a page is flagged as a
# low-confidence / review-required page. This is a triage signal, not a
# measured accuracy threshold (DEV-4 explicitly warns against treating OCR
# confidence as probability of correctness).
LOW_CONFIDENCE_THRESHOLD = 55
# Below this a page's text is hardly usable: its picture goes to the LLM instead.
UNREADABLE_THRESHOLD = 40
# Below this a page may have been scanned upside down, and is read that way
# too. The upside-down pages seen so far read at 29 to 36.
TURN_CHECK_THRESHOLD = 45
# Below this a page is also read with the Marathi data loaded.
MARATHI_CHECK_THRESHOLD = 60
