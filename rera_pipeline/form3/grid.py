"""Geometry: rebuild table rows and value columns from word boxes.

Why this exists: Tesseract's flat text output orders lines by its own
block/paragraph logic, which scrambles multi-column financial tables —
verified on the real documents, where a label ended up four text-lines
away from its own value, and where a whole column of a ruled table was
dropped from the text stream entirely. The word boxes from the same OCR
pass carry correct positions, so rows are rebuilt here from geometry.

Two mechanisms, because the real documents need both:
  * ruling lines, where the table is fully bordered (works cleanly, e.g.
    the Portia cost table, where label and value sit in the same cell
    band despite a ~45px vertical offset);
  * y-clustering with an adaptive tolerance, where borders are missing
    or only partial (e.g. the Ganga Asmi cost tables, whose value
    column has no detected right-hand border).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from ..ocr import Word

# Money as printed in these documents: Indian or international grouping,
# optional trailing "/-", optional decimals. At least one separator so
# serial numbers and page numbers don't register as amounts -- or, for an
# amount printed ungrouped, five or more digits with paise.
MONEY_RE = re.compile(r"^\(?\s*(?:Rs\.?\s*)?[0-9]{1,3}(?:(?:,[0-9]{2,3}){1,5}(?:\.[0-9]{1,2})?|[0-9]{2,}\.[0-9]{2}(?<=[0-9]{5}\.[0-9]{2}))\s*/?-?\s*\)?$")
# Bare decimals (carpet areas like 75.69, totals like 16,390.49)
NUMERIC_RE = re.compile(r"^\(?\s*(?:[0-9]{1,3}(?:,[0-9]{2,3})*|[0-9]+)(?:\.[0-9]{1,3})?\s*/?-?\s*\)?$")
PERCENT_RE = re.compile(r"^[0-9]{1,3}(?:\.[0-9]+)?\s*%$")
NIL_RE = re.compile(r"^(NIL|N\.?A\.?|-{1,3})$", re.IGNORECASE)


# Characters OCR sprinkles into printed numbers that can never be part
# of one — observed: "55,51,74‘,509/-" for "55,51,74,509/-". Stripping
# them keeps a perfectly readable amount from being discarded entirely.
_NUMERIC_NOISE = str.maketrans("", "", "'‘’“”`\"")


def _denoise(text: str) -> str:
    text = text.translate(_NUMERIC_NOISE).strip()
    text = re.sub(r"(?<=\d)(?:/~|\)-)$", "/-", text)  # a misread closing "/-"
    # "5,39,37.566.33": in a comma-grouped amount, a dot before exactly
    # three digits is a misread comma, not a decimal point.
    if "," in text:
        text = re.sub(r"\.(?=[0-9]{3}(?![0-9]))", ",", text)
    # "45.96,02,877": a decimal never has three digits, so these points are commas.
    if "," in text and re.fullmatch(r"\(?\d{1,2}(?:[.,]\d{2})+[.,]\d{3}\)?(?:/-)?", text):
        text = text.replace(".", ",")
    # "517,495411.11": a comma dropped between two groups of three.
    lost = re.fullmatch(r"(\(?\d{1,3}(?:,\d{3})+)(\d{3}(?:\.\d{1,2})?\)?)", text)
    if lost:
        text = f"{lost.group(1)},{lost.group(2)}"
    return text


def is_money(text: str) -> bool:
    return bool(MONEY_RE.match(_denoise(text)))


def is_numeric(text: str) -> bool:
    return bool(NUMERIC_RE.match(_denoise(text)))


def normalize_amount(text: str) -> Optional[str]:
    """'45,80,76,746/-' -> '458076746'; returns None if not a number."""
    cleaned = _denoise(text).strip("()").replace("Rs.", "").replace("Rs", "")
    cleaned = cleaned.strip().rstrip("-").rstrip("/").strip().replace(",", "")
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return str(int(value)) if value.is_integer() else str(value)


@dataclass
class Row:
    """A band of words sharing a visual row."""
    y0: int
    y1: int
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in sorted(self.words, key=lambda w: w.x0))

    def words_right_of(self, x: float) -> list[Word]:
        return [w for w in sorted(self.words, key=lambda w: w.x0) if w.x0 >= x]

    def money_words(self) -> list[Word]:
        return [w for w in sorted(self.words, key=lambda w: w.x0) if is_money(w.text)]


def merge_close(positions: Sequence[int], tolerance: int = 12) -> list[int]:
    """Collapse near-duplicate line positions (a thick rule detects as several)."""
    if not positions:
        return []
    ordered = sorted(positions)
    groups = [[ordered[0]]]
    for p in ordered[1:]:
        if p - groups[-1][-1] <= tolerance:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [int(sum(g) / len(g)) for g in groups]


def detect_rules(
    gray: np.ndarray, y_range: Optional[tuple[int, int]] = None, min_run_frac: float = 0.25
) -> tuple[list[int], list[int]]:
    """Detect horizontal/vertical ruling lines, optionally within a y-range.

    Vertical lines are thresholded against the *height of the inspected
    region*, not the whole page: a short table's column borders span a
    few hundred pixels and a page-height threshold misses them entirely.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    height, width = binary.shape

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(width // 40, 20), 1))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)
    h_lines = merge_close(_runs(horizontal.sum(axis=1) / 255, width * min_run_frac))

    region = binary[y_range[0]:y_range[1], :] if y_range else binary
    if region.shape[0] < 20:
        return h_lines, []
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(region.shape[0] // 4, 20)))
    vertical = cv2.morphologyEx(region, cv2.MORPH_OPEN, v_kernel, iterations=1)
    v_lines = merge_close(_runs(vertical.sum(axis=0) / 255, region.shape[0] * 0.5))

    return h_lines, v_lines


def _runs(projection: np.ndarray, threshold: float) -> list[int]:
    on = projection > threshold
    centers: list[int] = []
    start = None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            centers.append((start + i - 1) // 2)
            start = None
    if start is not None:
        centers.append((start + len(on) - 1) // 2)
    return centers


def rows_from_rules(words: list[Word], h_lines: list[int]) -> list[Row]:
    """Group words into the cell bands delimited by horizontal rules."""
    if len(h_lines) < 2:
        return []
    rows: list[Row] = []
    for top, bottom in zip(h_lines, h_lines[1:]):
        band = [w for w in words if top <= w.cy < bottom]
        if band:
            rows.append(Row(y0=top, y1=bottom, words=band))
    return rows


def rows_from_clustering(words: list[Word], tolerance_factor: float = 0.6) -> list[Row]:
    """Group words into rows by y-proximity, with a page-adaptive tolerance.

    The tolerance scales with the page's typical text height, so dense
    per-unit tables (tight row pitch) don't get merged while sparse cost
    tables still group a label with a value sitting slightly above it.
    """
    if not words:
        return []
    heights = [w.y1 - w.y0 for w in words if w.y1 > w.y0]
    median_height = float(np.median(heights)) if heights else 30.0
    tolerance = max(median_height * tolerance_factor, 8.0)

    ordered = sorted(words, key=lambda w: w.cy)
    clusters: list[list[Word]] = [[ordered[0]]]
    for word in ordered[1:]:
        current_center = float(np.mean([w.cy for w in clusters[-1]]))
        if abs(word.cy - current_center) <= tolerance:
            clusters[-1].append(word)
        else:
            clusters.append([word])

    return [
        Row(y0=min(w.y0 for w in c), y1=max(w.y1 for w in c), words=c)
        for c in clusters
    ]


def build_rows(words: list[Word], gray: Optional[np.ndarray] = None) -> list[Row]:
    """Best-available row reconstruction for a page.

    Ruling lines are used where the page has a real grid, because they
    keep a label and its value in one cell even when the value sits
    slightly above the label's own text (which happens on the Portia
    cost table). But a cell band can be far taller than one line of
    text — a tall bordered cell, or two rules far apart with ordinary
    prose between them — and treating that whole band as one row
    concatenates unrelated text into nonsense. So any band much taller
    than a line of text is sub-clustered by y.

    Falls back to pure y-clustering when the page has no usable grid.
    """
    if not words:
        return []
    heights = [w.y1 - w.y0 for w in words if w.y1 > w.y0]
    median_height = float(np.median(heights)) if heights else 30.0

    if gray is not None:
        h_lines, _ = detect_rules(gray)
        rule_rows = rows_from_rules(words, h_lines)
        covered = sum(len(r.words) for r in rule_rows)
        if rule_rows and covered >= 0.7 * len(words):
            # Text above, below or between the ruled areas (letterhead,
            # sign-off) belongs to no band but must not be lost.
            inside = {id(w) for r in rule_rows for w in r.words}
            outside = rows_from_clustering([w for w in words if id(w) not in inside])
            return sorted(_split_tall_bands(rule_rows, median_height) + outside,
                          key=lambda r: r.y0)
    return rows_from_clustering(words)


def _split_tall_bands(rows: list[Row], median_height: float, factor: float = 2.2) -> list[Row]:
    """Sub-cluster bands that are too tall to be a single line of text."""
    limit = median_height * factor
    out: list[Row] = []
    for row in rows:
        if (row.y1 - row.y0) <= limit or len(row.words) <= 1:
            out.append(row)
            continue
        out.extend(rows_from_clustering(row.words))
    return out


def money_column_bounds(rows: list[Row], min_members: int = 4) -> list[tuple[float, float]]:
    """x-ranges of the money columns across a whole table section.

    Derived from where the amounts actually land across every row of the
    table, which is far more reliable than counting values per row:
    when OCR drops one cell, position-based reading shifts every
    remaining value into the wrong column, silently corrupting the row.
    Anchoring to a column's x-range instead leaves the missing cell
    empty and keeps the others correct.
    """
    centers = sorted(w.cx for row in rows for w in row.words if is_money(w.text))
    if len(centers) < min_members:
        return []

    gaps = [b - a for a, b in zip(centers, centers[1:])]
    if not gaps:
        return []
    split_at = max(float(np.percentile(gaps, 90)) * 2.0, 50.0)

    clusters: list[list[float]] = [[centers[0]]]
    for center in centers[1:]:
        if center - clusters[-1][-1] > split_at:
            clusters.append([center])
        else:
            clusters[-1].append(center)

    bounds = []
    for cluster in clusters:
        if len(cluster) < min_members:
            continue
        spread = max(cluster) - min(cluster)
        margin = max(spread * 0.5, 60.0)
        bounds.append((min(cluster) - margin, max(cluster) + margin))
    return bounds


def assign_to_columns(row: Row, bounds: list[tuple[float, float]]) -> list[Optional[Word]]:
    """Place a row's money words into fixed columns; gaps stay empty."""
    slots: list[Optional[Word]] = [None] * len(bounds)
    for word in row.words:
        if not is_money(word.text):
            continue
        for index, (low, high) in enumerate(bounds):
            if low <= word.cx <= high:
                if slots[index] is None:
                    slots[index] = word
                break
    return slots


def value_columns(rows: list[Row], min_members: int = 3) -> list[tuple[int, int]]:
    """Infer x-ranges of numeric columns by clustering money/number tokens.

    Used where a table has no vertical rules to separate its Estimated
    and Incurred columns — the amounts themselves align strongly enough
    to recover the column structure.
    """
    centers = [w.cx for row in rows for w in row.words if is_money(w.text) or is_numeric(w.text)]
    if len(centers) < min_members:
        return []
    centers.sort()
    gaps = [b - a for a, b in zip(centers, centers[1:])]
    if not gaps:
        return []
    split_at = max(float(np.median(gaps)) * 4, 60.0)

    clusters: list[list[float]] = [[centers[0]]]
    for center in centers[1:]:
        if center - clusters[-1][-1] > split_at:
            clusters.append([center])
        else:
            clusters[-1].append(center)

    return [
        (int(min(c)) - 40, int(max(c)) + 40)
        for c in clusters if len(c) >= min_members
    ]


def empty_band_ranges(
    h_lines: list[int], words: list[Word], min_band_height: float
) -> list[tuple[int, int]]:
    """(top, bottom) bands between consecutive ruling lines with zero words.

    A real ruled row tall enough to hold a line of text should contain
    at least one recognized word; a band with none is the signature of
    Tesseract's layout analysis dropping that row's text wholesale
    (confirmed on a real document — see `ocr.ocr_region`), not of a
    genuinely blank cell. A blank cell is typically much shorter than a
    full text row, which `min_band_height` filters out, so this isn't
    triggered by ordinary spacer rows.
    """
    gaps = []
    for top, bottom in zip(h_lines, h_lines[1:]):
        if bottom - top < min_band_height:
            continue
        if not any(top <= w.cy < bottom for w in words):
            gaps.append((top, bottom))
    return gaps
