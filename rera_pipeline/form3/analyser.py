"""Form 3 analyser: turn OCR'd pages into the standard Form 3 record."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import ocr
from ..ocr import Word
from . import labels as L
from .grid import (
    NIL_RE, PERCENT_RE, Row, build_rows, detect_rules,
    empty_band_ranges, is_money, is_numeric, normalize_amount,
    rows_from_rules,
)
from .unit_tables import read_tables
from .schema import CostLine, Form3Analysis, Section, UnitRow, Value
from .validate import run_checks


@dataclass
class Page:
    """One OCR'd page handed to the analyser."""
    page_number: int
    text: str
    words: list[Word]
    mean_confidence: Optional[float] = None
    gray: Optional[np.ndarray] = None   # preprocessed image, for ruling lines


class _PageView:
    """A page with its rows rebuilt from geometry.

    Two views of the same page are kept because they answer different
    questions:

    * `rows` — fine-grained, one visual line each. Right for *finding* a
      label, because a tall bordered cell merged into one row turns
      unrelated text into nonsense.
    * `bands` — the raw cell bands between horizontal rules. Right for
      *reading a value*, because a cell keeps a label and its amount
      together even when the amount is printed slightly above the label
      text (which is exactly what the Portia cost table does).
    """

    def __init__(self, page: Page):
        self.page = page
        self.recovered_rows = 0

        heights = [w.y1 - w.y0 for w in page.words if w.y1 > w.y0]
        self.line_height = float(np.median(heights)) if heights else 30.0

        self.bands: list[Row] = []
        if page.words and page.gray is not None:
            h_lines, _ = detect_rules(page.gray)
            self._recover_dropped_rows(h_lines)
            self._recover_partial_rows(h_lines)
            self.bands = rows_from_rules(page.words, h_lines)

        self.rows: list[Row] = build_rows(page.words, page.gray) if page.words else []
        self.claimed: set[int] = set()

    def _recover_dropped_rows(self, h_lines: list[int]) -> None:
        """Re-OCR any ruled band Tesseract's full-page pass left empty.

        Confirmed necessary on a real document (Montage's Form 3, row
        "a" of its Land Cost table): the full-page OCR pass produced
        zero words for a perfectly legible, normally-sized table row,
        apparently mis-segmented out of any recognized text block. The
        identical pixels, cropped and OCR'd alone, read correctly. This
        is therefore checked for and repaired on every page with a
        detected table grid, not just patched for this one document.
        """
        if self.page.gray is None:
            return
        gaps = empty_band_ranges(h_lines, self.page.words, min_band_height=0.6 * self.line_height)
        for top, bottom in gaps:
            recovered = ocr.ocr_region(self.page.gray, top, bottom)
            if not recovered:
                continue
            self.page.words.extend(recovered)
            self.recovered_rows += 1
            # Text-based fallbacks (header sentences, label search) read
            # `page.text`, not just the word list — appending keeps a
            # recovered row visible to those too, even though it isn't
            # woven back into the original line order.
            recovered_text = " ".join(w.text for w in sorted(recovered, key=lambda w: w.x0))
            self.page.text = f"{self.page.text}\n{recovered_text}"

    def _recover_partial_rows(self, h_lines: list[int]) -> None:
        """Re-OCR ruled bands that came back with a *hole* in them.

        `_recover_dropped_rows` only repairs a band the full-page pass
        left completely empty, but the same mis-segmentation also drops
        individual cells from a row it otherwise read. On the dense
        per-unit annexures this is the common case, not the rare one:
        on Ganga Asmi's Table C the full-page pass returned rows like
        ['WING-01', '75.69', '5,305,200', '3,115,753'] — the flat number
        simply absent, though it is perfectly legible on the page. The
        parser downstream is right to refuse to invent one, so the fix
        has to put the missing token back into `page.words`.

        A hole is detected geometrically, without needing vertical rules
        (their detection is unreliable on these faint scans): a gap
        between consecutive words wide enough to have held a cell. Such
        a band is re-OCR'd on its own — a narrow strip segments far more
        reliably than the whole page — and any genuinely new word is
        merged in. Bands that read cleanly cost nothing.
        """
        if self.page.gray is None or len(h_lines) < 2:
            return

        widths = [w.x1 - w.x0 for w in self.page.words if w.x1 > w.x0]
        if not widths:
            return
        min_gap = 2.5 * float(np.median(widths))

        for top, bottom in zip(h_lines, h_lines[1:]):
            if bottom - top < 0.6 * self.line_height:
                continue
            band = sorted(
                (w for w in self.page.words if top <= w.cy < bottom),
                key=lambda w: w.x0,
            )
            if not band:
                continue  # already handled by _recover_dropped_rows
            if not any(b.x0 - a.x1 > min_gap for a, b in zip(band, band[1:])):
                continue

            recovered = ocr.ocr_region(self.page.gray, top, bottom)
            added = [w for w in recovered if not self._overlaps_existing(w, band)]
            if added:
                self.page.words.extend(added)
                self.recovered_rows += 1

    @staticmethod
    def _overlaps_existing(word: Word, existing: list[Word]) -> bool:
        """True when `word` re-reads a word the page already has.

        Compared by box overlap rather than text, so a cell the second
        pass read differently (a correction, not a new cell) doesn't get
        added alongside the original and duplicate the row's content.
        """
        for other in existing:
            overlap_x = min(word.x1, other.x1) - max(word.x0, other.x0)
            overlap_y = min(word.y1, other.y1) - max(word.y0, other.y0)
            if overlap_x <= 0 or overlap_y <= 0:
                continue
            smaller = min(
                (word.x1 - word.x0) * (word.y1 - word.y0),
                (other.x1 - other.x0) * (other.y1 - other.y0),
            )
            if smaller > 0 and (overlap_x * overlap_y) / smaller > 0.5:
                return True
        return False

    @property
    def number(self) -> int:
        return self.page.page_number

    @property
    def confidence(self) -> Optional[float]:
        return self.page.mean_confidence

    def find_rows(self, pattern: re.Pattern, skip_claimed: bool = True):
        """Every row matching `pattern`, not just the first.

        Returning only the first match meant a label whose first
        occurrence carries no value (e.g. "% completion of Construction
        Work — Please refer Architect Certificate") aborted the search
        before reaching the occurrence that does.
        """
        for index, row in enumerate(self.rows):
            if skip_claimed and index in self.claimed:
                continue
            if pattern.search(row.text):
                yield index, row

    def band_for(self, row: Row) -> Optional[Row]:
        center = (row.y0 + row.y1) / 2
        for band in self.bands:
            if band.y0 <= center < band.y1:
                return band
        return None

    def context_words(self, row: Row, reach_factor: float = 1.2) -> list[Word]:
        """Words that could hold this label's value.

        The union of the enclosing ruled cell and a short vertical
        window, because neither alone is sufficient on the real
        documents: a tightly-ruled table can put a label and the amount
        printed just below it in *different* cells (so the cell alone
        misses it), while a sub-total's amount can sit far enough above
        its label to fall outside the window (so the window alone
        misses it). Taking both and letting the caller pick the nearest
        line handles a tall cell holding several line items too.
        """
        center = (row.y0 + row.y1) / 2
        reach = reach_factor * self.line_height
        candidates = {id(w): w for w in self.page.words if abs(w.cy - center) <= reach}
        band = self.band_for(row)
        if band is not None:
            candidates.update({id(w): w for w in band.words})
        return list(candidates.values())


def analyse_form3(pages: list[Page], document_id: Optional[str] = None,
                  source_filename: Optional[str] = None,
                  manifest_project_name: Optional[str] = None) -> Form3Analysis:
    analysis = Form3Analysis(document_id=document_id, source_filename=source_filename,
                             project_name_from_manifest=manifest_project_name)
    views = [_PageView(p) for p in pages if p.words or p.text]
    if not views:
        analysis.warnings.append("No readable pages supplied to the Form 3 analyser.")
        return analysis

    recovered = {v.number: v.recovered_rows for v in views if v.recovered_rows}
    if recovered:
        pages_desc = ", ".join(f"page {p} ({n} row{'s' if n != 1 else ''})" for p, n in recovered.items())
        analysis.warnings.append(
            f"Tesseract's full-page OCR produced zero text for some table rows that "
            f"are legible on the page — {pages_desc}. Those rows were recovered by "
            "re-reading just that region in isolation; values from them are included "
            "normally but came from this recovery step, not the main OCR pass."
        )

    _detect_sections(analysis, views)
    analysis.layout_style = _detect_layout(analysis, views)

    _extract_header(analysis, views)
    _extract_cost_tables(analysis, views)
    _extract_summary(analysis, views)
    _extract_receivables(analysis, views)
    _extract_reconciliation(analysis, views)
    _extract_bank_and_finance(analysis, views)
    _extract_bank_accounts(analysis, views)
    _extract_ca_comments(analysis, views)
    _extract_signoff(analysis, views)

    analysis.checks = run_checks(analysis)
    _add_coverage_warnings(analysis)
    return analysis


# --- sections & layout ----------------------------------------------------

@dataclass(frozen=True)
class _Anchor:
    """Where a section heading actually sits: page *and* vertical position.

    Page granularity alone is not enough — in the Ganga Asmi filing the
    "Table B / Actual Cost Incurred" heading appears near the bottom of
    the same page where Table A ends, so splitting the two tables by
    page number would throw away Table A's own totals.
    """
    page: int
    y: int

    def __lt__(self, other: "_Anchor") -> bool:
        return (self.page, self.y) < (other.page, other.y)


def _detect_sections(analysis: Form3Analysis, views: list[_PageView]) -> None:
    for key, title, pattern in L.SECTION_ANCHORS:
        hits = [v.number for v in views if pattern.search(v.page.text)]
        analysis.sections.append(Section(
            key=key, title=title, present=bool(hits), pages=hits,
            note=None if hits else "Section not present in this filing.",
        ))


def _find_anchor(views: list[_PageView], pattern: re.Pattern) -> Optional[_Anchor]:
    """First position where a heading pattern appears, as (page, y)."""
    for view in views:
        for row in view.rows:
            if pattern.search(row.text):
                return _Anchor(page=view.number, y=row.y0)
        if pattern.search(view.page.text):
            return _Anchor(page=view.number, y=0)
    return None


def _position_of(view: _PageView, row: Row) -> _Anchor:
    return _Anchor(page=view.number, y=row.y0)


def _detect_layout(analysis: Form3Analysis, views: list[_PageView]) -> str:
    """Two tables (Estimated then Incurred) vs one table with both columns.

    Decided by evidence, not assumption: an explicit "Table B / Actual
    Cost Incurred" heading means the split layout; otherwise, if cost
    rows routinely carry two money values, it is the merged two-column
    layout.
    """
    if any(s.key == "cost_incurred" and s.present for s in analysis.sections):
        return "split_tables"

    paired = 0
    for view in views:
        for row in view.rows:
            if len(row.money_words()) >= 2:
                paired += 1
    return "merged_columns" if paired >= 3 else "unknown"


# --- header ---------------------------------------------------------------

def _extract_header(analysis: Form3Analysis, views: list[_PageView]) -> None:
    for key, pattern in L.HEADER_FIELDS.items():
        assigned = False
        for view in views[:3]:
            for _, row in view.find_rows(pattern, skip_claimed=False):
                match = pattern.search(row.text)
                tail = row.text[match.end():].strip(" :-\t")
                if not tail:
                    continue
                if key in ("promoter", "registered_office", "project_address"):
                    tail = _header_value(view, row, pattern, tail,
                                         wraps=key != "promoter")
                setattr(analysis, key, Value(
                    amount=None, raw_text=tail[:260], page=view.number,
                    confidence=view.confidence, status="found",
                ))
                assigned = True
                break
            if assigned:
                break

    for view in views[:3]:
        match = L.RERA_NUMBER_RE.search(view.page.text)
        if match:
            analysis.rera_number = Value(
                amount=None, raw_text=match.group(0), page=view.number,
                confidence=view.confidence, status="found")
            break
        if L.APPLIED_FOR_RE.search(view.page.text):
            analysis.rera_number = Value(
                amount=None, raw_text="Applied For", page=view.number,
                confidence=view.confidence, status="not_found")
            analysis.warnings.append(
                "RERA registration number is printed as 'Applied For' — the project "
                "was not yet registered when this certificate was issued. No number "
                "was substituted from the manifest or filename."
            )
            break

    for view in views[:3]:
        match = L.AS_ON_RE.search(view.page.text)
        if match:
            analysis.certificate_as_on_date = Value(
                amount=None, raw_text=match.group(1), page=view.number,
                confidence=view.confidence, status="found")
            break

    _extract_header_from_compliance_sentence(analysis, views)

    if analysis.project_name.raw_text:
        analysis.project_name.raw_text = re.sub(r"^the\s+(?=[A-Z]{2})", "", analysis.project_name.raw_text)

    # Some filings write the project's name where the RERA number should go.
    if analysis.project_name.status != "found":
        for view in views[:3]:
            match = re.search(r"RERA\s+Registration\s+Number\s*:\s*(?!Applied)([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,4})",
                              view.page.text)
            if match:
                analysis.project_name = Value(raw_text=match.group(1), page=view.number,
                                              confidence=view.confidence, status="found")
                break

    first = views[0]
    match = re.search(r"Office\s+Address\s*[:\-]\s*(.{10,200})", first.page.text, re.IGNORECASE)
    if match:
        analysis.ca_office_address = Value(
            raw_text=match.group(1).strip(" ,.|"), page=first.number,
            confidence=first.confidence, status="found")
    if analysis.project_name.status != "found":
        match = re.search(r"^.{3,80}?(?:LIMITED|LTD\.?|LLP)\s*:\s*([A-Z0-9][^\n]{1,60})$",
                          first.page.text, re.MULTILINE)
        if match:
            analysis.project_name = Value(
                raw_text=match.group(1).strip(" ,.|_"), page=first.number,
                confidence=first.confidence, status="found")


def _header_value(view: _PageView, row: Row, pattern: re.Pattern, tail: str,
                  wraps: bool) -> str:
    """A header value read with the English model, with its continuation lines.

    With Marathi loaded, capitals come back mangled ("DEVEIL.OPERS"). A
    continuation line is one indented to where the value started.
    """
    words = sorted(row.words, key=lambda w: w.x0)
    used = _label_end_x(row, pattern)
    start = next((w.x0 for w in words if w.x0 >= used and re.search(r"\w", w.text)), used)
    rows = [row]
    if wraps:
        for following in view.rows[view.rows.index(row) + 1:][:3]:
            first = min(w.x0 for w in following.words)
            if (first < start - 3 * view.line_height
                    or following.y0 - rows[-1].y1 > 1.5 * view.line_height
                    or any(p.search(following.text) for p in L.HEADER_FIELDS.values())
                    or re.search(r"RERA|Real\s+Estate", following.text)):
                break
            rows.append(following)
    text = " ".join([tail] + [r.text for r in rows[1:]])
    gray = view.page.gray
    if gray is not None:
        again = ocr.read_text(gray, (0, row.y0 - 8, gray.shape[1], rows[-1].y1 + 8))
        match = pattern.search(again)
        if match:
            text = again[match.end():]
    tokens = [t for t in text.split() if not re.fullmatch(r"[a-z:;'‘’|]", t)]
    return " ".join(tokens).strip(" :-.,‘’'|")


def _flatten(text: str) -> str:
    """Single newlines -> space, paragraph breaks -> ".".

    A mid-sentence line wrap ("being developed by Yashada\nWorld", "M/s
    Golden Kalash\nHousing LLP") must join into one name — a plain
    newline-to-space flatten fixes that. But collapsing *every* newline
    this way breaks the opposite case: Epic Phase 1's promoter sentence
    has no punctuation before the table that follows it
    ("...developed by Yashada World\n\nEstimated Cost (At the time
    of..."), so with no newline left to stop on, the name-end lookahead
    ran straight past it and the whole match failed. A paragraph break
    (2+ newlines) is a real boundary between the sentence and whatever
    comes next, so it becomes an explicit "." instead of disappearing —
    keeping that signal for `_NAME_END` to terminate on.
    """
    text = re.sub(r"\n{2,}", ". ", text)
    return text.replace("\n", " ")


def _first_match_any(views: list[_PageView], patterns: list[re.Pattern]) -> Optional[tuple[str, _PageView]]:
    """First capture-group match for any pattern, searched across every
    page — the compliance sentence sits wherever the template puts it
    (page 1 intro on some documents, next to the signature on others)."""
    for pattern in patterns:
        for view in views:
            match = pattern.search(_flatten(view.page.text))
            if match:
                name = match.group(1).strip(" .,'\"")
                if len(name) >= 3:
                    return name, view
    return None


def _extract_header_from_compliance_sentence(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Fill promoter/project_name from the RERA-compliance sentence when no
    labeled field gave them. See labels.py for the five real documents this
    was built from; it only fires when the label-based search above found
    nothing, so it never overrides a direct "Project Name:" / "Promoter's
    Name:" match.
    """
    if analysis.promoter.status != "found":
        found = _first_match_any(views, [L.DEVELOPED_BY_RE, L.COMPLIANCE_PROMOTER_RE])
        if found:
            name, view = found
            analysis.promoter = Value(
                amount=None, raw_text=name, page=view.number,
                confidence=view.confidence, status="found")

    if analysis.project_name.status != "found":
        found = _first_match_any(views, [
            L.COMPLIANCE_PROJECT_QUOTED_RE, L.COMPLIANCE_PROJECT_LABELED_RE,
            L.SUBJECT_PROJECT_QUOTED_RE, L.COMPLIANCE_PROJECT_BARE_RE,
            L.SUBJECT_PROJECT_BARE_RE,
        ])
        if found:
            name, view = found
            analysis.project_name = Value(
                amount=None, raw_text=name, page=view.number,
                confidence=view.confidence, status="found")


# --- cost tables -----------------------------------------------------------

def _extract_cost_tables(analysis: Form3Analysis, views: list[_PageView]) -> None:
    split = analysis.layout_style == "split_tables"
    boundary = _find_anchor(views, L.TABLE_B_HEADING) if split else None
    receivables = _find_anchor(views, L.TABLE_C_HEADING)

    definitions = L.LAND_COST_LINES + L.DEVELOPMENT_COST_LINES
    for key, label, pattern in definitions:
        line = CostLine(key=key, label=label)
        # The land value's label wraps, with the amount beside its second line.
        _fill_cost_line(line, views, pattern, split, boundary, receivables,
                        reach_factor=2.2 if key == "land_value_asr" else 1.2)
        if line.estimated.found or line.incurred.found:
            analysis.cost_lines.append(line)

    # Sub-total and total rows get a wider vertical reach than ordinary
    # line items: both templates print the sub-total amount a line or
    # two *above* its own label, at the foot of the block it totals.
    for attr, pattern, label in (
        ("subtotal_land", L.SUBTOTAL_LAND, "Sub-total of land cost"),
        ("subtotal_development", L.SUBTOTAL_DEVELOPMENT, "Sub-total of development cost"),
    ):
        line = CostLine(key=attr, label=label)
        _fill_cost_line(line, views, pattern, split, boundary, receivables,
                        reach_factor=_TOTALS_REACH)
        setattr(analysis, attr, line)

    total = CostLine(key="total_cost", label="Total cost of the project")
    subtotals = [L.SUBTOTAL_LAND, L.SUBTOTAL_DEVELOPMENT]
    if split:
        total.estimated = _first_money(views, L.TOTAL_ESTIMATED, before=boundary,
                                       reach_factor=_TOTALS_REACH, not_on=subtotals) or Value()
        total.incurred = _first_money(views, L.TOTAL_INCURRED, after=boundary,
                                      before=receivables,
                                      reach_factor=_TOTALS_REACH, not_on=subtotals) or Value()
    else:
        total.estimated = _first_money(views, L.TOTAL_ESTIMATED,
                                       reach_factor=_TOTALS_REACH) or Value()
        total.incurred = _first_money(views, L.TOTAL_INCURRED,
                                      reach_factor=_TOTALS_REACH) or Value()
        if not total.incurred.found:
            # "Total Estimated Cost / Cost Incurred": one row, both columns.
            for view in views:
                for _, row in view.find_rows(L.TOTAL_ESTIMATED, skip_claimed=False):
                    amounts = row.money_words()
                    if len(amounts) == 2 and not total.incurred.found:
                        total.estimated, total.incurred = (
                            Value(amount=normalize_amount(w.text), raw_text=w.text,
                                  page=view.number, confidence=w.confidence, status="found")
                            for w in amounts)
    analysis.total_cost = total
    _reread_cost_lines(analysis, views)
    _flag_duplicate_amounts(analysis)


def _fill_cost_line(line: CostLine, views: list[_PageView], pattern: re.Pattern,
                    split: bool, boundary: Optional[_Anchor],
                    receivables: Optional[_Anchor],
                    reach_factor: float = 1.2) -> None:
    if split:
        # An ordinary line item's amount is never many lines from its label,
        # even inside one tall ruled block; a sub-total's can be.
        max_lines = 3.5 if reach_factor < _TOTALS_REACH else float("inf")
        others = _other_item_labels(pattern) if reach_factor < _TOTALS_REACH else None
        windows = {"estimated": {"before": boundary},
                   "incurred": {"after": boundary, "before": receivables}}
        for basis, window in windows.items():
            # Items that are usually left blank must not borrow from above.
            often_blank = line.key in ("additional_items", "construction_permitted")
            found = _first_money(views, pattern, reach_factor=reach_factor,
                                 max_lines=max_lines, not_on=others,
                                 below_only=often_blank, **window)
            # In a tall block the amount can sit further below its label. Only
            # look there if nothing is nearer, and never on another item's line.
            # Nor are they looked for further down.
            if found is None and reach_factor < _TOTALS_REACH and not often_blank:
                found = _first_money(views, pattern, reach_factor=reach_factor, max_lines=5.5,
                                     not_on=others, below_only=True, **window)
            setattr(line, basis, found or Value())
        return

    # Merged layout: the same row carries both columns. Where the page's
    # column positions are known, place each value by column -- reading
    # them left-to-right files a lone incurred figure as the estimate.
    for view in views:
        columns = _cost_columns(view)
        for _, row in _label_rows(view, pattern, columns):
            placed = _values_by_column(view, row, pattern, columns) if columns else None
            if placed:
                line.estimated, line.incurred = placed
                return
            if columns:
                continue
            values = _row_values(view, row, pattern, reach_factor=reach_factor)
            if not values:
                continue
            line.estimated = values[0]
            if len(values) > 1:
                line.incurred = values[1]
            return


def _reread_cost_lines(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Where a column of cost lines misses its sub-total, re-read the figures.

    One new reading is accepted only if it alone makes the column add up,
    so nothing is calculated into a line.
    """
    groups = ((L.LAND_COST_LINES, analysis.subtotal_land),
              (L.DEVELOPMENT_COST_LINES, analysis.subtotal_development))
    by_number = {view.number: view for view in views}
    for definitions, subtotal in groups:
        keys = {key for key, _, _ in definitions}
        lines = {line.key: line for line in analysis.cost_lines if line.key in keys}
        for basis in ("estimated", "incurred"):
            target = getattr(subtotal, basis).amount
            values = {key: getattr(line, basis) for key, line in lines.items()
                      if getattr(line, basis).amount}
            # Construction counts once: the certified figure or the books'.
            construction = [k for k in values if k.startswith("construction_")]
            others = [k for k in values if k not in construction]
            if target is None or not others:
                continue

            def adds_up(amounts: dict[str, float]) -> bool:
                rest = sum(amounts[k] for k in others)
                return any(abs(rest + amounts.get(c, 0) - float(target)) <= 2
                           for c in (construction or [None]))

            amounts = {k: float(v.amount) for k, v in values.items()}
            if adds_up(amounts):
                continue
            fixes = []
            for key, value in values.items():
                view = by_number.get(value.page)
                word = view and next((w for w in view.page.words if w.text.strip() == value.raw_text), None)
                if word is None or view.page.gray is None:
                    continue
                # The wide crop catches a figure the page read split in two.
                crops = ((word.x0 - 8, word.x1 + 8),
                         (word.x0 - view.line_height, word.x1 + 4 * view.line_height))
                for text in dict.fromkeys(
                        t for left, right in crops
                        for t in ocr.read_number(view.page.gray, (left, word.y0 - 6, right, word.y1 + 6))):
                    amount = normalize_amount(text) if is_money(text) else None
                    if amount and amount != value.amount and adds_up({**amounts, key: float(amount)}):
                        fixes.append((key, amount, text))
            if len({(key, amount) for key, amount, _ in fixes}) == 1:
                key, amount, text = fixes[0]
                values[key].amount, values[key].raw_text = amount, text


def _label_rows(view: _PageView, pattern: re.Pattern,
                columns: Optional[tuple[float, float]]):
    """Rows carrying a label, including one wrapped onto the following line."""
    yield from view.find_rows(pattern, skip_claimed=False)
    edge = columns[0] - abs(columns[1] - columns[0]) / 2 if columns else float("inf")

    def label(row: Row) -> str:
        return " ".join(w.text for w in sorted(row.words, key=lambda w: w.x0)
                        if w.x1 < edge and not is_money(w.text) and not _nil_word(w))

    for index, (row, following) in enumerate(zip(view.rows, view.rows[1:])):
        if pattern.search(row.text) or pattern.search(following.text):
            continue
        if pattern.search(f"{label(row)} {label(following)}"):
            yield index, row


def _other_item_labels(pattern: re.Pattern) -> list[re.Pattern]:
    """The labels of every cost item except the one `pattern` names."""
    items = [p for _, _, p in L.LAND_COST_LINES + L.DEVELOPMENT_COST_LINES]
    return [p for p in items + [L.SUBTOTAL_LAND, L.SUBTOTAL_DEVELOPMENT] if p is not pattern]


def _cost_columns(view: _PageView) -> Optional[tuple[float, float]]:
    """x-centres of the Estimated and Incurred columns, from a sub-total row."""
    for pattern in (L.SUBTOTAL_LAND, L.SUBTOTAL_DEVELOPMENT):
        for _, row in view.find_rows(pattern, skip_claimed=False):
            # The row itself, or failing that its ruled cell (the figures
            # are often printed a little above the label).
            for source in (row, view.band_for(row)):
                if source is None:
                    continue
                amounts = sorted((w for w in source.words if is_money(w.text)),
                                 key=lambda w: w.cx)
                if len(amounts) == 2:
                    return amounts[0].cx, amounts[1].cx
    return None


def _values_by_column(view: _PageView, row: Row, label_pattern: re.Pattern,
                      columns: tuple[float, float]) -> Optional[tuple[Value, Value]]:
    """(estimated, incurred) from the label's ruled row, by column position.

    Inside a known amount column an ungrouped figure ("60000000", "0")
    is unambiguously an amount, so it is accepted here.
    """
    band = view.band_for(row)
    half = abs(columns[1] - columns[0]) / 2
    label_x = _label_end_x(row, label_pattern)
    # A row stretched over several lines is anchored by its first one.
    centre_y = min((row.y0 + row.y1) / 2, row.y0 + 0.6 * view.line_height)

    def in_columns(word: Word) -> bool:
        return (word.x1 > label_x and any(abs(word.cx - c) < half for c in columns)
                and (is_money(word.text) or is_numeric(word.text) or _nil_word(word)))

    # The figures printed beside the label (or a wrapped line below it) come
    # first; a tall ruled cell may hold several items' figures.
    # An item's figures can sit anywhere down to where the next item starts.
    others = _other_item_labels(label_pattern)
    following = next((r.y0 for r in view.rows
                      if r.y0 > row.y1 and any(p.search(r.text) for p in others)
                      and not label_pattern.search(r.text)), None)
    reach = 2.2 * view.line_height
    if following is not None:
        reach = max(reach, min(following - centre_y, 6 * view.line_height) - 0.3 * view.line_height)
    near = [w for w in view.page.words if in_columns(w)
            and -0.8 * view.line_height <= w.cy - centre_y <= reach]
    if near:
        first = min(w.cy for w in near)
        pool = [w for w in near if w.cy <= first + 0.6 * view.line_height]
    elif band is not None and band.y1 - band.y0 <= 30 * view.line_height:
        # A ruled cell of ordinary size; one spanning the page says nothing.
        pool = [w for w in band.words
                if in_columns(w) and w.cy >= centre_y - 1.2 * view.line_height]
    else:
        pool = []

    found: list[Value] = []
    for centre in columns:
        cell = [w for w in pool if abs(w.cx - centre) < half]
        figures = [w for w in cell if not _nil_word(w)]
        if not cell:
            found.append(Value())
            continue
        word = max(figures or cell, key=lambda w: len(w.text))
        found.append(Value(
            amount=normalize_amount(word.text) if figures else None,
            raw_text=word.text.strip(), page=view.number,
            confidence=word.confidence, status="found"))
    return (found[0], found[1]) if any(v.status == "found" for v in found) else None


def _nil_word(word: Word) -> bool:
    return bool(re.fullmatch(r"NIL|N\.?A\.?", word.text.strip(" |"), re.IGNORECASE))


def _label_end_x(row: Row, label_pattern: re.Pattern) -> float:
    """Right edge of the matched label text within a row."""
    match = label_pattern.search(row.text)
    if not match:
        return 0.0
    consumed = 0
    for word in sorted(row.words, key=lambda w: w.x0):
        consumed += len(word.text) + 1
        if consumed >= match.end():
            return float(word.x1)
    return 0.0


def _row_values(view: _PageView, row: Row, label_pattern: re.Pattern,
                allow_plain_numbers: bool = False,
                reach_factor: float = 1.2,
                max_lines: float = float("inf"),
                not_on: Optional[list[re.Pattern]] = None,
                below_only: bool = False) -> list[Value]:
    """Values belonging to a label, left-to-right.

    Looks in the label's enclosing cell (or vertical window), not just
    the label's own text line, because these layouts routinely print an
    amount on an adjacent line of the same cell. Candidates must sit to
    the right of the label text so a neighbouring row's label can't be
    read as a value.
    """
    label_x = _label_end_x(row, label_pattern)
    center = (row.y0 + row.y1) / 2

    limit = max_lines * view.line_height
    numeric: list[Word] = []
    nil_markers: list[Word] = []
    for word in view.context_words(row, reach_factor=reach_factor):
        if word.x1 <= label_x or abs(word.cy - center) > limit:
            continue
        if below_only and word.cy < center - 0.6 * view.line_height:  # same line is fine
            continue
        # A figure on another cost item's own line belongs to that item.
        if not_on and any(
                p.search(r.text) and not label_pattern.search(r.text)
                for r in view.rows if r.y0 <= word.cy <= r.y1 for p in not_on):
            continue
        text = word.text.strip()
        if is_money(text) or (allow_plain_numbers and is_numeric(text)):
            numeric.append(word)
        elif NIL_RE.match(text):
            nil_markers.append(word)

    # A real amount outranks a bare dash: these tables are full of
    # single "-" glyphs used as cell decoration, and one sitting closer
    # to the label than the actual figure would otherwise win and
    # report the value as absent. NIL is only reported when nothing
    # numeric is in range — there it genuinely means "none".
    usable = numeric or nil_markers
    if not usable:
        return []

    # Keep only the visual line nearest the label, rather than every
    # value in the enclosing cell. A tall cell can hold several line
    # items; taking all of them hands one item's amount to its
    # neighbours. Values on that one line are kept in left-to-right
    # order so a two-column Estimated/Incurred row still yields both.
    nearest = min(abs(w.cy - center) for w in usable)
    tolerance = 0.6 * view.line_height
    on_line = [w for w in usable if abs(w.cy - center) <= nearest + tolerance]

    values: list[Value] = []
    for word in sorted(on_line, key=lambda w: w.x0):
        text = word.text.strip()
        if NIL_RE.match(text):
            values.append(Value(amount=None, raw_text=text, page=view.number,
                                confidence=word.confidence, status="found"))
            continue
        amount = normalize_amount(text)
        if amount is None:
            continue
        values.append(Value(amount=amount, raw_text=text, page=view.number,
                            confidence=word.confidence, status="found"))
    return values


def _first_money(views: list[_PageView], pattern: re.Pattern,
                 after: Optional[_Anchor] = None,
                 before: Optional[_Anchor] = None,
                 reach_factor: float = 1.2,
                 max_lines: float = float("inf"),
                 not_on: Optional[list[re.Pattern]] = None,
                 below_only: bool = False) -> Optional[Value]:
    """First money value on a row matching `pattern`, within a (page, y) window.

    The window is positional rather than page-based so a section
    boundary falling part-way down a page splits that page correctly.
    """
    for view in views:
        for row in view.rows:
            position = _position_of(view, row)
            if after is not None and position < after:
                continue
            if before is not None and not (position < before):
                continue
            if not pattern.search(row.text):
                continue
            values = _row_values(view, row, pattern, reach_factor=reach_factor,
                                 max_lines=max_lines, not_on=not_on,
                                 below_only=below_only)
            if values:
                return values[0]
    return None


_TOTALS_REACH = 3.0


def _flag_duplicate_amounts(analysis: Form3Analysis) -> None:
    """Mark line items that were handed the same figure as a neighbour.

    One amount legitimately appearing twice is possible, but in a cost
    table it much more often means a value was pulled from the adjacent
    row. Flagging keeps it visible instead of presenting it as certain.
    """
    for basis in ("estimated", "incurred"):
        seen: dict[str, list[CostLine]] = {}
        for line in analysis.cost_lines:
            value = getattr(line, basis)
            # The permitted cost is "lower of (i) and (ii)", so it repeats one by design.
            if value.found and value.amount and line.key != "construction_permitted":
                seen.setdefault(value.amount, []).append(line)
        for amount, lines in seen.items():
            if len(lines) < 2:
                continue
            for line in lines:
                getattr(line, basis).status = "ambiguous"
            names = ", ".join(l.label for l in lines)
            analysis.warnings.append(
                f"The same {basis} amount ({amount}) was matched to more than one "
                f"cost line ({names}). One of them is probably picking up its "
                "neighbour's figure — treat these as unverified."
            )


# --- progress / withdrawal summary ------------------------------------------

def _extract_summary(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Match most-specific label first and consume its row.

    Without the consume step, the broad "Amount which can be withdrawn
    from the Designated Account" pattern also matches the "Net Amount
    which can be withdrawn..." row, which is how the gross figure
    previously ended up stored as the net one.
    """
    for key, _label, pattern in L.SUMMARY_FIELDS:
        if _assign_first(analysis, key, views, pattern,
                         percent=(key == "percent_completion")):
            continue


def _assign_first(analysis: Form3Analysis, key: str, views: list[_PageView],
                  pattern: re.Pattern, percent: bool = False,
                  allow_plain_numbers: bool = False,
                  scope: Optional[list[_PageView]] = None) -> bool:
    """Assign the first row that matches `pattern` *and* yields a value.

    Rows are claimed on success so a later, broader pattern cannot reuse
    one already consumed by a more specific field.
    """
    for view in (scope if scope is not None else views):
        for index, row in view.find_rows(pattern, skip_claimed=True):
            if percent:
                value = _percent_in_row(view, row)
            else:
                values = _row_values(view, row, pattern,
                                     allow_plain_numbers=allow_plain_numbers)
                value = values[-1] if values else None
            if value is None:
                continue
            view.claimed.add(index)
            setattr(analysis, key, value)
            return True
    return False


def _percent_in_row(view: _PageView, row: Row) -> Optional[Value]:
    for word in sorted(view.context_words(row), key=lambda w: w.x0):
        if PERCENT_RE.match(word.text.strip()):
            return Value(amount=word.text.strip().rstrip("%").strip(),
                         raw_text=word.text.strip(), page=view.number,
                         confidence=word.confidence, status="found")
    return None


# --- receivables (Table C + unsold valuation) --------------------------------

def _extract_receivables(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Split the sold and unsold tables positionally.

    Page-level boundaries are not enough: in the Portia filing both
    tables sit on the same page, so a page range between them is empty
    and neither gets read.
    """
    sold_start = _find_anchor(views, L.TABLE_C_HEADING)
    unsold_start = _find_anchor(views, L.READY_RECKONER_SECTION)
    recon_start = _find_anchor(views, L.TABLE_D_HEADING)

    # Some filings print only the totals in Table C ("Please refer Annexure A")
    # and put the units on later pages.
    annexure_a = _referred_annexure(views, "A")
    annexure_b = _referred_annexure(views, "B")

    if sold_start:
        end = unsold_start or recon_start
        table = read_tables(
            _lines_between(views, annexure_a, annexure_b) if annexure_a
            else _lines_between(views, sold_start, end), unsold=False)
        analysis.sold_rows, analysis.sold_subtotals = table.rows, table.subtotals
        printed = _printed_total_row(views, sold_start, end)
        if printed:
            analysis.sold_totals = printed
            analysis.sold_totals_source = "printed"

    if unsold_start:
        end = recon_start if (recon_start and unsold_start < recon_start) else None
        # Unsold units have no sale yet, so their rows carry a single
        # valuation amount rather than the consideration/received/
        # balance triple of the sold table.
        if annexure_b:
            unsold_start, end = annexure_b, None
        analysis.unsold_rows = read_tables(
            _lines_between(views, unsold_start, end), unsold=True).rows
        total = _printed_total_row(views, unsold_start, end, count=1)
        if total:
            analysis.unsold_totals = total
        for view in views:
            analysis.ready_reckoner_rates += _floor_rates(view)
        for view in views:
            if analysis.unsold_ready_reckoner_rate.status == "found":
                break
            rate = _ready_reckoner_rate(view)
            if rate:
                analysis.unsold_ready_reckoner_rate = rate

    if analysis.sold_totals.balance is None:
        _derive_sold_totals(analysis)
        if analysis.sold_totals.balance is not None:
            analysis.sold_totals_source = "row_sum"

    _warn_if_rows_incomplete(analysis)


def _referred_annexure(views: list[_PageView], letter: str) -> Optional[_Anchor]:
    """Where "Annexure <letter>" starts, if a table says to refer to it."""
    reference = re.compile(rf"refer\s+(?:to\s+)?Annexure\s*-?\s*{letter}\b", re.IGNORECASE)
    if not any(reference.search(view.page.text) for view in views):
        return None
    heading = re.compile(rf"^\W*Annexure\s*-?\s*{letter}\W*$", re.IGNORECASE)
    return _find_anchor(views, heading)


def _floor_rates(view: _PageView) -> list[dict]:
    """Ready-reckoner rates quoted per floor band ("5th to 10th floor Rs. 71106").

    The gap before the figure is left loose because OCR often mangles "Rs."."""
    ordinal = r"[0-9S]{1,2}\s*(?:st|nd|rd|th)"  # OCR reads "5th" as "Sth"
    pattern = rf"({ordinal})\s+to\s+({ordinal})\s+floor[^\n]{{0,8}}?\b([0-9][0-9,]{{3,}})"
    return [
        {"floors": f"{low} to {high}".replace("S", "5"), "rate": rate.replace(",", ""),
         "page": view.number}
        for low, high, rate in re.findall(pattern, view.page.text, re.IGNORECASE)
    ]


def _warn_if_rows_incomplete(analysis: Form3Analysis) -> None:
    """Flag a row-sum that disagrees with the document's own figure.

    The document carries its sold-receivables balance into the
    reconciliation table; that figure is authoritative. If summing the
    rows we managed to read disagrees with it, rows were missed — these
    per-unit tables run to hundreds of rows at low OCR confidence.
    """
    captured = len(analysis.sold_rows)
    if not captured or analysis.sold_totals_source != "row_sum":
        return
    cited = analysis.balance_receivables_sold
    summed = analysis.sold_totals.balance
    if not cited.found or summed is None:
        return
    try:
        if abs(float(summed) - float(cited.amount)) <= abs(float(cited.amount)) * 0.01:
            return
    except (TypeError, ValueError):
        return
    analysis.warnings.append(
        f"Summing the {captured} unit rows read from the sold-inventory table gives "
        f"{summed}, but the document carries {cited.amount} into its own "
        "reconciliation. Rows were missed or misread on these dense pages — treat "
        "the per-unit list as a partial sample and use the document's figure."
    )


def _lines_between(views: list[_PageView], start: _Anchor,
                   end: Optional[_Anchor]) -> list[tuple[_PageView, Row]]:
    """Every line from a table's heading to the next section, with its page."""
    return [
        (view, row) for view in views for row in view.rows
        if not _position_of(view, row) < start
        and (end is None or _position_of(view, row) < end)
    ]


def _printed_total_row(views: list[_PageView], start: _Anchor,
                       end: Optional[_Anchor], count: int = 3) -> Optional[UnitRow]:
    """The table's own TOTAL row, preferred over summing OCR'd rows.

    On a table of several hundred rows, OCR will drop or garble some;
    the document's printed total is a far more reliable figure than a
    sum of whatever rows happened to be read correctly.
    """
    for view in views:
        for row in view.rows:
            position = _position_of(view, row)
            if position < start or (end is not None and not (position < end)):
                continue
            if not re.search(r"\bTOTAL\b", row.text, re.IGNORECASE):
                continue
            numbers = [normalize_amount(w.text)
                       for w in sorted(row.words, key=lambda w: w.x0)
                       if is_money(w.text) or is_numeric(w.text)]
            numbers = [n for n in numbers if n]
            amounts = [n for n in numbers if float(n) >= 100000]
            if len(amounts) < count:
                continue
            # The area total is whatever smaller figure precedes the amounts.
            areas = [n for n in numbers[:numbers.index(amounts[-count])]
                     if 0 < float(n) < 100000]
            total = UnitRow(
                granularity="aggregate", carpet_area=areas[-1] if areas else None,
                page=view.number,
                raw_cells=[w.text for w in sorted(row.words, key=lambda w: w.x0)],
            )
            if count == 1:
                total.ready_reckoner_valuation = amounts[-1]
            else:
                total.consideration, total.received, total.balance = amounts[-3:]
            return total
    return None


def _derive_sold_totals(analysis: Form3Analysis) -> None:
    """Prefer a printed TOTAL row; fall back to summing extracted rows."""
    if not analysis.sold_rows:
        return
    totals = UnitRow(granularity="aggregate")
    for attr in ("consideration", "received", "balance"):
        values = [getattr(r, attr) for r in analysis.sold_rows if getattr(r, attr)]
        numeric = []
        for v in values:
            try:
                numeric.append(float(v))
            except (TypeError, ValueError):
                continue
        if numeric:
            total = sum(numeric)
            setattr(totals, attr, str(int(total)) if float(total).is_integer() else str(total))
    totals.page = analysis.sold_rows[0].page
    analysis.sold_totals = totals


def _ready_reckoner_rate(view: _PageView) -> Optional[Value]:
    for _, row in view.find_rows(L.READY_RECKONER_RE, skip_claimed=False):
        for word in sorted(view.context_words(row, reach_factor=2.2), key=lambda w: (w.cy, w.x0)):
            if is_money(word.text):
                return Value(amount=normalize_amount(word.text), raw_text=word.text,
                             page=view.number, confidence=word.confidence, status="found")
    return None


# --- reconciliation / bank / finance ----------------------------------------

def _extract_reconciliation(analysis: Form3Analysis, views: list[_PageView]) -> None:
    pages = _section_pages(analysis, "reconciliation")
    if not pages:
        return
    scope = [v for v in views if v.number in pages]
    for key, _label, pattern in L.RECONCILIATION_FIELDS:
        if key == "unsold_area":
            _assign_area(analysis, views, pattern, scope)
            continue
        _assign_first(analysis, key, views, pattern, scope=scope)

    for view in scope:
        for _, row in view.find_rows(re.compile(r"Amount\s+to\s+be\s+deposited|lesser\s+than\s+1|greater\s+than\s+1",
                                                re.IGNORECASE), skip_claimed=False):
            amounts = row.money_words()
            if amounts and analysis.deposit_amount.status != "found":
                analysis.deposit_amount = Value(
                    amount=normalize_amount(amounts[-1].text), raw_text=amounts[-1].text,
                    page=view.number, confidence=amounts[-1].confidence, status="found")

    # "NA" in the amount column outranks the 70%/100% quoted in the question.
    for view in scope:
        for _, row in view.find_rows(re.compile(r"deposited\s+in", re.IGNORECASE), skip_claimed=False):
            band = view.band_for(row)
            marker = next((w for w in (band or row).words
                           if re.fullmatch(r"N\.?A\.?", w.text.strip(" |"))), None)
            if marker:
                analysis.deposit_rule_percent = Value(
                    raw_text="NA", page=view.number,
                    confidence=marker.confidence, status="found")
                return

    # Where the 70% and 100% cases are separate lines, the one given an amount applies.
    for view in scope:
        filled = []
        for percent, wording in (("70", r"greater\s+than\s+1"), ("100", r"lesser\s+than\s+1")):
            for _, row in view.find_rows(re.compile(wording, re.IGNORECASE), skip_claimed=False):
                band = view.band_for(row)
                if band and any(is_money(w.text) for w in band.words):
                    filled.append(percent)
        if len(filled) == 1:
            analysis.deposit_rule_percent = Value(
                amount=filled[0], raw_text=f"{filled[0]}%", page=view.number,
                confidence=view.confidence, status="found")
            return

    for view in scope:
        match = L.DEPOSIT_RULE_RE.search(view.page.text)
        if match:
            analysis.deposit_rule_percent = Value(
                amount=match.group(1), raw_text=match.group(0),
                page=view.number, confidence=view.confidence, status="found")
            break


def _assign_area(analysis: Form3Analysis, views: list[_PageView],
                 pattern: re.Pattern, scope: list[_PageView]) -> None:
    """Balance unsold area is an area, not an amount.

    Picking the nearest number outright grabs the rupee figure printed
    alongside it, so comma-grouped money is excluded and a decimal
    area (optionally followed by a Sq.Mtr unit) is preferred.
    """
    for view in scope:
        for _, row in view.find_rows(re.compile(r"unsold\s+area", re.IGNORECASE), skip_claimed=False):
            below = row.y0 + 5 * view.line_height
            marker = next((w for r in view.rows if row.y0 <= r.y0 <= below for w in r.words
                           if re.fullmatch(r"N\.?A\.?", w.text.strip(" |"))), None)
            if marker:
                analysis.unsold_area = Value(raw_text="NA", page=view.number,
                                             confidence=marker.confidence, status="found")
                return
    for view in scope:
        for index, row in view.find_rows(pattern, skip_claimed=True):
            label_x = _label_end_x(row, pattern)
            areas = []
            for word in view.context_words(row):
                text = word.text.strip()
                grouped_area = re.fullmatch(r"\d{1,2},\d{3}\.\d{2}", text)
                if word.x1 <= label_x or ((is_money(text) or "," in text) and not grouped_area):
                    continue
                if not is_numeric(text) or normalize_amount(text) is None:
                    continue
                areas.append(word)
            if not areas:
                continue
            # An area is printed with decimals ("3282.35 Sq.Mtrs."); bare
            # integers nearby are row numbers, not areas.
            decimals = [w for w in areas if "." in w.text]
            chosen = max(decimals or areas, key=lambda w: float(normalize_amount(w.text)))
            view.claimed.add(index)
            analysis.unsold_area = Value(
                amount=normalize_amount(chosen.text), raw_text=chosen.text.strip(),
                page=view.number, confidence=chosen.confidence, status="found")
            return


def _extract_bank_and_finance(analysis: Form3Analysis, views: list[_PageView]) -> None:
    bank_pages = _section_pages(analysis, "bank_account")
    if bank_pages:
        scope = [v for v in views if v.number in bank_pages]
        for key, _label, pattern in L.BANK_FIELDS:
            _assign_first(analysis, key, views, pattern, scope=scope)

    finance_pages = _section_pages(analysis, "means_of_finance")
    if finance_pages:
        scope = [v for v in views if v.number in finance_pages]
        for view in scope:
            previous = ""
            columns: list[int] = []
            for row in view.rows:
                money = row.money_words()
                # Drop amounts, table-rule debris and stray single letters.
                label = re.sub(r"[\d,./%|=_~:;*'\"‘’“”{}\[\]-]+|\b(?!A\b)[A-Za-z]\b", " ", row.text)
                label = " ".join(label.split())
                # "Total Borrowed Funds (Secured)" wraps above its amounts.
                if label.lower().startswith("drawdown") and "funds" in previous.lower():
                    label = f"{previous} {label}"
                if len(label) >= 6:
                    previous = label
                if len(money) < 1 or len(label) < 6:
                    continue
                if not re.search(r"funds|receipts?|borrowed|own|total", label, re.IGNORECASE):
                    continue
                # A blank column must stay blank, not shift the others left.
                if len(money) == 3:
                    columns = [w.x1 for w in money]
                elif columns:
                    slots: list[Optional[Word]] = [None, None, None]
                    for word in money:
                        slots[min(range(3), key=lambda i: abs(columns[i] - word.x1))] = word
                    money = slots
                analysis.finance_rows.append({
                    "particulars": label[:80],
                    "amounts": [normalize_amount(w.text) if w else None for w in money],
                    "raw": [w.text if w else "-" for w in money],
                    "page": view.number,
                })


def _extract_bank_accounts(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Every designated account's own block; a filing may list more than one."""
    heading = re.compile(r"Bank\s+Account\s+Details?\s*[-–:]\s*(\S.*)$", re.IGNORECASE)
    fields = (("opening", r"Opening\s+Balance"), ("deposits", r"\bDeposits\b"),
              ("withdrawals", r"\bWithdrawals\b"), ("closing", r"Closing\s+Balance"))
    name, account = None, None
    for view in views:
        for row in view.rows:
            title = heading.search(row.text)
            if title and not re.match(r"Actual|Designated", title.group(1), re.IGNORECASE):
                name = title.group(1).strip(" |")
            for key, pattern in fields:
                label = re.search(pattern, row.text, re.IGNORECASE)
                if not label:
                    continue
                if key == "opening":
                    account = {"account": name, "opening": None, "deposits": None,
                               "withdrawals": None, "closing": None, "page": view.number}
                    analysis.bank_accounts.append(account)
                    name = None
                if account is None:
                    continue
                words = sorted(row.words, key=lambda w: w.x0)
                amounts = [w for w in words if is_money(w.text)]
                if amounts:
                    account[key] = normalize_amount(amounts[-1].text)
                elif words and NIL_RE.match(words[-1].text.strip(" |")):
                    account[key] = "-"

    # The account's own block is more reliable than a "Deposits" found anywhere
    # ("security deposits" sits in the cost tables).
    if len(analysis.bank_accounts) == 1:
        account = analysis.bank_accounts[0]
        for attr, key in (("bank_deposits", "deposits"), ("bank_withdrawals", "withdrawals"),
                          ("bank_closing_balance", "closing")):
            if account[key] is not None:
                setattr(analysis, attr, Value(
                    amount=None if account[key] == "-" else account[key], raw_text=account[key],
                    page=account["page"], status="found"))

    if len(analysis.bank_accounts) > 1:
        # No single printed figure answers "deposits" then, and taking one
        # account's deposits with another's closing balance would be wrong.
        analysis.bank_deposits = Value()
        analysis.bank_withdrawals = Value()
        analysis.bank_closing_balance = Value()
        analysis.warnings.append(
            f"{len(analysis.bank_accounts)} designated bank accounts are listed; "
            "see the account-wise table rather than a single deposits figure.")


def _extract_ca_comments(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Table G: one ruled cell per comment."""
    start = _find_anchor(views, re.compile(r"Comments?\s*/?\s*Observations?\s+of", re.IGNORECASE))
    if not start:
        return
    end = re.compile(r"(?i:Yours\s+Faithfully|Agreed\s+and|Signature\s+of)|^\W*For\s+[A-Z]")
    comments: list[str] = []
    for view in views:
        if view.number != start.page:
            continue
        for band in view.bands or view.rows:
            if not start < _position_of(view, band):
                continue
            if end.search(band.text):
                break
            # The cell's printed lines, then the serial number and rule debris removed.
            lines = [sorted(row.words, key=lambda w: w.x0) for row in view.rows
                     if band.y0 <= (row.y0 + row.y1) / 2 < band.y1] or [band.words]
            words = []
            for line in lines:
                line = [w for w in line if not re.fullmatch(r"[|_\[\]]+", w.text)]
                if line and re.fullmatch(r"\d{1,2}", line[0].text):
                    line = line[1:]  # the serial-number column
                words += line
            text = " ".join(w.text for w in words)
            text = text.strip(" |_-")
            if len(re.findall(r"[A-Za-z]", text)) >= 15:
                comments.append(text)
    if comments:
        analysis.ca_comments = Value(
            raw_text=" | ".join(f"{i}. {c}" for i, c in enumerate(comments, 1)),
            page=start.page, status="found")


# --- CA sign-off --------------------------------------------------------------

def _extract_signoff(analysis: Form3Analysis, views: list[_PageView]) -> None:
    for view in views:
        text = view.page.text
        if analysis.ca_frn.status != "found":
            match = L.FRN_RE.search(text)
            if match:
                analysis.ca_frn = Value(raw_text=match.group(1), page=view.number,
                                        confidence=view.confidence, status="found")
        if analysis.ca_membership_no.status != "found":
            match = L.MEMBERSHIP_RE.search(text)
            if match:
                analysis.ca_membership_no = Value(raw_text=match.group(1), page=view.number,
                                                  confidence=view.confidence, status="found")
        if analysis.ca_name.status != "found":
            # The signatory's name sits on the line(s) just above the membership number.
            match = re.search(
                r"\b(CA\.?[ \t]+[A-Z][A-Za-z.]*(?:[ \t]+(?!Date\b|Place\b)[A-Z][A-Za-z.]*){1,3})[^\n]*\n"
                r"(?:[^\n]*\n){0,2}?[^\n]*(?:Membership|\bM\.?[ \t]?No\b)", text)
            if match:
                name = re.sub(r"(?:[ \t]+[A-Z]{1,2})+$", "", match.group(1))
                analysis.ca_name = Value(raw_text=name, page=view.number,
                                         confidence=view.confidence, status="found")
        if analysis.ca_udin.status != "found":
            match = L.UDIN_RE.search(text)
            if match:
                analysis.ca_udin = Value(raw_text=match.group(1), page=view.number,
                                         confidence=view.confidence, status="found")
        if analysis.certificate_place.status != "found":
            match = L.PLACE_RE.search(text)
            if match:
                word = next((w for w in view.page.words if match.group(1) in w.text), None)
                unsure = word is not None and word.confidence < 75
                analysis.certificate_place = Value(
                    raw_text=match.group(1), page=view.number,
                    confidence=word.confidence if unsure else view.confidence,
                    status="ambiguous" if unsure else "found")
        if analysis.ca_firm.status != "found":
            firm = _ca_firm_from(view)
            if firm:
                analysis.ca_firm = firm

    _settle_frn(analysis, views)
    _footer_address(analysis, views)

    # "<Name> & Associates" printed just above "Chartered Accountants" is a
    # cleaner reading of the firm than a stylised letterhead.
    for view in views:
        match = re.search(
            r"^\W*([A-Z][A-Za-z.]*(?:[ \t]+[A-Z][A-Za-z.]*){0,4}[ \t]*&[ \t]*(?:Associates|Co\b\.?))[^\n]*\n"
            r"[^\n]*(?i:chartered\s+accountants?)", view.page.text, re.MULTILINE)
        if match:
            analysis.ca_firm = Value(raw_text=match.group(1), page=view.number,
                                     confidence=view.confidence, status="found")
            break

    # A signature often crosses the name on one page but not another, so the
    # line above "Membership Number" is re-read on each and the fullest kept.
    if analysis.ca_name.status != "found":
        names = []
        for view in views:
            for _, row in view.find_rows(re.compile(r"Membership\s+Number", re.IGNORECASE),
                                         skip_claimed=False):
                if view.page.gray is None:
                    continue
                left = min(w.x0 for w in row.words) - 20
                right = max(w.x1 for w in row.words)
                for above, gap in ((2.2, 2), (1.8, 4)):
                    text = ocr.read_text(view.page.gray, (
                        left, row.y0 - above * view.line_height, right, row.y0 - gap))
                    match = re.search(r"\bCA[ \t.]+[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]*\.?){1,3}", text)
                    if match:
                        names.append((view, match.group(0)))
        if names:
            spelled = [n for _, n in names]
            view, name = max(names, key=lambda n: (spelled.count(n[1]), len(n[1])))
            analysis.ca_name = Value(raw_text=name, page=view.number,
                                     confidence=view.confidence, status="found")

    # A signatory without "CA": the name a line or two above "Partner".
    if analysis.ca_name.status != "found":
        for view in views:
            match = re.search(
                r"^\W*(?!Chartered|Yours|Agreed|Signature|For\b)"
                r"([A-Z][a-z]+(?:[ \t]+[A-Z][A-Za-z.]*){1,3})\W*\n(?:[^\n]*\n){0,3}?"
                r"[^\n]*\b(?:Partner|Proprietor)\b", view.page.text, re.MULTILINE)
            if match:
                analysis.ca_name = Value(raw_text=match.group(1), page=view.number,
                                         confidence=view.confidence, status="found")
                break

    # The sign-off's UDIN comes last; an earlier one may be a superseded
    # certificate quoted in the comments. After the year and membership number
    # come six letters, so a zero there is an "O".
    udins = [(view, m.group(1)) for view in views for m in L.UDIN_RE.finditer(view.page.text)]
    if udins:
        view, udin = udins[-1]
        if len(udin) == 18:
            udin = udin[:8] + udin[8:14].replace("0", "O") + udin[14:]
        analysis.ca_udin = Value(raw_text=udin, page=view.number,
                                 confidence=view.confidence, status="found")

    if analysis.ca_firm.raw_text:
        analysis.ca_firm.raw_text = re.sub(r"^For\s+", "", analysis.ca_firm.raw_text)
        if "&" in analysis.ca_firm.raw_text:  # "CA" read off the institute's logo
            analysis.ca_firm.raw_text = re.sub(r"^CA\s+", "", analysis.ca_firm.raw_text)

    if analysis.ca_office_address.status != "found":
        for view in views:
            match = re.search(r"^\W*[O0]?ffice\s*#\s*([^\n]{10,200}?\d{6})", view.page.text, re.MULTILINE)
            if match:
                analysis.ca_office_address = Value(
                    raw_text=f"# {match.group(1)}", page=view.number,
                    confidence=view.confidence, status="found")
                break

    # The firm named under the membership number is printed in plain black
    # type, unlike a coloured letterhead.
    for view in views:
        match = re.search(
            r"Membership[^\n]*\n\W*([A-Z][A-Za-z.,]*(?:[ \t]+[A-Za-z.,]+){0,4}?[ \t]+(?:and|&)[ \t]+Associates(?:[ \t]+LLP)?)",
            view.page.text)
        if match:
            analysis.ca_firm = Value(raw_text=match.group(1), page=view.number,
                                     confidence=view.confidence, status="found")
            break

    if analysis.ca_office_address.status != "found":
        address = _repeated_letterhead(views)
        if address:
            analysis.ca_office_address = address

    # An unlabelled letterhead address: street line, city and PIN, then e-mail.
    if analysis.ca_office_address.status != "found":
        for view in views:
            match = re.search(
                r"^[^A-Za-z\n]*([A-Z][^\n]{8,70}?),?[ \t]*\n\W*([A-Z][A-Za-z ,.-]{4,60}\d{6})[^\n]{0,40}(?i:e-?mail)",
                view.page.text, re.MULTILINE)
            if match:
                street = _common_reading(views, match.group(1).strip(" ,"))
                analysis.ca_office_address = Value(
                    raw_text=f"{street}, {match.group(2)}", page=view.number,
                    confidence=view.confidence, status="found")
                break

    if analysis.ca_office_address.status != "found" and views:
        address = _letterhead_address(views[0])
        if address:
            analysis.ca_office_address = address

    # The certificate's own signing date: look near the sign-off block.
    for view in reversed(views):
        if not L.CA_FIRM_RE.search(view.page.text):
            continue
        match = re.search(r"Date\s*[:\-]+\s*" + L.DATE_RE.pattern, view.page.text, re.IGNORECASE)
        if match:
            analysis.certificate_date = Value(raw_text=match.group(1), page=view.number,
                                              confidence=view.confidence, status="found")
            break

    places = {m.group(1).lower() for view in views for m in L.PLACE_RE.finditer(view.page.text)}
    if len(places) > 1 and analysis.certificate_place.status == "found":
        analysis.certificate_place.status = "ambiguous"
        analysis.warnings.append(
            "The signing place reads differently on different pages (probably handwritten); "
            "check it on the page.")

    if analysis.ca_udin.status != "found":
        analysis.warnings.append(
            "No UDIN found. Not every Form 3 prints one, so this is not necessarily "
            "an error — but without it the certificate's authenticity cannot be "
            "checked against the ICAI register."
        )


def _settle_frn(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """Where pages disagree on the firm number, re-read each and take the majority."""
    found = [(view, m.group(1)) for view in views for m in L.FRN_RE.finditer(view.page.text)]
    if len({value for _, value in found}) < 2:
        return
    votes = [value for _, value in found]
    for view, value in found:
        word = next((w for w in view.page.words if value in w.text), None)
        if word is None or view.page.gray is None:
            continue
        again = L.FRN_RE.search(ocr.read_text(
            view.page.gray, (word.x0 - 6, word.y0 - 8, word.x1 + 6, word.y1 + 8)))
        if again:
            votes += [again.group(1)] * 2
    best = max(votes, key=votes.count)
    analysis.ca_frn = Value(
        raw_text=best, page=next(v.number for v, _ in found), status="found",
        confidence=analysis.ca_frn.confidence)


def _footer_address(analysis: Form3Analysis, views: list[_PageView]) -> None:
    """"Head Office : ... || Branch : ..." printed side by side at the page foot."""
    if analysis.ca_office_address.status == "found":
        return
    for view in views:
        for index, row in view.find_rows(re.compile(r"Head\s+Office\s*:"), skip_claimed=False):
            branch = next((w for w in row.words if w.text.startswith("Branch")), None)
            split = branch.x0 - 10 if branch else float("inf")
            lines = view.rows[index:index + 2]
            columns = []
            for left, right in ((0, split), (split, float("inf"))):
                words = [w for line in lines for w in sorted(line.words, key=lambda w: w.x0)
                         if left <= w.x0 < right]
                if not words or view.page.gray is None:
                    continue
                text = ocr.read_text(view.page.gray, (
                    min(w.x0 for w in words) - 6, min(w.y0 for w in words) - 6,
                    max(w.x1 for w in words) + 6, max(w.y1 for w in words) + 6))
                text = re.sub(r"(\d)\s*™", r"\1nd", text)  # a raised "nd"
                columns.append(" ".join(text.split()).strip(" |"))
            if columns:
                analysis.ca_office_address = Value(
                    raw_text="; ".join(columns), page=view.number,
                    confidence=view.confidence, status="found")
                return


def _repeated_letterhead(views: list[_PageView]) -> Optional[Value]:
    """An "Office No. ..., City - PIN" line repeated at the top of each page.

    Some pages crop or garble it, so the reading closest to all the others
    is the one kept.
    """
    readings = []
    for view in views:
        height = view.page.gray.shape[0] if view.page.gray is not None else 0
        for row in view.rows:
            if (row.y1 < 0.2 * height and re.search(r"Office\s+No", row.text)
                    and re.search(r"\d{6}", row.text) and "Branch" not in row.text):
                text = row.text
                if not text.isascii():
                    text = ocr.read_text(view.page.gray, (
                        0, row.y0 - 6, view.page.gray.shape[1], row.y1 + 6))
                if "Office" in text:
                    readings.append((view, " ".join(text.split()).strip(" .,|")))
    if not readings:
        return None
    similarity = lambda text: sum(
        difflib.SequenceMatcher(None, text, other).ratio() for _, other in readings)
    view, text = max(readings, key=lambda r: (similarity(r[1]), len(r[1])))
    return Value(raw_text=text, page=view.number, confidence=view.confidence, status="found")


def _letterhead_address(view: _PageView) -> Optional[Value]:
    """An unlabelled address block at the top of the first page, ending in a PIN code."""
    height = view.page.gray.shape[0] if view.page.gray is not None else 0
    pins = [w for w in view.page.words
            if w.y1 < 0.2 * height and re.fullmatch(r"\d{6}[.,]?", w.text)]
    if not pins:
        return None
    pin = pins[0]
    step = 2.6 * view.line_height
    lines: list[list[Word]] = []
    bottom = pin.cy
    # Walk upward from the PIN's line while lines keep following closely.
    rows = [r for r in view.rows if (r.y0 + r.y1) / 2 <= pin.y1]
    for row in sorted(rows, key=lambda r: -(r.y0 + r.y1)):
        centre = (row.y0 + row.y1) / 2
        if bottom - centre > step:
            break
        lines.append(sorted(row.words, key=lambda w: w.x0))
        bottom = centre
    if len(lines) < 2:
        return None
    # The block's left edge is where the PIN's own line starts; anything further
    # left is the logo and firm name printed beside it.
    last = lines[0]
    start = 0
    for i in range(1, len(last)):
        if last[i].x0 - last[i - 1].x1 > 2 * view.line_height:
            start = i
    edge = last[start].x0 - 1.5 * view.line_height
    blocks = [[w for w in words if w.x0 >= edge] for words in reversed(lines)]
    text = " ".join(w.text for block in blocks for w in block)
    blocks = [b for b in blocks if not re.search(
        r"chartered|&\s*associates|&\s*co\b", " ".join(w.text for w in b), re.IGNORECASE)]
    used = [w for block in blocks for w in block]
    if not used:
        return None
    text = " ".join(w.text for w in used)
    again = not text.isascii() and ocr.read_text(view.page.gray, (
        edge, min(w.y0 for w in used) - 6, max(w.x1 for w in used) + 10, max(w.y1 for w in used) + 6))
    if again:
        text = " ".join(again.split())
    return Value(raw_text=text.strip(" ,"), page=view.number,
                 confidence=view.confidence, status="found")


def _common_reading(views: list[_PageView], line: str) -> str:
    """The most frequent reading of a line the letterhead repeats on each page."""
    tail = " ".join(line.split()[-2:])
    if len(tail.split()) < 2:
        return line
    readings = [
        text.strip(" ,;:.-_|'‘’")
        for view in views for text in view.page.text.splitlines() if tail in text
    ]
    best = max(readings, key=readings.count, default=line)
    return best if readings.count(best) > 1 else line


def _ca_firm_from(view: _PageView) -> Optional[Value]:
    """Firm name sits directly above or beside 'Chartered Accountant(s)'.

    The phrase also occurs in the certificate's own title ("CHARTERED
    ACCOUNTANT'S CERTIFICATE"), which is not a firm name — rows that
    look like a heading are skipped rather than reported as the firm.
    """
    for index, row in enumerate(view.rows):
        if not L.CA_FIRM_RE.search(row.text):
            continue
        if L.NOT_A_FIRM_RE.search(row.text):
            continue
        cleaned = re.sub(r"chartered\s+accountants?", "", row.text, flags=re.IGNORECASE)
        cleaned = cleaned.strip(" ,.:-_|'")
        if len(cleaned) >= 4 and not L.NOT_A_FIRM_RE.search(cleaned):
            return Value(raw_text=cleaned[:80], page=view.number,
                         confidence=view.confidence, status="found")
        if index > 0:
            above = view.rows[index - 1].text.strip(" ,.:-_|'")
            if len(above) >= 4 and not L.NOT_A_FIRM_RE.search(above):
                return Value(raw_text=above[:80], page=view.number,
                             confidence=view.confidence, status="found")
    return None


# --- helpers ------------------------------------------------------------------

def _section_pages(analysis: Form3Analysis, key: str) -> list[int]:
    for section in analysis.sections:
        if section.key == key:
            return section.pages
    return []


def _first_match(text: str, pattern: re.Pattern) -> Optional[str]:
    match = pattern.search(text)
    return match.group(1) if match else None


def _add_coverage_warnings(analysis: Form3Analysis) -> None:
    if analysis.project_name.status != "found" and analysis.project_name_from_manifest:
        analysis.warnings.append(
            f"Project name was not found in this document's own text — not even in "
            f"the compliance sentence most filings use. Showing "
            f"'{analysis.project_name_from_manifest}' from the supplied manifest "
            "instead; this is how the file was labeled when supplied, not something "
            "the document itself confirms."
        )
    if analysis.layout_style == "unknown":
        analysis.warnings.append(
            "Could not determine whether this filing uses one cost table with "
            "Estimated/Incurred columns or two separate tables; cost figures may "
            "be attributed to the wrong basis."
        )
    missing = [s.title for s in analysis.sections if not s.present]
    if missing:
        analysis.warnings.append(
            "Sections not present in this filing (not necessarily an error — the two "
            "real samples differ in which tables they include): " + "; ".join(missing)
        )
    if analysis.sold_rows:
        kinds = {r.granularity for r in analysis.sold_rows}
        if kinds == {"aggregate"}:
            analysis.warnings.append(
                "The sold-inventory annexure is aggregated (one row per building or "
                "floor range), not listed flat-by-flat. Per-unit figures are not "
                "available in this filing."
            )
        else:
            identified = sum(1 for r in analysis.sold_rows if r.unit_number)
            total = len(analysis.sold_rows)
            if identified < total:
                analysis.warnings.append(
                    f"Only {identified} of {total} per-unit rows carry a readable flat "
                    "number — OCR dropped the narrow left-hand identity columns on "
                    "these dense pages. The amounts on those rows were still read, "
                    "but they cannot be attributed to a specific flat."
                )
