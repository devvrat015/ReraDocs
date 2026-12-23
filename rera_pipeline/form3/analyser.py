"""Form 3 analyser: turn OCR'd pages into the standard Form 3 record."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import ocr
from ..ocr import Word
from . import labels as L
from .grid import (
    NIL_RE, PERCENT_RE, Row, assign_to_columns, build_rows, detect_rules,
    empty_band_ranges, is_money, is_numeric, money_column_bounds, normalize_amount,
    rows_from_rules,
)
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
                setattr(analysis, key, Value(
                    amount=None, raw_text=tail[:160], page=view.number,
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
        _fill_cost_line(line, views, pattern, split, boundary, receivables)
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
    if split:
        total.estimated = _first_money(views, L.TOTAL_ESTIMATED, before=boundary,
                                       reach_factor=_TOTALS_REACH) or Value()
        total.incurred = _first_money(views, L.TOTAL_INCURRED, after=boundary,
                                      before=receivables,
                                      reach_factor=_TOTALS_REACH) or Value()
    else:
        total.estimated = _first_money(views, L.TOTAL_ESTIMATED,
                                       reach_factor=_TOTALS_REACH) or Value()
        total.incurred = _first_money(views, L.TOTAL_INCURRED,
                                      reach_factor=_TOTALS_REACH) or Value()
    analysis.total_cost = total
    _flag_duplicate_amounts(analysis)


def _fill_cost_line(line: CostLine, views: list[_PageView], pattern: re.Pattern,
                    split: bool, boundary: Optional[_Anchor],
                    receivables: Optional[_Anchor],
                    reach_factor: float = 1.2) -> None:
    if split:
        line.estimated = _first_money(views, pattern, before=boundary,
                                      reach_factor=reach_factor) or Value()
        line.incurred = _first_money(views, pattern, after=boundary,
                                     before=receivables,
                                     reach_factor=reach_factor) or Value()
        return

    # Merged layout: the same row carries both columns, left-to-right.
    for view in views:
        for _, row in view.find_rows(pattern, skip_claimed=False):
            values = _row_values(view, row, pattern, reach_factor=reach_factor)
            if not values:
                continue
            line.estimated = values[0]
            if len(values) > 1:
                line.incurred = values[1]
            return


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
                reach_factor: float = 1.2) -> list[Value]:
    """Values belonging to a label, left-to-right.

    Looks in the label's enclosing cell (or vertical window), not just
    the label's own text line, because these layouts routinely print an
    amount on an adjacent line of the same cell. Candidates must sit to
    the right of the label text so a neighbouring row's label can't be
    read as a value.
    """
    label_x = _label_end_x(row, label_pattern)
    center = (row.y0 + row.y1) / 2

    numeric: list[Word] = []
    nil_markers: list[Word] = []
    for word in view.context_words(row, reach_factor=reach_factor):
        if word.x1 <= label_x:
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
                 reach_factor: float = 1.2) -> Optional[Value]:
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
            values = _row_values(view, row, pattern, reach_factor=reach_factor)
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
            if value.found and value.amount:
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

    if sold_start:
        end = unsold_start or recon_start
        analysis.sold_rows = _rows_between(views, sold_start, end, min_money=2)
        printed = _printed_total_row(views, sold_start, end)
        if printed:
            analysis.sold_totals = printed
            analysis.sold_totals_source = "printed"

    if unsold_start:
        end = recon_start if (recon_start and unsold_start < recon_start) else None
        # Unsold units have no sale yet, so their rows carry a single
        # valuation amount rather than the consideration/received/
        # balance triple of the sold table.
        analysis.unsold_rows = _rows_between(views, unsold_start, end,
                                             min_money=1, unsold=True)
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


def _rows_between(views: list[_PageView], start: _Anchor, end: Optional[_Anchor],
                  min_money: int, unsold: bool = False) -> list[UnitRow]:
    """Read a receivables table using column positions fixed across the section.

    Column x-ranges are computed once from every row in the section,
    then each row's values are placed into those columns. Reading
    values positionally per row instead (first money = consideration,
    last = balance) corrupts every row where OCR dropped a cell,
    because the remaining values shift along one slot.
    """
    in_section: list[tuple[_PageView, Row]] = []
    for view in views:
        for row in view.rows:
            position = _position_of(view, row)
            if position < start:
                continue
            if end is not None and not (position < end):
                continue
            in_section.append((view, row))

    bounds = money_column_bounds([row for _, row in in_section])
    rows: list[UnitRow] = []
    for view, row in in_section:
        unit_row = _unit_row_from(view, row, bounds, min_money=min_money, unsold=unsold)
        if unit_row is not None:
            rows.append(unit_row)
    return rows


def _printed_total_row(views: list[_PageView], start: _Anchor,
                       end: Optional[_Anchor]) -> Optional[UnitRow]:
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
            amounts = [normalize_amount(w.text) for w in row.money_words()]
            amounts = [a for a in amounts if a]
            if len(amounts) < 3:
                continue
            return UnitRow(
                granularity="aggregate", consideration=amounts[-3],
                received=amounts[-2], balance=amounts[-1], page=view.number,
                raw_cells=[w.text for w in sorted(row.words, key=lambda w: w.x0)],
            )
    return None


# ASCII-only digits: "\d" also matches Devanagari numerals, which appear
# throughout the Marathi pages and are never flat numbers here.
_WING_RE = re.compile(r"^WING[\s\-]*0?[0-9]+$", re.IGNORECASE)
_FLAT_RE = re.compile(r"^[0-9]{3,4}[A-Z]?$")


def _unit_row_from(view: _PageView, row: Row, bounds: list[tuple[float, float]],
                   min_money: int = 2, unsold: bool = False) -> Optional[UnitRow]:
    """One receivables row, with values placed by column rather than order.

    Identity fields are read from whole words only. A previous version
    regex-searched the row's concatenated text for a 3-4 digit number,
    which happily matched digits *inside* a rupee amount — "6,159,047"
    produced flat number 159. Fabricated identifiers are worse than
    missing ones, so a unit number is only accepted when it stands as
    its own token to the left of the money columns.
    """
    money = row.money_words()
    if len(money) < min_money:
        return None
    if re.search(r"\bTOTAL\b", row.text, re.IGNORECASE):
        return None  # printed totals are handled separately

    first_money_x = min((w.x0 for w in money), default=float("inf"))
    identity = [w for w in sorted(row.words, key=lambda w: w.x0) if w.x1 <= first_money_x]

    wing = next((w.text.upper() for w in identity if _WING_RE.match(w.text.strip())), None)
    area = next((w.text for w in identity
                 if is_numeric(w.text) and not is_money(w.text)
                 and "." in w.text and len(w.text) <= 8), None)
    unit = next((w.text.strip() for w in identity
                 if _FLAT_RE.match(w.text.strip()) and w.text.strip() != area), None)

    if unsold:
        # Distinct field from `consideration`: this is a ready-reckoner
        # (government-rate) estimate, never an agreement price — nothing
        # has sold yet for these rows. See UnitRow's docstring.
        granularity = "unit" if (wing or unit) else "aggregate"
        return UnitRow(
            granularity=granularity, wing=wing,
            unit_number=unit if granularity == "unit" else None,
            carpet_area=area, ready_reckoner_valuation=normalize_amount(money[-1].text),
            page=view.number,
            raw_cells=[w.text for w in sorted(row.words, key=lambda w: w.x0)],
        )
    elif len(money) >= 3:
        # A row carrying all three amounts is unambiguous — read them in
        # order. Column fitting adds nothing here and, on a sparse table
        # where the section-wide ranges are fitted to few samples, can
        # drop the first value entirely.
        amounts = [normalize_amount(w.text) for w in money]
        consideration, received, balance = amounts[-3:]
    elif len(bounds) >= 3:
        # An incomplete row is where columns matter: they reveal *which*
        # cell is missing, instead of letting the remaining values shift
        # left into the wrong headings.
        slots = assign_to_columns(row, bounds)
        picked = [normalize_amount(w.text) if w else None for w in slots]
        consideration, received, balance = picked[-3:]
    else:
        # Fewer than three amounts and no column grid to say which is
        # missing. The right-most two are received and balance in both
        # templates; consideration is left unknown rather than filled
        # with a duplicate of one of them.
        amounts = [normalize_amount(w.text) for w in money]
        if len(amounts) >= 2:
            consideration, received, balance = None, amounts[-2], amounts[-1]
        else:
            consideration, received, balance = amounts[0], None, None

    granularity = "unit" if (wing or unit) else "aggregate"
    return UnitRow(
        granularity=granularity, wing=wing,
        unit_number=unit if granularity == "unit" else None,
        carpet_area=area, consideration=consideration, received=received,
        balance=balance, page=view.number,
        raw_cells=[w.text for w in sorted(row.words, key=lambda w: w.x0)],
    )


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
        for word in sorted(view.context_words(row), key=lambda w: w.x0):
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
        for index, row in view.find_rows(pattern, skip_claimed=True):
            label_x = _label_end_x(row, pattern)
            areas = []
            for word in view.context_words(row):
                text = word.text.strip()
                if word.x1 <= label_x or is_money(text) or "," in text:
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
            for row in view.rows:
                money = row.money_words()
                label = re.sub(r"[\d,./%-]+", " ", row.text).strip()
                if len(money) < 1 or len(label) < 6:
                    continue
                if not re.search(r"funds|receipts|borrowed|own|total", label, re.IGNORECASE):
                    continue
                analysis.finance_rows.append({
                    "particulars": label[:80],
                    "amounts": [normalize_amount(w.text) for w in money],
                    "raw": [w.text for w in money],
                    "page": view.number,
                })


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
        if analysis.ca_udin.status != "found":
            match = L.UDIN_RE.search(text)
            if match:
                analysis.ca_udin = Value(raw_text=match.group(1), page=view.number,
                                         confidence=view.confidence, status="found")
        if analysis.certificate_place.status != "found":
            match = L.PLACE_RE.search(text)
            if match:
                analysis.certificate_place = Value(raw_text=match.group(1), page=view.number,
                                                   confidence=view.confidence, status="found")
        if analysis.ca_firm.status != "found":
            firm = _ca_firm_from(view)
            if firm:
                analysis.ca_firm = firm

    # The certificate's own signing date: look near the sign-off block.
    for view in reversed(views):
        if not L.CA_FIRM_RE.search(view.page.text):
            continue
        match = re.search(r"Date\s*[:\-]+\s*" + L.DATE_RE.pattern, view.page.text, re.IGNORECASE)
        if match:
            analysis.certificate_date = Value(raw_text=match.group(1), page=view.number,
                                              confidence=view.confidence, status="found")
            break

    if analysis.ca_udin.status != "found":
        analysis.warnings.append(
            "No UDIN found. Not every Form 3 prints one, so this is not necessarily "
            "an error — but without it the certificate's authenticity cannot be "
            "checked against the ICAI register."
        )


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
