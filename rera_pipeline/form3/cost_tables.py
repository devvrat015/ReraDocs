"""Read the cost tables by Form 3's own wording.

Form 3 is a prescribed format, so each cost item is recognised by the words of
the official template: misspellings are tolerated and a label may wrap over
several lines. An item owns the lines from its label to the next item's, and
its amounts are the ones printed on those lines, so a blank item cannot borrow
a neighbour's figure.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Optional

from ..ocr import Word
from .grid import is_money, normalize_amount
from .schema import CostLine, Value

# (key, shown label, phrases from the template). A key of None marks a line
# that is not collected but still ends the item above it.
TEMPLATE: list[tuple[Optional[str], str, tuple[str, ...]]] = [
    ("land_value_asr", "Land value as per ASR / acquisition cost of land",
     ("value of land ascertained annual statement rates",
      "acquisition cost of land development rights lease premium")),
    ("premium_development_rights", "Premium for development rights / FSI",
     ("premium payable obtain development rights fsi",)),
    ("tdr_acquisition", "Acquisition cost of TDR", ("acquisition cost tdr", "expenditure acquisition tdr")),
    ("state_government_payable", "Amounts payable to State Government / authorities",
     ("amounts payable state government competent authority",
      "amounts paid state government competent authority")),
    ("land_premium_redevelopment", "Land premium for redevelopment (ASR)",
     ("land premium redevelopment public authorities",
      "land premium annual statement rates redevelopment")),
    ("rehab_clearance_cost", "Rehabilitation: land clearance / encumbrance cost",
     ("cost towards clearance land encumbrances", "clearance land encumbrances removal occupants")),
    ("rehab_asr_premium", "Rehabilitation: ASR linked premium / fees",
     ("asr linked premium fees charges security deposits",)),
    (None, "", ("estimated construction cost rehab building",
                "expenditure construction rehabilitation building",
                "cost construction rehab building books accounts")),
    (None, "", ("other cost including interest borrowing rehabilitation",)),
    (None, "", ("under rehabilitation scheme",)),
    (None, "", ("development cost construction",)),
    ("construction_engineer", "Construction cost certified by Engineer",
     ("estimated cost construction certified engineer",
      "construction cost incurred certified engineer",
      "construction cost incurred including site development infrastructure")),
    ("construction_books", "Construction cost as per books, verified by CA",
     ("actual cost construction incurred books accounts verified",
      "actual cost incurred books accounts verified")),
    ("construction_permitted", "Permitted construction cost (lower of certified and books)",
     ("permitted cost construction lower", "expenditure construction minimum")),
    ("additional_items", "Additional items not in estimated cost",
     ("cost incurred additional items not included estimated",)),
    ("onsite_development", "On-site development expenditure (excl. construction)",
     ("site expenditure development entire project",
      "expenditure development entire project",
      "machineries equipment hire maintenance costs consumables",
      "salaries consultants fees site overheads")),
    ("taxes_cess", "Taxes, cess, fees, charges, premiums payable to authorities",
     ("taxes cess fees charges premiums statutory authority",)),
    ("finance_interest", "Interest / principal payable to banks, NBFCs, lenders",
     ("interest payable financial institutions scheduled banks",
      "principal sum interest payable financial institutions",
      "money lenders construction funding money borrowed construction")),
    ("subtotal_land", "Sub-total of land cost", ("sub total land cost", "subtotal land cost")),
    ("subtotal_development", "Sub-total of development cost",
     ("sub total development cost", "subtotal development cost",
      "sub total construction development cost")),
    ("total_cost", "Total cost of the project",
     ("total estimated cost real estate project", "total cost incurred real estate project",
      "total cost project estimated", "total cost project actual incurred")),
]
TOTALS = {"subtotal_land", "subtotal_development", "total_cost"}
LAND_KEYS = ["land_value_asr", "premium_development_rights", "tdr_acquisition",
             "state_government_payable", "land_premium_redevelopment",
             "rehab_clearance_cost", "rehab_asr_premium"]
DEVELOPMENT_KEYS = ["construction_engineer", "construction_books", "construction_permitted",
                    "additional_items", "onsite_development", "taxes_cess", "finance_interest"]
_NIL = re.compile(r"^(?:-{1,3}|nil|n\.?a\.?)$", re.IGNORECASE)
_SAME_WORD = 0.8  # "Interst", "Onssite"


def _words_of(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _found(cue: str, words: list[str]) -> bool:
    if cue in words:
        return True
    if len(cue) < 4:
        return False
    return any(abs(len(word) - len(cue)) <= 2
               and difflib.SequenceMatcher(None, cue, word).ratio() >= _SAME_WORD
               for word in words)


def _match(words: list[str]) -> tuple[float, int, Optional[tuple]]:
    """The template item these words best spell out: (score, cue count, item)."""
    best: tuple[float, int, Optional[tuple]] = (0.0, 0, None)
    rehab = any(word.startswith("rehab") for word in words)
    for item in TEMPLATE:
        key = item[0]
        for phrase in item[2]:
            cues = phrase.split()
            if rehab and key and key.startswith("construction"):
                continue
            score = sum(_found(cue, words) for cue in cues) / len(cues)
            if (score, len(cues)) > best[:2]:
                best = (score, len(cues), item)
    return best


@dataclass
class _Line:
    view: object
    index: int          # position among all lines of the table
    y0: float
    y1: float
    words: list[Word]

    @property
    def y(self) -> float:
        return (self.y0 + self.y1) / 2


def _figure_word(word: Word, amount_x: float) -> bool:
    text = word.text.strip(" |[](){}:;'\"")
    if word.x0 < amount_x:
        return False
    return bool(is_money(text) or _NIL.match(text) or re.fullmatch(r"[0-9]{5,}(?:\.[0-9]+)?|0", text))


def _amount_edge(view) -> float:
    """Left edge of the amount columns: cost amounts sit in the right part."""
    width = view.page.gray.shape[1] if view.page.gray is not None else 2500
    starts = sorted(w.x0 for w in view.page.words if is_money(w.text) and w.x0 > 0.5 * width)
    return (starts[0] - 0.08 * width) if starts else 0.6 * width


def _label(line: _Line, edge: float) -> list[str]:
    return _words_of(" ".join(
        w.text for w in sorted(line.words, key=lambda w: w.x0)
        if not _figure_word(w, edge)))


def _starts(lines: list[_Line], edges: dict[int, float]) -> list[tuple[int, tuple]]:
    """(line index, template item) wherever a label begins."""
    labels = [_label(line, edges[line.view.number]) for line in lines]
    candidates = []
    for start in range(len(lines)):
        if not labels[start]:
            continue
        words: list[str] = []
        for span in range(1, 5):
            if start + span > len(lines):
                break
            words = words + labels[start + span - 1]
            score, cues, item = _match(words)
            if score >= 0.8 and cues >= 2:
                candidates.append((start, start + span - 1, score, cues, item))
                break
    # Where two readings overlap, the tighter, then the fuller, one stands: a
    # match stretched over more lines picks up words from its neighbours.
    chosen: list[tuple[int, int, tuple]] = []
    for start, end, score, cues, item in sorted(
            candidates, key=lambda c: (c[1] - c[0], -c[2], -c[3], c[0])):
        if all(end < s or start > e for s, e, _ in chosen):
            chosen.append((start, end, item))
    return [(start, item) for start, _, item in sorted(chosen, key=lambda c: c[0])]


def _value(word: Word, view) -> Value:
    text = word.text.strip(" |[](){}:;'\"")
    amount = None if _NIL.match(text) else normalize_amount(text)
    return Value(amount=amount, raw_text=text, page=view.number,
                 confidence=word.confidence, status="found")


def _block_figures(lines: list[_Line], start: int, stop: int,
                   edges: dict[int, float], total: bool) -> list[tuple[_Line, list[Word]]]:
    """Lines carrying figures that belong to the item starting at `start`."""
    head = lines[start]
    height = head.view.line_height
    if total:  # a total's figure may sit above its label, or under a footnote
        low, high = max(0, start - 2), min(max(stop, start + 3), start + 7)
    else:
        low, high = max(0, start - 1), min(stop, start + 14)
    out = []
    for line in lines[low:high]:
        same_page = line.view.number == head.view.number
        if total and (not same_page or not -2.5 * height <= line.y - head.y <= 6 * height):
            continue
        # The line just above counts only if it is level with the label.
        if not total and line.index < start and (not same_page or head.y - line.y > 0.9 * height):
            continue
        figures = [w for w in sorted(line.words, key=lambda w: w.x0)
                   if _figure_word(w, edges[line.view.number])]
        if figures:
            out.append((line, figures))
    if total:
        out.sort(key=lambda pair: abs(pair[0].y - head.y))
    out.sort(key=lambda pair: not any(is_money(w.text) for w in pair[1]))
    return out


def _joined(words: list[Word], gap: float) -> list[Word]:
    out: list[Word] = []
    for word in sorted(words, key=lambda w: w.x0):
        last = out[-1] if out else None
        if (last and word.x0 - last.x1 < gap and re.fullmatch(r"\d{1,3}(?:,\d{2,3})*", last.text)
                and re.fullmatch(r"\d{3}", word.text)):
            out[-1] = Word(f"{last.text},{word.text}", min(last.confidence, word.confidence),
                           last.x0, last.y0, word.x1, word.y1)
        else:
            out.append(word)
    return out


def read_cost_tables(views: list, merged: bool, incurred_from: Optional[tuple[int, int]],
                     end: Optional[tuple[int, int]]) -> dict[str, CostLine]:
    """Cost items by key.

    `merged`: one table with Estimated and Incurred columns side by side;
    otherwise an estimated table is followed by an incurred one, beginning at
    `incurred_from` (page, y). Nothing at or after `end` is a cost table.
    """
    lines: list[_Line] = []
    edges: dict[int, float] = {}
    centres: list[float] = []
    for view in views:
        edges[view.number] = _amount_edge(view)
        for row in view.rows:
            if end is not None and (view.number, row.y0) >= end:
                break
            lines.append(_Line(view, len(lines), row.y0, row.y1,
                               _joined(row.words, view.line_height)))
    if not lines:
        return {}

    if merged:  # where the two columns are, from lines that fill both
        for line in lines:
            figures = sorted((w for w in line.words if _figure_word(w, edges[line.view.number])
                              and is_money(w.text)), key=lambda w: w.x0)
            if len(figures) == 2:
                centres.append((figures[0].cx + figures[1].cx) / 2)
    divide = sorted(centres)[len(centres) // 2] if centres else None

    starts = _starts(lines, edges)
    result: dict[str, CostLine] = {}
    for position, (start, (key, label, _)) in enumerate(starts):
        if key is None:
            continue
        stop = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        line = result.setdefault(key, CostLine(key=key, label=label))
        head = lines[start]
        figures = _block_figures(lines, start, stop, edges, key in TOTALS)
        if not figures:
            continue
        view = figures[0][0].view
        words = figures[0][1]
        if merged and divide is not None:
            left = [w for w in words if w.cx < divide]
            right = [w for w in words if w.cx >= divide]
            if left:
                _keep(line, "estimated", _value(left[-1], view))
            if right:
                _keep(line, "incurred", _value(right[-1], view))
            continue
        later = incurred_from is not None and (head.view.number, head.y0) >= incurred_from
        basis = "incurred" if later else "estimated"
        if key == "total_cost":  # some filings total both on one line
            if len(words) >= 2:
                line.estimated, line.incurred = _value(words[-2], view), _value(words[-1], view)
                continue
            text = " ".join(_label(head, edges[head.view.number]))
            if "incurred" in text and "estimated" not in text:
                basis = "incurred"
        _keep(line, basis, _value(words[-1], view))
    return result


def _keep(line: CostLine, basis: str, value: Value) -> None:
    """The first figure found stands; a dash or NIL gives way to a later figure."""
    held = getattr(line, basis)
    if not held.found or (held.amount is None and value.amount is not None):
        setattr(line, basis, value)
