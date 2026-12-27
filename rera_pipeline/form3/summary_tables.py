"""Read the summary, balance and bank figures by Form 3's own wording.

As in `cost_tables`, an item is recognised by the words of the official
template, so a label may wrap over several lines and may be misspelt. An item
owns the lines from its label to the next item's, and its figure is one printed
on those lines.
"""
from __future__ import annotations

import re
from typing import Optional

from tesserocr import PSM

from .. import ocr
from ..ocr import Word
from .cost_tables import _Line, _found, _joined, _words_of
from .grid import is_money, normalize_amount
from .schema import Value

# (field, kind, phrases from the template). A field of None collects nothing
# but still ends the item above it.
ITEMS: list[tuple[Optional[str], str, tuple[str, ...]]] = [
    ("percent_completion", "percent",
     ("proportion cost incurred land construction total estimated",)),
    ("net_withdrawable", "money",
     ("net amount which can be withdrawn designated bank account",)),
    ("amount_withdrawn", "money",
     ("less amount withdrawn till date certificate designated account",)),
    ("gross_withdrawable", "money",
     ("amount which can be withdrawn from designated account",)),
    ("balance_cost_to_complete", "money",
     ("estimated balance cost complete real estate project",)),
    ("balance_receivables_sold", "money",
     ("balance amount receivables from sold apartments",)),
    ("unsold_area", "area", ("balance unsold area",)),
    ("estimated_unsold_proceeds", "money",
     ("estimated amount sales proceeds unsold apartments",)),
    ("estimated_total_receivables", "money",
     ("estimated receivables ongoing project",)),
    (None, "money", ("amount deposited designated account",)),
]

# Table E: one short label to a line.
BANK = (("bank_deposits", "deposits"), ("bank_withdrawals", "withdrawals"),
        ("bank_closing_balance", "closing"))

_SCORE = 0.75  # of a phrase's words that must be present
_BLANK = re.compile(r"^(?:-+|nil|n\.?a\.?)$", re.IGNORECASE)


def _figure(word: Word, kind: str) -> Optional[str]:
    text = word.text.strip(" |[](){}:;'\"‘’“”").removesuffix("/-").strip(" .-")
    if kind == "percent":
        return text.rstrip("% ") if re.fullmatch(r"\d{1,3}(?:\.\d+)?\s?%", text) else None
    if kind == "area":
        found = re.fullmatch(r"[\d,]{2,}\.\d{1,2}|\d{1,2},\d{3}", text)
        return text.replace(",", "") if found else None
    if is_money(text) or re.fullmatch(r"\d{5,}(?:\.\d{1,2})?", text):
        return normalize_amount(text)
    return None


def _lines(views: list) -> list[_Line]:
    lines: list[_Line] = []
    for view in views:
        for row in view.rows:
            lines.append(_Line(view, len(lines), row.y0, row.y1,
                               _joined(row.words, view.line_height)))
    return lines


def _starts(lines: list[_Line]) -> list[tuple[int, str, Optional[str], str]]:
    """(line index, ..., field, kind) wherever an item's label begins."""
    labels = [_words_of(" ".join(w.text for w in sorted(line.words, key=lambda w: w.x0)))
              for line in lines]
    candidates = []
    for start in range(len(lines)):
        if not labels[start]:
            continue
        words: list[str] = []
        for span in range(1, 4):
            if start + span > len(lines):
                break
            words = words + labels[start + span - 1]
            best = None
            for field, kind, phrases in ITEMS:
                for phrase in phrases:
                    cues = phrase.split()
                    score = sum(_found(cue, words) for cue in cues) / len(cues)
                    if score >= _SCORE and (best is None or (score, len(cues)) > best[:2]):
                        best = (score, len(cues), field, kind)
            if best:
                candidates.append((start, start + span - 1, *best))
    chosen: list[tuple[int, int, Optional[str], str]] = []
    # The fuller, then the tighter, reading of overlapping lines stands.
    for start, end, score, cues, field, kind in sorted(
            candidates, key=lambda c: (-c[2], c[1] - c[0], -c[3], c[0])):
        if all(end < s or start > e for s, e, _, _ in chosen):
            chosen.append((start, end, field, kind))
    return sorted(chosen, key=lambda c: c[0])


def _wordless(line: _Line) -> bool:
    return not any(re.search(r"[A-Za-z]{3}", w.text) for w in line.words)


def _opens_next_row(line: _Line, after: list[_Line], width: int) -> bool:
    """A bare row number with a bare figure under it starts the next row, whose
    figure is printed above its wrapped label."""
    first = min(line.words, key=lambda w: w.x0, default=None)
    return bool(first and first.x0 < 0.2 * width and re.fullmatch(r"\d[.,]?", first.text.strip(" |"))
                and _wordless(line) and after and _wordless(after[0]))


def read_as_block(gray) -> list[Word]:
    """The whole page recognised as one block of text."""
    api = ocr._get_api()
    mode = api.GetPageSegMode()
    api.SetPageSegMode(PSM.SINGLE_BLOCK)
    try:
        return ocr.ocr_region(gray, 0, gray.shape[0])
    finally:
        api.SetPageSegMode(mode)


def read_summary_tables(views: list) -> dict[str, Value]:
    lines = _lines(views)
    starts = _starts(lines)
    result: dict[str, Value] = {}
    for position, (start, _, field, kind) in enumerate(starts):
        if field is None or field in result:
            continue
        stop = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        head = lines[start]
        width = head.view.page.gray.shape[1] if head.view.page.gray is not None else 2500
        for line in lines[start:min(stop, start + 7)]:
            if line.view.number != head.view.number:
                break
            if line.index > start and _opens_next_row(line, lines[line.index + 1:stop], width):
                break
            # Amounts sit in the right-hand column.
            found = [(w, _figure(w, kind)) for w in sorted(line.words, key=lambda w: w.x0)
                     if w.x0 > 0.45 * width]
            found = [(w, f) for w, f in found if f]
            if found:
                word, figure = found[-1]
                result[field] = Value(
                    amount=figure, raw_text=word.text.strip(" |[](){}:;'\"‘’“”"),
                    page=line.view.number, confidence=word.confidence, status="found")
                break
            if any(_BLANK.match(w.text.strip(" |")) and w.x0 > 0.65 * width for w in line.words):
                break  # printed as a dash: the figures below belong to something else
    result.update(_read_bank(lines))
    return result


def _read_bank(lines: list[_Line]) -> dict[str, Value]:
    """The four lines of Table E, which follow "Opening Balance"."""
    words = [_words_of(" ".join(w.text for w in line.words)) for line in lines]
    start = next((i for i, w in enumerate(words) if _found("opening", w)
                  and any(_found("balance", after) for after in words[i:i + 2])), None)
    if start is None:
        return {}
    out: dict[str, Value] = {}
    for field, cue in BANK:
        for index in range(start, min(start + 10, len(lines))):
            if not _found(cue, words[index]):
                continue
            line = lines[index]
            # "Closing" over "Balance 0": the figure sits with the second half.
            if field == "bank_closing_balance" and not _found("balance", words[index]) and index + 1 < len(lines):
                line = lines[index + 1]
            found = [(w, _figure(w, "money")) for w in sorted(line.words, key=lambda w: w.x0)]
            found = [(w, f) for w, f in found if f]
            last = max(line.words, key=lambda w: w.x0)
            if not found and re.fullmatch(r"0(?:\.00)?", last.text.strip(" |")):
                found = [(last, "0")]
            if found:
                word, figure = found[-1]
                out[field] = Value(amount=figure, raw_text=word.text.strip(" |[](){}:;'\""),
                                   page=line.view.number, confidence=word.confidence,
                                   status="found")
            break
    return out
