"""Read sold/unsold flat lists by their columns and column headings.

No layout is assumed. Columns are found from where ink lies across the data
lines (and any ruled lines), each column's role comes from its heading, and a
line's values are read column by column. A page without a heading of its own
takes the roles of the page before it.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .. import ocr
from ..ocr import Word
from .grid import Row, detect_rules, normalize_amount
from .schema import UnitRow

# Checked in this order: a heading such as "Balance Receivables" must not be
# taken for "Received", nor "Unit Consideration" for the unit column.
ROLE_WORDS = (
    ("received", r"received|collected"),
    ("balance", r"balance|receivable"),
    ("value", r"consideration|agreement|allot|reckon|recknor|\bA\.?S\.?R\b|valuation|\bvalue\b"),
    ("area", r"carpet|\barea\b"),
    ("serial", r"\bsr?\.?\s*n[o0]\b|serial"),
    ("unit", r"fla.{0,2}t(?:\b|\s*n)|unit\s*n|shop|apartment|tenement"),
    ("wing", r"\bwing\b|tower"),
    ("name", r"building|description|particular"),
    ("rate", r"\brate\b"),
)
_RATE_HEADING = re.compile(r"(?:ready\s+)?reck\w*\s+rate", re.IGNORECASE)
MONEY_ROLES = ("value", "received", "balance")
_NIL = re.compile(r"^(?:-+|nil|n\.?a\.?)$", re.IGNORECASE)
_RATE_SENTENCE = re.compile(r"per\s+sq|per\s+sm\b|\bmet(?:er|re)\b|floor\s+R|floor\s+[^\s()]{1,5}\s*[0-9]{4,}\s*$", re.IGNORECASE)


@dataclass
class TableResult:
    rows: list[UnitRow] = field(default_factory=list)
    total: Optional[UnitRow] = None
    subtotals: list[dict] = field(default_factory=list)


@dataclass
class _Line:
    row: Row
    view: object
    cells: dict[str, list[Word]] = field(default_factory=dict)
    spans: dict[str, tuple[float, float]] = field(default_factory=dict)


def _clean(word: Word) -> str:
    return word.text.strip(" |[](){}~_'‘’\"“”.,;:=+*")


def _is_mark(word: Word) -> bool:
    """A letter, digit or dash: what a cell can hold. Specks and bars are not."""
    text = _clean(word)
    return bool(re.search(r"[A-Za-z0-9]", text) or re.fullmatch(r"-+", word.text.strip()))


def _is_figure(text: str) -> bool:
    # ASCII digits only: "\d" and isdigit() also accept Devanagari numerals.
    core = text.strip(" |[](){}/-").replace(",", "").replace(".", "")
    return bool(re.fullmatch(r"[0-9]{4,}", core))


def _is_data(row: Row) -> bool:
    if _RATE_SENTENCE.search(row.text):
        return False
    if sum(bool(re.search(r"[A-Za-z]{3}", w.text)) for w in row.words) > 6:
        return False  # a sentence that happens to quote a figure
    # A table line holds an amount and at least one other number beside it,
    # or is nothing but amounts.
    figures = sum(_is_figure(w.text) for w in row.words)
    numbers = sum(bool(re.search(r"[0-9]", w.text)) for w in row.words)
    return figures >= 1 and (numbers >= 2 or len(row.words) <= 3)


def _column_sets(view, lines: list[Row]) -> list[list[tuple[float, float]]]:
    """Two ways to find the columns: between ruled lines, and where the ink lies.

    Faint or tilted rules defeat the first, crowded columns the second, so the
    caller keeps whichever reads the table better.
    """
    sets = []
    words = [w for row in lines for w in row.words]
    if view.page.gray is not None:
        top = max(0, int(min(r.y0 for r in lines)) - 5)
        bottom = int(max(r.y1 for r in lines)) + 5
        _, rules = detect_rules(view.page.gray, y_range=(top, bottom))
        if len(rules) >= 3:
            edges = [-1.0, *map(float, rules), float(view.page.gray.shape[1])]
            columns = []
            for low, high in zip(edges, edges[1:]):
                inside = [[w for w in row.words if low <= w.cx < high and _is_mark(w)] for row in lines]
                if high - low <= 12 or sum(map(bool, inside)) < max(1, 0.22 * len(lines)):
                    continue
                cut = _split_column(inside)
                columns += [(max(low, 0.0), cut), (cut + 1.0, high)] if cut else [(low, high)]
            sets.append(columns)
    sets.append(_ink_columns(view, lines))
    return [columns for columns in sets if columns]


def _quality(bounds, roles, data: list[Row]) -> float:
    """How well a column set reads the table: sensible cells and sums that agree."""
    score = 0.0
    for row in data:
        cells: dict[str, list[Word]] = {}
        for word in row.words:
            role = roles[_column_of(bounds, word.cx)]
            if role:
                cells.setdefault(role, []).append(word)
        for role in MONEY_ROLES:
            if sum(_is_figure(w.text) for w in cells.get(role, [])) == 1:
                score += 1
        area = _area(cells.get("area", []))
        # A flat number has digits; a wing is a letter or a "WING-1".
        score += bool(area and "." in area) + bool(re.search(r"[0-9]", _text(cells.get("unit", [])) or ""))
        score += bool(re.fullmatch(r"[A-H]|W\d|WING.?\d+", (_text(cells.get("wing", [])) or "").upper()))
        score += bool(re.fullmatch(r"\d{1,4}", _text(cells.get("serial", [])) or ""))
        amounts = [_amount(cells.get(name, [])) for name in ("value", "received", "balance")]
        score += 3 * _adds_up(*amounts)
    return score


def _split_column(inside: list[list[Word]]) -> Optional[float]:
    """An x where most lines have one word before and another after, if any."""
    pairs = [sorted(words, key=lambda w: w.x0) for words in inside if len(words) == 2]
    if len(pairs) < 0.6 * len(inside) or len(pairs) < 3:
        return None
    left = float(np.percentile([a.x1 for a, _ in pairs], 90))
    right = float(np.percentile([b.x0 for _, b in pairs], 10))
    return (left + right) / 2 if right - left > 8 else None


def _ink_columns(view, lines: list[Row]) -> list[tuple[float, float]]:
    width = view.page.gray.shape[1] if view.page.gray is not None else 3000
    spans = sorted(
        (w.x0, w.x1) for row in lines for w in row.words
        if _is_mark(w) and w.x1 - w.x0 < 0.4 * width
    )
    cover = np.zeros(width + 1)  # how many lines have ink at each x
    for x0, x1 in spans:
        cover[max(0, x0):min(width, x1) + 1] += 1
    # A speck on a few lines is not a column.
    on = cover >= max(2.0 if len(lines) > 3 else 1.0, 0.22 * len(lines))
    columns, start = [], None
    for x, value in enumerate(on):
        if value and start is None:
            start = x
        elif not value and start is not None:
            columns.append((start, x - 1))
            start = None
    return [(low, high) for low, high in columns if high - low >= 6]


def _table_top(view, columns, below: float) -> float:
    """How far up from `below` the table's vertical rules run."""
    gray = view.page.gray
    if gray is None or len(columns) < 3:
        return below - 8 * view.line_height
    edges = [int(low) for low, _ in columns[1:]]
    # Only strokes taller than a letter count, so text above the table doesn't.
    height = max(12, int(1.6 * view.line_height))
    strokes = cv2.morphologyEx((gray < 128).astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((height, 1), np.uint8))
    y, gap, top = int(below), 0, int(below)
    while y > 0 and gap < 6:
        ruled = sum(strokes[y, max(0, x - 6):x + 7].any() for x in edges)
        if ruled >= max(2, len(edges) // 2):
            top, gap = y, 0
        else:
            gap += 1
        y -= 1
    if below - top < view.line_height:  # no grid above: an unruled heading
        return below - 8 * view.line_height
    return top


def _bounds(columns: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Columns widened to meet half-way, so no word falls between two."""
    edges = [-1e9] + [(a[1] + b[0]) / 2 for a, b in zip(columns, columns[1:])] + [1e9]
    return list(zip(edges, edges[1:]))


def _column_of(bounds, x: float) -> int:
    return next(i for i, (low, high) in enumerate(bounds) if low <= x < high)


def _as_rate(heading: str) -> str:
    """"Ready Reckoner Rate" heads rates, not values; word count is kept."""
    return _RATE_HEADING.sub(lambda m: " ".join(["rate"] * len(m.group(0).split())), heading)


def _roles(bounds, header: list[Row], data: list[Row]) -> list[Optional[str]]:
    texts = [""] * len(bounds)
    for row in header:
        for word in sorted(row.words, key=lambda w: w.x0):
            texts[_column_of(bounds, word.cx)] += " " + word.text
    texts = [_as_rate(text) for text in texts]

    def named(text: str) -> list[tuple[str, int]]:
        hits = [(role, m.start()) for role, pattern in ROLE_WORDS
                for m in [re.search(pattern, text, re.IGNORECASE)] if m]
        return sorted(hits, key=lambda hit: hit[1])

    # A heading set off-centre can spill into its neighbour's column: two
    # headings in one column, beside a column with none, are shared out.
    spilled: dict[int, str] = {}
    for index in range(len(bounds) - 1):
        hits = named(texts[index])
        if len({role for role, _ in hits}) == 2 and not named(texts[index + 1]):
            spilled[index + 1] = hits[-1][0]
            texts[index] = texts[index][:hits[-1][1]]

    roles: list[Optional[str]] = [None] * len(bounds)
    for index, text in enumerate(texts):
        if index in spilled:
            roles[index] = spilled[index]
            continue
        for role, pattern in ROLE_WORDS:
            if re.search(pattern, text, re.IGNORECASE) and (role in MONEY_ROLES or role not in roles):
                roles[index] = role
                break
    # Columns with no readable heading are named by what they hold.
    contents = [[_clean(w) for row in data for w in row.words
                 if _column_of(bounds, w.cx) == i and _clean(w)] for i in range(len(bounds))]

    def share(index: int, pattern: str) -> float:
        items = contents[index]
        return sum(bool(re.fullmatch(pattern, t)) for t in items) / len(items) if items else 0.0

    for index in range(len(bounds)):
        if roles[index]:
            continue
        if "wing" not in roles and (share(index, r"[A-H]|W\d|WING.*\d+") > 0.6):
            roles[index] = "wing"
        elif "area" not in roles and share(index, r"\d{2,3}[.,]\d{2}") > 0.6:
            roles[index] = "area"
        elif "serial" not in roles and "unit" not in roles[:index] and share(index, r"\d{1,3}") > 0.6:
            roles[index] = "serial"
        elif "unit" not in roles and share(index, r"[A-Z]{0,4}-?\d{2,6}[A-Z]?") > 0.6:
            roles[index] = "unit"
    return roles


def _correct_by_content(roles: list, bounds, data: list[Row]) -> list:
    """Overrule a heading where the column plainly holds something else."""
    cells = [[_clean(w) for row in data for w in row.words
              if _column_of(bounds, w.cx) == i and _clean(w)] for i in range(len(bounds))]

    def mostly(index: int, pattern: str) -> bool:
        items = cells[index]
        return len(items) >= 3 and sum(bool(re.fullmatch(pattern, t)) for t in items) >= 0.7 * len(items)

    roles = list(roles)
    for i, role in enumerate(roles):
        if role in ("unit", "area", None) and mostly(i, r"[A-H]|W\d") and "wing" not in roles:
            roles[i] = "wing"
    for i, role in enumerate(roles):
        if role in ("area", "wing", None) and "unit" not in roles and mostly(i, r"[A-Z]{0,4}-?\d{3,5}"):
            roles[i] = "unit"
    for i, role in enumerate(roles):
        if role is None and "area" not in roles and mostly(i, r"\d{1,3}\.\d{2}"):
            roles[i] = "area"
    return roles


def _name_amount_column(roles: list, bounds, data: list[Row]) -> list:
    """For an unsold list with no heading over its amounts: the large figures."""
    roles = list(roles)
    for i, role in enumerate(roles):
        cells = [_clean(w) for row in data for w in row.words
                 if _column_of(bounds, w.cx) == i and _clean(w)]
        large = [t for t in cells if _is_figure(t) and float(re.sub(r"[^0-9]", "", t)) >= 100000]
        if role is None and large and len(large) >= 0.7 * len(cells):
            roles[i] = "value"
            break
    return roles


def _column_cells(bounds, data: list[Row]) -> list[list[list[Word]]]:
    """For each column, each line's words in it."""
    cells = [[[] for _ in data] for _ in bounds]
    for line, row in enumerate(data):
        for word in row.words:
            cells[_column_of(bounds, word.cx)][line].append(word)
    return cells


def _money_by_arithmetic(roles: list, bounds, data: list[Row]) -> list:
    """Price = received + balance picks out the three money columns of a sold
    table even when their headings were misread."""
    if len(data) < 5:
        return roles
    amounts = [[_amount(words) for words in column] for column in _column_cells(bounds, data)]
    money = [i for i, column in enumerate(amounts)
             if sum(bool(a) and abs(float(a)) >= 1000 for a in column) >= 0.3 * len(data)]

    def agreeing(i, j, k) -> int:
        return sum(bool(_adds_up(*row)) for row in zip(amounts[i], amounts[j], amounts[k]))

    found = max(itertools.combinations(money, 3), key=lambda c: agreeing(*c), default=None)
    if not found or agreeing(*found) < 0.5 * len(data):
        return roles
    held = [next((i for i, r in enumerate(roles) if r == name), None) for name in MONEY_ROLES]
    if None not in held and agreeing(*held) >= 0.8 * agreeing(*found):
        return roles
    roles = [None if r in MONEY_ROLES else r for r in roles]
    for column, name in zip(found, MONEY_ROLES):
        roles[column] = name
    return roles


def _carpet_by_size(roles: list, bounds, data: list[Row]) -> list:
    """Of two columns of areas, carpet is the large one (terrace is the small)."""
    medians = {}
    for i, column in enumerate(_column_cells(bounds, data)):
        values = [_area(words) for words in column]
        decimals = [float(v) for v in values if v and re.fullmatch(r"\d{1,4}\.\d{2}", v)]
        if len(decimals) >= 0.6 * len(data):
            medians[i] = float(np.median(decimals))
    if not medians or "area" not in roles:
        return roles
    largest = max(medians, key=medians.get)
    held = roles.index("area")
    if held != largest and medians.get(held, 0.0) < 0.5 * medians[largest]:
        roles = list(roles)
        roles[held], roles[largest] = None, "area"
    return roles


def _roles_in_order(header: list[Row]) -> list[str]:
    """The roles the headings name, left to right, each once.

    A heading printed well off its column still keeps its place in the order.
    """
    first: dict[str, float] = {}
    for row in header:
        words = sorted(row.words, key=lambda w: w.x0)
        text = _as_rate(" ".join(w.text for w in words))
        for role, pattern in ROLE_WORDS:
            match = re.search(pattern, text, re.IGNORECASE)
            if not match:
                continue
            x = words[text[:match.start()].count(" ")].x0
            first[role] = min(x, first.get(role, x))
    return sorted(first, key=first.get)


def _amount(words: list[Word]) -> Optional[str]:
    """One amount from a column's words; a dash or NIL means none is printed."""
    figures = [w for w in words if _is_figure(w.text)]
    if figures:  # ignore specks read as digits beside the figure
        words = [max(figures, key=lambda w: len(w.text))]
    text = "".join(w.text for w in sorted(words, key=lambda w: w.x0))
    text = text.strip(" |[]{}~_'‘’\"“”=+*:;").replace("{", "(").replace("}", ")")
    if not text or _NIL.match(text):
        return None
    negative = text.startswith("(") and text.endswith(")")
    found = re.findall(r"\d[\d,.]*\d|\d", text)
    if not found:
        return None
    number = max(found, key=len)
    # Points used as commas: every point but a final two-digit one.
    number = re.sub(r"\.(?!\d{1,2}$)", ",", number).replace(",", "")
    value = normalize_amount(number)
    return f"-{value}" if value and negative else value


def _area(words: list[Word]) -> Optional[str]:
    for word in sorted(words, key=lambda w: (not re.search(r"\d[.,]\d", w.text), w.x0)):
        text = _clean(word)
        match = re.fullmatch(r"(\d{1,6}|\d{1,3},\d{3})(?:[.,](\d{1,3}))?", text)
        if match:
            return match.group(1).replace(",", "") + (f".{match.group(2)}" if match.group(2) else "")
    return None


def _text(words: list[Word], in_order: bool = False) -> Optional[str]:
    parts = [_clean(w) for w in (words if in_order else sorted(words, key=lambda w: w.x0))]
    joined = " ".join(p for p in parts if p and p not in ("I", "l"))
    return joined or None


def _read_skipped_columns(view, data: list[Row]) -> None:
    """Tesseract's page layout can skip a narrow column whole. Where most lines
    have ink at one place that no word covers, read those cells on their own."""
    gray = view.page.gray
    if gray is None or len(data) < 5:
        return
    top = max(0, int(min(r.y0 for r in data)) - 10)
    region = gray[top:int(max(r.y1 for r in data)) + 10].copy()
    region[ocr._rule_mask(region) > 0] = 255
    ink = region < 128
    spans = [(max(0, int(r.y0) - top), int(r.y1) - top) for r in data]
    missed = []  # per line: ink that no word accounts for
    for row, (y0, y1) in zip(data, spans):
        line = ink[y0:y1].copy()
        for word in row.words:
            line[:, max(0, word.x0 - 6):word.x1 + 7] = False
        missed.append(line.sum(axis=0) >= 3)
    on = np.sum(missed, axis=0) >= max(3, 0.2 * len(data))
    runs: list[list[int]] = []
    for x in np.flatnonzero(on):
        if runs and x - runs[-1][1] <= 20:
            runs[-1][1] = int(x)
        else:
            runs.append([int(x), int(x)])
    for low, high in runs:
        if not 8 <= high - low <= 0.25 * region.shape[1]:
            continue
        if sum(line[low:high + 1].any() for line in missed) < 0.6 * len(data):
            continue
        for row, (y0, y1) in zip(data, spans):
            cell = ink[y0:y1, max(0, low - 4):high + 5]
            columns = np.flatnonzero(cell.sum(axis=0) >= 3)
            if len(columns) < 5:
                continue
            box = (low - 8, y0 - 5, high + 9, y1 + 5)
            text = " ".join(ocr.read_text(region, box).split()).strip(" |[](){}.,;:_~-'‘’\"“”")
            if not re.search(r"[A-Za-z0-9]", text):
                text = next(iter(ocr.read_number(region, box)), "")
            if re.search(r"[0-9]", text):
                x0 = max(0, low - 4)
                row.words.append(Word(text, 60.0, x0 + int(columns[0]), int(row.y0),
                                      x0 + int(columns[-1]) + 1, int(row.y1)))


def read_tables(sections: list[tuple[object, Row]], unsold: bool) -> TableResult:
    """`sections` is every (page view, line) between a table's start and end."""
    by_view: dict[int, list[tuple[object, Row]]] = {}
    for view, row in sections:
        by_view.setdefault(view.number, []).append((view, row))

    result = TableResult()
    lines: list[_Line] = []
    previous: list[tuple[Optional[str], float]] = []
    for number in sorted(by_view):
        view = by_view[number][0][0]
        rows = sorted((row for _, row in by_view[number]), key=lambda r: r.y0)
        data = [r for r in rows if _is_data(r)]
        if not data:
            continue
        _read_skipped_columns(view, data)
        first = data[0].y0
        candidates = []
        for found in _column_sets(view, data):
            limits = _bounds(found)
            above = max(_table_top(view, found, first), first - 14 * view.line_height)
            header = [r for r in rows if above - 0.5 * view.line_height <= r.y0 < first]
            named = _correct_by_content(_roles(limits, header, data), limits, data)
            candidates.append((_quality(limits, named, data), found, limits, named))
            # Only columns most lines write in can carry a heading.
            used = [i for i, (low, high) in enumerate(found)
                    if sum(any(low <= w.cx <= high and _is_mark(w) for w in row.words)
                           for row in data) >= 0.5 * len(data)]
            in_order = _roles_in_order(header)
            ordered = [None] * len(found)
            if len(in_order) == len(used) >= 3:
                for i, role in zip(used, in_order):
                    ordered[i] = role
                ordered = _correct_by_content(ordered, limits, data)
            if any(ordered) and ordered != named:
                # Listed first among equals: max() keeps the earliest.
                candidates.insert(0, (_quality(limits, ordered, data), found, limits, ordered))
        if not candidates:
            continue
        _, columns, bounds, roles = max(candidates, key=lambda c: c[0])
        if not any(r in MONEY_ROLES for r in roles) or sum(map(bool, roles)) < 2:
            # A continuation page: take each column's role from the nearest one before.
            centres = [(low + high) / 2 for low, high in columns]
            roles = [min(previous, key=lambda p: abs(p[1] - c))[0] if previous else r
                     for c, r in zip(centres, roles)]
        headed = roles  # what a following page without headings copies
        if not unsold:
            roles = _money_by_arithmetic(roles, bounds, data)
        roles = _carpet_by_size(roles, bounds, data)
        if unsold and not previous and not any(r in MONEY_ROLES for r in roles):
            roles = _name_amount_column(roles, bounds, data)
        if len({r for r in roles if r}) < 2 or not any(r in MONEY_ROLES for r in roles):
            continue  # ordinary text that happens to quote a figure
        previous = [(before or role, (low + high) / 2)
                    for before, role, (low, high) in zip(headed, roles, columns)]
        for row in data:
            line = _Line(row=row, view=view)
            for role, (low, high) in zip(roles, columns):
                if role:
                    line.spans[role] = (low, high)
            for word in row.words:
                role = roles[_column_of(bounds, word.cx)]
                if role:
                    line.cells.setdefault(role, []).append(word)
            line.cells["_all"] = list(row.words)
            if "name" in roles:
                index = rows.index(row)
                above_row = rows[index - 1] if index else None
                if (above_row is not None and above_row not in data
                        and row.y0 - above_row.y1 < 1.2 * view.line_height
                        and all(roles[_column_of(bounds, w.cx)] == "name" for w in above_row.words)):
                    line.cells["name"] = (sorted(above_row.words, key=lambda w: w.x0)
                                          + sorted(line.cells.get("name", []), key=lambda w: w.x0))
            lines.append(line)

    _build(result, lines, unsold)
    return result


def _build(result: TableResult, lines: list[_Line], unsold: bool) -> None:
    built: list[tuple[_Line, UnitRow]] = []
    block: list[UnitRow] = []
    for line in lines:
        cells = line.cells
        unit_row = UnitRow(
            granularity="unit", page=line.view.number,
            raw_cells=[w.text for w in sorted(cells["_all"], key=lambda w: w.x0)],
            serial_no=None, wing=_text(cells.get("wing", [])),
            unit_number=_text(cells.get("unit", [])),
            carpet_area=_area(cells.get("area", [])),
        )
        serial = _text(cells.get("serial", []))
        if serial and re.fullmatch(r"\d{1,4}", serial):
            unit_row.serial_no = serial
        if unsold:
            money = [a for a in (_amount(cells.get(r, [])) for r in MONEY_ROLES) if a]
            unit_row.ready_reckoner_valuation = money[-1] if money else None
        else:
            unit_row.consideration = _amount(cells.get("value", []))
            unit_row.received = _amount(cells.get("received", []))
            unit_row.balance = _amount(cells.get("balance", []))
        amounts = [unit_row.consideration, unit_row.received, unit_row.balance,
                   unit_row.ready_reckoner_valuation]
        if not any(amounts):
            if not (unsold and unit_row.unit_number):
                continue
            readings = [a for a in (_amount([Word(t, 50.0, 0, 0, 0, 0)])
                                    for t in _reread(line, "value")) if a and float(a) >= 1000]
            if readings:
                unit_row.ready_reckoner_valuation = readings[0]
            elif not (unit_row.carpet_area and any(w.text.strip(" |") == "-" for w in cells["_all"])):
                continue

        joined = " ".join(unit_row.raw_cells)
        if re.search(r"\btotal\b", joined, re.IGNORECASE):
            unit_row.granularity, unit_row.unit_number, unit_row.wing = "aggregate", None, None
            result.total = unit_row
            continue
        name = _text(cells.get("name", []), in_order=True)
        if not unit_row.unit_number:
            largest = max((float(r.consideration or r.ready_reckoner_valuation or 0) for r in block), default=0)
            own = float(unit_row.consideration or unit_row.ready_reckoner_valuation or 0)
            if largest and own > 3 * largest and not unit_row.serial_no:
                result.subtotals.append({
                    "wing": Counter(r.wing for r in block if r.wing).most_common(1)[0][0]
                    if any(r.wing for r in block) else None,
                    "carpet_area": unit_row.carpet_area, "consideration": unit_row.consideration,
                    "received": unit_row.received, "balance": unit_row.balance, "page": unit_row.page,
                    "value": unit_row.ready_reckoner_valuation,
                })
                block = []
                continue
            unit_row.granularity = "aggregate"
            unit_row.remarks = name or " ".join(
                t for t in (_clean(w) for w in cells["_all"]) if re.search(r"[A-Za-z]{3}", t)) or None
        block.append(unit_row)
        built.append((line, unit_row))

    if result.total is None and len(result.subtotals) == 1 and not block and len(built) > 10:
        last = result.subtotals.pop()
        result.total = UnitRow(
            granularity="aggregate", page=last["page"], carpet_area=last["carpet_area"],
            consideration=last["consideration"], received=last["received"], balance=last["balance"],
            ready_reckoner_valuation=last["value"])

    # A line naming no flat is a row only if it carries real money.
    built = [
        (line, row) for line, row in built
        if row.unit_number or any(
            a and abs(float(a)) >= 1000
            for a in (row.consideration, row.received, row.balance, row.ready_reckoner_valuation))
    ]
    if len(built) > 10:
        worth = [float(row.consideration or row.ready_reckoner_valuation or 0) for _, row in built]
        for index in range(len(built) - 1, -1, -1):
            rest = sum(worth) - worth[index]
            # A total is close to the sum of the rows, and carries no serial number.
            if not built[index][1].serial_no and rest and 0.7 * rest <= worth[index] <= 1.3 * rest:
                total = built.pop(index)[1]
                total.granularity, total.unit_number, total.wing = "aggregate", None, None
                total.serial_no, total.remarks = None, None
                result.total = result.total or total
                del worth[index]
    _verify(built, unsold)
    if sum(bool(row.unit_number) for _, row in built) >= 0.6 * len(built):
        # Page footers and the like quote numbers but name no flat.
        built = [(line, row) for line, row in built
                 if row.unit_number or row.serial_no or re.search("Unidentified", row.remarks or "")]
    result.rows = [unit_row for _, unit_row in built]


def _reread(line: _Line, role: str, text: bool = False) -> list[str]:
    """Read one cell again on its own, by its column and line."""
    gray = line.view.page.gray
    if gray is None or role not in line.spans:
        return []
    low, high = line.spans[role]
    box = (low + 2, line.row.y0 - 6, min(high - 2, gray.shape[1]), line.row.y1 + 6)
    if text:
        return [ocr.read_text(gray, box)]
    return ocr.read_number(gray, box)


def _shape(value: str) -> str:
    return re.sub(r"[A-Z]", "A", re.sub(r"[0-9]", "9", value.upper()))


def _verify(built: list[tuple[_Line, UnitRow]], unsold: bool) -> None:
    """Check each column against itself and each row against its own sum.

    A cell that does not fit is read again, and a new reading is taken only
    when it does fit; nothing is calculated into a row.
    """
    _fit_flats(built)
    _fit_flat_order(built)
    _fit_wings(built)
    _fit_serials(built)
    if unsold:
        _fit_grouping(built)
    else:
        _fit_amounts(built)
    _fit_areas(built)
    _fit_outliers(built, unsold)


def _fit_outliers(built, unsold: bool) -> None:
    """A figure many times the size of the others has lost a comma or merged
    with its neighbour. It is read again, and dropped if it stays impossible."""
    main = "ready_reckoner_valuation" if unsold else "consideration"
    typical = sorted(float(getattr(r, main)) for _, r in built if getattr(r, main))
    if len(typical) < 10:
        return
    limit = 8 * typical[len(typical) // 2]
    names = (main,) if unsold else ("consideration", "received", "balance")
    for line, row in built:
        if not unsold and _adds_up(row.consideration, row.received, row.balance):
            continue
        for name in names:
            value = getattr(row, name)
            if not value or abs(float(value)) <= limit:
                continue
            role = "value" if name in ("consideration", "ready_reckoner_valuation") else name
            again = [a for a in (_amount([Word(t, 50.0, 0, 0, 0, 0)]) for t in _reread(line, role))
                     if a and limit / 24 <= float(a) <= limit]
            setattr(row, name, max(again, key=again.count) if again else None)


def _loose_shape(value: str) -> str:
    return re.sub(r"[A-Z]+", "A", re.sub(r"[0-9]+", "9", value.upper().replace(" ", "")))


def _clean_lettered_flats(built) -> None:
    """In a table of "A12-101" flats: split off a serial number stuck to the
    front, and drop or mend a border stroke read as part of the wing letter."""
    units = [row for _, row in built if row.unit_number]
    pattern = r"[A-Z]{1,3}\d{0,2}-\d{3,4}"
    good = [r for r in units if re.fullmatch(pattern, r.unit_number.upper())]
    if len(good) < 0.35 * len(units) or len(good) < 4:
        return
    letters = Counter(r.unit_number[0].upper() for r in good)
    for row in units:
        value = row.unit_number.upper()
        glued = re.fullmatch(rf"\W*(\d{{1,4}})[ |.]*({pattern})", value)
        if glued:
            row.serial_no = row.serial_no or glued.group(1)
            value = glued.group(2)
        stray = re.fullmatch(r"([A-Z])[IL|](\d{1,2}-\d{3,4})", value)
        if stray and letters[stray.group(1)] >= 0.5 * len(good):
            value = stray.group(1) + stray.group(2)
        towered = re.fullmatch(r"([B8£0])(\d)[-.:](\d{3,4})", value)
        if towered and letters["B"] >= 0.8 * len(good):
            value = f"B{towered.group(2)}-{towered.group(3)}"
        row.unit_number = value


def _fit_flats(built) -> None:
    """Flats in one table are numbered alike ("B0802", "A-2", "GMT31406")."""
    _clean_lettered_flats(built)
    units = [(line, row) for line, row in built if row.unit_number]
    if len(units) < 4:
        return
    shapes = Counter(_shape(row.unit_number.replace(" ", "")) for _, row in units)
    common = {shape for shape, count in shapes.items() if count >= max(2, 0.15 * len(units))}
    if not common or sum(shapes[s] for s in common) < 0.6 * len(units):
        return
    for line, row in built:
        if row.granularity != "unit" and not row.unit_number:
            continue
        tokens = [t.strip("-") for t in (row.unit_number or "").upper().split()]
        shaped = next((t for t in tokens if _shape(t) in common), None)
        if shaped:
            row.unit_number = shaped
            continue
        value = "".join(tokens)
        if _shape(value) in common:
            row.unit_number = value or None
            continue
        dashed = next((s for s in common if "-" in s and s.replace("-", "") == _shape(value)), None)
        if dashed:
            at = dashed.index("-")
            row.unit_number = f"{value[:at]}-{value[at:]}"
            continue
        letters = {u.unit_number[0] for _, u in units if u.unit_number[:1].isalpha()}
        lettered = next((s for s in common if s.startswith("A-") and len(s) - 1 == len(value)), None)
        first = value[:1].translate(str.maketrans("5081", "SOBI"))
        if lettered and first in letters and value[1:].isdigit():
            row.unit_number = f"{first}-{value[1:]}"
            continue
        for shape in sorted(common, key=lambda s: -shapes[s]):
            # Letters that OCR puts where this column has digits.
            if len(shape) == len(value):
                mended = "".join(
                    c.translate(str.maketrans("OQDSIL|BZ", "000511182")) if want == "9" else c
                    for c, want in zip(value, shape))
                if _shape(mended) == shape:
                    row.unit_number = mended
                    break
        else:
            for text in _reread(line, "unit", text=True):
                token = next((t for t in (w.strip(" |[](){}.~_") for w in text.upper().split())
                              if _shape(t) in common), None)
                if token:
                    row.unit_number, row.granularity = token, "unit"


def _fit_wings(built) -> None:
    letters = 0
    for _, row in built:
        if row.wing:
            token = next((t for t in row.wing.split() if re.fullmatch(r"[A-H]\d?|W\d|WING.?\d+", t.upper())), None)
            if token:
                row.wing, letters = token.upper(), letters + 1
    usual = Counter(r.wing for _, r in built if r.wing).most_common(1)
    if usual:
        look = str.maketrans("OQCIL", "00011")
        for _, row in built:
            if row.wing and row.wing != usual[0][0] and row.wing.upper().translate(look) == usual[0][0].translate(look):
                row.wing = usual[0][0]
    if sum(bool(r.wing and re.fullmatch(r"B\d", r.wing)) for _, r in built) >= 0.5 * len(built):
        for _, row in built:  # "81" for "B1"
            if row.wing and re.fullmatch(r"[8£]\d", row.wing):
                row.wing = "B" + row.wing[1]
    if letters < 0.6 * len(built):
        return
    for line, row in built:
        if row.wing and re.fullmatch(r"[A-H]\d?|W\d|WING.?\d+", row.wing):
            continue
        for text in _reread(line, "wing", text=True):
            found = re.findall(r"(?<![A-Za-z])[A-H](?![A-Za-z])", text)
            if len(found) == 1:
                row.wing = found[0]


def _fit_serials(built) -> None:
    numbers = [int(row.serial_no) if row.serial_no else None for _, row in built]
    steps = [b - a for a, b in zip(numbers, numbers[1:]) if a is not None and b is not None]
    if not steps or steps.count(1) < 0.6 * len(steps):
        return
    for i, (line, row) in enumerate(built):
        before = numbers[i - 1] if i else None
        after = numbers[i + 1] if i + 1 < len(numbers) else None

        def fits(n: int) -> bool:
            return ((before is None or before < n <= before + 3 or n == 1)
                    and (after is None or n < after or after == 1))

        if numbers[i] is not None and fits(numbers[i]):
            continue
        for text in _reread(line, "serial"):
            if re.fullmatch(r"\d{1,4}", text) and fits(int(text)):
                row.serial_no, numbers[i] = text, int(text)
                break


def _fit_flat_order(built) -> None:
    """Where flat numbers only climb, one that doesn't is read again."""
    numbers = [int(r.unit_number) if r.unit_number and r.unit_number.isdigit() else None for _, r in built]
    steps = [b - a for a, b in zip(numbers, numbers[1:]) if a is not None and b is not None]
    if len(steps) < 5 or sum(s > 0 for s in steps) < 0.85 * len(steps):
        return
    for i, (line, row) in enumerate(built):
        before = numbers[i - 1] if i else None
        after = numbers[i + 1] if i + 1 < len(numbers) else None

        def fits(n: int) -> bool:
            return (before is None or before < n) and (after is None or n < after)

        if numbers[i] is None or fits(numbers[i]):
            continue
        for text in _reread(line, "unit") + _reread(line, "unit", text=True):
            text = text.strip(" |[](){}.~_-")
            if re.fullmatch(r"\d{2,6}", text) and fits(int(text)):
                row.unit_number, numbers[i] = text, int(text)
                break


def _adds_up(consideration, received, balance) -> bool:
    if consideration is None or (received is None and balance is None):
        return False
    return abs(float(consideration) - float(received or 0) - float(balance or 0)) <= 2


def _fit_amounts(built) -> None:
    names = ("consideration", "received", "balance")
    for line, row in built:
        original = [getattr(row, n) for n in names]
        if _adds_up(*original):
            continue
        options = []
        for name, value in zip(names, original):
            role = "value" if name == "consideration" else name
            found = [_amount([Word(t, 50.0, 0, 0, 0, 0)]) for t in _reread(line, role)]
            options.append([value] + [v for v in dict.fromkeys(found) if v and v != value])
        fits = [c for c in itertools.product(*options) if _adds_up(*c)]
        if not fits:
            continue
        changes = lambda c: sum(a != b for a, b in zip(c, original))
        best = [c for c in fits if changes(c) == min(map(changes, fits))]
        if len(best) == 1:
            for name, value in zip(names, best[0]):
                setattr(row, name, value)


def _fit_grouping(built) -> None:
    """A valuation whose commas fall in impossible places has a stray digit."""
    bad = re.compile(r",\d{4,}(?!\d)|,\d(?!\d)")
    for line, row in built:
        printed = " ".join(w.text for w in line.cells.get("value", []))
        if not bad.search(printed):
            continue
        readings = [a for a in (_amount([Word(t, 50.0, 0, 0, 0, 0)])
                                for t in _reread(line, "value") if not bad.search(t)) if a]
        if readings:
            row.ready_reckoner_valuation = max(readings, key=readings.count)


def near_common_area(areas: list[str]) -> dict[str, list[str]]:
    """Rare areas one digit away from a common one: likely misreadings."""
    counts = Counter(a for a in areas if a)
    common = [a for a, n in counts.items() if n >= 5]
    if sum(counts[a] for a in common) < 0.7 * sum(counts.values()):
        return {}
    close = lambda a, b: len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    return {a: [c for c in common if close(a, c)]
            for a, n in counts.items() if n <= 2 and any(close(a, c) for c in common)}


def _fit_areas(built) -> None:
    areas = [row.carpet_area for _, row in built if row.carpet_area]
    two_decimals = sum(bool(re.fullmatch(r"\d+\.\d{2}", a)) for a in areas) >= 0.6 * len(areas)
    for line, row in built:
        area = row.carpet_area
        if area and two_decimals and re.fullmatch(r"\d{4,5}", area):
            row.carpet_area = f"{area[:-2]}.{area[-2:]}"  # the point was lost
        elif not area and "area" in line.spans:
            readings = [t for t in _reread(line, "area") if re.fullmatch(r"\d{1,4}\.\d{1,2}", t)]
            if readings:
                row.carpet_area = max(readings, key=readings.count)
    suspects = near_common_area([row.carpet_area for _, row in built])
    sizes = sorted(float(row.carpet_area) for _, row in built if row.carpet_area)
    for line, row in built:
        # An area ten times the others is a stray number, not a flat.
        if sizes and row.carpet_area and float(row.carpet_area) > 10 * sizes[len(sizes) // 2]:
            row.carpet_area = next((t for t in _reread(line, "area")
                                    if re.fullmatch(r"\d{1,4}\.\d{1,2}", t)
                                    and float(t) <= 10 * sizes[len(sizes) // 2]), None)
    for line, row in built:
        if row.carpet_area in suspects:
            again = [t for t in _reread(line, "area") if t in suspects[row.carpet_area]]
            if again:
                row.carpet_area = max(again, key=again.count)
