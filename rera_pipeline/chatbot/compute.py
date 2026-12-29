"""Stage 2: deterministic computation + reliability gate. No LLM call.

Takes whatever Stage 1 (retrieval.py) fetched and decides, in plain
Python, whether there's a reliable answer at all — and if the question
was a cross-project comparison, does the actual ranking/max/min here,
never leaving that arithmetic for the model to attempt.

A result reaching Stage 3 (respond.py) is already correct; the model's
only remaining job is phrasing it. A result that fails here never
reaches the model at all — see pipeline.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .retrieval import FieldData

# Below this, a field is not trusted enough to build an answer from —
# matches the same calibrated 0.0-1.0 confidence the public API uses
# (api_schema.calibrated_confidence), so "reliable enough to answer"
# means the same thing here as it does when a human reads the API
# response directly.
RELIABILITY_THRESHOLD = 0.5


@dataclass
class ComputedAnswer:
    """A reliable, fully-determined answer, ready for Stage 3 to phrase.

    Everything here is already correct — `value` is either a figure
    taken directly from one document (`basis="reported"`) or the result
    of arithmetic this module performed on reported figures
    (`basis="calculated"`). Stage 3 never computes anything; it only
    explains what's already in this object.
    """
    label: str
    value: str
    unit: Optional[str] = None
    basis: str = "reported"           # reported | calculated
    citations: list[FieldData] = field(default_factory=list)
    qualifications: list[str] = field(default_factory=list)


@dataclass
class Unreliable:
    reason: str


def is_reliable(data: FieldData) -> bool:
    return (
        data.status == "found"
        and data.confidence is not None
        and data.confidence >= RELIABILITY_THRESHOLD
    )


def single_value(data: FieldData) -> ComputedAnswer | Unreliable:
    """The simple case: one field, one project, no arithmetic needed."""
    if not is_reliable(data):
        return Unreliable(
            f"{data.label} for {data.project_name} is "
            f"{'not found in the document' if data.status != 'found' else 'present but low-confidence'} "
            f"(status={data.status}, confidence={data.confidence})."
        )
    return ComputedAnswer(
        label=data.label, value=data.value or data.raw_text or "",
        basis="reported", citations=[data],
        # e.g. a balance added up over several bank accounts
        qualifications=re.findall(r"\((total of \d+ accounts)\)", data.raw_text or ""),
    )


def compare_across_projects(
    all_data: list[FieldData], mode: str,
) -> ComputedAnswer | Unreliable:
    """Rank/compare a field across every project it could be fetched for.

    `mode` is "highest" or "lowest" — the actual max()/min() is plain
    Python over Decimal-parsed values; nothing here is asked of a model.
    Projects whose field wasn't reliably found are excluded and named in
    `qualifications`, never silently dropped.
    """
    from decimal import Decimal, InvalidOperation

    reliable: list[tuple[Decimal, FieldData]] = []
    excluded: list[str] = []
    for data in all_data:
        if not is_reliable(data):
            excluded.append(f"{data.project_name} (status={data.status})")
            continue
        try:
            reliable.append((Decimal(data.value or data.raw_text or ""), data))
        except (InvalidOperation, TypeError, ValueError):
            excluded.append(f"{data.project_name} (value not numeric)")

    if not reliable:
        return Unreliable(
            "No project had a reliably-extracted value for this field to compare."
        )

    picker = max if mode == "highest" else min
    _, winner = picker(reliable, key=lambda pair: pair[0])
    qualifications = []
    if excluded:
        qualifications.append(
            f"Excluded from comparison (unreliable or missing data): {', '.join(excluded)}."
        )
    return ComputedAnswer(
        label=f"{winner.label} ({mode})", value=winner.value or winner.raw_text or "",
        basis="reported", citations=[winner], qualifications=qualifications,
    )


# --- Unit-level answers (Annexure-A Table C) --------------------------------


def _norm_unit(text: Optional[str]) -> str:
    """'| 203 |' / '203' / '203A' -> '203A'-style comparable key."""
    return re.sub(r"[^0-9a-z]", "", (text or "").lower())


def _norm_wing(text: Optional[str]) -> str:
    """'WING-01' / 'wing 1' / '1' -> '1'. Leading zeros are not meaningful."""
    digits = re.sub(r"[^0-9]", "", text or "")
    return digits.lstrip("0") or digits


def _decimal(text: Optional[str]):
    from decimal import Decimal, InvalidOperation
    cleaned = (text or "").replace(",", "").replace("₹", "").strip()
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def _unit_citation(unit_data, row, query, value: Optional[str]) -> FieldData:
    """A citation pointing at one annexure row's cell.

    `confidence=None` because a `UnitRow` cell genuinely has no per-field
    score to report — see `FieldData.confidence`.
    """
    where = f"{query.scope}_rows[{row.wing or '?'}/{row.unit_number or '?'}]"
    return FieldData(
        project_id=unit_data.project_id, project_name=unit_data.project_name,
        document_id=unit_data.document_id, run_id=unit_data.run_id,
        snapshot_date=unit_data.snapshot_date,
        field_name=f"{where}.{query.field}" if query.field else where,
        label=query.label, value=value, raw_text=value,
        status="found" if value else "not_found",
        confidence=None, source_page=row.page,
    )


def _aggregate_citation(unit_data, rows: list, query, value: str) -> FieldData:
    """A citation for a figure computed over many annexure rows.

    Points at the table and the rows that fed the arithmetic, not at one
    arbitrary row — and carries status="found", since the figure *was*
    determined (by us, from reported rows). An earlier version cited a
    single sample row with no value, which the phrasing stage then
    faithfully reported as "not found directly", contradicting the
    answer it was attached to.
    """
    pages = sorted({r.page for r in rows if r.page is not None})
    page_note = f", pages {pages[0]}-{pages[-1]}" if len(pages) > 1 else ""
    return FieldData(
        project_id=unit_data.project_id, project_name=unit_data.project_name,
        document_id=unit_data.document_id, run_id=unit_data.run_id,
        snapshot_date=unit_data.snapshot_date,
        field_name=f"{query.scope}_rows[{len(rows)} rows]"
                   + (f".{query.field}" if query.field else ""),
        label=f"{query.label} — from {len(rows)} {query.scope} unit row(s) of "
              f"Annexure-A Table C{page_note}",
        value=value, raw_text=value, status="found",
        confidence=None, source_page=pages[0] if pages else None,
    )


def _select_rows(unit_data, query) -> tuple[list, list[str]]:
    """Rows matching the query's scope and wing, plus any qualifications.

    Aggregate rows (a building/floor subtotal printed inside the same
    table) are excluded from every calculation — counting one alongside
    the individual flats it already covers would double-count. They're
    reported in the qualifications rather than dropped silently.
    """
    rows = unit_data.rows_for(query.scope)
    qualifications: list[str] = []

    if query.wing:
        rows = [r for r in rows if _norm_wing(r.wing) == _norm_wing(query.wing)]

    units = [r for r in rows if r.granularity == "unit"]
    skipped = len(rows) - len(units)
    if skipped:
        qualifications.append(
            f"{skipped} row(s) covering a building/floor total rather than a single "
            "unit were excluded to avoid double-counting."
        )
    return units, qualifications


def unit_lookup(unit_data, query) -> ComputedAnswer | Unreliable:
    """One cell of one annexure row — e.g. the balance on flat 203."""
    rows, _ = _select_rows(unit_data, query)
    wanted = _norm_unit(query.unit_number)
    # "T1-101" may be stored as flat 101 of tower T1.
    matches = [r for r in rows if wanted in (
        _norm_unit(r.unit_number), _norm_unit(f"{r.wing or ''}{r.unit_number or ''}"))]

    where = f"flat {query.unit_number}" + (f" in Wing {query.wing}" if query.wing else "")
    if not matches:
        return Unreliable(
            f"No {query.scope} unit matching {where} was found in "
            f"{unit_data.project_name}'s Annexure-A Table C."
        )
    if len(matches) > 1:
        wings = ", ".join(sorted({r.wing or "unnamed wing" for r in matches}))
        return Unreliable(
            f"{where} matches {len(matches)} rows in {unit_data.project_name} "
            f"({wings}). Name the wing to identify one unit."
        )

    row = matches[0]
    value = getattr(row, query.field)
    if not value:
        return Unreliable(
            f"The {query.label} cell for {where} in {unit_data.project_name} "
            "was not extracted from the annexure."
        )
    return ComputedAnswer(
        label=query.label, value=value, basis="reported",
        citations=[_unit_citation(unit_data, row, query, value)],
    )


def aggregate_units(unit_data, query) -> ComputedAnswer | Unreliable:
    """Count/sum/average/collection-rate over many annexure rows.

    All arithmetic is plain Python over Decimal — Stage 3 only phrases
    the result. Rows whose cell didn't extract are excluded from the
    arithmetic and named in the qualifications, never treated as zero:
    a missing balance silently counted as 0 would understate a total.
    """
    rows, qualifications = _select_rows(unit_data, query)
    if not rows:
        return Unreliable(
            f"No {query.scope} unit rows are available for {unit_data.project_name}"
            + (f" in Wing {query.wing}" if query.wing else "")
            + " — the annexure table may not have been extracted."
        )

    if query.aggregate == "count":
        value = str(len(rows))
        return ComputedAnswer(
            label=query.label, value=value, unit="units", basis="calculated",
            citations=[_aggregate_citation(unit_data, rows, query, value)],
            qualifications=qualifications,
        )

    if query.aggregate == "collection_rate":
        received = [(_decimal(r.received), r) for r in rows]
        consideration = [(_decimal(r.consideration), r) for r in rows]
        usable = [
            (rec, con, row)
            for (rec, row), (con, _) in zip(received, consideration)
            if rec is not None and con is not None and con > 0
        ]
        if not usable:
            return Unreliable(
                f"Neither received nor consideration amounts could be read for "
                f"{unit_data.project_name}'s {query.scope} units."
            )
        total_received = sum(rec for rec, _, _ in usable)
        total_consideration = sum(con for _, con, _ in usable)
        rate = (total_received / total_consideration) * 100
        if len(usable) < len(rows):
            qualifications.append(
                f"Based on {len(usable)} of {len(rows)} units; the rest had a "
                "received or consideration amount that could not be read."
            )
        return ComputedAnswer(
            label=query.label, value=f"{rate:.2f}", unit="%", basis="calculated",
            citations=[_aggregate_citation(
                unit_data, [row for _, _, row in usable], query, f"{rate:.2f}%"
            )],
            qualifications=qualifications,
        )

    values = [(_decimal(getattr(row, query.field)), row) for row in rows]
    usable = [(v, row) for v, row in values if v is not None]
    if not usable:
        return Unreliable(
            f"No readable {query.label} values were found across "
            f"{unit_data.project_name}'s {query.scope} units."
        )
    if len(usable) < len(rows):
        qualifications.append(
            f"Based on {len(usable)} of {len(rows)} units; {len(rows) - len(usable)} "
            "had a value that could not be read from the annexure."
        )

    total = sum(v for v, _ in usable)
    if query.aggregate == "average":
        result = total / len(usable)
        value = f"{result:.2f}"
    else:
        value = str(total)

    return ComputedAnswer(
        label=query.label, value=value, basis="calculated",
        citations=[_aggregate_citation(
            unit_data, [row for _, row in usable], query, value
        )],
        qualifications=qualifications,
    )
