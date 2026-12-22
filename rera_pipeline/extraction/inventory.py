"""Inventory/disclosure extraction (building-wise sold/booked tables).

OCR on a flattened page loses column alignment for these ruled tables —
confirmed on D4's real output, where "Wing/Bldg.", "Carpet area" and
"Sold" column values come out as a loose block of numbers, not aligned
rows (see document-layout-assessment.md, "D4"). This module therefore
extracts only what is reliably anchored by a label (project identity,
disclosure date) and keeps the table body as unstructured evidence with
an explicit warning, rather than guessing row/column assignment.
"""
from __future__ import annotations

import re

from .types import ExtractedField, ExtractionWarning, PageRecord
from .utils import DATE_NUMERIC_RE, find_value_near_label, label_patterns

_TABLE_START_KEYWORDS = ("wing", "bldg", "carpet")
_TABLE_END_KEYWORDS = ("note-", "note ", "total")


def _not_found(field_name: str) -> ExtractedField:
    return ExtractedField(
        field_name=field_name, value=None, raw_text=None, page_number=None,
        confidence=None, method="label_value", evidence_snippet=None, status="not_found",
    )


def extract(pages: list[PageRecord], warnings: list[ExtractionWarning]) -> list[ExtractedField]:
    results = [_extract_disclosure_date(pages)]
    table_field = _extract_table_block(pages, warnings)
    if table_field:
        results.append(table_field)
    return results


def _extract_disclosure_date(pages: list[PageRecord]) -> ExtractedField:
    labels = label_patterns("Information as on date", "as on date", "as on")
    for page in pages:
        lines = page.text.splitlines()
        hit = find_value_near_label(lines, labels, DATE_NUMERIC_RE, window=0)
        if hit:
            raw_value, _, snippet = hit
            return ExtractedField(
                field_name="inventory.disclosure_date",
                value=raw_value,
                raw_text=raw_value,
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="label_value",
                evidence_snippet=snippet,
                status="found",
            )
    return _not_found("inventory.disclosure_date")


def _extract_table_block(pages: list[PageRecord], warnings: list[ExtractionWarning]) -> ExtractedField | None:
    for page in pages:
        lines = page.text.splitlines()
        lower = [l.lower() for l in lines]
        start = next((i for i, l in enumerate(lower) if any(k in l for k in _TABLE_START_KEYWORDS)), None)
        if start is None:
            continue
        end = next(
            (i for i in range(start + 1, len(lower)) if any(k in lower[i] for k in _TABLE_END_KEYWORDS)),
            min(start + 15, len(lines)),
        )
        block = "\n".join(lines[start:end]).strip()
        if not block:
            continue
        warnings.append(ExtractionWarning(
            page_number=page.page_number,
            code="inventory_table_structure_not_parsed",
            message=(
                "Inventory table body kept as unstructured text; OCR on a "
                "flattened page does not preserve row/column alignment for "
                "this ruled-table layout. No building/unit rows were "
                "synthesized from totals (DEV-4 risk R9)."
            ),
        ))
        return ExtractedField(
            field_name="inventory.table_raw_text",
            value=None,
            raw_text=block,
            page_number=page.page_number,
            confidence=page.mean_confidence,
            method="keyword",
            evidence_snippet=block[:200],
            status="ambiguous",
        )
    return None
