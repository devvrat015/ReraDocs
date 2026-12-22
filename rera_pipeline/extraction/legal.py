"""Legal/deviation-report extraction: clause rows and case/order identifiers.

D6's amendment table is explicitly flagged as high-risk in
extraction-methods-and-risks.md (R4, R10, R11): clauses continue across
pages, text is clipped, and the final clause is unfinished. This module
extracts row anchors (row number, clause reference, opening text) as
evidence for manual review — it does not attempt semantic summarization
of amendment meaning, which DEV-4 reserves for a possible text-LLM step
explicitly out of scope for this PoC.
"""
from __future__ import annotations

import re

from .types import ExtractedField, ExtractionWarning, PageRecord

_HEADER_RE = re.compile(r"clause", re.IGNORECASE)
_ROW_RE = re.compile(r"^\s*(\d{1,3})\s+([A-Za-z0-9]{1,8})\s+(.{3,})$")
_CASE_RE = re.compile(r"\b(Case|Complaint|Order)\s*No\.?\s*[:\-]?\s*([A-Za-z0-9\/\-]{3,20})\b", re.IGNORECASE)


def extract(pages: list[PageRecord], warnings: list[ExtractionWarning]) -> list[ExtractedField]:
    results: list[ExtractedField] = []
    found_any_row = False

    for page in pages:
        lines = page.text.splitlines()
        header_idx = next((i for i, l in enumerate(lines) if _HEADER_RE.search(l)), None)
        if header_idx is None:
            continue
        for line in lines[header_idx + 1 :]:
            m = _ROW_RE.match(line)
            if not m:
                continue
            found_any_row = True
            results.append(ExtractedField(
                field_name="legal.deviation_row",
                value=m.group(1),
                raw_text=line.strip(),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=f"clause_ref={m.group(2)} text='{m.group(3)[:120]}'",
                status="ambiguous",
            ))

    for page in pages:
        m = _CASE_RE.search(page.text)
        if m:
            results.append(ExtractedField(
                field_name=f"legal.{m.group(1).lower()}_number",
                value=m.group(2),
                raw_text=m.group(0),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=page.text[max(0, m.start() - 20): m.end() + 10].replace("\n", " ").strip(),
                status="found",
            ))

    if found_any_row:
        warnings.append(ExtractionWarning(
            page_number=None,
            code="deviation_rows_partial_coverage",
            message=(
                "Deviation/clause rows are extracted as row-anchor evidence "
                "(row number, clause reference, opening text) only. Clauses "
                "that continue across pages, are clipped, or are struck "
                "through are not reconciled or summarized by this rule-based "
                "extractor (DEV-4 risks R4, R11); treat as partial coverage."
            ),
        ))
    else:
        results.append(ExtractedField(
            field_name="legal.deviation_row", value=None, raw_text=None, page_number=None,
            confidence=None, method="regex", evidence_snippet=None, status="not_found",
        ))

    return results
