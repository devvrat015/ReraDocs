"""Certificate-family extraction (occupancy / commencement / completion /
registration / extension).

D1 and D5 in the real development set are Marathi-dominant scans. With
Marathi trained data installed they read well (see evaluation/report.md,
"Marathi enabled"); without it they are near-unreadable and these
extractors fall back to what survives regardless of language —
Latin-script reference codes, digits and numeric dates. Honest
`not_found` is the expected outcome for the rest in that case, not a bug
to paper over.
"""
from __future__ import annotations

import re

from .types import ExtractedField, ExtractionWarning, PageRecord
from .utils import CERT_REF_RE, DATE_NUMERIC_RE, DATE_MONTHNAME_RE, find_value_near_label, label_patterns

BLD_PROPOSAL_RE = re.compile(r"\bBLD[\/\-Il|]{1,2}([0-9]{3,6})[\/\-]([0-9]{2,4})\b", re.IGNORECASE)


def _not_found(field_name: str) -> ExtractedField:
    return ExtractedField(
        field_name=field_name, value=None, raw_text=None, page_number=None,
        confidence=None, method="regex", evidence_snippet=None, status="not_found",
    )


def extract(pages: list[PageRecord], warnings: list[ExtractionWarning]) -> list[ExtractedField]:
    results = [
        _extract_cert_reference(pages),
        _extract_proposal_number(pages),
        _extract_case_or_proposal_type(pages),
        _extract_any_date(pages),
    ]
    return results


def _extract_cert_reference(pages: list[PageRecord]) -> ExtractedField:
    for page in pages:
        m = CERT_REF_RE.search(page.text)
        if m:
            return ExtractedField(
                field_name="certificate.number",
                value=m.group(0).upper().replace("I", "/").replace("l", "/").replace("|", "/"),
                raw_text=m.group(0),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=page.text[max(0, m.start() - 20): m.end() + 10].replace("\n", " ").strip(),
                status="ambiguous" if page.mean_confidence is not None and page.mean_confidence < 55 else "found",
            )
    return _not_found("certificate.number")


def _extract_proposal_number(pages: list[PageRecord]) -> ExtractedField:
    for page in pages:
        m = BLD_PROPOSAL_RE.search(page.text)
        if m:
            return ExtractedField(
                field_name="certificate.proposal_number",
                value=m.group(0),
                raw_text=m.group(0),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=page.text[max(0, m.start() - 20): m.end() + 10].replace("\n", " ").strip(),
                status="found",
            )
    return _not_found("certificate.proposal_number")


def _extract_case_or_proposal_type(pages: list[PageRecord]) -> ExtractedField:
    labels = label_patterns("Proposal Type", "Case Type", "Project Type")
    value_pattern = re.compile(r"[:\-]\s*([A-Za-z0-9 \+\(\)]{2,40})")
    for page in pages:
        lines = page.text.splitlines()
        hit = find_value_near_label(lines, labels, value_pattern, window=0)
        if hit:
            raw_value, _, snippet = hit
            return ExtractedField(
                field_name="certificate.proposal_or_case_type",
                value=raw_value.strip(": \t"),
                raw_text=raw_value,
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="label_value",
                evidence_snippet=snippet,
                status="found",
            )
    return _not_found("certificate.proposal_or_case_type")


def _extract_any_date(pages: list[PageRecord]) -> ExtractedField:
    """Best-effort: the first numeric or month-name date found on any page.

    This is deliberately not labeled with a specific role (issue/validity/
    completion) because that requires reading the surrounding Marathi
    text, which English-only OCR cannot do reliably here. Role assignment
    is left `ambiguous` rather than guessed.
    """
    for page in pages:
        m = DATE_NUMERIC_RE.search(page.text) or DATE_MONTHNAME_RE.search(page.text)
        if m:
            return ExtractedField(
                field_name="certificate.date_found_unassigned_role",
                value=m.group(0),
                raw_text=m.group(0),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=page.text[max(0, m.start() - 30): m.end() + 10].replace("\n", " ").strip(),
                status="ambiguous",
            )
    return _not_found("certificate.date_found_unassigned_role")
