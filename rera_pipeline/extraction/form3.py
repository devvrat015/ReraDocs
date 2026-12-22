"""Form 3 (CA certificate) financial field extraction.

Label wording differs between the two real Form 3 layouts (Portia's
side-by-side Estimated/Incurred columns vs Ganga Asmi's lettered table
rows — see document-layout-assessment.md section "D2" / "D3"), so each
field tries several label phrasings actually observed in sampled OCR
output rather than one fixed string.
"""
from __future__ import annotations

import re

from .types import ExtractedField, ExtractionWarning, PageRecord
from .utils import (
    MONEY_RE, PERCENT_RE, DATE_NUMERIC_RE, FRN_RE, MEMBERSHIP_NO_RE,
    find_value_near_label, label_patterns, normalize_money, snippet_around,
)

_DEFAULT_WINDOW = 2
# The Estimated/Incurred total-cost lines are the one spot where sampled
# OCR output showed the two side-by-side columns interleaving out of
# order after preprocessing (label and value up to 4 lines apart, with
# the other column's line sitting in between) — a concrete case of
# DEV-4's predicted risk R6 ("paired estimate/actual columns ... wrong
# cell/row association"). A wider window is used only for these two
# fields; widening it everywhere would raise the risk of attaching a
# neighboring field's number to the wrong label.
_TOTAL_COST_WINDOW = 4

_LABEL_FIELDS: list[tuple[str, list[str], re.Pattern, int]] = [
    ("form3.subtotal_land_cost", ["Sub-Total of LAND COST", "Sub-Total of Land Cost", "Sub-Total of land cost"], MONEY_RE, _DEFAULT_WINDOW),
    ("form3.subtotal_development_cost", ["Sub-Total of Construction/ Development", "Sub-Total of Construction", "Sub-Total of Development"], MONEY_RE, _DEFAULT_WINDOW),
    ("form3.estimated_total_cost", ["Total Estimated Cost of the Real Estate Project", "Total Estimated Cost"], MONEY_RE, _TOTAL_COST_WINDOW),
    ("form3.actual_total_cost", ["Total Cost Incurred of the Real Estate Project", "Total Cost Incurred"], MONEY_RE, _TOTAL_COST_WINDOW),
    ("form3.percent_completion", ["% completion of Construction", "completion of Construction Work"], PERCENT_RE, _DEFAULT_WINDOW),
    ("form3.amount_withdrawn", ["Amount withdrawn till date", "Less: Amount withdrawn"], MONEY_RE, _DEFAULT_WINDOW),
    ("form3.net_withdrawable", ["Net Amount which can be withdrawn", "Amount Which can be withdrawn from"], MONEY_RE, _DEFAULT_WINDOW),
    ("form3.reporting_date", ["AS ON", "as on date", "as on"], DATE_NUMERIC_RE, _DEFAULT_WINDOW),
]


def _not_found(field_name: str) -> ExtractedField:
    return ExtractedField(
        field_name=field_name, value=None, raw_text=None, page_number=None,
        confidence=None, method="label_value", evidence_snippet=None, status="not_found",
    )


def extract(pages: list[PageRecord], warnings: list[ExtractionWarning]) -> list[ExtractedField]:
    results: list[ExtractedField] = []

    for field_name, phrases, value_pattern, window in _LABEL_FIELDS:
        labels = label_patterns(*phrases)
        found = None
        for page in pages:
            lines = page.text.splitlines()
            hit = find_value_near_label(lines, labels, value_pattern, window=window)
            if hit:
                raw_value, line_idx, snippet = hit
                value = normalize_money(raw_value) if value_pattern is MONEY_RE else raw_value
                found = ExtractedField(
                    field_name=field_name,
                    value=value,
                    raw_text=raw_value,
                    page_number=page.page_number,
                    confidence=page.mean_confidence,
                    method="label_value",
                    evidence_snippet=snippet,
                    status="found" if value is not None else "ambiguous",
                )
                break
        results.append(found or _not_found(field_name))

    results.append(_extract_ca_identity("form3.ca_frn", FRN_RE, pages))
    results.append(_extract_ca_identity("form3.ca_membership_no", MEMBERSHIP_NO_RE, pages))
    results.append(_extract_ca_firm(pages))

    _warn_if_frn_missing_but_membership_found(results, warnings)
    return results


def _extract_ca_identity(field_name: str, pattern: re.Pattern, pages: list[PageRecord]) -> ExtractedField:
    for page in pages:
        m = pattern.search(page.text)
        if m:
            return ExtractedField(
                field_name=field_name,
                value=m.group(1),
                raw_text=m.group(0),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=page.text[max(0, m.start() - 20): m.end() + 10].replace("\n", " ").strip(),
                status="found",
            )
    return _not_found(field_name)


def _extract_ca_firm(pages: list[PageRecord]) -> ExtractedField:
    marker = re.compile(r"chartered account", re.IGNORECASE)
    for page in pages:
        lines = [l for l in page.text.splitlines() if l.strip()]
        for i, line in enumerate(lines):
            if marker.search(line) and i > 0:
                candidate = lines[i - 1].strip()
                if len(candidate) >= 3:
                    return ExtractedField(
                        field_name="form3.ca_firm",
                        value=candidate,
                        raw_text=candidate,
                        page_number=page.page_number,
                        confidence=page.mean_confidence,
                        method="label_value",
                        evidence_snippet=snippet_around(lines, i, before=1, after=0),
                        status="found",
                    )
    return _not_found("form3.ca_firm")


def _warn_if_frn_missing_but_membership_found(
    results: list[ExtractedField], warnings: list[ExtractionWarning]
) -> None:
    by_name = {f.field_name: f for f in results}
    frn = by_name.get("form3.ca_frn")
    membership = by_name.get("form3.ca_membership_no")
    if frn and frn.status == "not_found" and membership and membership.status == "found":
        warnings.append(ExtractionWarning(
            page_number=membership.page_number,
            code="frn_missing_membership_present",
            message=(
                "CA firm registration number (FRN) not found, but a membership "
                "number was. These are not interchangeable (DEV-4 risk R14); "
                "FRN is reported as not_found rather than substituted."
            ),
        ))
