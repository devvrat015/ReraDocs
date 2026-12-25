"""Fields common to every RERA document type: identity, type, authority."""
from __future__ import annotations

import re

from typing import Optional

from .types import ExtractedField, ExtractionWarning, PageRecord
from .utils import RERA_ID_RE, CERT_REF_RE, label_patterns, find_value_near_label

# (document_type, [keyword phrases to look for in upper-cased OCR text])
# Order matters: first match wins. Based on the actual headings observed
# in document-layout-assessment.md and confirmed in sampled OCR output.
_TYPE_KEYWORDS: list[tuple[str, list[str]]] = [
    # Hyphenated "FORM-3" is the actual header in both sampled layouts.
    # The unhyphenated phrase and a bare "CHARTERED ACCOUNTANT" are
    # deliberately excluded: D4 (an inventory disclosure) mentions "Form 3"
    # and "Chartered Accountant" in a passing reference ("...issued by
    # Chartered Accountant") and was misclassified as form_3 until this
    # was tightened — a real false positive found while testing on the
    # actual documents, not a hypothetical.
    ("form_3", ["FORM-3", "CHARTERED ACCOUNTANT'S CERTIFICATE"]),
    ("inventory_disclosure", ["DISCLOSURE OF SOLD", "SOLD AND BOOK INVENTORY", "BOOKED INVENTORY"]),
    ("deviation_report", ["DEVIATION AND MODIFICATION", "DEVIATION REPORT", "MODIFICATION REPORT"]),
    # Marathi headings are included because the two certificate scans in
    # the real set are Marathi-dominant: "भोगवटा पत्र" is the occupancy
    # letter heading, "कमेन्समेन्ट सर्टिफिकेट" / "बांधकाम चालू" the
    # commencement one. These only match once Marathi trained data is
    # installed; with English-only OCR the pages are unreadable and
    # classification correctly falls back to the reference-code rule.
    ("occupancy_certificate", ["OCCUPANCY CERTIFICATE", "OCCUPANCY LETTER", "भोगवटा"]),
    ("commencement_certificate", ["COMMENCEMENT CERTIFICATE", "PERMISSION TO COMMENCE",
                                  "COMMENCEMENT OF CONSTRUCTION", "कमेन्समेन्ट",
                                  "बांधकाम चालू"]),
    ("completion_certificate", ["COMPLETION CERTIFICATE"]),
    ("registration_certificate", ["CERTIFICATE OF REGISTRATION"]),
]

# A certificate reference prefix is a weaker, fallback signal used only
# when no heading keyword was found in readable (usually English) text,
# e.g. for Marathi-dominant pages where keyword OCR fails but a Latin
# reference code like "CC/0129/23" still survives (see evaluation/report.md).
_CERT_PREFIX_TYPE = {
    "OC": "occupancy_certificate",
    "CC": "commencement_certificate",
    "BU": "completion_certificate",
}

ISSUING_AUTHORITY_KEYWORDS = [
    "MAHARERA", "MAHA RERA", "PUNE MUNICIPAL CORPORATION", "PIMPRI CHINCHWAD",
    "PCMC", "PMC", "PLANNING AUTHORITY", "MUNICIPAL CORPORATION",
]


def classify_document_type(
    pages: list[PageRecord], manifest_hint: Optional[str], warnings: list[ExtractionWarning]
) -> ExtractedField:
    """Classify by the earliest type keyword in the document, not list order.

    A certificate routinely *mentions* other certificate types in its
    conditions — the Rohan Ekam commencement certificate refers to the
    occupancy certificate ("भोगवटा") further down the page, and fixed
    priority order made that beat its own heading. Headings sit at the
    top, so the earliest occurrence is the far better signal.
    """
    # Compare letters and digits only: OCR varies the spacing and
    # punctuation of headings ("FORM- 3", a doubled apostrophe).
    def squash(text: str) -> str:
        return re.sub(r"[\s\-'’‘\"“”.]", "", text.upper())

    candidates = []
    for doc_type, phrases in _TYPE_KEYWORDS:
        for page in pages:
            squashed = squash(page.text)
            for phrase in phrases:
                idx = squashed.find(squash(phrase))
                if idx != -1:
                    candidates.append((page.page_number, idx, doc_type, phrase, page))

    if candidates:
        page_number, idx, doc_type, phrase, page = min(candidates, key=lambda c: (c[0], c[1]))
        others = {c[2] for c in candidates} - {doc_type}
        # `idx` counts squashed characters; map it back for the snippet.
        kept = [i for i, ch in enumerate(page.text) if squash(ch)]
        start = kept[idx] if idx < len(kept) else 0
        snippet = page.text[max(0, start - 20): start + len(phrase) + 20].replace("\n", " ")
        field = ExtractedField(
            field_name="common.document_type",
            value=doc_type,
            raw_text=phrase,
            page_number=page_number,
            confidence=page.mean_confidence,
            method="keyword",
            evidence_snippet=snippet.strip(),
            status="found",
        )
        if others:
            warnings.append(ExtractionWarning(
                page_number=page_number,
                code="other_document_types_mentioned",
                message=(
                    f"Classified as '{doc_type}' from the earliest heading keyword "
                    f"('{phrase}'). The document also mentions: {', '.join(sorted(others))} "
                    "— most likely references to other certificates rather than its own "
                    "type, but worth a look if the classification seems wrong."
                ),
            ))
        _check_hint_conflict(field, manifest_hint, warnings)
        return field

    # Fallback: certificate reference prefix survives even on low-confidence
    # (Marathi) pages where no heading keyword matched.
    for page in pages:
        m = CERT_REF_RE.search(page.text)
        if m:
            prefix = m.group(1).upper()
            doc_type = _CERT_PREFIX_TYPE.get(prefix)
            if doc_type:
                field = ExtractedField(
                    field_name="common.document_type",
                    value=doc_type,
                    raw_text=m.group(0),
                    page_number=page.page_number,
                    confidence=page.mean_confidence,
                    method="regex",
                    evidence_snippet=f"certificate reference prefix '{prefix}' (low-confidence fallback)",
                    status="ambiguous",
                )
                warnings.append(ExtractionWarning(
                    page_number=page.page_number,
                    code="type_from_reference_prefix_only",
                    message=(
                        f"Document type '{doc_type}' inferred only from certificate "
                        f"reference prefix '{prefix}'; no heading keyword matched, "
                        "likely due to low-confidence/non-English OCR."
                    ),
                ))
                _check_hint_conflict(field, manifest_hint, warnings)
                return field

    return ExtractedField(
        field_name="common.document_type",
        value=None,
        raw_text=None,
        page_number=None,
        confidence=None,
        method="keyword",
        evidence_snippet=None,
        status="not_found",
    )


def _check_hint_conflict(
    classified: ExtractedField, manifest_hint: Optional[str], warnings: list[ExtractionWarning]
) -> None:
    if manifest_hint and classified.value and manifest_hint != classified.value:
        warnings.append(ExtractionWarning(
            page_number=classified.page_number,
            code="conflicting_type_hint",
            message=(
                f"Manifest hint '{manifest_hint}' conflicts with content-based "
                f"classification '{classified.value}'. Both are retained; the "
                "manifest hint is a caller assertion, not extracted content "
                "(see DEV-4 risk R1/R13)."
            ),
        ))


def extract_rera_id(pages: list[PageRecord]) -> ExtractedField:
    for page in pages:
        m = RERA_ID_RE.search(page.text)
        if m:
            return ExtractedField(
                field_name="common.rera_id",
                value=m.group(0),
                raw_text=m.group(0),
                page_number=page.page_number,
                confidence=page.mean_confidence,
                method="regex",
                evidence_snippet=page.text[max(0, m.start() - 40) : m.end() + 10].replace("\n", " ").strip(),
                status="found",
            )
    return ExtractedField(
        field_name="common.rera_id", value=None, raw_text=None, page_number=None,
        confidence=None, method="regex", evidence_snippet=None, status="not_found",
    )


def extract_project_name(pages: list[PageRecord]) -> ExtractedField:
    labels = label_patterns("Project Name", "Name of the project", "PROJECT NAME")
    import re
    value_pattern = re.compile(r"[:\-]\s*([A-Za-z0-9 ,.'&\-]{2,60})")
    for page in pages:
        lines = page.text.splitlines()
        for i, line in enumerate(lines):
            for label in labels:
                m = label.search(line)
                if not m:
                    continue
                vm = value_pattern.search(line[m.end():])
                if vm:
                    value = vm.group(1).strip().lstrip(":- \t").rstrip(".,")
                    return ExtractedField(
                        field_name="common.project_name",
                        value=value,
                        raw_text=line.strip(),
                        page_number=page.page_number,
                        confidence=page.mean_confidence,
                        method="label_value",
                        evidence_snippet=line.strip()[:200],
                        status="found",
                    )
    return ExtractedField(
        field_name="common.project_name", value=None, raw_text=None, page_number=None,
        confidence=None, method="label_value", evidence_snippet=None, status="not_found",
    )


def extract_issuing_authority(pages: list[PageRecord]) -> ExtractedField:
    for page in pages:
        upper = page.text.upper()
        for kw in ISSUING_AUTHORITY_KEYWORDS:
            idx = upper.find(kw)
            if idx != -1:
                snippet = page.text[max(0, idx - 10) : idx + len(kw) + 30].replace("\n", " ")
                return ExtractedField(
                    field_name="common.issuing_authority",
                    value=kw.title(),
                    raw_text=kw,
                    page_number=page.page_number,
                    confidence=page.mean_confidence,
                    method="keyword",
                    evidence_snippet=snippet.strip(),
                    status="found",
                )
    return ExtractedField(
        field_name="common.issuing_authority", value=None, raw_text=None, page_number=None,
        confidence=None, method="keyword", evidence_snippet=None, status="not_found",
    )


def extract_common_fields(
    pages: list[PageRecord], manifest_hint: Optional[str], warnings: list[ExtractionWarning]
) -> list[ExtractedField]:
    return [
        classify_document_type(pages, manifest_hint, warnings),
        extract_rera_id(pages),
        extract_project_name(pages),
        extract_issuing_authority(pages),
    ]
