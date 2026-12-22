"""Orchestrates which rule-based extractors run for a document."""
from __future__ import annotations

from typing import Optional

from . import certificate, common, form3, inventory, legal
from .types import ExtractedField, ExtractionWarning, PageRecord

_CERTIFICATE_TYPES = {
    "occupancy_certificate", "completion_certificate", "commencement_certificate",
    "registration_certificate", "extension_certificate",
}
_FORM3_TYPES = {"form_3", "form_3_ca_certificate"}
_INVENTORY_TYPES = {"inventory_disclosure", "sold_inventory_disclosure"}
_LEGAL_TYPES = {"deviation_report", "legal", "complaint_order"}

# Manifest hints use a slightly different vocabulary than the content
# classifier's output; normalize both to the same set before dispatch.
_HINT_ALIASES = {
    "form_3_ca_certificate": "form_3",
    "sold_inventory_disclosure": "inventory_disclosure",
}


def extract_fields(
    pages: list[PageRecord], manifest_type_hint: Optional[str]
) -> tuple[list[ExtractedField], list[ExtractionWarning]]:
    warnings: list[ExtractionWarning] = []
    normalized_hint = _HINT_ALIASES.get(manifest_type_hint, manifest_type_hint)

    fields = common.extract_common_fields(pages, normalized_hint, warnings)
    classified_type = next((f.value for f in fields if f.field_name == "common.document_type"), None)

    # Prefer content classification; fall back to the manifest hint when
    # content classification could not resolve a type (e.g. low-confidence
    # Marathi-only pages). Either way this dispatch choice is recorded.
    effective_type = classified_type or normalized_hint
    if effective_type is None:
        warnings.append(ExtractionWarning(
            page_number=None,
            code="no_type_specific_extraction",
            message="No content-based or manifest document type available; only common fields were attempted.",
        ))
        return fields, warnings

    if effective_type in _FORM3_TYPES:
        fields += form3.extract(pages, warnings)
    if effective_type in _CERTIFICATE_TYPES:
        fields += certificate.extract(pages, warnings)
    if effective_type in _INVENTORY_TYPES:
        fields += inventory.extract(pages, warnings)
    if effective_type in _LEGAL_TYPES:
        fields += legal.extract(pages, warnings)

    return fields, warnings
