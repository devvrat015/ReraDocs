"""Reshapes a Form3Analysis into the DEV-28 API contract.

Every extracted field and unit-level cell must carry
`{value, status, confidence, source_page, source_label, validation_errors}`
(DEV-28's own wording). The internal `Value`/`CostLine`/`UnitRow`
dataclasses (schema.py) keep the shape they've had since this package
was built — dozens of call sites across analyser.py and validate.py
already read/write that shape, and reworking all of them into the exact
external contract would be a large, regression-risky rewrite for no
internal benefit. This module is the one place that performs the
reshape, at the API boundary only.
"""
from __future__ import annotations

from typing import Any, Optional

from .schema import Check, CostLine, Form3Analysis, Section, UnitRow, Value

# Canonical human label per Form3Analysis attribute, used as a
# source_label fallback when a Value didn't set one itself. This is the
# field's *role* ("Promoter"), not a transcription of the exact label
# text printed in the source document next to that value — capturing
# the latter isn't plumbed through every extractor yet, and claiming
# otherwise would overstate what the data actually carries.
FIELD_LABELS: dict[str, str] = {
    "promoter": "Promoter",
    "ca_office_address": "CA Office Address",
    "project_name": "Project Name",
    "project_address": "Project Address",
    "registered_office": "Registered Office",
    "rera_number": "MahaRERA Registration Number",
    "certificate_as_on_date": "Certificate As-On Date",
    "percent_completion": "% Completion",
    "gross_withdrawable": "Gross Withdrawable Amount",
    "amount_withdrawn": "Amount Already Withdrawn",
    "net_withdrawable": "Net Withdrawable Amount",
    "balance_cost_to_complete": "Estimated Balance Cost to Complete",
    "balance_receivables_sold": "Balance Receivables (Sold Units)",
    "unsold_area": "Balance Unsold Area",
    "estimated_unsold_proceeds": "Estimated Unsold Sales Proceeds",
    "estimated_total_receivables": "Estimated Total Receivables",
    "deposit_rule_percent": "Designated Account Deposit Rule (%)",
    "deposit_amount": "Amount to be Deposited in Designated Account",
    "bank_deposits": "Designated Account Deposits",
    "bank_withdrawals": "Designated Account Withdrawals",
    "bank_closing_balance": "Designated Account Closing Balance",
    "ca_firm": "Chartered Accountant Firm",
    "ca_name": "Chartered Accountant Name",
    "ca_frn": "CA Firm Registration Number (FRN)",
    "ca_membership_no": "CA Membership Number",
    "ca_udin": "UDIN",
    "certificate_date": "Certificate Signing Date",
    "certificate_place": "Certificate Signing Place",
    "ca_comments": "CA Comments / Observations",
    "unsold_ready_reckoner_rate": "Unsold Ready-Reckoner Rate",
}

# The order these appear on the Form 3 analysis page / DEV-28's own
# "Filing identity" + reconciliation field list.
VALUE_FIELDS: list[str] = [
    "promoter", "project_name", "project_address", "registered_office",
    "rera_number", "certificate_as_on_date", "percent_completion",
    "gross_withdrawable", "amount_withdrawn", "net_withdrawable",
    "balance_cost_to_complete", "balance_receivables_sold", "unsold_area",
    "estimated_unsold_proceeds", "estimated_total_receivables",
    "deposit_rule_percent", "deposit_amount", "bank_deposits", "bank_withdrawals",
    "bank_closing_balance", "ca_firm", "ca_name", "ca_frn",
    "ca_membership_no", "ca_udin", "certificate_date", "certificate_place",
    "ca_comments", "unsold_ready_reckoner_rate", "ca_office_address",
]

# DEV-28's exact wording uses "missing"; this package has always said
# "not_found" internally (see schema.py's Value docstring for why that
# isn't renamed everywhere). Translated only here, at the boundary.
_STATUS_TO_API = {"not_found": "missing"}
_VALID_API_STATUSES = {"found", "missing", "ambiguous", "conflicting", "invalid"}


def _api_status(status: str) -> str:
    mapped = _STATUS_TO_API.get(status, status)
    return mapped if mapped in _VALID_API_STATUSES else status


def calibrated_confidence(value: Value) -> float:
    """0.0-1.0 confidence, calibrated from status first, OCR score second.

    `Value.confidence` is the OCR engine's own 0-100 score (page- or
    word-level), left as-is internally since many call sites already set
    it that way. This is the one function that turns it into the
    calibrated per-field score DEV-28 asks for:

    - not_found / conflicting / invalid -> 0.0: nothing to be confident
      about, or a known contradiction.
    - ambiguous -> OCR confidence, but capped at 0.5. Ambiguity here is
      usually about the field's *role* (which row/column it is), which
      OCR character-confidence doesn't measure at all, so it can't be
      allowed to push the score above the cap.
    - found, no OCR confidence recorded -> 0.75, a documented default,
      not a measurement (happens for values accepted from non-OCR
      sources, which this pipeline doesn't currently have, but the case
      is handled rather than crashing).
    - found, with OCR confidence -> that confidence / 100, directly.
    """
    if value.status in ("not_found", "conflicting", "invalid"):
        return 0.0
    if value.confidence is None:
        return 0.75 if value.status == "found" else 0.4
    base = max(0.0, min(1.0, value.confidence / 100.0))
    if value.status == "ambiguous":
        return round(min(base, 0.5), 2)
    return round(base, 2)


def serialize_value(value: Value, field_name: Optional[str] = None,
                    default_label: Optional[str] = None) -> dict[str, Any]:
    """One field/cell in the exact DEV-28 contract shape."""
    label = value.source_label or default_label or FIELD_LABELS.get(field_name or "")
    return {
        "value": value.amount if value.amount is not None else value.raw_text,
        "status": _api_status(value.status),
        "confidence": calibrated_confidence(value),
        "source_page": value.page,
        "source_label": label,
        "validation_errors": list(value.validation_errors),
    }


def serialize_cost_line(line: CostLine) -> dict[str, Any]:
    return {
        "key": line.key,
        "label": line.label,
        "estimated": serialize_value(line.estimated, default_label=line.label),
        "incurred": serialize_value(line.incurred, default_label=line.label),
    }


def serialize_unit_row(row: UnitRow) -> dict[str, Any]:
    return {
        "granularity": row.granularity,
        "serial_no": row.serial_no,
        "wing": row.wing,
        "unit_number": row.unit_number,
        "carpet_area": row.carpet_area,
        "consideration": row.consideration,
        "received": row.received,
        "balance": row.balance,
        "ready_reckoner_valuation": row.ready_reckoner_valuation,
        "landowner_allocation": row.landowner_allocation,
        "remarks": row.remarks,
        "page": row.page,
    }


def serialize_check(check: Check) -> dict[str, Any]:
    return {
        "rule": check.rule,
        "description": check.description,
        "status": check.status,
        "expected": check.expected,
        "observed": check.observed,
        "delta": check.delta,
        "message": check.message,
    }


def serialize_section(section: Section) -> dict[str, Any]:
    return {
        "key": section.key, "title": section.title, "present": section.present,
        "pages": section.pages, "note": section.note,
    }


_VALUE_KEYS = ("amount", "raw_text", "page", "confidence", "status",
              "source_label", "validation_errors")


def _rebuild_value(d: dict) -> Value:
    return Value(**{k: d[k] for k in _VALUE_KEYS if k in d})


def _rebuild_cost_line(d: dict) -> CostLine:
    return CostLine(key=d["key"], label=d["label"],
                    estimated=_rebuild_value(d["estimated"]), incurred=_rebuild_value(d["incurred"]))


def _rebuild_unit_row(d: dict) -> UnitRow:
    return UnitRow(**d)


def rebuild_analysis(stored: dict[str, Any]) -> Form3Analysis:
    """Reconstruct a Form3Analysis from its stored internal JSON.

    `pipeline.py` persists `Form3Analysis.to_dict()` (the internal
    dataclass shape) via `storage.save_form3_analysis`. The API always
    serves the DEV-28 contract instead (`serialize_form3_analysis`), so
    a read has to go JSON -> dataclasses -> API JSON. Storing the API
    shape directly at write time was the alternative; this round-trip
    was chosen instead to keep the pipeline/storage write path (already
    tested against all 7 real documents) untouched, since reconstruction
    only runs on the much rarer read path.
    """
    analysis = Form3Analysis(
        document_id=stored.get("document_id"), source_filename=stored.get("source_filename"),
        layout_style=stored.get("layout_style", "unknown"),
        project_name_from_manifest=stored.get("project_name_from_manifest"),
        cost_lines=[_rebuild_cost_line(c) for c in stored.get("cost_lines", [])],
        subtotal_land=_rebuild_cost_line(stored["subtotal_land"]),
        subtotal_development=_rebuild_cost_line(stored["subtotal_development"]),
        total_cost=_rebuild_cost_line(stored["total_cost"]),
        sold_rows=[_rebuild_unit_row(r) for r in stored.get("sold_rows", [])],
        sold_totals=_rebuild_unit_row(stored["sold_totals"]),
        sold_totals_source=stored.get("sold_totals_source", "none"),
        unsold_rows=[_rebuild_unit_row(r) for r in stored.get("unsold_rows", [])],
        sold_subtotals=stored.get("sold_subtotals", []),
        unsold_totals=_rebuild_unit_row(stored.get("unsold_totals") or {"granularity": "aggregate"}),
        ready_reckoner_rates=stored.get("ready_reckoner_rates", []),
        finance_rows=stored.get("finance_rows", []),
        bank_accounts=stored.get("bank_accounts", []),
        sections=[Section(**s) for s in stored.get("sections", [])],
        checks=[Check(**c) for c in stored.get("checks", [])],
        warnings=stored.get("warnings", []),
        unclear_pages=stored.get("unclear_pages", []),
    )
    for name in VALUE_FIELDS:
        if name in stored:
            setattr(analysis, name, _rebuild_value(stored[name]))
    return analysis


def serialize_form3_analysis(
    analysis: Form3Analysis, *, run_id: Optional[int] = None,
    document_hash: Optional[str] = None, page_count: Optional[int] = None,
    created_at: Optional[str] = None,
) -> dict[str, Any]:
    """Full DEV-28-shaped JSON for one Form 3 snapshot."""
    out: dict[str, Any] = {
        "document_id": analysis.document_id,
        "run_id": run_id,
        "snapshot_created_at": created_at,
        "source_filename": analysis.source_filename,
        "document_hash": document_hash,
        "page_count": page_count,
        "layout_style": analysis.layout_style,
    }
    for name in VALUE_FIELDS:
        out[name] = serialize_value(getattr(analysis, name), field_name=name)

    # Deliberately separate from project_name above, same reasoning as
    # the schema docstring: a caller-supplied assertion, never merged
    # into a document-confirmed field.
    out["project_name_from_manifest"] = analysis.project_name_from_manifest

    out["cost_lines"] = [serialize_cost_line(l) for l in analysis.cost_lines]
    out["subtotal_land"] = serialize_cost_line(analysis.subtotal_land)
    out["subtotal_development"] = serialize_cost_line(analysis.subtotal_development)
    out["total_cost"] = serialize_cost_line(analysis.total_cost)

    out["sold_rows"] = [serialize_unit_row(r) for r in analysis.sold_rows]
    out["sold_totals"] = serialize_unit_row(analysis.sold_totals)
    out["sold_totals_source"] = analysis.sold_totals_source
    out["unsold_rows"] = [serialize_unit_row(r) for r in analysis.unsold_rows]
    out["unsold_totals"] = serialize_unit_row(analysis.unsold_totals)
    out["sold_subtotals"] = analysis.sold_subtotals
    out["ready_reckoner_rates"] = analysis.ready_reckoner_rates

    out["finance_rows"] = analysis.finance_rows
    out["bank_accounts"] = analysis.bank_accounts
    out["sections"] = [serialize_section(s) for s in analysis.sections]
    out["checks"] = [serialize_check(c) for c in analysis.checks]
    out["warnings"] = analysis.warnings
    out["unclear_pages"] = analysis.unclear_pages
    return out
