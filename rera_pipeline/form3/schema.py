"""Standard output shape for a Form 3 analysis.

Every monetary value keeps both the normalized decimal string and the
raw OCR text it came from, plus the page it was read off, so a reviewer
can always get back to the source. Absent values are explicit (`None`
with a status) rather than silently missing keys — a Form 3 that
genuinely omits a section must be distinguishable from one the analyser
failed to read.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Value:
    """One extracted value with its provenance.

    `status` here is the internal vocabulary this package has used from
    the start (`not_found` rather than `missing`). The public API layer
    (`web/api.py`) translates to the DEV-28 contract's exact wording at
    the serialization boundary rather than renaming it throughout this
    module — hundreds of internal call sites already read `not_found`,
    and the rename carries no benefit for them.
    """
    amount: Optional[str] = None       # canonical decimal string, no separators
    raw_text: Optional[str] = None     # exactly as OCR read it
    page: Optional[int] = None
    confidence: Optional[float] = None
    status: str = "not_found"          # found | not_found | ambiguous | conflicting | invalid
    # What in the source identified this as the right field — e.g. "Promoter"
    # or a CostLine's own `.label`. This is the field's canonical name/role,
    # not a transcription of the exact label text printed on the page (that
    # finer-grained capture isn't plumbed through every extractor yet) —
    # documented as such rather than overclaiming precision the data doesn't
    # have.
    source_label: Optional[str] = None
    # Populated when a consistency check (validate.py) implicates this
    # specific value — e.g. "fails gross - withdrawn = net by 700000".
    # Mutated in place by validate.py, which holds direct references to
    # the same Value objects living in the Form3Analysis tree.
    validation_errors: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        """True when the field has a usable value — numeric or text.

        `amount` is only ever set for numeric fields (costs, dates as
        ISO strings); identity fields like promoter or project_name
        carry their value in `raw_text` instead and never set `amount`.
        Requiring `amount is not None` unconditionally silently
        undercounted every text field as "not found" even when
        extraction had correctly set status="found" — caught when
        promoter/project_name coverage didn't move after a fix that
        visibly worked on 7/7 documents.
        """
        return self.status == "found" and (self.amount is not None or self.raw_text is not None)

    def as_float(self) -> Optional[float]:
        try:
            return float(self.amount) if self.amount is not None else None
        except (TypeError, ValueError):
            return None

    def flag(self, message: str, downgrade_to: str = "ambiguous") -> None:
        """Record a failed consistency check against this value.

        Only downgrades a currently-`found` value — a value already
        `not_found`/`ambiguous`/etc. keeps its existing status, since
        there's nothing more confident to downgrade from.
        """
        self.validation_errors.append(message)
        if self.status == "found":
            self.status = downgrade_to


@dataclass
class CostLine:
    """One line item of the cost tables, with both bases where present."""
    key: str
    label: str
    estimated: Value = field(default_factory=Value)
    incurred: Value = field(default_factory=Value)


@dataclass
class UnitRow:
    """One row of the receivables annexure (Table C) or unsold valuation.

    `granularity` records whether this row is a single flat or an
    aggregate over a building/floor range — the two real samples differ
    on this, and treating an aggregate as a unit would be wrong.

    `consideration` is only ever populated for a *sold* row (the actual
    agreement/allotment-letter price). `ready_reckoner_valuation` is only
    ever populated for an *unsold* row (the government-rate estimate,
    never an agreement price — nothing has been sold yet). These used to
    share one field name; DEV-28 explicitly calls out conflating a sold
    agreement value with an unsold ready-reckoner estimate as something
    to avoid, and a shared field name risked exactly that the moment the
    two lists were merged or exported together, even though the
    extraction code itself always knew which list a row came from.
    """
    granularity: str                      # unit | aggregate | unknown
    serial_no: Optional[str] = None
    wing: Optional[str] = None
    unit_number: Optional[str] = None
    carpet_area: Optional[str] = None
    consideration: Optional[str] = None            # sold rows only: agreement value
    received: Optional[str] = None                 # sold rows only
    balance: Optional[str] = None                  # sold rows only
    ready_reckoner_valuation: Optional[str] = None  # unsold rows only
    # Not yet extracted by any pattern — declared rather than omitted, so
    # the schema's shape matches what DEV-28 asks for and a consumer can
    # tell "not supported yet" apart from "field doesn't exist".
    landowner_allocation: Optional[str] = None
    remarks: Optional[str] = None
    page: Optional[int] = None
    raw_cells: list[str] = field(default_factory=list)
    # Why a person should look at this row on the page, if they should.
    check: Optional[str] = None


@dataclass
class Section:
    """Presence/location record for one standard Form 3 section."""
    key: str
    title: str
    present: bool
    pages: list[int] = field(default_factory=list)
    note: Optional[str] = None


@dataclass
class Check:
    """One arithmetic consistency check against the extracted numbers."""
    rule: str
    description: str
    status: str                 # passed | failed | inconclusive
    expected: Optional[str] = None
    observed: Optional[str] = None
    delta: Optional[str] = None
    message: str = ""


@dataclass
class Form3Analysis:
    document_id: Optional[str] = None
    source_filename: Optional[str] = None
    layout_style: str = "unknown"   # merged_columns | split_tables | unknown

    # --- header / identity ---
    promoter: Value = field(default_factory=Value)
    project_name: Value = field(default_factory=Value)
    # Never merged into project_name above: this is a caller-supplied
    # assertion (how the PDF was labeled/filed), not something the
    # document itself states. Kept separate and separately labeled so a
    # document whose own text never names its project (Nandha Residency's
    # RERA-number field has the project name typed into it by mistake,
    # and nowhere else) still shows something useful without presenting
    # it as document-confirmed fact.
    project_name_from_manifest: Optional[str] = None
    project_address: Value = field(default_factory=Value)
    registered_office: Value = field(default_factory=Value)
    rera_number: Value = field(default_factory=Value)
    certificate_as_on_date: Value = field(default_factory=Value)

    # --- cost tables (A / B) ---
    cost_lines: list[CostLine] = field(default_factory=list)
    subtotal_land: CostLine = field(default_factory=lambda: CostLine("subtotal_land", "Sub-total of land cost"))
    subtotal_development: CostLine = field(default_factory=lambda: CostLine("subtotal_development", "Sub-total of development cost"))
    total_cost: CostLine = field(default_factory=lambda: CostLine("total_cost", "Total cost of the project"))

    # --- progress / withdrawal summary ---
    percent_completion: Value = field(default_factory=Value)
    gross_withdrawable: Value = field(default_factory=Value)
    amount_withdrawn: Value = field(default_factory=Value)
    net_withdrawable: Value = field(default_factory=Value)

    # --- receivables (Table C + unsold valuation) ---
    sold_rows: list[UnitRow] = field(default_factory=list)
    sold_totals: UnitRow = field(default_factory=lambda: UnitRow(granularity="aggregate"))
    sold_totals_source: str = "none"          # printed | row_sum | none
    unsold_rows: list[UnitRow] = field(default_factory=list)
    unsold_ready_reckoner_rate: Value = field(default_factory=Value)
    # Totals printed part-way down the sold table, one per wing or block.
    sold_subtotals: list[dict[str, Any]] = field(default_factory=list)
    unsold_totals: UnitRow = field(default_factory=lambda: UnitRow(granularity="aggregate"))
    # One entry per floor band: {"floors": "1st to 4th", "rate": "67720", "page": 5}
    ready_reckoner_rates: list[dict[str, Any]] = field(default_factory=list)

    # --- reconciliation (Table D) ---
    balance_cost_to_complete: Value = field(default_factory=Value)
    balance_receivables_sold: Value = field(default_factory=Value)
    unsold_area: Value = field(default_factory=Value)
    estimated_unsold_proceeds: Value = field(default_factory=Value)
    estimated_total_receivables: Value = field(default_factory=Value)
    deposit_rule_percent: Value = field(default_factory=Value)
    # The rupee amount to be deposited, where the form prints one.
    deposit_amount: Value = field(default_factory=Value)

    # --- bank account (Table E) ---
    bank_deposits: Value = field(default_factory=Value)
    bank_withdrawals: Value = field(default_factory=Value)
    bank_closing_balance: Value = field(default_factory=Value)

    # --- means of finance (Table F) ---
    finance_rows: list[dict[str, Any]] = field(default_factory=list)
    # One entry per designated account: {"account", "opening", "deposits",
    # "withdrawals", "closing", "page"}
    bank_accounts: list[dict[str, Any]] = field(default_factory=list)

    # --- CA sign-off (Table G) ---
    ca_firm: Value = field(default_factory=Value)
    ca_office_address: Value = field(default_factory=Value)
    ca_name: Value = field(default_factory=Value)
    ca_frn: Value = field(default_factory=Value)
    ca_membership_no: Value = field(default_factory=Value)
    ca_udin: Value = field(default_factory=Value)
    certificate_date: Value = field(default_factory=Value)
    certificate_place: Value = field(default_factory=Value)
    ca_comments: Value = field(default_factory=Value)

    # --- meta ---
    # Badly scanned pages that certificate values were read from.
    unclear_pages: list[int] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def coverage(self) -> dict[str, int]:
        """How many of the headline fields were actually found."""
        headline = [
            self.promoter, self.project_name, self.rera_number,
            self.certificate_as_on_date, self.total_cost.estimated,
            self.total_cost.incurred, self.percent_completion,
            self.gross_withdrawable, self.amount_withdrawn, self.net_withdrawable,
            self.ca_firm, self.ca_membership_no,
        ]
        found = sum(1 for v in headline if v.found)
        return {"found": found, "total": len(headline)}
