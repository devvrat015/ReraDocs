"""Stage 1: scope detection + retrieval. No LLM call happens here.

Matches a free-text question against the small, fixed universe this
system actually knows about — ~8 projects, ~30 Form 3 fields — and
fetches only the matching structured subset. A question matching
neither is routed to "out of scope" before any data is even touched;
see `chatbot/pipeline.py` for how this result is used.

Field-path vocabulary: a bare name (e.g. "promoter") is a top-level
Form3Analysis Value field, matching `api_schema.VALUE_FIELDS`. A
"costline:<key>" path (e.g. "costline:total_cost") is one of the three
two-basis cost lines (subtotal_land / subtotal_development /
total_cost), which need a separate estimated-vs-incurred basis word.

Unit-level questions (Annexure-A Table C) are matched separately, by
`match_unit_query`, because they aren't one scalar per project: the
underlying data is a *list* of per-flat rows, so a question either picks
one row out of it ("balance on flat 203") or aggregates over many
("total received across sold units"). See `UnitQuery`.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

from .. import storage
from ..form3.api_schema import FIELD_LABELS, VALUE_FIELDS, rebuild_analysis

COST_LINE_KEYS = {"subtotal_land", "subtotal_development", "total_cost"}
COST_LINE_LABELS = {
    "subtotal_land": "Land Cost",
    "subtotal_development": "Development/Construction Cost",
    "total_cost": "Total Project Cost",
}

# Phrase -> canonical field path. Longer/more specific phrases are
# listed first in FIELD_SYNONYMS so a longer match is tried before a
# shorter substring of it (checked in insertion order below).
FIELD_SYNONYMS: dict[str, str] = {
    "total estimated cost": "costline:total_cost",
    "total cost incurred": "costline:total_cost",
    "actual cost incurred": "costline:total_cost",
    "estimated land cost": "costline:subtotal_land",
    "actual land cost": "costline:subtotal_land",
    "land cost": "costline:subtotal_land",
    "cost relates to land": "costline:subtotal_land",
    "relates to land": "costline:subtotal_land",
    "development cost": "costline:subtotal_development",
    "construction cost": "costline:subtotal_development",
    "total cost": "costline:total_cost",
    "estimated project cost": "costline:total_cost",
    "project cost incurred": "costline:total_cost",
    "estimated cost": "costline:total_cost",
    "cost incurred": "costline:total_cost",
    "actual cost": "costline:total_cost",

    "promoter": "promoter", "builder": "promoter", "developer": "promoter",
    "registered office": "registered_office",
    "project address": "project_address",
    "project name": "project_name",
    "rera number": "rera_number", "rera id": "rera_number",
    "registration number": "rera_number", "maharera number": "rera_number",
    "reporting date": "certificate_as_on_date", "as on date": "certificate_as_on_date",
    "as-of date": "certificate_as_on_date", "as of date": "certificate_as_on_date",
    "snapshot date": "certificate_as_on_date",

    "percent completion": "percent_completion", "percentage completion": "percent_completion",
    "percent complete": "percent_completion", "completion percentage": "percent_completion",
    "completion": "percent_completion",
    "gross withdrawable": "gross_withdrawable", "eligible withdrawal": "gross_withdrawable",
    "eligible to be withdrawn": "gross_withdrawable", "eligible for withdrawal": "gross_withdrawable",
    "amount withdrawn": "amount_withdrawn", "already withdrawn": "amount_withdrawn",
    "already been withdrawn": "amount_withdrawn",
    "net withdrawable": "net_withdrawable", "net amount": "net_withdrawable",
    "remaining withdrawable": "net_withdrawable", "still be withdrawn": "net_withdrawable",

    "balance cost to complete": "balance_cost_to_complete", "balance cost": "balance_cost_to_complete",
    "balance receivables": "balance_receivables_sold",
    "unsold area": "unsold_area",
    "unsold proceeds": "estimated_unsold_proceeds",
    "total receivables": "estimated_total_receivables",
    "deposit rule": "deposit_rule_percent",

    "bank deposits": "bank_deposits", "deposits": "bank_deposits",
    "bank withdrawals": "bank_withdrawals",
    "closing balance": "bank_closing_balance", "bank balance": "bank_closing_balance",

    "chartered accountant": "ca_firm", "ca firm": "ca_firm", "auditor": "ca_firm",
    "frn": "ca_frn", "firm registration number": "ca_frn",
    "membership number": "ca_membership_no", "membership no": "ca_membership_no",
    "udin": "ca_udin",
    "signing date": "certificate_date", "signed on": "certificate_date",
    "signing place": "certificate_place",
    "ready reckoner": "unsold_ready_reckoner_rate",
}

ESTIMATED_WORDS = re.compile(r"\b(estimated|projected|planned)\b", re.IGNORECASE)
INCURRED_WORDS = re.compile(r"\b(actual|incurred|spent)\b", re.IGNORECASE)

COMPARISON_WORDS = re.compile(
    r"\b(highest|lowest|most|least|maximum|minimum|max|min|compare|rank|"
    r"which project|across projects|all projects|every project)\b",
    re.IGNORECASE,
)

# --- Unit-level (Annexure-A Table C) vocabulary -----------------------------
# Same fixed-vocabulary discipline as FIELD_SYNONYMS above: every question
# shape answerable about per-unit data is listed explicitly, so Stage 2 can
# compute it in plain Python. Nothing here is inferred by a model.

# Phrase -> UnitRow attribute. Longer phrases first (insertion order is
# the match order), same as FIELD_SYNONYMS.
UNIT_FIELD_SYNONYMS: dict[str, str] = {
    # Money still to come is the balance, although these say "received".
    "yet to be received": "balance", "still to be received": "balance",
    "to be received": "balance", "yet to be collected": "balance",
    "still to be collected": "balance", "to be collected": "balance",

    "unit consideration": "consideration",
    "agreement value": "consideration", "agreement price": "consideration",
    "sale consideration": "consideration", "sale price": "consideration",
    "selling price": "consideration", "sale value": "consideration",
    "unit price": "consideration", "consideration": "consideration",

    "received amount": "received", "amount received": "received",
    "amount collected": "received", "amount paid": "received",
    "received": "received", "collected": "received",

    "balance amount": "balance", "amount outstanding": "balance",
    "outstanding amount": "balance", "amount due": "balance",
    "amount pending": "balance", "balance": "balance",
    "outstanding": "balance", "still due": "balance", "still owed": "balance",

    "carpet area": "carpet_area",
}

UNIT_FIELD_LABELS = {
    "consideration": "Unit Consideration (agreement value)",
    "received": "Received Amount",
    "balance": "Balance Amount",
    "carpet_area": "Carpet Area (Sq.Mtr.)",
}

# "flat 203", "unit no. 1105", "shop #7", "flat A-708", "flat T1-101" -- an
# optional tower or wing part before a dash, and the trailing letter covers
# suffixed numbers like "203A" seen in some annexures.
UNIT_ID_RE = re.compile(
    r"\b(?:flat|unit|shop|apartment)\s*(?:nos?\.?|number|#)?\s*((?:[A-Za-z0-9]{1,4}[-/])?[A-Za-z]{0,4}[0-9]{1,5}[A-Za-z]?)\b",
    re.IGNORECASE,
)
# "wing 1", "wing-01", "WING-01" all mean the same wing.
WING_RE = re.compile(r"\bwing[\s\-]*0*([0-9]{1,2})\b", re.IGNORECASE)

# A question is only treated as unit-level when it actually talks about
# units. Without this, "total cost" would be hijacked by the aggregate
# path the moment it contained the word "total".
UNIT_SCOPE_WORDS = re.compile(
    r"\b(unit|units|flat|flats|shop|shops|apartment|apartments|"
    r"unit-wise|unitwise|per unit|buyer|buyers)\b",
    re.IGNORECASE,
)
UNSOLD_WORDS = re.compile(r"\bunsold\b", re.IGNORECASE)

# "How much ... from buyers/flats" asks for the total without saying so. Only
# for several units: "the balance on the flat" names no flat to add up.
HOW_MUCH_OF_ALL = re.compile(
    r"^(?=.*\bhow much\b)(?=.*\b(units|flats|shops|apartments|buyers)\b)",
    re.IGNORECASE | re.DOTALL,
)
SUM_WORDS = re.compile(r"\b(total|sum|combined|aggregate|altogether|overall)\b", re.IGNORECASE)
COUNT_WORDS = re.compile(r"\b(how many|number of|count of|count)\b", re.IGNORECASE)
AVERAGE_WORDS = re.compile(r"\b(average|mean|typical)\b", re.IGNORECASE)
COLLECTION_RATE_WORDS = re.compile(
    r"\b(percent|percentage|%|proportion|share)\b[^.?]*\b(collect\w*|receiv\w*|recover\w*)\b"
    r"|\b(collect\w*|receiv\w*|recover\w*)\b[^.?]*\b(percent|percentage|%)\b",
    re.IGNORECASE,
)


@dataclass
class UnitQuery:
    """A recognized question about Annexure-A Table C's per-unit rows.

    `kind="lookup"` picks one row out of the table (by unit number, and
    wing when given); `kind="aggregate"` runs one arithmetic operation
    over many rows. Either way Stage 2 does the work -- this just records
    what was asked.
    """
    kind: str                            # lookup | aggregate
    label: str
    field: Optional[str] = None          # UnitRow attribute; None for a bare count
    unit_number: Optional[str] = None
    wing: Optional[str] = None
    aggregate: Optional[str] = None      # sum | count | average | collection_rate
    scope: str = "sold"                  # sold | unsold


def match_unit_field(question: str) -> Optional[str]:
    lowered = question.lower()
    for phrase, attr in UNIT_FIELD_SYNONYMS.items():
        if phrase in lowered:
            return attr
    return None


def match_unit_query(question: str) -> Optional[UnitQuery]:
    """Recognize a per-unit question, or return None to leave it to the
    scalar-field path (`match_all_fields`).

    Deliberately conservative: a question with no unit identifier and no
    unit-scope word is never treated as unit-level, so the existing
    headline-figure questions keep resolving exactly as they did.
    """
    lowered = question.lower()
    scope = "unsold" if UNSOLD_WORDS.search(lowered) else "sold"
    wing_match = WING_RE.search(lowered)
    wing = wing_match.group(1) if wing_match else None
    unit_match = UNIT_ID_RE.search(lowered)
    attr = match_unit_field(question)

    if unit_match:
        if attr is None:
            return None  # names a flat but not what about it -- out of scope
        unit_number = unit_match.group(1).upper()
        where = f"Flat {unit_number}" + (f", Wing {wing}" if wing else "")
        return UnitQuery(
            kind="lookup", label=f"{UNIT_FIELD_LABELS[attr]} ({where})",
            field=attr, unit_number=unit_number, wing=wing, scope=scope,
        )

    if not UNIT_SCOPE_WORDS.search(lowered):
        return None

    where = f" in Wing {wing}" if wing else ""
    sold_label = "unsold" if scope == "unsold" else "sold"

    if COLLECTION_RATE_WORDS.search(lowered) and scope == "sold":
        return UnitQuery(
            kind="aggregate", label=f"Collection rate across sold units{where}",
            field=None, wing=wing, aggregate="collection_rate", scope=scope,
        )
    if COUNT_WORDS.search(lowered):
        return UnitQuery(
            kind="aggregate", label=f"Number of {sold_label} units{where}",
            field=None, wing=wing, aggregate="count", scope=scope,
        )
    if attr is None:
        return None
    if AVERAGE_WORDS.search(lowered):
        return UnitQuery(
            kind="aggregate",
            label=f"Average {UNIT_FIELD_LABELS[attr]} across {sold_label} units{where}",
            field=attr, wing=wing, aggregate="average", scope=scope,
        )
    if SUM_WORDS.search(lowered) or HOW_MUCH_OF_ALL.search(lowered):
        return UnitQuery(
            kind="aggregate",
            label=f"Total {UNIT_FIELD_LABELS[attr]} across {sold_label} units{where}",
            field=attr, wing=wing, aggregate="sum", scope=scope,
        )
    return None


@dataclass
class FieldMatch:
    path: str              # bare Value field name, or "costline:<key>"
    label: str
    basis: Optional[str] = None   # "estimated" | "incurred", only for costline paths


@dataclass
class ProjectMatch:
    project_id: str
    project_name: str


@dataclass
class RetrievalResult:
    question: str
    field: Optional[FieldMatch]
    projects: list[ProjectMatch] = field(default_factory=list)
    is_comparison: bool = False
    # Set (to the matched labels) when the question names more than one
    # distinct field. Takes priority over `field`/`in_scope` — a
    # multi-field question is routed out of scope rather than silently
    # answered as if only its first-matched field had been asked.
    multi_field_labels: Optional[list[str]] = None
    # Set instead of `field` when the question is about Annexure-A Table
    # C's per-unit rows rather than a headline figure.
    unit_query: Optional[UnitQuery] = None

    @property
    def in_scope(self) -> bool:
        """At least enough was recognized to attempt an answer.

        A field with no named project is still in-scope when the
        question is a cross-project comparison — that's the one case
        where "no specific project" is expected, not a failure to match.
        A question naming multiple distinct fields is never in scope —
        see `multi_field_labels`.

        A unit question always needs a project: the per-unit table only
        means anything within one project's annexure, so there's no
        cross-project equivalent of the comparison case.
        """
        if self.multi_field_labels is not None:
            return False
        if self.unit_query is not None:
            return bool(self.projects)
        if self.field is None:
            return False
        return bool(self.projects) or self.is_comparison


# Generic cost phrases with no cost-category word of their own. When the
# question also names a specific category (land/development/construction)
# elsewhere, matching one of these would silently point at the *total*
# cost line while the question actually asked about a sub-cost — a wrong,
# confident answer, which is worse than no match at all. So these are
# suppressed rather than matched whenever a category word is present; the
# question is then either caught by a more specific phrase or, if none
# fits, correctly falls through to no match/out-of-scope instead of a
# wrong one.
GENERIC_COST_PHRASES = {
    "total cost", "estimated project cost", "project cost incurred",
    "estimated cost", "cost incurred", "actual cost",
}
COST_CATEGORY_WORDS = re.compile(r"\b(land|development|construction)\b", re.IGNORECASE)


PERCENT_WORDS = re.compile(r"%|\b(percent|percentage|proportion)\b", re.IGNORECASE)
COST_SPENT_WORDS = re.compile(r"\b(cost|incurred|spent)\b", re.IGNORECASE)
# A share of something else: a part of the cost, or a share of other money.
OTHER_SHARE_WORDS = re.compile(
    r"\b(land|development|construction|withdr\w*|collect\w*|receiv\w*|deposit\w*|sold|unsold)\b",
    re.IGNORECASE,
)


def match_all_fields(question: str) -> list[FieldMatch]:
    """Every distinct field this question names, not just the first.

    Distinct means a different (path, basis) pair — "land cost" and
    "estimated land cost" both naming costline:subtotal_land/estimated
    count as one match, not two, but "land cost" and "development cost"
    together count as two. Used so a question naming several different
    fields can be recognized as such (see `retrieve()`) instead of
    silently answering only whichever phrase happened to match first.

    Two deliberate exclusions, both found by testing against real
    questions_form3.md wording:
    - A phrase used possessively ("the CA firm's FRN") is a modifier
      naming the real subject, not itself a second thing being asked —
      suppressed so "What is the CA firm's FRN?" resolves to just FRN
      instead of being wrongly flagged as a multi-field question.
    - A generic cost phrase ("estimated cost") is suppressed whenever a
      specific cost category word (land/development/construction) is
      also present — see GENERIC_COST_PHRASES above.
    """
    lowered = question.lower()
    if (PERCENT_WORDS.search(lowered) and COST_SPENT_WORDS.search(lowered)
            and not OTHER_SHARE_WORDS.search(lowered)):
        path = "percent_completion"
        return [FieldMatch(path=path, label=FIELD_LABELS.get(path, path))]
    matches: list[FieldMatch] = []
    seen: set[tuple[str, Optional[str]]] = set()
    for phrase, path in FIELD_SYNONYMS.items():
        if phrase not in lowered:
            continue
        if re.search(re.escape(phrase) + r"'s", lowered):
            continue
        if re.search(r"as of (the )?" + re.escape(phrase), lowered):
            continue  # a time reference ("...as of the reporting date"), not an ask
        if phrase in GENERIC_COST_PHRASES and COST_CATEGORY_WORDS.search(lowered):
            continue
        if path.startswith("costline:"):
            key = path.split(":", 1)[1]
            basis = "incurred" if INCURRED_WORDS.search(lowered) else "estimated"
            dedup_key = (path, basis)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            matches.append(FieldMatch(path=path, label=COST_LINE_LABELS[key], basis=basis))
        else:
            dedup_key = (path, None)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            matches.append(FieldMatch(path=path, label=FIELD_LABELS.get(path, path)))
    return matches


def match_projects(question: str, conn: sqlite3.Connection) -> list[ProjectMatch]:
    lowered = question.lower()
    matches: list[ProjectMatch] = []
    for row in storage.list_projects(conn):
        project_id, project_name = row["project_id"], row["project_name"]
        if project_id and project_id.lower() in lowered:
            matches.append(ProjectMatch(project_id, project_name))
            continue
        if project_name and project_name.lower() in lowered:
            matches.append(ProjectMatch(project_id, project_name))
            continue
        # Loosely: every significant (3+ char) word of the project name
        # appears somewhere in the question — catches "ganga" alone
        # matching "Ganga Asmi" without requiring the full name typed.
        words = [w for w in re.findall(r"[a-z0-9]+", (project_name or "").lower()) if len(w) >= 3]
        if words and all(w in lowered for w in words):
            matches.append(ProjectMatch(project_id, project_name))
    return matches


def is_comparison_question(question: str) -> bool:
    return bool(COMPARISON_WORDS.search(question))


def project_by_id(conn: sqlite3.Connection, project_id: str) -> Optional[ProjectMatch]:
    for row in storage.list_projects(conn):
        if row["project_id"] == project_id:
            return ProjectMatch(row["project_id"], row["project_name"])
    return None


def retrieve(
    question: str, conn: sqlite3.Connection, default_project_id: Optional[str] = None,
) -> RetrievalResult:
    """`default_project_id` is the Studio UI's "current project" selector —
    a convenience default for a bare question like "Who is the promoter?"
    that never names a project at all (most of questions_form3.md is
    written this way, assuming one document is already "the" Form 3 under
    discussion). It's only used as a fallback: a project named directly in
    the question text always takes precedence, and a comparison question
    ignores it entirely (it intentionally spans every project).
    """
    unit_query = match_unit_query(question)
    all_matches = [] if unit_query else match_all_fields(question)
    projects = match_projects(question, conn)
    comparison = False if unit_query else is_comparison_question(question)

    if not projects and not comparison and default_project_id:
        default_project = project_by_id(conn, default_project_id)
        if default_project:
            projects = [default_project]

    if unit_query is not None:
        return RetrievalResult(
            question=question, field=None, projects=projects, unit_query=unit_query,
        )

    if len(all_matches) > 1:
        return RetrievalResult(
            question=question, field=None, projects=projects, is_comparison=comparison,
            multi_field_labels=[m.label for m in all_matches],
        )

    field_match = all_matches[0] if all_matches else None
    return RetrievalResult(question=question, field=field_match, projects=projects,
                           is_comparison=comparison)


@dataclass
class FieldData:
    """One field's value, fetched for one project's latest Form 3 snapshot."""
    project_id: str
    project_name: str
    document_id: str
    run_id: int
    snapshot_date: Optional[str]
    field_name: str
    label: str
    value: Optional[str]
    raw_text: Optional[str]
    status: str
    # None for an annexure row: unlike a `Value`, a `UnitRow` cell carries
    # no per-field confidence, and inventing one here would read as a real
    # score downstream (it's rendered as a percentage in the UI).
    confidence: Optional[float]
    source_page: Optional[int]
    basis: str = "reported"


def fetch_field_for_project(
    conn: sqlite3.Connection, project_id: str, project_name: str, field_match: FieldMatch,
) -> Optional[FieldData]:
    """Fetch one field's value for a project's latest Form 3 snapshot.

    Returns None only when the project has no Form 3 analysis at all
    (e.g. a certificate-only document) — a field that was *looked for
    and not found in the document* still returns a FieldData with
    status="not_found", which is a real, meaningful result for Stage 2's
    reliability check, not the same as "couldn't retrieve anything".
    """
    documents = storage.documents_for_project(conn, project_id)
    for doc in documents:
        run = storage.latest_run(conn, doc["id"])
        if run is None or run["status"] != "succeeded":
            continue
        record = storage.get_form3_analysis(conn, run["id"])
        if record is None:
            continue
        analysis = rebuild_analysis(json.loads(record["analysis_json"]))

        if field_match.path.startswith("costline:"):
            key = field_match.path.split(":", 1)[1]
            line = getattr(analysis, key)
            value = getattr(line, field_match.basis)
            field_name = f"{key}.{field_match.basis}"
        else:
            value = getattr(analysis, field_match.path)
            field_name = field_match.path

        snapshot_date = analysis.certificate_as_on_date.raw_text

        from .schema import FieldCitation  # local import avoids a cycle at module load
        confidence = _confidence(value)
        return FieldData(
            project_id=project_id, project_name=project_name, document_id=doc["id"],
            run_id=run["id"], snapshot_date=snapshot_date, field_name=field_name,
            label=field_match.label, value=value.amount, raw_text=value.raw_text,
            status=value.status, confidence=confidence, source_page=value.page,
        )
    return None


def _confidence(value) -> float:
    from ..form3.api_schema import calibrated_confidence
    return calibrated_confidence(value)


@dataclass
class UnitData:
    """One project's Annexure-A Table C rows, with their provenance."""
    project_id: str
    project_name: str
    document_id: str
    run_id: int
    snapshot_date: Optional[str]
    sold_rows: list
    unsold_rows: list

    def rows_for(self, scope: str) -> list:
        return self.unsold_rows if scope == "unsold" else self.sold_rows


def fetch_units_for_project(
    conn: sqlite3.Connection, project_id: str, project_name: str,
) -> Optional[UnitData]:
    """Fetch a project's per-unit annexure rows from its latest snapshot.

    Returns None when the project has no Form 3 analysis at all. A
    project whose analysis simply has no annexure rows returns a
    `UnitData` with empty lists — "the table wasn't extracted" is a
    different answer from "this project has no Form 3", and Stage 2
    reports them differently.
    """
    documents = storage.documents_for_project(conn, project_id)
    for doc in documents:
        run = storage.latest_run(conn, doc["id"])
        if run is None or run["status"] != "succeeded":
            continue
        record = storage.get_form3_analysis(conn, run["id"])
        if record is None:
            continue
        analysis = rebuild_analysis(json.loads(record["analysis_json"]))
        return UnitData(
            project_id=project_id, project_name=project_name, document_id=doc["id"],
            run_id=run["id"], snapshot_date=analysis.certificate_as_on_date.raw_text,
            sold_rows=list(analysis.sold_rows), unsold_rows=list(analysis.unsold_rows),
        )
    return None
