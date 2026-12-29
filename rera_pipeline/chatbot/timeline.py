"""One project's Form 3s side by side, in the order of the dates they cover.

Each form is a snapshot. The changes shown are worked out here from the saved
figures, never read or written by an LLM.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Optional

from .. import storage
from ..form3.api_schema import rebuild_analysis
from ..form3.schema import Form3Analysis
from .document_answer import Fact, Facts, _show, collect

_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d-%m-%y", "%d-%b-%Y", "%d-%B-%Y", "%B-%d-%Y", "%b-%d-%Y")


def parse_date(text: Optional[str]) -> Optional[date]:
    """An Indian-style printed date, day first. None if it is not a plausible one."""
    plain = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", str(text or ""), flags=re.I)
    plain = re.sub(r"[\s./,\-]+", "-", plain).strip("-")
    for form in _DATE_FORMATS:
        try:
            found = datetime.strptime(plain, form).date()
        except ValueError:
            continue
        return found if 2016 <= found.year <= date.today().year + 1 else None
    return None


@dataclass
class Metric:
    key: str
    label: str
    short: str
    grows: bool = False     # counted from the start of the project, so it should not fall


METRICS = [
    Metric("completion", "Completion", "Completion", True),
    Metric("estimated", "Estimated total cost", "Estimated cost"),
    Metric("incurred", "Cost incurred till date", "Cost incurred", True),
    Metric("balance_cost", "Balance cost to complete", "Balance cost"),
    Metric("sold", "Flats sold", "Flats sold"),
    Metric("unsold", "Flats unsold", "Flats unsold"),
    Metric("sale_value", "Value of the flats sold", "Sale value"),
    Metric("received", "Received from buyers", "Received"),
    Metric("due", "Still due from buyers", "Still due"),
    Metric("unsold_value", "Value of the unsold flats", "Unsold value"),
    Metric("withdrawable", "Can be withdrawn from the RERA account", "Can be withdrawn"),
    Metric("withdrawn", "Withdrawn from the RERA account", "Withdrawn", True),
    Metric("deposits", "Deposited in the RERA account", "Deposited", True),
    Metric("closing", "RERA account closing balance", "Closing balance"),
]


@dataclass
class Snapshot:
    number: int
    document_id: str
    filename: str
    analysis: Form3Analysis
    facts: Facts
    as_on: Optional[date]
    signed: Optional[date]
    date_is_signing: bool = False
    same_date: int = 1                  # forms filed for this date
    metrics: dict[str, Fact] = field(default_factory=dict)
    changes: dict[str, Fact] = field(default_factory=dict)

    @property
    def when(self) -> str:
        if not self.as_on:
            return "date not read"
        shown = f"{self.as_on.day} {self.as_on:%b %Y}"
        if self.date_is_signing:
            shown += " (signing date)"
        if self.same_date > 1:
            shown += f" (signed {self.signed.day} {self.signed:%b %Y}, form {self.number})" if self.signed \
                else f" (form {self.number})"
        return shown


@dataclass
class Timeline:
    project_id: str
    project_name: str
    snapshots: list[Snapshot]
    unread: list[dict]                  # forms on file without an analysis


def _count(analysis: Form3Analysis, which: str) -> Optional[Fact]:
    rows, others = ((analysis.sold_rows, analysis.unsold_rows) if which == "sold"
                    else (analysis.unsold_rows, analysis.sold_rows))
    if not rows and not others:
        return None                     # no list was read at all, which is not "none sold"
    if any(row.granularity != "unit" for row in rows):
        return None
    problems = [w for w in analysis.warnings if "lists flats but" in w]
    return Fact(which, f"Number of {which} flats listed", str(len(rows)), Decimal(len(rows)),
                min((r.page for r in rows if r.page), default=None), calculated=True, kind="count",
                doubt="; ".join(problems) or None)


def _metrics(analysis: Form3Analysis, facts: Facts) -> dict[str, Fact]:
    by_label = {fact.label: fact for fact in facts.facts.values()}

    def first(*labels: str) -> Optional[Fact]:
        return next((f for label in labels if (f := by_label.get(label)) and f.number is not None), None)

    def total(which: str, column: str) -> Optional[Fact]:
        return first(f"Total {column} of all {which} flats, as printed under the list",
                     f"Total {column} of the {which} flats, added up from the list by us")

    cost = analysis.total_cost.label
    found = {
        "completion": first("% Completion"),
        "estimated": first(f"{cost}: estimated (Table A)"),
        "incurred": first(f"{cost}: incurred till date (Table B)"),
        "balance_cost": first("Estimated Balance Cost to Complete"),
        "sold": _count(analysis, "sold"),
        "unsold": _count(analysis, "unsold"),
        "sale_value": total("sold", "sale price"),
        "received": total("sold", "amount received"),
        "due": total("sold", "balance receivable") or first("Balance Receivables (Sold Units)"),
        "unsold_value": total("unsold", "ready reckoner value") or first("Estimated Unsold Sales Proceeds"),
        "withdrawable": first("Net Withdrawable Amount"),
        "withdrawn": first("Amount Already Withdrawn"),
        "deposits": first("Designated Account Deposits"),
        "closing": first("Designated Account Closing Balance"),
    }
    return {key: fact for key, fact in found.items() if fact is not None}


def _change(metric: Metric, new: Fact, old: Fact, since: Snapshot) -> Fact:
    difference = new.number - old.number
    kind = new.kind
    size = _show(abs(difference), kind)
    if kind == "percent":
        size = size.rstrip("%") + " points"
    doubts = []
    if metric.grows and difference < 0:
        doubts.append(f"it went down since {since.when}, which is unusual for a running total: check that the PDF says so")
    doubts += [f"{when}: {fact.doubt}" for when, fact in (("this form", new), (since.when, old)) if fact.doubt]
    return Fact(f"change_{metric.key}", f"Change in {metric.label[0].lower() + metric.label[1:]} since {since.when}",
                ("+" if difference > 0 else "-" if difference < 0 else "") + size, difference, new.page,
                doubt="; ".join(doubts) or None, calculated=True, kind=kind)


def latest_analysis(conn: sqlite3.Connection, document_id: str) -> Optional[dict]:
    """From the newest run that has one: a later failed run does not hide it."""
    for run in storage.runs_for_document(conn, document_id):
        record = storage.get_form3_analysis(conn, run["id"]) if run["status"] == "succeeded" else None
        if record:
            return json.loads(record["analysis_json"])
    return None


def build(conn: sqlite3.Connection, project_id: str) -> Optional[Timeline]:
    documents = storage.documents_for_project(conn, project_id)
    if not documents:
        return None
    snapshots, unread = [], []
    for document in documents:
        stored = latest_analysis(conn, document["id"])
        if stored is None:
            if document["manifest_type_hint"] in ("form_3", "form_3_ca_certificate"):
                unread.append({"document_id": document["id"], "filename": document["filename"]})
            continue
        analysis = rebuild_analysis(stored)
        as_on = parse_date(analysis.certificate_as_on_date.amount or analysis.certificate_as_on_date.raw_text)
        signed = parse_date(analysis.certificate_date.amount or analysis.certificate_date.raw_text)
        facts = collect(analysis)
        snapshots.append(Snapshot(0, document["id"], document["filename"], analysis, facts, as_on or signed, signed,
                                  date_is_signing=as_on is None and signed is not None,
                                  metrics=_metrics(analysis, facts)))
    snapshots.sort(key=lambda s: (s.as_on or date.max, s.signed or date.max, s.filename))
    for number, snapshot in enumerate(snapshots, 1):
        snapshot.number = number
        snapshot.same_date = sum(s.as_on == snapshot.as_on for s in snapshots) if snapshot.as_on else 1
        # Compared with the form for the date before, not with a second form for the same date.
        earlier = [s for s in snapshots[:number - 1] if s.as_on and snapshot.as_on and s.as_on < snapshot.as_on]
        if earlier:
            snapshot.changes = {
                m.key: _change(m, snapshot.metrics[m.key], earlier[-1].metrics[m.key], earlier[-1])
                for m in METRICS if m.key in snapshot.metrics and m.key in earlier[-1].metrics
                and snapshot.metrics[m.key].kind == earlier[-1].metrics[m.key].kind}
    unread.sort(key=lambda d: d["filename"])
    return Timeline(project_id, documents[0]["project_name"] or project_id, snapshots, unread)


def serialize(timeline: Timeline) -> dict:
    def fact(f: Optional[Fact]) -> Optional[dict]:
        return f and {"value": str(f.number), "shown": f.shown, "kind": f.kind, "page": f.page,
                      "doubt": f.doubt, "calculated": f.calculated}
    return {
        "project_id": timeline.project_id, "project_name": timeline.project_name,
        "metrics": [{"key": m.key, "label": m.label, "short": m.short, "grows": m.grows} for m in METRICS],
        "snapshots": [{
            "number": s.number, "document_id": s.document_id, "filename": s.filename,
            "as_on": s.as_on and s.as_on.isoformat(), "when": s.when,
            "date_is_signing": s.date_is_signing, "same_date": s.same_date,
            "signed": s.signed and s.signed.isoformat(), "unclear_pages": s.analysis.unclear_pages,
            "metrics": {m.key: fact(s.metrics.get(m.key)) for m in METRICS},
            "changes": {m.key: fact(s.changes.get(m.key)) for m in METRICS},
        } for s in timeline.snapshots],
        "unread": timeline.unread,
    }
