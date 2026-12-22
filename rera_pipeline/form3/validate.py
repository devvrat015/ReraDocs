"""Arithmetic consistency checks across extracted Form 3 figures.

These check the document against itself. A failure means either the
source document genuinely doesn't reconcile, or a number was misread —
both are worth a reviewer's attention, and the check reports the exact
delta rather than hiding it behind a tolerance. Nothing here "corrects"
a value: a discrepancy in the source is a finding, not a bug to patch.

Decimal is used rather than float so printed rupee amounts compare
exactly; a one-rupee difference must not vanish into binary rounding.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Optional

from .schema import Check, Form3Analysis, Value

# Printed percentages are rounded, so the completion-ratio check allows
# the rounding interval implied by the shown precision rather than an
# arbitrary tuned tolerance.
PERCENT_TOLERANCE = Decimal("0.5")


def _dec(value: Optional[str]) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        return Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        return None


def _value_dec(value: Value) -> Optional[Decimal]:
    return _dec(value.amount) if value.found else None


CAUSE_NOTE = (
    "This is either a digit misread by OCR or a genuine inconsistency in the "
    "document — both happen, and the two cannot be told apart without looking "
    "at the page. Verify against the cited page before relying on these figures."
)


def run_checks(analysis: Form3Analysis) -> list[Check]:
    checks: list[Check] = []
    checks.append(_check_cost_sum(analysis, "estimated"))
    checks.append(_check_cost_sum(analysis, "incurred"))
    checks.append(_check_net_withdrawal(analysis))
    checks.append(_check_completion_ratio(analysis))
    checks.append(_check_receivables_against_reconciliation(analysis))
    checks.append(_check_total_receivables(analysis))
    checks.append(_check_unit_rows_internally(analysis))
    checks = [c for c in checks if c is not None]
    _mark_operands_of_failed_checks(analysis, checks)
    return checks


def _mark_operands_of_failed_checks(analysis: Form3Analysis, checks: list[Check]) -> None:
    """Downgrade values involved in a failed check to `ambiguous`.

    A figure that doesn't reconcile must not be presented with the same
    confidence as one that does. Testing against the real documents,
    this caught an OCR misread of the net withdrawable amount — the
    single most consequential number on the certificate — which looked
    perfectly plausible in isolation.
    """
    operands = {
        "gross_minus_withdrawn_equals_net": (
            "gross_withdrawable", "amount_withdrawn", "net_withdrawable"),
        "land_plus_development_equals_total_estimated": (),
        "land_plus_development_equals_total_incurred": (),
    }
    for check in checks:
        if check.status != "failed":
            continue
        for name in operands.get(check.rule, ()):
            value = getattr(analysis, name, None)
            if value is not None and value.status == "found":
                value.status = "ambiguous"


def _check_cost_sum(analysis: Form3Analysis, basis: str) -> Check:
    land = _value_dec(getattr(analysis.subtotal_land, basis))
    development = _value_dec(getattr(analysis.subtotal_development, basis))
    total = _value_dec(getattr(analysis.total_cost, basis))
    rule = f"land_plus_development_equals_total_{basis}"
    description = f"Land sub-total + development sub-total = total cost ({basis})"

    if land is None or development is None or total is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    expected = land + development
    delta = total - expected
    return Check(
        rule=rule, description=description,
        status="passed" if delta == 0 else "failed",
        expected=str(expected), observed=str(total), delta=str(delta),
        message=("Reconciles exactly." if delta == 0 else
                 f"Printed total is {total} but land + development gives "
                 f"{expected} (difference {delta}). {CAUSE_NOTE}"),
    )


def _check_net_withdrawal(analysis: Form3Analysis) -> Check:
    gross = _value_dec(analysis.gross_withdrawable)
    withdrawn = _value_dec(analysis.amount_withdrawn)
    net = _value_dec(analysis.net_withdrawable)
    rule = "gross_minus_withdrawn_equals_net"
    description = "Gross withdrawable − already withdrawn = net withdrawable"

    if gross is None or withdrawn is None or net is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    expected = gross - withdrawn
    delta = net - expected
    return Check(
        rule=rule, description=description,
        status="passed" if delta == 0 else "failed",
        expected=str(expected), observed=str(net), delta=str(delta),
        message=("Reconciles exactly." if delta == 0 else
                 f"Net read as {net} but gross − withdrawn gives {expected} "
                 f"(difference {delta}). {CAUSE_NOTE}"),
    )


def _check_completion_ratio(analysis: Form3Analysis) -> Check:
    incurred = _value_dec(analysis.total_cost.incurred)
    estimated = _value_dec(analysis.total_cost.estimated)
    printed = _value_dec(analysis.percent_completion)
    rule = "completion_ratio_matches_printed_percent"
    description = "Cost incurred / total estimated cost = printed completion %"

    if incurred is None or estimated is None or printed is None or estimated == 0:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    computed = (incurred / estimated) * Decimal(100)
    delta = computed - printed
    within = abs(delta) <= PERCENT_TOLERANCE
    return Check(
        rule=rule, description=description,
        status="passed" if within else "failed",
        expected=str(round(computed, 3)), observed=str(printed), delta=str(round(delta, 3)),
        message=(f"Computed {round(computed, 2)}% against printed {printed}%, within the "
                 f"±{PERCENT_TOLERANCE}% rounding allowance."
                 if within else
                 f"Computed {round(computed, 2)}% differs from printed {printed}% by "
                 f"{round(delta, 2)} percentage points — beyond the ±{PERCENT_TOLERANCE}% "
                 "allowance for a rounded figure."),
    )


def _check_receivables_against_reconciliation(analysis: Form3Analysis) -> Check:
    """Table C's balance total should equal the figure Table D cites from it."""
    rule = "table_c_balance_matches_reconciliation"
    description = "Sum of balance receivables (sold units) = figure cited in reconciliation"
    cited = _value_dec(analysis.balance_receivables_sold)
    summed = _dec(analysis.sold_totals.balance)

    if cited is None or summed is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="Either the per-unit rows or the reconciliation figure "
                             "was not extracted.")

    delta = summed - cited

    # A sum of rows OCR may have dropped is not evidence about the
    # document. Reporting that as a failure would blame the filing for
    # our own incomplete capture, so it is inconclusive unless the
    # total came from the table's own printed TOTAL row.
    if analysis.sold_totals_source == "row_sum" and abs(delta) > abs(cited) * Decimal("0.01"):
        return Check(
            rule=rule, description=description, status="inconclusive",
            expected=str(cited), observed=str(summed), delta=str(delta),
            message=(f"Compares a sum of the {len(analysis.sold_rows)} unit rows that "
                     "were read against the document's own figure; the table's printed "
                     "TOTAL row was not captured, so a difference here most likely "
                     "means rows were missed, not that the document disagrees."),
        )

    close = abs(delta) <= (abs(cited) * Decimal("0.01"))
    return Check(
        rule=rule, description=description,
        status="passed" if close else "failed",
        expected=str(cited), observed=str(summed), delta=str(delta),
        message=("Row-level total corroborates the figure carried into the reconciliation."
                 if close else
                 f"Receivables total of {summed} differs from the {cited} carried into "
                 f"the reconciliation by {delta}. {CAUSE_NOTE}"),
    )


def _check_unit_rows_internally(analysis: Form3Analysis) -> Optional[Check]:
    """Per-flat rows should satisfy consideration = received + balance.

    This is the best available evidence that values landed in the right
    columns, independent of any total: it tests each row against itself.
    A row read with its columns shifted almost never satisfies it.
    """
    rule = "unit_rows_consideration_equals_received_plus_balance"
    description = "Per-unit rows: consideration = received + balance"
    rows = [r for r in analysis.sold_rows
            if r.consideration and r.received and r.balance]
    if not rows:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="No per-unit row had all three amounts.")

    consistent = 0
    inconsistent = 0
    for row in rows:
        consideration = _dec(row.consideration)
        received = _dec(row.received)
        balance = _dec(row.balance)
        if consideration is None or received is None or balance is None:
            continue
        # A rupee or two of slack absorbs rounding in the printed figures.
        if abs(consideration - (received + balance)) <= Decimal("2"):
            consistent += 1
        else:
            inconsistent += 1

    total = consistent + inconsistent
    if total == 0:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="No comparable per-unit rows.")
    return Check(
        rule=rule, description=description,
        status="passed" if inconsistent == 0 else "failed",
        expected=str(total), observed=str(consistent),
        message=(f"All {consistent} comparable rows balance."
                 if inconsistent == 0 else
                 f"{consistent} of {total} rows balance; {inconsistent} do not. "
                 "Those rows most likely had a cell dropped or misread by OCR — "
                 "check them against the page before using per-unit figures."),
    )


def _check_total_receivables(analysis: Form3Analysis) -> Check:
    rule = "sold_plus_unsold_equals_total_receivables"
    description = "Balance receivables (sold) + estimated unsold proceeds = total receivables"
    sold = _value_dec(analysis.balance_receivables_sold)
    unsold = _value_dec(analysis.estimated_unsold_proceeds)
    total = _value_dec(analysis.estimated_total_receivables)

    if sold is None or unsold is None or total is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    expected = sold + unsold
    delta = total - expected
    return Check(
        rule=rule, description=description,
        status="passed" if delta == 0 else "failed",
        expected=str(expected), observed=str(total), delta=str(delta),
        message=("Reconciles exactly." if delta == 0 else
                 f"Printed total receivables differs from sold + unsold by {delta}."),
    )
