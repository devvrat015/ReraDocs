"""Arithmetic consistency checks across extracted Form 3 figures.

These check the document against itself. A failure means either the
source document genuinely doesn't reconcile, or a number was misread —
both are worth a reviewer's attention, and the check reports the exact
delta rather than hiding it behind a tolerance. Nothing here "corrects"
a value: a discrepancy in the source is a finding, not a bug to patch.

Decimal is used rather than float so printed rupee amounts compare
exactly; a one-rupee difference must not vanish into binary rounding.

Each check function flags its own operand `Value` objects directly
(via `Value.flag`) rather than returning a rule name that a separate
step maps back to field names — a prior version used such a mapping and
it silently covered none of the cost-sum checks' operands, because
building the map by hand is easy to leave incomplete. Holding the actual
references removes that whole class of mistake.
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
    return [c for c in checks if c is not None]


def _flag_if_failed(check: Check, message: str, *values: Value) -> Check:
    """Flag every operand with `message` when `check` failed."""
    if check.status == "failed":
        for value in values:
            value.flag(message)
    return check


def _check_cost_sum(analysis: Form3Analysis, basis: str) -> Check:
    land = getattr(analysis.subtotal_land, basis)
    development = getattr(analysis.subtotal_development, basis)
    total = getattr(analysis.total_cost, basis)
    land_dec, development_dec, total_dec = _value_dec(land), _value_dec(development), _value_dec(total)
    rule = f"land_plus_development_equals_total_{basis}"
    description = f"Land sub-total + development sub-total = total cost ({basis})"

    if land_dec is None or development_dec is None or total_dec is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    expected = land_dec + development_dec
    delta = total_dec - expected
    message = (f"Printed total is {total_dec} but land + development gives "
               f"{expected} (difference {delta}). {CAUSE_NOTE}")
    check = Check(
        rule=rule, description=description,
        # Under a rupee is paise rounding: forms print whole-rupee sub-totals
        # under a total that carries paise.
        status="passed" if abs(delta) < 1 else "failed",
        expected=str(expected), observed=str(total_dec), delta=str(delta),
        message=("Reconciles exactly." if delta == 0 else
                 "Reconciles to the rupee." if abs(delta) < 1 else message),
    )
    return _flag_if_failed(check, message, land, development, total)


def _check_net_withdrawal(analysis: Form3Analysis) -> Check:
    gross, withdrawn, net = (analysis.gross_withdrawable, analysis.amount_withdrawn,
                             analysis.net_withdrawable)
    gross_dec, withdrawn_dec, net_dec = _value_dec(gross), _value_dec(withdrawn), _value_dec(net)
    rule = "gross_minus_withdrawn_equals_net"
    description = "Gross withdrawable − already withdrawn = net withdrawable"

    if gross_dec is None or withdrawn_dec is None or net_dec is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    expected = gross_dec - withdrawn_dec
    delta = net_dec - expected
    message = (f"Net read as {net_dec} but gross − withdrawn gives {expected} "
               f"(difference {delta}). {CAUSE_NOTE}")
    check = Check(
        rule=rule, description=description,
        status="passed" if delta == 0 else "failed",
        expected=str(expected), observed=str(net_dec), delta=str(delta),
        message="Reconciles exactly." if delta == 0 else message,
    )
    return _flag_if_failed(check, message, gross, withdrawn, net)


def _check_completion_ratio(analysis: Form3Analysis) -> Check:
    incurred, estimated, printed = (analysis.total_cost.incurred, analysis.total_cost.estimated,
                                    analysis.percent_completion)
    incurred_dec, estimated_dec, printed_dec = _value_dec(incurred), _value_dec(estimated), _value_dec(printed)
    rule = "completion_ratio_matches_printed_percent"
    description = "Cost incurred / total estimated cost = printed completion %"

    if incurred_dec is None or estimated_dec is None or printed_dec is None or estimated_dec == 0:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    computed = (incurred_dec / estimated_dec) * Decimal(100)
    delta = computed - printed_dec
    within = abs(delta) <= PERCENT_TOLERANCE
    message = (f"Computed {round(computed, 2)}% differs from printed {printed_dec}% by "
               f"{round(delta, 2)} percentage points — beyond the ±{PERCENT_TOLERANCE}% "
               "allowance for a rounded figure.")
    check = Check(
        rule=rule, description=description,
        status="passed" if within else "failed",
        expected=str(round(computed, 3)), observed=str(printed_dec), delta=str(round(delta, 3)),
        message=(f"Computed {round(computed, 2)}% against printed {printed_dec}%, within the "
                 f"±{PERCENT_TOLERANCE}% rounding allowance." if within else message),
    )
    return _flag_if_failed(check, message, incurred, estimated, printed)


def _check_receivables_against_reconciliation(analysis: Form3Analysis) -> Check:
    """Table C's balance total should equal the figure Table D cites from it."""
    rule = "table_c_balance_matches_reconciliation"
    description = "Sum of balance receivables (sold units) = figure cited in reconciliation"
    cited_value = analysis.balance_receivables_sold
    cited = _value_dec(cited_value)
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
    message = (f"Receivables total of {summed} differs from the {cited} carried into "
               f"the reconciliation by {delta}. {CAUSE_NOTE}")
    check = Check(
        rule=rule, description=description,
        status="passed" if close else "failed",
        expected=str(cited), observed=str(summed), delta=str(delta),
        message=("Row-level total corroborates the figure carried into the reconciliation."
                 if close else message),
    )
    return _flag_if_failed(check, message, cited_value)


def _check_unit_rows_internally(analysis: Form3Analysis) -> Optional[Check]:
    """Per-flat rows should satisfy consideration = received + balance.

    This is the best available evidence that values landed in the right
    columns, independent of any total: it tests each row against itself.
    A row read with its columns shifted almost never satisfies it.

    Unlike the other checks, this one can't flag a single `Value` field
    on the analysis — the suspect figures live inside individual
    `UnitRow`s, which don't carry per-field Value/validation_errors
    objects. The failure is instead surfaced at the check level (message
    names how many rows failed) and via `UnitRow` data itself being
    available for inspection; adding per-row Value wrapping is future
    work, not done here to avoid a much larger schema change beyond
    what this pass asked for.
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
    sold, unsold, total = (analysis.balance_receivables_sold, analysis.estimated_unsold_proceeds,
                          analysis.estimated_total_receivables)
    sold_dec, unsold_dec, total_dec = _value_dec(sold), _value_dec(unsold), _value_dec(total)

    if sold_dec is None or unsold_dec is None or total_dec is None:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="One or more operands were not extracted.")
    expected = sold_dec + unsold_dec
    delta = total_dec - expected
    message = f"Printed total receivables differs from sold + unsold by {delta}."
    check = Check(
        rule=rule, description=description,
        status="passed" if delta == 0 else "failed",
        expected=str(expected), observed=str(total_dec), delta=str(delta),
        message="Reconciles exactly." if delta == 0 else message,
    )
    return _flag_if_failed(check, message, sold, unsold, total)
