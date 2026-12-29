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

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Optional

from .cost_tables import DEVELOPMENT_KEYS, LAND_KEYS
from .schema import Check, Form3Analysis, UnitRow, Value
from .unit_tables import near_common_area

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
    checks.append(_check_bank_balance(analysis))
    checks.append(_check_unit_rows_internally(analysis))
    for basis in ("estimated", "incurred"):
        checks.append(_check_cost_items(analysis, basis, "land"))
        checks.append(_check_cost_items(analysis, basis, "development"))
    checks += _check_flat_list(analysis, sold=True)
    checks += _check_flat_list(analysis, sold=False)
    _mark_rows(analysis.sold_rows, sold=True)
    _mark_rows(analysis.unsold_rows, sold=False)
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
        # Up to two rupees is rounding: the sub-totals and the total are each
        # rounded on their own.
        status="passed" if abs(delta) <= 2 else "failed",
        expected=str(expected), observed=str(total_dec), delta=str(delta),
        message=("Reconciles exactly." if delta == 0 else
                 "Reconciles, allowing for rounding." if abs(delta) <= 2 else message),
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
        status="passed" if abs(delta) <= 1 else "failed",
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
        # The document's figure is not in doubt here, so it is not flagged.
        return Check(
            rule=rule, description=description, status="failed",
            expected=str(cited), observed=str(summed), delta=str(delta),
            message=(f"The {len(analysis.sold_rows)} sold rows read do not add up to the "
                     "document's own balance figure: rows were missed or misread. Use "
                     "the document's figure, not the list."),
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
        status="passed" if abs(delta) <= 1 else "failed",
        expected=str(expected), observed=str(total_dec), delta=str(delta),
        message="Reconciles exactly." if delta == 0 else message,
    )
    return _flag_if_failed(check, message, sold, unsold, total)


def _check_bank_balance(analysis: Form3Analysis) -> Optional[Check]:
    if len(analysis.bank_accounts) != 1:
        return None
    values = analysis.bank_deposits, analysis.bank_withdrawals, analysis.bank_closing_balance
    deposits, withdrawals, closing = map(_value_dec, values)
    if None in (deposits, withdrawals, closing):
        return None
    expected = (_dec(analysis.bank_accounts[0].get("opening")) or Decimal(0)) + deposits - withdrawals
    delta = closing - expected
    message = (f"The closing balance reads {closing}, but opening + deposits - withdrawals gives {expected} "
               f"(difference {delta}). {CAUSE_NOTE}")
    ok = abs(delta) <= 2
    check = Check(rule="bank_account_adds_up", status="passed" if ok else "failed",
                  description="Bank account: opening + deposits - withdrawals = closing balance",
                  expected=str(expected), observed=str(closing), delta=str(delta),
                  message="Adds up." if ok else message)
    return _flag_if_failed(check, message, *values)


def _check_cost_items(analysis: Form3Analysis, basis: str, group: str) -> Check:
    """The items of a cost table should add up to the sub-total under them."""
    rule = f"{group}_items_equal_subtotal_{basis}"
    description = f"Items of {group} cost add up to their sub-total ({basis})"
    # An earlier check may have marked a figure doubtful; it still has to add up here.
    _value_dec = lambda value: _dec(value.amount)
    lines = {line.key: getattr(line, basis) for line in analysis.cost_lines}
    subtotal = getattr(getattr(analysis, f"subtotal_{group}"), basis)
    keys = list(LAND_KEYS if group == "land" else DEVELOPMENT_KEYS)
    if group == "development":
        # Incurred tables list construction up to three ways; one of them counts.
        read = [k for k in ("construction_engineer", "construction_books")
                if k in lines and _value_dec(lines[k]) is not None]
        chosen = ["construction_engineer"]
        if basis == "incurred" and read:
            permitted = lines.get("construction_permitted")
            chosen = (["construction_permitted"] if permitted and _value_dec(permitted) is not None
                      else [min(read, key=lambda k: _value_dec(lines[k]))])
        keys = chosen + [k for k in keys if not k.startswith("construction")]
    values = [lines[k] for k in keys if k in lines and _value_dec(lines[k]) is not None]
    printed = _value_dec(subtotal)
    if printed is None or not values:
        return Check(rule=rule, description=description, status="inconclusive",
                     message="The sub-total or its items were not read.")
    summed = sum(_value_dec(v) for v in values)
    delta = printed - summed
    message = (f"The items read add up to {summed} but the sub-total reads {printed}: "
               "an item or the sub-total was missed or misread.")
    check = Check(
        rule=rule, description=description, status="passed" if abs(delta) <= 2 else "failed",
        expected=str(summed), observed=str(printed), delta=str(delta),
        message="Adds up." if abs(delta) <= 2 else message,
    )
    return _flag_if_failed(check, message, subtotal, *values)


def _check_flat_list(analysis: Form3Analysis, sold: bool) -> list[Check]:
    """Is the flat list complete and right? Compare it with what the document
    states itself: the table's TOTAL row, or else the reconciliation table."""
    name = "sold" if sold else "unsold"
    rows = analysis.sold_rows if sold else analysis.unsold_rows
    cited = _value_dec(analysis.balance_receivables_sold if sold else analysis.estimated_unsold_proceeds)
    printed = analysis.sold_totals if sold else analysis.unsold_totals
    if sold and analysis.sold_totals_source != "printed":
        printed = UnitRow(granularity="aggregate")

    if not rows:
        if cited or _dec(printed.carpet_area):
            return [Check(rule=f"{name}_list_read", status="failed",
                          description=f"The {name} flat list was read",
                          message=f"The document reports {name} flats but none were read from the list.")]
        return []

    fields = ((("carpet_area", "carpet area"), ("consideration", "sale price"),
               ("received", "amount received"), ("balance", "balance")) if sold else
              (("carpet_area", "carpet area"), ("ready_reckoner_valuation", "value")))
    checks, compared = [], 0
    for field, label in fields:
        expected = _dec(getattr(printed, field))
        if expected is None and field in ("balance", "ready_reckoner_valuation"):
            expected = cited
        if expected is None:
            continue
        compared += 1
        summed = sum((_dec(getattr(row, field)) or Decimal(0) for row in rows), Decimal(0))
        # Each printed row is itself rounded, so allow a unit of rounding per row.
        slack = Decimal("0.005" if field == "carpet_area" else "1") * len(rows) + Decimal("0.01")
        delta = summed - expected
        checks.append(Check(
            rule=f"{name}_rows_{field}_total",
            description=f"{name.capitalize()} flats: {label} adds up to the document's total",
            status="passed" if abs(delta) <= slack else "failed",
            expected=str(expected), observed=str(summed), delta=str(delta),
            message=("Adds up." if abs(delta) <= slack else
                     f"The rows read do not add up to the document's own {label} total."),
        ))
    if not compared:
        checks.append(Check(
            rule=f"{name}_rows_total", status="inconclusive",
            description=f"{name.capitalize()} flats add up to the document's total",
            message="No total was read from the document, so this list is not verified."))

    unnamed = sum(not row.unit_number for row in rows)
    if len(rows) > 10 and unnamed > 0.1 * len(rows):
        checks.append(Check(
            rule=f"{name}_flat_numbers", status="failed",
            description=f"{name.capitalize()} flats carry their flat numbers",
            expected=str(len(rows)), observed=str(len(rows) - unnamed),
            message=f"{unnamed} of {len(rows)} rows have no flat number."))
    return checks


def _shape_of(unit: str) -> str:
    return re.sub(r"[A-Z]+", "A", re.sub(r"[0-9]+", "9", unit.upper().replace(" ", "")))


def _mark_rows(rows: list[UnitRow], sold: bool) -> None:
    """Note on each doubtful row what is wrong with it."""
    shapes = Counter(_shape_of(r.unit_number) for r in rows if r.unit_number)
    rare = max(2, 0.05 * sum(shapes.values()))
    seen = Counter(r.unit_number for r in rows if r.unit_number)
    # A page whose table has no area column is not missing areas.
    pages = Counter(r.page for r in rows)
    with_area = Counter(r.page for r in rows if r.carpet_area)
    odd_areas = near_common_area([r.carpet_area for r in rows])
    main = "consideration" if sold else "ready_reckoner_valuation"
    worth = sorted(float(getattr(r, main)) for r in rows if getattr(r, main))
    typical = worth[len(worth) // 2] if len(worth) >= 10 else None
    for row in rows:
        if row.granularity != "unit":
            continue
        reasons = ["the OCR readings disagree on a figure"] if row.raw_cells[-1:] == ["?"] else []
        if row.unit_number and len(rows) > 10:
            if shapes[_shape_of(row.unit_number)] < rare:
                reasons.append("flat number looks different from the others")
            elif seen[row.unit_number] > 1 and not row.wing:
                reasons.append("flat number appears twice")
        if not row.carpet_area and with_area[row.page] >= 0.5 * pages[row.page]:
            reasons.append("no area")
        if row.carpet_area in odd_areas:
            reasons.append("area is one digit off a common one")
        if sold:
            price, received, balance = (_dec(v) for v in (row.consideration, row.received, row.balance))
            if price is None:
                reasons.append("no sale price")
            elif abs(price - (received or 0) - (balance or 0)) > 2:
                reasons.append("price is not received plus balance")
        elif row.ready_reckoner_valuation is None:
            reasons.append("no value")
        value = getattr(row, main)
        if typical and value and not typical / 4 <= float(value) <= 4 * typical:
            reasons.append("amount is far from the others")
        row.check = "; ".join(reasons) or None
