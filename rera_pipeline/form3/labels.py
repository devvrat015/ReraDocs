"""Canonical Form 3 line items and the label phrasings that identify them.

Every pattern here was taken from the OCR text of the two real Form 3
documents (two different CA firms, two different templates), not from
the blank regulation form — so they match what scanners and Tesseract
actually produce, including the wording drift between firms
("Acquisition Cost of Land" vs "Value of the land as ascertained from
the Annual Statement of Rates").

Ordering matters: `SUMMARY_FIELDS` is matched most-specific-first, and a
line already claimed by a more specific field is not reused. That is
what keeps "Net Amount which can be withdrawn" from being swallowed by
the broader "Amount which can be withdrawn from the Designated
Account" — a real mis-extraction found on the Portia certificate, where
the gross figure was being stored as the net one.
"""
from __future__ import annotations

import re


def _any(*phrases: str) -> re.Pattern:
    """Case-insensitive alternation, tolerant of OCR whitespace noise."""
    parts = [re.escape(p).replace(r"\ ", r"\s+") for p in phrases]
    return re.compile("|".join(parts), re.IGNORECASE)


# --- header -------------------------------------------------------------
# OCR renders the apostrophe in "Promoter's" as a curly quote on these
# scans, so any apostrophe-ish character (or none) has to match.
_APOS = r"['‘’´`]?\s*"

HEADER_FIELDS = {
    "promoter": re.compile(rf"Promoter{_APOS}s?\s+Name", re.IGNORECASE),
    "registered_office": _any("Registered Office"),
    "project_name": _any("Project Name", "PROJECT NAME", "Name of the project"),
    "project_address": _any("Project Address"),
}

RERA_NUMBER_RE = re.compile(r"\bP[0-9]{11}\b")
APPLIED_FOR_RE = _any("Applied For")
AS_ON_RE = re.compile(
    r"(?:AS\s+ON|Work\s+done\s+till)\s+([0-9]{1,2}[./\-][0-9]{1,2}[./\-][0-9]{2,4}"
    r"|[0-9]{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+,?\s+[0-9]{4})", re.IGNORECASE
)

# --- header fallbacks: the compliance sentence --------------------------
# When a document has no "Project Name:" / "Promoter's Name:" label (3 of
# the 5 newly added templates don't), the required RERA-compliance
# sentence is still there and names both — checked against the actual
# OCR text of five documents before writing these, not guessed:
#
#   Ganga Asmi:  "...issued for RERA compliance for GANGA ASMI WING 1
#                 having MahaRERA Registration P52100027644 ... being
#                 developed by SHANTI MOHAN DEVELOPERS LLP management..."
#   Godrej:      '...issued for RERA compliance for the "Godrej Meadows"
#                 having MahaRERA Registration Number ... being developed
#                 by Mahalunge Township Developers Private Limited'
#   Montage:     "...issued for RERA compliance ... the project Montage
#                 being developed by M/s Golden Kalash Housing LLP..."
#   Nandha:      "...issued for RERA compliance for the Company AMIT
#                 DEVELOPERS and is based on..." (Nandha's own labeled
#                 RERA-number field is corrupted — see
#                 Form3Analysis.project_name_from_manifest for how that
#                 case is handled instead of guessed from this sentence)
#   Portia:      "...issued for RERA compliance for the Company VILAS
#                 JAVDEKAR LIFESTYLE DEVELOPERS PRIVATE LIMITED..."
#
# "the Company X" and "the project X" are unambiguous — the word in
# between tells you which field X is. A bare name with neither word
# (Ganga Asmi) is only trusted as the project when "having MahaRERA"
# immediately follows, which is what distinguishes it from a promoter
# name at that position.
# Names wrap across a printed line ("M/s Golden Kalash\nHousing LLP") in
# several of these documents; matching is done against text with single
# newlines flattened to spaces (see `_flatten`), so the capture itself
# can include an internal space freely, and only genuine paragraph
# breaks ("\n\n", preserved by flattening) end it.
_NAME_CHARS = r"[A-Za-z0-9][A-Za-z0-9 .,&'/\-]{1,78}?"
# "and is based on" shortened to "and is based": OCR read it as "and is
# based un the tecords" on one document — the trailing word is exactly
# the kind of single-word misread these patterns need to tolerate,
# because the words before it are what reliably marks the name's end.
_NAME_END = r"(?=\s*(?:and is based|as on|having|management of the Company|being developed by|[.\n]))"

DEVELOPED_BY_RE = re.compile(
    rf"being developed by\s+({_NAME_CHARS}){_NAME_END}", re.IGNORECASE)
COMPLIANCE_PROMOTER_RE = re.compile(
    rf"RERA compliance for the Company\s+({_NAME_CHARS}){_NAME_END}", re.IGNORECASE)
COMPLIANCE_PROJECT_QUOTED_RE = re.compile(
    r'RERA compliance for (?:the )?["“]([^"”]{2,70})["”]', re.IGNORECASE)
COMPLIANCE_PROJECT_LABELED_RE = re.compile(
    rf"RERA compliance for the project\s+({_NAME_CHARS}){_NAME_END}", re.IGNORECASE)
COMPLIANCE_PROJECT_BARE_RE = re.compile(
    rf"RERA compliance for(?! the Company| the project)\s+({_NAME_CHARS})\s+having\s+MahaRERA",
    re.IGNORECASE)
# Subject-line variant, for documents with no compliance sentence at all
# (Epic Phase 1: "Certificate of Financial Progress of Work EPIC PHASE 1
# Having MahaRERA Registration Number..." — printed "1" OCR'd as "|",
# hence the "[\s|]+" separator below rather than plain "\s+": the digit
# itself is part of the project name and belongs in the capture, but
# Tesseract's misread of it as a bare pipe would otherwise break the
# match between the name and "Having").
SUBJECT_PROJECT_BARE_RE = re.compile(
    rf"Certificate of Financial Progress of(?: Work)?(?: of)?\s+({_NAME_CHARS})[\s|]+(?:Having|having)\s+MahaRERA",
    re.IGNORECASE)
SUBJECT_PROJECT_QUOTED_RE = re.compile(
    r'Certificate of Financial Progress of\s*["“]([^"”]{2,70})["”]', re.IGNORECASE)

# --- cost table line items ----------------------------------------------
# (key, display label, matching pattern)
LAND_COST_LINES = [
    ("land_value_asr", "Land value as per ASR / acquisition cost of land",
     _any("Value of the land as ascertained", "Value of land as ascertained", "Acquisition Cost of Land",
          "Value of the land")),
    ("premium_development_rights", "Premium for development rights / FSI",
     _any("Premium payable to obtain", "Expenditure of Premium payable",
          "Amount of Premium payable", "Expenditure on Premium")),
    ("tdr_acquisition", "Acquisition cost of TDR",
     _any("Acquisition cost of TDR", "Acquisition of TDR", "cost of TDR")),
    ("state_government_payable", "Amounts payable to State Government / authorities",
     _any("payable to State Government", "paid to State Government",
          "Amounts payable to State", "Amounts paid to State",
          "Competent Authority or any other statutory")),
    ("land_premium_redevelopment", "Land premium for redevelopment (ASR)",
     _any("Land Premium payable as per annual statement",
          "Land Premium paid for redevelopment")),
    ("rehab_clearance_cost", "Rehabilitation: land clearance / encumbrance cost",
     _any("towrads clearance of land", "towards clearance of land",
          "Cost towards clearance")),
    ("rehab_asr_premium", "Rehabilitation: ASR linked premium / fees",
     _any("ASR linked premium")),
]

DEVELOPMENT_COST_LINES = [
    ("construction_engineer", "Construction cost certified by Engineer",
     _any("Estimated Cost of Construction", "Construction cost incurred including site",
          "cost incuured for construction", "cost incurred for construction")),
    ("construction_books", "Construction cost as per books, verified by CA",
     # Not the footnote's "estimated/actual cost of construction".
     re.compile(r"(?<!/)Actual\s+Cost\s+of\s+construction(?!\s+of\s+rehab)|as\s+per\s+the\s+books\s+of\s+accounts\s+as\s+verified"
                r"|Actual\s+cost\s+incurred\s+as\s+per\s+the\s+books",
                re.IGNORECASE)),
    ("construction_permitted", "Permitted construction cost (lower of certified and books)",
     re.compile(r"Permitted\s+Cost\s+of\s+Construction|Expenditure\s+for\s+construction\.?\s*Minimum\s+of",
                re.IGNORECASE)),
    ("additional_items", "Additional items not in estimated cost",
     _any("additional items not included")),
    ("onsite_development", "On-site development expenditure (excl. construction)",
     # "On-site" comes back as "Onssite" often enough to allow for it.
     re.compile(r"On[\s\-]?s{1,2}ite\s+expenditure|Expenditure\s+for\s+development\s+(?:for|of)\s+entire\s+project"
                r"|Estimated\s+Expenditure\s+for\s+development|maintenance\s+costs,?\s+consumables",
                re.IGNORECASE)),
    ("taxes_cess", "Taxes, cess, fees, charges, premiums payable to authorities",
     _any("Payment of Taxes", "Estimated taxes", "Estimated of Taxes", "Expenditure towards taxes",
          "towards taxes ,cess", "taxes ,cess")),
    ("finance_interest", "Interest / principal payable to banks, NBFCs, lenders",
     _any("Interest payable to financial institutions",
          "Principal sum and interest payable",
          "Interest to Financial institutions", "Interst payable to financial institutions",
          "money lenders on construction funding")),
]

SUBTOTAL_LAND = _any("Sub-Total of LAND COST", "Sub- Total of Land Cost",
                     "Sub-Total of Land Cost", "Subtotal of Land Cost",
                     "Sub Total of Land Cost")
SUBTOTAL_DEVELOPMENT = _any("Sub-Total of Development Cost",
                            "Sub-Total of Construction/ Development",
                            "Sub-Total of Construction", "Sub- Total of Development",
                            "Sub Total of Development Cost")
# The bracket after "Project" is optional because OCR drops the closing
# paren ("Total Cost of the Project (Estimated 1,738,252,214"). The
# Estimated/Actual word itself is what distinguishes the two, so it stays
# required.
TOTAL_ESTIMATED = re.compile(
    r"Total\s+Cost\s+of\s+(?:the\s+)?Project\s*\(?\s*Estimated"
    r"|Total\s+Estimated\s+Cost", re.IGNORECASE)
TOTAL_INCURRED = re.compile(
    r"Total\s+Cost\s+of\s+the\s+Project\s*\(?\s*Actual"
    r"|Total\s+Cost\s+Incurred", re.IGNORECASE)

# --- progress / withdrawal summary --------------------------------------
# Most specific first; each match consumes its row.
SUMMARY_FIELDS = [
    ("net_withdrawable", "Net amount withdrawable under this certificate",
     _any("Net Amount which can be withdrawn", "Net Amount which can be withdrwan")),
    ("amount_withdrawn", "Amount already withdrawn to date",
     _any("Less: Amount withdrawn", "Amount withdrawn till date")),
    # Deliberately looser than the "Net Amount ..." pattern above: the
    # label wraps mid-phrase ("Amount Which can be withdrawn from the" /
    # "Designated Account") so requiring the full phrase on one row
    # never matches. Safe because the net row is matched first and
    # claimed, so this cannot swallow it.
    ("gross_withdrawable", "Gross amount withdrawable from designated account",
     _any("Amount Which can be withdrawn", "Amount which can be withdrwan",
          "Amount which can be withdrawn")),
    ("percent_completion", "Proportion of cost incurred / completion",
     _any("Proportion of the Cost incurred", "% completion of Construction",
          "Proportion of Cost incurred")),
]

# --- reconciliation (Table D) -------------------------------------------
RECONCILIATION_FIELDS = [
    ("balance_cost_to_complete", "Estimated balance cost to complete the project",
     _any("Estimated Balance Cost to Complete")),
    ("balance_receivables_sold", "Balance receivables from sold apartments",
     _any("Balance amount of receivables from")),
    ("unsold_area", "Balance unsold area",
     _any("Balance Unsold area")),
    # "sales proceeds" alone: OCR mangles the connecting word ("Estimated
    # amount 07 sales proceeds"), and the phrase is distinctive enough
    # within the reconciliation table on its own.
    ("estimated_unsold_proceeds", "Estimated sales proceeds from unsold apartments",
     re.compile(r"sales\s+proc[a-z]{3,5}\b", re.IGNORECASE)),
    ("estimated_total_receivables", "Estimated receivables of ongoing project",
     _any("Estimated receivables of ongoing project")),
]

# --- bank account (Table E) ----------------------------------------------
BANK_FIELDS = [
    ("bank_deposits", "Deposits into designated account", _any("Deposits")),
    ("bank_withdrawals", "Withdrawals from designated account", _any("Withdrawals")),
    ("bank_closing_balance", "Closing balance", _any("Closing Balance")),
]

# --- CA sign-off ---------------------------------------------------------
FRN_RE = re.compile(r"(?:F\.?\s?R\.?\s?No|\bFRN)\.?\s*[:\-]?\s*([0-9]{5,6}[A-Z]?)", re.IGNORECASE)
MEMBERSHIP_RE = re.compile(r"(?:Membership\s+(?:No|Number)|M\.?\s?(?:No|Number))\.?\s*[:\-]?\s*([0-9]{5,7})", re.IGNORECASE)
UDIN_RE = re.compile(r"UDIN(?:\s*No\.?)?\s*[:\-]?\s*([0-9A-Z]{15,22})", re.IGNORECASE)
CA_FIRM_RE = re.compile(r"chartered\s+account", re.IGNORECASE)
DATE_RE = re.compile(r"\b([0-9]{1,2}[./\-][0-9]{1,2}[./\-][0-9]{2,4})\b")
PLACE_RE = re.compile(r"Place\s*[:\-]+\s*\.?\s*([A-Za-z]{3,20})", re.IGNORECASE)

# --- section anchors ------------------------------------------------------
SECTION_ANCHORS = [
    ("cost_estimated", "Estimated cost of the project (Table A)",
     _any("Table A", "Estimated Cost of the Project")),
    ("cost_incurred", "Actual cost incurred (Table B)",
     _any("Table B", "Actual Cost Incurred on the Project")),
    # "Sold Inventory" needs a word boundary: without it, it matches
    # inside "Unsold Inventory Valuation" and swallows the unsold
    # section into the sold one.
    ("receivables_sold", "Receivables from sold inventory (Table C / Annexure A)",
     re.compile(r"Table\s+C|Statement\s+(?:of|for)\s+[Cc]alculation\s+of\s+Receivables"
                r"|(?<!Un)\bSold\s+Inventory\b", re.IGNORECASE)),
    ("unsold_valuation", "Unsold inventory valuation",
     _any("Unsold Inventory Valuation")),
    ("reconciliation", "Balance cost vs receivables (Table D)",
     _any("Table D", "Comparison between Balance Cost",
          "ADDITIONAL INFORMATION FOR ONGOING PROJECT",
          "(ADDITIONAL INFORMATION", "Estimated Balance Cost to Complete")),
    ("bank_account", "Designated bank account details (Table E)",
     _any("Table E", "Designated Bank Account")),
    ("means_of_finance", "Means of finance (Table F)",
     _any("Table F", "Means of Finance")),
    ("ca_comments", "CA comments / observations (Table G)",
     _any("Table G", "Comments/Observations", "Comments / Observations")),
]

READY_RECKONER_RE = _any("Ready Recknor Rate", "Ready Reckoner Rate")
DEPOSIT_RULE_RE = re.compile(r"(70|100)\s*%")

# Section-boundary headings, matched positionally (page + y) so a table
# that starts half-way down a page splits correctly.
TABLE_B_HEADING = _any("Table B", "Actual Cost Incurred on the Project")
TABLE_C_HEADING = re.compile(
    r"Table\s+C|Annexure\s*-?\s*A\b"
    r"|Statement\s+(?:of|for)\s+[Cc]alculation\s+of\s+Receivables", re.IGNORECASE)
# Either the full title anywhere, or "Unsold Inventory" alone on its line.
READY_RECKONER_SECTION = re.compile(
    r"Unsold\s+Inventory\s+Valuation|^\W*Unsold\s+(?:Inventory|Units?)\W*$", re.IGNORECASE)
TABLE_D_HEADING = _any("Table D", "Comparison between Balance Cost",
                       "ADDITIONAL INFORMATION FOR ONGOING PROJECT",
                       "Estimated Balance Cost to Complete")

# Lines that merely name the certificate rather than the firm — these
# must not be mistaken for the CA firm's name.
NOT_A_FIRM_RE = re.compile(
    r"CERTIFICATE|FORM\s*-?\s*3|REGULATION|WITHDRAWAL\s+OF\s+MONEY", re.IGNORECASE)
