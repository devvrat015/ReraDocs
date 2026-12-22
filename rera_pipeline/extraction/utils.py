"""Shared regex patterns and label/value search helpers.

Every pattern here was checked against real OCR output from the six
development PDFs (see evaluation/sample_ocr/ captured during pipeline
development) rather than guessed blind. They are still heuristics: OCR
noise (comma/period confusion, "/" read as "I" or "l", stray "%" for an
ordinal suffix) is explicitly tolerated where it was actually observed.
"""
from __future__ import annotations

import re
from typing import Optional

# Every numeric pattern below is ASCII-only on purpose. Python's "[0-9]"
# matches Unicode decimal digits, so on the Marathi pages it happily
# matched Devanagari numerals — the statute reference "कलम ४४/४५/५८"
# was being extracted as a date. Numbers that matter in these documents
# (dates, amounts, registration IDs) are always printed in ASCII.

# RERA project IDs look like P52100000301 (P + 11 digits).
RERA_ID_RE = re.compile(r"\bP[0-9]{11}\b")

# Indian-grouped currency amounts, e.g. "45,80,76,746/-", "82,204,010",
# "99,45,11,313/-". Require at least one comma group so page numbers and
# small counts are not mistaken for money.
MONEY_RE = re.compile(r"(?<![0-9])[0-9]{1,3}(?:,[0-9]{2,3}){1,5}(?:\.[0-9]+)?\s*/?-?")

PERCENT_RE = re.compile(r"\b[0-9]{1,3}(?:\.[0-9]+)?\s*%")

DATE_NUMERIC_RE = re.compile(r"\b([0-9]{1,2})[\/\-\.]([0-9]{1,2})[\/\-\.]([0-9]{2,4})\b")

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
# The "%" alternative covers an observed OCR artifact: "12% July 2023" for
# "12th July 2023" (the ordinal suffix was misread as a percent sign).
DATE_MONTHNAME_RE = re.compile(
    rf"\b([0-9]{{1,2}})\s*(?:st|nd|rd|th|%)?\s+({_MONTHS})\.?\s+([0-9]{{4}})\b",
    re.IGNORECASE,
)

# Certificate reference codes such as "CC/0129/23", observed OCR'd as
# "CCI0129/23" (the "/" misread as "I"). Tolerate common OCR separator
# confusions (I, l, |) alongside the real "/" and "-".
CERT_REF_RE = re.compile(
    r"\b(OC|CC|BU)[\/\-Il|]{1,2}([0-9]{3,6})[\/\-]([0-9]{2,4})\b", re.IGNORECASE
)

FRN_RE = re.compile(r"\bF\.?\s?R\.?\s?No\.?\s*[:\-]?\s*([0-9A-Z]{4,8})\b", re.IGNORECASE)
MEMBERSHIP_NO_RE = re.compile(r"\bM\.?\s?No\.?\s*[:\-]?\s*([0-9]{4,8})\b", re.IGNORECASE)


def find_value_near_label(
    lines: list[str],
    label_patterns: list[re.Pattern],
    value_pattern: re.Pattern,
    window: int = 2,
) -> Optional[tuple[str, int, str]]:
    """Search `lines` for a label, then a value pattern near it.

    Tries the same line and the following `window` lines first (the
    common case), then falls back to the preceding `window` lines: D2's
    Form 3 layout prints the Estimated/Incurred amounts on the line
    *before* their "Sub-Total of ..." label, confirmed in sampled OCR
    output, so a forward-only search silently misses real values there.

    Returns (raw_value, line_index, evidence_snippet) for the first match,
    or None. `line_index` is 0-based within `lines`.
    """
    for i, line in enumerate(lines):
        for label in label_patterns:
            m = label.search(line)
            if not m:
                continue
            same_line_tail = line[m.end():]
            vm = value_pattern.search(same_line_tail)
            if vm:
                return vm.group(0).strip(), i, line.strip()[:200]
            for j in range(i + 1, min(i + 1 + window, len(lines))):
                vm = value_pattern.search(lines[j])
                if vm:
                    snippet = " | ".join(l.strip() for l in lines[i : j + 1])
                    return vm.group(0).strip(), j, snippet[:200]
            for j in range(i - 1, max(i - 1 - window, -1), -1):
                vm = value_pattern.search(lines[j])
                if vm:
                    snippet = " | ".join(l.strip() for l in lines[j : i + 1])
                    return vm.group(0).strip(), j, snippet[:200]
    return None


def label_patterns(*phrases: str) -> list[re.Pattern]:
    return [re.compile(re.escape(p), re.IGNORECASE) for p in phrases]


def normalize_money(raw: str) -> Optional[str]:
    """Strip grouping/trailing "/-" to a plain decimal string, Indian digits only."""
    cleaned = raw.strip().rstrip("/-").replace(",", "")
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", cleaned):
        return None
    return cleaned


def snippet_around(lines: list[str], index: int, before: int = 0, after: int = 1) -> str:
    lo = max(0, index - before)
    hi = min(len(lines), index + after + 1)
    return " | ".join(l.strip() for l in lines[lo:hi])[:200]
