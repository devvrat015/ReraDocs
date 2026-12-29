"""Score Form 3 extraction against hand-checked answer keys.

    python evaluation/score.py                 # every document with a key
    python evaluation/score.py portia epic     # only these
    python evaluation/score.py --show portia   # also list every mistake

Answer keys live in data/answer_keys/ and the documents stay outside the
repository: both hold real project data, so neither is committed. Say where
the PDFs are with RERA_DATASET, or in data/dataset_path.txt (default:
data/documents). OCR results are cached and redone whenever
rera_pipeline/ocr.py changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rera_pipeline import ocr, pdf_probe, pipeline  # noqa: E402
from rera_pipeline.form3 import analyse_form3  # noqa: E402
from rera_pipeline.form3.analyser import Page  # noqa: E402

KEYS = ROOT / "data" / "answer_keys"
CACHE = ROOT / "data" / "eval_cache"
_PATH_FILE = ROOT / "data" / "dataset_path.txt"
DATASET = Path(os.environ.get("RERA_DATASET") or (
    _PATH_FILE.read_text(encoding="utf-8").strip() if _PATH_FILE.exists()
    else ROOT / "data" / "documents"))

FINANCE_ROWS = {"own": r"own", "secured": r"(?<!un)secured", "unsecured": r"unsecured",
                "receipts": r"receipt", "total_funds": r"total funds",
                "total_estimated": r"total estimated"}


def read_pages(document: str) -> list[Page]:
    version = hashlib.sha256(b"".join(
        Path(module.__file__).read_bytes() for module in (ocr, pdf_probe))).hexdigest()[:10]
    cached = CACHE / f"{document}-{version}.pkl"
    if cached.exists():
        return pickle.loads(cached.read_bytes())
    pdf = pdf_probe.open_document(str(DATASET / f"{document}.pdf"))
    pages = []
    for number in range(1, pdf.page_count + 1):
        outcome = pipeline.process_page(pdf, number)
        if not outcome.words:
            continue
        image = pdf_probe.render_page_image(pdf, number)
        confidence = 100.0 if outcome.method == "native" else outcome.mean_confidence
        pages.append(Page(number, outcome.text, outcome.words, confidence,
                          ocr.preprocessed_page_array(image)))
    CACHE.mkdir(parents=True, exist_ok=True)
    for stale in CACHE.glob(f"{document}-*.pkl"):
        stale.unlink()
    cached.write_bytes(pickle.dumps(pages))
    return pages


def normalise(value) -> str:
    text = str(value).strip()
    try:
        return repr(float(text.replace(",", "").replace("/-", "")))
    except ValueError:
        return re.sub(r"[^a-z0-9]", "", text.lower())


def judge(expected: str, got, contains: bool = False) -> str:
    """correct | wrong (a different value) | missing (nothing where one is printed)."""
    if expected == "-":  # printed as blank or a dash
        return "correct" if got in (None, "", "-", "NIL") else "wrong"
    if got is None or got == "":
        return "missing"
    if contains:
        return "correct" if normalise(expected) in normalise(got) else "wrong"
    return "correct" if normalise(expected) == normalise(got) else "wrong"


def value_of(entry: dict | None):
    if not entry:
        return None
    usable = entry.get("status") in ("found", "ambiguous") or entry.get("raw_text") == "Applied For"
    if not usable:
        return None
    return entry.get("amount") or entry.get("raw_text")


def compare(key: dict, found: dict):
    """Yield (what, expected, got, verdict) for every printed value in the key."""
    for name, expected in key["fields"].items():
        got = value_of(found.get(name))
        yield name, expected, got, judge(expected, got, contains=name == "ca_comments")

    lines = {line["key"]: line for line in found["cost_lines"]}
    for name in ("subtotal_land", "subtotal_development", "total_cost"):
        lines[name] = found[name]
    for name, bases in key["cost"].items():
        for basis, expected in bases.items():
            got = value_of(lines.get(name, {}).get(basis))
            yield f"{name} {basis}", expected, got, judge(expected, got)

    for name, amounts in key["finance"].items():
        row = next((r for r in found["finance_rows"]
                    if re.search(FINANCE_ROWS[name], r["particulars"], re.IGNORECASE)), None)
        for column, expected in enumerate(amounts):
            if expected is None:
                continue
            got = row["amounts"][column] if row else None
            yield f"finance {name} {column + 1}", expected, got, judge(expected, got)

    accounts = found.get("bank_accounts", [])
    for index, account in enumerate(key["bank_accounts"]):
        for name, expected in account.items():
            got = accounts[index].get(name) if index < len(accounts) else None
            yield f"bank {index + 1} {name}", expected, got, judge(expected, got)

    for kind in ("sold", "unsold"):
        totals = found.get(f"{kind}_totals") or {}
        for name, expected in key["totals"][kind].items():
            got = totals.get(name)
            yield f"{kind} total {name}", expected, got, judge(expected, got)

        rows = found[f"{kind}_rows"]
        by_unit: dict[str, list[dict]] = {}
        for row in rows:
            by_unit.setdefault(str(row["unit_number"]), []).append(row)
        for position, printed in enumerate(key[kind]):
            unit, wing = printed.get("unit_number"), printed.get("wing")
            if unit:
                matches = by_unit.get(unit, [])
                row = next((r for r in matches if wing and r["wing"] == wing),
                           matches[0] if matches else {})
            else:  # a line per building: matched by position
                row = rows[position] if position < len(rows) else {}
            for name, expected in printed.items():
                got = row.get(name)
                yield (f"{kind} {unit or position + 1} {name}", expected, got,
                       judge(expected, got, contains=name == "remarks"))


def score(name: str):
    key = json.loads((KEYS / f"{name}.json").read_text(encoding="utf-8"))
    pages = read_pages(key["document"])
    found = analyse_form3(copy.deepcopy(pages), document_id=name).to_dict()
    results = list(compare(key, found))
    extra = 0
    if not key.get("sold_is_sample"):
        extra = max(0, len(found["sold_rows"]) - len(key["sold"]))
    extra += max(0, len(found["unsold_rows"]) - len(key["unsold"]))
    return results, extra


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    show = "--show" in argv
    names = [a for a in argv if not a.startswith("--")] or sorted(p.stem for p in KEYS.glob("*.json"))
    if not names:
        raise SystemExit(f"No answer keys in {KEYS}")
    totals = [0, 0, 0]
    print(f"{'document':10} {'printed':>7} {'correct':>7} {'wrong':>6} {'missing':>7} {'score':>7}  extra rows")
    for name in names:
        results, extra = score(name)
        counts = [sum(r[3] == v for r in results) for v in ("correct", "wrong", "missing")]
        totals = [a + b for a, b in zip(totals, counts)]
        print(f"{name:10} {len(results):7} {counts[0]:7} {counts[1]:6} {counts[2]:7} "
              f"{100 * counts[0] / len(results):6.1f}%  {extra or ''}", flush=True)
        if show:
            for what, expected, got, verdict in results:
                if verdict != "correct":
                    print(f"    {verdict:7} {what}: printed {expected!r}, got {got!r}")
    printed = sum(totals)
    print(f"{'ALL':10} {printed:7} {totals[0]:7} {totals[1]:6} {totals[2]:7} {100 * totals[0] / printed:6.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
