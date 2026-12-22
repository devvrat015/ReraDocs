"""Run the pipeline over the real development PDFs and compute aggregate
OCR + extraction metrics from the resulting SQLite data.

This script measures what the pipeline actually produced (timing,
confidence, field found/not_found/ambiguous counts) — it does NOT invent
accuracy numbers. Character-level OCR accuracy requires a human-compared
reference, which a handful of pages were (see report.md, "Manual
validation"); this script reports the automatable half only.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rera_pipeline import storage
from rera_pipeline.ingestion import load_manifest
from rera_pipeline.pipeline import run_pipeline

DATASET_DIR = Path(
    r"D:\reraDocs\Development Dataset – Share with Devvrat-20261218T071539Z-1-001"
    r"\Development Dataset – Share with Devvrat"
)
DOCUMENTS_DIR = DATASET_DIR / "documents"
MANIFEST_PATH = DATASET_DIR / "manifest.json"


def main() -> None:
    storage.init_db()
    manifest_entries = load_manifest(MANIFEST_PATH)

    per_doc = []
    run_ids: list[int] = []
    for pdf_path in sorted(DOCUMENTS_DIR.glob("*.pdf")):
        result = run_pipeline(pdf_path, manifest_entries)
        if result.status != "succeeded":
            per_doc.append({"filename": pdf_path.name, "status": "failed", "error": result.error})
            continue
        run_ids.append(result.run_id)
        ocr_pages = [p for p in result.pages if p.method == "ocr"]
        confidences = [p.mean_confidence for p in ocr_pages if p.mean_confidence is not None]
        page_times = [p.processing_ms for p in ocr_pages]
        per_doc.append({
            "filename": pdf_path.name,
            "status": "succeeded",
            "document_id": result.document.id,
            "page_count": result.document.page_count,
            "native_pages": sum(1 for p in result.pages if p.method == "native"),
            "ocr_pages": len(ocr_pages),
            "blank_pages": sum(1 for p in result.pages if p.method == "blank"),
            "low_confidence_pages": sum(1 for c in confidences if c < 55),
            "mean_ocr_confidence": round(statistics.mean(confidences), 1) if confidences else None,
            "min_ocr_confidence": round(min(confidences), 1) if confidences else None,
            "max_ocr_confidence": round(max(confidences), 1) if confidences else None,
            "total_ocr_time_ms": round(sum(page_times), 1),
            "mean_ocr_time_per_page_ms": round(statistics.mean(page_times), 1) if page_times else None,
            "total_pipeline_time_ms": round(result.total_time_ms, 1),
        })

    placeholders = ",".join("?" * len(run_ids))
    with storage.connect() as conn:
        field_rows = conn.execute(
            f"SELECT status, COUNT(*) as n FROM fields WHERE run_id IN ({placeholders}) GROUP BY status",
            run_ids,
        ).fetchall()
        field_status_counts = {row["status"]: row["n"] for row in field_rows}
        warning_rows = conn.execute(
            f"SELECT code, COUNT(*) as n FROM warnings WHERE run_id IN ({placeholders}) GROUP BY code ORDER BY n DESC",
            run_ids,
        ).fetchall()
        warning_counts = {row["code"]: row["n"] for row in warning_rows}

    report = {
        "documents": per_doc,
        "field_status_counts": field_status_counts,
        "warning_counts": warning_counts,
    }

    out_path = Path(__file__).resolve().parent / "metrics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
