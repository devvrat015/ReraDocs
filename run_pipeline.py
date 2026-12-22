"""CLI: run the PoC pipeline over a directory of PDFs (+ optional manifest.json).

Usage:
    python run_pipeline.py --input-dir "path\\to\\documents" --manifest "path\\to\\manifest.json"
    python run_pipeline.py --file "path\\to\\single.pdf"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rera_pipeline import storage
from rera_pipeline.ingestion import load_manifest
from rera_pipeline.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Directory of PDFs to process")
    parser.add_argument("--file", type=Path, help="Single PDF file to process")
    parser.add_argument("--manifest", type=Path, help="manifest.json for the input directory")
    args = parser.parse_args()

    if not args.input_dir and not args.file:
        parser.error("Provide --input-dir or --file")

    storage.init_db()

    manifest_entries = {}
    if args.manifest:
        manifest_entries = load_manifest(args.manifest)
        print(f"Loaded {len(manifest_entries)} manifest entries from {args.manifest}")

    files: list[Path]
    if args.file:
        files = [args.file]
    else:
        files = sorted(args.input_dir.glob("*.pdf"))

    if not files:
        print("No PDF files found.", file=sys.stderr)
        return 1

    print(f"{'file':55s} {'status':10s} {'pages':>6s} {'native':>7s} {'ocr':>5s} {'blank':>6s} {'low_conf':>9s} {'ms':>9s}")
    for f in files:
        result = run_pipeline(f, manifest_entries)
        if result.status != "succeeded":
            print(f"{f.name:55s} FAILED: {result.error}")
            continue
        native = sum(1 for p in result.pages if p.method == "native")
        ocr_n = sum(1 for p in result.pages if p.method == "ocr")
        blank = sum(1 for p in result.pages if p.method == "blank")
        low_conf = sum(
            1 for p in result.pages
            if p.method == "ocr" and p.mean_confidence is not None and p.mean_confidence < 55
        )
        print(
            f"{f.name:55s} {'ok':10s} {len(result.pages):6d} {native:7d} {ocr_n:5d} "
            f"{blank:6d} {low_conf:9d} {result.total_time_ms:9.0f}"
        )
    print(f"\nDatabase: {storage.config.DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
