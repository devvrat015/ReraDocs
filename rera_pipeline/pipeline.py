"""Top-level orchestration: ingest -> probe -> OCR -> extract -> store.

Synchronous and single-process by design for this PoC: no worker queue,
no async API, no durable job claims. Good enough to process a handful of
PDFs end to end and inspect the result; see architecture.md for the
larger (not-yet-built) application this is a stepping stone toward.
"""
from __future__ import annotations

import sqlite3
import time
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import config, ocr, pdf_probe, storage
from .extraction.runner import extract_fields
from .extraction.types import PageRecord
from .ingestion import IngestedDocument, IngestionError, ManifestEntry, ingest_pdf


@dataclass
class PageOutcome:
    page_number: int
    method: str
    text: str
    mean_confidence: Optional[float]
    char_count: int
    processing_ms: float
    width: int
    height: int
    is_blank: bool
    words: list = field(default_factory=list)


@dataclass
class PipelineResult:
    document: IngestedDocument
    run_id: int
    pages: list[PageOutcome]
    status: str
    total_time_ms: float
    error: Optional[str] = None


def process_page(doc, page_number: int) -> PageOutcome:
    probe = pdf_probe.probe_page(doc, page_number)
    t0 = time.perf_counter()

    if probe.is_blank:
        return PageOutcome(
            page_number=page_number, method="blank", text="", mean_confidence=None,
            char_count=0, processing_ms=(time.perf_counter() - t0) * 1000,
            width=probe.width, height=probe.height, is_blank=True,
        )

    if probe.is_native_usable:
        words = pdf_probe.native_words(doc, page_number)
        text = ocr.text_from_words(words)
        return PageOutcome(
            page_number=page_number, method="native", text=text, mean_confidence=None,
            char_count=len(text), processing_ms=(time.perf_counter() - t0) * 1000,
            width=probe.width, height=probe.height, is_blank=False, words=words,
        )

    image = pdf_probe.render_page_image(doc, page_number)
    try:
        result = ocr.ocr_image(image)
    except ocr.OcrNotAvailable:
        return PageOutcome(
            page_number=page_number, method="failed", text="", mean_confidence=None,
            char_count=0, processing_ms=(time.perf_counter() - t0) * 1000,
            width=probe.width, height=probe.height, is_blank=False,
        )
    return PageOutcome(
        page_number=page_number, method="ocr", text=result.text,
        mean_confidence=result.mean_confidence, char_count=len(result.text),
        processing_ms=result.processing_ms, width=probe.width, height=probe.height,
        is_blank=False, words=result.words,
    )


_FORM3_TYPES = {"form_3", "form_3_ca_certificate"}


def _is_form3(extracted_fields, manifest_hint: Optional[str]) -> bool:
    for extracted_field in extracted_fields:
        if extracted_field.field_name == "common.document_type" and extracted_field.value:
            return extracted_field.value in _FORM3_TYPES
    return manifest_hint in _FORM3_TYPES


def _run_form3_analysis(conn, document, run_id: int, pages: list[PageOutcome]) -> None:
    """Run the Form 3 analyser and persist its structured output.

    Pages are re-rendered and preprocessed here so ruling-line detection
    sees the same pixel space the stored word coordinates came from.
    An analyser failure must not fail the whole run — the OCR and
    generic field extraction are still useful on their own — so it is
    recorded as a warning instead.
    """
    from .form3 import analyse_form3
    from .form3.analyser import Page as Form3Page

    try:
        doc = pdf_probe.open_document(document.filepath)
        try:
            form3_pages = []
            for outcome in pages:
                if not outcome.words:
                    continue
                image = pdf_probe.render_page_image(doc, outcome.page_number)
                gray = ocr.preprocessed_page_array(image)
                form3_pages.append(Form3Page(
                    page_number=outcome.page_number, text=outcome.text,
                    words=outcome.words,
                    # A computer-made page has no OCR doubt to report.
                    mean_confidence=100.0 if outcome.method == "native" else outcome.mean_confidence,
                    gray=gray,
                ))
        finally:
            doc.close()

        if not form3_pages:
            return

        analysis = analyse_form3(
            form3_pages, document_id=document.id, source_filename=document.filename,
            manifest_project_name=document.project_name,
        )
        storage.save_form3_analysis(
            conn, document.id, run_id, analysis.layout_style,
            json.dumps(analysis.to_dict()), datetime.now(timezone.utc).isoformat(),
        )
        for warning in analysis.warnings:
            storage.insert_warning(conn, {
                "document_id": document.id, "run_id": run_id, "page_number": None,
                "code": "form3_analysis", "message": warning,
            })
        for check in analysis.checks:
            if check.status == "failed":
                storage.insert_warning(conn, {
                    "document_id": document.id, "run_id": run_id, "page_number": None,
                    "code": f"form3_check_failed:{check.rule}",
                    "message": f"{check.description}: {check.message}",
                })
    except Exception as exc:
        storage.insert_warning(conn, {
            "document_id": document.id, "run_id": run_id, "page_number": None,
            "code": "form3_analysis_failed",
            "message": f"Form 3 analyser did not complete: {exc}",
        })


def run_pipeline(
    filepath: Path,
    manifest_entries: Optional[dict[str, ManifestEntry]] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> PipelineResult:
    owns_conn = conn is None
    conn = conn or storage.get_connection()
    try:
        document = ingest_pdf(filepath, manifest_entries)
        storage.upsert_document(conn, document.as_row())
        run_id = storage.create_run(conn, document.id, datetime.now(timezone.utc).isoformat())
        conn.commit()

        t_start = time.perf_counter()
        pages: list[PageOutcome] = []

        try:
            warnings_from_ingestion = document.warnings

            doc = pdf_probe.open_document(document.filepath)
            try:
                for page_number in range(1, document.page_count + 1):
                    outcome = process_page(doc, page_number)
                    pages.append(outcome)
                    storage.insert_page(conn, {
                        "document_id": document.id, "run_id": run_id,
                        "page_number": outcome.page_number, "method": outcome.method,
                        "lang_used": config.OCR_LANGUAGE if outcome.method == "ocr" else None,
                        "text": outcome.text, "mean_confidence": outcome.mean_confidence,
                        "char_count": outcome.char_count, "processing_ms": outcome.processing_ms,
                        "width": outcome.width, "height": outcome.height,
                        "is_blank": int(outcome.is_blank),
                        "words_json": (
                            json.dumps([w.as_dict() for w in outcome.words])
                            if outcome.words else None
                        ),
                    })
                    if outcome.method == "ocr" and outcome.mean_confidence is not None \
                            and outcome.mean_confidence < config.LOW_CONFIDENCE_THRESHOLD:
                        storage.insert_warning(conn, {
                            "document_id": document.id, "run_id": run_id,
                            "page_number": outcome.page_number, "code": "low_ocr_confidence",
                            "message": (
                                f"Mean OCR confidence {outcome.mean_confidence:.0f} is below the "
                                f"{config.LOW_CONFIDENCE_THRESHOLD} triage threshold; likely scan "
                                "noise, handwriting, stamps, or non-English (Marathi) content that "
                                "English-only trained data cannot recognize."
                            ),
                        })
            finally:
                doc.close()

            for w in warnings_from_ingestion:
                storage.insert_warning(conn, {
                    "document_id": document.id, "run_id": run_id, "page_number": None,
                    "code": "ingestion_warning", "message": w,
                })

            page_records = [
                PageRecord(page_number=p.page_number, text=p.text, mean_confidence=p.mean_confidence, method=p.method)
                for p in pages if p.method not in ("blank", "failed")
            ]
            extracted, extraction_warnings = extract_fields(page_records, document.manifest_type_hint)
            for extracted_field in extracted:
                storage.insert_field(conn, extracted_field.as_row(document.id, run_id))
            for warning in extraction_warnings:
                storage.insert_warning(conn, warning.as_row(document.id, run_id))

            if _is_form3(extracted, document.manifest_type_hint):
                _run_form3_analysis(conn, document, run_id, pages)

            total_time_ms = (time.perf_counter() - t_start) * 1000
            native_pages = sum(1 for p in pages if p.method == "native")
            ocr_pages = sum(1 for p in pages if p.method == "ocr")
            blank_pages = sum(1 for p in pages if p.method == "blank")
            low_conf_pages = sum(
                1 for p in pages
                if p.method == "ocr" and p.mean_confidence is not None and p.mean_confidence < config.LOW_CONFIDENCE_THRESHOLD
            )

            storage.finish_run(conn, run_id,
                finished_at=datetime.now(timezone.utc).isoformat(), status="succeeded",
                total_pages=len(pages), native_pages=native_pages, ocr_pages=ocr_pages,
                blank_pages=blank_pages, low_confidence_pages=low_conf_pages,
                total_time_ms=total_time_ms, error=None,
            )
            conn.commit()

            return PipelineResult(
                document=document, run_id=run_id, pages=pages, status="succeeded",
                total_time_ms=total_time_ms,
            )
        except Exception as exc:
            # Any failure after the run row was created (OCR engine error,
            # a bad page, an extraction bug) must still leave the run in a
            # terminal, explained state — otherwise it's stuck at
            # 'running' forever with every stat NULL, which both hides the
            # real error and crashes any page that renders that run (see:
            # the index/document templates formatting a None
            # total_time_ms). Record what happened and surface it instead.
            total_time_ms = (time.perf_counter() - t_start) * 1000
            conn.rollback()
            storage.finish_run(conn, run_id,
                finished_at=datetime.now(timezone.utc).isoformat(), status="failed",
                total_pages=len(pages), native_pages=None, ocr_pages=None,
                blank_pages=None, low_confidence_pages=None,
                total_time_ms=total_time_ms, error=str(exc),
            )
            conn.commit()
            return PipelineResult(
                document=document, run_id=run_id, pages=pages, status="failed",
                total_time_ms=total_time_ms, error=str(exc),
            )
    except IngestionError as exc:
        conn.rollback()
        return PipelineResult(
            document=None, run_id=-1, pages=[], status="failed",
            total_time_ms=0.0, error=str(exc),
        )
    finally:
        if owns_conn:
            conn.close()
