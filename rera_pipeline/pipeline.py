"""Top-level orchestration: ingest -> probe -> OCR -> extract -> store.

Synchronous and single-process by design for this PoC: no worker queue,
no async API, no durable job claims. Good enough to process a handful of
PDFs end to end and inspect the result; see architecture.md for the
larger (not-yet-built) application this is a stepping stone toward.
"""
from __future__ import annotations

import sqlite3
import tempfile
import time
import json
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Optional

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
    turn: int = 0       # degrees the scan was turned to read upright
    readings: list = field(default_factory=list)    # every OCR reading of the page; `text` is the first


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

    if config.FORM3_EXTRACTOR != "rules":
        try:
            readings, confidence, turn = ocr.read_page(pdf_probe.render_scan(doc, page_number))
        except ocr.OcrNotAvailable:
            readings, confidence, turn = [], None, 0
        text = readings[0] if readings else ""
        return PageOutcome(
            page_number=page_number, method="ocr" if readings else "failed", text=text,
            mean_confidence=confidence if readings else None, char_count=len(text),
            processing_ms=(time.perf_counter() - t0) * 1000, width=probe.width, height=probe.height,
            is_blank=False, turn=turn, readings=readings,
        )

    image = pdf_probe.render_page_image(doc, page_number)
    try:
        result, turn = ocr.ocr_upright(image)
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
        is_blank=False, words=result.words, turn=turn,
    )


def _process_page_of(filepath: str, page_number: int) -> PageOutcome:
    """One page, in a worker process of its own."""
    doc = pdf_probe.open_document(filepath)
    try:
        return process_page(doc, page_number)
    finally:
        doc.close()


def _process_pages(filepath: str, page_count: int) -> Iterator[PageOutcome]:
    """Every page in order, read side by side."""
    numbers = range(1, page_count + 1)
    workers = min(config.OCR_WORKERS, page_count)
    if workers <= 1:
        yield from (_process_page_of(filepath, n) for n in numbers)
        return
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(_process_page_of, [filepath] * page_count, numbers)


_FORM3_TYPES = {"form_3", "form_3_ca_certificate"}


def _is_form3(extracted_fields, manifest_hint: Optional[str]) -> bool:
    for extracted_field in extracted_fields:
        if extracted_field.field_name == "common.document_type" and extracted_field.value:
            return extracted_field.value in _FORM3_TYPES
    return manifest_hint in _FORM3_TYPES


def _analyse_with_llm(document, pages: list[PageOutcome], progress: Callable[[str], None]):
    from .form3.llm_extract import PageText, extract_form3

    with tempfile.TemporaryDirectory(prefix="form3_pages_", ignore_cleanup_errors=True) as folder:
        return extract_form3(
            [PageText(p.page_number, p.readings or [p.text], p.mean_confidence) for p in pages
             if p.method not in ("blank", "failed")],
            document_id=document.id, source_filename=document.filename,
            manifest_project_name=document.project_name, progress=progress,
            pictures=_unreadable_pages(document.filepath, pages, Path(folder)),
        )


def _unreadable_pages(filepath: str, pages: list[PageOutcome], folder: Path) -> dict[int, Path]:
    """Pictures of the pages that OCR could hardly read. A coarse scan is
    enlarged smoothly, which makes its digits easier to tell apart."""
    pictures = {}
    doc = pdf_probe.open_document(filepath)
    try:
        for page in pages:
            if page.method != "ocr" or page.mean_confidence >= config.UNREADABLE_THRESHOLD:
                continue
            image = pdf_probe.render_scan(doc, page.page_number).rotate(page.turn, expand=True)
            path = folder / f"page_{page.page_number}.png"
            image.resize((image.width * 2 // 3, image.height * 2 // 3)).save(path)
            pictures[page.page_number] = path
    finally:
        doc.close()
    return pictures


def _analyse_with_rules(document, pages: list[PageOutcome]):
    """The older layout rules. Pages are re-rendered and preprocessed here so
    ruling-line detection sees the pixel space the word coordinates came from."""
    from .form3 import analyse_form3
    from .form3.analyser import Page as Form3Page

    doc = pdf_probe.open_document(document.filepath)
    try:
        form3_pages = []
        for outcome in pages:
            if not outcome.words:
                continue
            image = pdf_probe.render_page_image(doc, outcome.page_number).rotate(outcome.turn, expand=True)
            form3_pages.append(Form3Page(
                page_number=outcome.page_number, text=outcome.text, words=outcome.words,
                # A computer-made page has no OCR doubt to report.
                mean_confidence=100.0 if outcome.method == "native" else outcome.mean_confidence,
                gray=ocr.preprocessed_page_array(image),
            ))
    finally:
        doc.close()
    if not form3_pages:
        return None
    return analyse_form3(form3_pages, document_id=document.id, source_filename=document.filename,
                         manifest_project_name=document.project_name)


def _run_form3_analysis(conn, document, run_id: int, pages: list[PageOutcome],
                        progress: Callable[[str], None]) -> None:
    """Analyse the Form 3 and store the result.

    A failure here must not fail the whole run: the pages' text is still
    useful on its own. It is recorded as a warning instead.
    """
    try:
        analysis = (_analyse_with_rules(document, pages) if config.FORM3_EXTRACTOR == "rules"
                    else _analyse_with_llm(document, pages, progress))
        if analysis is None:
            return
        if analysis.project_name.raw_text or analysis.rera_number.raw_text:
            storage.link_project(
                conn, document.id, analysis.rera_number.raw_text or document.id,
                analysis.project_name.raw_text or document.filename)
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
    progress: Callable[[str], None] = lambda message: None,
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

            progress(f"Reading the pages (0 of {document.page_count})")
            for outcome in _process_pages(document.filepath, document.page_count):
                pages.append(outcome)
                progress(f"Reading the pages ({len(pages)} of {document.page_count})")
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
                conn.commit()   # the analysis takes minutes; do not hold the database
                _run_form3_analysis(conn, document, run_id, pages, progress)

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
