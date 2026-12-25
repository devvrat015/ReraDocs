"""Minimal FastAPI UI: upload a PDF (+ optional manifest), run the pipeline,
inspect OCR text/confidence per page, extracted fields and warnings.

Deliberately thin: server-rendered templates, no JS framework, no auth —
this is the "simple interface" the PoC asks for, not a production app.

Routes here are plain `def`, not `async def`, on purpose: everything
underneath (sqlite3, PyMuPDF, tesserocr, run_pipeline) is synchronous and
some of it is CPU-bound for minutes at a time (OCR on a large PDF).
FastAPI runs a plain `def` path operation in a worker thread pool rather
than on the event loop, which is exactly right for blocking work like
this — an `async def` wrapping the same blocking calls directly would
freeze every other request on the server for the full OCR duration.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rera_pipeline import config, storage
from rera_pipeline.ingestion import load_manifest
from rera_pipeline.pipeline import run_pipeline

app = FastAPI(title="RERA OCR PoC")
storage.init_db()

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))

from web.api import router as api_router  # noqa: E402  (after sys.path insert above)
app.include_router(api_router)


def _save_upload(upload: UploadFile, dest: Path) -> None:
    """Synchronous save: `UploadFile.file` is a plain SpooledTemporaryFile,
    usable without `await` — matches the "plain def" choice above."""
    with dest.open("wb") as out:
        shutil.copyfileobj(upload.file, out)


@app.get("/")
def index(request: Request):
    with storage.connect() as conn:
        documents = storage.list_documents(conn)
        rows = []
        for d in documents:
            run = storage.latest_run(conn, d["id"])
            rows.append({"doc": d, "run": run})
    return templates.TemplateResponse(request, "index.html", {"rows": rows})


@app.post("/upload")
def upload(
    request: Request,
    pdf_file: Optional[UploadFile] = File(None),
    manifest_file: Optional[UploadFile] = File(None),
):
    if not pdf_file or not pdf_file.filename:
        return RedirectResponse(url="/", status_code=303)

    dest = config.UPLOADS_DIR / pdf_file.filename
    _save_upload(pdf_file, dest)

    manifest_entries = {}
    if manifest_file and manifest_file.filename:
        manifest_path = config.UPLOADS_DIR / manifest_file.filename
        _save_upload(manifest_file, manifest_path)
        manifest_entries = load_manifest(manifest_path)

    with storage.connect() as conn:
        result = run_pipeline(dest, manifest_entries, conn=conn)

    if result.status != "succeeded":
        return templates.TemplateResponse(
            request, "error.html", {"error": result.error, "filename": pdf_file.filename},
            status_code=422,
        )

    return RedirectResponse(url=f"/documents/{result.document.id}", status_code=303)


@app.get("/documents/{document_id}")
def document_detail(request: Request, document_id: str):
    with storage.connect() as conn:
        doc = storage.get_document(conn, document_id)
        if doc is None:
            return templates.TemplateResponse(
                request, "error.html", {"error": "Document not found", "filename": document_id},
                status_code=404,
            )
        run = storage.latest_run(conn, document_id)
        pages = storage.pages_for_run(conn, run["id"]) if run else []
        fields = storage.fields_for_run(conn, run["id"]) if run else []
        warnings = storage.warnings_for_run(conn, run["id"]) if run else []
        has_form3 = bool(storage.get_form3_analysis(conn, run["id"])) if run else False
    return templates.TemplateResponse(request, "document.html", {
        "doc": doc, "run": run, "pages": pages, "fields": fields,
        "warnings": warnings, "has_form3": has_form3,
    })


@app.get("/documents/{document_id}/form3")
def form3_report(request: Request, document_id: str):
    import json
    with storage.connect() as conn:
        doc = storage.get_document(conn, document_id)
        if doc is None:
            return templates.TemplateResponse(
                request, "error.html", {"error": "Document not found", "filename": document_id},
                status_code=404,
            )
        run = storage.latest_run(conn, document_id)
        record = storage.get_form3_analysis(conn, run["id"]) if run else None
    if record is None:
        return templates.TemplateResponse(
            request, "error.html", {
                "filename": doc["filename"],
                "error": "No Form 3 analysis for this document. It is either not a Form 3, "
                         "or the analyser did not complete — check the document's warnings.",
            }, status_code=404,
        )
    analysis = json.loads(record["analysis_json"])
    return templates.TemplateResponse(request, "form3.html", {
        "doc": doc, "a": analysis, "cov": _coverage(analysis),
    })


def _coverage(analysis: dict) -> dict:
    headline = [
        analysis["promoter"], analysis["project_name"], analysis["rera_number"],
        analysis["certificate_as_on_date"], analysis["total_cost"]["estimated"],
        analysis["total_cost"]["incurred"], analysis["percent_completion"],
        analysis["gross_withdrawable"], analysis["amount_withdrawn"],
        analysis["net_withdrawable"], analysis["ca_firm"], analysis["ca_membership_no"],
    ]
    found = sum(1 for v in headline if v.get("status") == "found")
    return {"found": found, "total": len(headline)}


@app.get("/health")
def health():
    return {"status": "ok", "tessdata": str(config.TESSDATA_PATH)}


@app.get("/studio")
def studio(request: Request):
    """Second UI: upload + grounded chatbot in one page, built entirely on
    top of the existing JSON API (/api/form3, /api/projects, /api/chat) —
    no new server-side logic, just a client-side page. The original
    upload/browse UI above is untouched; this is additive."""
    return templates.TemplateResponse(request, "studio.html", {})
