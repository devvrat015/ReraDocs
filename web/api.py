"""JSON REST API for the Form 3 pipeline (DEV-28).

Routes match DEV-28's suggested surface, `/api/chat` included — the
grounded chatbot (rera_pipeline/chatbot/) runs deterministic
retrieval+computation first and only calls an LLM to phrase an
already-determined, already-reliable answer; see that package's
pipeline.py for the three-stage design.

Every response is JSON. Errors use `{"error": "..."}` with a 4xx/5xx
status — a custom JSONResponse, not FastAPI's default HTTPException
`{"detail": "..."}` shape, so the contract stays exactly what it was
under Flask (already documented and tested against).

Routes are plain `def`, not `async def` — see web/app.py's module
docstring for why: everything underneath is synchronous/blocking, and
FastAPI correctly offloads a plain `def` path operation to a worker
thread instead of running it on the event loop.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rera_pipeline import config, storage
from rera_pipeline.chatbot import answer_question
from rera_pipeline.form3.api_schema import rebuild_analysis, serialize_form3_analysis
from rera_pipeline.ingestion import ManifestEntry, load_manifest
from rera_pipeline.pipeline import run_pipeline

router = APIRouter(prefix="/api")


def _error(message: str, status: int = 404) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _save_upload(upload: UploadFile, dest: Path) -> None:
    with dest.open("wb") as out:
        shutil.copyfileobj(upload.file, out)


def _run_summary(run: sqlite3.Row) -> dict:
    return {
        "run_id": run["id"],
        "document_id": run["document_id"],
        "status": run["status"],
        "started_at": run["started_at"],
        "finished_at": run["finished_at"],
        "total_pages": run["total_pages"],
        "native_pages": run["native_pages"],
        "ocr_pages": run["ocr_pages"],
        "blank_pages": run["blank_pages"],
        "low_confidence_pages": run["low_confidence_pages"],
        "total_time_ms": run["total_time_ms"],
        "error": run["error"],
    }


# --- POST /api/form3 -------------------------------------------------------

@router.post("/form3")
def upload_form3(
    file: Optional[UploadFile] = File(None),
    manifest: Optional[UploadFile] = File(None),
    project_id: Optional[str] = Form(None),
    project_name: Optional[str] = Form(None),
    document_type_hint: Optional[str] = Form(None),
):
    """Upload and process one Form 3 (or any supported) PDF.

    Accepts multipart/form-data:
      - file (required): the PDF.
      - manifest (optional): a manifest.json covering this filename.
      - project_id, project_name, document_type_hint (optional): a
        lighter-weight alternative to `manifest` for a single-file
        upload — build one ManifestEntry directly from form fields
        instead of requiring a whole manifest.json per call.

    Runs synchronously (this pipeline has no job queue) and returns the
    full result once processing finishes — large documents can take
    several minutes; see evaluation/report.md for measured timings.
    """
    if not file or not file.filename:
        return _error("No 'file' part in the upload.", 400)

    dest = config.UPLOADS_DIR / file.filename
    _save_upload(file, dest)

    manifest_entries: dict[str, ManifestEntry] = {}
    if manifest and manifest.filename:
        manifest_path = config.UPLOADS_DIR / manifest.filename
        _save_upload(manifest, manifest_path)
        manifest_entries = load_manifest(manifest_path)
    elif project_id or project_name:
        manifest_entries = {file.filename: ManifestEntry(
            filename=file.filename, project_id=project_id,
            project_name=project_name, document_type_hint=document_type_hint,
        )}

    with storage.connect() as conn:
        result = run_pipeline(dest, manifest_entries, conn=conn)

    if result.status != "succeeded":
        return JSONResponse({"status": "failed", "error": result.error}, status_code=422)

    return JSONResponse({
        "status": "succeeded",
        "document_id": result.document.id,
        "run_id": result.run_id,
        "filename": result.document.filename,
        "page_count": result.document.page_count,
        "total_time_ms": result.total_time_ms,
        "form3_url": f"/api/form3/{result.document.id}",
    }, status_code=201)


# --- GET /api/projects -------------------------------------------------------

@router.get("/projects")
def list_projects():
    with storage.connect() as conn:
        projects = storage.list_projects(conn)
    return {
        "projects": [
            {
                "project_id": p["project_id"],
                "project_name": p["project_name"],
                "document_count": p["document_count"],
            }
            for p in projects
        ]
    }


# --- GET /api/projects/{project_id}/snapshots -------------------------------

@router.get("/projects/{project_id}/snapshots")
def project_snapshots(project_id: str):
    with storage.connect() as conn:
        documents = storage.documents_for_project(conn, project_id)
        if not documents:
            return _error(f"No documents found for project_id '{project_id}'.")
        snapshots = []
        for doc in documents:
            for run in storage.runs_for_document(conn, doc["id"]):
                has_form3 = storage.get_form3_analysis(conn, run["id"]) is not None
                snapshots.append({
                    "document_id": doc["id"],
                    "filename": doc["filename"],
                    "manifest_type_hint": doc["manifest_type_hint"],
                    "has_form3_analysis": has_form3,
                    **_run_summary(run),
                })
    return {"project_id": project_id, "snapshots": snapshots}


# --- GET /api/form3/{document_id} -------------------------------------------

@router.get("/form3/{document_id}")
def get_form3(document_id: str, run_id: Optional[int] = None):
    """Latest snapshot by default; pass ?run_id= for a specific historical one."""
    with storage.connect() as conn:
        doc = storage.get_document(conn, document_id)
        if doc is None:
            return _error(f"No document with id '{document_id}'.")

        if run_id is not None:
            run = storage.get_run(conn, run_id)
            if run is None or run["document_id"] != document_id:
                return _error(f"No run '{run_id}' for document '{document_id}'.")
        else:
            run = storage.latest_run(conn, document_id)
            if run is None:
                return _error(f"No processing runs for document '{document_id}'.")

        record = storage.get_form3_analysis(conn, run["id"])
        if record is None:
            return _error(
                f"Document '{document_id}' (run {run['id']}) has no Form 3 analysis — "
                "it was not identified as a Form 3, or the analyser did not complete. "
                f"Check GET /api/runs/{run['id']} for warnings.", 404,
            )

        stored = json.loads(record["analysis_json"])

    analysis = rebuild_analysis(stored)
    payload = serialize_form3_analysis(
        analysis, run_id=run["id"], document_hash=doc["sha256"],
        page_count=doc["page_count"], created_at=run["finished_at"] or run["started_at"],
    )
    return payload


# --- POST /api/chat ---------------------------------------------------------

class ChatRequest(BaseModel):
    question: str
    model: Optional[str] = None       # litellm model string; falls back to CHATBOT_MODEL env var
    project_id: Optional[str] = None  # "current project" default; a project named in the
                                       # question text itself always takes precedence over this


@router.post("/chat")
def chat(request: ChatRequest):
    """Ask the grounded Form 3 chatbot a question.

    Always 200 — the three possible outcomes (answerable /
    unreliable / out_of_scope) are distinguished by the `mode` field in
    the body, not by HTTP status, since none of them is an API error.
    The LLM (if reached at all) only ever receives the normalized JSON
    already computed by this pipeline — never the source PDF.
    """
    if not request.question or not request.question.strip():
        return _error("Field 'question' is required.", 400)

    with storage.connect() as conn:
        response = answer_question(
            request.question, conn, model=request.model, project_id=request.project_id,
        )

    return response.model_dump()


# --- GET /api/runs/{run_id} --------------------------------------------------

@router.get("/runs/{run_id}")
def get_run(run_id: int):
    with storage.connect() as conn:
        run = storage.get_run(conn, run_id)
        if run is None:
            return _error(f"No run with id {run_id}.")
        warnings = storage.warnings_for_run(conn, run_id)

    return {
        **_run_summary(run),
        "warnings": [
            {"page_number": w["page_number"], "code": w["code"], "message": w["message"]}
            for w in warnings
        ],
        # No model-assisted (LLM) calls happen anywhere in this pipeline
        # yet — OCR and rule-based extraction only. Reported explicitly
        # as an empty list rather than omitted, so this key's shape is
        # already correct for when a chatbot/model layer is added.
        "model_usage": {
            "calls": [],
            "note": "No model-assisted calls were made for this run; OCR and rule-based extraction only.",
        },
    }
