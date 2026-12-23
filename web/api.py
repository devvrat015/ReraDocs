"""JSON REST API for the Form 3 pipeline (DEV-28).

Routes match DEV-28's suggested surface, minus `/api/chat` — that
requires the grounded-chatbot layer, which doesn't exist yet (this pass
builds the extraction/validation API and the schema fixes it depends
on, not the LLM layer on top of it). Adding `/api/chat` without an LLM
behind it would mean either faking a response or returning an empty
stub that looks like a feature; neither is honest, so it's left out
entirely rather than built as a placeholder.

Every response is JSON. Errors use `{"error": "..."}` with a 4xx/5xx
status rather than Flask's default HTML error page.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from flask import Blueprint, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rera_pipeline import config, storage
from rera_pipeline.form3.api_schema import rebuild_analysis, serialize_form3_analysis
from rera_pipeline.ingestion import ManifestEntry, load_manifest
from rera_pipeline.pipeline import run_pipeline

api = Blueprint("api", __name__, url_prefix="/api")


def _error(message: str, status: int = 404):
    return jsonify({"error": message}), status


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

@api.route("/form3", methods=["POST"])
def upload_form3():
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
    pdf_file = request.files.get("file")
    if not pdf_file or pdf_file.filename == "":
        return _error("No 'file' part in the upload.", 400)

    dest = config.UPLOADS_DIR / pdf_file.filename
    pdf_file.save(dest)

    manifest_entries: dict[str, ManifestEntry] = {}
    manifest_file = request.files.get("manifest")
    if manifest_file and manifest_file.filename:
        manifest_path = config.UPLOADS_DIR / manifest_file.filename
        manifest_file.save(manifest_path)
        manifest_entries = load_manifest(manifest_path)
    elif request.form.get("project_id") or request.form.get("project_name"):
        manifest_entries = {pdf_file.filename: ManifestEntry(
            filename=pdf_file.filename,
            project_id=request.form.get("project_id"),
            project_name=request.form.get("project_name"),
            document_type_hint=request.form.get("document_type_hint"),
        )}

    with storage.connect() as conn:
        result = run_pipeline(dest, manifest_entries, conn=conn)

    if result.status != "succeeded":
        return jsonify({"status": "failed", "error": result.error}), 422

    return jsonify({
        "status": "succeeded",
        "document_id": result.document.id,
        "run_id": result.run_id,
        "filename": result.document.filename,
        "page_count": result.document.page_count,
        "total_time_ms": result.total_time_ms,
        "form3_url": f"/api/form3/{result.document.id}",
    }), 201


# --- GET /api/projects -------------------------------------------------------

@api.route("/projects", methods=["GET"])
def list_projects():
    with storage.connect() as conn:
        projects = storage.list_projects(conn)
    return jsonify({
        "projects": [
            {
                "project_id": p["project_id"],
                "project_name": p["project_name"],
                "document_count": p["document_count"],
            }
            for p in projects
        ]
    })


# --- GET /api/projects/<project_id>/snapshots -------------------------------

@api.route("/projects/<project_id>/snapshots", methods=["GET"])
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
    return jsonify({"project_id": project_id, "snapshots": snapshots})


# --- GET /api/form3/<document_id> -------------------------------------------

@api.route("/form3/<document_id>", methods=["GET"])
def get_form3(document_id: str):
    """Latest snapshot by default; pass ?run_id= for a specific historical one."""
    with storage.connect() as conn:
        doc = storage.get_document(conn, document_id)
        if doc is None:
            return _error(f"No document with id '{document_id}'.")

        run_id_param = request.args.get("run_id", type=int)
        if run_id_param is not None:
            run = storage.get_run(conn, run_id_param)
            if run is None or run["document_id"] != document_id:
                return _error(f"No run '{run_id_param}' for document '{document_id}'.")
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
    return jsonify(payload)


# --- GET /api/runs/<run_id> --------------------------------------------------

@api.route("/runs/<int:run_id>", methods=["GET"])
def get_run(run_id: int):
    with storage.connect() as conn:
        run = storage.get_run(conn, run_id)
        if run is None:
            return _error(f"No run with id {run_id}.")
        warnings = storage.warnings_for_run(conn, run_id)

    return jsonify({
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
    })
