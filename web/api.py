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
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rera_pipeline import config, storage
from rera_pipeline.chatbot import answer_question, timeline
from rera_pipeline.form3.api_schema import rebuild_analysis, serialize_form3_analysis
from rera_pipeline.ingestion import ManifestEntry, load_manifest
from rera_pipeline.pipeline import run_pipeline
from web import shared_store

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


# --- one upload at a time ---------------------------------------------------
# Reading a certificate takes minutes, longer than a shared link keeps a
# request open. With `background` the upload returns at once and the page asks
# for progress at /api/form3/jobs/{id}. Jobs live in this one process only.
_jobs: dict[str, dict] = {}
_reading = threading.Lock()


def _process(dest: Path, manifest_entries: dict[str, ManifestEntry], progress=lambda message: None,
             job_id: Optional[str] = None) -> tuple[dict, int]:
    """(answer, HTTP status) for one saved PDF."""
    if not shared_store.TOKEN:
        return _read(dest, manifest_entries, progress, None)
    # Read into a database of its own: the saved forms stay as they are, and
    # visible to everyone, until this one is ready.
    with tempfile.TemporaryDirectory(dir=config.DATA_ROOT) as folder:
        own = Path(folder) / "reading.db"
        storage.init_db(own)
        answer, status = _read(dest, manifest_entries, progress, own)
        if answer["status"] == "succeeded" and not answer["has_form3_analysis"]:
            # Nothing to show for it, and it must not replace a good reading.
            return {"status": "failed", "error": f"No data was read, so nothing was saved. {answer['analysis_error']}"}, 422
        if answer["status"] == "succeeded":
            progress("Saving")
            shared_store.add(own, answer, job_id or uuid.uuid4().hex)
        return answer, status


def _read(dest: Path, manifest_entries: dict[str, ManifestEntry], progress, db: Optional[Path]) -> tuple[dict, int]:
    with storage.connect(db) as conn:
        result = run_pipeline(dest, manifest_entries, conn=conn, progress=progress)
        if result.status != "succeeded":
            return {"status": "failed", "error": result.error}, 422
        _name_project_by_file(conn, result.document.id, dest.name)
        document = storage.get_document(conn, result.document.id)
        analysed = storage.get_form3_analysis(conn, result.run_id) is not None
        problems = [w["message"] for w in storage.warnings_for_run(conn, result.run_id)
                    if w["code"] == "form3_analysis_failed"]
    return {
        "status": "succeeded",
        "document_id": result.document.id,
        "run_id": result.run_id,
        "filename": result.document.filename,
        "page_count": result.document.page_count,
        "total_time_ms": result.total_time_ms,
        "project_id": document["project_id"],
        "has_form3_analysis": analysed,
        "analysis_error": None if analysed else (problems or ["This was not recognised as a Form 3."])[0],
        "form3_url": f"/api/form3/{result.document.id}",
    }, 201


def _name_project_by_file(conn, document_id: str, filename: str) -> None:
    """A project's first Form 3 can be filed before it has a MahaRERA number.
    The number in the file name then puts it with the project's other forms."""
    number = re.search(r"P\d{11}", filename)
    own = storage.get_document(conn, document_id)["project_id"] or ""
    if number and not re.fullmatch(r"P\d{11}", own):
        conn.execute("UPDATE documents SET project_id=? WHERE id=?", (number[0], document_id))


def _run_job(job: dict, dest: Path, manifest_entries: dict[str, ManifestEntry]) -> None:
    try:
        answer, _ = _process(dest, manifest_entries, lambda message: job.update(progress=message))
        job.update(answer)
    except Exception as exc:
        job.update(status="failed", error=str(exc))
    finally:
        _reading.release()


def _run_saved_job(job: dict, dest: Path, manifest_entries: dict[str, ManifestEntry]) -> None:
    try:
        answer, _ = _process(dest, manifest_entries, lambda message: job.update(progress=message), job["job_id"])
        job.update(answer)
    except Exception as exc:
        job.update(status="failed", error=str(exc))
    finally:
        _reading.release()


def _follow(job: dict):
    """One line of progress every few seconds, so the connection stays open."""
    started = time.monotonic()
    while True:
        now = dict(job)
        yield json.dumps(now) + "\n"
        if now["status"] != "running":
            return
        if time.monotonic() - started > 285:
            # The host ends a request at 300 s. The reading itself goes on, and
            # the page asks for it at /form3/jobs/{id} from here.
            return
        for _ in range(6):
            time.sleep(0.5)
            if job["status"] != "running":
                break


def _saved_answer(job_id: str) -> Optional[dict]:
    with storage.connect() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='upload_answers'").fetchone():
            return None
        row = conn.execute("SELECT answer FROM upload_answers WHERE job_id=?", (job_id,)).fetchone()
    return {"job_id": job_id, **json.loads(row[0])} if row else None


@router.get("/form3/jobs/{job_id}")
def get_job(job_id: str):
    job = _jobs.get(job_id) or _saved_answer(job_id)
    return dict(job) if job else _error("No such upload; the server may have restarted.")


# --- POST /api/form3 -------------------------------------------------------

@router.post("/form3")
def upload_form3(
    file: Optional[UploadFile] = File(None),
    manifest: Optional[UploadFile] = File(None),
    project_id: Optional[str] = Form(None),
    project_name: Optional[str] = Form(None),
    document_type_hint: Optional[str] = Form(None),
    background: bool = Form(False),
    stream: bool = Form(False),
    upload_id: Optional[str] = Form(None),
):
    """Upload and process one Form 3 (or any supported) PDF.

    Accepts multipart/form-data:
      - file (required): the PDF.
      - manifest (optional): a manifest.json covering this filename.
      - project_id, project_name, document_type_hint (optional): a
        lighter-weight alternative to `manifest` for a single-file
        upload — build one ManifestEntry directly from form fields
        instead of requiring a whole manifest.json per call.

      - background (optional): return at once with a `job_id`.

    Otherwise the full result is returned once processing finishes, which
    takes minutes. One document is read at a time.
    """
    if not file or not file.filename:
        return _error("No 'file' part in the upload.", 400)

    if not _reading.acquire(blocking=False):
        return _error("Another document is being read. Try again when it is done.", 409)
    handed_over = False
    try:
        dest, manifest_entries = _receive(file, manifest, project_id, project_name, document_type_hint)
        if stream:
            job = {"job_id": upload_id or uuid.uuid4().hex, "status": "running", "progress": "Starting"}
            _jobs.clear()
            _jobs[job["job_id"]] = job
            threading.Thread(target=_run_saved_job, args=(job, dest, manifest_entries), daemon=True).start()
            handed_over = True
            return StreamingResponse(_follow(job), media_type="application/x-ndjson",
                                     headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        if background:
            job = {"job_id": uuid.uuid4().hex, "status": "running", "progress": "Starting"}
            _jobs.clear()   # only the current upload matters
            _jobs[job["job_id"]] = job
            threading.Thread(target=_run_job, args=(job, dest, manifest_entries), daemon=True).start()
            handed_over = True
            return JSONResponse({"status": "running", "job_id": job["job_id"]}, status_code=202)
        answer, status = _process(dest, manifest_entries)
        return JSONResponse(answer, status_code=status)
    finally:
        if not handed_over:
            _reading.release()


def _receive(file, manifest, project_id, project_name, document_type_hint) -> tuple[Path, dict[str, ManifestEntry]]:
    """Save the upload and what the caller says about it."""
    if config.SINGLE_DOCUMENT:
        if not shared_store.TOKEN:   # with online storage every form is kept
            with storage.connect() as conn:
                storage.clear_documents(conn)
        for old in config.UPLOADS_DIR.iterdir():
            if old.is_file():
                old.unlink()
    dest = config.UPLOADS_DIR / Path(file.filename).name
    _save_upload(file, dest)

    manifest_entries: dict[str, ManifestEntry] = {}
    if manifest and manifest.filename:
        manifest_path = config.UPLOADS_DIR / Path(manifest.filename).name
        _save_upload(manifest, manifest_path)
        manifest_entries = load_manifest(manifest_path)
    else:
        # What this route takes is a Form 3 unless its own text says otherwise.
        manifest_entries = {dest.name: ManifestEntry(
            filename=dest.name, project_id=project_id, project_name=project_name,
            document_type_hint=document_type_hint or "form_3",
        )}
    return dest, manifest_entries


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


# --- GET /api/projects/{project_id}/timeline --------------------------------

@router.get("/projects/{project_id}/timeline")
def project_timeline(project_id: str):
    """The project's Form 3s by date, with the change from one to the next."""
    with storage.connect() as conn:
        built = timeline.build(conn, project_id)
    if built is None:
        return _error(f"No documents found for project_id '{project_id}'.")
    return timeline.serialize(built)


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
