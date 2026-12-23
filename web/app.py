"""Minimal Flask UI: upload a PDF (+ optional manifest), run the pipeline,
inspect OCR text/confidence per page, extracted fields and warnings.

Deliberately thin: server-rendered templates, no JS framework, no auth —
this is the "simple interface" the PoC asks for, not a production app.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rera_pipeline import config, storage
from rera_pipeline.ingestion import load_manifest
from rera_pipeline.pipeline import run_pipeline

app = Flask(__name__)
storage.init_db()

from web.api import api as api_blueprint  # noqa: E402  (after sys.path insert above)
app.register_blueprint(api_blueprint)


@app.route("/")
def index():
    with storage.connect() as conn:
        documents = storage.list_documents(conn)
        rows = []
        for d in documents:
            run = storage.latest_run(conn, d["id"])
            rows.append({"doc": d, "run": run})
    return render_template("index.html", rows=rows)


@app.route("/upload", methods=["POST"])
def upload():
    pdf_file = request.files.get("pdf_file")
    manifest_file = request.files.get("manifest_file")
    if not pdf_file or pdf_file.filename == "":
        return redirect(url_for("index"))

    dest = config.UPLOADS_DIR / pdf_file.filename
    pdf_file.save(dest)

    manifest_entries = {}
    if manifest_file and manifest_file.filename:
        manifest_path = config.UPLOADS_DIR / manifest_file.filename
        manifest_file.save(manifest_path)
        manifest_entries = load_manifest(manifest_path)

    with storage.connect() as conn:
        result = run_pipeline(dest, manifest_entries, conn=conn)

    if result.status != "succeeded":
        return render_template("error.html", error=result.error, filename=pdf_file.filename)

    return redirect(url_for("document_detail", document_id=result.document.id))


@app.route("/documents/<document_id>")
def document_detail(document_id: str):
    with storage.connect() as conn:
        doc = storage.get_document(conn, document_id)
        if doc is None:
            return render_template("error.html", error="Document not found", filename=document_id), 404
        run = storage.latest_run(conn, document_id)
        pages = storage.pages_for_run(conn, run["id"]) if run else []
        fields = storage.fields_for_run(conn, run["id"]) if run else []
        warnings = storage.warnings_for_run(conn, run["id"]) if run else []
        has_form3 = bool(storage.get_form3_analysis(conn, run["id"])) if run else False
    return render_template(
        "document.html", doc=doc, run=run, pages=pages, fields=fields,
        warnings=warnings, has_form3=has_form3,
    )


@app.route("/documents/<document_id>/form3")
def form3_report(document_id: str):
    with storage.connect() as conn:
        doc = storage.get_document(conn, document_id)
        if doc is None:
            return render_template("error.html", error="Document not found",
                                   filename=document_id), 404
        run = storage.latest_run(conn, document_id)
        record = storage.get_form3_analysis(conn, run["id"]) if run else None
    if record is None:
        return render_template(
            "error.html", filename=doc["filename"],
            error="No Form 3 analysis for this document. It is either not a Form 3, "
                  "or the analyser did not complete — check the document's warnings.",
        ), 404
    analysis = json.loads(record["analysis_json"])
    return render_template("form3.html", doc=doc, a=analysis,
                           cov=_coverage(analysis))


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


@app.route("/health")
def health():
    return {"status": "ok", "tessdata": str(config.TESSDATA_PATH)}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
