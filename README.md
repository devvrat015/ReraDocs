# RERA Document Intelligence — Phase 1 PoC

PDF + Manifest → Tesseract OCR → Rule-based extraction → Structured storage.

This is a deliberately small, modular proof of concept: a synchronous
pipeline plus a thin FastAPI UI, no async job queue, no LLM calls, no
vector database. See `evaluation/report.md` for what was actually measured
on the six real development PDFs, including known limitations and real
bugs found/fixed while testing against them.

## Setup

```powershell
python -m pip install -r requirements.txt
```

Tesseract OCR itself is **not** a separate Windows install here — this
environment had no outbound network access to github.com/sourceforge.net
(where the official installer and language packs live), only to
pypi.org. Instead:

- `tesserocr` provides the actual Tesseract engine, statically linked into
  its Windows wheel.
- `tessdata` / `tessdata-eng` (PyPI) provide `osd.traineddata` and
  `eng.traineddata`, installed under `site.USER_BASE/share/tessdata`.

`rera_pipeline/config.py` resolves this path automatically via
`import tessdata; tessdata.data_path()`, or you can override it by setting
`TESSDATA_PREFIX` to a directory containing `.traineddata` files (e.g. if
you obtain `mar.traineddata` on a machine with full network access and
copy it in — see "Known limitations" in the report for why that matters).

## Usage

Run the pipeline from the command line over a directory of PDFs (+ optional manifest):

```powershell
python run_pipeline.py --input-dir "path\to\documents" --manifest "path\to\manifest.json"
```

Or a single file:

```powershell
python run_pipeline.py --file "path\to\single.pdf"
```

When a document is identified as a Form 3, the pipeline additionally runs
the Form 3 analyser and stores a structured record of the whole filing:
cost tables (estimated and incurred), the withdrawal calculation,
per-unit or per-building receivables, the bank account and means-of-finance
tables, the certifying accountant's identity, and six arithmetic
consistency checks. The web UI shows this at
`/documents/<id>/form3`. See `evaluation/report.md` for what it found on
the real filings — including an OCR-misread figure that only the
cross-checks exposed.

Start the web UI (upload a PDF, watch it OCR + extract, inspect per-page
text/confidence, extracted fields and warnings):

```powershell
python run_web.py
# open http://127.0.0.1:5000
```

Reproduce the evaluation (re-runs the pipeline against the real
development PDFs and writes `evaluation/metrics.json`):

```powershell
python evaluation/evaluate.py
```

All runs write to `data/rera.db` (SQLite) plus uploaded files under
`data/uploads/`; both are gitignored — they're local run output, not
source.

### JSON API

A documented REST API lives alongside the HTML UI (same server, same
port) — browse it interactively at `http://127.0.0.1:5000/docs`
(FastAPI's auto-generated Swagger UI) once `run_web.py` is running:

```
POST /api/form3                        upload + process a PDF
GET  /api/projects                     list known projects
GET  /api/projects/{project_id}/snapshots   every processing run for a project
GET  /api/form3/{document_id}          full normalized result (DEV-28 contract:
                                        value/status/confidence/source_page/
                                        source_label/validation_errors per field)
GET  /api/runs/{run_id}                run status, warnings, model usage
```

`/api/chat` is intentionally not implemented — it needs the grounded
chatbot (LLM + structured-output validation), which this pass doesn't
include. See `evaluation/report.md` for what's been evaluated for that.

## Project layout

```
rera_pipeline/
  config.py        paths, OCR/DPI/confidence settings
  ingestion.py      manifest parsing, PDF validation, hashing, document IDs
  pdf_probe.py      native-text vs scanned detection, blank-page detection, rendering (PyMuPDF)
  ocr.py            Tesseract OCR adapter (tesserocr) + preprocessing (grayscale/Otsu/deskew)
  extraction/       rule-based regex/keyword/label-value extractors, one module per document family
  form3/            Form 3 analyser: full Table A-G structure, geometry-based
                    table reading, and arithmetic consistency checks
  storage.py        SQLite schema + repository functions
  pipeline.py       orchestrates ingest -> probe -> OCR -> extract -> store
web/                FastAPI app + JSON API + templates (upload, document list, detail)
evaluation/         evaluate.py (metrics) + report.md (findings, incl. manual spot-checks)
run_pipeline.py     CLI entry point
run_web.py          web UI entry point
```

## What this is not

Not the full application sketched in `D:\reraDocs\docs\architecture.md`
(durable job queue, evidence/validation schema, provider gateway,
budget accounting). That design is a proposal for a later, much larger
build; this PoC exists to get a real, measured OCR + extraction
baseline first, per the Phase 1 brief. No LLM/provider calls are made
anywhere in this codebase yet. FastAPI is used here only as a thin,
synchronous web layer (see `web/app.py`'s docstring) — not the async
job-queue architecture that document describes.
