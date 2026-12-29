"""Simple, extensible SQLite storage for the OCR PoC pipeline.

Deliberately flat compared to the full DEV-6 evidence/validation schema
proposed for the eventual application: one table per concept, plain
foreign keys, no migrations framework. Good enough to inspect results and
to extend later; not a durable multi-process job queue.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    project_id TEXT,
    project_name TEXT,
    manifest_type_hint TEXT,
    manifest_matched INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER,
    ingested_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ingested'
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    total_pages INTEGER,
    native_pages INTEGER,
    ocr_pages INTEGER,
    blank_pages INTEGER,
    low_confidence_pages INTEGER,
    total_time_ms REAL,
    error TEXT
);

CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id),
    run_id INTEGER NOT NULL REFERENCES runs(id),
    page_number INTEGER NOT NULL,
    method TEXT NOT NULL,          -- native | ocr | blank | failed
    lang_used TEXT,
    text TEXT,
    mean_confidence REAL,
    char_count INTEGER,
    processing_ms REAL,
    width INTEGER,
    height INTEGER,
    is_blank INTEGER NOT NULL DEFAULT 0,
    words_json TEXT,
    UNIQUE(document_id, run_id, page_number)
);

CREATE TABLE IF NOT EXISTS form3_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id),
    run_id INTEGER NOT NULL REFERENCES runs(id),
    layout_style TEXT,
    analysis_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id)
);

CREATE TABLE IF NOT EXISTS fields (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id),
    run_id INTEGER NOT NULL REFERENCES runs(id),
    field_name TEXT NOT NULL,
    value TEXT,
    raw_text TEXT,
    page_number INTEGER,
    confidence REAL,
    method TEXT,                   -- regex | keyword | label_value
    evidence_snippet TEXT,
    status TEXT NOT NULL DEFAULT 'found'   -- found | ambiguous | not_found
);

CREATE TABLE IF NOT EXISTS warnings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id),
    run_id INTEGER NOT NULL REFERENCES runs(id),
    page_number INTEGER,
    code TEXT NOT NULL,
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    purpose TEXT NOT NULL,          -- e.g. 'chat_phrasing'
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    question TEXT,
    document_id TEXT,
    run_id INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cached_tokens INTEGER,
    latency_ms REAL,
    cost_usd REAL,
    validation_status TEXT NOT NULL   -- ok | validation_failed | error
);

CREATE INDEX IF NOT EXISTS idx_pages_doc ON pages(document_id);
CREATE INDEX IF NOT EXISTS idx_fields_doc ON fields(document_id);
CREATE INDEX IF NOT EXISTS idx_warnings_doc ON warnings(document_id);
CREATE INDEX IF NOT EXISTS idx_model_calls_created ON model_calls(created_at);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = db_path or config.DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA)
        _add_missing_columns(conn)
        conn.commit()
    finally:
        conn.close()


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was first created.

    CREATE TABLE IF NOT EXISTS silently skips an existing table, so a
    database made before `words_json` existed would keep failing inserts
    without this.
    """
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(pages)")}
    if "words_json" not in existing:
        conn.execute("ALTER TABLE pages ADD COLUMN words_json TEXT")


@contextmanager
def connect(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# --- repository helpers --------------------------------------------------

def link_project(conn: sqlite3.Connection, document_id: str, project_id: str, project_name: str) -> None:
    """Name the document's project from its own text, unless the uploader did."""
    conn.execute(
        "UPDATE documents SET project_id=COALESCE(project_id, ?), project_name=COALESCE(project_name, ?) "
        "WHERE id=?", (project_id, project_name, document_id))


def clear_documents(conn: sqlite3.Connection) -> None:
    """Forget every document (SINGLE_DOCUMENT mode only)."""
    if not config.SINGLE_DOCUMENT:
        raise RuntimeError("Refusing to clear documents outside SINGLE_DOCUMENT mode.")
    for table in ("warnings", "fields", "form3_analyses", "pages", "model_calls", "runs", "documents"):
        conn.execute(f"DELETE FROM {table}")
    conn.commit()


def upsert_document(conn: sqlite3.Connection, doc: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO documents
            (id, filename, filepath, sha256, size_bytes, project_id,
             project_name, manifest_type_hint, manifest_matched,
             page_count, ingested_at, status)
        VALUES (:id, :filename, :filepath, :sha256, :size_bytes, :project_id,
                :project_name, :manifest_type_hint, :manifest_matched,
                :page_count, :ingested_at, :status)
        ON CONFLICT(id) DO UPDATE SET
            filename=excluded.filename, filepath=excluded.filepath,
            sha256=excluded.sha256, size_bytes=excluded.size_bytes,
            -- COALESCE, not a plain overwrite: re-processing a document
            -- (e.g. re-uploading it without the optional project fields
            -- filled in) must not erase project linkage a manifest or an
            -- earlier upload already established. A re-upload that DOES
            -- supply a new project_id/name still legitimately updates it.
            project_id=COALESCE(excluded.project_id, documents.project_id),
            project_name=COALESCE(excluded.project_name, documents.project_name),
            manifest_type_hint=COALESCE(excluded.manifest_type_hint, documents.manifest_type_hint),
            manifest_matched=excluded.manifest_matched,
            page_count=excluded.page_count, status=excluded.status
        """,
        doc,
    )


def create_run(conn: sqlite3.Connection, document_id: str, started_at: str) -> int:
    cur = conn.execute(
        "INSERT INTO runs (document_id, started_at, status) VALUES (?, ?, 'running')",
        (document_id, started_at),
    )
    return int(cur.lastrowid)


def finish_run(conn: sqlite3.Connection, run_id: int, **fields: Any) -> None:
    fields["id"] = run_id
    columns = ", ".join(f"{k}=:{k}" for k in fields if k != "id")
    conn.execute(f"UPDATE runs SET {columns} WHERE id=:id", fields)


def insert_page(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    row = {**row, "words_json": row.get("words_json")}
    conn.execute(
        """
        INSERT INTO pages
            (document_id, run_id, page_number, method, lang_used, text,
             mean_confidence, char_count, processing_ms, width, height, is_blank, words_json)
        VALUES (:document_id, :run_id, :page_number, :method, :lang_used, :text,
                :mean_confidence, :char_count, :processing_ms, :width, :height, :is_blank,
                :words_json)
        """,
        row,
    )


def save_form3_analysis(
    conn: sqlite3.Connection, document_id: str, run_id: int,
    layout_style: Optional[str], analysis_json: str, created_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO form3_analyses (document_id, run_id, layout_style, analysis_json, created_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            layout_style=excluded.layout_style,
            analysis_json=excluded.analysis_json,
            created_at=excluded.created_at
        """,
        (document_id, run_id, layout_style, analysis_json, created_at),
    )


def get_form3_analysis(conn: sqlite3.Connection, run_id: int) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM form3_analyses WHERE run_id=?", (run_id,)
    ).fetchone()


def insert_field(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO fields
            (document_id, run_id, field_name, value, raw_text, page_number,
             confidence, method, evidence_snippet, status)
        VALUES (:document_id, :run_id, :field_name, :value, :raw_text, :page_number,
                :confidence, :method, :evidence_snippet, :status)
        """,
        row,
    )


def insert_warning(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO warnings (document_id, run_id, page_number, code, message)
        VALUES (:document_id, :run_id, :page_number, :code, :message)
        """,
        row,
    )


def list_documents(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM documents ORDER BY ingested_at DESC"
    ).fetchall()


def get_document(conn: sqlite3.Connection, document_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM documents WHERE id=?", (document_id,)
    ).fetchone()


def latest_run(conn: sqlite3.Connection, document_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM runs WHERE document_id=? ORDER BY id DESC LIMIT 1",
        (document_id,),
    ).fetchone()


def pages_for_run(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM pages WHERE run_id=? ORDER BY page_number", (run_id,)
    ).fetchall()


def fields_for_run(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM fields WHERE run_id=? ORDER BY field_name", (run_id,)
    ).fetchall()


def warnings_for_run(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM warnings WHERE run_id=? ORDER BY page_number", (run_id,)
    ).fetchall()


def all_runs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM runs ORDER BY id").fetchall()


def list_projects(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Distinct projects referenced by any ingested document.

    Derived from `documents` rather than a separate projects table —
    there isn't one; project identity here is exactly "what the
    manifest/filename told us", same caveat as `project_name_from_manifest`
    elsewhere.
    """
    return conn.execute(
        """
        SELECT project_id, project_name, COUNT(*) as document_count
        FROM documents
        WHERE project_id IS NOT NULL
        GROUP BY project_id, project_name
        ORDER BY project_name
        """
    ).fetchall()


def documents_for_project(conn: sqlite3.Connection, project_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM documents WHERE project_id=? ORDER BY ingested_at DESC", (project_id,)
    ).fetchall()


def runs_for_document(conn: sqlite3.Connection, document_id: str) -> list[sqlite3.Row]:
    """Every run (snapshot) for a document, newest first.

    Reprocessing a document creates a new run row rather than overwriting
    the previous one (see `create_run`), so this is the full snapshot
    history DEV-28 asks for, not just the latest.
    """
    return conn.execute(
        "SELECT * FROM runs WHERE document_id=? ORDER BY id DESC", (document_id,)
    ).fetchall()


def get_run(conn: sqlite3.Connection, run_id: int) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()


def insert_model_call(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    """Log one LLM call (DEV-28: provider/model/purpose/tokens/latency/cost/status)."""
    row = {
        "document_id": None, "run_id": None, "question": None,
        "input_tokens": None, "output_tokens": None, "cached_tokens": None,
        "latency_ms": None, "cost_usd": None,
        **row,
    }
    cur = conn.execute(
        """
        INSERT INTO model_calls
            (created_at, purpose, provider, model, question, document_id, run_id,
             input_tokens, output_tokens, cached_tokens, latency_ms, cost_usd,
             validation_status)
        VALUES (:created_at, :purpose, :provider, :model, :question, :document_id, :run_id,
                :input_tokens, :output_tokens, :cached_tokens, :latency_ms, :cost_usd,
                :validation_status)
        """,
        row,
    )
    return int(cur.lastrowid)


def model_calls_for_run(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM model_calls WHERE run_id=? ORDER BY id", (run_id,)
    ).fetchall()


def all_model_calls(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM model_calls ORDER BY id").fetchall()
