"""Keep every uploaded form outside the server.

On a host that runs several copies of the app and stops idle ones, a copy's own
disk is not enough. After each reading the small database file is put in private
online storage; every copy loads it from there. Does nothing unless
BLOB_READ_WRITE_TOKEN is set.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import urllib.error
import urllib.request

from pathlib import Path

from rera_pipeline import config, storage

TOKEN = os.environ.get("BLOB_READ_WRITE_TOKEN", "")
NAME = "current/rera.db"
_lock = threading.Lock()
_etag = None


def _url() -> str:
    store = TOKEN.split("_")[3].lower()   # vercel_blob_rw_<store>_<secret>
    return f"https://{store}.private.blob.vercel-storage.com/{NAME}?cache=0"


def load() -> None:
    """Bring this copy up to date with the saved forms."""
    if TOKEN:
        with _lock:
            _load()


def _load() -> None:
    global _etag
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if _etag:
        headers["If-None-Match"] = _etag
    try:
        with urllib.request.urlopen(urllib.request.Request(_url(), headers=headers), timeout=30) as answer:
            data, etag = answer.read(), answer.headers.get("ETag")
    except urllib.error.HTTPError as exc:
        if exc.code in (304, 404):   # unchanged, or nothing saved yet
            return
        raise
    if etag and etag == _etag:
        return
    fd, path = tempfile.mkstemp(dir=config.DATA_ROOT)
    with os.fdopen(fd, "wb") as out:
        out.write(data)
    os.replace(path, config.DB_PATH)
    _etag = etag


def add(read_db: Path, answer: dict, job_id: str) -> None:
    """Add one form, just read into a database of its own, to the saved ones.

    The newest saved copy is fetched first, so forms other copies of the app
    added meanwhile are kept."""
    global _etag
    from vercel.blob import sync as blob
    with _lock:
        _load()
        fd, path = tempfile.mkstemp(dir=config.DATA_ROOT)
        os.close(fd)
        try:
            source, copy = sqlite3.connect(config.DB_PATH), sqlite3.connect(path)
            source.backup(copy)
            source.close()
            copy.close()
            answer["run_id"] = merge(read_db, Path(path), answer["document_id"])
            with storage.connect(Path(path)) as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS upload_answers (job_id TEXT PRIMARY KEY, answer TEXT)")
                conn.execute("INSERT OR REPLACE INTO upload_answers VALUES (?, ?)", (job_id, json.dumps(answer)))
            blob.put_blob(NAME, Path(path).read_bytes(), access="private", allow_overwrite=True,
                          content_type="application/octet-stream", cache_control_max_age=60)
            os.replace(path, config.DB_PATH)
            _etag = None
        finally:
            if os.path.exists(path):
                os.unlink(path)


_OF_A_RUN = ("pages", "form3_analyses", "fields", "warnings", "model_calls")


def merge(source: Path, target: Path, document_id: str) -> int:
    """Copy one document and its reading; an earlier reading of the same file
    is replaced. Returns the number the reading got."""
    with storage.connect(source) as old, storage.connect(target) as new:
        for table in _OF_A_RUN + ("runs",):
            new.execute(f"DELETE FROM {table} WHERE document_id=?", (document_id,))
        new.execute("DELETE FROM documents WHERE id=?", (document_id,))

        def copy(table: str, where: str, value, **changed) -> int:
            last = 0
            for row in old.execute(f"SELECT * FROM {table} WHERE {where}=?", (value,)).fetchall():
                kept = {k: row[k] for k in row.keys() if k != "id" or table == "documents"} | changed
                last = new.execute(
                    f"INSERT INTO {table} ({', '.join(kept)}) VALUES ({', '.join('?' * len(kept))})",
                    tuple(kept.values())).lastrowid
            return last

        copy("documents", "id", document_id)
        run = old.execute("SELECT max(id) FROM runs WHERE document_id=?", (document_id,)).fetchone()[0]
        number = copy("runs", "id", run)
        for table in _OF_A_RUN:
            copy(table, "run_id", run, run_id=number)
        return number
