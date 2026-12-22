"""PDF + manifest ingestion: validate files, capture metadata, assign IDs.

A manifest (see the supplied `manifest.json` format) lists expected
documents with filename, sha256, size and a project/type hint. Ingestion
here only *validates* that assertion against the actual bytes; it never
treats the hint as extracted document content (see DEV-4 risk R13).
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pymupdf


class IngestionError(ValueError):
    """Raised when a supplied file fails basic validation."""


@dataclass
class ManifestEntry:
    filename: str
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    document_type_hint: Optional[str] = None
    expected_sha256: Optional[str] = None
    expected_size_bytes: Optional[int] = None
    expected_page_count: Optional[int] = None


@dataclass
class IngestedDocument:
    id: str
    filename: str
    filepath: str
    sha256: str
    size_bytes: int
    page_count: int
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    manifest_type_hint: Optional[str] = None
    manifest_matched: bool = False
    warnings: list[str] = field(default_factory=list)
    ingested_at: str = ""
    status: str = "ingested"

    def as_row(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "filepath": self.filepath,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "project_id": self.project_id,
            "project_name": self.project_name,
            "manifest_type_hint": self.manifest_type_hint,
            "manifest_matched": int(self.manifest_matched),
            "page_count": self.page_count,
            "ingested_at": self.ingested_at,
            "status": self.status,
        }


def load_manifest(manifest_path: Path) -> dict[str, ManifestEntry]:
    """Load a manifest.json and index entries by filename.

    Supports the supplied dataset's manifest shape:
    {"documents": [{"filename": ..., "sha256": ..., "project_id": ...}, ...]}
    """
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries: dict[str, ManifestEntry] = {}
    for row in data.get("documents", []):
        entry = ManifestEntry(
            filename=row["filename"],
            project_id=row.get("project_id"),
            project_name=row.get("project_name"),
            document_type_hint=row.get("document_type_hint"),
            expected_sha256=row.get("sha256"),
            expected_size_bytes=row.get("size_bytes"),
            expected_page_count=row.get("page_count"),
        )
        entries[entry.filename] = entry
    return entries


def sha256_of_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def generate_document_id(sha256: str) -> str:
    """Deterministic, content-addressed document ID.

    Re-ingesting the same bytes resolves to the same ID instead of minting
    a new UUID every time; a short random suffix on first ingestion is not
    needed for a local PoC.
    """
    return f"doc_{sha256[:24]}"


def ingest_pdf(
    filepath: Path,
    manifest_entries: Optional[dict[str, ManifestEntry]] = None,
) -> IngestedDocument:
    """Validate a single PDF and build its ingestion record.

    Raises IngestionError for structurally invalid input (missing file,
    not a PDF, unreadable/encrypted). Manifest mismatches are recorded as
    warnings, not hard failures, mirroring the architecture notes:
    "a 'complete listing' is a caller assertion ... not automatically
    verified."
    """
    filepath = Path(filepath)
    if not filepath.exists() or not filepath.is_file():
        raise IngestionError(f"File not found: {filepath}")
    if filepath.suffix.lower() != ".pdf":
        raise IngestionError(f"Not a PDF file: {filepath}")

    sha256, size_bytes = sha256_of_file(filepath)

    try:
        doc = pymupdf.open(str(filepath))
    except Exception as exc:  # pymupdf raises its own exception types
        raise IngestionError(f"Unreadable/encrypted PDF: {exc}") from exc

    if doc.is_encrypted:
        doc.close()
        raise IngestionError("Encrypted PDF is not supported in this PoC")

    page_count = doc.page_count
    doc.close()

    warnings: list[str] = []
    entry = (manifest_entries or {}).get(filepath.name)
    project_id = project_name = type_hint = None
    manifest_matched = False

    if entry is not None:
        project_id = entry.project_id
        project_name = entry.project_name
        type_hint = entry.document_type_hint
        manifest_matched = True
        if entry.expected_sha256 and entry.expected_sha256 != sha256:
            warnings.append(
                f"sha256 mismatch vs manifest: expected {entry.expected_sha256}, got {sha256}"
            )
        if entry.expected_size_bytes and entry.expected_size_bytes != size_bytes:
            warnings.append(
                f"size mismatch vs manifest: expected {entry.expected_size_bytes}, got {size_bytes}"
            )
        if entry.expected_page_count and entry.expected_page_count != page_count:
            warnings.append(
                f"page_count mismatch vs manifest: expected {entry.expected_page_count}, got {page_count}"
            )
    else:
        warnings.append("No matching manifest entry for this filename")

    return IngestedDocument(
        id=generate_document_id(sha256),
        filename=filepath.name,
        filepath=str(filepath),
        sha256=sha256,
        size_bytes=size_bytes,
        page_count=page_count,
        project_id=project_id,
        project_name=project_name,
        manifest_type_hint=type_hint,
        manifest_matched=manifest_matched,
        warnings=warnings,
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
