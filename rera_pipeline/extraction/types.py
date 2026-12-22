"""Shared dataclasses for rule-based extraction results."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExtractedField:
    field_name: str
    value: Optional[str]
    raw_text: Optional[str]
    page_number: Optional[int]
    confidence: Optional[float]
    method: str  # regex | keyword | label_value
    evidence_snippet: Optional[str]
    status: str = "found"  # found | ambiguous | not_found

    def as_row(self, document_id: str, run_id: int) -> dict:
        return {
            "document_id": document_id,
            "run_id": run_id,
            "field_name": self.field_name,
            "value": self.value,
            "raw_text": self.raw_text,
            "page_number": self.page_number,
            "confidence": self.confidence,
            "method": self.method,
            "evidence_snippet": self.evidence_snippet,
            "status": self.status,
        }


@dataclass
class ExtractionWarning:
    page_number: Optional[int]
    code: str
    message: str

    def as_row(self, document_id: str, run_id: int) -> dict:
        return {
            "document_id": document_id,
            "run_id": run_id,
            "page_number": self.page_number,
            "code": self.code,
            "message": self.message,
        }


@dataclass
class PageRecord:
    """Minimal view of one OCR'd/native page, as extraction modules see it."""
    page_number: int
    text: str
    mean_confidence: Optional[float]
    method: str  # native | ocr | blank | failed
