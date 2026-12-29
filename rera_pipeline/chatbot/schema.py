"""Pydantic response contract for the Form 3 chatbot (DEV-28).

Two separate schemas live here, deliberately not one:

1. `ChatResponse` (a discriminated union on `mode`) is the public API
   contract — what `POST /api/chat` actually returns.
2. `PhrasedAnswer` is the much narrower schema the LLM itself is asked
   to fill in (respond.py). Project name, snapshot date, the actual
   value, its source page, and whether it's reported-vs-calculated are
   all already known with certainty by the time Stage 3 runs — our own
   retrieval/computation code determined them, not the model. Only the
   natural-language phrasing is the model's job. Letting the LLM also
   emit those metadata fields would mean trusting it not to contradict
   data we already have for certain, for no benefit.
"""
from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field


class FieldCitation(BaseModel):
    """One piece of evidence an answer is grounded in."""
    field_name: str
    label: str
    value: Optional[str] = None
    status: str
    # None where the source has no per-field confidence to report — an
    # Annexure-A Table C row cell, as opposed to an extracted `Value`.
    confidence: Optional[float] = None
    source_page: Optional[int] = None
    document_id: str
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    snapshot_date: Optional[str] = None
    basis: Literal["reported", "calculated"] = "reported"


class AnswerableResponse(BaseModel):
    mode: Literal["answerable"] = "answerable"
    answer: str
    citations: list[FieldCitation] = Field(default_factory=list)
    qualifications: list[str] = Field(default_factory=list)


class UnreliableResponse(BaseModel):
    mode: Literal["unreliable"] = "unreliable"
    label: str = "Unreliable"       # what the reader is shown: why there is no answer
    message: str = "I don't know this reliably from the available Form 3 data."
    reason: str


class OutOfScopeResponse(BaseModel):
    mode: Literal["out_of_scope"] = "out_of_scope"
    message: str = "That falls outside Form 3, so I can't answer it from this dataset."
    reason: str


ChatResponse = Union[AnswerableResponse, UnreliableResponse, OutOfScopeResponse]


class PhrasedAnswer(BaseModel):
    """The *only* thing Stage 3 (the LLM) is asked to produce.

    `answer_text` must restate the given facts, never introduce a
    number not present in the facts it was handed. `respond.py`'s
    system prompt says this explicitly, and this schema's narrowness is
    the second line of defense — there's no field here for the model to
    put a number of its own invention into.
    """
    answer_text: str = Field(
        description="One or two sentences answering the question using only "
                    "the supplied facts. Must name the project and the "
                    "snapshot/reporting date. State whether each cited figure "
                    "is a value reported directly in the document or one "
                    "calculated from reported figures. Include any supplied "
                    "qualifications (e.g. projects excluded from a comparison "
                    "due to unreliable data) explicitly. Never state a number "
                    "that was not supplied."
    )
