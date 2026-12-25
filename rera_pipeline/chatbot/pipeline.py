"""Orchestrates the three chatbot stages into one `ChatResponse` (DEV-28).

    Stage 1 (retrieval.py)  -- scope + fetch, no LLM
    Stage 2 (compute.py)    -- arithmetic + reliability gate, no LLM
    Stage 3 (respond.py)    -- phrasing only, the one LLM call

A question only ever reaches Stage 3 if Stage 1 found it in-scope AND
Stage 2 found the data reliable. Every LLM call this module makes is
logged to `model_calls` (provider/model/purpose/tokens/latency/cost/
validation-status) regardless of whether it succeeds.
"""
from __future__ import annotations

import datetime
import sqlite3
from typing import Optional

from .. import storage
from . import compute, respond
from .compute import ComputedAnswer, Unreliable
from .retrieval import (
    FieldData, FieldMatch, ProjectMatch, fetch_field_for_project,
    fetch_units_for_project, retrieve,
)
from .schema import AnswerableResponse, ChatResponse, FieldCitation, OutOfScopeResponse, UnreliableResponse

LOWEST_WORDS = {"lowest", "least", "minimum", "min"}


def _comparison_mode(question: str) -> str:
    lowered = question.lower()
    if any(w in lowered for w in LOWEST_WORDS):
        return "lowest"
    return "highest"  # default — covers "compare"/"rank" with no explicit direction


def _fetch_for_comparison(
    conn: sqlite3.Connection, field_match: FieldMatch, projects: list[ProjectMatch],
) -> list[FieldData]:
    results: list[FieldData] = []
    for project in projects:
        data = fetch_field_for_project(conn, project.project_id, project.project_name, field_match)
        if data is not None:
            results.append(data)
    return results


def _citations_from_answer(answer: ComputedAnswer) -> list[FieldCitation]:
    return [
        FieldCitation(
            field_name=c.field_name, label=c.label, value=c.value, status=c.status,
            confidence=c.confidence, source_page=c.source_page, document_id=c.document_id,
            project_id=c.project_id, project_name=c.project_name,
            snapshot_date=c.snapshot_date, basis=answer.basis,
        )
        for c in answer.citations
    ]


def _log_call(
    conn: sqlite3.Connection, *, purpose: str, provider: str, model: str,
    question: str, validation_status: str,
    input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
    cached_tokens: Optional[int] = None, latency_ms: Optional[float] = None,
    cost_usd: Optional[float] = None,
) -> None:
    storage.insert_model_call(conn, {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": purpose, "provider": provider, "model": model, "question": question,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "cached_tokens": cached_tokens, "latency_ms": latency_ms, "cost_usd": cost_usd,
        "validation_status": validation_status,
    })
    conn.commit()


def answer_question(
    question: str, conn: sqlite3.Connection, model: Optional[str] = None,
    project_id: Optional[str] = None,
) -> ChatResponse:
    """Run all three stages for one question. Never raises for an LLM
    failure — that becomes an UnreliableResponse, same as any other
    reliability-gate failure, just caught one stage later.

    `project_id`: the Studio UI's "current project" selector, used only
    as a fallback default when the question itself names no project —
    see `retrieval.retrieve`.
    """
    result = retrieve(question, conn, default_project_id=project_id)
    if not result.in_scope:
        if result.multi_field_labels:
            return OutOfScopeResponse(
                reason=(
                    "This question names multiple fields "
                    f"({', '.join(result.multi_field_labels)}). Ask about "
                    "one field at a time so each answer can be grounded "
                    "and cited correctly."
                )
            )
        return OutOfScopeResponse(
            reason="The question didn't match a known Form 3 field and/or project."
        )

    computed: ComputedAnswer | Unreliable

    if result.unit_query is not None:
        project = result.projects[0]  # guaranteed by `in_scope`
        unit_data = fetch_units_for_project(conn, project.project_id, project.project_name)
        if unit_data is None:
            computed = Unreliable(
                f"No Form 3 analysis is available for {project.project_name}."
            )
        elif result.unit_query.kind == "lookup":
            computed = compute.unit_lookup(unit_data, result.unit_query)
        else:
            computed = compute.aggregate_units(unit_data, result.unit_query)
        return _finish(conn, question, computed, model)

    field_match = result.field
    assert field_match is not None  # guaranteed by `in_scope`

    if result.is_comparison:
        projects = result.projects or [
            ProjectMatch(row["project_id"], row["project_name"])
            for row in storage.list_projects(conn)
        ]
        all_data = _fetch_for_comparison(conn, field_match, projects)
        computed = compute.compare_across_projects(all_data, _comparison_mode(question))
    else:
        project = result.projects[0]
        data = fetch_field_for_project(conn, project.project_id, project.project_name, field_match)
        if data is None:
            computed = Unreliable(
                f"No Form 3 analysis is available for {project.project_name}."
            )
        else:
            computed = compute.single_value(data)

    return _finish(conn, question, computed, model)


def _finish(
    conn: sqlite3.Connection, question: str,
    computed: ComputedAnswer | Unreliable, model: Optional[str],
) -> ChatResponse:
    """Stage 3 + logging, shared by the scalar-field and unit paths."""
    if isinstance(computed, Unreliable):
        return UnreliableResponse(reason=computed.reason)

    try:
        call = respond.phrase_answer(question, computed, model=model)
    except Exception as exc:
        _log_call(
            conn, purpose="chat_phrasing", provider="unknown",
            model=model or respond.DEFAULT_MODEL, question=question,
            validation_status="error",
        )
        return UnreliableResponse(
            reason=f"The data was reliable, but generating a phrased answer failed: {exc}"
        )

    _log_call(
        conn, purpose="chat_phrasing", provider=call.provider, model=call.model,
        question=question, validation_status="ok",
        input_tokens=call.input_tokens, output_tokens=call.output_tokens,
        cached_tokens=call.cached_tokens, latency_ms=call.latency_ms, cost_usd=call.cost_usd,
    )

    return AnswerableResponse(
        answer=call.phrased.answer_text,
        citations=_citations_from_answer(computed),
        qualifications=computed.qualifications,
    )
