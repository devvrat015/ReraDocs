"""Stage 3: phrasing via LLM (instructor + litellm, or the Codex CLI). The
only stage that calls a model — and only reached once Stage 1 (retrieval)
and Stage 2 (compute) have already produced a fully determined, reliable
`ComputedAnswer`. This module never decides *what* the answer is; it only
turns already-correct facts into one or two sentences, constrained to the
narrow `PhrasedAnswer` schema (see schema.py for why it's that narrow).

Model/provider is configurable without code changes via `CHATBOT_MODEL`
(litellm model string, e.g. "gpt-4o-mini" or "anthropic/claude-haiku-4-5"),
per DEV-28. litellm reads the matching API key (e.g. OPENAI_API_KEY) from
the environment itself — never pass or log a literal key here.

A `codex-cli/<model>` value (e.g. "codex-cli/gpt-6.1-sol") instead routes
through the locally installed OpenAI Codex CLI's own ChatGPT-account
login (`codex login status`) rather than litellm, so phrasing works with
no billed API key at all — at the cost of several extra seconds of
per-call latency and ~10k+ tokens of agent-scaffolding overhead counted
against that ChatGPT plan's usage, since `codex exec` always spins up a
full sandboxed coding-agent turn rather than a plain chat completion.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import instructor
import litellm
from pydantic import BaseModel

from .. import claude_code
from ..codex import CODEX_ISOLATION
from .compute import ComputedAnswer
from .schema import PhrasedAnswer

CODEX_CLI_PREFIX = "codex-cli/"
DEFAULT_MODEL = os.environ.get("CHATBOT_MODEL", "codex-cli/gpt-6.1-sol")

SYSTEM_PROMPT = (
    "You phrase answers for a RERA Form 3 chatbot. You are given a label, "
    "a value, its basis (reported directly in the document, or calculated "
    "from reported figures), one or more citations (project, snapshot "
    "date, source page, confidence), and any qualifications. Restate "
    "these facts in one or two sentences. Name the project and the "
    "snapshot/reporting date. State explicitly whether the figure is "
    "reported or calculated. Include every supplied qualification "
    "verbatim in meaning. Never invent, round, convert, or alter any "
    "number — use exactly the values given to you, and never state a "
    "number that was not supplied."
)


@dataclass
class LLMCallResult:
    """Everything needed both to show an answer and to log the call
    (DEV-28: provider/model/purpose/tokens/latency/cost/validation-status).
    """
    phrased: BaseModel
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    latency_ms: float
    cost_usd: Optional[float]


MONEY_FIELDS = {
    "gross_withdrawable", "amount_withdrawn", "net_withdrawable",
    "balance_cost_to_complete", "balance_receivables_sold", "estimated_unsold_proceeds",
    "estimated_total_receivables", "deposit_amount", "bank_deposits", "bank_withdrawals",
    "bank_closing_balance", "unsold_ready_reckoner_rate",
}
MONEY_UNIT_FIELDS = {"consideration", "received", "balance"}
PERCENT_FIELDS = {"percent_completion", "deposit_rule_percent"}


def rupees(value: str) -> str:
    """'405680968' -> 'Rs. 40,56,80,968'. Anything not a plain number is kept."""
    plain = value.replace(",", "").strip()
    match = re.fullmatch(r"(-?)(\d+)(\.\d+)?", plain)
    if not match:
        return value
    sign, whole, paise = match.groups()
    head, tail = whole[:-3], whole[-3:]
    head = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head)
    return f"₹{sign}{head + ',' if head else ''}{tail}{paise or ''}"


def _shown(value: Optional[str], field_name: str) -> Optional[str]:
    """A figure as it should be read out. `field_name` is a citation's."""
    if value is None:
        return None
    head, _, last = field_name.rpartition(".")
    if (field_name in MONEY_FIELDS or head.startswith("subtotal_") or head == "total_cost"
            or (head.startswith(("sold_rows", "unsold_rows")) and last in MONEY_UNIT_FIELDS)):
        return rupees(value)
    if field_name in PERCENT_FIELDS and not value.endswith("%"):
        return f"{value}%"
    return value


def _build_user_prompt(question: str, answer: ComputedAnswer) -> str:
    # Plain Python `None` must never leak into the prompt as the literal
    # text "None" — found live when a document's snapshot date genuinely
    # wasn't extracted and the model dutifully repeated "as of snapshot
    # None" back, because that's exactly what the prompt said.
    citations_text = "\n".join(
        f"- {c.label} = {_shown(c.value, c.field_name)} (project={c.project_name}, "
        f"snapshot={c.snapshot_date or 'not stated in this document'}, "
        f"status={c.status}, "
        f"confidence={f'{c.confidence:.2f}' if c.confidence is not None else 'not scored'}, "
        f"source_page={c.source_page})"
        for c in answer.citations
    ) or "none"
    qualifications_text = "\n".join(f"- {q}" for q in answer.qualifications) or "none"
    unit = f" {answer.unit}" if answer.unit else ""
    field_name = answer.citations[0].field_name if answer.citations else ""
    return (
        f"Question: {question}\n\n"
        f"Label: {answer.label}\n"
        f"Value: {_shown(answer.value, field_name)}{unit}\n"
        f"Basis: {answer.basis}\n\n"
        f"Citations:\n{citations_text}\n\n"
        f"Qualifications:\n{qualifications_text}"
    )


def _provider_from_model(model: str) -> str:
    # litellm model strings are "provider/model" (e.g. "anthropic/claude-...")
    # or a bare OpenAI model name with no prefix at all.
    return model.split("/", 1)[0] if "/" in model else "openai"


_schema_paths: dict[str, str] = {}


def _schema_path(response_model: type[BaseModel]) -> str:
    """The response model's JSON schema on disk, written once: `codex exec
    --output-schema` takes a file path."""
    if response_model.__name__ not in _schema_paths:
        schema = response_model.model_json_schema()
        schema["additionalProperties"] = False
        fd, path = tempfile.mkstemp(suffix=".json", prefix="chat_schema_")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(schema, f)
        _schema_paths[response_model.__name__] = path
    return _schema_paths[response_model.__name__]


def _call_codex(system: str, user: str, response_model: type[BaseModel], model: str,
                timeout: int = 80) -> LLMCallResult:
    """Get a `response_model` via the locally installed Codex CLI's ChatGPT-account
    login instead of litellm, for when no billed API key is available.
    `model` is the full "codex-cli/<id>" string (kept as-is for logging);
    only the part after the prefix is passed to `codex exec -m`.
    """
    bare_model = model[len(CODEX_CLI_PREFIX):]
    prompt = (
        f"{system}\n\n{user}\n\n"
        "Respond with only the JSON object matching the required schema."
    )

    out_fd, out_path = tempfile.mkstemp(suffix=".json", prefix="phrased_answer_")
    os.close(out_fd)
    try:
        start = time.monotonic()
        proc = subprocess.run(
            [
                "codex", "exec", *CODEX_ISOLATION,
                "-c", "model_reasoning_effort=low",
                "-m", bare_model,
                "--output-schema", _schema_path(response_model),
                "-o", out_path,
                "--json",
                "-",
            ],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,   # the shared link drops a request after about 100 s
            cwd=tempfile.gettempdir(),
        )
        latency_ms = (time.monotonic() - start) * 1000

        if proc.returncode != 0:
            raise RuntimeError(
                f"codex exec exited {proc.returncode}: {(proc.stdout + proc.stderr).strip()[-2000:]}"
            )

        with open(out_path, "r", encoding="utf-8") as f:
            phrased = response_model.model_validate_json(f.read())

        input_tokens = output_tokens = cached_tokens = 0
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
                input_tokens = int(usage.get("input_tokens", 0) or 0)
                output_tokens = int(usage.get("output_tokens", 0) or 0)
                cached_tokens = int(usage.get("cached_input_tokens", 0) or 0)
    finally:
        try:
            os.remove(out_path)
        except OSError:
            pass

    return LLMCallResult(
        phrased=phrased,
        provider="codex-cli",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        latency_ms=latency_ms,
        cost_usd=0.0,
    )


def _call_claude(system: str, user: str, response_model: type[BaseModel], timeout: int) -> LLMCallResult:
    """The same call through Claude Code, while Codex has no allowance left."""
    schema = json.loads(Path(_schema_path(response_model)).read_text(encoding="utf-8"))
    answer = claude_code.ask(user, schema, system, "low", timeout=timeout)
    return LLMCallResult(
        phrased=response_model.model_validate(answer.data), provider="claude-code",
        model=f"claude-code/{claude_code.MODEL}", input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens, cached_tokens=answer.cached_tokens,
        latency_ms=answer.latency_ms, cost_usd=0.0)


def phrase_answer(
    question: str, answer: ComputedAnswer, model: Optional[str] = None,
) -> LLMCallResult:
    """Call the LLM to phrase `answer` for `question`. Raises on failure —
    the caller (pipeline.py) decides how to turn that into a chat response.
    """
    return call_llm(SYSTEM_PROMPT, _build_user_prompt(question, answer), PhrasedAnswer, model)


def call_llm(system: str, user: str, response_model: type[BaseModel],
             model: Optional[str] = None, timeout: int = 80) -> LLMCallResult:
    """One LLM call that must return a `response_model`. Raises on failure."""
    model = model or DEFAULT_MODEL
    if model.startswith(CODEX_CLI_PREFIX):
        if not claude_code.codex_is_out():
            try:
                return _call_codex(system, user, response_model, model, timeout)
            except RuntimeError as exc:
                if not claude_code.codex_limited(str(exc)) or not claude_code.available():
                    raise
        return _call_claude(system, user, response_model, timeout)

    client = instructor.from_litellm(litellm.completion)

    start = time.monotonic()
    phrased, completion = client.chat.completions.create_with_completion(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_model=response_model,
    )
    latency_ms = (time.monotonic() - start) * 1000

    usage = getattr(completion, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = int(getattr(details, "cached_tokens", 0) or 0) if details else 0

    try:
        cost_usd = litellm.completion_cost(completion_response=completion)
    except Exception:
        cost_usd = None

    return LLMCallResult(
        phrased=phrased,
        provider=_provider_from_model(model),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )
