"""Claude Code as the stand-in for Codex when the ChatGPT plan has no allowance left.

For the owner's own computer only, signed in with their own Claude plan:
Anthropic's terms do not allow a personal plan to answer for other people, so a
shared server must not have this login. Without `claude` installed, or with
CLAUDE_FALLBACK=0, nothing changes: the Codex limit is reported as before.

As with Codex, text from an uploaded PDF reaches these calls, so they get no
tools, no connected apps, no skills and none of the user's settings.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

MODEL = os.environ.get("CLAUDE_FALLBACK_MODEL", "claude-haiku-5-5")
CODEX_RETRY_S = 600     # after a Codex limit, how long before Codex is tried again
_codex_out_until = 0.0


class ClaudeLimit(RuntimeError):
    """The Claude plan has no allowance left either."""


@dataclass
class Answer:
    data: dict
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    latency_ms: float


def codex_limited(said: str) -> bool:
    """Whether Codex's own words say its limit is reached. Remembers it."""
    global _codex_out_until
    if "usage limit" not in said:
        return False
    _codex_out_until = time.monotonic() + CODEX_RETRY_S
    return True


def codex_is_out() -> bool:
    return available() and time.monotonic() < _codex_out_until


def _program() -> Optional[str]:
    found = shutil.which("claude")
    if found and found.lower().endswith(".cmd"):
        # npm's Windows wrapper spoils quotes in arguments: use what it starts.
        inside = Path(found).parent / "node_modules/@anthropic-ai/claude-code/bin/claude.exe"
        return str(inside) if inside.exists() else None
    return found


def available() -> bool:
    return os.environ.get("CLAUDE_FALLBACK", "1") != "0" and _program() is not None


def ask(prompt: str, schema: dict, system: str, effort: str = "low",
        images: Sequence[Path] = (), timeout: int = 300) -> Answer:
    """One call that must answer in the given JSON schema. Raises on failure."""
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.b64encode(Path(i).read_bytes()).decode()}} for i in images]
    content.append({"type": "text", "text": prompt})
    message = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
    # The plan login only: never a billed key that happens to be set.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDECODE")) or k == "CLAUDE_CODE_OAUTH_TOKEN"}
    env.update(CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_MAX_OUTPUT_TOKENS="64000")
    command = [_program(), "-p", "--model", MODEL, "--effort", effort, "--system-prompt", system,
               "--json-schema", json.dumps(schema), "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--disable-slash-commands", "--no-session-persistence",
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="claude_call_", ignore_cleanup_errors=True) as empty:
        done = subprocess.run(command, input=message + "\n", capture_output=True, text=True, encoding="utf-8",
                              timeout=timeout, cwd=empty, env=env)
    result = {}
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            result = event
    data = result.get("structured_output")
    if done.returncode or result.get("is_error") or not isinstance(data, dict):
        said = str(result.get("result") or done.stderr or done.stdout).strip()[-300:]
        if "limit" in said.lower():
            raise ClaudeLimit(f"The ChatGPT plan and the Claude plan have both reached their usage limit. {said}")
        raise RuntimeError(f"Claude Code did not answer: {said}")
    usage = result.get("usage") or {}
    cached = int(usage.get("cache_read_input_tokens") or 0)
    return Answer(data, int(usage.get("input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0) + cached,
                  int(usage.get("output_tokens") or 0), cached, (time.monotonic() - started) * 1000)
