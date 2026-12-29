"""How this project runs the Codex CLI, for reading certificates and for the chatbot.

Text from an uploaded PDF reaches these calls, so they get nothing to act with:
no shell, no browser, no web, no connected apps and none of the user's own Codex
settings (which may hold private connections). Only the ChatGPT login is used.
"""
from __future__ import annotations

_OFF = ("shell_tool", "unified_exec", "browser_use", "browser_use_external",
        "computer_use", "in_app_browser", "apps", "image_generation")

CODEX_ISOLATION = [
    "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
    "--sandbox", "read-only", "-c", "approval_policy=never", "-c", 'web_search="disabled"',
    *[arg for feature in _OFF for arg in ("--disable", feature)],
]
