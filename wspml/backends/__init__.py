"""LLM backends. Each runs an agentic session inside a prepared workspace and returns a summary dict:
``{"cost_usd": float | None, "error": str | None, "turns": int}``."""

from __future__ import annotations


def get_backend(name: str):
    if name == "cli":
        from .claude_cli import ClaudeCLIBackend
        return ClaudeCLIBackend()
    if name == "sdk":
        from .sdk import AnthropicSDKBackend
        return AnthropicSDKBackend()
    if name == "auto":
        import os
        import shutil
        if os.environ.get("ANTHROPIC_API_KEY"):
            return get_backend("sdk")
        if shutil.which("claude"):
            return get_backend("cli")
        raise RuntimeError("No LLM backend: install the `claude` CLI (and log in) or set ANTHROPIC_API_KEY")
    raise ValueError(f"unknown backend {name!r} (cli, sdk, auto)")
