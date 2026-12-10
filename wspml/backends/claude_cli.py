"""Backend that drives the Claude Code CLI (`claude -p`) as the weight-writing agent.

The agent gets Read/Write/Edit inside the workspace and only these shell commands:
``python try.py``, ``python check.py``, ``python explore.py``, ``ls``, ``head``, ``wc``.
Reading the harness folder (validation data, budget) is denied explicitly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def clean_env(python_bin: str) -> dict:
    """Env for nested `claude` runs: drop inherited session variables (e.g. from the desktop app) that would
    hijack the child's own login. ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN are kept as explicit credentials."""
    keep = {"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"}
    env = {k: v for k, v in os.environ.items()
           if not ((k == "CLAUDECODE" or k.startswith("CLAUDE_") or k.startswith("ANTHROPIC_")) and k not in keep)}
    env["PATH"] = str(Path(python_bin).parent) + os.pathsep + env.get("PATH", "")
    env.pop("VIRTUAL_ENV", None)
    return env


class ClaudeCLIBackend:
    name = "cli"

    def run(self, workspace: Path, harness: Path, prompt: str, model: str, max_usd: float,
            timeout_s: float, log=print, effort: str | None = "high") -> dict:
        allowed = ["Bash(python try.py)", "Bash(python check.py)", "Bash(python explore.py)",
                   "Bash(ls:*)", "Bash(head:*)", "Bash(wc:*)"]
        # the CLI's shell sometimes starts outside the workspace and refuses to cd; allow absolute paths too
        allowed += [f"Bash(python {workspace}/{s}.py)" for s in ("try", "check", "explore")]
        denied = [f"Read({harness}/**)", f"Grep({harness}/**)", f"Glob({harness}/**)", "WebFetch", "WebSearch", "Task"]
        args = ["claude", "-p", prompt, "--model", model,
                "--output-format", "stream-json", "--verbose",
                "--tools", "Read,Write,Edit,Bash,Glob,Grep",
                "--allowedTools", *allowed,
                "--disallowedTools", *denied,
                "--permission-mode", "acceptEdits",
                "--no-session-persistence",
                "--strict-mcp-config",  # no MCP servers (browser etc.) from the user's own configuration
                "--max-budget-usd", str(max_usd)]
        if effort:
            args += ["--effort", effort]
        transcript = open(workspace.parent / "transcript.jsonl", "w")
        env = clean_env(sys.executable)
        p = subprocess.Popen(args, cwd=workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        killed = {"v": False}

        def _kill():
            killed["v"] = True
            p.terminate()

        timer = threading.Timer(timeout_s, _kill)
        timer.start()
        cost, turns, err = None, 0, None
        t0 = time.time()
        try:
            for line in p.stdout:
                transcript.write(line)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "assistant":
                    turns += 1
                    for c in msg.get("message", {}).get("content", []):
                        if c.get("type") == "text" and c.get("text", "").strip():
                            log(f"[{time.time() - t0:5.0f}s] opus: {c['text'].strip()[:300]}")
                        elif c.get("type") == "tool_use":
                            inp = c.get("input", {})
                            what = inp.get("command") or inp.get("file_path") or ""
                            log(f"[{time.time() - t0:5.0f}s]   {c.get('name')} {str(what)[:100]}")
                elif msg.get("type") == "user":
                    for c in msg.get("message", {}).get("content", []):
                        if c.get("type") == "tool_result":
                            text = c.get("content")
                            text = "".join(x.get("text", "") for x in text) if isinstance(text, list) else str(text)
                            for ln in text.splitlines():
                                if ln.startswith("@@SCORE"):
                                    log(f"[{time.time() - t0:5.0f}s]   {ln}")
                elif msg.get("type") == "result":
                    cost = msg.get("total_cost_usd")
                    if msg.get("is_error"):
                        err = f"{msg.get('subtype', '')}: {str(msg.get('result', ''))[:300]}"
            p.wait()
        finally:
            timer.cancel()
            transcript.close()
        stderr = p.stderr.read() if p.stderr else ""
        if killed["v"]:
            err = f"timed out after {timeout_s:.0f}s (best try so far is kept)"
        elif p.returncode != 0 and not err:
            err = f"claude exited with {p.returncode}: {stderr[-400:]}"
        return {"cost_usd": cost, "error": err, "turns": turns}
