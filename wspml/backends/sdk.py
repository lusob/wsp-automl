"""Backend that runs the agent loop over the Anthropic Messages API (needs ANTHROPIC_API_KEY, `pip install anthropic`).

Tools exposed to the model: list_files, read_file, write_file (workspace only) and run (one of the
workspace commands). Cost is computed from token usage with Opus 5.5 list prices.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PRICES = {  # $/MTok: input, output, cache read, cache write (5 min)
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
}
COMMANDS = {"try": "try.py", "check": "check.py", "explore": "explore.py"}

TOOLS = [
    {"name": "list_files", "description": "List files in the workspace.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "read_file", "description": "Read a text file from the workspace (first 30000 chars).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}},
    {"name": "write_file", "description": "Create or overwrite a file in the workspace (e.g. build.py, explore.py, CIRCUIT.md).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"], "additionalProperties": False}},
    {"name": "run", "description": "Run a workspace command: 'try' (spends 1 evaluation), 'check' (free) or 'explore' (free).",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string", "enum": list(COMMANDS)}},
                      "required": ["command"], "additionalProperties": False}},
]


def _safe(ws: Path, rel: str) -> Path:
    p = (ws / rel).resolve()
    if ws.resolve() not in p.parents and p != ws.resolve():
        raise ValueError("path outside the workspace")
    return p


class AnthropicSDKBackend:
    name = "sdk"

    def __init__(self, client=None):
        self.client = client

    def _tool(self, ws: Path, name: str, inp: dict) -> str:
        if name == "list_files":
            return "\n".join(sorted(p.name for p in ws.iterdir()))
        if name == "read_file":
            return _safe(ws, inp["path"]).read_text()[:30000]
        if name == "write_file":
            p = _safe(ws, inp["path"])
            if p.name in {"lib.py", "try.py", "check.py", "spec.json"}:
                return "error: that file is provided by the harness and cannot be changed"
            p.write_text(inp["content"])
            return f"wrote {p.name} ({len(inp['content'])} chars)"
        if name == "run":
            r = subprocess.run([sys.executable, COMMANDS[inp["command"]]], cwd=ws, capture_output=True, text=True, timeout=600)
            return (r.stdout + ("\n" + r.stderr if r.stderr else ""))[-20000:]
        return f"unknown tool {name}"

    def run(self, workspace: Path, harness: Path, prompt: str, model: str, max_usd: float,
            timeout_s: float, log=print, effort: str | None = "high", max_turns: int = 80) -> dict:
        import time

        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic()
        price = PRICES.get(model, PRICES["claude-opus-5-5"])
        messages = [{"role": "user", "content": prompt + "\n\nUse the tools to read BRIEF.md and lib.py first."}]
        cost, t0, err, turns = 0.0, time.time(), None, 0
        while turns < max_turns:
            if cost >= max_usd:
                err = f"cost cap reached (${cost:.2f})"
                break
            if time.time() - t0 > timeout_s:
                err = "timed out"
                break
            kwargs = dict(model=model, max_tokens=32000, tools=TOOLS, messages=messages,
                          thinking={"type": "adaptive"}, cache_control={"type": "ephemeral"})
            if effort:
                kwargs["output_config"] = {"effort": effort}
            with self.client.messages.stream(**kwargs) as stream:
                resp = stream.get_final_message()
            turns += 1
            u = resp.usage
            cost += (u.input_tokens * price[0] + u.output_tokens * price[1]
                     + (getattr(u, "cache_read_input_tokens", 0) or 0) * price[2]
                     + (getattr(u, "cache_creation_input_tokens", 0) or 0) * price[3]) / 1e6
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    log(f"[{time.time() - t0:5.0f}s] opus: {b.text.strip()[:300]}")
            if resp.stop_reason == "refusal":
                err = "model refused"
                break
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":
                continue
            calls = [b for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason != "tool_use" or not calls:
                break
            results = []
            for c in calls:
                try:
                    out = self._tool(workspace, c.name, dict(c.input))
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
                    log(f"[{time.time() - t0:5.0f}s]   {c.name} {c.input.get('command') or c.input.get('path') or ''}")
                except Exception as e:  # noqa: BLE001
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": f"error: {e}", "is_error": True})
            messages.append({"role": "user", "content": results})
        return {"cost_usd": round(cost, 4), "error": err, "turns": turns}
