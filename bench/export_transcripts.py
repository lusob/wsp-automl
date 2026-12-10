"""Copy the agent transcript of every brew behind a reported result into bench/results/transcripts/ for release.

    python bench/export_transcripts.py

One gzipped JSON-lines file per brew, named like its circuit folder (e.g. fresh-quake_felt-s0.jsonl.gz), taken from
the brew whose id is recorded in bench/results/circuits/<key>/result.json. Superseded brews are exported too, under
their `superseded-` name, for the audit. Local paths are replaced: the repository root by `<repo>`, the brew root
by `<brews>` and the home directory by `~`. The output of a tool call that reached the home directory or Claude's
settings and memory, or that lists the contents of the home directory, is replaced by a redaction note: in early runs
a few agents, looking for their workspace, listed the home directory. The tool calls themselves are kept. The FeatLLM-style rule code is already in bench/results/featllm/.
"""

from __future__ import annotations

import gzip
import re
import json
import os
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent.resolve()
CIRCUITS = HERE / "results" / "circuits"
OUT = HERE / "results" / "transcripts"
ROOTS = [HERE / "runs" / "brews", Path.home() / ".cache" / "wspml" / "brews"]


REDACTED = "[redacted for release: output of a command that looked outside the brew workspace]"
# Commands that reach the home directory or Claude's own settings and memory.
OUTSIDE = re.compile(r"(?:^|[\s'\"=(])(?:~(?:/|\s|$)|\$HOME\b|/home/)|\.claude/")
# Names in the home directory (an agent's listing of it is redacted); workspace-like names do not count.
HOME_NAMES = {n for n in (os.listdir(Path.home()) if Path.home().is_dir() else [])
              if len(n) > 3 and n not in {"data", "bench", "projects", "workspace"}}


WORKSPACE_FILES = re.compile(r"\b(?:try|lib|check|explore|build)\.py\b|\btrain\.csv\b|\bBRIEF\.md\b")


def keep(tool: dict, result: str) -> bool:
    """Keep the result of this tool call in the released transcript?"""
    inp = tool.get("input", {})
    target = str(inp.get("command") or inp.get("file_path") or inp.get("path") or inp.get("pattern") or "")
    for root in [*ROOTS, REPO]:  # the brew roots and the repository are not "outside"
        target = target.replace(str(root.resolve()), "<root>").replace(str(root), "<root>")
    if OUTSIDE.search(target):
        return False
    if re.search(r"(?:^|[;&|]\s*)ls\b", target) and result.count("\n") >= 4 and not WORKSPACE_FILES.search(re.sub(r"(?m)^.*No such file.*$", "", result)):
        return False  # a listing, but not of the workspace
    tokens = set(re.split(r"[\s/]+", result))
    return len(tokens & HOME_NAMES) < 5


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


def scrub(text: str) -> str:
    """Redact results of tool calls that could show anything outside the workspace; replace local paths."""
    records = []
    for line in text.splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    tools = {}
    for m in records:
        if m.get("type") == "assistant":
            for c in m.get("message", {}).get("content", []):
                if c.get("type") == "tool_use":
                    tools[c["id"]] = c
    for m in records:
        content = m.get("message", {}).get("content", []) if m.get("type") == "user" else []
        for c in content if isinstance(content, list) else []:
            if c.get("type") == "tool_result" and not keep(tools.get(c.get("tool_use_id"), {}), text_of(c.get("content"))):
                c["content"] = REDACTED
                m.pop("tool_use_result", None)  # the CLI keeps a raw copy of the result here too
    text = "\n".join(json.dumps(m, ensure_ascii=False) for m in records) + "\n"
    for root in ROOTS:
        text = text.replace(str(root.resolve()), "<brews>")
    return text.replace(str(REPO), "<repo>").replace(str(Path.home()), "~")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n, missing = 0, []
    for res in sorted(CIRCUITS.glob("*/result.json")):
        key, brew = res.parent.name, json.loads(res.read_text())["brew_id"]
        src = next((r / brew / "transcript.jsonl" for r in ROOTS if (r / brew / "transcript.jsonl").exists()), None)
        if src is None:
            missing.append(key)
            continue
        with gzip.open(OUT / f"{key}.jsonl.gz", "wt", compresslevel=9) as f:
            f.write(scrub(src.read_text()))
        n += 1
    print(f"exported {n} transcripts to {OUT}" + (f"; missing: {missing}" if missing else ""))
    os.system(f"du -sh {OUT}")


if __name__ == "__main__":
    main()
