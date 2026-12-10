"""Recover the per-row probabilities of the "LLM predicts directly" baseline from the saved `claude -p` sessions.

    python bench/recover_direct.py     # writes bench/results/direct_preds.jsonl

`run.py` stored only the scores of the direct baseline. Every call was a `claude -p` session in a temporary folder,
saved by the CLI under ~/.claude/projects/-tmp-tmp*/. This script rebuilds the exact prompts (`direct.prompts`),
finds the session whose prompt matches, parses its answer, and checks that the recovered probabilities reproduce
the ROC AUC recorded in results.jsonl. A record is written only if that check passes.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from datasets import blind, load, split  # noqa: E402
from direct import is_usage_limit, parse, prompts, subsample_idx  # noqa: E402
from run import RESULTS, SUITES  # noqa: E402

OUT = HERE / "results" / "direct_preds.jsonl"


def sessions() -> dict[str, list[tuple[str, str]]]:
    """prompt -> [(timestamp, answer text)] over all saved one-shot sessions."""
    found = defaultdict(list)
    for f in glob.glob(os.path.expanduser("~/.claude/projects/-tmp-tmp*/*.jsonl")):
        prompt, answer, ts = None, None, ""
        for line in open(f):
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("type") == "user" and prompt is None:
                c = m["message"]["content"]
                prompt = c if isinstance(c, str) else "".join(x.get("text", "") for x in c if isinstance(x, dict))
                ts = m.get("timestamp", "")
            elif m.get("type") == "assistant":
                for c in m["message"].get("content", []):
                    if c.get("type") == "text" and c["text"].strip():
                        answer = c["text"]
        if prompt and "Unlabelled rows" in prompt and answer and not is_usage_limit(answer):
            found[prompt].append((ts, answer))
    return found


def main():
    recorded = {}
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        if r["method"] == "llm_direct":
            recorded[(r["dataset"], r["split"])] = r["roc_auc"]
    S = sessions()
    cfg = SUITES["fresh"]
    out, bad = [], []
    for name in cfg["datasets"]:
        base = load(name)
        for ds in (base, blind(base)):
            for sp in cfg["direct_splits"]:
                if (ds.name, sp) not in recorded:
                    continue
                Xtr, Xte, ytr, yte = split(ds, sp, cfg["n_train"])
                idx = subsample_idx(len(Xte), sp)
                Xs, ys = Xte.iloc[idx].reset_index(drop=True), yte.iloc[idx].reset_index(drop=True)
                classes = sorted(ytr.astype(str).unique())
                probs, ok = [], True
                for s, chunk, prompt in prompts(ds.description, Xtr, ytr.astype(str), Xs, classes):
                    # the run used the first parseable answer; re-runs after a failure only redo failed records,
                    # so among parseable answers to the same prompt take the latest
                    cands = sorted((ts, p) for ts, a in S.get(prompt, []) if (p := parse(a, len(chunk))) is not None)
                    if not cands:
                        ok = False
                        break
                    probs += cands[-1][1]
                if not ok:
                    bad.append((ds.name, sp, "no session"))
                    continue
                p1 = np.clip(np.array(probs), 0, 1)
                auc = roc_auc_score((ys.astype(str) == classes[1]).astype(int), p1)
                if abs(auc - recorded[(ds.name, sp)]) > 1e-9:
                    bad.append((ds.name, sp, f"AUC {auc:.6f} != recorded {recorded[(ds.name, sp)]:.6f}"))
                    continue
                out.append({"dataset": ds.name, "split": sp, "test_idx": idx.tolist(), "positive": classes[1],
                            "p": [round(float(v), 6) for v in p1]})
    OUT.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"recovered {len(out)}/{len(recorded)} records -> {OUT}")
    for b in bad:
        print("  NOT recovered:", b)


if __name__ == "__main__":
    main()
