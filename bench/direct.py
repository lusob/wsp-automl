"""Baseline "LLM predicts directly": the same model reads the description and the 32 training rows, then gives a
probability for each test row (in-context learning, as in TabLLM / LLMTabBench / the ACL 2026 MALLM study).

It is evaluated on a fixed random subsample of the test set (200 rows per split, 50 per call) to bound the cost; the
benchmark also scores WSP and TabPFN on exactly the same rows, so the comparison is like for like.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
from wspml.backends.claude_cli import clean_env  # noqa: E402

N_SUB, BATCH = 200, 50


class UsageLimit(RuntimeError):
    """The backend refused because of a usage limit: stop the whole run, record nothing."""


def is_usage_limit(text: str | None) -> bool:
    t = (text or "").lower()
    return "hit your" in t or "usage limit" in t or "rate limit" in t


def subsample_idx(n_test: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(1000 + seed).choice(n_test, size=min(N_SUB, n_test), replace=False))


def _fmt(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format=lambda v: f"{v:.4g}")


def _ask(prompt: str, model: str, effort: str) -> tuple[str, float]:
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run(["claude", "-p", prompt, "--model", model, "--output-format", "json", "--tools", "",
                            "--effort", effort, "--max-budget-usd", "2", "--strict-mcp-config"],
                           cwd=d, env=clean_env(sys.executable), stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=900)
    out = json.loads(p.stdout)
    text = out.get("result", "")
    if out.get("is_error") or is_usage_limit(text):
        # A backend error (e.g. the usage limit) must abort the run, never be scored as a prediction.
        raise (UsageLimit if is_usage_limit(text) else RuntimeError)(f"claude backend error: {text[:200]}")
    return text, float(out.get("total_cost_usd") or 0.0)


def predict(description: str, Xtr: pd.DataFrame, ytr: pd.Series, Xte: pd.DataFrame, classes: list[str],
            target: str = "target", model: str = "claude-opus-5-5", effort: str = "high") -> tuple[np.ndarray, float]:
    """Return P(classes[1]) for every row of Xte, and the total cost in USD."""
    probs, cost = [], 0.0
    for s, chunk, prompt in prompts(description, Xtr, ytr, Xte, classes, target):
        for attempt in range(3):
            text, c = _ask(prompt, model, effort)
            cost += c
            p = parse(text, len(chunk))
            if p is not None:
                break
        else:
            # Unparseable after 3 attempts: abort so nothing is recorded and a re-run retries it. (A prior-filled
            # fallback here once let usage-limit failures be scored as AUC 0.5.)
            raise RuntimeError(f"no parseable prediction for rows {s}-{s + len(chunk)} after 3 attempts")
        probs += p
    return np.clip(np.array(probs), 0, 1), cost


def parse(text: str, n: int) -> list[float] | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        p = [float(v) for v in json.loads(m.group(0))["p"]]
        return p if len(p) == n else None
    except Exception:  # noqa: BLE001
        return None


def prompts(description: str, Xtr: pd.DataFrame, ytr: pd.Series, Xte: pd.DataFrame, classes: list[str],
            target: str = "target"):
    """Yield (offset, chunk, prompt) for every batch of test rows: exactly the prompts `predict` sends."""
    train = Xtr.copy()
    train[target] = ytr.values
    pos = classes[1]
    for s in range(0, len(Xte), BATCH):
        chunk = Xte.iloc[s:s + BATCH].reset_index(drop=True)
        prompt = (
            f"Task: {description}\n\nThe target column is `{target}`, with classes {classes}.\n\n"
            f"Labelled training rows ({len(train)}):\n```csv\n{_fmt(train)}```\n\n"
            f"Unlabelled rows ({len(chunk)}), in order:\n```csv\n{_fmt(chunk)}```\n\n"
            f"For each unlabelled row, estimate the probability that `{target}` is `{pos}`. Use the training rows and "
            f"any relevant knowledge. Do not write or run code. Reply with only a JSON object "
            f'{{"p": [ ... {len(chunk)} numbers between 0 and 1, in row order ... ]}}.')
        yield s, chunk, prompt
