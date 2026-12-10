"""FeatLLM-style baseline: the LLM writes rules once, a linear model weighs them, prediction needs no LLM.

    python bench/featllm.py [--datasets ...] [--splits 0 1 2 3 4] [--jobs 3]

Following the idea of FeatLLM (Han et al., ICML 2024; arXiv 2404.09491), in a single-step variant: the model reads the
task description and the 32 training rows and writes, as one Python function, 4-8 binary rules per class (conditions on
raw columns that are evidence for that class). The rules become 0/1 features; an L2 logistic regression (C=1) is
fitted on the 32 rows. Three independent calls (training rows shuffled differently) form an ensemble whose
probabilities are averaged. Three calls cost about as much as one WSP brew, so the comparison is at a similar budget.

Differences from the original FeatLLM, stated in the paper: one prompt writes rules and code together (the original
asks for rules, then for code), the linear model is a plain logistic regression, and the ensemble has 3 members.

Isolation: every call is `claude -p` with no tools and no MCP servers, from a temporary folder outside any repository.
The generated code runs through wspml's sandbox (static check, no network, rlimits). Usage-limit errors stop the run
and record nothing for the unfinished task; member code is cached in bench/results/featllm/, so a re-run reuses it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from datasets import blind, load, split  # noqa: E402
from direct import UsageLimit, _ask, _fmt, subsample_idx  # noqa: E402
from run import SUITES, done_keys, record, score  # noqa: E402

from wspml.sandbox import run_guarded  # noqa: E402

CODE = HERE / "results" / "featllm"
MEMBERS, ATTEMPTS = 3, 3
STOP = threading.Event()

RUNNER = '''import pandas as pd
from rules import rules
for part in ("train", "test"):
    df = pd.read_csv(part + ".csv")
    f = rules(df)
    f = f.astype(float).fillna(0.0)
    f.to_csv("feat_" + part + ".csv", index=False)
'''


def make_prompt(description: str, Xtr: pd.DataFrame, ytr: pd.Series, classes: list[str], seed: int,
                target: str = "target") -> str:
    train = Xtr.copy()
    train[target] = ytr.values
    train = train.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cols = ", ".join(f"`{c}`" for c in Xtr.columns)
    return (
        f"Task: {description}\n\nThe target column is `{target}`, with classes {classes}.\n\n"
        f"Labelled training rows ({len(train)}):\n```csv\n{_fmt(train)}```\n\n"
        "Using any relevant knowledge and these rows, write 4 to 8 rules for each class: simple conditions on the "
        "columns that are evidence for that class. Implement them as one Python function:\n\n"
        "```python\nimport numpy as np\nimport pandas as pd\n\ndef rules(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = pd.DataFrame(index=df.index)\n"
        "    out[\"<class>__<short_rule_name>\"] = (<condition on df columns>).astype(int)\n"
        "    ...\n    return out\n```\n\n"
        f"`df` has exactly these columns, with raw (unscaled) values as shown: {cols}. Values may be missing. "
        "Use only numpy and pandas; do not fit anything. Reply with only one ```python code block.")


def extract_code(text: str) -> str | None:
    m = re.findall(r"```python\s*\n(.*?)```", text, re.S)
    return m[-1] if m and "def rules" in m[-1] else None


def features(code: str, Xtr: pd.DataFrame, Xte: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]] | str:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "rules.py").write_text(code)
        (d / "runner.py").write_text(RUNNER)
        Xtr.to_csv(d / "train.csv", index=False)
        Xte.to_csv(d / "test.csv", index=False)
        r = run_guarded("runner.py", d, timeout=120, extra_sources=[d / "rules.py"])
        if not r.ok:
            return f"{r.reason}\n{r.stderr[-1500:]}"
        Ftr, Fte = pd.read_csv(d / "feat_train.csv"), pd.read_csv(d / "feat_test.csv")
    if list(Ftr.columns) != list(Fte.columns) or len(Ftr) != len(Xtr) or len(Fte) != len(Xte):
        return "rules() returned inconsistent shapes"
    keep = [c for c in Ftr.columns if Ftr[c].nunique() > 1]  # a rule constant on the 32 rows carries no weight
    if not keep:
        return "every rule is constant on the training rows"
    return Ftr[keep].to_numpy(float), Fte[keep].to_numpy(float), keep


def member(ds, sp: int, k: int, Xtr, ytr, Xte, classes, model: str) -> tuple[np.ndarray, float, int]:
    """P(classes[1]) on Xte from member k; the code is cached so a re-run never pays twice for a finished member."""
    from sklearn.linear_model import LogisticRegression
    CODE.mkdir(parents=True, exist_ok=True)
    path, meta = CODE / f"{ds.name}-s{sp}-m{k}.py", CODE / f"{ds.name}-s{sp}-m{k}.json"
    cost = 0.0
    if path.exists():
        cost = json.loads(meta.read_text())["cost_usd"]
        res = features(path.read_text(), Xtr, Xte)
        if isinstance(res, str):
            raise RuntimeError(f"cached member {path.name} no longer runs: {res}")
    else:
        prompt = make_prompt(ds.description, Xtr, ytr, classes, seed=100 * sp + k)
        res, errors = None, []
        for attempt in range(ATTEMPTS):
            text, c = _ask(prompt, model, "high")
            cost += c
            code = extract_code(text)
            res = features(code, Xtr, Xte) if code else "no ```python block with def rules"
            if not isinstance(res, str):
                break
            errors.append(res[:300])
        else:
            raise RuntimeError(f"{ds.name} s{sp} m{k}: no usable rules after {ATTEMPTS} attempts: {errors}")
        path.write_text(code)
        meta.write_text(json.dumps({"cost_usd": cost, "attempts": attempt + 1, "errors": errors}))
    Ftr, Fte, names = res
    y = (np.asarray(ytr.astype(str)) == classes[1]).astype(int)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(Ftr, y)
    return lr.predict_proba(Fte)[:, 1], cost, len(names)


def task(ds, sp: int, cfg: dict, done: set, model: str) -> None:
    if STOP.is_set() or ("fresh", ds.name, sp, "featllm") in done:
        return
    Xtr, Xte, ytr, yte = split(ds, sp, cfg["n_train"])
    classes = sorted(ytr.astype(str).unique())
    t0 = time.time()
    ps, cost, n_rules = [], 0.0, []
    for k in range(MEMBERS):
        p, c, n = member(ds, sp, k, Xtr, ytr, Xte, classes, model)
        ps.append(p)
        cost += c
        n_rules.append(n)
    p1 = np.mean(ps, axis=0)
    proba = np.column_stack([1 - p1, p1])
    common = {"suite": "fresh", "dataset": ds.name, "split": sp, "n_train": len(Xtr)}
    record({**common, "n_test": len(Xte), "method": "featllm",
            **score("classification", yte.astype(str), np.array(classes)[(p1 > 0.5).astype(int)], proba),
            "cost_usd": cost, "seconds": time.time() - t0, "members": MEMBERS, "rules_used": n_rules})
    if sp in cfg["direct_splits"]:
        idx = subsample_idx(len(Xte), sp)
        ys = yte.astype(str).iloc[idx]
        record({**common, "n_test": len(idx), "method": "featllm@sub",
                **score("classification", ys, np.array(classes)[(p1[idx] > 0.5).astype(int)], proba[idx])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--splits", nargs="*", type=int)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--model", default="claude-opus-5-5")
    args = ap.parse_args()
    cfg = SUITES["fresh"]
    done = done_keys()
    jobs = []
    splits = args.splits if args.splits is not None else cfg["splits"]
    for sp in splits:  # split-major order: splits 0-2 (the ones with direct predictions) finish first
        for name in args.datasets or cfg["datasets"]:
            base = load(name)
            jobs += [(base, sp), (blind(base), sp)]

    def run(job):
        ds, sp = job
        try:
            task(ds, sp, cfg, done, args.model)
        except UsageLimit as e:
            STOP.set()
            print(f"  USAGE LIMIT on {ds.name} split {sp}, stopping: {e}", flush=True)
        except Exception:  # noqa: BLE001
            print(f"  featllm failed on {ds.name} split {sp}:\n{traceback.format_exc()}", flush=True)

    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(run, jobs))
    if STOP.is_set():
        sys.exit(75)


if __name__ == "__main__":
    main()
