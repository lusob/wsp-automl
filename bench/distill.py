"""Distillation baseline: a small model trained on the LLM's direct predictions, so prediction needs no LLM.

    python bench/distill.py        # needs bench/results/direct_preds.jsonl (python bench/recover_direct.py)

For each task, variant (named/blind) and split with direct predictions (splits 0-2), the student is trained on the
32 labelled rows (true labels) plus the 200 test-subsample rows that the LLM labelled (soft labels: each row enters
twice, as positive with weight p and as negative with weight 1-p). The 200 rows then leave the test set: every method
below is scored on the remaining test rows only ("@rest"), which no method has seen.

Students (both fixed before looking at any result; the logistic one is the primary):
- distill_lr:  L2 logistic regression (C=1) on the z-score + one-hot features;
- distill_rf:  random forest (300 trees) on the same features.
On the same rows: WSP (the cached model), TabPFN v2 (refitted on the 32 rows, as in the main table) and the
FeatLLM-style ensemble (from its cached rule code, when all three members exist).
The student costs what the direct predictions cost (~$0.27 per split), comparable to one WSP brew (~$0.38).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from datasets import blind, load, split  # noqa: E402
from run import RUNS, SUITES, done_keys, record, score  # noqa: E402

from wspml import WSPClassifier  # noqa: E402
from wspml.prep import Preprocessor  # noqa: E402

PREDS = HERE / "results" / "direct_preds.jsonl"


def soft_fit(model, Z, y01, p_soft, Zs):
    """Fit on hard labels (rows of Z) plus soft-labelled rows (Zs, p_soft) via duplicated, weighted rows."""
    X = np.vstack([Z, Zs, Zs])
    y = np.concatenate([y01, np.ones(len(Zs)), np.zeros(len(Zs))])
    w = np.concatenate([np.ones(len(Z)), p_soft, 1 - p_soft])
    return model.fit(X, y.astype(int), sample_weight=w)


def featllm_proba(ds, sp, Xtr, ytr, Xte, classes):
    from featllm import CODE, MEMBERS, features
    from sklearn.linear_model import LogisticRegression
    ps = []
    for k in range(MEMBERS):
        path = CODE / f"{ds.name}-s{sp}-m{k}.py"
        if not path.exists():
            return None
        Ftr, Fte, _ = features(path.read_text(), Xtr, Xte)
        y = (np.asarray(ytr.astype(str)) == classes[1]).astype(int)
        ps.append(LogisticRegression(C=1.0, max_iter=5000).fit(Ftr, y).predict_proba(Fte)[:, 1])
    return np.mean(ps, axis=0)


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from tabpfn import TabPFNClassifier

    preds = {(r["dataset"], r["split"]): r for r in map(json.loads, PREDS.read_text().splitlines())}
    cfg = SUITES["fresh"]
    done = done_keys()
    for name in cfg["datasets"]:
        base = load(name)
        for ds in (base, blind(base)):
            for sp in cfg["direct_splits"]:
                rec = preds.get((ds.name, sp))
                if rec is None:
                    print(f"  no direct predictions for {ds.name} split {sp}; skipped")
                    continue
                Xtr, Xte, ytr, yte = split(ds, sp, cfg["n_train"])
                classes = sorted(ytr.astype(str).unique())
                assert rec["positive"] == classes[1]
                sub = np.array(rec["test_idx"])
                rest = np.setdiff1d(np.arange(len(Xte)), sub)
                Xs, Xr, yr = Xte.iloc[sub], Xte.iloc[rest], yte.astype(str).iloc[rest]
                common = {"suite": "fresh", "dataset": ds.name, "split": sp, "n_train": len(Xtr), "n_test": len(rest)}
                prep = Preprocessor().fit(Xtr)
                Ztr, Zs, Zr = prep.transform(Xtr), prep.transform(Xs), prep.transform(Xr)
                y01 = (np.asarray(ytr.astype(str)) == classes[1]).astype(int)
                p_soft = np.array(rec["p"])
                out = {}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out["distill_lr@rest"] = soft_fit(LogisticRegression(C=1.0, max_iter=5000), Ztr, y01, p_soft, Zs) \
                        .predict_proba(Zr)[:, 1]
                    out["distill_rf@rest"] = soft_fit(RandomForestClassifier(n_estimators=300, random_state=sp, n_jobs=2),
                                                      Ztr, y01, p_soft, Zs).predict_proba(Zr)[:, 1]
                    if ("fresh", ds.name, sp, "tabpfn_v2@rest") not in done:
                        m = TabPFNClassifier(device="cpu", random_state=sp).fit(Ztr, y01)
                        out["tabpfn_v2@rest"] = m.predict_proba(Zr)[:, 1]
                model_path = RUNS / "models" / f"fresh-{ds.name}-s{sp}.npz"
                if model_path.exists():
                    est = WSPClassifier.load(model_path)
                    pw = est.predict_proba(Xr)
                    out["wsp@rest"] = pw[:, list(est.classes_).index(classes[1])] if hasattr(est, "classes_") else pw[:, 1]
                pf = featllm_proba(ds, sp, Xtr, ytr, Xr, classes)
                if pf is not None:
                    out["featllm@rest"] = pf
                for method, p1 in out.items():
                    if ("fresh", ds.name, sp, method) in done:
                        continue
                    proba = np.column_stack([1 - p1, p1])
                    record({**common, "method": method,
                            **score("classification", yr, np.array(classes)[(p1 > 0.5).astype(int)], proba)})


if __name__ == "__main__":
    main()
