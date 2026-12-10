"""Current TabPFN as an extra baseline on the post-cutoff suite (the main table uses TabPFN v2, package 2.0.9).

    .venv-tabpfn/bin/python bench/tabpfn_latest.py

Runs in its own environment (.venv-tabpfn: latest `tabpfn` package, CPU torch) so the main environment and its
recorded results are untouched. Same splits and preprocessing (z-score + one-hot fitted on the 32 rows) as every
other baseline. Records three methods per task/split: `tabpfn_latest` (full test set), `tabpfn_latest@sub` (the
200-row subsample of the direct baseline, splits 0-2) and `tabpfn_latest@rest` (the test rows outside that
subsample, as in distill.py). The package version and checkpoint name are stored in every record.
The model weights need a one-time licence acceptance at Prior Labs (TABPFN_TOKEN or an interactive login).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from datasets import blind, load, split  # noqa: E402
from direct import subsample_idx  # noqa: E402

from wspml.prep import Preprocessor  # noqa: E402

RESULTS = HERE / "results" / "results.jsonl"
DATASETS = ["rain_tomorrow", "pm25_tomorrow", "gust_tomorrow", "cooldown_tomorrow", "ozone_tomorrow",
            "waves_tomorrow", "river_tomorrow", "quake_felt", "hn_popular", "fx_control"]
SPLITS, DIRECT_SPLITS, N_TRAIN = [0, 1, 2, 3, 4], [0, 1, 2], 32


def scores(y01, p1) -> dict:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    pred = (p1 > 0.5).astype(int)
    return {"accuracy": float(np.mean(pred == y01)), "balanced_accuracy": float(balanced_accuracy_score(y01, pred)),
            "roc_auc": float(roc_auc_score(y01, p1))}


def main():
    from tabpfn import TabPFNClassifier
    done = {(r["dataset"], r["split"], r["method"]) for r in map(json.loads, RESULTS.read_text().splitlines())}
    pkg = version("tabpfn")
    for name in DATASETS:
        base = load(name)
        for ds in (base, blind(base)):
            for sp in SPLITS:
                if (ds.name, sp, "tabpfn_latest") in done:
                    continue
                Xtr, Xte, ytr, yte = split(ds, sp, N_TRAIN)
                classes = sorted(ytr.astype(str).unique())
                y01 = (np.asarray(ytr.astype(str)) == classes[1]).astype(int)
                yt = (np.asarray(yte.astype(str)) == classes[1]).astype(int)
                prep = Preprocessor().fit(Xtr)
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = TabPFNClassifier(device="cpu", random_state=sp).fit(prep.transform(Xtr), y01)
                    p1 = m.predict_proba(prep.transform(Xte))[:, 1]
                ckpt = str(getattr(m, "model_path", "") or "")
                meta = {"suite": "fresh", "dataset": ds.name, "split": sp, "n_train": len(Xtr),
                        "package_version": pkg, "checkpoint": Path(ckpt).name if ckpt else None}
                rows = [{**meta, "n_test": len(Xte), "method": "tabpfn_latest", **scores(yt, p1),
                         "seconds": time.time() - t0}]
                if sp in DIRECT_SPLITS:
                    sub = subsample_idx(len(Xte), sp)
                    rest = np.setdiff1d(np.arange(len(Xte)), sub)
                    rows.append({**meta, "n_test": len(sub), "method": "tabpfn_latest@sub", **scores(yt[sub], p1[sub])})
                    rows.append({**meta, "n_test": len(rest), "method": "tabpfn_latest@rest", **scores(yt[rest], p1[rest])})
                with RESULTS.open("a") as f:
                    f.write("".join(json.dumps(r) + "\n" for r in rows))
                print(f"  {ds.name:22s} split {sp} tabpfn_latest AUC {rows[0]['roc_auc']:.4f}  ({rows[0]['seconds']:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    main()
