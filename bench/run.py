"""Reproducible benchmark: WSP (LLM-written weights) vs standard baselines on identical splits and hidden test sets.

    python bench/run.py --suite pilot          # 32 training rows, 3 datasets (+ anonymised ablation)
    python bench/run.py --suite core           # full data (70/30), 9 datasets
    python bench/run.py --suite core --no-wsp  # baselines only (free)
    python bench/run.py --suite fresh          # post-cutoff data (bench/fresh.py), named vs blind, 32 rows

Results are appended to bench/results/results.jsonl (one row per dataset/split/method); finished rows are skipped
on re-runs, and brewed models are cached in bench/runs/models, so the script can be resumed.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from datasets import anonymize, blind, load, split  # noqa: E402
from direct import UsageLimit, is_usage_limit  # noqa: E402

from wspml import WSPClassifier, WSPRegressor  # noqa: E402
from wspml.finetune import finetune_mlp, random_like  # noqa: E402
from wspml.metrics import evaluate  # noqa: E402
from wspml.prep import Preprocessor  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "results.jsonl"
CURVES = HERE / "results" / "curves"
CIRCUITS = HERE / "results" / "circuits"
RUNS = HERE / "runs"
LOCK = threading.Lock()
STOP = threading.Event()  # set on the first usage-limit error: no new job starts, nothing partial is recorded

SUITES = {
    "pilot": {"datasets": ["pima", "credit_g", "blood"], "n_train": 32, "splits": [0, 1, 2, 3, 4], "anon_splits": [0, 1, 2], "blind_splits": [0, 1, 2],
              "max_tries": 10, "max_usd": 3.0},
    "core": {"datasets": ["iris", "wine", "breast_cancer", "pima", "blood", "credit_g", "banknote", "concrete", "diabetes_reg"],
             "n_train": None, "splits": [0], "anon_splits": [], "max_tries": 12, "max_usd": 4.0},
    # post-cutoff data (July-November 2026): memorisation impossible; named vs blind isolates domain knowledge
    "fresh": {"datasets": ["rain_tomorrow", "pm25_tomorrow", "gust_tomorrow", "cooldown_tomorrow", "ozone_tomorrow",
                           "waves_tomorrow", "river_tomorrow", "quake_felt", "hn_popular", "fx_control"],
              "n_train": 32, "splits": [0, 1, 2, 3, 4], "anon_splits": [], "blind_splits": [0, 1, 2, 3, 4],
              "max_tries": 10, "max_usd": 3.0, "direct_splits": [0, 1, 2]},
}
FT_EPOCHS, FT_LR = 200, 3e-3


def done_keys() -> set:
    if not RESULTS.exists():
        return set()
    keys = set()
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        keys.add((r["suite"], r["dataset"], r["split"], r["method"]))
    return keys


def record(row: dict) -> None:
    with LOCK:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS.open("a") as f:
            f.write(json.dumps(row) + "\n")
    v = row.get("accuracy", row.get("r2"))
    print(f"  {row['dataset']:<20} split {row['split']} {row['method']:<22} "
          f"{'acc' if 'accuracy' in row else 'R2'} {v:.4f}" + (f"  ${row['cost_usd']:.2f}" if row.get("cost_usd") else ""), flush=True)


def score(task, y_true, pred, proba=None) -> dict:
    from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
    if task == "classification":
        out = {"accuracy": float(np.mean(np.asarray(y_true) == np.asarray(pred))),
               "balanced_accuracy": float(balanced_accuracy_score(y_true, pred))}
        if proba is not None and proba.shape[1] == 2:
            try:
                out["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]))
            except ValueError:
                pass
        return out
    return {"r2": float(r2_score(y_true, pred)), "rmse": float(np.sqrt(np.mean((np.asarray(y_true) - pred) ** 2)))}


def baselines(ds, Xtr, Xte, ytr, yte, seed: int) -> dict[str, dict]:
    """All non-LLM methods on the same preprocessed matrices (z-score + one-hot fitted on train)."""
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from xgboost import XGBClassifier, XGBRegressor

    prep = Preprocessor().fit(Xtr)
    Ztr, Zte = prep.transform(Xtr), prep.transform(Xte)
    clf = ds.task == "classification"
    classes = np.unique(ytr) if clf else None
    yi = np.searchsorted(classes, ytr) if clf else np.asarray(ytr, float)
    models = {
        "trivial": DummyClassifier(strategy="most_frequent") if clf else DummyRegressor(),
        "logreg/ridge": LogisticRegression(max_iter=5000) if clf else RidgeCV(alphas=np.logspace(-3, 3, 13)),
        "random_forest": (RandomForestClassifier if clf else RandomForestRegressor)(n_estimators=300, random_state=seed, n_jobs=2),
        "xgboost": (XGBClassifier if clf else XGBRegressor)(n_estimators=300, random_state=seed, n_jobs=2, verbosity=0),
        "mlp_sklearn": (MLPClassifier if clf else MLPRegressor)(hidden_layer_sizes=(64,), max_iter=3000, random_state=seed),
    }
    out = {}
    for name, m in models.items():
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not clf and name == "mlp_sklearn":  # scale the target for the MLP
                mu, sd = yi.mean(), yi.std()
                m.fit(Ztr, (yi - mu) / sd)
                pred = m.predict(Zte) * sd + mu
                out[name] = score(ds.task, yte, pred)
            else:
                m.fit(Ztr, yi)
                if clf:
                    p = m.predict_proba(Zte)
                    out[name] = score(ds.task, yte, classes[p.argmax(1)], p)
                else:
                    out[name] = score(ds.task, yte, m.predict(Zte))
        out[name]["seconds"] = time.time() - t0
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if clf:
                m = TabPFNClassifier(device="cpu", random_state=seed)
                m.fit(Ztr, yi)
                p = m.predict_proba(Zte)
                out["tabpfn_v2"] = score(ds.task, yte, classes[p.argmax(1)], p)
            else:
                m = TabPFNRegressor(device="cpu", random_state=seed)
                m.fit(Ztr, yi)
                out["tabpfn_v2"] = score(ds.task, yte, m.predict(Zte))
        out["tabpfn_v2"]["seconds"] = time.time() - t0
    except Exception as e:  # noqa: BLE001
        print(f"  tabpfn failed on {ds.name}: {e}")
    return out


def wsp_runs(suite: str, ds, sp: int, Xtr, Xte, ytr, yte, cfg: dict, done: set, model: str,
             brew_root: Path = RUNS / "brews") -> None:
    """Brew (or reload) the WSP model, then warm-start vs random-init fine-tuning on the same architecture."""
    key = f"{suite}-{ds.name}-s{sp}"
    path = RUNS / "models" / f"{key}.npz"
    Est = WSPClassifier if ds.task == "classification" else WSPRegressor
    if path.exists():
        est = Est.load(path)
    elif (suite, ds.name, sp, "wsp") in done:
        return
    else:
        log = RUNS / "logs" / f"{key}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        est = Est(model=model, max_tries=cfg["max_tries"], max_usd=cfg["max_usd"], timeout_min=35,
                  workdir=str(brew_root), random_state=sp, log_file=str(log))
        print(f"  brewing {key} (log: {log})", flush=True)
        try:
            est.fit(Xtr, ytr, description=ds.description)
        except RuntimeError as e:
            if is_usage_limit(str(e)):
                raise UsageLimit(str(e)) from e
            raise
        if is_usage_limit(est.brew_.get("error")):
            # a brew cut short by the usage limit is not a valid run: keep nothing, so a re-run brews it again
            raise UsageLimit(f"{key}: {est.brew_['error']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        est.save(path)
        cdir = CIRCUITS / key
        cdir.mkdir(parents=True, exist_ok=True)
        brew_dir = Path(est.brew_["workspace"]).parent
        for src, dst in [(brew_dir / "best_build.py", "build.py"), (brew_dir / "workspace" / "CIRCUIT.md", "CIRCUIT.md"),
                         (brew_dir / "result.json", "result.json")]:
            if src.exists():
                (cdir / dst).write_text(src.read_text())
        (cdir / "explain.txt").write_text(est.explain())

    b = est.brew_
    common = {"suite": suite, "dataset": ds.name, "split": sp, "n_train": len(Xtr), "n_test": len(Xte)}
    if (suite, ds.name, sp, "wsp") not in done:
        p = est.predict_proba(Xte) if ds.task == "classification" else None
        record({**common, "method": "wsp", **score(ds.task, yte, est.predict(Xte), p),
                "cost_usd": b.get("cost_usd"), "seconds": b.get("seconds"), "tries": len(b.get("tries", [])),
                "best_try": b.get("best_try"), "params": est.net_.n_params, "arch": est.net_.sizes, "act": est.net_.act,
                "small_data": b.get("small_data"), "error": b.get("error")})

    # warm start vs random init, same architecture and optimiser
    if (suite, ds.name, sp, "wsp+finetune") in done and (suite, ds.name, sp, "same_arch_random+adam") in done:
        return
    Ztr, Zte = est._z(Xtr), est._z(Xte)
    ytr_i, yte_i = est._encode_y_known(ytr), est._encode_y_known(yte)
    curves = {}
    for name, init in [("wsp+finetune", est.net_), ("same_arch_random+adam", random_like(est.net_, seed=sp))]:
        net, hist = finetune_mlp(init, Ztr, ytr_i, ds.task, epochs=FT_EPOCHS, lr=FT_LR, X_val=Zte, y_val=yte_i, seed=sp)
        curves[name] = hist
        m = evaluate(net, Zte, yte_i, ds.task, est.spec_["n_out"])
        if ds.task == "classification":
            from sklearn.metrics import balanced_accuracy_score
            pred = net.forward(Zte).argmax(1)
            res = {"accuracy": m["accuracy"], "balanced_accuracy": float(balanced_accuracy_score(yte_i, pred))}
        else:
            res = {"r2": m["r2"], "rmse": m["rmse"]}
        record({**common, "method": name, **res, "epochs": FT_EPOCHS})
    CURVES.mkdir(parents=True, exist_ok=True)
    (CURVES / f"{key}.json").write_text(json.dumps(curves))


def direct_runs(suite: str, ds, sp: int, Xtr, Xte, ytr, yte, done: set, model: str) -> None:
    """LLM-predicts-directly baseline, plus WSP and TabPFN re-scored on the very same test subsample."""
    from direct import predict, subsample_idx
    if all((suite, ds.name, sp, m) in done for m in ("llm_direct", "wsp@sub", "tabpfn@sub")):
        return
    idx = subsample_idx(len(Xte), sp)
    Xs, ys = Xte.iloc[idx].reset_index(drop=True), yte.iloc[idx].reset_index(drop=True)
    classes = sorted(ytr.astype(str).unique())
    common = {"suite": suite, "dataset": ds.name, "split": sp, "n_train": len(Xtr), "n_test": len(Xs)}
    if (suite, ds.name, sp, "llm_direct") not in done:
        t0 = time.time()
        p1, cost = predict(ds.description, Xtr, ytr.astype(str), Xs, classes, model=model)
        proba = np.column_stack([1 - p1, p1])
        record({**common, "method": "llm_direct", **score(ds.task, ys, np.array(classes)[(p1 > 0.5).astype(int)], proba),
                "cost_usd": cost, "seconds": time.time() - t0})
    path = RUNS / "models" / f"{suite}-{ds.name}-s{sp}.npz"
    if (suite, ds.name, sp, "wsp@sub") not in done and path.exists():
        est = WSPClassifier.load(path)
        record({**common, "method": "wsp@sub", **score(ds.task, ys, est.predict(Xs), est.predict_proba(Xs))})
    if (suite, ds.name, sp, "tabpfn@sub") not in done:
        from tabpfn import TabPFNClassifier
        prep = Preprocessor().fit(Xtr)
        yi = np.searchsorted(classes, ytr.astype(str))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = TabPFNClassifier(device="cpu", random_state=sp).fit(prep.transform(Xtr), yi)
            p = m.predict_proba(prep.transform(Xs))
        record({**common, "method": "tabpfn@sub", **score(ds.task, ys, np.array(classes)[p.argmax(1)], p)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--no-wsp", action="store_true")
    ap.add_argument("--jobs", type=int, default=3, help="parallel brews")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--brew-root", default=str(RUNS / "brews"),
                    help="where brew workspaces go; outside any git repo keeps the agent away from repo context")
    args = ap.parse_args()
    cfg = SUITES[args.suite]
    done = done_keys()
    jobs = []
    for name in args.datasets or cfg["datasets"]:
        base = load(name)
        variants = [(base, cfg["splits"])] + ([(anonymize(base), cfg["anon_splits"])] if cfg["anon_splits"] else [])
        variants += [(blind(base), cfg["blind_splits"])] if cfg.get("blind_splits") else []
        for ds, splits in variants:
            for sp in splits:
                Xtr, Xte, ytr, yte = split(ds, sp, cfg["n_train"])
                if not all((args.suite, ds.name, sp, m) in done for m in ("trivial", "xgboost")):
                    print(f"[baselines] {ds.name} split {sp}: train {len(Xtr)}, test {len(Xte)}", flush=True)
                    for m, r in baselines(ds, Xtr, Xte, ytr, yte, sp).items():
                        if (args.suite, ds.name, sp, m) not in done:
                            record({"suite": args.suite, "dataset": ds.name, "split": sp, "n_train": len(Xtr),
                                    "n_test": len(Xte), "method": m, **r})
                if not args.no_wsp:
                    jobs.append((ds, sp, Xtr, Xte, ytr, yte))

    def run(job):
        ds, sp, Xtr, Xte, ytr, yte = job
        if STOP.is_set():
            return
        try:
            wsp_runs(args.suite, ds, sp, Xtr, Xte, ytr, yte, cfg, done, args.model, Path(args.brew_root))
            if sp in cfg.get("direct_splits", []):
                direct_runs(args.suite, ds, sp, Xtr, Xte, ytr, yte, done, args.model)
        except UsageLimit as e:
            STOP.set()
            print(f"  USAGE LIMIT on {ds.name} split {sp}, stopping the run: {e}", flush=True)
        except Exception:  # noqa: BLE001
            print(f"  WSP failed on {ds.name} split {sp}:\n{traceback.format_exc()}", flush=True)

    if jobs:
        print(f"[wsp] {len(jobs)} brews, {args.jobs} in parallel", flush=True)
        with ThreadPoolExecutor(args.jobs) as ex:
            list(ex.map(run, jobs))
    if STOP.is_set():
        sys.exit(75)  # EX_TEMPFAIL: resumable, re-run after the limit resets


if __name__ == "__main__":
    main()
