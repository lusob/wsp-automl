"""Commands the LLM runs inside its workspace: ``python check.py``, ``python try.py``, ``python explore.py``.

- check   (free): runs build.py in the sandbox and validates weights.npz. No data is evaluated.
- explore (free): runs your explore.py (data analysis on train.csv) in the sandbox.
- try     (1 of the budget): runs build.py, evaluates on the validation split, snapshots the attempt.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate, per_example_loss
from .net import MLP
from .sandbox import run_guarded

PROVIDED = {"lib.py", "check.py", "try.py"}


def _llm_sources(ws: Path) -> list[Path]:
    return [p for p in ws.glob("*.py") if p.name not in PROVIDED]


def _run(ws: Path, script: str, timeout: float) -> bool:
    r = run_guarded(ws / script, ws, timeout=timeout, extra_sources=_llm_sources(ws))
    if r.stdout.strip():
        print(r.stdout.rstrip())
    if r.stderr.strip():
        print(r.stderr.rstrip()[-4000:], file=sys.stderr)
    if not r.ok:
        print(f"\n[{script} failed: {r.reason}]")
    return r.ok


def _load_net(ws: Path, cfg: dict) -> MLP | None:
    path = ws / "weights.npz"
    if not path.exists():
        print("weights.npz not found — build.py must call net.save()")
        return None
    try:
        net = MLP.load(path)
        net.validate(cfg["n_in"], cfg["n_out"], cfg["max_hidden"], cfg["max_layers"])
        return net
    except Exception as e:  # noqa: BLE001
        print(f"weights.npz is invalid: {e}")
        return None


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)


def report(net: MLP, cfg: dict, Xz: np.ndarray, y: np.ndarray, raw: pd.DataFrame, n_worst: int = 8) -> dict:
    task = cfg["task"]
    m = evaluate(net, Xz, y, task, cfg["n_out"] if task == "classification" else 0)
    if task == "classification":
        classes = cfg["classes"]
        maj = float(np.bincount(y, minlength=len(classes)).max() / len(y))
        print(f"accuracy {m['accuracy']:.4f} | balanced acc {m['balanced_accuracy']:.4f} | log loss {m['log_loss']:.4f} "
              f"| trivial (majority) accuracy {maj:.4f} | n={len(y)}")
        print("confusion matrix (rows = true, cols = predicted):")
        w = max(len(str(c)) for c in classes) + 2
        print(" " * w + "".join(f"{str(c)[:10]:>11}" for c in classes))
        for k, row in enumerate(m["confusion"]):
            print(f"{str(classes[k]):<{w}}" + "".join(f"{v:>11}" for v in row))
    else:
        base = float(np.sqrt(np.mean((y - cfg["y_train_mean"]) ** 2)))
        print(f"R2 {m['r2']:.4f} | RMSE {m['rmse']:.4g} | MAE {m['mae']:.4g} | trivial (train mean) RMSE {base:.4g} | n={len(y)}")

    loss, pred = per_example_loss(net, Xz, y, task)
    worst = np.argsort(-loss)[:n_worst]
    h0 = net.hidden(Xz)[0] if len(net.W) > 1 else None
    names0 = net.units[0] if net.units else {}
    print(f"\nworst {len(worst)} examples (raw features):")
    for i in worst:
        row = raw.iloc[i].to_dict()
        feats = ", ".join(f"{k}={_fmt(v)}" for k, v in row.items())
        if task == "classification":
            line = (f"- true {cfg['classes'][y[i]]} | pred {cfg['classes'][int(pred[i].argmax())]} "
                    f"| p(true) {pred[i][y[i]]:.3f} | {feats}")
        else:
            line = f"- true {_fmt(y[i])} | pred {_fmt(pred[i])} | {feats}"
        if h0 is not None:
            top = np.argsort(-np.abs(h0[i]))[:3]
            act = "; ".join(f"u{u}={h0[i, u]:.2f}" + (f" ({names0[u][:40]})" if u in names0 else "") for u in top if h0[i, u] != 0)
            if act:
                line += f"\n    strongest layer-1 units: {act}"
        print(line)
    return m


def main(cmd: str, harness: str, workspace: str | None = None) -> None:
    ws = Path(workspace) if workspace else Path.cwd()  # stubs pass their own folder, so any cwd works
    hz = Path(harness)
    cfg = json.loads((hz / "config.json").read_text())

    if cmd == "explore":
        if not (ws / "explore.py").exists():
            print("write explore.py first (pandas/numpy analysis of train.csv; print what you want to see)")
            sys.exit(1)
        sys.exit(0 if _run(ws, "explore.py", cfg["timeout_s"]) else 1)

    if not (ws / "build.py").exists():
        print("build.py not found")
        sys.exit(1)
    if cmd == "check":
        (ws / "weights.npz").unlink(missing_ok=True)
        ok = _run(ws, "build.py", cfg["timeout_s"])
        net = _load_net(ws, cfg) if ok else None
        if net is not None:
            print(f"OK: {' -> '.join(map(str, net.sizes))} ({net.act}), {net.n_params} parameters. (No evaluation was run — use try.py.)")
        sys.exit(0 if net is not None else 1)

    if cmd != "try":
        raise SystemExit(f"unknown command {cmd}")
    counter = hz / "tries_used"
    used = int(counter.read_text()) if counter.exists() else 0
    budget = cfg["budget"]
    if used >= budget:
        print(f"NO TRIES LEFT ({used}/{budget}). The harness keeps your best attempt; finish CIRCUIT.md.")
        sys.exit(1)
    (ws / "weights.npz").unlink(missing_ok=True)
    if not _run(ws, "build.py", cfg["timeout_s"]):
        print("(no try was spent)")
        sys.exit(1)
    net = _load_net(ws, cfg)
    if net is None:
        print("(no try was spent)")
        sys.exit(1)
    used += 1
    counter.write_text(str(used))

    val = np.load(hz / "val.npz")
    raw = pd.read_csv(hz / "val_raw.csv")
    print(f"=== try {used}/{budget} — validation split ===")
    m = report(net, cfg, val["Xz"], val["y"], raw)

    snap = hz / "tries" / f"{used:02d}"
    snap.mkdir(parents=True, exist_ok=True)
    shutil.copy(ws / "weights.npz", snap / "weights.npz")
    shutil.copy(ws / "build.py", snap / "build.py")
    (snap / "metrics.json").write_text(json.dumps(m))
    scores = []
    for d in sorted((hz / "tries").iterdir()):
        if (d / "metrics.json").exists():
            scores.append((json.loads((d / "metrics.json").read_text())["selection"], d.name))
    best = max(scores)
    key = "accuracy" if cfg["task"] == "classification" else "r2"
    print(f"\nbest so far: try {int(best[1])} (selection score {best[0]:.4f}). The harness keeps the best try automatically.")
    print("@@SCORE " + json.dumps({"try": used, "budget": budget, key: m[key], "selection": m["selection"]}))
