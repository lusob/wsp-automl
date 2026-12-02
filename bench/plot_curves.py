"""Warm start vs random init: mean test metric per epoch over all brews of a suite -> bench/results/warmstart_<suite>.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
suite = sys.argv[1] if len(sys.argv) > 1 else "pilot"
files = sorted((HERE / "results" / "curves").glob(f"{suite}-*.json"))
series = {"wsp+finetune": [], "same_arch_random+adam": []}
for f in files:
    if "_anon" in f.name or "concrete" in f.name or "diabetes_reg" in f.name:
        continue  # classification, real descriptions only (metric = accuracy)
    c = json.loads(f.read_text())
    for k in series:
        series[k].append({r["epoch"]: r["val_metric"] for r in c[k]})
if not series["wsp+finetune"]:
    sys.exit("no curves")
epochs = sorted(series["wsp+finetune"][0])
fig, ax = plt.subplots(figsize=(6, 3.6))
for k, label, color in [("wsp+finetune", "init = LLM-written weights", "#2a6fdb"),
                        ("same_arch_random+adam", "init = random (same architecture)", "#999999")]:
    m = np.array([[s[e] for e in epochs] for s in series[k]])
    ax.plot(epochs, m.mean(0), marker="o", ms=3, label=label, color=color)
    ax.fill_between(epochs, m.mean(0) - m.std(0) / np.sqrt(len(m)), m.mean(0) + m.std(0) / np.sqrt(len(m)), color=color, alpha=0.15)
ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("Adam epochs (lr 3e-3)")
ax.set_ylabel("test accuracy (mean ± s.e.)")
ax.set_title(f"Warm start vs random init — {suite}, {len(series['wsp+finetune'])} runs", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
out = HERE / "results" / f"warmstart_{suite}.png"
fig.savefig(out, dpi=130)
print(out)
