# wspml — AutoML by weight-space programming

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25068827.svg)](https://doi.org/10.5281/zenodo.25068827)

**An LLM (Claude Opus 5.5) looks at your table, designs a small MLP and *writes its weights by hand*, as a circuit of
thresholds, ANDs and scores — no gradient descent, no optimiser, no random search.** It is an AutoKeras-style tool in
which the LLM replaces both the architecture search and the optimiser.

```python
from wspml import WSPClassifier

clf = WSPClassifier(max_tries=12, max_usd=4)          # Opus may evaluate on validation at most 12 times
clf.fit(X_train, y_train, description="Predict whether a Pima woman tests positive for diabetes ...")
clf.score(X_test, y_test)
print(clf.explain())                                   # what every hidden unit computes, in the LLM's words
clf.save("pima.npz"); clf.to_onnx("pima.onnx")
tuned = clf.finetune(X_train, y_train, epochs=200)    # optional: Adam warm-started from the written weights
```

> **Status: research prototype.** Read the [benchmark](#benchmark) before using it for anything: on most tabular
> problems gradient-boosted trees and TabPFN are better, cheaper and faster. See the [honest assessment](#honest-assessment).

## How it works

1. **Profile.** `wspml.profile` turns the training split into a Markdown brief: column types, quantiles, class-conditional
   means, class shares per category, correlated pairs, example rows and your natural-language `description`.
2. **Brew.** An agent session (`claude -p`, or the Anthropic API) gets an isolated workspace with `BRIEF.md`, the training
   data, `lib.py` (helpers such as `lib.hinge(net, 0, u, "plas", 140, scale=8)` = "glucose > 140") and three commands:
   - `python explore.py` — free descriptive analysis of the training data;
   - `python check.py` — free shape/validity check of the network;
   - `python try.py` — **budgeted** evaluation on the validation split: metrics, confusion matrix, trivial baseline and
     the worst examples with their raw features and strongest units, for targeted fixes.
   The LLM writes `build.py`, which *constructs* the weights (`net.W[l][unit, input] = …`) and describes every unit.
3. **Keep only improvements.** Every try is snapshotted; the harness re-scores all snapshots itself and keeps the best
   one on validation, so a failed experiment costs only budget.
4. **Grade.** The test set never leaves the caller's process; the benchmark scores the final network on it once.

Fixed preprocessing (part of the model): numeric columns → median imputation + z-score; categoricals → one-hot.
The network is a 1–2 hidden-layer MLP (≤ 64 units per layer, relu/tanh/sigmoid) chosen by the LLM.
With fewer than `small_data_rows` (default 100) rows, the training data doubles as validation, so no labels are wasted.

## Safety, privacy and cost

- **Your data is sent to the LLM.** The brief contains statistics and example rows, and the agent can read the whole
  training split. Do not use it with data you are not allowed to send to Anthropic.
- **LLM code is sandboxed.** `build.py`/`explore.py` run in a subprocess with a timeout, CPU and memory rlimits, a minimal
  environment and — on Linux where unprivileged user namespaces are available — **no network** (`unshare -rn`).
  A static check rejects fitting/optimisation libraries (sklearn, scipy, torch, …), least-squares solves, subprocesses,
  sockets and any reference to the harness folder. The CLI agent may only run `python try.py|check.py|explore.py`,
  `ls`, `head`, `wc`, and is denied reads of the harness folder (validation data, budget counter). Claude Code
  also auto-approves some read-only shell commands (e.g. `cat`), so hiding the *validation* split is best-effort; the
  *test* data never touches the disk. This is defence in
  depth, not a security boundary against a determined adversary; the full transcript of every brew is kept for audit.
- **"No fitting" is partly on the honour system.** The static check cannot stop someone from hand-coding gradient
  descent in numpy loops; the brief forbids it and the transcripts let you check.
- **Cost cap.** `max_usd` (default $5) is passed to the CLI as `--max-budget-usd` (or enforced per turn by the SDK backend);
  `timeout_min` bounds wall time. Real costs are in the benchmark table below.

## Install

```bash
pip install -e ".[torch,onnx]"          # core + fine-tuning + ONNX export
pip install -e ".[bench,dev]"           # benchmark baselines and tests
```

Backends: `backend="cli"` (default) needs the [Claude Code](https://claude.com/claude-code) CLI logged in;
`backend="sdk"` needs `pip install anthropic` and `ANTHROPIC_API_KEY`; `backend="auto"` picks whichever is available.

## Benchmark

All numbers below were produced by `bench/run.py` on 2026-12-02 with `claude-opus-5-5` through the `claude -p`
backend (effort `high`) and copied unchanged from [`bench/results/RESULTS.md`](bench/results/RESULTS.md).
Every method sees the same training rows and is scored once on the same held-out test rows; the LLM never sees the test
set. Baselines use default hyper-parameters on the same z-score + one-hot features (no tuning for anyone).
`same arch, random+Adam` = the architecture Opus chose, randomly initialised and trained with Adam (200 epochs, lr 3e-3);
`WSP + Adam` = the same training started from Opus's weights. Written circuits, `CIRCUIT.md` explanations and costs for
every brew are in [`bench/results/circuits/`](bench/results/circuits).

**Protocol.** *Pilot* (the go/no-go test): 32 stratified training rows, everything else is test (≈700–970 rows),
5 random splits; WSP gets 10 evaluations and uses the 32 rows both to look at and to validate on. *Core*: full data,
70/30 stratified split, **one split only** (small test sets such as iris/wine have 45–54 rows, so differences of one or
two points are noise); WSP gets 12 evaluations on a 25% validation part of the training split.

**Cost.** 33 pilot brews: $11.65 in total ($0.35 and 1.3 min per brew, 1.8 evaluations used on average).
9 core brews: $5.86 ($0.65 and 2.5 min per brew, 3.6 evaluations). Opus rarely used more than a few of its evaluations.


### Pilot: 32 training rows (test = all remaining rows)

#### Pilot — accuracy
`*_anon`: columns renamed f1..fn, opaque labels, no description. `*_blind`: additionally shuffled columns and a random affine map per column, so raw values are unrecognisable (see README).

| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | same arch, random+Adam | **WSP (Opus)** | WSP + Adam (warm start) |
|---|---|---|---|---|---|---|---|---|---|
| pima | 0.651 (n=5) | 0.736 (n=5) | 0.723 (n=5) | 0.711 (n=5) | 0.713 (n=5) | 0.735 (n=5) | 0.716 (n=5) | **0.764 (n=5)** | 0.735 (n=5) |
| credit_g | 0.700 (n=5) | 0.672 (n=5) | 0.690 (n=5) | 0.659 (n=5) | 0.674 (n=5) | 0.695 (n=5) | 0.653 (n=5) | **0.715 (n=5)** | 0.693 (n=5) |
| blood | 0.763 (n=5) | **0.763 (n=5)** | 0.726 (n=5) | 0.730 (n=5) | 0.730 (n=5) | 0.753 (n=5) | 0.658 (n=5) | 0.748 (n=5) | 0.748 (n=5) |
| pima_anon | 0.651 (n=3) | 0.738 (n=3) | 0.720 (n=3) | 0.722 (n=3) | 0.726 (n=3) | 0.735 (n=3) | 0.727 (n=3) | **0.761 (n=3)** | 0.730 (n=3) |
| credit_g_anon | 0.700 (n=3) | 0.673 (n=3) | 0.686 (n=3) | 0.654 (n=3) | 0.671 (n=3) | **0.699 (n=3)** | 0.672 (n=3) | 0.698 (n=3) | 0.684 (n=3) |
| blood_anon | 0.763 (n=3) | **0.775 (n=3)** | 0.713 (n=3) | 0.708 (n=3) | 0.724 (n=3) | 0.765 (n=3) | **0.775 (n=3)** | 0.752 (n=3) | 0.752 (n=3) |
| pima_blind | 0.651 (n=3) | **0.738 (n=3)** | 0.729 (n=3) | 0.724 (n=3) | 0.728 (n=3) | 0.737 (n=3) | 0.707 (n=3) | **0.738 (n=3)** | 0.719 (n=3) |
| credit_g_blind | 0.700 (n=3) | 0.673 (n=3) | 0.689 (n=3) | 0.656 (n=3) | 0.674 (n=3) | **0.698 (n=3)** | 0.676 (n=3) | 0.646 (n=3) | 0.677 (n=3) |
| blood_blind | 0.763 (n=3) | **0.775 (n=3)** | 0.711 (n=3) | 0.709 (n=3) | 0.710 (n=3) | 0.762 (n=3) | 0.763 (n=3) | 0.744 (n=3) | 0.757 (n=3) |

#### Pilot — roc_auc
`*_anon`: columns renamed f1..fn, opaque labels, no description. `*_blind`: additionally shuffled columns and a random affine map per column, so raw values are unrecognisable (see README).

| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | **WSP (Opus)** |
|---|---|---|---|---|---|---|---|
| pima | 0.500 (n=5) | 0.792 (n=5) | 0.785 (n=5) | 0.755 (n=5) | 0.744 (n=5) | 0.814 (n=5) | **0.836 (n=5)** |
| credit_g | 0.500 (n=5) | 0.650 (n=5) | 0.674 (n=5) | 0.630 (n=5) | 0.640 (n=5) | 0.659 (n=5) | **0.772 (n=5)** |
| blood | 0.500 (n=5) | 0.697 (n=5) | 0.646 (n=5) | 0.662 (n=5) | 0.676 (n=5) | 0.686 (n=5) | **0.703 (n=5)** |
| pima_anon | 0.500 (n=3) | 0.787 (n=3) | 0.786 (n=3) | 0.763 (n=3) | 0.760 (n=3) | 0.812 (n=3) | **0.833 (n=3)** |
| credit_g_anon | 0.500 (n=3) | 0.663 (n=3) | 0.685 (n=3) | 0.623 (n=3) | 0.655 (n=3) | 0.667 (n=3) | **0.733 (n=3)** |
| blood_anon | 0.500 (n=3) | 0.683 (n=3) | 0.642 (n=3) | 0.634 (n=3) | 0.679 (n=3) | **0.686 (n=3)** | 0.661 (n=3) |
| pima_blind | 0.500 (n=3) | 0.787 (n=3) | 0.790 (n=3) | 0.762 (n=3) | 0.764 (n=3) | **0.813 (n=3)** | 0.789 (n=3) |
| credit_g_blind | 0.500 (n=3) | 0.663 (n=3) | 0.682 (n=3) | 0.626 (n=3) | 0.661 (n=3) | 0.665 (n=3) | **0.691 (n=3)** |
| blood_blind | 0.500 (n=3) | 0.683 (n=3) | 0.641 (n=3) | 0.625 (n=3) | 0.668 (n=3) | 0.678 (n=3) | **0.695 (n=3)** |

#### WSP brews (pilot)
| dataset | split | arch | act | tries used | best try | cost $ | minutes |
|---|---|---|---|---|---|---|---|
| pima | 0 | 8-3-2 | relu | 3 | 3 | 0.45 | 1.9 |
| credit_g | 1 | 59-7-2 | relu | 2 | 2 | 0.42 | 1.3 |
| credit_g | 0 | 54-11-2 | relu | 2 | 2 | 0.52 | 1.5 |
| credit_g_anon | 0 | 54-3-2 | relu | 2 | 2 | 0.33 | 1.0 |
| pima | 1 | 8-8-2 | relu | 2 | 2 | 0.34 | 1.5 |
| blood | 0 | 4-3-1-2 | sigmoid | 1 | 1 | 0.28 | 1.2 |
| blood | 1 | 4-3-1-2 | sigmoid | 1 | 1 | 0.28 | 1.2 |
| blood_anon | 0 | 4-8-2-2 | relu | 1 | 1 | 0.29 | 1.2 |
| pima_anon | 0 | 8-4-2 | relu | 2 | 2 | 0.30 | 1.2 |
| pima | 4 | 8-4-2 | relu | 2 | 1 | 0.30 | 1.3 |
| pima | 3 | 8-4-2 | relu | 2 | 2 | 0.38 | 1.7 |
| pima | 2 | 8-14-13-2 | relu | 5 | 5 | 0.54 | 2.5 |
| pima_anon | 1 | 8-15-2 | relu | 2 | 2 | 0.30 | 1.4 |
| pima_anon | 2 | 8-5-2 | relu | 2 | 2 | 0.30 | 1.1 |
| credit_g | 2 | 57-6-2 | relu | 2 | 2 | 0.40 | 1.3 |
| credit_g | 4 | 55-2-2 | relu | 2 | 2 | 0.38 | 1.2 |
| credit_g | 3 | 58-14-2 | relu | 2 | 2 | 0.40 | 1.3 |
| credit_g_anon | 2 | 57-8-2 | relu | 1 | 1 | 0.36 | 1.2 |
| credit_g_anon | 1 | 59-9-2 | relu | 2 | 2 | 0.45 | 1.5 |
| blood | 4 | 4-2-1-2 | sigmoid | 1 | 1 | 0.23 | 0.9 |
| blood | 3 | 4-3-1-2 | sigmoid | 1 | 1 | 0.31 | 1.2 |
| blood | 2 | 4-6-2 | relu | 4 | 4 | 0.56 | 2.4 |
| blood_anon | 1 | 4-4-1-2 | relu | 1 | 1 | 0.31 | 1.2 |
| blood_anon | 2 | 4-2-2 | relu | 2 | 2 | 0.43 | 1.7 |
| pima_blind | 1 | 8-2-2 | relu | 2 | 2 | 0.27 | 1.0 |
| pima_blind | 2 | 8-2-2 | relu | 2 | 2 | 0.30 | 1.1 |
| pima_blind | 0 | 8-8-2 | relu | 2 | 2 | 0.37 | 1.3 |
| credit_g_blind | 0 | 54-8-2 | relu | 1 | 1 | 0.31 | 0.9 |
| credit_g_blind | 1 | 59-2-2 | relu | 2 | 2 | 0.32 | 1.0 |
| credit_g_blind | 2 | 57-2-2 | relu | 1 | 1 | 0.32 | 0.9 |
| blood_blind | 1 | 4-2-2 | sigmoid | 1 | 1 | 0.24 | 0.7 |
| blood_blind | 2 | 4-3-2-2 | relu | 1 | 1 | 0.29 | 1.1 |
| blood_blind | 0 | 4-4-3-2 | sigmoid | 2 | 2 | 0.39 | 1.5 |
| **total** | | | | | | **11.65** | 44 |

### Core: full data, 70/30 split

#### Classification — test accuracy


| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | same arch, random+Adam | **WSP (Opus)** | WSP + Adam (warm start) |
|---|---|---|---|---|---|---|---|---|---|
| iris | 0.333 | 0.978 | 0.978 | 0.956 | 0.978 | **1.000** | 0.956 | **1.000** | **1.000** |
| wine | 0.389 | **1.000** | **1.000** | 0.981 | **1.000** | **1.000** | 0.981 | 0.981 | **1.000** |
| breast_cancer | 0.626 | **0.953** | 0.942 | 0.924 | **0.953** | **0.953** | **0.953** | 0.947 | **0.953** |
| pima | 0.649 | 0.775 | 0.784 | 0.766 | 0.736 | 0.766 | **0.792** | 0.766 | 0.779 |
| blood | 0.760 | 0.769 | 0.724 | 0.738 | 0.787 | 0.791 | 0.782 | **0.804** | **0.804** |
| credit_g | 0.700 | **0.777** | 0.770 | 0.760 | 0.713 | 0.770 | 0.690 | 0.763 | 0.767 |
| banknote | 0.556 | 0.983 | 0.988 | 0.990 | **1.000** | **1.000** | **1.000** | 0.990 | 0.998 |

#### Binary classification — test ROC AUC


| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | **WSP (Opus)** |
|---|---|---|---|---|---|---|---|
| breast_cancer | 0.500 | 0.992 | 0.980 | 0.986 | 0.990 | **0.992** | 0.991 |
| pima | 0.500 | **0.871** | 0.843 | 0.823 | 0.799 | 0.863 | 0.839 |
| blood | 0.500 | 0.755 | 0.676 | 0.670 | 0.748 | 0.763 | **0.772** |
| credit_g | 0.500 | 0.826 | 0.828 | 0.801 | 0.741 | **0.834** | 0.830 |
| banknote | 0.500 | 1.000 | 0.999 | 0.999 | **1.000** | **1.000** | 1.000 |

#### Regression — test R²


| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | same arch, random+Adam | **WSP (Opus)** | WSP + Adam (warm start) |
|---|---|---|---|---|---|---|---|---|---|
| concrete | -0.000 | 0.636 | 0.896 | 0.914 | 0.874 | **0.934** | 0.833 | 0.810 | 0.852 |
| diabetes_reg | -0.000 | **0.400** | 0.309 | 0.140 | 0.020 | 0.383 | -0.852 | 0.392 | 0.369 |

#### WSP brews (core)
| dataset | split | arch | act | tries used | best try | cost $ | minutes |
|---|---|---|---|---|---|---|---|
| iris | 0 | 4-4-3 | relu | 2 | 2 | 0.33 | 1.3 |
| breast_cancer | 0 | 30-16-2 | relu | 2 | 2 | 0.50 | 1.8 |
| wine | 0 | 13-10-3 | tanh | 3 | 3 | 0.56 | 2.1 |
| pima | 0 | 8-40-2 | relu | 3 | 2 | 0.75 | 3.2 |
| blood | 0 | 4-5-3-2 | sigmoid | 3 | 3 | 0.77 | 2.9 |
| credit_g | 0 | 61-8-2 | relu | 8 | 7 | 0.87 | 3.3 |
| banknote | 0 | 4-4-3-2 | relu | 2 | 2 | 0.49 | 1.8 |
| diabetes_reg | 0 | 10-5-1 | relu | 5 | 5 | 0.54 | 1.9 |
| concrete | 0 | 8-40-13-1 | relu | 4 | 4 | 1.05 | 4.2 |
| **total** | | | | | | **5.86** | 23 |


![warm start, pilot](bench/results/warmstart_pilot.png) ![warm start, core](bench/results/warmstart_core.png)


### Fresh: post-cutoff data, 32 training rows (memorisation impossible)

Opus 5.5's training cutoff is June 2026. `bench/fresh.py` builds two new tasks from Open-Meteo data (CC BY 4.0) for
28 cities, **1 July – 30 November 2026**: no row existed at training time, and the task was not a published dataset.
The CSVs are committed in `bench/fresh_data/`.

- `rain_tomorrow` (4,228 rows): will it rain ≥ 1 mm tomorrow, from today's weather (pressure and its 24 h change,
  humidity, dew point, cloud, rain hours, …).
- `pm25_tomorrow` (4,256 rows): will tomorrow's mean PM2.5 exceed 15 µg/m³ (WHO 24 h guideline), from today's
  pollutants and tomorrow's forecast wind/rain/temperature/humidity.

Each task is run named (with a description) and `_blind`, with the same splits (5 each). The blind version has
shuffled, scrambled, unnamed columns, and its baselines are identical up to noise. **Named − blind is therefore the
value of domain knowledge with memorisation ruled out.** 20 brews, $10.24 (~$0.51 each). Two rain brews first failed
for an environment reason: the CLI shell would not `cd` into the workspace, so no try ran. They were re-run after
fixing that (commit with this section).

#### Fresh — accuracy
Built from Open-Meteo data after the model's training cutoff (see `bench/fresh.py`), so it cannot be memorised. `*_blind`: same data with shuffled, affinely scrambled, unnamed columns.

| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | same arch, random+Adam | **WSP (Opus)** | WSP + Adam (warm start) |
|---|---|---|---|---|---|---|---|---|---|
| rain_tomorrow | 0.577 (n=5) | 0.675 (n=5) | 0.705 (n=5) | 0.659 (n=5) | 0.667 (n=5) | 0.707 (n=5) | 0.674 (n=5) | **0.707 (n=5)** | 0.674 (n=5) |
| pm25_tomorrow | 0.529 (n=5) | 0.811 (n=5) | 0.842 (n=5) | 0.832 (n=5) | 0.791 (n=5) | 0.836 (n=5) | 0.793 (n=5) | **0.855 (n=5)** | 0.834 (n=5) |
| rain_tomorrow_blind | 0.577 (n=5) | 0.675 (n=5) | **0.709 (n=5)** | 0.665 (n=5) | 0.669 (n=5) | 0.701 (n=5) | 0.675 (n=5) | 0.690 (n=5) | 0.658 (n=5) |
| pm25_tomorrow_blind | 0.529 (n=5) | 0.811 (n=5) | **0.840 (n=5)** | 0.829 (n=5) | 0.801 (n=5) | 0.828 (n=5) | 0.789 (n=5) | 0.809 (n=5) | 0.795 (n=5) |

#### Fresh — roc_auc
Built from Open-Meteo data after the model's training cutoff (see `bench/fresh.py`), so it cannot be memorised. `*_blind`: same data with shuffled, affinely scrambled, unnamed columns.

| dataset | trivial | LogReg / Ridge | RandomForest | XGBoost | MLP (sklearn) | TabPFN v2 | **WSP (Opus)** |
|---|---|---|---|---|---|---|---|
| rain_tomorrow | 0.500 (n=5) | 0.732 (n=5) | 0.769 (n=5) | 0.711 (n=5) | 0.731 (n=5) | **0.771 (n=5)** | 0.766 (n=5) |
| pm25_tomorrow | 0.500 (n=5) | 0.891 (n=5) | 0.923 (n=5) | 0.886 (n=5) | 0.873 (n=5) | 0.917 (n=5) | **0.933 (n=5)** |
| rain_tomorrow_blind | 0.500 (n=5) | 0.732 (n=5) | **0.772 (n=5)** | 0.718 (n=5) | 0.730 (n=5) | 0.767 (n=5) | 0.757 (n=5) |
| pm25_tomorrow_blind | 0.500 (n=5) | 0.891 (n=5) | **0.924 (n=5)** | 0.888 (n=5) | 0.879 (n=5) | 0.913 (n=5) | 0.875 (n=5) |


### Fresh, extended: 10 post-cutoff tasks

`bench/fresh_more.py` adds eight more tasks with the same rules (every row dated 1 July – 30 November 2026, after
Opus 5.5's cutoff; none is a published dataset; ≤ 4,500 rows; 32 training rows, 5 splits, named and `_blind`):
`gust_tomorrow`, `cooldown_tomorrow` (Open-Meteo weather), `ozone_tomorrow` (CAMS air quality), `waves_tomorrow`
(marine), `river_tomorrow` (GloFAS discharge), `quake_felt` (USGS: will anyone report feeling it), `hn_popular`
(Hacker News via Algolia) and **`fx_control`**, a negative control (next-day EUR direction, where nothing should beat
0.5). It also adds an **"LLM predicts directly" baseline** (`bench/direct.py`): the same model reads the description
and the 32 rows and gives a probability per test row, on a fixed 200-row subsample per split (splits 0–2), with WSP
and TabPFN re-scored on exactly those rows. Full report: [`bench/results/FRESH_STUDY.md`](bench/results/FRESH_STUDY.md)
(`python bench/analyze_fresh.py`).

ROC AUC, mean over splits:

| task | WSP named | WSP blind | named − blind | best baseline | TabPFN | RF | LLM direct (named, 200-row subsample) | WSP on same rows | TabPFN on same rows |
|---|---|---|---|---|---|---|---|---|---|
| cooldown_tomorrow | 0.613 | 0.577 | +0.035 | 0.617 (tabpfn_v2) | 0.617 | 0.611 | 0.707 | 0.606 | 0.579 |
| fx_control | 0.496 | 0.519 | -0.023 | 0.503 (random_forest) | 0.501 | 0.503 | 0.541 | 0.504 | 0.496 |
| gust_tomorrow | 0.705 | 0.662 | +0.043 | 0.710 (tabpfn_v2) | 0.710 | 0.689 | 0.782 | 0.714 | 0.738 |
| hn_popular | 0.527 | 0.527 | -0.000 | 0.523 (logreg/ridge) | 0.522 | 0.513 | 0.524 | 0.523 | 0.516 |
| ozone_tomorrow | 0.944 | 0.929 | +0.015 | 0.937 (tabpfn_v2) | 0.937 | 0.919 | 0.965 | 0.936 | 0.942 |
| pm25_tomorrow | 0.933 | 0.875 | +0.059 | 0.923 (random_forest) | 0.917 | 0.923 | 0.936 | 0.934 | 0.928 |
| quake_felt | 0.865 | 0.724 | +0.140 | 0.804 (random_forest) | 0.802 | 0.804 | 0.919 | 0.888 | 0.813 |
| rain_tomorrow | 0.766 | 0.757 | +0.009 | 0.771 (tabpfn_v2) | 0.771 | 0.769 | 0.838 | 0.776 | 0.785 |
| river_tomorrow | 0.761 | 0.652 | +0.109 | 0.703 (random_forest) | 0.639 | 0.703 | 0.822 | 0.731 | 0.610 |
| waves_tomorrow | 0.932 | 0.924 | +0.007 | 0.910 (tabpfn_v2) | 0.910 | 0.905 | 0.941 | 0.937 | 0.919 |

Paired across the 9 real tasks (control excluded):

| comparison | tasks | mean Δ AUC | tasks where first is better | one-sided Wilcoxon p |
|---|---|---|---|---|
| WSP named vs WSP blind (value of domain knowledge) | 9 | +0.046 | 8/9 | 0.004 |
| WSP named vs TabPFN | 9 | +0.024 | 6/9 | 0.064 |
| WSP named vs best baseline (chosen post hoc, so biased against WSP) | 9 | +0.016 | 6/9 | 0.064 |
| WSP blind vs TabPFN | 9 | -0.022 | 3/9 | 0.963 |
| WSP vs LLM direct, named, same rows | 9 | -0.043 | 0/9 | 1.000 |
| WSP vs LLM direct, blind, same rows | 9 | -0.034 | 2/9 | 0.994 |
| LLM direct named vs blind | 9 | +0.059 | 8/9 | 0.014 |
| TabPFN vs LLM direct, named, same rows | 9 | -0.067 | 0/9 | 1.000 |

Cost: 100 WSP brews $37.71, direct predictions $16.45 (from `results.jsonl`, including re-runs).

**Data-quality note.** In the first run, three direct-prediction records (`gust_tomorrow_blind` split 2,
`hn_popular` splits 1–2) were written while the CLI was returning usage-limit errors: `direct.py` filled unparseable
answers with the class prior, so they scored exactly AUC 0.5 at $0. `direct.py` now aborts on any backend error or
unparseable answer, those records were deleted and re-run. A later audit (`bench/recover_direct.py`, which rebuilds
every prompt and matches it to the saved CLI sessions) found two more: `ozone_tomorrow` splits 1–2, where the last 50
of 200 rows had been prior-filled. It also found three WSP brews (`gust_tomorrow_blind` split 2, `hn_popular` splits
1–2) cut short by the usage limit. All five were re-run; the superseded records are in
`bench/results/superseded.jsonl`, and every remaining direct record is reproduced exactly from the saved answers. The
runner now stops at the first usage-limit error. The fixes changed the conclusions in the direction of the paper
draft in `paper/`: WSP vs TabPFN is no longer significant, and direct prediction beats WSP on all 9 tasks.

## Honest assessment

**What the numbers say**

1. **Few rows + a meaningful description is where it shines.** With 32 training rows WSP had the best ROC AUC on all
   three pilot datasets, by a wide margin on credit-g (0.772 vs 0.685 for the best baseline; TabPFN 0.659) and clearly on
   pima (0.836 vs 0.814 TabPFN). Accuracy is noisier but tells the same story on pima and credit-g; on blood no method
   beats predicting the majority class.
2. **But a good part of that is prior knowledge about these very datasets.** Renaming the columns (`*_anon`) barely
   hurt on pima and credit-g (it did on blood: AUC 0.703 → 0.661), and the transcripts show why: Opus recognised the datasets (or at least their domain) from the raw
   values: "The features map to the Pima diabetes set" in one `pima_anon` run; the blood runs relabelled f1..f4 as
   recency/frequency/monetary/time, and the credit runs wrote a "credit-style scorecard" with a "loan burden" unit. Only after a random affine map per column (`*_blind`) did the
   advantage shrink: pima AUC 0.836 → 0.789 (below TabPFN's 0.813), credit-g 0.772 → 0.691 (still the best, but by
   0.01). Pima, credit-g and blood are famous; **we cannot separate "domain knowledge" from "memorised dataset" with
   public benchmarks**, hence the next experiment.
3. **On post-cutoff data, domain knowledge helps, robustly.** Across 9 tasks that cannot have been memorised, the
   named WSP model beats its own blind version on **8 of 9** (mean +0.046 AUC, one-sided Wilcoxon p = 0.004; the
   ninth, `hn_popular`, is a tie) and is level with TabPFN v2 (6 of 9, mean +0.024, not significant). The gain is largest where the description carries causal structure
   that 32 rows cannot reveal: `quake_felt` (+0.14 over blind), `river_tomorrow` (+0.11) and `pm25_tomorrow` (+0.06). Where the signal is
   diffuse (`rain_tomorrow`, `waves_tomorrow`, `hn_popular`) it is small. The negative control stays at chance
   (WSP named 0.496, blind 0.519). So the pilot advantage was partly memorisation, but not only.
3b. **But asking the LLM directly uses that knowledge better.** On the same rows, the "LLM predicts directly" baseline
   beats WSP on 9 of 9 tasks (mean +0.043 AUC) and TabPFN on 9 of 9. A logistic regression trained on 200 rows
   labelled by the LLM ("student", `bench/distill.py`) is level with WSP on held-out rows at a similar cost. Writing the knowledge into a 32-row MLP
   loses part of it. WSP's case is therefore not accuracy but what you get afterwards: a tiny, free, offline model
   (no LLM call per prediction) with a readable circuit. The direct baseline's 0.541 on `fx_control` (3 splits of 200
   rows, ~1.7 standard errors above 0.5) is most likely noise, but it is the one number worth re-checking with more rows.
4. **With full data it is competitive but not better.** On the core suite WSP is within ~1–2 points of the best
   baseline on most datasets, best on blood (0.804 acc / 0.772 AUC) and tied on iris, but behind on pima and
   regression: concrete R² 0.81 vs 0.93 for TabPFN (smooth non-linear interactions are hard to write by hand).
   With one split per dataset, none of these differences is statistically meaningful.
5. **Warm start works.** Starting Adam from the written weights beats the same network from random initialisation
   at every epoch budget (figures above). On 32 rows Adam then slowly *over-fits away* from the written prior (0.743 →
   0.725), so fine-tuning should be short or regularised; with full data it adds ~1 point (e.g. concrete 0.81 → 0.85).
6. **Interpretable for free.** Every model ships with a unit-by-unit explanation (e.g. a pilot credit-g model is a
   ~30-term scorecard plus "long loan", "young applicant" and "checking < 0 AND savings < 100" detectors).

**What this does not show:** robustness across many splits for the core suite (only one), statistical tests,
larger or messier tables (hundreds of features, heavy missingness), or images/audio, where hand-written weights are
not expected to compete. Opus's own CIRCUIT.md claims are only as good as its code; the circuits folder lets you check.

**Bottom line.** As a general AutoML tool this loses to XGBoost/TabPFN on price (~$0.5 vs $0) and, with full data,
usually on accuracy. With few rows and a meaningful description it is level with TabPFN even on data the model cannot have
seen, in-context prediction by the same LLM is better still, and a student distilled from those predictions matches it. Its niche is (a) a
*knowledge-to-weights compiler* for small, label-poor problems where an expert description exists and you need a model
that runs without the LLM, (b) a warm start for gradient training, and (c) an auditable, explainable small network.

## Related work

- Takehi et al., *Weight-Space Programming* (MIT, 2026) — the original report; budgeted forward passes, keep-if-better.
- Garrido-Merchán, *Zero-Shot WSP for Prediction and Classification in Structured Datasets* (arXiv 2611.19292) — one-shot
  literal weights for `linear`/`mlp8` networks, full training split in the prompt, one partition, no TabPFN/warm start.
- Hoo et al., *Weights & Caches: LLMs Can Program Tabular Foundation Models* (arXiv 2611.20174) — writing nanoTabPFN's weights.
- Sato et al., *Physics2Weight* (arXiv 2611.12954) — WSP for PDEs with physics-guided architecture editing.
- Towell & Shavlik, *Knowledge-Based Artificial Neural Networks* (1994) — rules compiled into networks, then trained:
  the pre-LLM ancestor of the warm-start idea.
- Zenkner et al., *Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs*
  (CoreWSP, [arXiv 2612.01168](https://arxiv.org/abs/2612.01168), Dec 2026) — the closest work: Opus 5.5 writes sparse
  ReLU networks for the 30 binary TabArena-v0.1 tasks, level with EBM / RealMLP / default CatBoost, far cheaper than
  TabPFN at inference. Their anonymisation check found the agent still recognised the domain in 27/36 runs (the dataset
  in 7), and they list a post-cutoff test as future work; they have no LLM-direct baseline. The fresh study here is that
  test.
- Bordt et al., *Elephants Never Forget: Testing Language Models for Memorization of Tabular Data*
  ([arXiv 2403.06644](https://arxiv.org/abs/2403.06644)) — why famous public tables (and so TabArena-style
  suites) cannot separate knowledge from memorisation.
- Grushina et al., *TabLens* ([arXiv 2605.24417](https://arxiv.org/abs/2605.24417), 2026; titled *LLMTabBench* in
  v1–v2) — zero- and few-shot LLM classification on label-scarce tables (direct prediction, not WSP).
- Hegselmann et al., *TabLLM* (AISTATS 2023) — few-shot classification of serialised rows; our "LLM direct" baseline is
  in this family. Han et al., *FeatLLM* (ICML 2024) and Hollmann et al., *CAAFE* (NeurIPS 2023) — the LLM writes
  rules/features once and inference needs no LLM: the most direct rivals to WSP's "pay once, predict for free" niche;
  a FeatLLM-style variant (`bench/featllm.py`, $0.17 per split) is level with WSP on the
  post-cutoff suite (mean AUC 0.779 vs 0.783, 4/9 tasks), as is the distilled student. See `paper/`.
- Weight-space programming beyond tables: *WeightBench* ([arXiv 2611.18553](https://arxiv.org/abs/2611.18553)),
  Sharifi-Zarchi & Bahmani ([arXiv 2611.37841](https://arxiv.org/abs/2611.37841)) and Ahmed
  ([arXiv 2611.08070](https://arxiv.org/abs/2611.08070), which warns that the model may "recognise" a familiar dataset
  from its weights even when the evidence contradicts it).

## Paper, data and transcripts

- **Paper:** *Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data*, in `paper/`
  (`make -C paper` rebuilds every table, figure and number from `bench/results/` and compiles the PDF; needs pdflatex).
- **Post-cutoff data:** `bench/fresh_data/`, with sources and terms in its README.
- **Results:** `bench/results/results.jsonl` (one record per method, task and split); superseded runs in
  `superseded.jsonl`.
- **Written networks:** `bench/results/circuits/<run>/` (the agent's `build.py`, `CIRCUIT.md` and explanation).
- **Agent transcripts:** `bench/results/transcripts/<run>.jsonl.gz`, one per brew behind a reported result, exported by
  `bench/export_transcripts.py`. Local paths are replaced by `<repo>`, `<brews>` and `~`. The output of 17 tool calls in
  which an early agent looked outside its workspace (listing the home directory, or Claude Code's memory folder) is
  replaced by a redaction note; the calls themselves are kept.
- **FeatLLM-style rules:** `bench/results/featllm/` (the code of every rule set, with its cost).

If you use this work, please cite it (see `CITATION.cff`). Code and data are archived on Zenodo:
[doi:10.5281/zenodo.25068827](https://doi.org/10.5281/zenodo.25068827) (all versions).

## Licence

Code: MIT (`LICENSE`). Data: see `bench/fresh_data/README.md`.

## Development

```bash
python -m pytest            # offline tests with a fake LLM backend (no cost)
python bench/fresh.py       # only to rebuild bench/fresh_data from Open-Meteo
python bench/run.py --suite pilot|core|fresh [--no-wsp] [--jobs 3]
python bench/report.py      # rebuild bench/results/RESULTS.md
```
