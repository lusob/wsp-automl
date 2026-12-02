# wspml — AutoML by weight-space programming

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
  `ls`, `head`, `wc`, and is denied reads of the harness folder (validation data, budget counter). This is defence in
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

RESULTS_PLACEHOLDER

## Honest assessment

ASSESSMENT_PLACEHOLDER

## Related work

- Takehi et al., *Weight-Space Programming* (MIT, 2026) — the original report; budgeted forward passes, keep-if-better.
- Garrido-Merchán, *Zero-Shot WSP for Prediction and Classification in Structured Datasets* (arXiv 2611.19292) — one-shot
  literal weights for `linear`/`mlp8` networks, full training split in the prompt, one partition, no TabPFN/warm start.
- Hoo et al., *Weights & Caches: LLMs Can Program Tabular Foundation Models* (arXiv 2611.20174) — writing nanoTabPFN's weights.
- Sato et al., *Physics2Weight* (arXiv 2611.12954) — WSP for PDEs with physics-guided architecture editing.
- Towell & Shavlik, *Knowledge-Based Artificial Neural Networks* (1994) — rules compiled into networks, then trained:
  the pre-LLM ancestor of the warm-start idea.

## Development

```bash
python -m pytest            # offline tests with a fake LLM backend (no cost)
python bench/run.py --suite pilot|core [--no-wsp] [--jobs 3]
python bench/report.py      # rebuild bench/results/RESULTS.md
```
