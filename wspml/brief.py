"""BRIEF.md: what the LLM reads before writing the network."""

from __future__ import annotations

import json

BREW_PROMPT = (
    "You are a weight-space programmer. Read BRIEF.md in the current directory and follow it exactly. "
    "Write the network's weights by hand in build.py, test with `python try.py` (limited budget), make targeted fixes, "
    "and finish with CIRCUIT.md. Before each try, say in one short sentence what you are testing."
)


def brief_markdown(spec: dict, profile_md: str, budget: int, small_data: bool) -> str:
    task = spec["task"]
    feats = "\n".join(
        f"- `{i}` **{f['name']}** — " + (f"numeric, z = (x − {f['mean']:.4g}) / {f['std']:.4g}" if f["kind"] == "numeric"
                                         else f"one-hot of column `{f['column']}` (1 if == `{f['level']}`)")
        for i, f in enumerate(spec["features"]))
    if task == "classification":
        out = (f"{spec['n_out']} logits, one per class, in this order: "
               + ", ".join(f"{k} = `{c}`" for k, c in enumerate(spec["classes"]))
               + ". Prediction = argmax; probabilities = softmax(logits). Graded on **accuracy** (log loss breaks ties), "
                 "so keep logits on a sensible scale (differences of ~2–6 for confident cases).")
    else:
        out = ("1 output = the prediction of the target **in its original units** "
               f"(train mean {spec['y_mean']:.4g}, std {spec['y_std']:.4g}; set the output bias near the mean). Graded on **R²**.")
    val_note = ("The dataset is tiny, so the validation split used by try.py is the **training data itself** "
                "(in-sample). Beware of over-fitting individual rows: prefer simple, general rules that a domain expert would believe."
                if small_data else
                "try.py evaluates on a validation split you cannot read. The final model is graded on a separate hidden test set.")
    return f"""# Write a neural network by hand

You are building a small tabular {task} model **without training**. No gradient descent, no optimiser, no least-squares
solve, no random search over weights, no sklearn/scipy fitting. You design an MLP, decide what each hidden unit computes,
and set every weight on purpose in code — like a programmer writing a program, or a domain expert writing rules.
You may *look at* the data (descriptive statistics, quantiles, class-conditional means, counts) to choose thresholds and
slopes; you may not run a fitting procedure. A static check enforces part of this; the rest is on your honour and the
full transcript is kept for audit.

{profile_md}

## The network (you choose the hidden sizes; the rest is fixed)
- Input: {spec['n_in']} numbers, already preprocessed (numeric columns z-scored with train statistics, missing → median;
  categorical columns one-hot):
{feats}
- Hidden layers: 1–{spec['limits']['max_layers']} layers of at most {spec['limits']['max_hidden']} units, activation `relu`, `tanh` or `sigmoid`.
  `h1 = act(W0·x + b0)`, `h2 = act(W1·h1 + b1)`, …, output = linear `W_last·h + b_last`. W[l] has shape [out, in].
- Output: {out}

## Your workspace
- `build.py` — **write the network here**, using `lib.py` (read its docstring: `lib.feat`, `lib.z`, `lib.per_raw`, `lib.hinge`,
  `lib.Net`, `net.describe`, `net.save`). It must end with `net.save()`.
- `train.csv` (raw values + target column `{spec['target_name']}`), also as `train_z.npy` / `train_y.npy` via `lib.load_train()`.
- `explore.py` — scratch analysis of the training data. Run `python explore.py` as often as you like (free).
  Do not run the network on data there; evaluating the network is what try.py is for.
- `python check.py` — runs build.py and validates the weights (free, no evaluation).
- `python try.py` — **your evaluation budget: {budget} tries.** Runs build.py, then prints accuracy/R², the confusion matrix,
  the trivial baseline and the worst examples with their raw features and strongest units. Every try is snapshotted and the
  harness automatically keeps the **best** one, so a bad experiment costs only budget.
  {val_note}

## Method that works
1. Read the profile above, then explore the data. Form hypotheses as a domain expert: which features matter, in which
   direction, with which thresholds, and which interactions ("high A *and* low B").
2. Turn them into a circuit:
   - **Detectors** (layer 1): `lib.hinge(net, 0, u, "col_a", 50, scale=1)` is a ramp above 50; a large scale (6–10) makes it
     a near-step "col_a > 50". Two hinges with opposite direction make a band. A unit with weights on several inputs is a
     linear score (e.g. a hand-set risk score).
   - **AND / OR** (layer 2 or via bias): with step-like units in [0,1], `relu(a + b − 1)` ≈ a AND b; `a + b` read out = OR.
   - **Read-out**: each class logit (or the regression output) is a weighted sum of units plus a bias carrying the prior
     (e.g. log of the class frequency). For regression, sums of hinges give piecewise-linear curves.
   - A purely linear model is a legitimate start (no hidden units needed in spirit — but keep ≥1 hidden layer; you can
     pass a feature through with a relu pair `relu(x)` and `relu(−x)`).
3. Describe every hidden unit you use with `net.describe(layer, unit, "…")`.
4. `python try.py`, read the worst examples, explain the failure to yourself, make a **targeted** fix, try again.
   Stop when it is clearly good or the budget is spent; you don't have to use every try.
5. Finish by writing `CIRCUIT.md` (≤ 20 lines): how the model decides, in plain language, unit by unit at a high level.
   The harness picks your best try by validation score, so make sure the circuit description matches what you built.

Shell commands available: `python try.py`, `python check.py`, `python explore.py`, `ls`, `head`, `wc`. Stay inside this folder.
"""


def spec_json(spec: dict) -> str:
    return json.dumps(spec, indent=1)
