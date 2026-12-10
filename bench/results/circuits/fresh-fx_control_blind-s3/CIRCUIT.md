# Circuit (try 2): 6 -> 3 relu -> 2 logits

All inputs are z-scores. `f3` is unused: its class means and quartiles show no signal.

- **u0, evidence for c1**: relu(0.7·f5 + 0.5·f4 − 0.4·f6). Weights are rounded from the class-mean gaps.
- **u1, evidence for c0**: relu of the same score negated, so u0 − u1 is a plain linear score.
- **u2, joint-high exception**: relu(f1 + f2 + f4 − 1.7). It fires when f1, f2 and f4 are high together and votes c0.
- **Read-out**: logit(c1) − logit(c0) = 1.2·(u0 − u1) − 1.5·u2 + 0.2. The bias is the class prior (0.125) plus a
  small offset for u2, which only ever votes c0.

In words: high f5, high f4 and low f6 suggest c1, unless f1, f2 and f4 are all high, which suggests c0.

## How far to trust it
- Accuracy is 27/32 (0.844), log loss 0.467, measured on the same 32 rows used to design it. Expect less on new data.
- The linear score alone (try 1) got 23/32 (0.719).
- u2 is the least certain part. It was added after seeing try 1's worst errors, its threshold was chosen by comparing
  individual training rows, and its gain rests on about four c0 rows. The f2–f4 correlation (+0.63 in c0, −0.24 in c1)
  was seen before that and points the same way, but comes from the same 32 rows.
- Feature names are anonymous, so no domain knowledge supports any of these rules.
- 2 of 10 tries used. The remaining errors are near the boundary with no shared pattern.
