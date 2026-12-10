# Circuit: 14 → 6 (relu) → 2

Score d = logit(c1) − logit(c0) = −2 + 4·F14low − 4·F1high − 2.5·F6top  (logit c0 fixed at 0).
Each detector is a clipped ramp in [0,1] built from a relu pair (unit a − unit b, which saturates at 1).

- **u0/u1 — F14low**: 0 when f14 ≥ −29.05, rising to 1 at f14 ≤ −31.05. This is the main rule: every c1 training row
  has f14 < −30, and every row with f14 above −30 is c0 (15/15). Without it the −2 bias (the c0 prior) wins.
- **u2/u3 — F1high**: 0 when f1 ≤ 10.24, rising to 1 at f1 ≥ 11.24. Among the low-f14 rows, a high f1 points back to c0
  (4 of the 5 rows with f1 > 10.7 are c0). c0 also has the higher f1 overall (mean 8.7 vs 6.8).
- **u4/u5 — F6top**: f6 has only 5 levels. This unit is 1 only at the top level (19.46), which is mostly c0 in the
  low-f14 group (3 of 4 rows). Its weight is smaller (−2.5), so it only nudges the score.

How it decides: predict c1 when f14 is clearly low, unless f1 is high or f6 is at its top level. Confident cases have
|d| ≈ 2–6. Rows near the f14 = −30 boundary get probabilities close to 0.5.

In-sample result: accuracy 0.906 (29/32), against 0.688 for always predicting the majority class. The 3 errors are
single rows that go against the pattern: a c1 row with high f1, a c0 row with very low f14 (−43.8), and a c1 row with f6
at its top level. I left them alone on purpose rather than add rules for single rows.
