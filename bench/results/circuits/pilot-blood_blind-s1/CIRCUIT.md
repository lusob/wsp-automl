# Circuit: "low f2 AND high f3 → c0"

Architecture: 4 → 2 (sigmoid) → 2 logits.

**Layer 1 (detectors)**
- `u0` — *f2 low*: sigmoid step, ≈1 when f2 < 11.4 (threshold midway between observed 10.86 and 11.88).
- `u1` — *f3 high*: sigmoid step, ≈1 when f3 > 15.8 (threshold midway between observed 15.61 and 16.02).

**Read-out**
- logit(c0) = 1.5·u0 + 1.5·u1 − 2.6; logit(c1) = 0.
- Both detectors on → +0.4 (predict c0, ~60%): in train this cell has 6 c0 / 4 c1.
- One or none on → −1.1 / −2.6 (predict c1, 75–93%): outside the cell there are 2 c0 / 18 c1.
- The bias carries the c1-majority prior; the AND comes from needing both units to overcome it.

f1/f4 (perfectly correlated with each other) and the remaining spread inside the cell showed no
clean, general threshold, so they are deliberately left unused to avoid fitting individual rows.

Result (try 1, in-sample): accuracy 0.8125 vs 0.75 majority baseline, log loss 0.464.
