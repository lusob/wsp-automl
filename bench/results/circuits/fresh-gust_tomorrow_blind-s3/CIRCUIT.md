# Circuit: f5 gate + linear c1 score (14 -> 4 relu -> 2)

**Idea.** `f5` sits at a hard cap (-15.99) in most rows. Rows clearly below the cap are almost always c0 (14 of 16).
Among rows at or near the cap (8 c1 and 8 c0), c1 rows have lower `f11`, `f6` and `f3`. These are the strongest
marginal directions in the data profile.

**Layer 1**
- u0 / u1: a relu pair `relu(S)`, `relu(-S)` that passes the linear score
  `S = -z(f11) - 0.5·z(f6) - 0.5·z(f3)` through unchanged (u0 - u1 = S).
- u2 / u3: two steep hinges on `f5 > -16.03` (scale 30). The second is shifted by 1, so u2 - u3 is a clean 0/1 step called "gate".

**Read-out** (the c0 logit is fixed at 0)
- `logit_c1 = (S - 0.6) - 3·(1 - gate)`
- Near the cap: predict c1 when S > 0.6.
- Below the cap: a 3-logit penalty makes the prediction c0 unless S is extreme (> 3.6).
- Logit differences stay in about ±3, so the probabilities are moderate.

**Result (in-sample, try 2):** accuracy 0.844 (majority baseline 0.688), log loss 0.54. There are 4 false negatives
(2 c1 rows below the f5 cap, 2 c1 rows near the cap with high f11) and 1 false positive. I did not add rules
to fix these individual rows.
