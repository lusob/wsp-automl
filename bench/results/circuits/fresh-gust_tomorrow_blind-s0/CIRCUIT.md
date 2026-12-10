# Circuit: "mid f1 AND low f13+f14 → c1"

Net: 14 → 6 → 2 → 2, relu. One rule plus a prior. Only f1, f13 and f14 are used.

**Layer 1 (detectors, built from pairs of ramps clipped to [0,1] steps)**
- u0−u1 = step **f1 > 4.5**. No c1 row in train has f1 below 5.6.
- u2−u3 = step **f1 < 10**. 7 of the 10 c1 rows have f1 between 5.6 and 8.7.
- u4−u5 = step **z(f13)+z(f14) < −0.58**. Low f13 and low f14 were the two strongest c1 signals (d ≈ −0.65 std each).

**Layer 2**
- h0 = relu(A + B + C − 2) is the AND of all three: f1 in the mid band *and* a low f13+f14 score.
- h1 = relu(1 − A) is "f1 below 4.5": extra c0 evidence (all 8 such rows are c0).

**Read-out** (c0 logit = 0)
- c1 logit = −1.2 + 3.4·h0 − 1.1·h1.
- When the rule fires: p(c1) ≈ 0.9. With f1 < 4.5: p(c1) ≈ 0.09. Everywhere else: p(c1) ≈ 0.23, which matches the training rate in that region.

**Result (in-sample):** 28/32 = 87.5% (baseline 68.8%), log loss 0.342, no false positives.
Misses: three c1 rows with high f1 (≈14) that look like nearby c0 rows, and one mid-band c1 whose f13+f14 is not low.
I left these alone instead of adding row-specific rules.
