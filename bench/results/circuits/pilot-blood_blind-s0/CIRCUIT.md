# Circuit (sigmoid, 4 -> 4 -> 3 -> 2)

The default answer is c1 (75% of rows). c0 only happens when f2 is low, and then mostly when f1 is also low.
f4 is a perfect mirror of f1 (r = -1), so only f1 is used. f3 is ignored because its class means are almost the same.

**Layer 1: step detectors (sigmoid steps in raw units)**
- u0 `f2 low`: f2 < 11.1. All 15 rows above this are c1.
- u1 `f1 low`: f1 < 12.45 (same as f4 high).
- u2 `f2 at floor`: f2 < 10.5 (the lowest f2 level, 10.34).
- u3 `f1 below median`: f1 < 14.

**Layer 2: rules**
- v0 strong c0 rule = u0 AND u1 (sigmoid(6a+6b-9)). Fires on 4 rows, all c0.
- v1 weak c0 rule = u2 AND u3. Fires on 3 rows: 2 are c0, 1 is c1.
- v2 = u0 passed through, so a low f2 lowers c1 confidence even when neither rule fires.

**Read-out (logit c1 - logit c0)**
- f2 high: +2.5 (p(c1) ≈ 0.92).
- f2 low, no rule: about +1.1 (p(c1) ≈ 0.75).
- Weak rule: about -0.5 (leans c0).
- Strong rule: about -3.5 (confident c0).

**Result:** 29/32 in-sample (trivial baseline 24/32), log loss 0.265. Remaining errors: two rows with identical
features but different labels, and one c0 row with high f1 and floor f2, which no general rule separates.
