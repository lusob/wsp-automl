# Circuit: hand-set additive scorecard (59 -> 9 relu -> 2)
The model is a credit-style points table. Each hidden unit detects one categorical level, or a group of
levels, that has a clear good or bad class share. Its input weight is 1 and its bias is 0, so relu passes the 0/1 indicator through unchanged.
The read-out adds up the points and splits the total evenly between the two logits.

| unit | fires when | points toward c1 |
|---|---|---|
| u0 | f1 = L3 (88% c1) | +1.5 |
| u1 | f1 = L1 (80% c0) | -1.5 |
| u2 | f6 in {L4, L1} (all c1) | +1.5 |
| u3 | f12 = L3 (all c1) | +1.5 |
| u4 | f15 not L1 (minority level, riskier) | -1.0 |
| u5 | f7 = L3 (88% c1) | +0.7 |
| u6 | f17 in {L3, L2} (all c1) | +1.0 |
| u7 | f7 = L4 (only c0) | -1.0 |
| u8 | f14 = L0 (another payment plan, 43% c0) | -1.5 |

score = sum(points) - 0.25 (no evidence leans slightly to c0); logit_c1 = +0.4*score, logit_c0 = -0.4*score.
Predicts c1 when net evidence is positive; margins ~1-4 logits. Numeric columns are unused (class means barely differ).
In-sample result: 30/32 (93.75%). The two misses are c1 rows that sit near the boundary.
