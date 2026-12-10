# Circuit: additive score for c1 (12 -> 6 relu -> 2)

Margin = logit(c1) - logit(c0), split evenly over the two logits. It starts at -2.8 (c0 by default).

- **u0, u1: low f3.** Saturating ramp, 0 above -8.5 and 1 below -10.5; adds up to +2.2. No c1 row has f3 above -9.1.
- **u2: f6 at its high level.** -2.0. None of the 7 high-f6 rows is c1.
- **u3: f9 at its high level.** -1.0. Weak: based on a single row.
- **u4: f1 at its low level.** +0.5. Weak: 2 of 5 such rows are c1, against 5 of 27 otherwise.
- **u5: f7 is L2 or L5 AND low f3.** +0.9 per 4 raw units of f3 below -8.5.
- f2 and f8 are constant; f4 and f5 show no clear trend by class. All four are ignored.

**Decision.** Low f3 alone gives p(c1) of about 0.35; adding low f1 gives about 0.48, still c0. Without u5 the
margin never exceeds -0.1, so in practice c1 is predicted only when f7 is L2/L5, f3 is low and f6 is not high.

**Result and limits.** One try: in-sample accuracy 0.844 (27/32) against 0.781 for the majority class, log loss 0.387.
It finds 2 of 7 c1 rows with no false alarms. The whole gain over the majority is those 2 rows, both from u5,
whose rule was chosen after seeing them, so it may not hold on new data. The 5 misses overlap with c0 rows and
were left alone rather than memorised.
