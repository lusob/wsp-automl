# Circuit (try 2): 10 -> 8 relu -> 2

The model adds evidence into one margin, logit(c1) − logit(c0), split ± half to each logit.
Each piece of evidence is a pair of relus: one starts a ramp, the other flattens it, so outliers cannot dominate.

- **Bias −1.2**: with no evidence for c1 the model leans c0 (7 of the 9 such training rows are c0).
- **u0/u1, f1 high → c1 (+3.2)**: ramp from 44.16 to 44.20. On its own it flips the decision at f1 ≈ 44.175.
- **u2/u3, f9 low → c1 (+2.8)**: ramp from 9.60 down to 9.20. All 8 training rows with f9 < 9.4 are c1.
- **u4/u5, f2 high → c1 (+2.5)**: ramp from 45.10 to 45.35. All 6 training rows with f2 > 45.25 are c1.
- **u6/u7, f4 low → c0 (−0.5)**: ramp from 19.70 down to 18.70. Weak support for the f1 rule.

In words: predict c0 when f1 is low, unless f9 is low or f2 is high; otherwise predict c1.
f3, f5, f6, f7, f8 and f10 are unused: no clear, general signal in 32 rows.

**Result**: 29/32 correct (0.906), log loss 0.34, against 0.75 for the majority class. This is in-sample: the thresholds
were chosen by looking at the same 32 rows, so expect lower accuracy on new data.
**Known errors**: one c0 row with high f1 (44.22) and two c1 rows with low f1 (44.11, 44.14) and no override.
They were left wrong on purpose, since fixing them would mean memorising single rows.
