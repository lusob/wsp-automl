# Circuit (try 2: 10 -> 5 relu -> 2)

The model adds up evidence into one margin, logit(c1) - logit(c0), split evenly over the two logits.

- **Bias -2.0**: with no evidence, predict c0.
- **u0, u1 - low f9 (main rule)**: u0 - u1 is a ramp, 0 at f9 >= 8.80 and 1 at f9 <= 8.60. It adds up to +3.6 for c1.
  It saturates, so extremely low f9 counts no more than moderately low f9.
- **u2 - low f4**: below 14, adds +0.6 per std for c1.
- **u3, u4 - graded score (relu pair, i.e. linear)**: in z units, -0.4 f1, -0.4 f10, +0.3 f5, -0.2 f7, -0.2 f2.
  f1 and f10 are near-duplicates (r = 0.95), so they share one effect. High f1/f10 can outweigh borderline f9.
- **Unused**: f3, f6, f8 (f3 and f8 have weak class differences; f6 was left out for simplicity).

How it was set: weights were chosen by hand from class means and from reading the 32 training rows.
After try 1 (28/32) the f9 ramp was moved from 8.50-8.80 to 8.60-8.80, centring it on the observed class gap near 8.70.

Result: 30/32 (0.9375), log loss 0.205. This is **in-sample**: the same rows were used to pick the thresholds,
so expect lower accuracy on new data. The f9 cut-off is the most fragile part, as several rows lie close to it.

Known misses: two c0 rows with low f9 (6.91 and 8.65). They were left wrong rather than patched individually.
