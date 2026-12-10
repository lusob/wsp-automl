# Circuit (10 -> 6 relu -> 2)

The network computes one margin, logit(c1) - logit(c0), split evenly over the two logits.
It starts at **+2.2** (c1 by default; 75% of training rows are c1) and three rules move it.

- **Rule A, low f4 -> c0 (u0, u1).** Ramp from 0 at f4 = 19.80 to 1 at f4 = 19.55, then flat. Worth up to -4.6.
  With no other rule active, the decision flips at f4 of about 19.68. This covers 6 of the 8 c0 training rows.
- **Rule B, low f10 together with high f8 -> c0 (u4, u5).** Score = (8 - f10)/4.665 + 0.5 * z(f8).
  Only the part above 0.6 counts, capped at 2.2, times -2.5 (up to -5.5). This covers the other 2 c0 rows.
- **Rule C, high f4 -> slightly more c1 (u2, u3).** Ramp from f4 = 19.80 to 20.20, then flat. Worth up to +0.8.

Each rule is a pair of relu units: one starts the ramp, the other cancels it past the cap, so outliers cannot
produce extreme logits. f1, f2, f3, f5, f6, f7 and f9 are not used.

## Caveats
- Result: 1 try, accuracy 1.00, log loss 0.158, measured on the same 32 rows used to choose the thresholds.
  It is not an estimate of accuracy on new data.
- The f4 cut sits in a narrow gap (highest c0 under Rule A 19.661, lowest c1 19.708), so its exact place is uncertain.
- Rule B was designed around very few rows (2 c0 rows depend on it) and is the least certain part.
