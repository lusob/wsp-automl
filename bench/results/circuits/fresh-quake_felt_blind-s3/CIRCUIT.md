# Circuit (8 -> 7 relu -> 2)

Rule: **c1 by default; c0 when f1 is high, unless f6 is raised or f5 is low.**
The units add up to one score (logit c0 − logit c1), split evenly over the two outputs.

- **Prior:** −3, so a row with low f1 is c1 (about 95%).
- **u0, u1 – f1 ramp:** adds 0 at f1 = 12, rising to +4.2 at 13.2, then flat.
- **u2 – very high f1:** adds +0.5 per unit of f1 above 14.
- **u3, u4 – f6 veto:** subtracts 4.5 per unit of f6 above 23.95, capped at −4.5 (f6 = 24.95).
- **u5, u6 – f5 veto:** subtracts 1.5 per unit of f5 below 18, capped at −3 (f5 = 16).
- f2, f3, f4, f7 and f8 are unused. f8 mostly repeats f1 (r = 0.81).

Result: try 1 of 10, accuracy 32/32, log loss 0.110. This is in-sample: the thresholds were chosen by
reading the same 32 rows, so it does not estimate accuracy on new data.

Confidence: "high f1 -> c0" is the best supported part. The vetoes are weaker: they rest on 4 c0 rows and
a few high-f1 c1 rows. The f5 veto is needed for only two rows at most, and the low end of the f1 ramp
is set by a single c0 row (f1 = 12.96).
