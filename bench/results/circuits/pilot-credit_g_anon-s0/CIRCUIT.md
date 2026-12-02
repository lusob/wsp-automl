# Circuit: hand-set scorecard, 54 → 3 (relu) → 2

The model is a credit-style additive scorecard. A single "goodness" score s is built by hand
(positive means c1). Logit difference c1 − c0 = s − 0.6·(large-f5 hinge).

**Score s** (bias +0.6 = prior toward the majority class c1):
- f1: L3 +1.5, L2 +1.0, L0 −0.2, L1 −1.5 (strongest single signal)
- f2 (numeric, higher = worse): −0.8 per std
- f5 (numeric, higher = worse): −0.4 per std
- f4: L6 +0.8, L8 +0.5, L4 −1.0, L0 −0.8
- f12: L3 +1.0, L2 −0.8
- f6: L0 −0.5, L1/L3/L4 +0.3
- f15: L0 −1.0

**Hidden units**
- u0 = relu(s): evidence for c1. Read out +0.5 to c1 and −0.5 to c0.
- u1 = relu(−s): evidence for c0. Read out −0.5 to c1 and +0.5 to c0. Together, u0 and u1 pass s through linearly.
- u2 = relu(z_f5 − z(5000)): a hinge for very large f5 values. It adds 0.6 per std of risk above 5000
  (read out −0.3 to c1, +0.3 to c0), on top of the linear f5 term.

Weights were chosen from the class shares by level and the class means. Nothing was fitted.
In-sample result: 31/32 correct (try 2). The one miss is a c1 row with f1=L1 and long f2. Fixing it would mean
fitting a rule to that single row, so it was left alone.
