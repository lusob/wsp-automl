# Circuit: "recent AND frequent → c0"

Data reads like recency/frequency/monetary/time: f1 = months since last event, f2 = count,
f3 = 250·f2 (redundant, unused), f4 = tenure (unused). Every c0 row is recent (f1 ≤ 4) and most are frequent.

Network 4 → 8 → 2 → 2, relu.
- **Layer 1 (4 exact 0/1 steps, each a relu pair `relu(s+.5) − relu(s−.5)` with 1/raw-unit slope;
  inputs are integers, thresholds at half-integers):**
  - u0/u1: A = f1 ≤ 3   - u2/u3: B = f1 ≤ 4
  - u4/u5: C = f2 ≥ 6   - u6/u7: D = f2 ≥ 8
- **Layer 2 (AND gates, `relu(step1 + step2 − 1)`):**
  - v0 = A AND C: recent and frequent
  - v1 = B AND D: slightly less recent but very frequent
- **Read-out:** logit(c0) − logit(c1) = −2.4 + 4.2·v0 + 4.4·v1. The bias carries the ~2/25 c0 rate outside the
  region, and a single gate lifts the c0 probability to ~0.86, matching the 6/7 c0 rate inside the region.

Result (in-sample, try 1): accuracy 0.906 (29/32), log loss 0.29, against a 0.75 baseline. Misses: (2,1,·,2) is an exact
duplicate of a c1 row. (2,2,·,10) is a recent but infrequent c0. (2,6,·,75) is a c1 that is recent but has a low rate over its long
tenure. Fixing those would mean fitting single rows, so they were left alone.
