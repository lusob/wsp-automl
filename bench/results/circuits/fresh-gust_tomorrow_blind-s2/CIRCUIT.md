# Circuit: one-feature rule on f2 with a capped c1 side

Exploration: f2 is the strongest feature (class means 37.43 vs 36.68, 1.4 std apart). Sorted by f2, every
row above 37.065 is c0 (20/20); below it there are 10 c1 and 2 c0. f14 is almost a copy of f2 (r=0.96).
f7 (low → c1) helped a little on its own, but any weight on it flipped rows sitting right at the f2 threshold, so it was dropped.

Network: 14 → 3 (relu) → 2. Only f2 is read.
- u0 = relu(z_f2 − z(37.065)): how far f2 is above the threshold, in std units → evidence for c0.
- u1 = relu(z(37.065) − z_f2): how far f2 is below the threshold → evidence for c1.
- u2 = relu(z(36.79) − z_f2): same ramp, starting 0.5 std lower. It is subtracted from u1, so the c1 evidence
  stops growing below ~36.79 (a clipped ramp).
- Read-out: logit(c1) − logit(c0) = 4·(u1 − u2) − 4·u0, split ±½ across the two logits, no bias.
  At the threshold p = 0.5. Higher f2 means more confident c0 with no limit, because no c0-side exceptions
  were seen. Lower f2 caps at a logit gap of +2 (p(c1) ≈ 0.88), which reflects the 10:2 class mix seen below the threshold.

Result (in-sample): accuracy 30/32 = 0.9375, log loss 0.323 (majority baseline 0.6875).
The two errors are c0 rows with f2 ≈ 36.4–36.5. They both have high f7, but so does one c1 row,
so no simple general rule separates them, and I left them alone rather than overfit.
