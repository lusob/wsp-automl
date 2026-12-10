# Circuit: one volatility ramp (6 -> 2 -> 2, relu)

**Rule:** predict `up` when 20-day volatility is above 0.345%, otherwise `down`.

- **Unit 0**: rises from 0 at volatility 0.245%, reaching 1 at 0.445%. Pushes towards `up`.
- **Unit 1**: starts at 0.445% with the same slope and is subtracted, so the ramp (u0 - u1) stays in [0, 1].
- **Read-out**: logit(up) - logit(down) = 1.2 * (ramp - 0.5), so P(up) only ranges from 0.35 to 0.65.

**Unused inputs (weight 0):** 1, 5 and 20-day returns, weekday, emerging-market flag. Their class differences
in 32 rows were small or non-monotonic.

**How the numbers were chosen:** the threshold sits in a gap in the training values (0.325 to 0.360), picked by
looking at class counts: 11/15 `up` above it, 4/17 below. The ramp width and logit size were set by judgement.

**Evidence:** 1 of 10 tries used. Accuracy 0.750 (24/32), log loss 0.611, majority baseline 0.531. This is
in-sample: the threshold was chosen on the same rows it is scored on.

**Caveat:** volatility has no strong theoretical reason to predict direction. The link may be chance or specific to
this period, and next-day FX is close to a coin flip, so expect out-of-sample accuracy much nearer 50%.
