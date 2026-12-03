# Circuit: 13 -> 4 (relu) -> 2, all weights set by hand

**Idea:** one strong threshold rule on f5, plus a simple evidence score that sets how confident the model is.

**Layer 1**
- **u0 / u1 = relu(+score) / relu(-score)**: a relu pair passing through a linear "c1 evidence" score in z units:
  `score = 0.5·(-z_f13 - z_f5 - z_f2 - z_f3 + z_f4)`. Each feature with a clear class-mean shift gets the
  same weight, signed by its direction: low f13, f5, f2, f3 → c1; high f4 → c1. Equal weights keep it
  naive-Bayes-like rather than fitted.
- **u2 / u3 = near-step "f5 < -16.12"**: a steep ramp on f5 (30 per std) and its copy shifted by 1, so
  `u2 - u3` is a clamped 0/1 step. f5 stays at a hard ceiling (-15.99) for about half the rows, mostly c0. Being clearly
  below that ceiling is the best single sign of c1 (26/32 on its own).

**Read-out:** `logit(c1) - logit(c0) = 0.7·score + 1.6·step(f5) - 0.85`. These weights are split symmetrically
across the two logits.
- When the step is on, the default is c1. Only a strongly negative score turns it to c0.
- When the step is off, the default is c0. Only a strongly positive score turns it to c1.
- The -0.85 bias centres the step and leans slightly toward c0, the majority class (56%).
- The logit scale was lowered by about 20% in try 3. Predictions stayed the same and log loss fell from 0.549 to 0.507.

**Result (in-sample):** accuracy 0.781 (25/32) vs 0.5625 for always predicting the majority class. Log loss 0.507.
The remaining 7 errors were left alone on purpose:
- 4 rows carry strong evidence for the wrong class.
- 3 rows sit right at the f5 threshold, where neighbouring rows 0.01 apart have opposite labels.
