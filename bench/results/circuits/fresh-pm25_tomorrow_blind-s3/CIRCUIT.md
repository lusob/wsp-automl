# Circuit: one-feature clipped ramp on f5

**Rule:** the higher f5 is, the more likely the row is c1. The decision boundary is at f5 = -28.862 (raw).
This is the midpoint between the highest c0 value (-28.871) and the lowest c1 value (-28.853) in the training data.
f10 is almost the same signal (r = 0.97 with f5), but it is noisier near the boundary, so I left it out. f4 and f8 point
the same way but separate the classes less cleanly.

**Hidden layer (2 relu units, both read only f5, slope 1 per raw unit):**
- u0 = relu(f5 + 29.6): a ramp that starts at f5 = -29.6.
- u1 = relu(f5 + 28.1): the same ramp starting at -28.1. Subtracting it caps the signal.
- u0 - u1 = clip(f5 + 29.6, 0, 1.5) is a bounded "how high is f5" score.

**Read-out:** logit(c1) - logit(c0) = 4 * (u0 - u1) - 4 * 0.738 = 4 * (f5 + 28.862), clipped to about ±3.
- f5 ≤ -29.6 → difference -2.95 (confident c0); f5 ≥ -28.1 → +3.05 (confident c1).
- Within ±0.1 raw of the boundary the model stays near 50/50. Training rows there have a small margin,
  so low confidence is appropriate.

**Result (try 1, in-sample):** accuracy 1.000, log loss 0.189 (majority baseline 0.531).
