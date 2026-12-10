# How the model decides (try 4: 6 -> 8 relu -> 2)

The network adds up evidence for `c1` against `c0`. The sign of the total (the margin) gives the class.

- **Units 0/1, main score:** `1.2*f5 + 1.0*f2 - 0.4*f4 - 0.2*f6` in z units, as a relu pair, times 1.4.
  High f5 and high f2 mean c1. f4 has no class gap of its own, but it moves with f5 inside each class, so it corrects f5.
- **Units 2/3, V shape in f1:** c1 is more common at the extremes of f1 than at its middle level (12.78).
  The margin gains 1.2 per std above the middle and 0.8 per std below it.
- **Units 4-7, unusual f3:** f3 above 48 or below 42 lowers the margin, by at most 1.2 (reached one std outside the range).
- **Bias:** the log class ratio, minus the average contribution of the V and f3 units.

## Reliability
- In-sample accuracy on the 32 training rows is 0.875 (28/32), log loss 0.322. There is no held-out estimate.
- Four tries were used: 0.750, 0.719, 0.812, 0.875. The f4, f1 and f3 terms were added or reshaped after
  seeing the misses on these same rows, so expect lower accuracy on new data.
- f5 and f2 are the best supported. The f1 V (9/12 c1 at the extremes, 8/20 in the middle) and the
  f3 rule (6 of 7 rows are c0) rest on few rows and could be chance.
