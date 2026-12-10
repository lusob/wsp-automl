# Circuit

One hidden layer, 4 relu units, all reading the same hand-set score (z units, high = `c1`):

`s = 0.80*f9 + 0.25*f4 - 0.40*f2 + 0.25*f10 + 0.10*f1 + 0.10*f5`

- **f9 / f4** (r = 0.92): low values point to `c0`. This is the strongest signal.
- **f2 / f10** (|r| = 0.94): high f2 with low f10 points to `c0`, even when f9 is average.
- **f1 / f5**: weak support; low values point to `c0`.
- f3, f6, f7, f8 and f11 are unused.
- The two blocks trade off: a very high f9 outweighs a high f2, and a low f2 can rescue a low f9.

Units (boundary at s = -0.36, below the mean because `c1` is the majority):
- u0: distance above the boundary, evidence for `c1`. u1: distance below it, evidence for `c0`.
- u2 / u3: start 1.0 beyond the boundary and cut the logit slope from 4 to 1, limiting over-confidence.

How it was set: by reading the 32 rows and the class means, then checking about 8 rows near the boundary
by hand arithmetic. The weights and boundary were chosen so those rows fall on the correct side.
Result (try 1 of 10): 32/32 in-sample, log loss 0.080. This is the data used to choose the weights, so it is
not an estimate of accuracy on new rows. Three rows sit within 0.1 of the boundary (p = 0.55-0.59).
