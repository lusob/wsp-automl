# Circuit (try 1: 10 -> 5 relu -> 2)

The model adds up evidence for `c0`; if the total is negative it predicts `c1`.

- **u0 / u1, evidence score** (a relu pair, so together they pass a signed linear score):
  `0.5 + 1.0*f10 + 0.7*f7 + 0.4*f9 + 0.35*f2 + 0.3*f6 + 0.3*f1`, all in z units.
  High values mean `c0`. f10 leads because it separates the classes best; f1 is small because it nearly duplicates f10.
- **u2, f10 below -4.8**: extra push to `c1` (no training c0 row has f10 under -5).
- **u3, f10 above -1.5**: extra push to `c0`.
- **u4, f9 below 8.2**: mild extra push to `c1` (no training c0 row has f9 under 8).

Read-out: margin = 1.4*u0 - 1.4*u1 - 1.5*u2 + 0.8*u3 - 0.5*u4, split evenly between the two logits.
f3, f4, f5 and f8 are unused: their class differences are small for 32 rows.

Weights were set by hand from class means, binned counts and reading the rows; nothing was fitted.
In-sample accuracy is 31/32 (log loss 0.18). The weights were chosen on these same rows, so expect less on new data.
The one miss is a c1 row with f10 = -1.93 that looks like c0; it was left alone rather than patched.
