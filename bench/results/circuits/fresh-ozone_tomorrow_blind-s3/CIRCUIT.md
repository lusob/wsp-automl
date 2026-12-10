# Circuit (10 -> 6 relu -> 2)

The model is essentially one rule: **f9 above 8.376 -> c0, below -> c1**, with weak support from f4 and f1.

- **u0 / u1**: distance of f9 above / below 8.376 (midpoint of the train gap 8.318-8.434). Margin slope is 5 per std.
- **u2 / u3**: switch on 0.5 std beyond the threshold and cut the slope to 1 per std, so f9 outliers
  do not give extreme probabilities.
- **u4 / u5**: positive / negative part of `0.2*z(f4) + 0.1*z(f1)`. High f4 and f1 lean c0. This only
  matters when f9 is very close to the threshold.
- **Read-out**: margin = logit(c0) - logit(c1), split evenly (+half / -half). No prior bias.

Not used: f2, f3, f5, f6, f7, f8, f10 (f10 is nearly a copy of f1, r = 0.97).

Result: try 1 of 10, accuracy 1.00, log loss 0.12, **in-sample on the 32 training rows**.
The threshold was chosen by looking at those same rows, and the gap is narrow (0.12 raw, 0.13 std),
so expect errors on unseen rows with f9 roughly between 8.1 and 8.7.
