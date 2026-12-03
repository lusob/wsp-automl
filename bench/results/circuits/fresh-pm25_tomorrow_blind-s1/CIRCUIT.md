# Circuit: 12 -> 6 relu -> 2

The decision is a score D = logit(c1) - logit(c0); the logits are +D/2 and -D/2.

**Main signal is f10** (c1 mean 8.6 vs c0 mean 3.1; c1 rows sit almost all above ~7.75).
- u0 = relu(f10 - 7.3), u1 = relu(f10 - 8.2), both in raw units. u0 - u1 is f10 clipped to the band [7.3, 8.2].
- That band maps linearly onto -3 .. +3 of D, so the step is centred at f10 = 7.75. Very low f10 gives a confident c0 (D = -3), and f10 >= 8.2 gives a confident c1 (D = +3).

**Secondary signal is f8**, where lower values mean c1 (c1 mean -43.75 vs c0 mean -39.74). It is centred at the class midpoint, -41.75.
- u2 = relu(f8 + 41.75) pushes toward c0 and u3 = relu(-41.75 - f8) pushes toward c1.
- u4 = relu(f8 + 35.75) and u5 = relu(-47.75 - f8) cancel u2 and u3 beyond ±6 raw, so outliers can't take over.
- The weight is 0.15 per raw unit, so f8 adds at most ±0.9 to D. It only decides rows near the f10 boundary (e.g. f10 ≈ 7.79 with f8 -40.3 → c1, and the same f10 with f8 -38.6 → c0). It can't overturn a clear f10 verdict.

Result on the training data (in-sample): accuracy 31/32, log loss 0.197.
The only miss is one c1 row with f10 = 7.11, deep in c0 territory. I left it alone instead of adding a rule for a single row.
