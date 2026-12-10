# Circuit (try 2: 7 relu units, one hidden layer)

The logit difference c1 − c0 is the sum of three hand-set pieces plus a bias of +0.3.

- **u0, u1: linear score.** 0.3·f2 + 0.7·f3 + 0.45·f5 − 0.2·f4 − 0.2·f6 (z units), passed through as a relu pair.
  A high score means c1. f3 and f5 are anti-correlated, and c1 tends to be high on their sum.
- **u2: f2 high AND f6 low.** Adds 0.6 per std of f2 above its mean, only when f6 = 23.39.
  In that group c1 has clearly higher f2; in the f6 = 26.94 group it does not.
- **u3–u6: f1 band.** u3 − u4 − u5 + u6 is 1 at f1 = 11.30 and 12.78 and 0 at the other three levels.
  It subtracts 0.7, i.e. leans c0 (those levels are 9 c0 / 5 c1 in train).

## How far to trust it
- In-sample accuracy is 0.750 (24/32), log loss 0.598; always guessing c1 gives 0.531. There is no held-out estimate.
- Signs, thresholds and the choice of pieces came from looking at these same 32 rows, so expect lower accuracy on new data.
- Single-feature class gaps are at most about 0.4 std. The f1 band is the weakest piece: it gained one net row
  (0.719 → 0.750) and has no domain reason behind it, since the features are anonymous.
- 2 of 10 tries used. I stopped because the remaining errors share no pattern, and fixing them would mean memorising rows.
