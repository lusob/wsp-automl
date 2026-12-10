# Circuit

One hidden layer, 4 ReLU units, all reading the same hand-set score `s` (features in z units):

`s = 1.6 + 1.6·f9 + 0.5·f4 + 0.5·f5 + 0.5·f7 + 0.3·f1 + 0.2·f10 − 0.4·f2 − 0.4·f11`

- **u0** `relu(s)`: evidence for c1. High f9 is the main driver.
- **u1** `relu(−s)`: evidence for c0. Low f9, f4, f5, f7, f1 and f10, or high f2 and f11.
- **u2** `relu(s − 4)`, **u3** `relu(−s − 4)`: the part beyond a margin of 4, mostly subtracted to limit confidence.
- **Read-out**: `logit(c1) − logit(c0) = s`, with slope 0.2 beyond ±4. Predict c1 when `s > 0`.

Weights were chosen from class means and by working out scores for the borderline rows by hand; nothing was fitted.
f3, f6 and f8 are unused because their class means barely differ. The bias is positive because c1 is the majority.

Result (1 of 10 tries used): accuracy 31/32, log loss 0.158. This is **in-sample**, so expect lower on new data.
The one miss is a c0 row with low f4 (8.45) but c1-like f1, f5 and f7. A steep f4 cutoff would
fix it, but that would be fitting a single row, so it was left out.
