# Circuit (14 -> 2 relu -> 2)

The model is a single hand-weighted linear risk score for class c1, passed through a relu pair.

**Score** (z units): `s = -1.0·f14 - 0.6·f2 + 0.5·f3 + 0.5·f7 - 0.5·f13`
- c1 rows have clearly lower f14 and f2 (the two strongest signals, about 1.3–1.4 std apart). The two are correlated (r=0.90), so their weights are kept moderate rather than stacked.
- c1 rows also have higher f3, higher f7 and lower f13 (each about 0.9 std apart), so these three get half weight.
- The other features (f1, f4, f5, f6, f8–f12) showed small or noisy class gaps and are ignored.

**Hidden units**
- u0 = relu(s − 0.8): evidence for c1 above the threshold.
- u1 = relu(0.8 − s): evidence for c0 below the threshold.
  The threshold 0.8 sits between the class means of the score (−1.1 for c0, +2.4 for c1) and is moved toward c1 to reflect the 69% c0 prior.

**Read-out**: logit(c1) − logit(c0) = 1.5·(u0 − u1) = 1.5·(s − 0.8). This gives logit gaps of about 2–5 for clear cases.

Result (in-sample): 90.6% accuracy (trivial baseline 68.8%), log loss 0.30. The 3 errors are rows near the boundary or rows that look strongly like the other class. They were left alone on purpose to avoid overfitting.
