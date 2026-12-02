# Circuit: hand-set scorecard (57 -> 2 relu -> 2)

The model is one linear "evidence for c1" score, like a credit scorecard. It is passed through a relu pair so a hidden layer exists.

- **score** = prior log-odds (log 22/10 − 0.25) + level weights + numeric slopes.
  - Level weights are the per-level class shares from the profile, turned into log-odds and pulled toward 0 (|w| ≤ 1) because levels are small:
    - f2=L3 +1.0 (the strongest good signal), f2=L0 −0.5.
    - f6=L0 −1.0, f6=L3 +0.3.
    - f15=L3 −0.8, f15=L2/L0 +0.4.
    - f17=L1/L2 −0.7; f14=L2/L6 −0.6, f14=L0 +0.4.
    - f18=L1 −0.5; f20=L1 −0.5; f9=L4 −0.5; f3=L4 +0.5; f19=L4 +0.4.
  - Numeric slopes (per std): f11 −0.5 (large, skewed, amount-like value → c0), f7 −0.4, f12 −0.3.
- **Hidden layer:** u0 = relu(score), u1 = relu(−score), so u0 − u1 = score exactly.
- **Read-out:** c1 logit = 1.5·(u0 − u1), c0 logit = 0. A positive score predicts c1. The 1.5 gain keeps logit gaps at about 1–4.

Result (in-sample, try 1): 90.6% accuracy against a 68.8% majority baseline, log loss 0.276. All c0 rows are correct; 3 of the 22 c1 rows are misclassified. Those three are atypical rows (for example, a very large f11 together with bad levels). I did not tune for them, to avoid overfitting 32 rows.
