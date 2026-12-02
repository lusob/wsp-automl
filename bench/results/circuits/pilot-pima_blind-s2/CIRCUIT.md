# Circuit: one hand-set risk score (8 → 2 relu → 2)

The data shows c1 rows have lower f5, f8, f4 and (weakly) f2 than c0 rows; no other feature
separates the classes meaningfully, so the model is a single linear "c1 risk" score.

- Score s = −0.9·z(f5) − 0.9·z(f8) − 0.5·z(f4) − 0.5·z(f2)  (z = standardized input).
  Weights follow the strength of each feature's class-mean gap (f5, f8 strongest).
- Threshold T = 0.45: class means of s are ≈ +1.4 (c1) and ≈ −0.7 (c0); the threshold sits a bit
  above the midpoint because c0 is the majority (66%).
- Hidden u0 = relu(s − T): how far the row is above the threshold (evidence for c1).
- Hidden u1 = relu(T − s): how far it is below (evidence for c0). Together they pass s − T through.
- Read-out: logit_c1 = 2·(u0 − u1), logit_c0 = 0. So P(c1) = sigmoid(2·(s − 0.45)); a row
  1.5 score units from the threshold gets a logit gap of 3.

Result (in-sample, try 2): accuracy 0.8125 (majority baseline 0.656), 3 errors per class.
The remaining errors are rows that look typical on every strong feature, so I left them alone.
