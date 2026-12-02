# Circuit: clinical diabetes risk score (8 -> 3 relu -> 2)

The model is a hand-written clinical logistic risk score plus one correction for insulin, which is missing for many rows.

**Risk score (log-odds of tested_positive), per raw unit:**
-8.4 + 0.035·glucose + 0.09·BMI + 0.12·pregnancies + 0.9·pedigree + 0.015·age − 0.013·diastolic BP.
Glucose dominates. With average other values the 50% point is around glucose 140. Obesity, many pregnancies, family history (pedigree) and age all add risk.

- **u0 = relu(score)**, **u1 = relu(−score)**: a relu pair that passes the linear score through exactly (u0 − u1 = score).
- **u2 = relu((insulin − 80)/σ)**: measured 2-hour insulin above 80. Insulin = 0 means "not measured", so it contributes nothing.
  A high insulin at a given glucose means the pancreas is still compensating, so it lowers risk by 0.0025 log-odds per µU/ml above 80.

**Read-out:** logit_pos − logit_neg = (u0 − u1) − 0.0025·(insulin − 80)₊, split symmetrically across the two logits.
Prediction is positive when the corrected score is above 0. Logit differences fall in roughly ±3 for typical patients.

**Result (in-sample, 32 rows):** 81.25% accuracy against a 65.6% majority baseline, log loss 0.452.
Remaining errors are atypical cases: a positive with glucose 80; positives with glucose 119–130 and a normal BMI; and young, nulliparous negatives with glucose 143–165. I left them alone instead of fitting individual rows.
