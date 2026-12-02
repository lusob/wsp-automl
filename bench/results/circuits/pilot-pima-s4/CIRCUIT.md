# Circuit: hand-set diabetes risk score (8 -> 4 relu -> 2)

The model is essentially a clinician's additive risk score with two glucose extremes added on top.

- **Score** s = −0.6 + 0.035·(glucose) + 0.09·(BMI) + 0.12·(pregnancies) + 0.95·(pedigree) + 0.015·(age) − 0.013·(diastolic BP),
  with all features centred on the training mean (per-raw-unit slopes, converted to z-units with `lib.per_raw`).
  The slopes are typical clinical magnitudes for this population: glucose dominates, then BMI, parity and family history; age adds a little,
  and higher diastolic BP, given everything else, slightly lowers risk. Skin fold and insulin are ignored because they are mostly missing and noisy.
  The −0.6 offset puts the average patient at about 1/3 risk, which matches the prevalence.
- **u0 = relu(s)**, **u1 = relu(−s)**: a relu pair that passes the score through unchanged (u0 − u1 = s).
- **u2**: a ramp for glucose above 155 mg/dL (2 per std). Frank hyperglycaemia adds risk beyond the linear term.
- **u3**: a ramp for glucose below 95 mg/dL (2 per std). Clearly normal glucose is extra reassurance.
- **Read-out**: logit_pos − logit_neg = u0 − u1 + u2 − u3, split symmetrically (±0.5) between the two logits.
  Predict positive when this is above 0.

Result (in-sample, try 1): accuracy 0.75 vs 0.656 majority, log loss 0.48. A calibration tweak (offset −0.3, try 2) made results worse and was reverted.
The remaining errors are positives with normal glucose (102–124) and modest BMI, which no simple rule separates from the negatives.
