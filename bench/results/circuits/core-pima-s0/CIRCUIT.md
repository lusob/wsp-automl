# Circuit: hand-drawn additive diabetes risk score (8 → 40 relu → 2; 32 units used; try 2, val acc 0.770)

The tested_negative logit is fixed at 0. The tested_positive logit = intercept + the sum of per-feature log-odds curves.
I read each curve off the training bin rates (positive rate per bin → log-odds relative to the 34.8% base rate), then
shrank it because features overlap (age and preg; mass and skin). Each curve is flat at both ends and built from relu
hinges, one at each knot, with the output weight set to the change in slope at that knot.

- **Glucose (u0–u3)**: the main driver. −1.6 below 97, quickly rising to −0.3 at 108, 0 at 130, +1.3 at 165 and above.
- **Missing glucose (u4)**: plas = 0 means missing, so relu(40 − plas) adds back about +1.4 and cancels the low-glucose penalty.
- **BMI (u5–u8)**: −1.2 below 24, rising to +0.1 at 29.5, +0.4 at 40, +0.8 at 46 and above. **u9** cancels the penalty when mass = 0 (missing).
- **Age (u10–u14)**: −0.75 at 23, peaks at +0.65 around 45, falls back to −0.2 by 65 (older patients in this sample test positive less often).
- **Pedigree (u15–u17)**: −0.5 at 0.15, rising to +0.5 at 0.85 and above.
- **Pregnancies (u18–u19)**: small, −0.15 at ≤1.5 rising to +0.3 at ≥7 (most of this effect is already carried by age).
- **Measured-low bands** (4 hinges each: ramp in, cap, ramp out, cap). A value of 0 means "not measured" and stays neutral.
  - **u20–u23 insulin measured and 1–90**: −1.1. Only 4–9% of these patients test positive.
  - **u24–u27 diastolic pressure measured and 1–58**: −0.8.
  - **u28–u31 skinfold measured and 1–15**: −0.3.
- **Intercept**: −0.32 (prior log-odds −0.62, plus 0.3 because try 1 under-called positives), plus each curve's left-end value; total −4.52.

Logits stay in about [−5, +3], so confident cases have differences of 2–4. Remaining errors are mostly positives with
glucose of 93–128 and few other risk factors, plus negatives with high glucose. These look like label noise that this
additive score cannot separate.
