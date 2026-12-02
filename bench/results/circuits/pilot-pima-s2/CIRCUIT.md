# Circuit: clinician risk score + "high glucose in an obese woman"

Net: 8 -> 14 -> 13 -> 2, relu. Logits are (-s/2, +s/2) for a risk score s = 1.4 * (sum of terms - 1.0).

**Layer 1 (14 units)**
- u0–u9: relu pairs (positive / negative part of the z-score) for plas, mass, preg, pedi, age. Together they pass each feature through unchanged.
- u10/u11: two steep ramps at glucose = 127 (slope 8/std), the second shifted down by 1. Their difference is a clipped 0/1 step.
- u12/u13: the same construction at BMI = 30 (obesity).

**Layer 2 (13 units)**
- units 0–9: copies of the relu pairs.
- G = u10 − u11 → step "glucose ≥ 127". It is not read out directly; it only feeds the AND unit.
- O = u12 − u13 → step "BMI ≥ 30".
- AND = relu(G + O − 1) → "high glucose AND obese".

**Read-out (risk weights per z-unit before the ×1.4 gain)**
- Linear: glucose +0.8, BMI +0.6, pregnancies +0.35, pedigree +0.3, age +0.15. All signs follow standard diabetes risk factors.
- Steps: obese +0.3; high glucose AND obese +1.2 (the main interaction); bias −1.0 (prior of about 34% positive).

**Why:** in the data (and in the classic Pima decision tree, which splits on glucose then on BMI), high post-load glucose is strongly diagnostic in obese women. Lean women with glucose of 150–170 were mostly negative. So glucose contributes a moderate linear term everywhere, plus a large extra term only when BMI ≥ 30.

**Result:** in-sample accuracy is 0.8125 (baseline 0.656), log loss 0.436.

**Remaining errors:**
- One negative with glucose 191 (looks like label noise).
- Positives with normal glucose and many pregnancies.
- A few borderline lean high-glucose cases.
