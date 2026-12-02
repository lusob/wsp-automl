# Circuit: additive clinical risk score (8 -> 8 relu -> 2)

Each hidden unit is a ReLU ramp ("hinge") on one raw measurement and is already in logit units.
The positive-class logit adds them up, so it reads like a points-based clinical score.

Layer 1 (risk detectors):
- u0 glucose > 100 mg/dL: +0.045 per mg/dL. This is the main driver.
- u1 glucose > 150 (diabetic-range OGTT): an extra +0.04 per mg/dL, so the curve gets steeper.
- u2 BMI > 25 (overweight): +0.08 per BMI point.
- u3 age > 25: +0.04 per year.
- u4 diabetes pedigree > 0.2: +1 per unit of family-history score.
- u5 pregnancies > 2: +0.08 per pregnancy.
- u6 pedigree > 1.0, read out with -1: caps the pedigree contribution at +0.8 so extreme outliers don't dominate.
- u7 diastolic pressure > 80, read out with -1: -0.03 per mmHg, the negative pressure effect seen in Pima logistic models.

Read-out: logit(negative) = 0 and logit(positive) = (u0+…+u5) − u6 − u7 − 2.7.
The −2.7 bias puts the boundary at a typical woman with glucose ~130, BMI ~33 and age ~33.
A woman with glucose 105, BMI 30 and age 25 scores ≈ −1.9 (negative). One with glucose 160, BMI 36 and age 40 scores ≈ +2.4 (positive).
Missing values are median-imputed upstream, so a missing reading adds roughly the "typical" amount.

Result (in-sample, 32 rows): 81.25% accuracy (baseline 65.6%), log loss 0.49.
The remaining errors go against the clinical pattern (e.g. glucose 154 in a negative, glucose 117–121 in positives).
They were left alone on purpose instead of being fitted one by one.
