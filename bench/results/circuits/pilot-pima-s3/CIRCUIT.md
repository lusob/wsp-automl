# Circuit: clinical risk score + age ramp (8 -> 4 relu -> 2)

The model is a hand-set logistic risk score with one nonlinear age term. Nothing was fitted.

**Layer 1 (4 relu units)**
- **u0 / u1, the risk score as a relu pair.** u0 = relu(s), u1 = relu(-s), so u0 - u1 = s passes the score through exactly.
  s is in log-odds per raw unit, using textbook diabetes coefficients:
  +0.035 per mg/dL glucose (the dominant term), +0.09 per BMI point, +0.9 per unit of pedigree function,
  +0.12 per pregnancy, +0.015 per year of age, -0.012 per mmHg diastolic BP. The intercept is -8.2, which puts an
  average woman near the ~35% base rate. Skin fold and insulin get no weight: they are mostly missing (0), so they are unreliable.
- **u2 / u3, the age ramp.** u2 = relu(age - 30) and u3 = relu(age - 50). Read out as u2 - u3, they give a ramp that
  rises from age 30 and levels off at 50. Diabetes risk climbs steeply through middle age, more than the small
  linear age coefficient captures.

**Read-out.** logit_pos - logit_neg = (u0 - u1) + 0.04/yr x (u2 - u3), split +-1/2 across the two logits.
So a woman is predicted positive when glucose, BMI, family history and pregnancies, plus up to +0.8 log-odds
for being 30-50+, outweigh the prior. For example, glucose >= ~140 is enough on its own in most cases. At glucose ~110,
she also needs to be in her 40s-50s, or have a high BMI or pedigree.

**Result (in-sample, 32 rows):** 81.3% accuracy (baseline 65.6%), log loss 0.44.
Remaining errors: older women with normal glucose who tested negative (the age ramp over-weights them), and two young
positives with glucose of 106-112 and average BMI, which no simple rule separates.
