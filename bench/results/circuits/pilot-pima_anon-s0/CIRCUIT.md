# Circuit: hand-written diabetes risk score (8 -> 4 relu -> 2)

Reading of the features (they look like the classic diabetes-screening table): f1 pregnancies, f2 glucose,
f3 blood pressure, f4 skin fold, f5 insulin, f6 BMI, f7 pedigree, f8 age.

**Layer 1**
- u0 / u1: the positive and negative halves (relu pair) of one linear risk score in logit units:
  +0.040 per mg/dL glucose, +0.08 per BMI unit, +0.15 per pregnancy, +0.8 per pedigree unit, +0.02 per year of age,
  all centred on the training mean, with bias log(11/21) for the 34% prior. BP, skin fold and insulin are ignored
  because they are noisy and often 0 (missing).
- u2 / u3: glucose hinges at 122 and 132 mg/dL (slope 0.1 per mg/dL). Their difference is a 0→1 ramp, i.e. a soft
  step "glucose above about 127", near the clinical diabetes cutoff.

**Read-out**
- logit(c0) = 0.
- logit(c1) = u0 − u1 (the full linear score) + 0.8·(u2 − u3) (glucose-cutoff bonus) − 0.3 (offset so the
  average stays near the prior).
- So the model predicts c1 when the score is positive: mainly high glucose, especially above about 127, pushed up by
  high BMI, several pregnancies, family history (pedigree) and age.

Result (in-sample, try 2): accuracy 0.844 vs 0.656 majority baseline. The remaining errors are atypical cases
(a positive with glucose 80; young, high-glucose negatives), which I left alone on purpose.
