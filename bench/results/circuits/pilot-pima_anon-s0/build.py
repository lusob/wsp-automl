"""build.py — hand-written diabetes-style risk score (see BRIEF.md and lib.py).

Interpretation (expert prior): f1=pregnancies, f2=glucose, f3=blood pressure, f4=skin fold,
f5=insulin, f6=BMI, f7=pedigree, f8=age. Risk rises with glucose (dominant), BMI,
pregnancies, pedigree and age.
"""
import numpy as np
import lib

net = lib.Net([4], act="relu")

# Risk score in logit units, slopes per raw unit (clinical rule-of-thumb magnitudes).
slopes = {
    "f2": 0.040,   # glucose: +1 logit per 25 mg/dL
    "f6": 0.080,   # BMI: +1 logit per ~12 kg/m2
    "f1": 0.150,   # pregnancies
    "f7": 0.800,   # pedigree function
    "f8": 0.020,   # age
}
w = np.zeros(lib.N_IN)
b = np.log(11 / 21)  # prior: 34% positive at the average patient
for name, s in slopes.items():
    w[lib.feat(name)] = lib.per_raw(name, s)
    # inputs are z-scored, so the average patient has z=0 -> bias is just the prior

# unit 0 = relu(score), unit 1 = relu(-score); logit1 - logit0 = unit0 - unit1 = score
net.W[0][0], net.b[0][0] = w, b
net.W[0][1], net.b[0][1] = -w, -b
net.describe(0, 0, "positive part of diabetes risk score (glucose, BMI, pregnancies, pedigree, age)")
net.describe(0, 1, "negative part of the same risk score")

net.W[1][1, 0], net.W[1][1, 1] = 1.0, -1.0

# Glucose step around the clinical cutoff: unit2 - unit3 is a 0->1 ramp from 122 to 132 mg/dL
lib.hinge(net, 0, 2, "f2", 122, scale=lib.per_raw("f2", 0.1))
lib.hinge(net, 0, 3, "f2", 132, scale=lib.per_raw("f2", 0.1))
net.describe(0, 2, "glucose above 122 (ramp, 0.1 per mg/dL)")
net.describe(0, 3, "glucose above 132 (caps the ramp)")
# step(glucose>127) adds +0.8 logit to c1; small offset keeps the average near the prior
net.W[1][1, 2], net.W[1][1, 3] = 0.8, -0.8
net.b[1][1] = -0.3
net.save()
